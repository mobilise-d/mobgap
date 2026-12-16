"""Rotation-invariant 3D IMU feature groups for XGBoost wear-time detection."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.fft import rfft

if TYPE_CHECKING:
    from collections.abc import Sequence

from mobgap.weartime.xgboost._features import (
    _BatchContext,
    _batched_iqr,
    _batched_moving_range_mean,
    _batched_permutation_entropy_order3,
    _batched_rms,
    _batched_spectral_centroid,
    _batched_spectral_entropy,
    _batched_spectral_slope,
    _batched_time_statistics,
    _batched_top_peak_freqs,
    _batched_welch,
    _batched_zero_crossing_rate,
    _FeatureGroup,
    _safe_divide,
    _welch_frequencies_and_window,
)

_ZERO_VAR_TOL = 1e-14
_ROUND_DECIMALS = 8

ORIENTATION_INVARIANT_FEATURES: tuple[str, ...] = (
    # 3D and gravity-frame unrectified Welch PSDs (33)
    *(
        f"rot3d_{spec}_{stat}"
        for spec in ("gyr_3d", "gyr_horiz", "acc_3d", "acc_vert")
        for stat in ("psd_total", "lf_power", "mid_power", "spectral_centroid", "spectral_slope")
    ),
    *(
        f"rot3d_{spec}_{stat}"
        for spec in ("gyr_vert", "acc_horiz")
        for stat in ("psd_total", "lf_power", "spectral_centroid")
    ),
    "rot3d_gyr_3d_lf_hf_ratio",
    "rot3d_gyr_horiz_lf_hf_ratio",
    "rot3d_acc_3d_lf_hf_ratio",
    "rot3d_gyr_3d_spectral_entropy",
    "rot3d_gyr_3d_dom_freq",
    "rot3d_acc_3d_spectral_entropy",
    "rot3d_acc_3d_dom_freq",
    # Pointwise norm and acc-gyr alignment features (15)
    "pw_acc_norm_mean",
    "pw_acc_norm_std",
    "pw_acc_norm_iqr",
    "pw_acc_norm_jerk_rms",
    "pw_acc_norm_spectral_centroid",
    "pw_acc_norm_spectral_slope",
    "pw_acc_norm_spectral_entropy",
    "pw_acc_norm_perm_entropy",
    "pw_gyr_norm_mean",
    "pw_gyr_norm_moving_range_mean",
    "pw_gyr_norm_lf_power",
    "pw_gyr_norm_burst_count",
    "pw_gyr_norm_perm_entropy",
    "pw_acc_gyr_cos_iqr",
    "pw_acc_gyr_cos_range",
    # Gravity-frame dynamics and 3D vector jerk (12)
    "rot3d_acc_dyn_std",
    "rot3d_acc_horiz_std",
    "rot3d_acc_vert_std",
    "rot3d_acc_vert_zcr",
    "rot3d_acc_vert_perm_entropy",
    "rot3d_gyr_cen_std",
    "rot3d_gyr_cen_pct_above_noise",
    "rot3d_gyr_cen_perm_entropy",
    "rot3d_gyr_horiz_std",
    "rot3d_acc_vec_jerk_rms",
    "rot3d_acc_vec_jerk_peak",
    "rot3d_gyr_vec_jerk_rms",
    # Short-lag 3D vector autocorrelation (4)
    "rot3d_acc_ac_001",
    "rot3d_acc_ac_005",
    "rot3d_gyr_ac_001",
    "rot3d_gyr_ac_005",
    # 5-block sub-window drift (4)
    "rot3d_acc_block_f_ratio",
    "rot3d_acc_block_max_tilt",
    "rot3d_gyr_block_f_ratio",
    "rot3d_gyr_block_mean_drift",
    # 3D covariance geometry and cross-coupling (6)
    "rot3d_acc_eig_dominance",
    "rot3d_gyr_eig_dominance",
    "rot3d_acc_vert_var_frac",
    "rot3d_gyr_vert_var_frac",
    "rot3d_gyr_resultant_ratio",
    "rot3d_ag_cov_norm_frob",
)

ORIENTATION_INVARIANT_FEATURE_SET = frozenset(ORIENTATION_INVARIANT_FEATURES)


def _suppress_near_zero_psd(power: np.ndarray) -> np.ndarray:
    """Zero out spectra dominated by floating-point rotation roundoff."""
    cleaned = np.where(power > _ZERO_VAR_TOL, power, 0.0)
    low_energy = cleaned.sum(axis=1) <= _ZERO_VAR_TOL
    if np.any(low_energy):
        cleaned = cleaned.copy()
        cleaned[low_energy] = 0.0
    return cleaned


def _vector_autocorr(centered: np.ndarray, lag: int) -> np.ndarray:
    """Compute exact O(3)-invariant 3D vector lag-k autocorrelation."""
    n_samples = centered.shape[1]
    if lag <= 0 or lag >= n_samples:
        return np.zeros(centered.shape[0], dtype=np.float64)
    energy = np.einsum("wnc,wnc->w", centered, centered)
    valid = energy > _ZERO_VAR_TOL
    num = np.einsum("wnc,wnc->w", centered[:, :-lag], centered[:, lag:])
    scale = energy * ((n_samples - lag) / n_samples)
    out = np.zeros(centered.shape[0], dtype=np.float64)
    np.divide(num, scale, out=out, where=valid & (scale > _ZERO_VAR_TOL))
    return out


def _batched_3d_welch(
    centered: np.ndarray,
    up: np.ndarray,
    rate: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact unrectified 3D, vertical, and horizontal Welch PSDs."""
    n_samples = centered.shape[1]
    frequencies, window, scale = _welch_frequencies_and_window(n_samples, rate)
    windowed = centered * window[None, :, None]
    spectrum = rfft(windowed, axis=1, workers=1)
    raw_3d = (spectrum.real**2 + spectrum.imag**2).sum(axis=2)
    spec_vert = np.einsum("wfc,wc->wf", spectrum, up)
    raw_vert = spec_vert.real**2 + spec_vert.imag**2

    power_3d = raw_3d * scale
    power_vert = raw_vert * scale
    if n_samples % 2 == 0:
        power_3d[:, 1:-1] *= 2.0
        power_vert[:, 1:-1] *= 2.0
    else:
        power_3d[:, 1:] *= 2.0
        power_vert[:, 1:] *= 2.0
    power_horiz = np.maximum(power_3d - power_vert, 0.0)
    return frequencies, power_3d, power_vert, power_horiz


def _compute_pw_acc_norm_time(ctx: _BatchContext) -> dict[str, np.ndarray]:
    acc_norm = ctx.acc_norm_64.round(_ROUND_DECIMALS)
    stats = _batched_time_statistics(acc_norm, higher_moments=False)
    jerk = (
        np.diff(acc_norm, axis=1) / ctx.dt if acc_norm.shape[1] > 1 else np.zeros((len(acc_norm), 1), dtype=np.float64)
    )
    return {
        "pw_acc_norm_mean": stats.mean,
        "pw_acc_norm_std": stats.std,
        "pw_acc_norm_iqr": _batched_iqr(acc_norm),
        "pw_acc_norm_jerk_rms": _batched_rms(jerk),
        "pw_acc_norm_perm_entropy": _batched_permutation_entropy_order3(acc_norm),
    }


def _compute_pw_acc_norm_spectral(ctx: _BatchContext) -> dict[str, np.ndarray]:
    acc_norm = ctx.acc_norm_64.round(_ROUND_DECIMALS)
    f_acc, p_acc = _batched_welch(acc_norm, ctx.fs)
    p_acc = _suppress_near_zero_psd(p_acc)
    return {
        "pw_acc_norm_spectral_centroid": _batched_spectral_centroid(f_acc, p_acc),
        "pw_acc_norm_spectral_slope": _batched_spectral_slope(f_acc, p_acc),
        "pw_acc_norm_spectral_entropy": _batched_spectral_entropy(p_acc),
    }


def _compute_pw_gyr_norm_time(ctx: _BatchContext) -> dict[str, np.ndarray]:
    gyr_norm = ctx.gyr_norm_64.round(_ROUND_DECIMALS)
    rolling_win = max(2, round(0.1 * ctx.fs))
    return {
        "pw_gyr_norm_mean": _batched_time_statistics(gyr_norm, higher_moments=False).mean,
        "pw_gyr_norm_moving_range_mean": _batched_moving_range_mean(gyr_norm, rolling_win),
        "pw_gyr_norm_burst_count": np.sum(
            (gyr_norm[:, 1:-1] > gyr_norm[:, :-2]) & (gyr_norm[:, 1:-1] > gyr_norm[:, 2:]),
            axis=1,
        ).astype(np.float64),
        "pw_gyr_norm_perm_entropy": _batched_permutation_entropy_order3(gyr_norm),
    }


def _compute_pw_gyr_norm_spectral(ctx: _BatchContext) -> dict[str, np.ndarray]:
    gyr_norm = ctx.gyr_norm_64.round(_ROUND_DECIMALS)
    f_gyr, p_gyr = _batched_welch(gyr_norm, ctx.fs)
    p_gyr = _suppress_near_zero_psd(p_gyr)
    lf_mask = (f_gyr > 0) & (f_gyr <= 0.5)
    return {"pw_gyr_norm_lf_power": p_gyr[:, lf_mask].sum(axis=1)}


def _compute_pw_acc_gyr_cos(ctx: _BatchContext) -> dict[str, np.ndarray]:
    acc_gyr_cos = _safe_divide(np.einsum("wnc,wnc->wn", ctx.acc64, ctx.gyr64), ctx.acc_norm_64 * ctx.gyr_norm_64).round(
        _ROUND_DECIMALS
    )
    return {
        "pw_acc_gyr_cos_iqr": _batched_iqr(acc_gyr_cos),
        "pw_acc_gyr_cos_range": acc_gyr_cos.max(axis=1) - acc_gyr_cos.min(axis=1),
    }


def _spectral_spec_names(specs: tuple[tuple[str, bool, bool, bool], ...]) -> frozenset[str]:
    names: list[str] = []
    for spec_name, is_core, want_ratio, want_ent_dom in specs:
        prefix = f"rot3d_{spec_name}"
        names.extend((f"{prefix}_psd_total", f"{prefix}_lf_power", f"{prefix}_spectral_centroid"))
        if is_core:
            names.extend((f"{prefix}_mid_power", f"{prefix}_spectral_slope"))
        if want_ratio:
            names.append(f"{prefix}_lf_hf_ratio")
        if want_ent_dom:
            names.extend((f"{prefix}_spectral_entropy", f"{prefix}_dom_freq"))
    return frozenset(names)


def _make_3d_spectral_group(triad: str) -> _FeatureGroup:
    specs = (
        (("acc_3d", True, True, True), ("acc_vert", True, False, False), ("acc_horiz", False, False, False))
        if triad == "acc"
        else (("gyr_3d", True, True, True), ("gyr_horiz", True, True, False), ("gyr_vert", False, False, False))
    )

    def compute(ctx: _BatchContext) -> dict[str, np.ndarray]:
        centered = ctx.acc_centered if triad == "acc" else ctx.gyr_centered
        freq, p_3d, p_vert, p_horiz = _batched_3d_welch(centered, ctx.up, ctx.fs)
        psd_by_name = {f"{triad}_3d": p_3d, f"{triad}_vert": p_vert, f"{triad}_horiz": p_horiz}
        pos_mask = freq > 0
        lf_mask = pos_mask & (freq <= 0.5)
        mid_mask = (freq > 0.5) & (freq <= 5.0)
        hf_mask = freq > 0.5

        out: dict[str, np.ndarray] = {}
        for spec_name, is_core, want_ratio, want_ent_dom in specs:
            cleaned = _suppress_near_zero_psd(psd_by_name[spec_name])
            prefix = f"rot3d_{spec_name}"
            lf_power = cleaned[:, lf_mask].sum(axis=1)
            out[f"{prefix}_psd_total"] = cleaned[:, pos_mask].sum(axis=1)
            out[f"{prefix}_lf_power"] = lf_power
            out[f"{prefix}_spectral_centroid"] = _batched_spectral_centroid(freq, cleaned)
            if is_core:
                out[f"{prefix}_mid_power"] = cleaned[:, mid_mask].sum(axis=1)
                out[f"{prefix}_spectral_slope"] = _batched_spectral_slope(freq, cleaned)
            if want_ratio:
                out[f"{prefix}_lf_hf_ratio"] = _safe_divide(lf_power, cleaned[:, hf_mask].sum(axis=1))
            if want_ent_dom:
                out[f"{prefix}_spectral_entropy"] = _batched_spectral_entropy(cleaned)
                out[f"{prefix}_dom_freq"] = _batched_top_peak_freqs(freq, cleaned, 1)[:, 0]
        return out

    return _FeatureGroup(name=f"rot3d_{triad}_spectral", features=_spectral_spec_names(specs), compute=compute)


def _compute_rot3d_acc_dynamics(ctx: _BatchContext) -> dict[str, np.ndarray]:
    std_ddof = 1 if ctx.window_samples > 1 else 0
    acc_vert_c = np.einsum("wnc,wc->wn", ctx.acc_centered, ctx.up).round(_ROUND_DECIMALS)
    acc_horiz = np.linalg.norm(ctx.acc_centered - acc_vert_c[:, :, None] * ctx.up[:, None, :], axis=2).round(
        _ROUND_DECIMALS
    )
    acc_dyn = np.linalg.norm(ctx.acc_centered, axis=2).round(_ROUND_DECIMALS)
    return {
        "rot3d_acc_dyn_std": acc_dyn.std(axis=1, ddof=std_ddof),
        "rot3d_acc_horiz_std": acc_horiz.std(axis=1, ddof=std_ddof),
        "rot3d_acc_vert_std": acc_vert_c.std(axis=1, ddof=std_ddof),
        "rot3d_acc_vert_zcr": _batched_zero_crossing_rate(acc_vert_c),
        "rot3d_acc_vert_perm_entropy": _batched_permutation_entropy_order3(acc_vert_c),
    }


def _compute_rot3d_gyr_dynamics(ctx: _BatchContext) -> dict[str, np.ndarray]:
    std_ddof = 1 if ctx.window_samples > 1 else 0
    gyr_vert = np.einsum("wnc,wc->wn", ctx.gyr64, ctx.up).round(_ROUND_DECIMALS)
    gyr_horiz = np.linalg.norm(ctx.gyr64 - gyr_vert[:, :, None] * ctx.up[:, None, :], axis=2).round(_ROUND_DECIMALS)
    gyr_cen = np.linalg.norm(ctx.gyr_centered, axis=2).round(_ROUND_DECIMALS)
    return {
        "rot3d_gyr_cen_std": gyr_cen.std(axis=1, ddof=std_ddof),
        "rot3d_gyr_cen_pct_above_noise": np.mean(gyr_cen > 0.05, axis=1),
        "rot3d_gyr_cen_perm_entropy": _batched_permutation_entropy_order3(gyr_cen),
        "rot3d_gyr_horiz_std": gyr_horiz.std(axis=1, ddof=std_ddof),
    }


def _compute_rot3d_acc_vec_jerk(ctx: _BatchContext) -> dict[str, np.ndarray]:
    vec_jerk = (
        np.linalg.norm(np.diff(ctx.acc64, axis=1) / ctx.dt, axis=2).round(_ROUND_DECIMALS)
        if ctx.window_samples > 1
        else np.zeros((len(ctx.acc64), 1), dtype=np.float64)
    )
    return {"rot3d_acc_vec_jerk_rms": _batched_rms(vec_jerk), "rot3d_acc_vec_jerk_peak": vec_jerk.max(axis=1)}


def _compute_rot3d_gyr_vec_jerk(ctx: _BatchContext) -> dict[str, np.ndarray]:
    vec_jerk = (
        np.linalg.norm(np.diff(ctx.gyr64, axis=1) / ctx.dt, axis=2).round(_ROUND_DECIMALS)
        if ctx.window_samples > 1
        else np.zeros((len(ctx.gyr64), 1), dtype=np.float64)
    )
    return {"rot3d_gyr_vec_jerk_rms": _batched_rms(vec_jerk)}


def _make_3d_autocorr_group(triad: str) -> _FeatureGroup:
    names = frozenset((f"rot3d_{triad}_ac_001", f"rot3d_{triad}_ac_005"))

    def compute(ctx: _BatchContext) -> dict[str, np.ndarray]:
        centered = ctx.acc_centered if triad == "acc" else ctx.gyr_centered
        return {
            f"rot3d_{triad}_ac_{label}": _vector_autocorr(centered, max(1, round(lag_s * ctx.fs)))
            for label, lag_s in (("001", 0.01), ("005", 0.05))
        }

    return _FeatureGroup(name=f"rot3d_{triad}_autocorr", features=names, compute=compute)


def _make_block_drift_group(triad: str) -> _FeatureGroup:
    names = (
        frozenset(("rot3d_acc_block_f_ratio", "rot3d_acc_block_max_tilt"))
        if triad == "acc"
        else frozenset(("rot3d_gyr_block_f_ratio", "rot3d_gyr_block_mean_drift"))
    )

    def compute(ctx: _BatchContext) -> dict[str, np.ndarray]:
        values = ctx.acc64 if triad == "acc" else ctx.gyr64
        mean = ctx.acc_mean if triad == "acc" else ctx.gyr_mean
        splits = np.array_split(np.arange(ctx.window_samples), min(5, ctx.window_samples))
        block_means = np.stack([values[:, idx[0] : idx[-1] + 1].mean(axis=1) for idx in splits], axis=1)
        between = ((block_means - mean[:, None, :]) ** 2).sum(axis=2).mean(axis=1)
        within = np.mean(
            [
                ((values[:, idx[0] : idx[-1] + 1] - block_means[:, b : b + 1, :]) ** 2).sum(axis=2).mean(axis=1)
                for b, idx in enumerate(splits)
            ],
            axis=0,
        )
        out = {f"rot3d_{triad}_block_f_ratio": _safe_divide(between, np.where(within > _ZERO_VAR_TOL, within, 0.0))}
        if triad == "acc":
            block_up = _safe_divide(block_means, np.maximum(np.linalg.norm(block_means, axis=2, keepdims=True), 1e-12))
            block_cos = np.clip(np.einsum("wbc,wc->wb", block_up, ctx.up), -1.0, 1.0)
            out["rot3d_acc_block_max_tilt"] = np.arccos(block_cos).max(axis=1).round(_ROUND_DECIMALS)
        else:
            out["rot3d_gyr_block_mean_drift"] = np.linalg.norm(block_means - mean[:, None, :], axis=2).mean(axis=1)
        return out

    return _FeatureGroup(name=f"rot3d_{triad}_block_drift", features=names, compute=compute)


def _make_cov_group(triad: str) -> _FeatureGroup:
    names = frozenset((f"rot3d_{triad}_eig_dominance", f"rot3d_{triad}_vert_var_frac"))

    def compute(ctx: _BatchContext) -> dict[str, np.ndarray]:
        cov = ctx.cov_acc if triad == "acc" else ctx.cov_gyr
        valid = np.isfinite(cov).all(axis=(1, 2))
        eigs = np.full((len(cov), 3), np.nan, dtype=np.float64)
        if np.any(valid):
            eigs[valid] = np.linalg.eigvalsh(cov[valid]).clip(min=0.0)[:, ::-1]
        trace = eigs.sum(axis=1)
        safe_trace = np.where(trace > _ZERO_VAR_TOL, trace, 0.0)
        vert_var = np.einsum("wi,wij,wj->w", ctx.up, cov, ctx.up).clip(min=0.0)
        return {
            f"rot3d_{triad}_eig_dominance": _safe_divide(eigs[:, 0], safe_trace),
            f"rot3d_{triad}_vert_var_frac": _safe_divide(vert_var, safe_trace),
        }

    return _FeatureGroup(name=f"rot3d_{triad}_cov", features=names, compute=compute)


def _compute_gyr_resultant_ratio(ctx: _BatchContext) -> dict[str, np.ndarray]:
    return {
        "rot3d_gyr_resultant_ratio": _safe_divide(np.linalg.norm(ctx.gyr_mean, axis=1), ctx.gyr_norm_64.mean(axis=1))
    }


def _compute_ag_cov_norm_frob(ctx: _BatchContext) -> dict[str, np.ndarray]:
    cov_ag = ctx.acc_centered.swapaxes(1, 2) @ ctx.gyr_centered / max(ctx.window_samples, 1)
    ag_frob = np.sqrt(np.einsum("wij,wij->w", cov_ag, cov_ag))
    acc_trace = ctx.cov_acc.trace(axis1=1, axis2=2).clip(min=0.0)
    gyr_trace = ctx.cov_gyr.trace(axis1=1, axis2=2).clip(min=0.0)
    return {
        "rot3d_ag_cov_norm_frob": _safe_divide(
            ag_frob, np.where(acc_trace * gyr_trace > _ZERO_VAR_TOL**2, np.sqrt(acc_trace * gyr_trace), 0.0)
        )
    }


ORIENTATION_INVARIANT_FEATURE_GROUPS: tuple[_FeatureGroup, ...] = (
    # Pointwise norm and acc-gyr cosine subgroups (5 groups)
    _FeatureGroup(
        "pw_acc_norm_time",
        frozenset(
            (
                "pw_acc_norm_mean",
                "pw_acc_norm_std",
                "pw_acc_norm_iqr",
                "pw_acc_norm_jerk_rms",
                "pw_acc_norm_perm_entropy",
            )
        ),
        _compute_pw_acc_norm_time,
    ),
    _FeatureGroup(
        "pw_acc_norm_spectral",
        frozenset(("pw_acc_norm_spectral_centroid", "pw_acc_norm_spectral_slope", "pw_acc_norm_spectral_entropy")),
        _compute_pw_acc_norm_spectral,
    ),
    _FeatureGroup(
        "pw_gyr_norm_time",
        frozenset(
            ("pw_gyr_norm_mean", "pw_gyr_norm_moving_range_mean", "pw_gyr_norm_burst_count", "pw_gyr_norm_perm_entropy")
        ),
        _compute_pw_gyr_norm_time,
    ),
    _FeatureGroup("pw_gyr_norm_spectral", frozenset(("pw_gyr_norm_lf_power",)), _compute_pw_gyr_norm_spectral),
    _FeatureGroup("pw_acc_gyr_cos", frozenset(("pw_acc_gyr_cos_iqr", "pw_acc_gyr_cos_range")), _compute_pw_acc_gyr_cos),
    # 3D and gravity-frame unrectified Welch PSDs (2 groups)
    _make_3d_spectral_group("acc"),
    _make_3d_spectral_group("gyr"),
    # Gravity-frame dynamics and 3D vector jerk (4 groups)
    _FeatureGroup(
        "rot3d_acc_dynamics",
        frozenset(
            (
                "rot3d_acc_dyn_std",
                "rot3d_acc_horiz_std",
                "rot3d_acc_vert_std",
                "rot3d_acc_vert_zcr",
                "rot3d_acc_vert_perm_entropy",
            )
        ),
        _compute_rot3d_acc_dynamics,
    ),
    _FeatureGroup(
        "rot3d_gyr_dynamics",
        frozenset(
            (
                "rot3d_gyr_cen_std",
                "rot3d_gyr_cen_pct_above_noise",
                "rot3d_gyr_cen_perm_entropy",
                "rot3d_gyr_horiz_std",
            )
        ),
        _compute_rot3d_gyr_dynamics,
    ),
    _FeatureGroup(
        "rot3d_acc_vec_jerk",
        frozenset(("rot3d_acc_vec_jerk_rms", "rot3d_acc_vec_jerk_peak")),
        _compute_rot3d_acc_vec_jerk,
    ),
    _FeatureGroup("rot3d_gyr_vec_jerk", frozenset(("rot3d_gyr_vec_jerk_rms",)), _compute_rot3d_gyr_vec_jerk),
    # Short-lag 3D vector autocorrelation (2 groups)
    _make_3d_autocorr_group("acc"),
    _make_3d_autocorr_group("gyr"),
    # 5-block sub-window drift (2 groups)
    _make_block_drift_group("acc"),
    _make_block_drift_group("gyr"),
    # 3D covariance geometry and cross-coupling (4 groups)
    _make_cov_group("acc"),
    _make_cov_group("gyr"),
    _FeatureGroup("rot3d_gyr_resultant", frozenset(("rot3d_gyr_resultant_ratio",)), _compute_gyr_resultant_ratio),
    _FeatureGroup("rot3d_ag_coupling", frozenset(("rot3d_ag_cov_norm_frob",)), _compute_ag_cov_norm_frob),
)

_INVARIANT_FEATURE_TO_GROUP: dict[str, _FeatureGroup] = {
    name: group for group in ORIENTATION_INVARIANT_FEATURE_GROUPS for name in group.features
}


def extract_orientation_invariant_features(
    acc: np.ndarray,
    gyr: np.ndarray,
    rate: float,
    feature_names: Sequence[str] = ORIENTATION_INVARIANT_FEATURES,
) -> np.ndarray:
    """Extract requested SO(3)-invariant wear-time features from paired ``(W, N, 3)`` IMU windows."""
    requested = tuple(feature_names)
    unknown = set(requested) - _INVARIANT_FEATURE_TO_GROUP.keys()
    if unknown:
        raise ValueError(f"Unsupported orientation-invariant feature(s): {sorted(unknown)}")
    selected_groups = tuple(dict.fromkeys(_INVARIANT_FEATURE_TO_GROUP[name] for name in requested))
    ctx = _BatchContext(acc=acc, gyr=gyr, fs=rate, dt=1.0 / rate)
    computed: dict[str, np.ndarray] = {}
    for group in selected_groups:
        computed.update(group.compute(ctx))
    return np.column_stack([computed[name] for name in requested]).astype(np.float32)
