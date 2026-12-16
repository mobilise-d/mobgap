"""Rotation-invariant 3D IMU feature extraction for XGBoost wear-time detection."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from scipy.fft import rfft

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

from mobgap.weartime.xgboost._features import (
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

_POINTWISE_FEATURES = tuple(name for name in ORIENTATION_INVARIANT_FEATURES if name.startswith("pw_"))
_ROT3D_FEATURES = tuple(name for name in ORIENTATION_INVARIANT_FEATURES if name.startswith("rot3d_"))


class _WindowContext(NamedTuple):
    acc: np.ndarray
    gyr: np.ndarray
    acc_mean: np.ndarray
    gyr_mean: np.ndarray
    acc_centered: np.ndarray
    gyr_centered: np.ndarray
    up: np.ndarray
    rate: float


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


def _extract_pointwise_invariant_features(
    acc: np.ndarray,
    gyr: np.ndarray,
    *,
    fs: float,
    **_: object,
) -> dict[str, np.ndarray]:
    """Compute the 15 pointwise norm and acc-gyr alignment features."""
    acc64 = np.asarray(acc, dtype=np.float64)
    gyr64 = np.asarray(gyr, dtype=np.float64)
    dt = 1.0 / fs
    rolling_win = max(2, round(0.1 * fs))

    acc_norm_raw = np.linalg.norm(acc64, axis=2)
    gyr_norm_raw = np.linalg.norm(gyr64, axis=2)
    acc_gyr_cos = _safe_divide(np.einsum("wnc,wnc->wn", acc64, gyr64), acc_norm_raw * gyr_norm_raw).round(
        _ROUND_DECIMALS
    )
    acc_norm = acc_norm_raw.round(_ROUND_DECIMALS)
    gyr_norm = gyr_norm_raw.round(_ROUND_DECIMALS)

    acc_stats = _batched_time_statistics(acc_norm, higher_moments=False)
    gyr_stats = _batched_time_statistics(gyr_norm, higher_moments=False)
    acc_jerk = np.diff(acc_norm, axis=1) / dt if acc_norm.shape[1] > 1 else np.zeros((len(acc), 1), dtype=np.float64)

    f_acc, p_acc = _batched_welch(acc_norm, fs)
    p_acc = _suppress_near_zero_psd(p_acc)
    f_gyr, p_gyr = _batched_welch(gyr_norm, fs)
    p_gyr = _suppress_near_zero_psd(p_gyr)
    lf_mask = (f_gyr > 0) & (f_gyr <= 0.5)

    return {
        "pw_acc_norm_mean": acc_stats.mean,
        "pw_acc_norm_std": acc_stats.std,
        "pw_acc_norm_iqr": _batched_iqr(acc_norm),
        "pw_acc_norm_jerk_rms": _batched_rms(acc_jerk),
        "pw_acc_norm_spectral_centroid": _batched_spectral_centroid(f_acc, p_acc),
        "pw_acc_norm_spectral_slope": _batched_spectral_slope(f_acc, p_acc),
        "pw_acc_norm_spectral_entropy": _batched_spectral_entropy(p_acc),
        "pw_acc_norm_perm_entropy": _batched_permutation_entropy_order3(acc_norm),
        "pw_gyr_norm_mean": gyr_stats.mean,
        "pw_gyr_norm_moving_range_mean": _batched_moving_range_mean(gyr_norm, rolling_win),
        "pw_gyr_norm_lf_power": p_gyr[:, lf_mask].sum(axis=1),
        "pw_gyr_norm_burst_count": np.sum(
            (gyr_norm[:, 1:-1] > gyr_norm[:, :-2]) & (gyr_norm[:, 1:-1] > gyr_norm[:, 2:]),
            axis=1,
        ).astype(np.float64),
        "pw_gyr_norm_perm_entropy": _batched_permutation_entropy_order3(gyr_norm),
        "pw_acc_gyr_cos_iqr": _batched_iqr(acc_gyr_cos),
        "pw_acc_gyr_cos_range": acc_gyr_cos.max(axis=1) - acc_gyr_cos.min(axis=1),
    }


def _spectral_3d_features(ctx: _WindowContext) -> dict[str, np.ndarray]:
    """Compute the 33 unrectified 3D and gravity-frame Welch PSD features."""
    freq, p_acc_3d, p_acc_vert, p_acc_horiz = _batched_3d_welch(ctx.acc_centered, ctx.up, ctx.rate)
    _, p_gyr_3d, p_gyr_vert, p_gyr_horiz = _batched_3d_welch(ctx.gyr_centered, ctx.up, ctx.rate)

    pos_mask = freq > 0
    lf_mask = pos_mask & (freq <= 0.5)
    mid_mask = (freq > 0.5) & (freq <= 5.0)
    hf_mask = freq > 0.5

    features: dict[str, np.ndarray] = {}
    for spec_name, pxx, is_core, want_ratio, want_ent_dom in (
        ("gyr_3d", p_gyr_3d, True, True, True),
        ("gyr_horiz", p_gyr_horiz, True, True, False),
        ("acc_3d", p_acc_3d, True, True, True),
        ("acc_vert", p_acc_vert, True, False, False),
        ("gyr_vert", p_gyr_vert, False, False, False),
        ("acc_horiz", p_acc_horiz, False, False, False),
    ):
        cleaned = _suppress_near_zero_psd(pxx)
        prefix = f"rot3d_{spec_name}"
        lf_power = cleaned[:, lf_mask].sum(axis=1)
        features[f"{prefix}_psd_total"] = cleaned[:, pos_mask].sum(axis=1)
        features[f"{prefix}_lf_power"] = lf_power
        features[f"{prefix}_spectral_centroid"] = _batched_spectral_centroid(freq, cleaned)
        if is_core:
            features[f"{prefix}_mid_power"] = cleaned[:, mid_mask].sum(axis=1)
            features[f"{prefix}_spectral_slope"] = _batched_spectral_slope(freq, cleaned)
        if want_ratio:
            features[f"{prefix}_lf_hf_ratio"] = _safe_divide(lf_power, cleaned[:, hf_mask].sum(axis=1))
        if want_ent_dom:
            features[f"{prefix}_spectral_entropy"] = _batched_spectral_entropy(cleaned)
            features[f"{prefix}_dom_freq"] = _batched_top_peak_freqs(freq, cleaned, 1)[:, 0]
    return features


def _dynamics_and_autocorr_features(ctx: _WindowContext) -> dict[str, np.ndarray]:
    """Compute the 16 gravity-frame dynamics, 3D vector jerk, and short-lag autocorr features."""
    acc, gyr, _, _, acc_centered, gyr_centered, up, rate = ctx
    n_windows, n_samples, _ = acc.shape
    dt = 1.0 / rate
    std_ddof = 1 if n_samples > 1 else 0

    acc_vert_c = np.einsum("wnc,wc->wn", acc_centered, up).round(_ROUND_DECIMALS)
    acc_horiz = np.linalg.norm(acc_centered - acc_vert_c[:, :, None] * up[:, None, :], axis=2).round(_ROUND_DECIMALS)
    acc_dyn = np.linalg.norm(acc_centered, axis=2).round(_ROUND_DECIMALS)
    gyr_vert = np.einsum("wnc,wc->wn", gyr, up).round(_ROUND_DECIMALS)
    gyr_horiz = np.linalg.norm(gyr - gyr_vert[:, :, None] * up[:, None, :], axis=2).round(_ROUND_DECIMALS)
    gyr_cen = np.linalg.norm(gyr_centered, axis=2).round(_ROUND_DECIMALS)

    if n_samples > 1:
        acc_vec_jerk = np.linalg.norm(np.diff(acc, axis=1) / dt, axis=2).round(_ROUND_DECIMALS)
        gyr_vec_jerk = np.linalg.norm(np.diff(gyr, axis=1) / dt, axis=2).round(_ROUND_DECIMALS)
    else:
        acc_vec_jerk = np.zeros((n_windows, 1), dtype=np.float64)
        gyr_vec_jerk = np.zeros((n_windows, 1), dtype=np.float64)

    features: dict[str, np.ndarray] = {
        "rot3d_acc_dyn_std": acc_dyn.std(axis=1, ddof=std_ddof),
        "rot3d_acc_horiz_std": acc_horiz.std(axis=1, ddof=std_ddof),
        "rot3d_acc_vert_std": acc_vert_c.std(axis=1, ddof=std_ddof),
        "rot3d_acc_vert_zcr": _batched_zero_crossing_rate(acc_vert_c),
        "rot3d_acc_vert_perm_entropy": _batched_permutation_entropy_order3(acc_vert_c),
        "rot3d_gyr_cen_std": gyr_cen.std(axis=1, ddof=std_ddof),
        "rot3d_gyr_cen_pct_above_noise": np.mean(gyr_cen > 0.05, axis=1),
        "rot3d_gyr_cen_perm_entropy": _batched_permutation_entropy_order3(gyr_cen),
        "rot3d_gyr_horiz_std": gyr_horiz.std(axis=1, ddof=std_ddof),
        "rot3d_acc_vec_jerk_rms": _batched_rms(acc_vec_jerk),
        "rot3d_acc_vec_jerk_peak": acc_vec_jerk.max(axis=1),
        "rot3d_gyr_vec_jerk_rms": _batched_rms(gyr_vec_jerk),
    }

    for label, lag_s in (("001", 0.01), ("005", 0.05)):
        lag = max(1, round(lag_s * rate))
        features[f"rot3d_acc_ac_{label}"] = _vector_autocorr(acc_centered, lag)
        features[f"rot3d_gyr_ac_{label}"] = _vector_autocorr(gyr_centered, lag)
    return features


def _drift_and_cov_features(ctx: _WindowContext) -> dict[str, np.ndarray]:
    """Compute the 10 5-block drift, covariance dominance, and cross-coupling features."""
    acc, gyr, acc_mean, gyr_mean, acc_centered, gyr_centered, up, _ = ctx
    n_windows, n_samples, _ = acc.shape
    splits = np.array_split(np.arange(n_samples), min(5, n_samples))
    acc_block_means = np.stack([acc[:, idx[0] : idx[-1] + 1].mean(axis=1) for idx in splits], axis=1)
    gyr_block_means = np.stack([gyr[:, idx[0] : idx[-1] + 1].mean(axis=1) for idx in splits], axis=1)
    acc_between = ((acc_block_means - acc_mean[:, None, :]) ** 2).sum(axis=2).mean(axis=1)
    gyr_between = ((gyr_block_means - gyr_mean[:, None, :]) ** 2).sum(axis=2).mean(axis=1)
    acc_within = np.mean(
        [
            ((acc[:, idx[0] : idx[-1] + 1] - acc_block_means[:, b : b + 1, :]) ** 2).sum(axis=2).mean(axis=1)
            for b, idx in enumerate(splits)
        ],
        axis=0,
    )
    gyr_within = np.mean(
        [
            ((gyr[:, idx[0] : idx[-1] + 1] - gyr_block_means[:, b : b + 1, :]) ** 2).sum(axis=2).mean(axis=1)
            for b, idx in enumerate(splits)
        ],
        axis=0,
    )
    block_up = _safe_divide(acc_block_means, np.maximum(np.linalg.norm(acc_block_means, axis=2, keepdims=True), 1e-12))
    block_cos = np.clip(np.einsum("wbc,wc->wb", block_up, up), -1.0, 1.0)
    features: dict[str, np.ndarray] = {
        "rot3d_acc_block_f_ratio": _safe_divide(acc_between, np.where(acc_within > _ZERO_VAR_TOL, acc_within, 0.0)),
        "rot3d_acc_block_max_tilt": np.arccos(block_cos).max(axis=1).round(_ROUND_DECIMALS),
        "rot3d_gyr_block_f_ratio": _safe_divide(gyr_between, np.where(gyr_within > _ZERO_VAR_TOL, gyr_within, 0.0)),
        "rot3d_gyr_block_mean_drift": np.linalg.norm(gyr_block_means - gyr_mean[:, None, :], axis=2).mean(axis=1),
    }

    cov_acc = acc_centered.swapaxes(1, 2) @ acc_centered / max(n_samples, 1)
    cov_gyr = gyr_centered.swapaxes(1, 2) @ gyr_centered / max(n_samples, 1)
    cov_ag = acc_centered.swapaxes(1, 2) @ gyr_centered / max(n_samples, 1)
    for label, cov in (("acc", cov_acc), ("gyr", cov_gyr)):
        valid = np.isfinite(cov).all(axis=(1, 2))
        eigs = np.full((n_windows, 3), np.nan, dtype=np.float64)
        if np.any(valid):
            eigs[valid] = np.linalg.eigvalsh(cov[valid]).clip(min=0.0)[:, ::-1]
        trace = eigs.sum(axis=1)
        vert_var = np.einsum("wi,wij,wj->w", up, cov, up).clip(min=0.0)
        features[f"rot3d_{label}_eig_dominance"] = _safe_divide(eigs[:, 0], np.where(trace > _ZERO_VAR_TOL, trace, 0.0))
        features[f"rot3d_{label}_vert_var_frac"] = _safe_divide(vert_var, np.where(trace > _ZERO_VAR_TOL, trace, 0.0))

    gyr_mean_norm = np.linalg.norm(gyr_mean, axis=1)
    features["rot3d_gyr_resultant_ratio"] = _safe_divide(gyr_mean_norm, np.linalg.norm(gyr, axis=2).mean(axis=1))
    ag_frob = np.sqrt(np.einsum("wij,wij->w", cov_ag, cov_ag))
    acc_trace = cov_acc.trace(axis1=1, axis2=2).clip(min=0.0)
    gyr_trace = cov_gyr.trace(axis1=1, axis2=2).clip(min=0.0)
    features["rot3d_ag_cov_norm_frob"] = _safe_divide(
        ag_frob, np.where(acc_trace * gyr_trace > _ZERO_VAR_TOL**2, np.sqrt(acc_trace * gyr_trace), 0.0)
    )
    return features


def _extract_3d_invariant_features(
    acc: np.ndarray,
    gyr: np.ndarray,
    *,
    fs: float,
    **_: object,
) -> dict[str, np.ndarray]:
    """Compute the 59 fixed-window 3D and gravity-frame SO(3)-invariant features."""
    acc64 = np.asarray(acc, dtype=np.float64)
    gyr64 = np.asarray(gyr, dtype=np.float64)
    acc_mean = acc64.mean(axis=1)
    gyr_mean = gyr64.mean(axis=1)
    up = _safe_divide(acc_mean, np.maximum(np.linalg.norm(acc_mean, axis=1, keepdims=True), 1e-12))
    ctx = _WindowContext(
        acc=acc64,
        gyr=gyr64,
        acc_mean=acc_mean,
        gyr_mean=gyr_mean,
        acc_centered=acc64 - acc_mean[:, None, :],
        gyr_centered=gyr64 - gyr_mean[:, None, :],
        up=up,
        rate=fs,
    )
    return {
        **_spectral_3d_features(ctx),
        **_dynamics_and_autocorr_features(ctx),
        **_drift_and_cov_features(ctx),
    }


ORIENTATION_INVARIANT_FEATURE_EXTRACTORS: dict[str, Callable[..., dict[str, np.ndarray]]] = {
    **dict.fromkeys(_POINTWISE_FEATURES, _extract_pointwise_invariant_features),
    **dict.fromkeys(_ROT3D_FEATURES, _extract_3d_invariant_features),
}


def extract_orientation_invariant_features(
    acc: np.ndarray,
    gyr: np.ndarray,
    rate: float,
    feature_names: Sequence[str] = ORIENTATION_INVARIANT_FEATURES,
) -> np.ndarray:
    """Extract requested SO(3)-invariant wear-time features from paired ``(W, N, 3)`` IMU windows."""
    requested = tuple(feature_names)
    unknown = set(requested) - ORIENTATION_INVARIANT_FEATURE_EXTRACTORS.keys()
    if unknown:
        raise ValueError(f"Unsupported orientation-invariant feature(s): {sorted(unknown)}")
    computed: dict[str, np.ndarray] = {}
    for extractor in dict.fromkeys(ORIENTATION_INVARIANT_FEATURE_EXTRACTORS[name] for name in requested):
        computed.update(extractor(acc, gyr, fs=rate))
    return np.column_stack([computed[name] for name in requested]).astype(np.float32)
