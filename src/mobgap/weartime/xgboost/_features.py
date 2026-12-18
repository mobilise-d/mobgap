"""IMU feature extraction preserving the original feature definitions.

The historical ``*_energy_ratio`` keys calculate ``sum(abs(x)) / (sum(abs(y)) + 1e-12)``.
The ``*_psd_ratio`` keys calculate ``sum(abs(rfft(x))) / (sum(abs(rfft(y))) + 1e-12)``.
These are amplitude ratios, not ratios of squared energy or power spectral density.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from functools import lru_cache, wraps
from itertools import combinations
from math import log2
from typing import Any, NamedTuple, TypedDict, TypeVar

import numpy as np
import pandas as pd
from numba import njit
from scipy import __version__ as scipy_version
from scipy.fft import rfft, rfftfreq
from scipy.signal import find_peaks, get_window

from mobgap.consts import BF_SENSOR_COLS, SF_SENSOR_COLS
from mobgap.utils.dtypes import get_frame_definition

# SciPy changed its near-constant convention when adding array API support in 1.14.
_MOMENT_ZERO_TOLERANCE = (
    np.finfo(np.float64).resolution if np.lib.NumpyVersion(scipy_version) < "1.14.0" else np.finfo(np.float64).eps
)


class _TimeStatistics(NamedTuple):
    mean: np.ndarray
    std: np.ndarray
    rms: np.ndarray
    minimum: np.ndarray
    maximum: np.ndarray
    skew: np.ndarray
    kurtosis: np.ndarray
    mean_square: np.ndarray


@njit(cache=True, nogil=True)
def _batched_time_statistics(
    values: np.ndarray, higher_moments: bool = True, zero_tolerance: float = _MOMENT_ZERO_TOLERANCE
) -> _TimeStatistics:
    """Share two passes over each window; match SciPy's unbiased moment corrections."""
    n_values = values.shape[1]
    result = np.empty((values.shape[0], 8), dtype=np.float64)
    for row in range(values.shape[0]):
        origin = np.float64(values[row, 0])
        total = 0.0
        compensation = 0.0
        square_sum = 0.0
        minimum = np.inf
        maximum = -np.inf
        has_nan = False
        for col in range(n_values):
            value = np.float64(values[row, col])
            adjusted = value - compensation
            updated = total + adjusted
            compensation = (updated - total) - adjusted
            total = updated
            square_sum += value * value
            minimum = min(minimum, value)
            maximum = max(maximum, value)
            has_nan = has_nan or np.isnan(value)
        mean = total / n_values
        mean_offset = mean - origin
        sum2 = 0.0
        sum3 = 0.0
        sum4 = 0.0
        for col in range(n_values):
            centered = (np.float64(values[row, col]) - origin) - mean_offset
            centered2 = centered * centered
            sum2 += centered2
            if higher_moments:
                sum3 += centered2 * centered
                sum4 += centered2 * centered2
        variance = sum2 / n_values
        result[row, 0] = mean
        result[row, 1] = np.sqrt(sum2 / (n_values - 1)) if n_values > 1 else np.nan
        result[row, 2] = np.sqrt(square_sum / n_values)
        result[row, 7] = square_sum / n_values
        result[row, 3] = np.nan if has_nan else minimum
        result[row, 4] = np.nan if has_nan else maximum
        result[row, 5] = np.nan
        result[row, 6] = np.nan
        # SciPy considers variance below this threshold indistinguishable from zero.
        if higher_moments and variance > (zero_tolerance * mean) ** 2:
            skewness = (sum3 / n_values) / variance**1.5
            kurt = (sum4 / n_values) / (variance * variance)
            if n_values > 2:
                skewness *= np.sqrt(n_values * (n_values - 1)) / (n_values - 2)
            if n_values > 3:
                kurt = ((n_values * n_values - 1) * kurt - 3 * (n_values - 1) ** 2) / (
                    (n_values - 2) * (n_values - 3)
                ) + 3
            result[row, 5] = skewness
            result[row, 6] = kurt
    return _TimeStatistics(
        result[:, 0], result[:, 1], result[:, 2], result[:, 3], result[:, 4], result[:, 5], result[:, 6], result[:, 7]
    )


def _vector_norm(values: np.ndarray) -> np.ndarray:
    """Reduce the three components without allocating a squared copy of the triad."""
    return np.sqrt(np.einsum("...i,...i->...", values, values))


def _safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    result = np.zeros_like(numerator, dtype=np.float64)
    np.divide(numerator, denominator, out=result, where=denominator != 0)
    return result


def _batched_rms(values: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(values**2, axis=1))


def _batched_zero_crossing_rate(values: np.ndarray) -> np.ndarray:
    if values.shape[1] <= 1:
        return np.zeros(values.shape[0], dtype=np.float64)
    return np.mean(np.diff(np.signbit(values), axis=1) != 0, axis=1)


def _batched_iqr(values: np.ndarray) -> np.ndarray:
    q25, q75 = np.percentile(np.asarray(values, dtype=np.float64), [25, 75], axis=1)
    return q75 - q25


def _batched_spectral_centroid(frequencies: np.ndarray, power: np.ndarray) -> np.ndarray:
    total_power = power.sum(axis=1)
    weighted_power = (power * frequencies).sum(axis=1)
    return _safe_divide(weighted_power, total_power)


def _batched_spectral_entropy(power: np.ndarray) -> np.ndarray:
    total_power = power.sum(axis=1)
    psd_norm = np.zeros_like(power, dtype=np.float64)
    np.divide(power, total_power[:, None], out=psd_norm, where=total_power[:, None] > 0)
    entropy = -np.sum(psd_norm * np.log(psd_norm + 1e-12), axis=1)
    entropy[total_power <= 0] = 0.0
    return entropy


def _batched_spectral_slope(frequencies: np.ndarray, power: np.ndarray) -> np.ndarray:
    frequency_mask = frequencies > 0
    log_frequencies = np.log(frequencies[frequency_mask])
    positive_power = power[:, frequency_mask]
    valid = positive_power > 0

    if np.all(valid):
        if len(log_frequencies) <= 2:
            return np.zeros(power.shape[0], dtype=np.float64)
        log_power = np.log(positive_power)
        count = float(len(log_frequencies))
        sum_x = np.sum(log_frequencies)
        denominator = np.sum(log_frequencies * log_frequencies) - (sum_x * sum_x / count)
        if denominator == 0:
            return np.zeros(power.shape[0], dtype=np.float64)
        sum_y = np.sum(log_power, axis=1)
        sum_xy = np.einsum("ij,j->i", log_power, log_frequencies)
        return (sum_xy - (sum_x * sum_y / count)) / denominator

    log_power = np.zeros_like(positive_power, dtype=np.float64)
    np.log(positive_power, out=log_power, where=valid)

    x = log_frequencies[None, :]
    count = valid.sum(axis=1).astype(np.float64)
    sum_x = np.sum(np.where(valid, x, 0.0), axis=1)
    sum_y = np.sum(np.where(valid, log_power, 0.0), axis=1)
    sum_xx = np.sum(np.where(valid, x * x, 0.0), axis=1)
    sum_xy = np.sum(np.where(valid, x * log_power, 0.0), axis=1)

    numerator = sum_xy - _safe_divide(sum_x * sum_y, count)
    denominator = sum_xx - _safe_divide(sum_x * sum_x, count)
    slope = _safe_divide(numerator, denominator)
    slope[(count <= 2) | (denominator == 0)] = 0.0
    return slope


def _batched_top_peak_freqs(frequencies: np.ndarray, power: np.ndarray, n_peaks: int) -> np.ndarray:
    peak_freqs = np.zeros((power.shape[0], n_peaks), dtype=np.float64)
    if power.shape[1] < 3 or n_peaks <= 0:
        return peak_freqs

    peak_mask = np.zeros_like(power, dtype=bool)
    peak_mask[:, 1:-1] = (power[:, 1:-1] > power[:, :-2]) & (power[:, 1:-1] > power[:, 2:])
    peak_power = np.where(peak_mask, power, -np.inf)
    peak_order = np.argsort(peak_power, axis=1)[:, ::-1][:, :n_peaks]
    sorted_peak_power = np.take_along_axis(peak_power, peak_order, axis=1)
    sorted_peak_freqs = frequencies[peak_order]
    peak_freqs = np.where(np.isfinite(sorted_peak_power), sorted_peak_freqs, peak_freqs)

    plateau_rows = np.flatnonzero(np.any(power[:, 1:] == power[:, :-1], axis=1))
    for row in plateau_rows:
        row_peaks, _ = find_peaks(power[row])
        if len(row_peaks) == 0:
            peak_freqs[row] = 0.0
            continue
        row_peak_order = row_peaks[np.argsort(power[row, row_peaks])[::-1]][:n_peaks]
        peak_freqs[row] = 0.0
        peak_freqs[row, : len(row_peak_order)] = frequencies[row_peak_order]
    return peak_freqs


@njit(cache=True, inline="always")
def _ordinal_pattern_order3(first: float, second: float, third: float) -> int:
    if first <= second <= third:
        return 0
    if first <= third < second:
        return 1
    if second < first <= third:
        return 2
    if second <= third < first:
        return 3
    if third < first <= second:
        return 4
    return 5


@njit(cache=True, nogil=True)
def _batched_permutation_entropy_order3(values: np.ndarray) -> np.ndarray:
    n_windows, n_values = values.shape
    entropy = np.zeros(n_windows, dtype=np.float64)
    if n_values < 3:
        return entropy
    n_patterns = n_values - 2
    for row in range(n_windows):
        counts = np.zeros(6, dtype=np.int64)
        for col in range(n_patterns):
            pattern = _ordinal_pattern_order3(values[row, col], values[row, col + 1], values[row, col + 2])
            counts[pattern] += 1
        for count in counts:
            if count:
                probability = count / n_patterns
                entropy[row] -= probability * log2(probability)
        entropy[row] /= log2(6.0)
    return entropy


@lru_cache(maxsize=None)  # noqa: UP033 - Use the Python 3.8-compatible spelling.
def _rolling_mean_weights(n_values: int, rolling_win: int) -> np.ndarray:
    n_rolling_windows = n_values - rolling_win + 1
    return np.convolve(np.ones(n_rolling_windows, dtype=np.float64), np.ones(rolling_win, dtype=np.float64))


def _batched_moving_range_mean(values: np.ndarray, rolling_win: int) -> np.ndarray:
    diff_abs = np.abs(np.diff(values, axis=1))
    if diff_abs.shape[1] < rolling_win:
        return np.full(values.shape[0], np.nan)

    weights = _rolling_mean_weights(diff_abs.shape[1], rolling_win)
    return (np.einsum("ij,j->i", diff_abs, weights)) / (rolling_win * (diff_abs.shape[1] - rolling_win + 1))


def _rolling_variance(values: np.ndarray, rolling_win: int) -> np.ndarray:
    if values.shape[1] < rolling_win:
        return np.full((len(values), 1), np.nan)

    # Center before prefix sums to preserve small variances around a large offset.
    centered = values - values[:, :1]
    padded = np.pad(centered, ((0, 0), (1, 0)), mode="constant", constant_values=0.0)
    cumsum = np.cumsum(padded, axis=1)
    cumsum_sq = np.cumsum(padded * padded, axis=1)
    rolling_sum = cumsum[:, rolling_win:] - cumsum[:, :-rolling_win]
    rolling_sum_sq = cumsum_sq[:, rolling_win:] - cumsum_sq[:, :-rolling_win]
    return (rolling_sum_sq - rolling_sum * rolling_sum / rolling_win) / (rolling_win - 1)


def _sample_std(values: np.ndarray) -> np.ndarray:
    if values.shape[1] <= 1:
        return np.full(len(values), np.nan)
    return values.std(axis=1, ddof=1)


@njit(cache=True, nogil=True)
def _run_duration(mask: np.ndarray, dt: float, *, median: bool) -> np.ndarray:
    durations = np.zeros(len(mask), dtype=np.float64)
    run_lengths = np.empty(mask.shape[1], dtype=np.int64)
    for row in range(len(mask)):
        n_runs = 0
        length = 0
        for active in mask[row]:
            if active:
                length += 1
            elif length:
                run_lengths[n_runs] = length
                n_runs += 1
                length = 0
        if length:
            run_lengths[n_runs] = length
            n_runs += 1
        if n_runs:
            runs = run_lengths[:n_runs]
            durations[row] = (np.median(runs) if median else np.max(runs)) * dt
    return durations


def _batched_corrcoef(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    first_centered = first - np.mean(first, axis=1, keepdims=True)
    second_centered = second - np.mean(second, axis=1, keepdims=True)
    numerator = np.sum(first_centered * second_centered, axis=1)
    denominator = np.sqrt(
        np.sum(first_centered * first_centered, axis=1) * np.sum(second_centered * second_centered, axis=1)
    )
    result = np.full(first.shape[0], np.nan, dtype=np.float64)
    np.divide(numerator, denominator, out=result, where=denominator != 0)
    return result


def _batched_coherence_mean(first_spectrum: np.ndarray, second_spectrum: np.ndarray) -> np.ndarray:
    numerator = np.abs(first_spectrum.conj() * second_spectrum) ** 2
    denominator = np.abs(first_spectrum) ** 2 * np.abs(second_spectrum) ** 2
    coherence = np.full_like(numerator, np.nan)
    np.divide(numerator, denominator, out=coherence, where=denominator != 0)
    return np.mean(coherence, axis=1)


@lru_cache(maxsize=None)  # noqa: UP033 - Use the Python 3.8-compatible spelling.
def _welch_frequencies_and_window(n_values: int, fs: float) -> tuple[np.ndarray, np.ndarray, float]:
    window = get_window("hann", n_values)
    scale = 1.0 / (fs * np.sum(window * window))
    return rfftfreq(n_values, 1.0 / fs), window, scale


def _welch_fft(values: np.ndarray, fs: float) -> np.ndarray:
    _, window, _ = _welch_frequencies_and_window(values.shape[1], fs)
    detrended = values - np.mean(values, axis=1, keepdims=True, dtype=np.float64)
    return rfft(detrended * window, axis=1, workers=1)


def _one_sided_power(raw: np.ndarray, n_samples: int, fs: float) -> np.ndarray:
    _, _, scale = _welch_frequencies_and_window(n_samples, fs)
    power = raw * scale
    # DC and the Nyquist bin (even lengths only) have no negative-frequency counterpart.
    power[:, 1 : (n_samples + 1) // 2] *= 2.0
    return power


def _batched_welch(values: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    spectrum = _welch_fft(values, fs)
    frequencies, _, _ = _welch_frequencies_and_window(values.shape[1], fs)
    return frequencies, _one_sided_power(np.real(spectrum * spectrum.conj()), values.shape[1], fs)


def _burst_count(values: np.ndarray) -> np.ndarray:
    return np.sum((values[:, 1:-1] > values[:, :-2]) & (values[:, 1:-1] > values[:, 2:]), axis=1)


# Reduced 79-feature set covering 90% cumulative SHAP importance from the original 230 Megaritis features.
# Default feature selection for `WtdMegaritisXGBoost.PredefinedParameters.sustain_weartime`.
REDUCED_FEATURE_SET = (
    "acc_pa_std",
    "gyr_ml_spectral_centroid",
    "gyr_is_spectral_centroid",
    "time_acc_norm_to_dominant_ratio",
    "gyr_ml_lf_power",
    "gyr_ml_spectral_slope",
    "acc_pa_spectral_centroid",
    "gyr_is_spectral_slope",
    "gyr_pa_mean",
    "acc_is_jerk_mean",
    "gyr_is_std",
    "gyr_is_gyr_pa_energy_ratio",
    "gyr_ml_mean",
    "acc_is_mean",
    "axis_dominance_ratio",
    "gyr_pa_rms",
    "gyr_ml_iqr",
    "acc_is_min",
    "acc_pa_rms",
    "acc_is_acc_pa_psd_ratio",
    "acc_is_median",
    "acc_jerk_std_norm",
    "gyr_is_mean",
    "gyr_ml_lf_hf_ratio",
    "acc_is_max",
    "acc_norm_spectral_centroid",
    "gyr_ml_gyr_pa_energy_ratio",
    "acc_pa_median",
    "acc_pa_second_peak_freq",
    "acc_is_spectral_slope",
    "acc_is_acc_ml_psd_ratio",
    "gyr_is_perm_entropy",
    "gyr_is_gyr_pa_psd_ratio",
    "moving_range_mean_norm",
    "acc_norm_dom_freq",
    "gyr_pa_jerk_mean",
    "acc_is_perm_entropy",
    "acc_ml_mean",
    "gyr_is_jerk_mean",
    "acc_jerk_rms_norm",
    "acc_pa_dom_freq",
    "acc_norm_median",
    "gyr_is_kurtosis",
    "acc_ml_median",
    "gyr_pa_iqr",
    "acc_ml_perm_entropy",
    "acc_pa_mean",
    "acc_jerk_peak_norm",
    "acc_ml_acc_pa_energy_ratio",
    "gyr_norm_spectral_slope",
    "gyr_is_gyr_ml_energy_ratio",
    "acc_pa_max",
    "gyr_is_zcr",
    "acc_pa_perm_entropy",
    "acc_is_acc_ml_energy_ratio",
    "gyr_is_jerk_rms",
    "acc_norm_second_peak_freq",
    "acc_is_jerk_std",
    "gyr_norm_skew",
    "acc_ml_spectral_slope",
    "acc_pa_min",
    "acc_norm_mean",
    "acc_pa_psd_total",
    "acc_pa_third_peak_freq",
    "burst_count_norm",
    "acc_is_zcr",
    "acc_norm_rms",
    "gyr_pa_zcr",
    "acc_ml_rms",
    "acc_pa_spectral_slope",
    "acc_norm_spectral_slope",
    "gyr_ml_jerk_rms",
    "gyr_ml_gyr_pa_psd_ratio",
    "gyr_pa_spectral_entropy",
    "time_gyr_norm_to_dominant_ratio",
    "acc_ml_acc_pa_psd_ratio",
    "gyr_ml_dom_freq",
    "gyr_is_rms",
    "gyr_norm_perm_entropy",
)


_AXES = {"acc": ("acc_is", "acc_ml", "acc_pa"), "gyr": ("gyr_is", "gyr_ml", "gyr_pa")}


def _sensor_values(frame: pd.DataFrame) -> np.ndarray:
    """Keep the recording in its native dtype and map nullable sensors to NaN."""
    if any(dtype.kind == "O" or isinstance(dtype, pd.api.extensions.ExtensionDtype) for dtype in frame.dtypes):
        dtype = np.float32 if all(dtype == pd.Float32Dtype() for dtype in frame.dtypes) else np.float64
        return frame.to_numpy(dtype=dtype, copy=False, na_value=np.nan)
    return frame.to_numpy(copy=False)


def _windowed_sensor_arrays(
    data: pd.DataFrame | np.ndarray,
    starts: np.ndarray,
    window_samples: int,
    *,
    allow_sensor_frame: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Build window views in ``BF_SENSOR_COLS`` (or ``SF_SENSOR_COLS`` when allowed) order."""
    if isinstance(data, pd.DataFrame):
        if allow_sensor_frame:
            frame = get_frame_definition(data, ["sensor", "body"])
            cols = SF_SENSOR_COLS if frame == "sensor" else BF_SENSOR_COLS
        else:
            cols = BF_SENSOR_COLS
        sensor_values = _sensor_values(data.loc[:, cols])
    else:
        sensor_values = np.asarray(data)
        if sensor_values.ndim != 2 or sensor_values.shape[1] != len(BF_SENSOR_COLS):
            raise ValueError(
                f"Expected a 2D array with {len(BF_SENSOR_COLS)} columns in {BF_SENSOR_COLS} order, "
                f"got shape {sensor_values.shape}."
            )

    step = int(starts[1] - starts[0]) if len(starts) > 1 else 1
    if (
        starts[0] >= 0
        and starts[-1] + window_samples <= len(sensor_values)
        and step > 0
        and np.all(np.diff(starts) == step)
    ):
        windows = np.lib.stride_tricks.sliding_window_view(sensor_values, window_samples, axis=0)
        windows = windows[starts[0] : starts[-1] + 1 : step].transpose(0, 2, 1)
    else:
        windows = sensor_values[starts[:, None] + np.arange(window_samples)]
    return windows[:, :, :3], windows[:, :, 3:]


_T = TypeVar("_T")
_LF_BAND = (0.0, 0.5)
_NOISE_FLOOR = 0.05
_NEAR_ZERO_THR = 0.02
_ROLLING_WIN = 10
_ZERO_VAR_TOL = 1e-14
_ROUND_DECIMALS = 8


class _Batch(TypedDict):
    """Plain dict holding one float64 IMU chunk, sampling rate, and its lazy cache."""

    acc: np.ndarray
    gyr: np.ndarray
    fs: float
    cache: dict[tuple, Any]


def _make_batch(acc: np.ndarray, gyr: np.ndarray, *, fs: float) -> _Batch:
    # Promote only this chunk, keeping the full recording in its native dtype.
    # Float64 cannot restore precision lost in float32 storage; it reduces
    # catastrophic cancellation and rounding during mean subtraction, variance,
    # IQR, moments, norms, and 3D rotations.
    return {
        "acc": np.asarray(acc, dtype=np.float64),
        "gyr": np.asarray(gyr, dtype=np.float64),
        "fs": fs,
        "cache": {},
    }


def _cached(func: Callable[..., _T]) -> Callable[..., _T]:
    """Cache by function and positional arguments for the lifetime of one batch dict."""

    @wraps(func)
    def get(batch: _Batch, *args: str) -> _T:
        key = (func, *args)
        cache = batch["cache"]
        if key not in cache:
            cache[key] = func(batch, *args)
        return cache[key]

    return get


def _triad(batch: _Batch, sensor: str) -> np.ndarray:
    return batch["acc"] if sensor == "acc" else batch["gyr"]


@_cached
def _channel(batch: _Batch, name: str) -> np.ndarray:
    sensor, axis = name.split("_")
    values = _triad(batch, sensor)
    if axis == "norm":
        return _vector_norm(values)
    return values[:, :, _AXES[sensor].index(name)]


@_cached
def _time_stats(batch: _Batch, name: str) -> _TimeStatistics:
    return _batched_time_statistics(_channel(batch, name))


@_cached
def _jerk(batch: _Batch, name: str) -> np.ndarray:
    values = _channel(batch, name)
    if values.shape[1] == 1:
        return np.full_like(values, np.nan)
    return np.diff(values, axis=1) * batch["fs"]


@_cached
def _abs_sum(batch: _Batch, name: str) -> np.ndarray:
    return np.abs(_channel(batch, name)).sum(axis=1)


@_cached
def _rfft_sum(batch: _Batch, name: str) -> np.ndarray:
    return np.abs(rfft(_channel(batch, name), axis=1, workers=1)).sum(axis=1)


@_cached
def _axis_energy(batch: _Batch, sensor: str) -> np.ndarray:
    return np.column_stack([_time_stats(batch, axis).mean_square for axis in _AXES[sensor]])


@_cached
def _dominant_ratio(batch: _Batch, sensor: str) -> np.ndarray:
    dominant = _axis_energy(batch, sensor).argmax(axis=1)
    means = np.column_stack([_time_stats(batch, axis).mean for axis in _AXES[sensor]])
    return _time_stats(batch, f"{sensor}_norm").mean / (means[np.arange(len(means)), dominant] + 1e-12)


@_cached
def _gyr_active(batch: _Batch) -> np.ndarray:
    return np.mean(_channel(batch, "gyr_norm") > _NOISE_FLOOR, axis=1)


@_cached
def _frequencies(batch: _Batch) -> np.ndarray:
    return _welch_frequencies_and_window(batch["acc"].shape[1], batch["fs"])[0]


@_cached
def _spectrum(batch: _Batch, name: str) -> np.ndarray:
    return _welch_fft(_channel(batch, name), batch["fs"])


@_cached
def _welch(batch: _Batch, name: str) -> np.ndarray:
    spectrum = _spectrum(batch, name)
    return _one_sided_power(np.real(spectrum * spectrum.conj()), batch["acc"].shape[1], batch["fs"])


@_cached
def _lf_power(batch: _Batch, name: str) -> np.ndarray:
    low, high = _LF_BAND
    freqs = _frequencies(batch)
    return _welch(batch, name)[:, (freqs >= low) & (freqs <= high)].sum(axis=1)


@_cached
def _peaks(batch: _Batch, name: str) -> np.ndarray:
    return _batched_top_peak_freqs(_frequencies(batch), _welch(batch, name), 3)


@_cached
def _psd_stats(batch: _Batch, name: str) -> _TimeStatistics:
    return _batched_time_statistics(_welch(batch, name))


@_cached
def _mean(batch: _Batch, sensor: str) -> np.ndarray:
    return _triad(batch, sensor).mean(axis=1)


@_cached
def _centered(batch: _Batch, sensor: str) -> np.ndarray:
    return _triad(batch, sensor) - _mean(batch, sensor)[:, None, :]


@_cached
def _up(batch: _Batch) -> np.ndarray:
    mean = _mean(batch, "acc")
    norm = np.linalg.norm(mean, axis=1, keepdims=True)
    return np.divide(mean, norm, out=np.zeros_like(mean), where=norm > _ZERO_VAR_TOL)


@_cached
def _spectrum_3d(batch: _Batch, sensor: str) -> np.ndarray:
    centered = _centered(batch, sensor)
    _, window, _ = _welch_frequencies_and_window(centered.shape[1], batch["fs"])
    return rfft(centered * window[None, :, None], axis=1, workers=1)


@_cached
def _vertical_spectrum(batch: _Batch, sensor: str) -> np.ndarray:
    return np.einsum("wfc,wc->wf", _spectrum_3d(batch, sensor), _up(batch))


@_cached
def _rot3d_power(batch: _Batch, name: str) -> np.ndarray:
    sensor, component = name.split("_")
    spectrum = _spectrum_3d(batch, sensor)
    if component == "3d":
        raw = (spectrum.real**2 + spectrum.imag**2).sum(axis=2)
    elif component == "vert":
        vertical = _vertical_spectrum(batch, sensor)
        raw = vertical.real**2 + vertical.imag**2
    else:
        # Project onto the horizontal plane before squaring to avoid cancellation
        # when motion is parallel to gravity.
        horizontal = spectrum - _vertical_spectrum(batch, sensor)[:, :, None] * _up(batch)[:, None, :]
        raw = (horizontal.real**2 + horizontal.imag**2).sum(axis=2)
    power = _one_sided_power(raw, batch["acc"].shape[1], batch["fs"])
    return np.where(power > _ZERO_VAR_TOL, power, 0.0)


@_cached
def _rot3d_lf_power(batch: _Batch, name: str) -> np.ndarray:
    freq = _frequencies(batch)
    return _rot3d_power(batch, name)[:, (freq > 0) & (freq <= 0.5)].sum(axis=1)


def _rot3d_lf_hf_ratio(batch: _Batch, name: str) -> np.ndarray:
    high = _rot3d_power(batch, name)[:, _frequencies(batch) > 0.5].sum(axis=1)
    return _safe_divide(_rot3d_lf_power(batch, name), high)


@_cached
def _pw_norm(batch: _Batch, sensor: str) -> np.ndarray:
    return _channel(batch, f"{sensor}_norm").round(_ROUND_DECIMALS)


@_cached
def _pw_welch(batch: _Batch, sensor: str) -> np.ndarray:
    _, power = _batched_welch(_pw_norm(batch, sensor), batch["fs"])
    return np.where(power > _ZERO_VAR_TOL, power, 0.0)


@_cached
def _acc_gyr_cos(batch: _Batch) -> np.ndarray:
    dot = np.einsum("wnc,wnc->wn", batch["acc"], batch["gyr"])
    return _safe_divide(dot, _channel(batch, "acc_norm") * _channel(batch, "gyr_norm")).round(_ROUND_DECIMALS) + 0.0


@_cached
def _vertical(batch: _Batch, sensor: str) -> np.ndarray:
    values = _centered(batch, "acc") if sensor == "acc" else batch["gyr"]
    # Canonicalize -0.0 to +0.0 so sign-bit zero-crossing counts stay rotation-invariant.
    return np.einsum("wnc,wc->wn", values, _up(batch)).round(_ROUND_DECIMALS) + 0.0


def _horizontal(batch: _Batch, sensor: str) -> np.ndarray:
    values = _centered(batch, "acc") if sensor == "acc" else batch["gyr"]
    horizontal = values - _vertical(batch, sensor)[:, :, None] * _up(batch)[:, None, :]
    return _vector_norm(horizontal).round(_ROUND_DECIMALS)


@_cached
def _centered_norm(batch: _Batch, sensor: str) -> np.ndarray:
    return _vector_norm(_centered(batch, sensor)).round(_ROUND_DECIMALS)


def _std(values: np.ndarray) -> np.ndarray:
    return values.std(axis=1, ddof=1 if values.shape[1] > 1 else 0)


def _jerk_1d_or_3d(values: np.ndarray, fs: float) -> np.ndarray:
    if values.shape[1] == 1:
        return np.zeros_like(values)
    return np.diff(values, axis=1) * fs


@_cached
def _vector_jerk(batch: _Batch, sensor: str) -> np.ndarray:
    return _vector_norm(_jerk_1d_or_3d(_triad(batch, sensor), batch["fs"])).round(_ROUND_DECIMALS)


@_cached
def _centered_energy(batch: _Batch, sensor: str) -> np.ndarray:
    centered = _centered(batch, sensor)
    return np.einsum("wnc,wnc->w", centered, centered)


def _vector_autocorr(batch: _Batch, sensor: str, lag_s: float) -> np.ndarray:
    """Compute exact O(3)-invariant 3D vector lag-k autocorrelation."""
    lag = max(1, round(lag_s * batch["fs"]))
    centered = _centered(batch, sensor)
    n_samples = centered.shape[1]
    if lag >= n_samples:
        return np.zeros(centered.shape[0], dtype=np.float64)
    energy = _centered_energy(batch, sensor)
    num = np.einsum("wnc,wnc->w", centered[:, :-lag], centered[:, lag:])
    scale = energy * ((n_samples - lag) / n_samples)
    out = np.zeros(centered.shape[0], dtype=np.float64)
    np.divide(num, scale, out=out, where=scale > _ZERO_VAR_TOL)
    return out


@_cached
def _blocks(batch: _Batch, sensor: str) -> list[np.ndarray]:
    values = _triad(batch, sensor)
    return np.array_split(values, min(5, values.shape[1]), axis=1)


@_cached
def _block_means(batch: _Batch, sensor: str) -> np.ndarray:
    return np.stack([block.mean(axis=1) for block in _blocks(batch, sensor)], axis=1)


def _block_f_ratio(batch: _Batch, sensor: str) -> np.ndarray:
    means = _block_means(batch, sensor)
    between = ((means - _mean(batch, sensor)[:, None, :]) ** 2).sum(axis=2).mean(axis=1)
    within = np.mean(
        [
            ((block - means[:, i : i + 1, :]) ** 2).sum(axis=2).mean(axis=1)
            for i, block in enumerate(_blocks(batch, sensor))
        ],
        axis=0,
    )
    return _safe_divide(between, np.where(within > _ZERO_VAR_TOL, within, 0.0))


def _max_tilt(batch: _Batch) -> np.ndarray:
    means = _block_means(batch, "acc")
    block_up = means / np.maximum(np.linalg.norm(means, axis=2, keepdims=True), 1e-12)
    block_cos = np.clip(np.einsum("wbc,wc->wb", block_up, _up(batch)), -1.0, 1.0)
    return np.arccos(block_cos).max(axis=1).round(_ROUND_DECIMALS)


@_cached
def _cov(batch: _Batch, sensor: str) -> np.ndarray:
    centered = _centered(batch, sensor)
    return centered.swapaxes(1, 2) @ centered / centered.shape[1]


@_cached
def _cov_eigs(batch: _Batch, sensor: str) -> np.ndarray:
    cov = _cov(batch, sensor)
    valid = np.isfinite(cov).all(axis=(1, 2))
    eigs = np.full((len(cov), 3), np.nan)
    eigs[valid] = np.linalg.eigvalsh(cov[valid]).clip(min=0.0)
    return eigs[:, ::-1]


def _eig_dominance(batch: _Batch, sensor: str) -> np.ndarray:
    eigs = _cov_eigs(batch, sensor)
    trace = eigs.sum(axis=1)
    return _safe_divide(eigs[:, 0], np.where(trace > _ZERO_VAR_TOL, trace, 0.0))


def _vert_var_frac(batch: _Batch, sensor: str) -> np.ndarray:
    variance = np.einsum("wi,wij,wj->w", _up(batch), _cov(batch, sensor), _up(batch)).clip(min=0.0)
    trace = _cov_eigs(batch, sensor).sum(axis=1)
    return _safe_divide(variance, np.where(trace > _ZERO_VAR_TOL, trace, 0.0))


def _ag_cov_norm_frob(batch: _Batch) -> np.ndarray:
    cov_ag = _centered(batch, "acc").swapaxes(1, 2) @ _centered(batch, "gyr") / batch["acc"].shape[1]
    ag_frob = np.sqrt(np.einsum("wij,wij->w", cov_ag, cov_ag))
    acc_trace = _cov(batch, "acc").trace(axis1=1, axis2=2).clip(min=0.0)
    gyr_trace = _cov(batch, "gyr").trace(axis1=1, axis2=2).clip(min=0.0)
    product = acc_trace * gyr_trace
    return _safe_divide(ag_frob, np.where(product > _ZERO_VAR_TOL**2, np.sqrt(product), 0.0))


_FeatureExtractor = Callable[[_Batch], np.ndarray]


class _FeatureSpec(NamedTuple):
    """Single feature entry pairing its lazy calculator with orientation-invariance metadata."""

    compute: _FeatureExtractor
    is_orientation_invariant: bool


def _time_feature_specs(name: str) -> dict[str, _FeatureSpec]:
    sensor, axis = name.split("_")
    is_invariant = axis == "norm"
    jerk = f"{sensor}_jerk" if is_invariant else f"{name}_jerk"
    suffix = "_norm" if is_invariant else ""

    def spec(fn: _FeatureExtractor) -> _FeatureSpec:
        return _FeatureSpec(fn, is_orientation_invariant=is_invariant)

    features: dict[str, _FeatureSpec] = {
        f"{name}_mean": spec(lambda b: _time_stats(b, name).mean),
        f"{name}_std": spec(lambda b: _time_stats(b, name).std),
        f"{name}_rms": spec(lambda b: _time_stats(b, name).rms),
        f"{name}_skew": spec(lambda b: _time_stats(b, name).skew),
        f"{name}_kurtosis": spec(lambda b: _time_stats(b, name).kurtosis),
        f"{name}_range": spec(lambda b: _time_stats(b, name).maximum - _time_stats(b, name).minimum),
        f"{name}_iqr": spec(lambda b: _batched_iqr(_channel(b, name))),
        f"{jerk}_rms{suffix}": spec(lambda b: _batched_rms(_jerk(b, name))),
        f"{jerk}_peak{suffix}": spec(lambda b: np.abs(_jerk(b, name)).max(axis=1)),
    }
    if not is_invariant:
        features[f"{name}_zcr"] = spec(lambda b: _batched_zero_crossing_rate(_channel(b, name)))
        features[f"{name}_jerk_mean"] = spec(lambda b: np.abs(_jerk(b, name)).mean(axis=1))
    if sensor == "acc":
        features[f"{name}_median"] = spec(lambda b: np.median(_channel(b, name), axis=1))
        features[f"{name}_min"] = spec(lambda b: _time_stats(b, name).minimum)
        features[f"{name}_max"] = spec(lambda b: _time_stats(b, name).maximum)
        features[f"{jerk}_std{suffix}"] = spec(lambda b: _sample_std(_jerk(b, name)))
    return features


def _spectral_feature_specs(name: str) -> dict[str, _FeatureSpec]:
    is_invariant = name.endswith("_norm")

    def spec(fn: _FeatureExtractor) -> _FeatureSpec:
        return _FeatureSpec(fn, is_orientation_invariant=is_invariant)

    return {
        f"{name}_psd_total": spec(lambda b: _welch(b, name).sum(axis=1)),
        f"{name}_lf_power": spec(lambda b: _lf_power(b, name)),
        f"{name}_lf_hf_ratio": spec(
            lambda b: _safe_divide(_lf_power(b, name), _welch(b, name)[:, _frequencies(b) > _LF_BAND[1]].sum(axis=1))
        ),
        f"{name}_dom_freq": spec(lambda b: _peaks(b, name)[:, 0]),
        f"{name}_second_peak_freq": spec(lambda b: _peaks(b, name)[:, 1]),
        f"{name}_third_peak_freq": spec(lambda b: _peaks(b, name)[:, 2]),
        f"{name}_spectral_centroid": spec(lambda b: _batched_spectral_centroid(_frequencies(b), _welch(b, name))),
        f"{name}_spectral_entropy": spec(lambda b: _batched_spectral_entropy(_welch(b, name))),
        f"{name}_spectral_skewness": spec(lambda b: _psd_stats(b, name).skew),
        f"{name}_spectral_kurtosis": spec(lambda b: _psd_stats(b, name).kurtosis),
        f"{name}_spectral_slope": spec(lambda b: _batched_spectral_slope(_frequencies(b), _welch(b, name))),
        f"{name}_perm_entropy": spec(lambda b: _batched_permutation_entropy_order3(_channel(b, name))),
    }


def _pair_feature_specs(first: str, second: str) -> dict[str, _FeatureSpec]:
    return {
        f"{first}_{second}_energy_ratio": _FeatureSpec(
            lambda b: _abs_sum(b, first) / (_abs_sum(b, second) + 1e-12), is_orientation_invariant=False
        ),
        f"{first}_{second}_psd_ratio": _FeatureSpec(
            lambda b: _rfft_sum(b, first) / (_rfft_sum(b, second) + 1e-12), is_orientation_invariant=False
        ),
        f"{first}_{second}_coherence_mean": _FeatureSpec(
            lambda b: _batched_coherence_mean(_spectrum(b, first), _spectrum(b, second)), is_orientation_invariant=False
        ),
    }


def _rot3d_spectral_specs(name: str, *, extended: bool = True) -> dict[str, _FeatureSpec]:
    prefix = f"rot3d_{name}"
    features: dict[str, _FeatureSpec] = {
        f"{prefix}_psd_total": _FeatureSpec(
            lambda b: _rot3d_power(b, name)[:, _frequencies(b) > 0].sum(axis=1), is_orientation_invariant=True
        ),
        f"{prefix}_lf_power": _FeatureSpec(lambda b: _rot3d_lf_power(b, name), is_orientation_invariant=True),
    }
    if extended:
        features[f"{prefix}_mid_power"] = _FeatureSpec(
            lambda b: _rot3d_power(b, name)[:, (_frequencies(b) > 0.5) & (_frequencies(b) <= 5.0)].sum(axis=1),
            is_orientation_invariant=True,
        )
    features[f"{prefix}_spectral_centroid"] = _FeatureSpec(
        lambda b: _batched_spectral_centroid(_frequencies(b), _rot3d_power(b, name)), is_orientation_invariant=True
    )
    if extended:
        features[f"{prefix}_spectral_slope"] = _FeatureSpec(
            lambda b: _batched_spectral_slope(_frequencies(b), _rot3d_power(b, name)), is_orientation_invariant=True
        )
    return features


_FEATURE_SPECS: dict[str, _FeatureSpec] = {
    "pct_above_noise_norm": _FeatureSpec(_gyr_active, is_orientation_invariant=True),
    "duty_cycle_norm": _FeatureSpec(_gyr_active, is_orientation_invariant=True),
    "median_near_zero_duration_norm": _FeatureSpec(
        lambda b: _run_duration(_channel(b, "gyr_norm") < _NEAR_ZERO_THR, 1.0 / b["fs"], median=True),
        is_orientation_invariant=True,
    ),
    "max_near_zero_duration_norm": _FeatureSpec(
        lambda b: _run_duration(_channel(b, "acc_norm") < _NEAR_ZERO_THR, 1.0 / b["fs"], median=False),
        is_orientation_invariant=True,
    ),
    "burst_count_norm": _FeatureSpec(lambda b: _burst_count(_channel(b, "gyr_norm")), is_orientation_invariant=True),
    "rolling_var_mean_norm": _FeatureSpec(
        lambda b: _rolling_variance(_channel(b, "gyr_norm"), _ROLLING_WIN).mean(axis=1),
        is_orientation_invariant=True,
    ),
    "rolling_var_std_norm": _FeatureSpec(
        lambda b: _sample_std(_rolling_variance(_channel(b, "acc_norm"), _ROLLING_WIN)),
        is_orientation_invariant=True,
    ),
    "moving_range_mean_norm": _FeatureSpec(
        lambda b: _batched_moving_range_mean(_channel(b, "gyr_norm"), _ROLLING_WIN),
        is_orientation_invariant=True,
    ),
    "corr_is_ml": _FeatureSpec(
        lambda b: _batched_corrcoef(_channel(b, "gyr_is"), _channel(b, "gyr_ml")), is_orientation_invariant=False
    ),
    "corr_is_pa": _FeatureSpec(
        lambda b: _batched_corrcoef(_channel(b, "gyr_is"), _channel(b, "gyr_pa")), is_orientation_invariant=False
    ),
    "corr_ml_pa": _FeatureSpec(
        lambda b: _batched_corrcoef(_channel(b, "gyr_ml"), _channel(b, "gyr_pa")), is_orientation_invariant=False
    ),
    "axis_dominance_ratio": _FeatureSpec(
        lambda b: _safe_divide(_axis_energy(b, "gyr").max(axis=1), _axis_energy(b, "gyr").sum(axis=1)),
        is_orientation_invariant=False,
    ),
    "time_gyr_norm_to_dominant_ratio": _FeatureSpec(
        lambda b: _dominant_ratio(b, "gyr"), is_orientation_invariant=False
    ),
    "freq_gyr_norm_to_dominant_ratio": _FeatureSpec(
        lambda b: _dominant_ratio(b, "gyr"), is_orientation_invariant=False
    ),
    "time_acc_norm_to_dominant_ratio": _FeatureSpec(
        lambda b: _dominant_ratio(b, "acc"), is_orientation_invariant=False
    ),
    "freq_acc_norm_to_dominant_ratio": _FeatureSpec(
        lambda b: _dominant_ratio(b, "acc"), is_orientation_invariant=False
    ),
    # 3D gravity-frame and pointwise orientation-invariant features (order matches packaged model).
    **_rot3d_spectral_specs("gyr_3d"),
    **_rot3d_spectral_specs("gyr_horiz"),
    **_rot3d_spectral_specs("acc_3d"),
    **_rot3d_spectral_specs("acc_vert"),
    **_rot3d_spectral_specs("gyr_vert", extended=False),
    **_rot3d_spectral_specs("acc_horiz", extended=False),
    "rot3d_gyr_3d_lf_hf_ratio": _FeatureSpec(lambda b: _rot3d_lf_hf_ratio(b, "gyr_3d"), is_orientation_invariant=True),
    "rot3d_gyr_horiz_lf_hf_ratio": _FeatureSpec(
        lambda b: _rot3d_lf_hf_ratio(b, "gyr_horiz"), is_orientation_invariant=True
    ),
    "rot3d_acc_3d_lf_hf_ratio": _FeatureSpec(lambda b: _rot3d_lf_hf_ratio(b, "acc_3d"), is_orientation_invariant=True),
    "rot3d_gyr_3d_spectral_entropy": _FeatureSpec(
        lambda b: _batched_spectral_entropy(_rot3d_power(b, "gyr_3d")), is_orientation_invariant=True
    ),
    "rot3d_gyr_3d_dom_freq": _FeatureSpec(
        lambda b: _batched_top_peak_freqs(_frequencies(b), _rot3d_power(b, "gyr_3d"), 1)[:, 0],
        is_orientation_invariant=True,
    ),
    "rot3d_acc_3d_spectral_entropy": _FeatureSpec(
        lambda b: _batched_spectral_entropy(_rot3d_power(b, "acc_3d")), is_orientation_invariant=True
    ),
    "rot3d_acc_3d_dom_freq": _FeatureSpec(
        lambda b: _batched_top_peak_freqs(_frequencies(b), _rot3d_power(b, "acc_3d"), 1)[:, 0],
        is_orientation_invariant=True,
    ),
    "pw_acc_norm_mean": _FeatureSpec(lambda b: _pw_norm(b, "acc").mean(axis=1), is_orientation_invariant=True),
    "pw_acc_norm_std": _FeatureSpec(lambda b: _sample_std(_pw_norm(b, "acc")), is_orientation_invariant=True),
    "pw_acc_norm_iqr": _FeatureSpec(lambda b: _batched_iqr(_pw_norm(b, "acc")), is_orientation_invariant=True),
    "pw_acc_norm_jerk_rms": _FeatureSpec(
        lambda b: _batched_rms(_jerk_1d_or_3d(_pw_norm(b, "acc"), b["fs"])), is_orientation_invariant=True
    ),
    "pw_acc_norm_spectral_centroid": _FeatureSpec(
        lambda b: _batched_spectral_centroid(_frequencies(b), _pw_welch(b, "acc")), is_orientation_invariant=True
    ),
    "pw_acc_norm_spectral_slope": _FeatureSpec(
        lambda b: _batched_spectral_slope(_frequencies(b), _pw_welch(b, "acc")), is_orientation_invariant=True
    ),
    "pw_acc_norm_spectral_entropy": _FeatureSpec(
        lambda b: _batched_spectral_entropy(_pw_welch(b, "acc")), is_orientation_invariant=True
    ),
    "pw_acc_norm_perm_entropy": _FeatureSpec(
        lambda b: _batched_permutation_entropy_order3(_pw_norm(b, "acc")), is_orientation_invariant=True
    ),
    "pw_gyr_norm_mean": _FeatureSpec(lambda b: _pw_norm(b, "gyr").mean(axis=1), is_orientation_invariant=True),
    "pw_gyr_norm_moving_range_mean": _FeatureSpec(
        lambda b: _batched_moving_range_mean(_pw_norm(b, "gyr"), max(2, round(0.1 * b["fs"]))),
        is_orientation_invariant=True,
    ),
    "pw_gyr_norm_lf_power": _FeatureSpec(
        lambda b: _pw_welch(b, "gyr")[:, (_frequencies(b) > 0) & (_frequencies(b) <= 0.5)].sum(axis=1),
        is_orientation_invariant=True,
    ),
    "pw_gyr_norm_burst_count": _FeatureSpec(
        lambda b: _burst_count(_pw_norm(b, "gyr")).astype(np.float64), is_orientation_invariant=True
    ),
    "pw_gyr_norm_perm_entropy": _FeatureSpec(
        lambda b: _batched_permutation_entropy_order3(_pw_norm(b, "gyr")), is_orientation_invariant=True
    ),
    "pw_acc_gyr_cos_iqr": _FeatureSpec(lambda b: _batched_iqr(_acc_gyr_cos(b)), is_orientation_invariant=True),
    "pw_acc_gyr_cos_range": _FeatureSpec(lambda b: np.ptp(_acc_gyr_cos(b), axis=1), is_orientation_invariant=True),
    "rot3d_acc_dyn_std": _FeatureSpec(lambda b: _std(_centered_norm(b, "acc")), is_orientation_invariant=True),
    "rot3d_acc_horiz_std": _FeatureSpec(lambda b: _std(_horizontal(b, "acc")), is_orientation_invariant=True),
    "rot3d_acc_vert_std": _FeatureSpec(lambda b: _std(_vertical(b, "acc")), is_orientation_invariant=True),
    "rot3d_acc_vert_zcr": _FeatureSpec(
        lambda b: _batched_zero_crossing_rate(_vertical(b, "acc")), is_orientation_invariant=True
    ),
    "rot3d_acc_vert_perm_entropy": _FeatureSpec(
        lambda b: _batched_permutation_entropy_order3(_vertical(b, "acc")), is_orientation_invariant=True
    ),
    "rot3d_gyr_cen_std": _FeatureSpec(lambda b: _std(_centered_norm(b, "gyr")), is_orientation_invariant=True),
    "rot3d_gyr_cen_pct_above_noise": _FeatureSpec(
        lambda b: np.mean(_centered_norm(b, "gyr") > _NOISE_FLOOR, axis=1), is_orientation_invariant=True
    ),
    "rot3d_gyr_cen_perm_entropy": _FeatureSpec(
        lambda b: _batched_permutation_entropy_order3(_centered_norm(b, "gyr")), is_orientation_invariant=True
    ),
    "rot3d_gyr_horiz_std": _FeatureSpec(lambda b: _std(_horizontal(b, "gyr")), is_orientation_invariant=True),
    "rot3d_acc_vec_jerk_rms": _FeatureSpec(
        lambda b: _batched_rms(_vector_jerk(b, "acc")), is_orientation_invariant=True
    ),
    "rot3d_acc_vec_jerk_peak": _FeatureSpec(
        lambda b: _vector_jerk(b, "acc").max(axis=1), is_orientation_invariant=True
    ),
    "rot3d_gyr_vec_jerk_rms": _FeatureSpec(
        lambda b: _batched_rms(_vector_jerk(b, "gyr")), is_orientation_invariant=True
    ),
    "rot3d_acc_ac_001": _FeatureSpec(lambda b: _vector_autocorr(b, "acc", 0.01), is_orientation_invariant=True),
    "rot3d_acc_ac_005": _FeatureSpec(lambda b: _vector_autocorr(b, "acc", 0.05), is_orientation_invariant=True),
    "rot3d_gyr_ac_001": _FeatureSpec(lambda b: _vector_autocorr(b, "gyr", 0.01), is_orientation_invariant=True),
    "rot3d_gyr_ac_005": _FeatureSpec(lambda b: _vector_autocorr(b, "gyr", 0.05), is_orientation_invariant=True),
    "rot3d_acc_block_f_ratio": _FeatureSpec(lambda b: _block_f_ratio(b, "acc"), is_orientation_invariant=True),
    "rot3d_acc_block_max_tilt": _FeatureSpec(_max_tilt, is_orientation_invariant=True),
    "rot3d_gyr_block_f_ratio": _FeatureSpec(lambda b: _block_f_ratio(b, "gyr"), is_orientation_invariant=True),
    "rot3d_gyr_block_mean_drift": _FeatureSpec(
        lambda b: np.linalg.norm(_block_means(b, "gyr") - _mean(b, "gyr")[:, None, :], axis=2).mean(axis=1),
        is_orientation_invariant=True,
    ),
    "rot3d_acc_eig_dominance": _FeatureSpec(lambda b: _eig_dominance(b, "acc"), is_orientation_invariant=True),
    "rot3d_gyr_eig_dominance": _FeatureSpec(lambda b: _eig_dominance(b, "gyr"), is_orientation_invariant=True),
    "rot3d_acc_vert_var_frac": _FeatureSpec(lambda b: _vert_var_frac(b, "acc"), is_orientation_invariant=True),
    "rot3d_gyr_vert_var_frac": _FeatureSpec(lambda b: _vert_var_frac(b, "gyr"), is_orientation_invariant=True),
    "rot3d_gyr_resultant_ratio": _FeatureSpec(
        lambda b: _safe_divide(np.linalg.norm(_mean(b, "gyr"), axis=1), _channel(b, "gyr_norm").mean(axis=1)),
        is_orientation_invariant=True,
    ),
    "rot3d_ag_cov_norm_frob": _FeatureSpec(_ag_cov_norm_frob, is_orientation_invariant=True),
}
for _sensor, _axes in _AXES.items():
    for _name in (*_axes, f"{_sensor}_norm"):
        _FEATURE_SPECS.update(_time_feature_specs(_name))
        _FEATURE_SPECS.update(_spectral_feature_specs(_name))
    for _first, _second in combinations(_axes, 2):
        _FEATURE_SPECS.update(_pair_feature_specs(_first, _second))

FULL_FEATURE_SET = tuple(_FEATURE_SPECS)
ORIENTATION_INVARIANT_FEATURE_SET = tuple(name for name in _FEATURE_SPECS if name.startswith(("rot3d_", "pw_")))


def orientation_dependent_features(feature_names: Sequence[str]) -> tuple[str, ...]:
    """Return the subset of ``feature_names`` that depend on sensor orientation."""
    unknown = set(feature_names) - _FEATURE_SPECS.keys()
    if unknown:
        raise ValueError(f"Unsupported XGBoost feature(s): {sorted(unknown)}")
    return tuple(name for name in feature_names if not _FEATURE_SPECS[name].is_orientation_invariant)


def extract_features_batched(
    df: pd.DataFrame | np.ndarray,
    window_start_end: np.ndarray,
    *,
    fs: float,
    feature_names: Sequence[str],
) -> pd.DataFrame:
    """Extract any subset or mix of supported XGBoost wear-time features."""
    requested = tuple(feature_names)
    unknown = set(requested) - _FEATURE_SPECS.keys()
    if unknown:
        raise ValueError(f"Unsupported XGBoost feature(s): {sorted(unknown)}")
    if len(window_start_end) == 0:
        return pd.DataFrame(columns=list(requested))

    starts = window_start_end[:, 0].astype(np.int64, copy=False)
    window_samples = int(window_start_end[0, 1] - window_start_end[0, 0])
    if not np.all(window_start_end[:, 1] - window_start_end[:, 0] == window_samples):
        raise ValueError("Batched feature extraction requires fixed-size windows.")
    if window_samples != int(5.0 * fs):
        warnings.warn(
            f"Input window duration is {window_samples / fs:.2f}s. "
            f"Model was trained on 5.0s windows. Performance may be affected.",
            UserWarning,
            stacklevel=2,
        )

    allow_sensor_frame = len(orientation_dependent_features(requested)) == 0
    acc_data, gyr_data = _windowed_sensor_arrays(df, starts, window_samples, allow_sensor_frame=allow_sensor_frame)
    batch = _make_batch(acc_data, gyr_data, fs=fs)
    return pd.DataFrame(
        {name: _FEATURE_SPECS[name].compute(batch) for name in requested},
        index=pd.RangeIndex(len(starts)),
    )
