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

from mobgap.consts import BF_ACC_COLS, BF_SENSOR_COLS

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
) -> tuple[np.ndarray, np.ndarray | None]:
    """Build window views in anatomical order, supporting both 6-axis IMU and 3-axis acc-only inputs."""
    if isinstance(data, pd.DataFrame):
        if set(BF_SENSOR_COLS).issubset(data.columns):
            sensor_values = _sensor_values(data.loc[:, BF_SENSOR_COLS])
        elif set(BF_ACC_COLS).issubset(data.columns):
            sensor_values = _sensor_values(data.loc[:, BF_ACC_COLS])
        else:
            missing = set(BF_ACC_COLS) - set(data.columns)
            raise KeyError(f"Missing required body-frame accelerometer column(s): {sorted(missing)}")
    else:
        sensor_values = np.asarray(data)
        if sensor_values.ndim != 2 or sensor_values.shape[1] not in (3, 6):
            raise ValueError(
                f"Expected a 2D sensor array with 3 (acc-only) or 6 (acc+gyr) columns, got shape {sensor_values.shape}."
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
    acc = windows[:, :, :3]
    gyr = windows[:, :, 3:] if windows.shape[2] == 6 else None
    return acc, gyr


_T = TypeVar("_T")
_LF_BAND = (0.0, 0.5)
_NOISE_FLOOR = 0.05
_NEAR_ZERO_THR = 0.02
_ROLLING_WIN = 10
_ZERO_VAR_TOL = 1e-14
_ROUND_DECIMALS = 8
_ANGLE_ZERO_TOL = 1e-10


class _Batch(TypedDict):
    """Plain dict holding one float64 IMU chunk, sampling rate, and its lazy cache."""

    acc: np.ndarray
    gyr: np.ndarray | None
    fs: float
    cache: dict[tuple, Any]


def _make_batch(acc: np.ndarray, gyr: np.ndarray | None, *, fs: float) -> _Batch:
    # Promote only this chunk, keeping the full recording in its native dtype.
    # Float64 cannot restore precision lost in float32 storage; it reduces
    # catastrophic cancellation and rounding during mean subtraction, variance,
    # IQR, moments, norms, and 3D rotations.
    return {
        "acc": np.asarray(acc, dtype=np.float64),
        "gyr": np.asarray(gyr, dtype=np.float64) if gyr is not None else None,
        "fs": fs,
        "cache": {},
    }


def _cached(func: Callable[..., _T]) -> Callable[..., _T]:
    """Cache by function and positional arguments for the lifetime of one batch dict."""

    @wraps(func)
    def get(batch: _Batch, *args: Any) -> _T:
        key = (func, *args)
        cache = batch["cache"]
        if key not in cache:
            cache[key] = func(batch, *args)
        return cache[key]

    return get


def _triad(batch: _Batch, sensor: str) -> np.ndarray:
    if sensor == "acc":
        return batch["acc"]
    gyr = batch["gyr"]
    if gyr is None:
        raise ValueError("Gyroscope data is required for gyroscope-dependent wear-time features.")
    return gyr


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
    return mean / np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-12)


@_cached
def _spectrum_3d(batch: _Batch, sensor: str) -> np.ndarray:
    centered = _centered(batch, sensor)
    _, window, _ = _welch_frequencies_and_window(centered.shape[1], batch["fs"])
    return rfft(centered * window[None, :, None], axis=1, workers=1)


@_cached
def _projected_power(batch: _Batch, sensor: str, component: str) -> np.ndarray:
    spectrum = _spectrum_3d(batch, sensor)
    if component == "3d":
        raw = (spectrum.real**2 + spectrum.imag**2).sum(axis=2)
    else:
        vertical = np.einsum("wfc,wc->wf", spectrum, _up(batch))
        raw = vertical.real**2 + vertical.imag**2
    return _one_sided_power(raw, batch["acc"].shape[1], batch["fs"])


@_cached
def _rot3d_power(batch: _Batch, name: str) -> np.ndarray:
    sensor, component = name.split("_")
    if component == "horiz":
        power = _projected_power(batch, sensor, "3d") - _projected_power(batch, sensor, "vert")
    else:
        power = _projected_power(batch, sensor, component)
    # Suppress rotation roundoff only after subtracting the vertical component.
    return np.where(power > _ZERO_VAR_TOL, power, 0.0)


@_cached
def _rot3d_psd_total(batch: _Batch, name: str) -> np.ndarray:
    return _rot3d_power(batch, name)[:, _frequencies(batch) > 0].sum(axis=1)


@_cached
def _rot3d_lf_power(batch: _Batch, name: str) -> np.ndarray:
    freq = _frequencies(batch)
    return _rot3d_power(batch, name)[:, (freq > 0) & (freq <= 0.5)].sum(axis=1)


@_cached
def _rot3d_mid_power(batch: _Batch, name: str) -> np.ndarray:
    freq = _frequencies(batch)
    return _rot3d_power(batch, name)[:, (freq > 0.5) & (freq <= 5.0)].sum(axis=1)


@_cached
def _rot3d_vhf_power(batch: _Batch, name: str) -> np.ndarray:
    return _rot3d_power(batch, name)[:, _frequencies(batch) > 15.0].sum(axis=1)


def _rot3d_band_power(batch: _Batch, name: str, low: float, high: float) -> np.ndarray:
    freq = _frequencies(batch)
    return _rot3d_power(batch, name)[:, (freq > low) & (freq <= high)].sum(axis=1)


def _rot3d_safe_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return _safe_divide(numerator, np.where(denominator > _ZERO_VAR_TOL, denominator, 0.0))


def _rot3d_lf_hf_ratio(batch: _Batch, name: str) -> np.ndarray:
    high = _rot3d_power(batch, name)[:, _frequencies(batch) > 0.5].sum(axis=1)
    return _safe_divide(_rot3d_lf_power(batch, name), high)


def _rot3d_horiz_band_frac(batch: _Batch, band: str) -> np.ndarray:
    band_fn = {"lf": _rot3d_lf_power, "mid": _rot3d_mid_power, "vhf": _rot3d_vhf_power}[band]
    horiz = band_fn(batch, "acc_horiz")
    vert = band_fn(batch, "acc_vert")
    return _rot3d_safe_ratio(horiz, horiz + vert)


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
    return _safe_divide(dot, _channel(batch, "acc_norm") * _channel(batch, "gyr_norm")).round(_ROUND_DECIMALS)


@_cached
def _vertical(batch: _Batch, sensor: str) -> np.ndarray:
    values = _centered(batch, "acc") if sensor == "acc" else batch["gyr"]
    return np.einsum("wnc,wc->wn", values, _up(batch)).round(_ROUND_DECIMALS)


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


def _unit_vectors(vec: np.ndarray) -> np.ndarray:
    """Normalize 3D vectors along the last axis, returning 0 where norm is tiny."""
    norms = np.linalg.norm(vec, axis=-1, keepdims=True)
    return _safe_divide(vec, np.where(norms > 1e-12, norms, 0.0))


def _geodesic_angle(u1: np.ndarray, u2: np.ndarray) -> np.ndarray:
    """Numerically stable, exact SO(3)-invariant geodesic angle in [0, pi] between unit vectors."""
    chord = np.linalg.norm(u1 - u2, axis=-1)
    chord = np.where(chord > _ANGLE_ZERO_TOL, chord, 0.0)
    return 2.0 * np.arcsin(np.clip(chord * 0.5, 0.0, 1.0))


def _moving_average_3d(arr: np.ndarray, win: int) -> np.ndarray:
    """Exact SO(3)-covariant valid moving average along axis 1 of ``(W, N, 3)``."""
    n_samples = arr.shape[1]
    win = max(1, min(win, n_samples))
    if win == 1:
        return arr
    cumsum = np.cumsum(arr, axis=1, dtype=np.float64)
    padded = np.concatenate([np.zeros((arr.shape[0], 1, arr.shape[2]), dtype=np.float64), cumsum], axis=1)
    return (padded[:, win:, :] - padded[:, :-win, :]) / float(win)


@_cached
def _acc_unit(batch: _Batch) -> np.ndarray:
    return _unit_vectors(batch["acc"])


@_cached
def _acc_tilt(batch: _Batch) -> np.ndarray:
    return _geodesic_angle(_acc_unit(batch), _up(batch)[:, None, :]).round(_ROUND_DECIMALS)


@_cached
def _acc_ang_rate_raw(batch: _Batch) -> np.ndarray:
    acc_unit = _acc_unit(batch)
    if acc_unit.shape[1] <= 1:
        return np.zeros((len(acc_unit), 1), dtype=np.float64)
    return (_geodesic_angle(acc_unit[:, :-1, :], acc_unit[:, 1:, :]) * batch["fs"]).round(_ROUND_DECIMALS)


@_cached
def _acc_ma_025(batch: _Batch) -> np.ndarray:
    return _moving_average_3d(batch["acc"], max(1, round(0.25 * batch["fs"])))


@_cached
def _acc_ang_rate_smooth(batch: _Batch) -> np.ndarray:
    fs = batch["fs"]
    step = max(1, round(0.10 * fs))
    u_ma = _unit_vectors(_acc_ma_025(batch))
    if u_ma.shape[1] <= step:
        return np.zeros((len(u_ma), 1), dtype=np.float64)
    return (_geodesic_angle(u_ma[:, :-step, :], u_ma[:, step:, :]) * (fs / step)).round(_ROUND_DECIMALS)


@_cached
def _acc_vert_raw(batch: _Batch) -> np.ndarray:
    return np.einsum("wnc,wc->wn", _centered(batch, "acc"), _up(batch))


@_cached
def _acc_horiz_vec(batch: _Batch) -> np.ndarray:
    return _centered(batch, "acc") - _acc_vert_raw(batch)[:, :, None] * _up(batch)[:, None, :]


def _scalar_autocorr(values: np.ndarray, lag_s: float, fs: float) -> np.ndarray:
    """Compute exact lag-k autocorrelation for centered 1D windows ``(W, N)``."""
    lag = max(1, round(lag_s * fs))
    n_samples = values.shape[1]
    if lag >= n_samples:
        return np.zeros(values.shape[0], dtype=np.float64)
    energy = np.einsum("wn,wn->w", values, values)
    num = np.einsum("wn,wn->w", values[:, :-lag], values[:, lag:])
    scale = energy * ((n_samples - lag) / n_samples)
    out = np.zeros(values.shape[0], dtype=np.float64)
    np.divide(num, scale, out=out, where=(energy > _ZERO_VAR_TOL) & (scale > _ZERO_VAR_TOL))
    return out


def _vector_autocorr_array(centered: np.ndarray, lag_s: float, fs: float) -> np.ndarray:
    """Compute exact O(3)-invariant 3D vector lag-k autocorrelation for centered windows ``(W, N, 3)``."""
    lag = max(1, round(lag_s * fs))
    n_samples = centered.shape[1]
    if lag >= n_samples:
        return np.zeros(centered.shape[0], dtype=np.float64)
    energy = np.einsum("wnc,wnc->w", centered, centered)
    num = np.einsum("wnc,wnc->w", centered[:, :-lag], centered[:, lag:])
    scale = energy * ((n_samples - lag) / n_samples)
    out = np.zeros(centered.shape[0], dtype=np.float64)
    np.divide(num, scale, out=out, where=(energy > _ZERO_VAR_TOL) & (scale > _ZERO_VAR_TOL))
    return out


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


@_cached
def _block_within_vars(batch: _Batch, sensor: str) -> np.ndarray:
    means = _block_means(batch, sensor)
    return np.stack(
        [
            ((block - means[:, i : i + 1, :]) ** 2).sum(axis=2).mean(axis=1)
            for i, block in enumerate(_blocks(batch, sensor))
        ],
        axis=1,
    )


@_cached
def _block_stds(batch: _Batch, sensor: str) -> np.ndarray:
    return np.sqrt(_block_within_vars(batch, sensor).clip(min=0.0))


def _block_f_ratio(batch: _Batch, sensor: str) -> np.ndarray:
    means = _block_means(batch, sensor)
    between = ((means - _mean(batch, sensor)[:, None, :]) ** 2).sum(axis=2).mean(axis=1)
    within = _block_within_vars(batch, sensor).mean(axis=1)
    return _safe_divide(between, np.where(within > _ZERO_VAR_TOL, within, 0.0))


def _block_horiz_f_ratio(batch: _Batch) -> np.ndarray:
    horiz = _acc_horiz_vec(batch)
    blocks = np.array_split(horiz, min(5, horiz.shape[1]), axis=1)
    means = np.stack([block.mean(axis=1) for block in blocks], axis=1)
    between = (means**2).sum(axis=2).mean(axis=1)
    within = np.mean(
        [((block - means[:, i : i + 1, :]) ** 2).sum(axis=2).mean(axis=1) for i, block in enumerate(blocks)], axis=0
    )
    return _safe_divide(between, np.where(within > _ZERO_VAR_TOL, within, 0.0))


def _half_mean_diff(batch: _Batch) -> np.ndarray:
    acc = batch["acc"]
    n_samples = acc.shape[1]
    half = max(1, n_samples // 2)
    h1_mean = acc[:, :half, :].mean(axis=1)
    h2_mean = acc[:, half:, :].mean(axis=1) if half < n_samples else h1_mean
    diff = np.linalg.norm(h2_mean - h1_mean, axis=1)
    return np.where(diff > _ANGLE_ZERO_TOL, diff, 0.0)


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


def _eig_ratio(batch: _Batch, sensor: str, index: int, scale: float = 1.0) -> np.ndarray:
    eigs = _cov_eigs(batch, sensor)
    trace = eigs.sum(axis=1)
    return _safe_divide(scale * eigs[:, index], np.where(trace > _ZERO_VAR_TOL, trace, 0.0))


def _eig_dominance(batch: _Batch, sensor: str) -> np.ndarray:
    return _eig_ratio(batch, sensor, 0)


def _vert_var_frac(batch: _Batch, sensor: str) -> np.ndarray:
    variance = np.einsum("wi,wij,wj->w", _up(batch), _cov(batch, sensor), _up(batch)).clip(min=0.0)
    trace = _cov_eigs(batch, sensor).sum(axis=1)
    return _safe_divide(variance, np.where(trace > _ZERO_VAR_TOL, trace, 0.0))


def _low_vert_var_frac(batch: _Batch) -> np.ndarray:
    low_centered = _acc_ma_025(batch) - _mean(batch, "acc")[:, None, :]
    cov_low = low_centered.swapaxes(1, 2) @ low_centered / max(low_centered.shape[1], 1)
    low_trace = cov_low.trace(axis1=1, axis2=2).clip(min=0.0)
    low_vert = np.einsum("wi,wij,wj->w", _up(batch), cov_low, _up(batch)).clip(min=0.0)
    return _safe_divide(low_vert, np.where(low_trace > _ZERO_VAR_TOL, low_trace, 0.0))


def _horiz_anisotropy(batch: _Batch) -> np.ndarray:
    horiz = _acc_horiz_vec(batch)
    cov_h = horiz.swapaxes(1, 2) @ horiz / max(horiz.shape[1], 1)
    valid = np.isfinite(cov_h).all(axis=(1, 2))
    eigs = np.zeros((len(cov_h), 3), dtype=np.float64)
    if np.any(valid):
        eigs[valid] = np.linalg.eigvalsh(cov_h[valid]).clip(min=0.0)[:, ::-1]
    total = eigs[:, 0] + eigs[:, 1]
    return _safe_divide(eigs[:, 0] - eigs[:, 1], np.where(total > _ZERO_VAR_TOL, total, 0.0))


def _ag_cov_norm_frob(batch: _Batch) -> np.ndarray:
    cov_ag = _centered(batch, "acc").swapaxes(1, 2) @ _centered(batch, "gyr") / batch["acc"].shape[1]
    ag_frob = np.sqrt(np.einsum("wij,wij->w", cov_ag, cov_ag))
    acc_trace = _cov(batch, "acc").trace(axis1=1, axis2=2).clip(min=0.0)
    gyr_trace = _cov(batch, "gyr").trace(axis1=1, axis2=2).clip(min=0.0)
    product = acc_trace * gyr_trace
    return _safe_divide(ag_frob, np.where(product > _ZERO_VAR_TOL**2, np.sqrt(product), 0.0))


_FeatureExtractor = Callable[[_Batch], np.ndarray]


class _FeatureSpec(NamedTuple):
    """Single feature entry pairing its lazy calculator with invariance and sensor metadata."""

    compute: _FeatureExtractor
    is_orientation_invariant: bool
    requires_gyroscope: bool = False


def _time_feature_specs(name: str) -> dict[str, _FeatureSpec]:
    sensor, axis = name.split("_")
    is_invariant = axis == "norm"
    requires_gyr = sensor == "gyr"
    jerk = f"{sensor}_jerk" if is_invariant else f"{name}_jerk"
    suffix = "_norm" if is_invariant else ""

    def spec(fn: _FeatureExtractor) -> _FeatureSpec:
        return _FeatureSpec(fn, is_orientation_invariant=is_invariant, requires_gyroscope=requires_gyr)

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
    requires_gyr = name.startswith("gyr_")

    def spec(fn: _FeatureExtractor) -> _FeatureSpec:
        return _FeatureSpec(fn, is_orientation_invariant=is_invariant, requires_gyroscope=requires_gyr)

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
    requires_gyr = first.startswith("gyr_") or second.startswith("gyr_")
    return {
        f"{first}_{second}_energy_ratio": _FeatureSpec(
            lambda b: _abs_sum(b, first) / (_abs_sum(b, second) + 1e-12),
            is_orientation_invariant=False,
            requires_gyroscope=requires_gyr,
        ),
        f"{first}_{second}_psd_ratio": _FeatureSpec(
            lambda b: _rfft_sum(b, first) / (_rfft_sum(b, second) + 1e-12),
            is_orientation_invariant=False,
            requires_gyroscope=requires_gyr,
        ),
        f"{first}_{second}_coherence_mean": _FeatureSpec(
            lambda b: _batched_coherence_mean(_spectrum(b, first), _spectrum(b, second)),
            is_orientation_invariant=False,
            requires_gyroscope=requires_gyr,
        ),
    }


def _rot3d_spectral_specs(name: str, *, extended: bool = True) -> dict[str, _FeatureSpec]:
    prefix = f"rot3d_{name}"
    requires_gyr = name.startswith("gyr_")

    def spec(fn: _FeatureExtractor) -> _FeatureSpec:
        return _FeatureSpec(fn, is_orientation_invariant=True, requires_gyroscope=requires_gyr)

    features: dict[str, _FeatureSpec] = {
        f"{prefix}_psd_total": spec(lambda b: _rot3d_psd_total(b, name)),
        f"{prefix}_lf_power": spec(lambda b: _rot3d_lf_power(b, name)),
    }
    if extended:
        features[f"{prefix}_mid_power"] = spec(lambda b: _rot3d_mid_power(b, name))
    features[f"{prefix}_spectral_centroid"] = spec(
        lambda b: _batched_spectral_centroid(_frequencies(b), _rot3d_power(b, name))
    )
    if extended:
        features[f"{prefix}_spectral_slope"] = spec(
            lambda b: _batched_spectral_slope(_frequencies(b), _rot3d_power(b, name))
        )
    return features


def _acc_only_extra_spectral_specs(name: str) -> dict[str, _FeatureSpec]:
    prefix = f"rot3d_{name}"

    def spec(fn: _FeatureExtractor) -> _FeatureSpec:
        return _FeatureSpec(fn, is_orientation_invariant=True, requires_gyroscope=False)

    features: dict[str, _FeatureSpec] = {
        f"{prefix}_upper_mid_power": spec(lambda b: _rot3d_band_power(b, name, 5.0, 15.0)),
        f"{prefix}_vhf_power": spec(lambda b: _rot3d_vhf_power(b, name)),
        f"{prefix}_human_band_frac": spec(
            lambda b: _rot3d_safe_ratio(_rot3d_band_power(b, name, 0.0, 5.0), _rot3d_psd_total(b, name))
        ),
    }
    if name in ("acc_3d", "acc_horiz"):
        features[f"{prefix}_low_mid_power"] = spec(lambda b: _rot3d_band_power(b, name, 0.5, 2.0))
        features[f"{prefix}_upper_human_power"] = spec(lambda b: _rot3d_band_power(b, name, 2.0, 5.0))
        features[f"{prefix}_mid_to_vhf_ratio"] = spec(
            lambda b: _rot3d_safe_ratio(_rot3d_mid_power(b, name), _rot3d_vhf_power(b, name))
        )
    if name == "acc_3d":
        features[f"{prefix}_lf_to_vhf_ratio"] = spec(
            lambda b: _rot3d_safe_ratio(_rot3d_lf_power(b, name), _rot3d_vhf_power(b, name))
        )
    if name == "acc_horiz":
        features[f"{prefix}_lf_hf_ratio"] = spec(lambda b: _rot3d_lf_hf_ratio(b, name))
        features[f"{prefix}_spectral_slope"] = spec(
            lambda b: _batched_spectral_slope(_frequencies(b), _rot3d_power(b, name))
        )
        features[f"{prefix}_dom_freq"] = spec(
            lambda b: _batched_top_peak_freqs(_frequencies(b), _rot3d_power(b, name), 1)[:, 0]
        )
    if name == "acc_vert":
        features[f"{prefix}_vhf_frac"] = spec(
            lambda b: _rot3d_safe_ratio(_rot3d_vhf_power(b, name), _rot3d_psd_total(b, name))
        )
        features[f"{prefix}_spectral_entropy"] = spec(lambda b: _batched_spectral_entropy(_rot3d_power(b, name)))
        features[f"{prefix}_dom_freq"] = spec(
            lambda b: _batched_top_peak_freqs(_frequencies(b), _rot3d_power(b, name), 1)[:, 0]
        )
    return features


def _pw_acc_norm_kurtosis(batch: _Batch) -> np.ndarray:
    kurt = _batched_time_statistics(_pw_norm(batch, "acc"), higher_moments=True).kurtosis
    return np.where(np.isfinite(kurt), kurt, 0.0)


def _acc_ang_smooth_to_raw_ratio(batch: _Batch) -> np.ndarray:
    raw_mean = _acc_ang_rate_raw(batch).mean(axis=1)
    return _safe_divide(_acc_ang_rate_smooth(batch).mean(axis=1), np.where(raw_mean > 1e-8, raw_mean, 0.0))


def _acc_block_mean_drift(batch: _Batch) -> np.ndarray:
    drift = np.linalg.norm(_block_means(batch, "acc") - _mean(batch, "acc")[:, None, :], axis=2).mean(axis=1)
    return np.where(drift > _ANGLE_ZERO_TOL, drift, 0.0)


def _acc_block_std_cv(batch: _Batch) -> np.ndarray:
    stds = _block_stds(batch, "acc")
    mean = stds.mean(axis=1)
    return _safe_divide(stds.std(axis=1, ddof=0), np.where(mean > 1e-8, mean, 0.0))


def _acc_block_std_range_ratio(batch: _Batch) -> np.ndarray:
    stds = _block_stds(batch, "acc")
    mean = stds.mean(axis=1)
    return _safe_divide(stds.max(axis=1) - stds.min(axis=1), np.where(mean > 1e-8, mean, 0.0))


def _acc_resultant_ratio(batch: _Batch) -> np.ndarray:
    norm_mean = _channel(batch, "acc_norm").mean(axis=1)
    return _safe_divide(np.linalg.norm(_mean(batch, "acc"), axis=1), np.where(norm_mean > 1e-12, norm_mean, 0.0))


def _acc_only_extra_feature_specs() -> dict[str, _FeatureSpec]:
    def spec(fn: _FeatureExtractor) -> _FeatureSpec:
        return _FeatureSpec(fn, is_orientation_invariant=True, requires_gyroscope=False)

    return {
        **_acc_only_extra_spectral_specs("acc_3d"),
        **_acc_only_extra_spectral_specs("acc_horiz"),
        **_acc_only_extra_spectral_specs("acc_vert"),
        "rot3d_acc_horiz_frac_lf": spec(lambda b: _rot3d_horiz_band_frac(b, "lf")),
        "rot3d_acc_horiz_frac_mid": spec(lambda b: _rot3d_horiz_band_frac(b, "mid")),
        "rot3d_acc_horiz_frac_vhf": spec(lambda b: _rot3d_horiz_band_frac(b, "vhf")),
        "pw_acc_norm_kurtosis": spec(_pw_acc_norm_kurtosis),
        "pw_acc_norm_moving_range_mean": spec(
            lambda b: _batched_moving_range_mean(_pw_norm(b, "acc"), max(2, round(0.1 * b["fs"])))
        ),
        "pw_acc_norm_lf_power": spec(
            lambda b: _pw_welch(b, "acc")[:, (_frequencies(b) > 0) & (_frequencies(b) <= 0.5)].sum(axis=1)
        ),
        "pw_acc_norm_burst_count": spec(lambda b: _burst_count(_pw_norm(b, "acc")).astype(np.float64)),
        "rot3d_acc_ang_rate_smooth_std": spec(lambda b: _std(_acc_ang_rate_smooth(b))),
        "rot3d_acc_ang_rate_smooth_max": spec(lambda b: _acc_ang_rate_smooth(b).max(axis=1)),
        "rot3d_acc_ang_rate_smooth_mean": spec(lambda b: _acc_ang_rate_smooth(b).mean(axis=1)),
        "rot3d_acc_ang_rate_raw_mean": spec(lambda b: _acc_ang_rate_raw(b).mean(axis=1)),
        "rot3d_acc_ang_rate_raw_std": spec(lambda b: _std(_acc_ang_rate_raw(b))),
        "rot3d_acc_ang_smooth_to_raw_ratio": spec(_acc_ang_smooth_to_raw_ratio),
        "rot3d_acc_tilt_max": spec(lambda b: _acc_tilt(b).max(axis=1)),
        "rot3d_acc_tilt_perm_entropy": spec(lambda b: _batched_permutation_entropy_order3(_acc_tilt(b))),
        "rot3d_acc_ac_010": spec(lambda b: _vector_autocorr(b, "acc", 0.10)),
        "rot3d_acc_vert_ac_001": spec(lambda b: _scalar_autocorr(_acc_vert_raw(b), 0.01, b["fs"])),
        "rot3d_acc_vert_ac_005": spec(lambda b: _scalar_autocorr(_acc_vert_raw(b), 0.05, b["fs"])),
        "rot3d_acc_vert_ac_025": spec(lambda b: _scalar_autocorr(_acc_vert_raw(b), 0.25, b["fs"])),
        "rot3d_acc_horiz_ac_001": spec(lambda b: _vector_autocorr_array(_acc_horiz_vec(b), 0.01, b["fs"])),
        "rot3d_acc_horiz_ac_005": spec(lambda b: _vector_autocorr_array(_acc_horiz_vec(b), 0.05, b["fs"])),
        "rot3d_acc_block_mean_drift": spec(_acc_block_mean_drift),
        "rot3d_acc_block_horiz_f_ratio": spec(_block_horiz_f_ratio),
        "rot3d_acc_block_std_cv": spec(_acc_block_std_cv),
        "rot3d_acc_block_std_range_ratio": spec(_acc_block_std_range_ratio),
        "rot3d_acc_half_mean_diff": spec(_half_mean_diff),
        "rot3d_acc_eig_planarity": spec(lambda b: _eig_ratio(b, "acc", 1)),
        "rot3d_acc_horiz_anisotropy": spec(_horiz_anisotropy),
        "rot3d_acc_low_vert_var_frac": spec(_low_vert_var_frac),
        "rot3d_acc_eig_sphericity": spec(lambda b: _eig_ratio(b, "acc", 2, scale=3.0)),
        "rot3d_acc_resultant_ratio": spec(_acc_resultant_ratio),
    }


_FEATURE_SPECS: dict[str, _FeatureSpec] = {
    "pct_above_noise_norm": _FeatureSpec(_gyr_active, is_orientation_invariant=True, requires_gyroscope=True),
    "duty_cycle_norm": _FeatureSpec(_gyr_active, is_orientation_invariant=True, requires_gyroscope=True),
    "median_near_zero_duration_norm": _FeatureSpec(
        lambda b: _run_duration(_channel(b, "gyr_norm") < _NEAR_ZERO_THR, 1.0 / b["fs"], median=True),
        is_orientation_invariant=True,
        requires_gyroscope=True,
    ),
    "max_near_zero_duration_norm": _FeatureSpec(
        lambda b: _run_duration(_channel(b, "acc_norm") < _NEAR_ZERO_THR, 1.0 / b["fs"], median=False),
        is_orientation_invariant=True,
        requires_gyroscope=False,
    ),
    "burst_count_norm": _FeatureSpec(
        lambda b: _burst_count(_channel(b, "gyr_norm")), is_orientation_invariant=True, requires_gyroscope=True
    ),
    "rolling_var_mean_norm": _FeatureSpec(
        lambda b: _rolling_variance(_channel(b, "gyr_norm"), _ROLLING_WIN).mean(axis=1),
        is_orientation_invariant=True,
        requires_gyroscope=True,
    ),
    "rolling_var_std_norm": _FeatureSpec(
        lambda b: _sample_std(_rolling_variance(_channel(b, "acc_norm"), _ROLLING_WIN)),
        is_orientation_invariant=True,
        requires_gyroscope=False,
    ),
    "moving_range_mean_norm": _FeatureSpec(
        lambda b: _batched_moving_range_mean(_channel(b, "gyr_norm"), _ROLLING_WIN),
        is_orientation_invariant=True,
        requires_gyroscope=True,
    ),
    "corr_is_ml": _FeatureSpec(
        lambda b: _batched_corrcoef(_channel(b, "gyr_is"), _channel(b, "gyr_ml")),
        is_orientation_invariant=False,
        requires_gyroscope=True,
    ),
    "corr_is_pa": _FeatureSpec(
        lambda b: _batched_corrcoef(_channel(b, "gyr_is"), _channel(b, "gyr_pa")),
        is_orientation_invariant=False,
        requires_gyroscope=True,
    ),
    "corr_ml_pa": _FeatureSpec(
        lambda b: _batched_corrcoef(_channel(b, "gyr_ml"), _channel(b, "gyr_pa")),
        is_orientation_invariant=False,
        requires_gyroscope=True,
    ),
    "axis_dominance_ratio": _FeatureSpec(
        lambda b: _safe_divide(_axis_energy(b, "gyr").max(axis=1), _axis_energy(b, "gyr").sum(axis=1)),
        is_orientation_invariant=False,
        requires_gyroscope=True,
    ),
    "time_gyr_norm_to_dominant_ratio": _FeatureSpec(
        lambda b: _dominant_ratio(b, "gyr"), is_orientation_invariant=False, requires_gyroscope=True
    ),
    "freq_gyr_norm_to_dominant_ratio": _FeatureSpec(
        lambda b: _dominant_ratio(b, "gyr"), is_orientation_invariant=False, requires_gyroscope=True
    ),
    "time_acc_norm_to_dominant_ratio": _FeatureSpec(
        lambda b: _dominant_ratio(b, "acc"), is_orientation_invariant=False, requires_gyroscope=False
    ),
    "freq_acc_norm_to_dominant_ratio": _FeatureSpec(
        lambda b: _dominant_ratio(b, "acc"), is_orientation_invariant=False, requires_gyroscope=False
    ),
    # 3D gravity-frame and pointwise 6-axis orientation-invariant features (order matches packaged model).
    **_rot3d_spectral_specs("gyr_3d"),
    **_rot3d_spectral_specs("gyr_horiz"),
    **_rot3d_spectral_specs("acc_3d"),
    **_rot3d_spectral_specs("acc_vert"),
    **_rot3d_spectral_specs("gyr_vert", extended=False),
    **_rot3d_spectral_specs("acc_horiz", extended=False),
    "rot3d_gyr_3d_lf_hf_ratio": _FeatureSpec(
        lambda b: _rot3d_lf_hf_ratio(b, "gyr_3d"), is_orientation_invariant=True, requires_gyroscope=True
    ),
    "rot3d_gyr_horiz_lf_hf_ratio": _FeatureSpec(
        lambda b: _rot3d_lf_hf_ratio(b, "gyr_horiz"), is_orientation_invariant=True, requires_gyroscope=True
    ),
    "rot3d_acc_3d_lf_hf_ratio": _FeatureSpec(
        lambda b: _rot3d_lf_hf_ratio(b, "acc_3d"), is_orientation_invariant=True, requires_gyroscope=False
    ),
    "rot3d_gyr_3d_spectral_entropy": _FeatureSpec(
        lambda b: _batched_spectral_entropy(_rot3d_power(b, "gyr_3d")),
        is_orientation_invariant=True,
        requires_gyroscope=True,
    ),
    "rot3d_gyr_3d_dom_freq": _FeatureSpec(
        lambda b: _batched_top_peak_freqs(_frequencies(b), _rot3d_power(b, "gyr_3d"), 1)[:, 0],
        is_orientation_invariant=True,
        requires_gyroscope=True,
    ),
    "rot3d_acc_3d_spectral_entropy": _FeatureSpec(
        lambda b: _batched_spectral_entropy(_rot3d_power(b, "acc_3d")),
        is_orientation_invariant=True,
        requires_gyroscope=False,
    ),
    "rot3d_acc_3d_dom_freq": _FeatureSpec(
        lambda b: _batched_top_peak_freqs(_frequencies(b), _rot3d_power(b, "acc_3d"), 1)[:, 0],
        is_orientation_invariant=True,
        requires_gyroscope=False,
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
    "pw_gyr_norm_mean": _FeatureSpec(
        lambda b: _pw_norm(b, "gyr").mean(axis=1), is_orientation_invariant=True, requires_gyroscope=True
    ),
    "pw_gyr_norm_moving_range_mean": _FeatureSpec(
        lambda b: _batched_moving_range_mean(_pw_norm(b, "gyr"), max(2, round(0.1 * b["fs"]))),
        is_orientation_invariant=True,
        requires_gyroscope=True,
    ),
    "pw_gyr_norm_lf_power": _FeatureSpec(
        lambda b: _pw_welch(b, "gyr")[:, (_frequencies(b) > 0) & (_frequencies(b) <= 0.5)].sum(axis=1),
        is_orientation_invariant=True,
        requires_gyroscope=True,
    ),
    "pw_gyr_norm_burst_count": _FeatureSpec(
        lambda b: _burst_count(_pw_norm(b, "gyr")).astype(np.float64),
        is_orientation_invariant=True,
        requires_gyroscope=True,
    ),
    "pw_gyr_norm_perm_entropy": _FeatureSpec(
        lambda b: _batched_permutation_entropy_order3(_pw_norm(b, "gyr")),
        is_orientation_invariant=True,
        requires_gyroscope=True,
    ),
    "pw_acc_gyr_cos_iqr": _FeatureSpec(
        lambda b: _batched_iqr(_acc_gyr_cos(b)), is_orientation_invariant=True, requires_gyroscope=True
    ),
    "pw_acc_gyr_cos_range": _FeatureSpec(
        lambda b: np.ptp(_acc_gyr_cos(b), axis=1), is_orientation_invariant=True, requires_gyroscope=True
    ),
    "rot3d_acc_dyn_std": _FeatureSpec(lambda b: _std(_centered_norm(b, "acc")), is_orientation_invariant=True),
    "rot3d_acc_horiz_std": _FeatureSpec(lambda b: _std(_horizontal(b, "acc")), is_orientation_invariant=True),
    "rot3d_acc_vert_std": _FeatureSpec(lambda b: _std(_vertical(b, "acc")), is_orientation_invariant=True),
    "rot3d_acc_vert_zcr": _FeatureSpec(
        lambda b: _batched_zero_crossing_rate(_vertical(b, "acc")), is_orientation_invariant=True
    ),
    "rot3d_acc_vert_perm_entropy": _FeatureSpec(
        lambda b: _batched_permutation_entropy_order3(_vertical(b, "acc")), is_orientation_invariant=True
    ),
    "rot3d_gyr_cen_std": _FeatureSpec(
        lambda b: _std(_centered_norm(b, "gyr")), is_orientation_invariant=True, requires_gyroscope=True
    ),
    "rot3d_gyr_cen_pct_above_noise": _FeatureSpec(
        lambda b: np.mean(_centered_norm(b, "gyr") > _NOISE_FLOOR, axis=1),
        is_orientation_invariant=True,
        requires_gyroscope=True,
    ),
    "rot3d_gyr_cen_perm_entropy": _FeatureSpec(
        lambda b: _batched_permutation_entropy_order3(_centered_norm(b, "gyr")),
        is_orientation_invariant=True,
        requires_gyroscope=True,
    ),
    "rot3d_gyr_horiz_std": _FeatureSpec(
        lambda b: _std(_horizontal(b, "gyr")), is_orientation_invariant=True, requires_gyroscope=True
    ),
    "rot3d_acc_vec_jerk_rms": _FeatureSpec(
        lambda b: _batched_rms(_vector_jerk(b, "acc")), is_orientation_invariant=True
    ),
    "rot3d_acc_vec_jerk_peak": _FeatureSpec(
        lambda b: _vector_jerk(b, "acc").max(axis=1), is_orientation_invariant=True
    ),
    "rot3d_gyr_vec_jerk_rms": _FeatureSpec(
        lambda b: _batched_rms(_vector_jerk(b, "gyr")), is_orientation_invariant=True, requires_gyroscope=True
    ),
    "rot3d_acc_ac_001": _FeatureSpec(lambda b: _vector_autocorr(b, "acc", 0.01), is_orientation_invariant=True),
    "rot3d_acc_ac_005": _FeatureSpec(lambda b: _vector_autocorr(b, "acc", 0.05), is_orientation_invariant=True),
    "rot3d_gyr_ac_001": _FeatureSpec(
        lambda b: _vector_autocorr(b, "gyr", 0.01), is_orientation_invariant=True, requires_gyroscope=True
    ),
    "rot3d_gyr_ac_005": _FeatureSpec(
        lambda b: _vector_autocorr(b, "gyr", 0.05), is_orientation_invariant=True, requires_gyroscope=True
    ),
    "rot3d_acc_block_f_ratio": _FeatureSpec(lambda b: _block_f_ratio(b, "acc"), is_orientation_invariant=True),
    "rot3d_acc_block_max_tilt": _FeatureSpec(_max_tilt, is_orientation_invariant=True),
    "rot3d_gyr_block_f_ratio": _FeatureSpec(
        lambda b: _block_f_ratio(b, "gyr"), is_orientation_invariant=True, requires_gyroscope=True
    ),
    "rot3d_gyr_block_mean_drift": _FeatureSpec(
        lambda b: np.linalg.norm(_block_means(b, "gyr") - _mean(b, "gyr")[:, None, :], axis=2).mean(axis=1),
        is_orientation_invariant=True,
        requires_gyroscope=True,
    ),
    "rot3d_acc_eig_dominance": _FeatureSpec(lambda b: _eig_dominance(b, "acc"), is_orientation_invariant=True),
    "rot3d_gyr_eig_dominance": _FeatureSpec(
        lambda b: _eig_dominance(b, "gyr"), is_orientation_invariant=True, requires_gyroscope=True
    ),
    "rot3d_acc_vert_var_frac": _FeatureSpec(lambda b: _vert_var_frac(b, "acc"), is_orientation_invariant=True),
    "rot3d_gyr_vert_var_frac": _FeatureSpec(
        lambda b: _vert_var_frac(b, "gyr"), is_orientation_invariant=True, requires_gyroscope=True
    ),
    "rot3d_gyr_resultant_ratio": _FeatureSpec(
        lambda b: _safe_divide(np.linalg.norm(_mean(b, "gyr"), axis=1), _channel(b, "gyr_norm").mean(axis=1)),
        is_orientation_invariant=True,
        requires_gyroscope=True,
    ),
    "rot3d_ag_cov_norm_frob": _FeatureSpec(_ag_cov_norm_frob, is_orientation_invariant=True, requires_gyroscope=True),
}
# Capture the exact 74-feature 6-axis orientation-invariant order before adding extra acc-only features.
ORIENTATION_INVARIANT_FEATURE_SET = tuple(name for name in _FEATURE_SPECS if name.startswith(("rot3d_", "pw_")))

_FEATURE_SPECS.update(_acc_only_extra_feature_specs())
for _sensor, _axes in _AXES.items():
    for _name in (*_axes, f"{_sensor}_norm"):
        _FEATURE_SPECS.update(_time_feature_specs(_name))
        _FEATURE_SPECS.update(_spectral_feature_specs(_name))
    for _first, _second in combinations(_axes, 2):
        _FEATURE_SPECS.update(_pair_feature_specs(_first, _second))

# Curated 77-feature accelerometer-only SO(3)-invariant set selected via native-100 Hz SUSTAIN ablation.
ACC_ONLY_ORIENTATION_INVARIANT_FEATURE_SET: tuple[str, ...] = (
    # Unrectified 3D, horizontal, and vertical Welch PSDs (36)
    "rot3d_acc_3d_psd_total",
    "rot3d_acc_3d_lf_power",
    "rot3d_acc_3d_low_mid_power",
    "rot3d_acc_3d_upper_human_power",
    "rot3d_acc_3d_upper_mid_power",
    "rot3d_acc_3d_vhf_power",
    "rot3d_acc_3d_lf_hf_ratio",
    "rot3d_acc_3d_human_band_frac",
    "rot3d_acc_3d_lf_to_vhf_ratio",
    "rot3d_acc_3d_mid_to_vhf_ratio",
    "rot3d_acc_3d_spectral_centroid",
    "rot3d_acc_3d_spectral_slope",
    "rot3d_acc_3d_dom_freq",
    "rot3d_acc_horiz_psd_total",
    "rot3d_acc_horiz_lf_power",
    "rot3d_acc_horiz_low_mid_power",
    "rot3d_acc_horiz_upper_human_power",
    "rot3d_acc_horiz_upper_mid_power",
    "rot3d_acc_horiz_vhf_power",
    "rot3d_acc_horiz_lf_hf_ratio",
    "rot3d_acc_horiz_human_band_frac",
    "rot3d_acc_horiz_mid_to_vhf_ratio",
    "rot3d_acc_horiz_spectral_slope",
    "rot3d_acc_horiz_dom_freq",
    "rot3d_acc_vert_lf_power",
    "rot3d_acc_vert_upper_mid_power",
    "rot3d_acc_vert_vhf_power",
    "rot3d_acc_vert_human_band_frac",
    "rot3d_acc_vert_vhf_frac",
    "rot3d_acc_vert_spectral_centroid",
    "rot3d_acc_vert_spectral_slope",
    "rot3d_acc_vert_spectral_entropy",
    "rot3d_acc_vert_dom_freq",
    "rot3d_acc_horiz_frac_lf",
    "rot3d_acc_horiz_frac_mid",
    "rot3d_acc_horiz_frac_vhf",
    # Pointwise acceleration norm statistics and spectrum (11)
    "pw_acc_norm_mean",
    "pw_acc_norm_iqr",
    "pw_acc_norm_kurtosis",
    "pw_acc_norm_moving_range_mean",
    "pw_acc_norm_jerk_rms",
    "pw_acc_norm_lf_power",
    "pw_acc_norm_spectral_centroid",
    "pw_acc_norm_spectral_slope",
    "pw_acc_norm_spectral_entropy",
    "pw_acc_norm_perm_entropy",
    "pw_acc_norm_burst_count",
    # Gravity-vector tilt and pseudo-angular-rate dynamics (8)
    "rot3d_acc_ang_rate_smooth_std",
    "rot3d_acc_ang_rate_smooth_max",
    "rot3d_acc_ang_rate_smooth_mean",
    "rot3d_acc_ang_rate_raw_mean",
    "rot3d_acc_ang_rate_raw_std",
    "rot3d_acc_ang_smooth_to_raw_ratio",
    "rot3d_acc_tilt_max",
    "rot3d_acc_tilt_perm_entropy",
    # Multi-lag 3D, vertical, and horizontal autocorrelations (8)
    "rot3d_acc_ac_001",
    "rot3d_acc_ac_005",
    "rot3d_acc_ac_010",
    "rot3d_acc_vert_ac_001",
    "rot3d_acc_vert_ac_005",
    "rot3d_acc_vert_ac_025",
    "rot3d_acc_horiz_ac_001",
    "rot3d_acc_horiz_ac_005",
    # Multi-scale sub-window drift and non-stationarity (7)
    "rot3d_acc_block_mean_drift",
    "rot3d_acc_block_horiz_f_ratio",
    "rot3d_acc_block_f_ratio",
    "rot3d_acc_block_std_cv",
    "rot3d_acc_block_std_range_ratio",
    "rot3d_acc_block_max_tilt",
    "rot3d_acc_half_mean_diff",
    # 3D, low-pass, and horizontal covariance geometry (7)
    "rot3d_acc_vert_var_frac",
    "rot3d_acc_eig_planarity",
    "rot3d_acc_horiz_anisotropy",
    "rot3d_acc_low_vert_var_frac",
    "rot3d_acc_eig_dominance",
    "rot3d_acc_eig_sphericity",
    "rot3d_acc_resultant_ratio",
)

FULL_FEATURE_SET = tuple(_FEATURE_SPECS)


def orientation_dependent_features(feature_names: Sequence[str]) -> tuple[str, ...]:
    """Return the subset of ``feature_names`` that depend on sensor orientation."""
    unknown = set(feature_names) - _FEATURE_SPECS.keys()
    if unknown:
        raise ValueError(f"Unsupported XGBoost feature(s): {sorted(unknown)}")
    return tuple(name for name in feature_names if not _FEATURE_SPECS[name].is_orientation_invariant)


def gyroscope_dependent_features(feature_names: Sequence[str]) -> tuple[str, ...]:
    """Return the subset of ``feature_names`` that require gyroscope channels."""
    unknown = set(feature_names) - _FEATURE_SPECS.keys()
    if unknown:
        raise ValueError(f"Unsupported XGBoost feature(s): {sorted(unknown)}")
    return tuple(name for name in feature_names if _FEATURE_SPECS[name].requires_gyroscope)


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

    acc_data, gyr_data = _windowed_sensor_arrays(df, starts, window_samples)
    if gyr_data is None:
        gyr_needed = gyroscope_dependent_features(requested)
        if gyr_needed:
            raise ValueError(
                f"Gyroscope data is required for XGBoost feature(s): {list(gyr_needed[:5])}"
                + ("..." if len(gyr_needed) > 5 else "")
            )
    batch = _make_batch(acc_data, gyr_data, fs=fs)
    return pd.DataFrame(
        {name: _FEATURE_SPECS[name].compute(batch) for name in requested},
        index=pd.RangeIndex(len(starts)),
    )
