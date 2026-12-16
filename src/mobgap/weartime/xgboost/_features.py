"""IMU feature extraction preserving the original feature definitions.

The historical ``*_energy_ratio`` keys calculate ``sum(abs(x)) / (sum(abs(y)) + 1e-12)``.
The ``*_psd_ratio`` keys calculate ``sum(abs(rfft(x))) / (sum(abs(rfft(y))) + 1e-12)``.
These are amplitude ratios, not ratios of squared energy or power spectral density.
Both extraction variants retain these names and formulas from the original implementation.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property, lru_cache
from math import log2
from typing import NamedTuple

import numpy as np
import pandas as pd
from numba import njit
from scipy import __version__ as scipy_version
from scipy.fft import rfft, rfftfreq
from scipy.signal import find_peaks, get_window

from mobgap.consts import BF_SENSOR_COLS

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
    """Keep small axis movements in the norm without promoting the sensor recording."""
    return np.sqrt(np.einsum("...i,...i->...", values, values, dtype=np.float64))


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
    has_nan = np.isnan(values).any(axis=1)
    n_values = values.shape[1]
    q25_position = (n_values - 1) * 0.25
    q75_position = (n_values - 1) * 0.75
    q25_low = int(np.floor(q25_position))
    q25_high = int(np.ceil(q25_position))
    q75_low = int(np.floor(q75_position))
    q75_high = int(np.ceil(q75_position))

    partitioned = np.partition(values, np.unique([q25_low, q25_high, q75_low, q75_high]), axis=1)
    q25_fraction = q25_position - q25_low
    q75_fraction = q75_position - q75_low
    # Widen only the selected order statistics: rounding each quartile to float32
    # before subtraction can erase a small, representable interquartile range.
    q25 = (1 - q25_fraction) * partitioned[:, q25_low].astype(np.float64, copy=False) + q25_fraction * partitioned[
        :, q25_high
    ].astype(np.float64, copy=False)
    q75 = (1 - q75_fraction) * partitioned[:, q75_low].astype(np.float64, copy=False) + q75_fraction * partitioned[
        :, q75_high
    ].astype(np.float64, copy=False)
    iqr = q75 - q25
    iqr[has_nan] = np.nan
    return iqr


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
def _numba_permutation_entropy_order3(values: np.ndarray) -> np.ndarray:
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


def _batched_permutation_entropy_order3(values: np.ndarray) -> np.ndarray:
    return _numba_permutation_entropy_order3(values)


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


def _batched_rolling_var_mean_std(values: np.ndarray, rolling_win: int) -> tuple[np.ndarray, np.ndarray]:
    if values.shape[1] < rolling_win:
        missing = np.full(values.shape[0], np.nan)
        return missing, missing.copy()

    # Center before prefix sums to preserve small variances around a large offset.
    # Promote only this calculation, leaving the sensor recording in its native dtype.
    centered = np.subtract(values, values[:, :1], dtype=np.float64)
    padded = np.pad(centered, ((0, 0), (1, 0)), mode="constant", constant_values=0.0)
    cumsum = np.cumsum(padded, axis=1)
    cumsum_sq = np.cumsum(padded * padded, axis=1)
    rolling_sum = cumsum[:, rolling_win:] - cumsum[:, :-rolling_win]
    rolling_sum_sq = cumsum_sq[:, rolling_win:] - cumsum_sq[:, :-rolling_win]
    rolling_var = (rolling_sum_sq - rolling_sum * rolling_sum / rolling_win) / (rolling_win - 1)
    rolling_var_mean = np.mean(rolling_var, axis=1)
    if rolling_var.shape[1] <= 1:
        return rolling_var_mean, np.full(values.shape[0], np.nan)
    return rolling_var_mean, np.std(rolling_var, axis=1, ddof=1)


@njit(cache=True, nogil=True)
def _numba_true_run_median_max(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n_windows = mask.shape[0]
    n_values = mask.shape[1]
    medians = np.zeros(n_windows, dtype=np.float64)
    maximums = np.zeros(n_windows, dtype=np.float64)
    for row in range(n_windows):
        run_lengths = np.empty(n_values, dtype=np.int64)
        n_runs = 0
        run_length = 0
        for col in range(n_values):
            if mask[row, col]:
                run_length += 1
            elif run_length:
                run_lengths[n_runs] = run_length
                n_runs += 1
                run_length = 0
        if run_length:
            run_lengths[n_runs] = run_length
            n_runs += 1

        if n_runs == 0:
            continue

        for i in range(1, n_runs):
            value = run_lengths[i]
            j = i - 1
            while j >= 0 and run_lengths[j] > value:
                run_lengths[j + 1] = run_lengths[j]
                j -= 1
            run_lengths[j + 1] = value

        maximums[row] = run_lengths[n_runs - 1]
        midpoint = n_runs // 2
        if n_runs % 2:
            medians[row] = run_lengths[midpoint]
        else:
            medians[row] = (run_lengths[midpoint - 1] + run_lengths[midpoint]) / 2.0
    return medians, maximums


def _batched_true_run_median_max(mask: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    medians, maximums = _numba_true_run_median_max(mask)
    return medians * dt, maximums * dt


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


def _batched_coherence_mean(first: np.ndarray, second: np.ndarray, fs: float) -> np.ndarray:
    frequencies, window, _ = _welch_frequencies_and_window(first.shape[1], fs)
    first_spectrum = rfft((first - np.mean(first, axis=1, keepdims=True)) * window[None, :], axis=1, workers=1)
    second_spectrum = rfft((second - np.mean(second, axis=1, keepdims=True)) * window[None, :], axis=1, workers=1)
    numerator = np.abs(first_spectrum.conj() * second_spectrum) ** 2
    denominator = np.abs(first_spectrum) ** 2 * np.abs(second_spectrum) ** 2
    coherence = np.full((first.shape[0], len(frequencies)), np.nan, dtype=np.float64)
    np.divide(numerator, denominator, out=coherence, where=denominator != 0)
    return np.mean(coherence, axis=1)


@lru_cache(maxsize=None)  # noqa: UP033 - Use the Python 3.8-compatible spelling.
def _welch_frequencies_and_window(n_values: int, fs: float) -> tuple[np.ndarray, np.ndarray, float]:
    window = get_window("hann", n_values)
    scale = 1.0 / (fs * np.sum(window * window))
    return rfftfreq(n_values, 1.0 / fs), window, scale


def _batched_welch(values: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    n_values = values.shape[1]
    frequencies, window, scale = _welch_frequencies_and_window(n_values, fs)
    detrended = values - np.mean(values, axis=1, keepdims=True, dtype=np.float64)
    spectrum = rfft(detrended * window[None, :], axis=1, workers=1)
    power = np.real(spectrum * spectrum.conj()) * scale
    if n_values % 2 == 0:
        power[:, 1:-1] *= 2.0
    else:
        power[:, 1:] *= 2.0
    return frequencies, power


# Full feature order
FULL_FEATURE_ORDER = [
    "gyr_is_mean",
    "gyr_is_std",
    "gyr_is_rms",
    "gyr_is_skew",
    "gyr_is_kurtosis",
    "gyr_is_range",
    "gyr_is_iqr",
    "gyr_is_zcr",
    "gyr_is_jerk_mean",
    "gyr_is_jerk_rms",
    "gyr_is_jerk_peak",
    "gyr_ml_mean",
    "gyr_ml_std",
    "gyr_ml_rms",
    "gyr_ml_skew",
    "gyr_ml_kurtosis",
    "gyr_ml_range",
    "gyr_ml_iqr",
    "gyr_ml_zcr",
    "gyr_ml_jerk_mean",
    "gyr_ml_jerk_rms",
    "gyr_ml_jerk_peak",
    "gyr_pa_mean",
    "gyr_pa_std",
    "gyr_pa_rms",
    "gyr_pa_skew",
    "gyr_pa_kurtosis",
    "gyr_pa_range",
    "gyr_pa_iqr",
    "gyr_pa_zcr",
    "gyr_pa_jerk_mean",
    "gyr_pa_jerk_rms",
    "gyr_pa_jerk_peak",
    "gyr_norm_mean",
    "gyr_norm_std",
    "gyr_norm_rms",
    "gyr_norm_range",
    "gyr_norm_iqr",
    "gyr_norm_skew",
    "gyr_norm_kurtosis",
    "gyr_jerk_rms_norm",
    "gyr_jerk_peak_norm",
    "pct_above_noise_norm",
    "duty_cycle_norm",
    "median_near_zero_duration_norm",
    "burst_count_norm",
    "rolling_var_mean_norm",
    "moving_range_mean_norm",
    "corr_is_ml",
    "corr_is_pa",
    "corr_ml_pa",
    "axis_dominance_ratio",
    "time_gyr_norm_to_dominant_ratio",
    "gyr_is_gyr_ml_energy_ratio",
    "gyr_is_gyr_pa_energy_ratio",
    "gyr_ml_gyr_pa_energy_ratio",
    "acc_is_mean",
    "acc_is_std",
    "acc_is_rms",
    "acc_is_median",
    "acc_is_min",
    "acc_is_max",
    "acc_is_range",
    "acc_is_iqr",
    "acc_is_skew",
    "acc_is_kurtosis",
    "acc_is_zcr",
    "acc_is_jerk_mean",
    "acc_is_jerk_rms",
    "acc_is_jerk_peak",
    "acc_is_jerk_std",
    "acc_ml_mean",
    "acc_ml_std",
    "acc_ml_rms",
    "acc_ml_median",
    "acc_ml_min",
    "acc_ml_max",
    "acc_ml_range",
    "acc_ml_iqr",
    "acc_ml_skew",
    "acc_ml_kurtosis",
    "acc_ml_zcr",
    "acc_ml_jerk_mean",
    "acc_ml_jerk_rms",
    "acc_ml_jerk_peak",
    "acc_ml_jerk_std",
    "acc_pa_mean",
    "acc_pa_std",
    "acc_pa_rms",
    "acc_pa_median",
    "acc_pa_min",
    "acc_pa_max",
    "acc_pa_range",
    "acc_pa_iqr",
    "acc_pa_skew",
    "acc_pa_kurtosis",
    "acc_pa_zcr",
    "acc_pa_jerk_mean",
    "acc_pa_jerk_rms",
    "acc_pa_jerk_peak",
    "acc_pa_jerk_std",
    "acc_norm_mean",
    "acc_norm_std",
    "acc_norm_rms",
    "acc_norm_median",
    "acc_norm_min",
    "acc_norm_max",
    "acc_norm_range",
    "acc_norm_iqr",
    "acc_norm_skew",
    "acc_norm_kurtosis",
    "acc_jerk_rms_norm",
    "acc_jerk_peak_norm",
    "acc_jerk_std_norm",
    "max_near_zero_duration_norm",
    "rolling_var_std_norm",
    "time_acc_norm_to_dominant_ratio",
    "acc_is_acc_ml_energy_ratio",
    "acc_is_acc_pa_energy_ratio",
    "acc_ml_acc_pa_energy_ratio",
    "gyr_is_psd_total",
    "gyr_is_lf_power",
    "gyr_is_lf_hf_ratio",
    "gyr_is_dom_freq",
    "gyr_is_second_peak_freq",
    "gyr_is_third_peak_freq",
    "gyr_is_spectral_centroid",
    "gyr_is_spectral_entropy",
    "gyr_is_spectral_skewness",
    "gyr_is_spectral_kurtosis",
    "gyr_is_spectral_slope",
    "gyr_is_perm_entropy",
    "gyr_ml_psd_total",
    "gyr_ml_lf_power",
    "gyr_ml_lf_hf_ratio",
    "gyr_ml_dom_freq",
    "gyr_ml_second_peak_freq",
    "gyr_ml_third_peak_freq",
    "gyr_ml_spectral_centroid",
    "gyr_ml_spectral_entropy",
    "gyr_ml_spectral_skewness",
    "gyr_ml_spectral_kurtosis",
    "gyr_ml_spectral_slope",
    "gyr_ml_perm_entropy",
    "gyr_pa_psd_total",
    "gyr_pa_lf_power",
    "gyr_pa_lf_hf_ratio",
    "gyr_pa_dom_freq",
    "gyr_pa_second_peak_freq",
    "gyr_pa_third_peak_freq",
    "gyr_pa_spectral_centroid",
    "gyr_pa_spectral_entropy",
    "gyr_pa_spectral_skewness",
    "gyr_pa_spectral_kurtosis",
    "gyr_pa_spectral_slope",
    "gyr_pa_perm_entropy",
    "gyr_norm_psd_total",
    "gyr_norm_lf_power",
    "gyr_norm_lf_hf_ratio",
    "gyr_norm_dom_freq",
    "gyr_norm_second_peak_freq",
    "gyr_norm_third_peak_freq",
    "gyr_norm_spectral_centroid",
    "gyr_norm_spectral_entropy",
    "gyr_norm_spectral_skewness",
    "gyr_norm_spectral_kurtosis",
    "gyr_norm_spectral_slope",
    "gyr_norm_perm_entropy",
    "gyr_is_gyr_ml_coherence_mean",
    "gyr_is_gyr_pa_coherence_mean",
    "gyr_ml_gyr_pa_coherence_mean",
    "freq_gyr_norm_to_dominant_ratio",
    "gyr_is_gyr_ml_psd_ratio",
    "gyr_is_gyr_pa_psd_ratio",
    "gyr_ml_gyr_pa_psd_ratio",
    "acc_is_psd_total",
    "acc_is_lf_power",
    "acc_is_lf_hf_ratio",
    "acc_is_dom_freq",
    "acc_is_second_peak_freq",
    "acc_is_third_peak_freq",
    "acc_is_spectral_centroid",
    "acc_is_spectral_entropy",
    "acc_is_spectral_skewness",
    "acc_is_spectral_kurtosis",
    "acc_is_spectral_slope",
    "acc_is_perm_entropy",
    "acc_ml_psd_total",
    "acc_ml_lf_power",
    "acc_ml_lf_hf_ratio",
    "acc_ml_dom_freq",
    "acc_ml_second_peak_freq",
    "acc_ml_third_peak_freq",
    "acc_ml_spectral_centroid",
    "acc_ml_spectral_entropy",
    "acc_ml_spectral_skewness",
    "acc_ml_spectral_kurtosis",
    "acc_ml_spectral_slope",
    "acc_ml_perm_entropy",
    "acc_pa_psd_total",
    "acc_pa_lf_power",
    "acc_pa_lf_hf_ratio",
    "acc_pa_dom_freq",
    "acc_pa_second_peak_freq",
    "acc_pa_third_peak_freq",
    "acc_pa_spectral_centroid",
    "acc_pa_spectral_entropy",
    "acc_pa_spectral_skewness",
    "acc_pa_spectral_kurtosis",
    "acc_pa_spectral_slope",
    "acc_pa_perm_entropy",
    "acc_norm_psd_total",
    "acc_norm_lf_power",
    "acc_norm_lf_hf_ratio",
    "acc_norm_dom_freq",
    "acc_norm_second_peak_freq",
    "acc_norm_third_peak_freq",
    "acc_norm_spectral_centroid",
    "acc_norm_spectral_entropy",
    "acc_norm_spectral_skewness",
    "acc_norm_spectral_kurtosis",
    "acc_norm_spectral_slope",
    "acc_norm_perm_entropy",
    "acc_is_acc_ml_coherence_mean",
    "acc_is_acc_pa_coherence_mean",
    "acc_ml_acc_pa_coherence_mean",
    "acc_is_acc_ml_psd_ratio",
    "acc_is_acc_pa_psd_ratio",
    "acc_ml_acc_pa_psd_ratio",
    "freq_acc_norm_to_dominant_ratio",
]

# 95% feature order
FEATURE_ORDER_95PCT = [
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
    "gyr_norm_kurtosis",
    "acc_norm_third_peak_freq",
    "corr_ml_pa",
    "acc_is_jerk_peak",
    "acc_ml_max",
    "gyr_ml_std",
    "acc_pa_jerk_mean",
    "gyr_ml_kurtosis",
    "acc_ml_min",
    "acc_norm_perm_entropy",
    "acc_ml_spectral_centroid",
    "acc_norm_spectral_skewness",
    "acc_is_acc_pa_energy_ratio",
    "acc_norm_iqr",
    "acc_is_rms",
    "gyr_ml_rms",
    "gyr_ml_perm_entropy",
    "acc_is_jerk_rms",
    "acc_norm_min",
    "gyr_is_iqr",
]

# 90% feature order
FEATURE_ORDER_90PCT = [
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
]


_ACC_AXES: tuple[str, str, str] = ("acc_is", "acc_ml", "acc_pa")
_GYR_AXES: tuple[str, str, str] = ("gyr_is", "gyr_ml", "gyr_pa")
_FULL_FEATURE_SET = frozenset(FULL_FEATURE_ORDER)


def _windowed_sensor_arrays(
    data: pd.DataFrame | np.ndarray,
    starts: np.ndarray,
    window_samples: int,
    acc_axes: tuple[str, str, str],
    gyr_axes: tuple[str, str, str],
) -> tuple[np.ndarray, np.ndarray]:
    """Build window views in anatomical order, using axis names to interpret array columns."""
    if isinstance(data, pd.DataFrame):
        sensor_frame = data.loc[:, BF_SENSOR_COLS]
        sensor_values = sensor_frame.to_numpy(copy=False)
        if sensor_values.dtype not in (np.float32, np.float64):
            sensor_values = sensor_frame.to_numpy(dtype=float, copy=False, na_value=np.nan)
    else:
        sensor_values = np.asarray(data)
        if sensor_values.dtype not in (np.float32, np.float64):
            sensor_values = sensor_values.astype(float)
        columns = (*acc_axes, *gyr_axes)
        if columns != tuple(BF_SENSOR_COLS):
            sensor_values = sensor_values[:, [columns.index(name) for name in BF_SENSOR_COLS]]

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


@dataclass
class _WindowBatch:
    """Per-batch lazy memcache for shared IMU window intermediates."""

    acc: np.ndarray
    gyr: np.ndarray
    fs: float
    dt: float
    lf_band: tuple[float, float] = (0.0, 0.5)
    noise_floor: float = 0.05
    near_zero_thr: float = 0.02
    rolling_win: int = 10

    @cached_property
    def acc_norm(self) -> np.ndarray:
        return _vector_norm(self.acc)

    @cached_property
    def gyr_norm(self) -> np.ndarray:
        return _vector_norm(self.gyr)

    @cached_property
    def acc64(self) -> np.ndarray:
        return np.asarray(self.acc, dtype=np.float64)

    @cached_property
    def gyr64(self) -> np.ndarray:
        return np.asarray(self.gyr, dtype=np.float64)

    @cached_property
    def acc_norm_64(self) -> np.ndarray:
        return np.linalg.norm(self.acc64, axis=2)

    @cached_property
    def gyr_norm_64(self) -> np.ndarray:
        return np.linalg.norm(self.gyr64, axis=2)

    @cached_property
    def acc_mean(self) -> np.ndarray:
        return self.acc64.mean(axis=1)

    @cached_property
    def acc_centered(self) -> np.ndarray:
        return self.acc64 - self.acc_mean[:, None, :]

    @cached_property
    def gyr_mean(self) -> np.ndarray:
        return self.gyr64.mean(axis=1)

    @cached_property
    def gyr_centered(self) -> np.ndarray:
        return self.gyr64 - self.gyr_mean[:, None, :]

    @cached_property
    def up(self) -> np.ndarray:
        return _safe_divide(self.acc_mean, np.maximum(np.linalg.norm(self.acc_mean, axis=1, keepdims=True), 1e-12))

    @cached_property
    def cov_acc(self) -> np.ndarray:
        return self.acc_centered.swapaxes(1, 2) @ self.acc_centered / max(self.acc.shape[1], 1)

    @cached_property
    def cov_gyr(self) -> np.ndarray:
        return self.gyr_centered.swapaxes(1, 2) @ self.gyr_centered / max(self.gyr.shape[1], 1)

    @cached_property
    def channels(self) -> dict[str, np.ndarray]:
        return {
            **{name: self.acc[:, :, i] for i, name in enumerate(_ACC_AXES)},
            "acc_norm": self.acc_norm,
            **{name: self.gyr[:, :, i] for i, name in enumerate(_GYR_AXES)},
            "gyr_norm": self.gyr_norm,
        }


def _window_jerk(values: np.ndarray, dt: float) -> np.ndarray:
    if values.shape[1] <= 1:
        return np.full((values.shape[0], 1, *values.shape[2:]), np.nan, dtype=np.float64)
    return np.diff(values, axis=1) / dt


def _extract_oriented_time_features(batch: _WindowBatch) -> dict[str, np.ndarray]:
    """Compute oriented per-axis and norm time-domain, jerk, ratio, correlation, and dynamics features."""
    acc, gyr = batch.acc, batch.gyr
    acc_norm, gyr_norm = batch.acc_norm, batch.gyr_norm
    channels = batch.channels
    stats = {name: _batched_time_statistics(values) for name, values in channels.items()}

    jerk_acc = _window_jerk(acc, batch.dt)
    jerk_gyr = _window_jerk(gyr, batch.dt)
    jerk_acc_norm = _window_jerk(acc_norm, batch.dt)
    jerk_gyr_norm = _window_jerk(gyr_norm, batch.dt)

    acc_abs_sum = np.abs(acc).sum(axis=1)
    gyr_abs_sum = np.abs(gyr).sum(axis=1)
    acc_fft = np.abs(rfft(acc, axis=1, workers=1)).sum(axis=1)
    gyr_fft = np.abs(rfft(gyr, axis=1, workers=1)).sum(axis=1)

    rows = np.arange(len(acc))
    acc_energy = np.column_stack([stats[ax].mean_square for ax in _ACC_AXES])
    gyr_energy = np.column_stack([stats[ax].mean_square for ax in _GYR_AXES])
    acc_dom_mean = np.column_stack([stats[ax].mean for ax in _ACC_AXES])[rows, np.argmax(acc_energy, axis=1)]
    gyr_dom_mean = np.column_stack([stats[ax].mean for ax in _GYR_AXES])[rows, np.argmax(gyr_energy, axis=1)]
    acc_dom_ratio = stats["acc_norm"].mean / (acc_dom_mean + 1e-12)
    gyr_dom_ratio = stats["gyr_norm"].mean / (gyr_dom_mean + 1e-12)

    gyr_active = np.mean(gyr_norm > batch.noise_floor, axis=1)
    _, acc_near_zero_max = _batched_true_run_median_max(acc_norm < batch.near_zero_thr, batch.dt)
    gyr_near_zero_median, _ = _batched_true_run_median_max(gyr_norm < batch.near_zero_thr, batch.dt)
    _, acc_rolling_var_std = _batched_rolling_var_mean_std(acc_norm, batch.rolling_win)
    gyr_rolling_var_mean, _ = _batched_rolling_var_mean_std(gyr_norm, batch.rolling_win)

    features: dict[str, np.ndarray] = {
        "gyr_norm_mean": stats["gyr_norm"].mean,
        "gyr_norm_std": stats["gyr_norm"].std,
        "gyr_norm_rms": stats["gyr_norm"].rms,
        "gyr_norm_range": stats["gyr_norm"].maximum - stats["gyr_norm"].minimum,
        "gyr_norm_iqr": _batched_iqr(gyr_norm),
        "gyr_norm_skew": stats["gyr_norm"].skew,
        "gyr_norm_kurtosis": stats["gyr_norm"].kurtosis,
        "gyr_jerk_rms_norm": _batched_rms(jerk_gyr_norm),
        "gyr_jerk_peak_norm": np.max(np.abs(jerk_gyr_norm), axis=1),
        "pct_above_noise_norm": gyr_active,
        "duty_cycle_norm": gyr_active,
        "median_near_zero_duration_norm": gyr_near_zero_median,
        "burst_count_norm": np.sum(
            (gyr_norm[:, 1:-1] > gyr_norm[:, :-2]) & (gyr_norm[:, 1:-1] > gyr_norm[:, 2:]), axis=1
        ),
        "rolling_var_mean_norm": gyr_rolling_var_mean,
        "moving_range_mean_norm": _batched_moving_range_mean(gyr_norm, batch.rolling_win),
        "corr_is_ml": _batched_corrcoef(channels["gyr_is"], channels["gyr_ml"]),
        "corr_is_pa": _batched_corrcoef(channels["gyr_is"], channels["gyr_pa"]),
        "corr_ml_pa": _batched_corrcoef(channels["gyr_ml"], channels["gyr_pa"]),
        "axis_dominance_ratio": _safe_divide(np.max(gyr_energy, axis=1), np.sum(gyr_energy, axis=1)),
        "time_gyr_norm_to_dominant_ratio": gyr_dom_ratio,
        "freq_gyr_norm_to_dominant_ratio": gyr_dom_ratio,
        "gyr_is_gyr_ml_energy_ratio": gyr_abs_sum[:, 0] / (gyr_abs_sum[:, 1] + 1e-12),
        "gyr_is_gyr_pa_energy_ratio": gyr_abs_sum[:, 0] / (gyr_abs_sum[:, 2] + 1e-12),
        "gyr_ml_gyr_pa_energy_ratio": gyr_abs_sum[:, 1] / (gyr_abs_sum[:, 2] + 1e-12),
        "gyr_is_gyr_ml_psd_ratio": gyr_fft[:, 0] / (gyr_fft[:, 1] + 1e-12),
        "gyr_is_gyr_pa_psd_ratio": gyr_fft[:, 0] / (gyr_fft[:, 2] + 1e-12),
        "gyr_ml_gyr_pa_psd_ratio": gyr_fft[:, 1] / (gyr_fft[:, 2] + 1e-12),
        "acc_norm_mean": stats["acc_norm"].mean,
        "acc_norm_std": stats["acc_norm"].std,
        "acc_norm_rms": stats["acc_norm"].rms,
        "acc_norm_median": np.median(acc_norm, axis=1),
        "acc_norm_min": stats["acc_norm"].minimum,
        "acc_norm_max": stats["acc_norm"].maximum,
        "acc_norm_range": stats["acc_norm"].maximum - stats["acc_norm"].minimum,
        "acc_norm_iqr": _batched_iqr(acc_norm),
        "acc_norm_skew": stats["acc_norm"].skew,
        "acc_norm_kurtosis": stats["acc_norm"].kurtosis,
        "acc_jerk_rms_norm": _batched_rms(jerk_acc_norm),
        "acc_jerk_peak_norm": np.max(np.abs(jerk_acc_norm), axis=1),
        "acc_jerk_std_norm": np.std(jerk_acc_norm, axis=1, ddof=1),
        "max_near_zero_duration_norm": acc_near_zero_max,
        "rolling_var_std_norm": acc_rolling_var_std,
        "time_acc_norm_to_dominant_ratio": acc_dom_ratio,
        "freq_acc_norm_to_dominant_ratio": acc_dom_ratio,
        "acc_is_acc_ml_energy_ratio": acc_abs_sum[:, 0] / (acc_abs_sum[:, 1] + 1e-12),
        "acc_is_acc_pa_energy_ratio": acc_abs_sum[:, 0] / (acc_abs_sum[:, 2] + 1e-12),
        "acc_ml_acc_pa_energy_ratio": acc_abs_sum[:, 1] / (acc_abs_sum[:, 2] + 1e-12),
        "acc_is_acc_ml_psd_ratio": acc_fft[:, 0] / (acc_fft[:, 1] + 1e-12),
        "acc_is_acc_pa_psd_ratio": acc_fft[:, 0] / (acc_fft[:, 2] + 1e-12),
        "acc_ml_acc_pa_psd_ratio": acc_fft[:, 1] / (acc_fft[:, 2] + 1e-12),
    }

    for i, ax in enumerate(_GYR_AXES):
        s, v, j = stats[ax], channels[ax], jerk_gyr[:, :, i]
        features.update(
            {
                f"{ax}_mean": s.mean,
                f"{ax}_std": s.std,
                f"{ax}_rms": s.rms,
                f"{ax}_skew": s.skew,
                f"{ax}_kurtosis": s.kurtosis,
                f"{ax}_range": s.maximum - s.minimum,
                f"{ax}_iqr": _batched_iqr(v),
                f"{ax}_zcr": _batched_zero_crossing_rate(v),
                f"{ax}_jerk_mean": np.mean(np.abs(j), axis=1),
                f"{ax}_jerk_rms": _batched_rms(j),
                f"{ax}_jerk_peak": np.max(np.abs(j), axis=1),
            }
        )

    for i, ax in enumerate(_ACC_AXES):
        s, v, j = stats[ax], channels[ax], jerk_acc[:, :, i]
        features.update(
            {
                f"{ax}_mean": s.mean,
                f"{ax}_std": s.std,
                f"{ax}_rms": s.rms,
                f"{ax}_median": np.median(v, axis=1),
                f"{ax}_min": s.minimum,
                f"{ax}_max": s.maximum,
                f"{ax}_range": s.maximum - s.minimum,
                f"{ax}_iqr": _batched_iqr(v),
                f"{ax}_skew": s.skew,
                f"{ax}_kurtosis": s.kurtosis,
                f"{ax}_zcr": _batched_zero_crossing_rate(v),
                f"{ax}_jerk_mean": np.mean(np.abs(j), axis=1),
                f"{ax}_jerk_rms": _batched_rms(j),
                f"{ax}_jerk_peak": np.max(np.abs(j), axis=1),
                f"{ax}_jerk_std": np.std(j, axis=1, ddof=1),
            }
        )

    return features


def _extract_oriented_spectral_features(batch: _WindowBatch) -> dict[str, np.ndarray]:
    """Compute oriented Welch PSD features for all 6 axes and both norms."""
    features: dict[str, np.ndarray] = {}
    for prefix, values in batch.channels.items():
        frequencies, power = _batched_welch(values, batch.fs)
        lf_mask = (frequencies >= batch.lf_band[0]) & (frequencies <= batch.lf_band[1])
        hf_mask = frequencies > batch.lf_band[1]
        lf_power = power[:, lf_mask].sum(axis=1)
        hf_power = power[:, hf_mask].sum(axis=1)
        peak_freqs = _batched_top_peak_freqs(frequencies, power, 3)
        psd_stats = _batched_time_statistics(power)
        features.update(
            {
                f"{prefix}_psd_total": power.sum(axis=1),
                f"{prefix}_lf_power": lf_power,
                f"{prefix}_lf_hf_ratio": _safe_divide(lf_power, hf_power),
                f"{prefix}_dom_freq": peak_freqs[:, 0],
                f"{prefix}_second_peak_freq": peak_freqs[:, 1],
                f"{prefix}_third_peak_freq": peak_freqs[:, 2],
                f"{prefix}_spectral_centroid": _batched_spectral_centroid(frequencies, power),
                f"{prefix}_spectral_entropy": _batched_spectral_entropy(power),
                f"{prefix}_spectral_skewness": psd_stats.skew,
                f"{prefix}_spectral_kurtosis": psd_stats.kurtosis,
                f"{prefix}_spectral_slope": _batched_spectral_slope(frequencies, power),
            }
        )
    return features


def _extract_oriented_perm_entropy_features(batch: _WindowBatch) -> dict[str, np.ndarray]:
    """Compute order-3 permutation entropy for all 6 axes and both norms."""
    return {
        f"{prefix}_perm_entropy": _batched_permutation_entropy_order3(values)
        for prefix, values in batch.channels.items()
    }


def _extract_oriented_coherence_features(batch: _WindowBatch) -> dict[str, np.ndarray]:
    """Compute oriented cross-axis mean magnitude-squared coherence features."""
    acc, gyr, fs = batch.acc, batch.gyr, batch.fs
    return {
        "gyr_is_gyr_ml_coherence_mean": _batched_coherence_mean(gyr[:, :, 0], gyr[:, :, 1], fs),
        "gyr_is_gyr_pa_coherence_mean": _batched_coherence_mean(gyr[:, :, 0], gyr[:, :, 2], fs),
        "gyr_ml_gyr_pa_coherence_mean": _batched_coherence_mean(gyr[:, :, 1], gyr[:, :, 2], fs),
        "acc_is_acc_ml_coherence_mean": _batched_coherence_mean(acc[:, :, 0], acc[:, :, 1], fs),
        "acc_is_acc_pa_coherence_mean": _batched_coherence_mean(acc[:, :, 0], acc[:, :, 2], fs),
        "acc_ml_acc_pa_coherence_mean": _batched_coherence_mean(acc[:, :, 1], acc[:, :, 2], fs),
    }


_ALL_CHANNELS = (*_ACC_AXES, "acc_norm", *_GYR_AXES, "gyr_norm")
_ORIENTED_SPECTRAL_SUFFIXES = (
    "psd_total",
    "lf_power",
    "lf_hf_ratio",
    "dom_freq",
    "second_peak_freq",
    "third_peak_freq",
    "spectral_centroid",
    "spectral_entropy",
    "spectral_skewness",
    "spectral_kurtosis",
    "spectral_slope",
)
_ORIENTED_SPECTRAL_FEATURES = tuple(f"{ch}_{suffix}" for ch in _ALL_CHANNELS for suffix in _ORIENTED_SPECTRAL_SUFFIXES)
_ORIENTED_PERM_ENTROPY_FEATURES = tuple(f"{ch}_perm_entropy" for ch in _ALL_CHANNELS)
_ORIENTED_COHERENCE_FEATURES = (
    "gyr_is_gyr_ml_coherence_mean",
    "gyr_is_gyr_pa_coherence_mean",
    "gyr_ml_gyr_pa_coherence_mean",
    "acc_is_acc_ml_coherence_mean",
    "acc_is_acc_pa_coherence_mean",
    "acc_ml_acc_pa_coherence_mean",
)
_ORIENTED_TIME_FEATURES = tuple(
    name
    for name in FULL_FEATURE_ORDER
    if name not in _ORIENTED_SPECTRAL_FEATURES
    and name not in _ORIENTED_PERM_ENTROPY_FEATURES
    and name not in _ORIENTED_COHERENCE_FEATURES
)

_FeatureExtractor = Callable[[_WindowBatch], dict[str, np.ndarray]]

_ORIENTED_FEATURE_EXTRACTORS: dict[str, _FeatureExtractor] = {
    **dict.fromkeys(_ORIENTED_TIME_FEATURES, _extract_oriented_time_features),
    **dict.fromkeys(_ORIENTED_SPECTRAL_FEATURES, _extract_oriented_spectral_features),
    **dict.fromkeys(_ORIENTED_PERM_ENTROPY_FEATURES, _extract_oriented_perm_entropy_features),
    **dict.fromkeys(_ORIENTED_COHERENCE_FEATURES, _extract_oriented_coherence_features),
}


@lru_cache(maxsize=1)
def _feature_extractors() -> dict[str, _FeatureExtractor]:
    from mobgap.weartime.xgboost._orientation_invariant import (  # noqa: PLC0415 - Avoid circular import with helper module.
        ORIENTATION_INVARIANT_FEATURE_EXTRACTORS,
    )

    return {**_ORIENTED_FEATURE_EXTRACTORS, **ORIENTATION_INVARIANT_FEATURE_EXTRACTORS}


def extract_features_batched(  # noqa: PLR0917 - Preserve the established feature extraction API.
    df: pd.DataFrame | np.ndarray,
    window_start_end: np.ndarray,
    acc_axes: tuple[str, str, str] = ("acc_is", "acc_ml", "acc_pa"),
    gyr_axes: tuple[str, str, str] = ("gyr_is", "gyr_ml", "gyr_pa"),
    fs: float = 100.0,
    dt: float | None = None,
    lf_band: tuple[float, float] = (0.0, 0.5),
    noise_floor: float = 0.05,
    near_zero_thr: float = 0.02,
    rolling_win: int = 10,
    feature_names: Sequence[str] = (),
) -> pd.DataFrame:
    """Extract any subset or mix of supported XGBoost wear-time features."""
    requested = tuple(feature_names or FEATURE_ORDER_90PCT)
    registry = _feature_extractors()
    unknown = set(requested) - registry.keys()
    if unknown:
        raise ValueError(f"Unsupported XGBoost feature(s): {sorted(unknown)}")
    if len(window_start_end) == 0:
        return pd.DataFrame(columns=list(requested))

    starts = window_start_end[:, 0].astype(np.int64, copy=False)
    window_samples = int(window_start_end[0, 1] - window_start_end[0, 0])
    if not np.all(window_start_end[:, 1] - window_start_end[:, 0] == window_samples):
        raise ValueError("Batched feature extraction requires fixed-size windows.")
    if any(name in _FULL_FEATURE_SET for name in requested) and window_samples != int(5.0 * fs):
        warnings.warn(
            f"Input window duration is {window_samples / fs:.2f}s. "
            f"Model was trained on 5.0s windows. Performance may be affected.",
            UserWarning,
            stacklevel=2,
        )

    acc_data, gyr_data = _windowed_sensor_arrays(df, starts, window_samples, acc_axes, gyr_axes)
    batch = _WindowBatch(
        acc=acc_data,
        gyr=gyr_data,
        fs=fs,
        dt=1.0 / fs if dt is None else dt,
        lf_band=lf_band,
        noise_floor=noise_floor,
        near_zero_thr=near_zero_thr,
        rolling_win=rolling_win,
    )
    computed: dict[str, np.ndarray] = {}
    for extractor in dict.fromkeys(registry[name] for name in requested):
        computed.update(extractor(batch))
    return pd.DataFrame({name: computed[name] for name in requested})
