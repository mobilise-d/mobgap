"""IMU feature extraction preserving the original feature definitions.

The historical ``*_energy_ratio`` keys calculate ``sum(abs(x)) / (sum(abs(y)) + 1e-12)``.
The ``*_psd_ratio`` keys calculate ``sum(abs(rfft(x))) / (sum(abs(rfft(y))) + 1e-12)``.
These are amplitude ratios, not ratios of squared energy or power spectral density.
Both extraction variants retain these names and formulas from the original implementation.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence  # noqa: TC003 - Keep annotations available for runtime inspection.
from functools import lru_cache
from math import log2
from typing import NamedTuple

import numpy as np
import pandas as pd
from numba import njit
from scipy import __version__ as scipy_version
from scipy.fft import rfft, rfftfreq
from scipy.signal import find_peaks, get_window
from scipy.stats import kurtosis, skew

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


class _PreparedRecording(NamedTuple):
    """Lightweight recording metadata shared by chunked feature extraction."""

    sensor_data: np.ndarray
    window_samples: int
    step_samples: int
    dt: float


def _prepare_lightweight_recording(
    sensor_data: np.ndarray, window_samples: int, step_samples: int, dt: float
) -> _PreparedRecording:
    """Capture recording metadata without materializing full-recording intermediate buffers."""
    return _PreparedRecording(sensor_data, window_samples, step_samples, dt)


def _sensor_array_anatomical(
    data: pd.DataFrame | np.ndarray,
    acc_axes: tuple[str, str, str],
    gyr_axes: tuple[str, str, str],
) -> np.ndarray:
    """Return a 2D float32/float64 array ordered in anatomical BF_SENSOR_COLS order."""
    if isinstance(data, pd.DataFrame):
        sensor_frame = data.loc[:, BF_SENSOR_COLS]
        sensor_values = sensor_frame.to_numpy(copy=False)
        if sensor_values.dtype not in (np.float32, np.float64):
            sensor_values = sensor_frame.to_numpy(dtype=float, copy=False, na_value=np.nan)
        return sensor_values
    sensor_values = np.asarray(data)
    if sensor_values.dtype not in (np.float32, np.float64):
        sensor_values = sensor_values.astype(float)
    columns = (*acc_axes, *gyr_axes)
    if columns != tuple(BF_SENSOR_COLS):
        sensor_values = sensor_values[:, [columns.index(name) for name in BF_SENSOR_COLS]]
    return sensor_values


def _windowed_sensor_arrays(
    data: pd.DataFrame | np.ndarray,
    starts: np.ndarray,
    window_samples: int,
    acc_axes: tuple[str, str, str],
    gyr_axes: tuple[str, str, str],
) -> tuple[np.ndarray, np.ndarray]:
    """Build window views in anatomical order, using axis names to interpret array columns."""
    sensor_values = _sensor_array_anatomical(data, acc_axes, gyr_axes)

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


@njit(cache=True, nogil=True)
def _compute_norms_slice(sensor: np.ndarray, s0: int, n_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute float64 accelerometer and gyroscope vector norms for a contiguous recording slice."""
    acc_norm = np.empty(n_samples, dtype=np.float64)
    gyr_norm = np.empty(n_samples, dtype=np.float64)
    for i in range(n_samples):
        idx = s0 + i
        a0 = np.float64(sensor[idx, 0])
        a1 = np.float64(sensor[idx, 1])
        a2 = np.float64(sensor[idx, 2])
        acc_norm[i] = math.sqrt(a0 * a0 + a1 * a1 + a2 * a2)
        g0 = np.float64(sensor[idx, 3])
        g1 = np.float64(sensor[idx, 4])
        g2 = np.float64(sensor[idx, 5])
        gyr_norm[i] = math.sqrt(g0 * g0 + g1 * g1 + g2 * g2)
    return acc_norm, gyr_norm


@njit(cache=True, nogil=True)
def _block_time_stats_1d(  # noqa: C901, PLR0912, PLR0915, PLR0917 - Fused Numba kernel avoids repeated memory passes.
    sig: np.ndarray,
    s0: int,
    n_blocks: int,
    step: int,
    q: int,
    need_std: bool,
    higher_moments: bool,
    need_minmax: bool,
    need_abs_sum: bool,
    need_zcr: bool,
    need_burst: bool,
    need_perm_ent: bool,
    need_jerk_mean: bool,
    need_jerk_rms: bool,
    need_jerk_std: bool,
    need_jerk_peak: bool,
    need_mrm: bool,
    dt: float,
    rolling_win: int,
    zero_tolerance: float,
) -> tuple[np.ndarray, ...]:
    """Decompose overlapping windows into non-overlapping step blocks and merge via parallel central moments."""
    n_win = n_blocks - q + 1
    win_len = q * step
    inv_dt = 1.0 / dt
    need_m2 = need_std or higher_moments
    need_any_jerk = need_jerk_mean or need_jerk_rms or need_jerk_std or need_jerk_peak or need_mrm

    b_sum = np.empty(n_blocks, dtype=np.float64)
    b_mean = np.empty(n_blocks, dtype=np.float64)
    b_m2 = np.empty(n_blocks, dtype=np.float64) if need_m2 else np.empty(1, dtype=np.float64)
    b_m3 = np.empty(n_blocks, dtype=np.float64) if higher_moments else np.empty(1, dtype=np.float64)
    b_m4 = np.empty(n_blocks, dtype=np.float64) if higher_moments else np.empty(1, dtype=np.float64)
    b_sq = np.empty(n_blocks, dtype=np.float64)
    b_min = np.empty(n_blocks, dtype=np.float64) if need_minmax else np.empty(1, dtype=np.float64)
    b_max = np.empty(n_blocks, dtype=np.float64) if need_minmax else np.empty(1, dtype=np.float64)
    b_nan = np.zeros(n_blocks, dtype=np.uint8) if need_minmax else np.zeros(1, dtype=np.uint8)
    b_abs = np.empty(n_blocks, dtype=np.float64) if need_abs_sum else np.empty(1, dtype=np.float64)
    b_zcr = np.empty(n_blocks, dtype=np.int64) if need_zcr else np.empty(1, dtype=np.int64)
    b_burst = np.empty(n_blocks, dtype=np.int64) if need_burst else np.empty(1, dtype=np.int64)
    b_pe = np.zeros((n_blocks, 6), dtype=np.int64) if need_perm_ent else np.zeros((1, 6), dtype=np.int64)

    b_j_abs = np.empty(n_blocks, dtype=np.float64) if (need_jerk_mean or need_mrm) else np.empty(1, dtype=np.float64)
    b_j_sum = np.empty(n_blocks, dtype=np.float64) if need_jerk_std else np.empty(1, dtype=np.float64)
    b_j_m2 = np.empty(n_blocks, dtype=np.float64) if need_jerk_std else np.empty(1, dtype=np.float64)
    b_j_sq = np.empty(n_blocks, dtype=np.float64) if need_jerk_rms else np.empty(1, dtype=np.float64)
    b_j_peak = np.empty(n_blocks, dtype=np.float64) if need_jerk_peak else np.empty(1, dtype=np.float64)

    for b in range(n_blocks):
        base = s0 + b * step
        origin = np.float64(sig[base])
        total = 0.0
        comp = 0.0
        sq_sum = 0.0
        mn = np.inf
        mx = -np.inf
        hn = np.uint8(0)
        asum = 0.0
        for i in range(step):
            v = np.float64(sig[base + i])
            adj = v - comp
            upd = total + adj
            comp = (upd - total) - adj
            total = upd
            sq_sum += v * v
            if need_minmax:
                mn = min(mn, v)
                mx = max(mx, v)
                if np.isnan(v):
                    hn = np.uint8(1)
            if need_abs_sum:
                asum += abs(v)
        mean = total / step
        b_sum[b] = total
        b_mean[b] = mean
        b_sq[b] = sq_sum
        if need_minmax:
            b_min[b] = mn
            b_max[b] = mx
            b_nan[b] = hn
        if need_abs_sum:
            b_abs[b] = asum

        if need_m2:
            moff = mean - origin
            m2 = 0.0
            m3 = 0.0
            m4 = 0.0
            for i in range(step):
                d = (np.float64(sig[base + i]) - origin) - moff
                d2 = d * d
                m2 += d2
                if higher_moments:
                    m3 += d2 * d
                    m4 += d2 * d2
            b_m2[b] = m2
            if higher_moments:
                b_m3[b] = m3
                b_m4[b] = m4

        if need_zcr:
            zc = 0
            prev_neg = math.copysign(1.0, np.float64(sig[base])) < 0.0
            for i in range(1, step):
                cur_neg = math.copysign(1.0, np.float64(sig[base + i])) < 0.0
                if cur_neg != prev_neg:
                    zc += 1
                prev_neg = cur_neg
            b_zcr[b] = zc

        if need_burst:
            bc = 0
            for i in range(1, step - 1):
                vi = sig[base + i]
                if vi > sig[base + i - 1] and vi > sig[base + i + 1]:
                    bc += 1
            b_burst[b] = bc

        if need_perm_ent:
            for i in range(step - 2):
                p = _ordinal_pattern_order3(sig[base + i], sig[base + i + 1], sig[base + i + 2])
                b_pe[b, p] += 1

        if need_any_jerk:
            j_abs = 0.0
            j_sum = 0.0
            j_sq = 0.0
            j_pk = 0.0
            for i in range(step - 1):
                dv = np.float64(sig[base + i + 1]) - np.float64(sig[base + i])
                if need_jerk_mean or need_mrm:
                    j_abs += abs(dv)
                if need_jerk_std:
                    j_sum += dv
                if need_jerk_rms:
                    j_sq += dv * dv
                if need_jerk_peak:
                    adv = abs(dv)
                    if adv > j_pk or np.isnan(adv):
                        j_pk = adv
            if need_jerk_mean or need_mrm:
                b_j_abs[b] = j_abs
            if need_jerk_rms:
                b_j_sq[b] = j_sq
            if need_jerk_peak:
                b_j_peak[b] = j_pk
            if need_jerk_std:
                j_mean = j_sum / (step - 1) if step > 1 else 0.0
                jm2 = 0.0
                for i in range(step - 1):
                    d = (np.float64(sig[base + i + 1]) - np.float64(sig[base + i])) - j_mean
                    jm2 += d * d
                b_j_sum[b] = j_sum
                b_j_m2[b] = jm2

    out_mean = np.empty(n_win, dtype=np.float64)
    out_std = np.empty(n_win, dtype=np.float64) if need_std else np.empty(1, dtype=np.float64)
    out_rms = np.empty(n_win, dtype=np.float64)
    out_min = np.empty(n_win, dtype=np.float64) if need_minmax else np.empty(1, dtype=np.float64)
    out_max = np.empty(n_win, dtype=np.float64) if need_minmax else np.empty(1, dtype=np.float64)
    out_skew = np.full(n_win, np.nan, dtype=np.float64) if higher_moments else np.empty(1, dtype=np.float64)
    out_kurt = np.full(n_win, np.nan, dtype=np.float64) if higher_moments else np.empty(1, dtype=np.float64)
    out_msq = np.empty(n_win, dtype=np.float64)
    out_abs = np.empty(n_win, dtype=np.float64) if need_abs_sum else np.empty(1, dtype=np.float64)
    out_zcr = np.empty(n_win, dtype=np.float64) if need_zcr else np.empty(1, dtype=np.float64)
    out_burst = np.empty(n_win, dtype=np.int64) if need_burst else np.empty(1, dtype=np.int64)
    out_pe = np.empty(n_win, dtype=np.float64) if need_perm_ent else np.empty(1, dtype=np.float64)
    out_j_mean = np.empty(n_win, dtype=np.float64) if need_jerk_mean else np.empty(1, dtype=np.float64)
    out_j_rms = np.empty(n_win, dtype=np.float64) if need_jerk_rms else np.empty(1, dtype=np.float64)
    out_j_std = np.empty(n_win, dtype=np.float64) if need_jerk_std else np.empty(1, dtype=np.float64)
    out_j_peak = np.empty(n_win, dtype=np.float64) if need_jerk_peak else np.empty(1, dtype=np.float64)
    out_mrm = np.empty(n_win, dtype=np.float64) if need_mrm else np.empty(1, dtype=np.float64)

    inv_log2_6 = 1.0 / log2(6.0)
    n_diff = win_len - 1
    mrm_denom = float(rolling_win * (n_diff - rolling_win + 1))

    for w in range(n_win):
        na = float(step)
        sum_a = b_sum[w]
        sum_comp = 0.0
        mean_a = b_mean[w]
        m2_a = b_m2[w] if need_m2 else 0.0
        m3_a = b_m3[w] if higher_moments else 0.0
        m4_a = b_m4[w] if higher_moments else 0.0
        sq_a = b_sq[w]
        mn_a = b_min[w] if need_minmax else 0.0
        mx_a = b_max[w] if need_minmax else 0.0
        hn = (b_nan[w] != 0) if need_minmax else False
        asum = b_abs[w] if need_abs_sum else 0.0

        for k in range(1, q):
            idx = w + k
            adj = b_sum[idx] - sum_comp
            upd = sum_a + adj
            sum_comp = (upd - sum_a) - adj
            sum_a = upd
            if need_m2:
                nb = float(step)
                nab = na + nb
                delta = b_mean[idx] - mean_a
                delta_n = delta / nab
                if higher_moments:
                    delta_n2 = delta_n * delta_n
                    m4_a = (
                        m4_a
                        + b_m4[idx]
                        + delta * delta_n * delta_n2 * na * nb * (na * na - na * nb + nb * nb)
                        + 6.0 * delta_n2 * (na * na * b_m2[idx] + nb * nb * m2_a)
                        + 4.0 * delta_n * (na * b_m3[idx] - nb * m3_a)
                    )
                    m3_a = (
                        m3_a
                        + b_m3[idx]
                        + delta * delta_n * delta_n * na * nb * (na - nb)
                        + 3.0 * delta_n * (na * b_m2[idx] - nb * m2_a)
                    )
                m2_a = m2_a + b_m2[idx] + delta * delta_n * na * nb
                mean_a = mean_a + delta_n * nb
                na = nab
            sq_a += b_sq[idx]
            if need_minmax:
                mn_a = min(mn_a, b_min[idx])
                mx_a = max(mx_a, b_max[idx])
                if b_nan[idx] != 0:
                    hn = True
            if need_abs_sum:
                asum += b_abs[idx]

        win_mean = sum_a / win_len
        out_mean[w] = win_mean
        out_msq[w] = sq_a / win_len
        out_rms[w] = math.sqrt(out_msq[w])
        if need_std:
            out_std[w] = math.sqrt(m2_a / (win_len - 1)) if win_len > 1 else np.nan
        if need_minmax:
            out_min[w] = np.nan if hn else mn_a
            out_max[w] = np.nan if hn else mx_a
        if need_abs_sum:
            out_abs[w] = asum

        if higher_moments:
            var = m2_a / win_len
            if var > (zero_tolerance * win_mean) ** 2:
                sk = (m3_a / win_len) / (var**1.5)
                ku = (m4_a / win_len) / (var * var)
                if win_len > 2:
                    sk *= math.sqrt(win_len * (win_len - 1)) / (win_len - 2)
                if win_len > 3:
                    ku = ((win_len * win_len - 1) * ku - 3.0 * (win_len - 1) ** 2) / (
                        (win_len - 2) * (win_len - 3)
                    ) + 3.0
                out_skew[w] = sk
                out_kurt[w] = ku

        if need_zcr:
            zc = 0
            for k in range(q):
                zc += b_zcr[w + k]
            for k in range(1, q):
                bnd = s0 + (w + k) * step
                if (math.copysign(1.0, np.float64(sig[bnd - 1])) < 0.0) != (
                    math.copysign(1.0, np.float64(sig[bnd])) < 0.0
                ):
                    zc += 1
            out_zcr[w] = zc / (win_len - 1)

        if need_burst:
            bc = 0
            for k in range(q):
                bc += b_burst[w + k]
            for k in range(1, q):
                bnd = s0 + (w + k) * step
                if sig[bnd - 1] > sig[bnd - 2] and sig[bnd - 1] > sig[bnd]:
                    bc += 1
                if sig[bnd] > sig[bnd - 1] and sig[bnd] > sig[bnd + 1]:
                    bc += 1
            out_burst[w] = bc

        if need_perm_ent:
            c0 = c1 = c2 = c3 = c4 = c5 = 0
            for k in range(q):
                idx = w + k
                c0 += b_pe[idx, 0]
                c1 += b_pe[idx, 1]
                c2 += b_pe[idx, 2]
                c3 += b_pe[idx, 3]
                c4 += b_pe[idx, 4]
                c5 += b_pe[idx, 5]
            for k in range(1, q):
                bnd = s0 + (w + k) * step
                for off in (-2, -1):
                    p = _ordinal_pattern_order3(sig[bnd + off], sig[bnd + off + 1], sig[bnd + off + 2])
                    if p == 0:
                        c0 += 1
                    elif p == 1:
                        c1 += 1
                    elif p == 2:
                        c2 += 1
                    elif p == 3:
                        c3 += 1
                    elif p == 4:
                        c4 += 1
                    else:
                        c5 += 1
            npats = float(win_len - 2)
            ent = 0.0
            if c0:
                pr = c0 / npats
                ent -= pr * log2(pr)
            if c1:
                pr = c1 / npats
                ent -= pr * log2(pr)
            if c2:
                pr = c2 / npats
                ent -= pr * log2(pr)
            if c3:
                pr = c3 / npats
                ent -= pr * log2(pr)
            if c4:
                pr = c4 / npats
                ent -= pr * log2(pr)
            if c5:
                pr = c5 / npats
                ent -= pr * log2(pr)
            out_pe[w] = ent * inv_log2_6

        if need_any_jerk:
            j_abs = 0.0
            j_sq = 0.0
            j_pk = 0.0
            for k in range(q):
                idx = w + k
                if need_jerk_mean or need_mrm:
                    j_abs += b_j_abs[idx]
                if need_jerk_rms:
                    j_sq += b_j_sq[idx]
                if need_jerk_peak and (b_j_peak[idx] > j_pk or np.isnan(b_j_peak[idx])):
                    j_pk = b_j_peak[idx]
            for k in range(1, q):
                bnd = s0 + (w + k) * step
                dv = np.float64(sig[bnd]) - np.float64(sig[bnd - 1])
                if need_jerk_mean or need_mrm:
                    j_abs += abs(dv)
                if need_jerk_rms:
                    j_sq += dv * dv
                if need_jerk_peak:
                    adv = abs(dv)
                    if adv > j_pk or np.isnan(adv):
                        j_pk = adv

            if need_jerk_mean:
                out_j_mean[w] = (j_abs / n_diff) * inv_dt
            if need_jerk_rms:
                out_j_rms[w] = math.sqrt(j_sq / n_diff) * inv_dt
            if need_jerk_peak:
                out_j_peak[w] = j_pk * inv_dt
            if need_jerk_std:
                n_a = float(step - 1)
                mean_ja = b_j_sum[w] / n_a
                m2_ja = b_j_m2[w]
                for k in range(1, q):
                    bnd = s0 + (w + k) * step
                    dv = np.float64(sig[bnd]) - np.float64(sig[bnd - 1])
                    d1 = dv - mean_ja
                    n_a += 1.0
                    mean_ja += d1 / n_a
                    m2_ja += d1 * (dv - mean_ja)
                    n_b = float(step - 1)
                    mean_jb = b_j_sum[w + k] / n_b
                    n_ab = n_a + n_b
                    d2 = mean_jb - mean_ja
                    m2_ja = m2_ja + b_j_m2[w + k] + d2 * d2 * n_a * n_b / n_ab
                    mean_ja = mean_ja + d2 * n_b / n_ab
                    n_a = n_ab
                out_j_std[w] = math.sqrt(m2_ja / (n_diff - 1)) * inv_dt
            if need_mrm:
                w_base = s0 + w * step
                corr = 0.0
                for ii in range(rolling_win - 1):
                    w_diff = float(rolling_win - (ii + 1))
                    d_left = abs(np.float64(sig[w_base + ii + 1]) - np.float64(sig[w_base + ii]))
                    d_right = abs(np.float64(sig[w_base + n_diff - ii]) - np.float64(sig[w_base + n_diff - 1 - ii]))
                    corr += w_diff * (d_left + d_right)
                out_mrm[w] = (rolling_win * j_abs - corr) / mrm_denom

    return (
        out_mean,
        out_std,
        out_rms,
        out_min,
        out_max,
        out_skew,
        out_kurt,
        out_msq,
        out_abs,
        out_zcr,
        out_burst,
        out_pe,
        out_j_mean,
        out_j_rms,
        out_j_std,
        out_j_peak,
        out_mrm,
    )


@njit(cache=True, nogil=True)
def _merge_adjacent_sorted_pairs(sorted_blocks: np.ndarray, has_nan: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Merge each adjacent pair (b, b+1) of sorted length-step blocks into a sorted length-(2*step) array."""
    n_blocks, step = sorted_blocks.shape
    n_pairs = n_blocks - 1
    pairs = np.empty((n_pairs, 2 * step), dtype=sorted_blocks.dtype)
    pair_nan = np.zeros(n_pairs, dtype=np.uint8)
    for p in range(n_pairs):
        if has_nan[p] or has_nan[p + 1]:
            pair_nan[p] = np.uint8(1)
            continue
        i = 0
        j = 0
        out_i = 0
        while i < step and j < step:
            va = sorted_blocks[p, i]
            vb = sorted_blocks[p + 1, j]
            if va <= vb:
                pairs[p, out_i] = va
                i += 1
            else:
                pairs[p, out_i] = vb
                j += 1
            out_i += 1
        while i < step:
            pairs[p, out_i] = sorted_blocks[p, i]
            i += 1
            out_i += 1
        while j < step:
            pairs[p, out_i] = sorted_blocks[p + 1, j]
            j += 1
            out_i += 1
    return pairs, pair_nan


@njit(cache=True, nogil=True, inline="always")
def _kth_pair_two_sorted(a: np.ndarray, b: np.ndarray, k: int) -> tuple[float, float]:
    """Return the (k-th, (k+1)-th) smallest elements (0-indexed) of two equal-length sorted arrays."""
    m = len(a)
    tot = k + 1
    lo = tot - m if tot > m else 0
    hi = tot if tot < m else m
    while lo < hi:
        i = (lo + hi) >> 1
        j = tot - i
        if a[i] < b[j - 1]:
            lo = i + 1
        else:
            hi = i
    i = lo
    j = tot - i
    if i == 0:
        v_k = np.float64(b[j - 1])
    elif j == 0:
        v_k = np.float64(a[i - 1])
    else:
        va = np.float64(a[i - 1])
        vb = np.float64(b[j - 1])
        v_k = va if va >= vb else vb

    if i == m:
        v_k1 = np.float64(b[j])
    elif j == m:
        v_k1 = np.float64(a[i])
    else:
        va = np.float64(a[i])
        vb = np.float64(b[j])
        v_k1 = va if va <= vb else vb
    return v_k, v_k1


@njit(cache=True, nogil=True)
def _median_from_halves(halves: np.ndarray, half_nan: np.ndarray, offset: int) -> np.ndarray:
    """Compute exact medians for windows composed of halves[w] and halves[w + offset]."""
    n_halves, m = halves.shape
    n_win = n_halves - offset
    n_val = 2 * m
    k_lo = (n_val - 1) >> 1
    even = (n_val & 1) == 0
    res = np.empty(n_win, dtype=np.float64)
    for w in range(n_win):
        if half_nan[w] or half_nan[w + offset]:
            res[w] = np.nan
        else:
            v0, v1 = _kth_pair_two_sorted(halves[w], halves[w + offset], k_lo)
            res[w] = 0.5 * (v0 + v1) if even else v0
    return res


@njit(cache=True, nogil=True)
def _iqr_from_halves(halves: np.ndarray, half_nan: np.ndarray, offset: int) -> np.ndarray:
    """Compute exact IQRs with float64 quartile interpolation from sorted window halves."""
    n_halves, m = halves.shape
    n_win = n_halves - offset
    n_val = 2 * m
    q25_pos = (n_val - 1) * 0.25
    q75_pos = (n_val - 1) * 0.75
    q25_lo = math.floor(q25_pos)
    q75_lo = math.floor(q75_pos)
    f25 = q25_pos - q25_lo
    f75 = q75_pos - q75_lo
    res = np.empty(n_win, dtype=np.float64)
    for w in range(n_win):
        if half_nan[w] or half_nan[w + offset]:
            res[w] = np.nan
        else:
            a25, b25 = _kth_pair_two_sorted(halves[w], halves[w + offset], q25_lo)
            a75, b75 = _kth_pair_two_sorted(halves[w], halves[w + offset], q75_lo)
            q25 = (1.0 - f25) * a25 + f25 * b25
            q75 = (1.0 - f75) * a75 + f75 * b75
            res[w] = q75 - q25
    return res


def _order_stat_from_blocks(sig: np.ndarray, s0: int, n_blocks: int, step: int, q: int, *, kind: str) -> np.ndarray:
    """Compute exact median or IQR using block-sorted halves for q in (2, 4), or numpy fallback."""
    sl = sig[s0 : s0 + n_blocks * step]
    if q in (2, 4):
        blocks = np.ascontiguousarray(sl.reshape(n_blocks, step))
        sorted_blocks = np.sort(blocks, axis=1)
        has_nan = np.isnan(sorted_blocks[:, -1]).view(np.uint8)
        if q == 4:
            halves, half_nan = _merge_adjacent_sorted_pairs(sorted_blocks, has_nan)
            offset = 2
        else:
            halves, half_nan = sorted_blocks, has_nan
            offset = 1
        if kind == "median":
            return _median_from_halves(halves, half_nan, offset)
        return _iqr_from_halves(halves, half_nan, offset)
    wv = np.lib.stride_tricks.sliding_window_view(sl, q * step)[::step]
    return np.median(wv, axis=1) if kind == "median" else _batched_iqr(wv)


@lru_cache(maxsize=None)  # noqa: UP033 - Use the Python 3.8-compatible spelling.
def _spectral_slope_weights(n_values: int, fs: float) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Precompute frequencies, Hann scale, and linear-regression slope weights for positive frequencies."""
    frequencies, _, scale = _welch_frequencies_and_window(n_values, fs)
    pos_freq = frequencies[1:]
    log_f = np.log(pos_freq) if len(pos_freq) else np.empty(0, dtype=np.float64)
    if len(log_f) > 2:
        n_pf = float(len(log_f))
        sum_x = float(np.sum(log_f))
        denom = float(np.sum(log_f * log_f) - sum_x * sum_x / n_pf)
        w_slope = (log_f - sum_x / n_pf) / denom if denom != 0.0 else np.zeros_like(log_f)
    else:
        w_slope = np.zeros_like(log_f)
    return frequencies, log_f, scale, w_slope


@njit(cache=True, nogil=True)
def _hann_pxx_and_nonlog_features(  # noqa: C901, PLR0912, PLR0915, PLR0917 - Fused L1/L2 spectral kernel.
    spec: np.ndarray,
    mean_vals: np.ndarray,
    n_values: int,
    frequencies: np.ndarray,
    scale: float,
    lf_lo: float,
    lf_hi: float,
    need_raw_sum: bool,
    need_total: bool,
    need_lf_hf: bool,
    need_centroid: bool,
    need_entropy: bool,
    n_peaks: int,
    pxx_out: np.ndarray,
) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Derive periodic-Hann Welch PSD and unwindowed |rfft| sum from centered rfft(x - mean)."""
    n_rows, n_bins = spec.shape
    raw_sum = np.empty(n_rows, dtype=np.float64) if need_raw_sum else np.empty(1, dtype=np.float64)
    psd_total = np.empty(n_rows, dtype=np.float64) if need_total else np.empty(1, dtype=np.float64)
    lf_power = np.empty(n_rows, dtype=np.float64) if need_lf_hf else np.empty(1, dtype=np.float64)
    hf_power = np.empty(n_rows, dtype=np.float64) if need_lf_hf else np.empty(1, dtype=np.float64)
    centroid = np.empty(n_rows, dtype=np.float64) if need_centroid else np.empty(1, dtype=np.float64)
    entropy = np.empty(n_rows, dtype=np.float64) if need_entropy else np.empty(1, dtype=np.float64)
    peaks = np.zeros((n_rows, n_peaks), dtype=np.float64) if n_peaks > 0 else np.empty((1, 1), dtype=np.float64)
    even_n = (n_values % 2) == 0
    all_pos = True

    for row in range(n_rows):
        r_sum = abs(mean_vals[row] * n_values) if need_raw_sum else 0.0
        tot = 0.0
        w_sum = 0.0
        lf_p = 0.0
        hf_p = 0.0

        # Periodic Hann window in frequency domain: H[k] = 0.5*X[k] - 0.25*(X[k-1] + X[k+1]), with X[0] = 0.
        p0 = (-0.5 * spec[row, 1].real) ** 2 * scale if n_bins > 1 else 0.0
        pxx_out[row, 0] = p0
        tot = p0
        if need_lf_hf and frequencies[0] >= lf_lo and frequencies[0] <= lf_hi:
            lf_p += p0

        for k in range(1, n_bins - 1):
            xr = spec[row, k].real
            xi = spec[row, k].imag
            if need_raw_sum:
                r_sum += math.sqrt(xr * xr + xi * xi)
            pr = 0.0 if k == 1 else spec[row, k - 1].real
            pi = 0.0 if k == 1 else spec[row, k - 1].imag
            nr = spec[row, k + 1].real
            ni = spec[row, k + 1].imag
            hr = 0.5 * xr - 0.25 * (pr + nr)
            hi = 0.5 * xi - 0.25 * (pi + ni)
            p = (hr * hr + hi * hi) * (2.0 * scale)
            pxx_out[row, k] = p
            if not (p > 0.0):
                all_pos = False
            tot += p
            if need_centroid:
                w_sum += p * frequencies[k]
            if need_lf_hf:
                fk = frequencies[k]
                if fk >= lf_lo and fk <= lf_hi:
                    lf_p += p
                elif fk > lf_hi:
                    hf_p += p

        if n_bins > 1:
            k = n_bins - 1
            xr = spec[row, k].real
            xi = spec[row, k].imag
            if need_raw_sum:
                r_sum += math.sqrt(xr * xr + xi * xi)
            pr = 0.0 if k == 1 else spec[row, k - 1].real
            pi = 0.0 if k == 1 else spec[row, k - 1].imag
            if even_n:
                hr = 0.5 * xr - 0.5 * pr
                hi = 0.5 * xi
                p = (hr * hr + hi * hi) * scale
            else:
                hr = 0.5 * xr - 0.25 * (pr + xr)
                hi = 0.5 * xi - 0.25 * (pi - xi)
                p = (hr * hr + hi * hi) * (2.0 * scale)
            pxx_out[row, k] = p
            if not (p > 0.0):
                all_pos = False
            tot += p
            if need_centroid:
                w_sum += p * frequencies[k]
            if need_lf_hf:
                fk = frequencies[k]
                if fk >= lf_lo and fk <= lf_hi:
                    lf_p += p
                elif fk > lf_hi:
                    hf_p += p

        if need_raw_sum:
            raw_sum[row] = r_sum
        if need_total:
            psd_total[row] = tot
        if need_lf_hf:
            lf_power[row] = lf_p
            hf_power[row] = hf_p
        if need_centroid:
            centroid[row] = (w_sum / tot) if tot != 0.0 else 0.0
        if need_entropy:
            if tot <= 0.0:
                entropy[row] = 0.0
            else:
                inv_tot = 1.0 / tot
                ent = 0.0
                for k in range(n_bins):
                    pn = pxx_out[row, k] * inv_tot
                    ent -= pn * math.log(pn + 1e-12)
                entropy[row] = ent
        if n_peaks > 0 and n_bins >= 3:
            top_v0 = top_v1 = top_v2 = -1.0
            top_f0 = top_f1 = top_f2 = 0.0
            k = 1
            while k < n_bins - 1:
                pk = pxx_out[row, k]
                if pk > pxx_out[row, k - 1]:
                    if pk > pxx_out[row, k + 1]:
                        freq = frequencies[k]
                        if pk > top_v0:
                            top_v2, top_f2 = top_v1, top_f1
                            top_v1, top_f1 = top_v0, top_f0
                            top_v0, top_f0 = pk, freq
                        elif pk > top_v1:
                            top_v2, top_f2 = top_v1, top_f1
                            top_v1, top_f1 = pk, freq
                        elif pk > top_v2:
                            top_v2, top_f2 = pk, freq
                        k += 2
                        continue
                    if pk == pxx_out[row, k + 1]:
                        ahead = k + 1
                        while ahead < n_bins - 1 and pxx_out[row, ahead] == pk:
                            ahead += 1
                        if pxx_out[row, ahead] < pk:
                            mid_k = (k + ahead - 1) >> 1
                            freq = frequencies[mid_k]
                            if pk > top_v0:
                                top_v2, top_f2 = top_v1, top_f1
                                top_v1, top_f1 = top_v0, top_f0
                                top_v0, top_f0 = pk, freq
                            elif pk > top_v1:
                                top_v2, top_f2 = top_v1, top_f1
                                top_v1, top_f1 = pk, freq
                            elif pk > top_v2:
                                top_v2, top_f2 = pk, freq
                        k = ahead
                        continue
                k += 1
            peaks[row, 0] = top_f0
            if n_peaks > 1:
                peaks[row, 1] = top_f1
            if n_peaks > 2:
                peaks[row, 2] = top_f2

    return all_pos, raw_sum, psd_total, lf_power, hf_power, centroid, entropy, peaks


def _extract_spectral_features_l2(  # noqa: C901 - Dispatches requested spectral outputs from one L2 FFT pass.
    windows: np.ndarray,
    means: np.ndarray,
    fs: float,
    lf_band: tuple[float, float],
    *,
    need_raw_sum: bool,
    need_total: bool,
    need_lf_hf: bool,
    need_centroid: bool,
    need_entropy: bool,
    need_slope: bool,
    n_peaks: int,
) -> tuple[np.ndarray, ...]:
    """Compute Welch PSD features and unwindowed |rfft| sum in L2-resident 256-window sub-batches."""
    n_win, window_samples = windows.shape
    frequencies, _log_f, scale, w_slope = _spectral_slope_weights(window_samples, fs)
    n_bins = len(frequencies)
    sub_batch = min(256, n_win)

    raw_sum = np.empty(n_win, dtype=np.float64) if need_raw_sum else np.empty(0, dtype=np.float64)
    psd_total = np.empty(n_win, dtype=np.float64) if need_total else np.empty(0, dtype=np.float64)
    lf_power = np.empty(n_win, dtype=np.float64) if need_lf_hf else np.empty(0, dtype=np.float64)
    hf_power = np.empty(n_win, dtype=np.float64) if need_lf_hf else np.empty(0, dtype=np.float64)
    centroid = np.empty(n_win, dtype=np.float64) if need_centroid else np.empty(0, dtype=np.float64)
    entropy = np.empty(n_win, dtype=np.float64) if need_entropy else np.empty(0, dtype=np.float64)
    slope = np.empty(n_win, dtype=np.float64) if need_slope else np.empty(0, dtype=np.float64)
    peaks = np.empty((n_win, n_peaks), dtype=np.float64) if n_peaks > 0 else np.empty((0, 0), dtype=np.float64)

    buf_centered = np.empty((sub_batch, window_samples), dtype=np.float64)
    buf_pxx = np.empty((sub_batch, n_bins), dtype=np.float64)
    buf_log_p = np.empty((sub_batch, max(n_bins - 1, 0)), dtype=np.float64)

    lf_lo, lf_hi = float(lf_band[0]), float(lf_band[1])
    for start in range(0, n_win, sub_batch):
        end = min(start + sub_batch, n_win)
        nw = end - start
        bc = buf_centered[:nw]
        bp = buf_pxx[:nw]
        np.subtract(windows[start:end], means[start:end, None], out=bc, dtype=np.float64)
        spec = rfft(bc, axis=1, workers=1)
        all_pos, rs, tot, lfp, hfp, cent, ent, pk = _hann_pxx_and_nonlog_features(
            spec,
            means[start:end],
            window_samples,
            frequencies,
            scale,
            lf_lo,
            lf_hi,
            need_raw_sum,
            need_total,
            need_lf_hf,
            need_centroid,
            need_entropy,
            n_peaks,
            bp,
        )
        if need_raw_sum:
            raw_sum[start:end] = rs
        if need_total:
            psd_total[start:end] = tot
        if need_lf_hf:
            lf_power[start:end] = lfp
            hf_power[start:end] = hfp
        if need_centroid:
            centroid[start:end] = cent
        if need_entropy:
            entropy[start:end] = ent
        if n_peaks > 0:
            peaks[start:end] = pk
        if need_slope:
            if n_bins - 1 <= 2:
                slope[start:end] = 0.0
            elif all_pos:
                blp = buf_log_p[:nw]
                np.log(bp[:, 1:], out=blp)
                slope[start:end] = blp @ w_slope
            else:
                slope[start:end] = _batched_spectral_slope(frequencies, bp)

    return raw_sum, psd_total, lf_power, hf_power, centroid, entropy, slope, peaks


def _extract_features_90pct_dict_fast(  # noqa: PLR0915, PLR0917 - Fast path for uniform stepped windows.
    sensor_values: np.ndarray,
    starts: np.ndarray,
    window_samples: int,
    step_samples: int,
    fs: float,
    dt: float,
    lf_band: tuple[float, float],
    rolling_win: int,
    requested: set[str],
) -> dict[str, np.ndarray]:
    """Compute lightweight 90% features using block decomposition, pair-sorted order stats, and L2 Hann-in-freq FFT."""
    n_win = len(starts)
    q = window_samples // step_samples
    s0 = int(starts[0])
    n_blocks = n_win + q - 1
    n_samples = n_blocks * step_samples

    acc_norm, gyr_norm = _compute_norms_slice(sensor_values, s0, n_samples)
    acc_is = sensor_values[:, 0]
    acc_ml = sensor_values[:, 1]
    acc_pa = sensor_values[:, 2]
    gyr_is = sensor_values[:, 3]
    gyr_ml = sensor_values[:, 4]
    gyr_pa = sensor_values[:, 5]

    zt = float(_MOMENT_ZERO_TOLERANCE)
    st_acc_is = _block_time_stats_1d(
        acc_is,
        s0,
        n_blocks,
        step_samples,
        q,
        False,
        False,
        True,
        True,
        True,
        False,
        True,
        True,
        False,
        True,
        False,
        False,
        dt,
        rolling_win,
        zt,
    )
    st_acc_ml = _block_time_stats_1d(
        acc_ml,
        s0,
        n_blocks,
        step_samples,
        q,
        False,
        False,
        False,
        True,
        False,
        False,
        True,
        False,
        False,
        False,
        False,
        False,
        dt,
        rolling_win,
        zt,
    )
    st_acc_pa = _block_time_stats_1d(
        acc_pa,
        s0,
        n_blocks,
        step_samples,
        q,
        True,
        False,
        True,
        True,
        False,
        False,
        True,
        False,
        False,
        False,
        False,
        False,
        dt,
        rolling_win,
        zt,
    )
    st_acc_nm = _block_time_stats_1d(
        acc_norm,
        0,
        n_blocks,
        step_samples,
        q,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
        True,
        True,
        False,
        dt,
        rolling_win,
        zt,
    )
    st_gyr_is = _block_time_stats_1d(
        gyr_is,
        s0,
        n_blocks,
        step_samples,
        q,
        True,
        True,
        False,
        True,
        True,
        False,
        True,
        True,
        True,
        False,
        False,
        False,
        dt,
        rolling_win,
        zt,
    )
    st_gyr_ml = _block_time_stats_1d(
        gyr_ml,
        s0,
        n_blocks,
        step_samples,
        q,
        False,
        False,
        False,
        True,
        False,
        False,
        False,
        False,
        True,
        False,
        False,
        False,
        dt,
        rolling_win,
        zt,
    )
    st_gyr_pa = _block_time_stats_1d(
        gyr_pa,
        s0,
        n_blocks,
        step_samples,
        q,
        False,
        False,
        False,
        True,
        True,
        False,
        False,
        True,
        False,
        False,
        False,
        False,
        dt,
        rolling_win,
        zt,
    )
    st_gyr_nm = _block_time_stats_1d(
        gyr_norm,
        0,
        n_blocks,
        step_samples,
        q,
        False,
        True,
        False,
        False,
        False,
        True,
        True,
        False,
        False,
        False,
        False,
        True,
        dt,
        rolling_win,
        zt,
    )

    def _maybe_order(name: str, sig: np.ndarray, offset: int, kind: str) -> np.ndarray:
        if name not in requested:
            return np.empty(0, dtype=np.float64)
        return _order_stat_from_blocks(sig, offset, n_blocks, step_samples, q, kind=kind)

    med_acc_is = _maybe_order("acc_is_median", acc_is, s0, "median")
    med_acc_ml = _maybe_order("acc_ml_median", acc_ml, s0, "median")
    med_acc_pa = _maybe_order("acc_pa_median", acc_pa, s0, "median")
    med_acc_nm = _maybe_order("acc_norm_median", acc_norm, 0, "median")
    iqr_gyr_ml = _maybe_order("gyr_ml_iqr", gyr_ml, s0, "iqr")
    iqr_gyr_pa = _maybe_order("gyr_pa_iqr", gyr_pa, s0, "iqr")

    def _maybe_spec(
        sig: np.ndarray,
        offset: int,
        means: np.ndarray,
        *,
        need_raw_sum: bool,
        need_total: bool,
        need_lf_hf: bool,
        need_centroid: bool,
        need_entropy: bool,
        need_slope: bool,
        n_peaks: int,
    ) -> tuple[np.ndarray, ...]:
        if not (need_raw_sum or need_total or need_lf_hf or need_centroid or need_entropy or need_slope or n_peaks > 0):
            empty = np.empty(0, dtype=np.float64)
            return empty, empty, empty, empty, empty, empty, empty, np.empty((0, 0), dtype=np.float64)
        wv = np.lib.stride_tricks.sliding_window_view(sig[offset : offset + n_samples], window_samples)[::step_samples]
        return _extract_spectral_features_l2(
            wv,
            means,
            fs,
            lf_band,
            need_raw_sum=need_raw_sum,
            need_total=need_total,
            need_lf_hf=need_lf_hf,
            need_centroid=need_centroid,
            need_entropy=need_entropy,
            need_slope=need_slope,
            n_peaks=n_peaks,
        )

    need_acc_psd = bool(requested & {"acc_is_acc_pa_psd_ratio", "acc_is_acc_ml_psd_ratio", "acc_ml_acc_pa_psd_ratio"})
    need_gyr_psd = bool(requested & {"gyr_is_gyr_pa_psd_ratio", "gyr_ml_gyr_pa_psd_ratio"})

    sp_acc_is = _maybe_spec(
        acc_is,
        s0,
        st_acc_is[0],
        need_raw_sum=need_acc_psd,
        need_total=False,
        need_lf_hf=False,
        need_centroid=False,
        need_entropy=False,
        need_slope="acc_is_spectral_slope" in requested,
        n_peaks=0,
    )
    sp_acc_ml = _maybe_spec(
        acc_ml,
        s0,
        st_acc_ml[0],
        need_raw_sum=need_acc_psd,
        need_total=False,
        need_lf_hf=False,
        need_centroid=False,
        need_entropy=False,
        need_slope="acc_ml_spectral_slope" in requested,
        n_peaks=0,
    )
    sp_acc_pa = _maybe_spec(
        acc_pa,
        s0,
        st_acc_pa[0],
        need_raw_sum=need_acc_psd,
        need_total="acc_pa_psd_total" in requested,
        need_lf_hf=False,
        need_centroid="acc_pa_spectral_centroid" in requested,
        need_entropy=False,
        need_slope="acc_pa_spectral_slope" in requested,
        n_peaks=3 if (requested & {"acc_pa_dom_freq", "acc_pa_second_peak_freq", "acc_pa_third_peak_freq"}) else 0,
    )
    sp_acc_nm = _maybe_spec(
        acc_norm,
        0,
        st_acc_nm[0],
        need_raw_sum=False,
        need_total=False,
        need_lf_hf=False,
        need_centroid="acc_norm_spectral_centroid" in requested,
        need_entropy=False,
        need_slope="acc_norm_spectral_slope" in requested,
        n_peaks=2 if (requested & {"acc_norm_dom_freq", "acc_norm_second_peak_freq"}) else 0,
    )
    sp_gyr_is = _maybe_spec(
        gyr_is,
        s0,
        st_gyr_is[0],
        need_raw_sum=need_gyr_psd,
        need_total=False,
        need_lf_hf=False,
        need_centroid="gyr_is_spectral_centroid" in requested,
        need_entropy=False,
        need_slope="gyr_is_spectral_slope" in requested,
        n_peaks=0,
    )
    sp_gyr_ml = _maybe_spec(
        gyr_ml,
        s0,
        st_gyr_ml[0],
        need_raw_sum=need_gyr_psd,
        need_total=False,
        need_lf_hf=bool(requested & {"gyr_ml_lf_power", "gyr_ml_lf_hf_ratio"}),
        need_centroid="gyr_ml_spectral_centroid" in requested,
        need_entropy=False,
        need_slope="gyr_ml_spectral_slope" in requested,
        n_peaks=1 if "gyr_ml_dom_freq" in requested else 0,
    )
    sp_gyr_pa = _maybe_spec(
        gyr_pa,
        s0,
        st_gyr_pa[0],
        need_raw_sum=need_gyr_psd,
        need_total=False,
        need_lf_hf=False,
        need_centroid=False,
        need_entropy="gyr_pa_spectral_entropy" in requested,
        need_slope=False,
        n_peaks=0,
    )
    sp_gyr_nm = _maybe_spec(
        gyr_norm,
        0,
        st_gyr_nm[0],
        need_raw_sum=False,
        need_total=False,
        need_lf_hf=False,
        need_centroid=False,
        need_entropy=False,
        need_slope="gyr_norm_spectral_slope" in requested,
        n_peaks=0,
    )

    acc_axis_energy = np.column_stack([st_acc_is[7], st_acc_ml[7], st_acc_pa[7]])
    acc_dominant_idx = np.argmax(acc_axis_energy, axis=1)
    acc_axis_mean = np.column_stack([st_acc_is[0], st_acc_ml[0], st_acc_pa[0]])
    gyr_axis_energy = np.column_stack([st_gyr_is[7], st_gyr_ml[7], st_gyr_pa[7]])
    gyr_dominant_idx = np.argmax(gyr_axis_energy, axis=1)
    gyr_axis_mean = np.column_stack([st_gyr_is[0], st_gyr_ml[0], st_gyr_pa[0]])
    rows = np.arange(n_win)

    features: dict[str, np.ndarray] = {
        "acc_pa_std": st_acc_pa[1],
        "gyr_ml_spectral_centroid": sp_gyr_ml[4],
        "gyr_is_spectral_centroid": sp_gyr_is[4],
        "time_acc_norm_to_dominant_ratio": st_acc_nm[0] / (acc_axis_mean[rows, acc_dominant_idx] + 1e-12),
        "gyr_ml_lf_power": sp_gyr_ml[2],
        "gyr_ml_spectral_slope": sp_gyr_ml[6],
        "acc_pa_spectral_centroid": sp_acc_pa[4],
        "gyr_is_spectral_slope": sp_gyr_is[6],
        "gyr_pa_mean": st_gyr_pa[0],
        "acc_is_jerk_mean": st_acc_is[12],
        "gyr_is_std": st_gyr_is[1],
        "gyr_is_gyr_pa_energy_ratio": st_gyr_is[8] / (st_gyr_pa[8] + 1e-12),
        "gyr_ml_mean": st_gyr_ml[0],
        "acc_is_mean": st_acc_is[0],
        "axis_dominance_ratio": _safe_divide(np.max(gyr_axis_energy, axis=1), np.sum(gyr_axis_energy, axis=1)),
        "gyr_pa_rms": st_gyr_pa[2],
        "gyr_ml_iqr": iqr_gyr_ml,
        "acc_is_min": st_acc_is[3],
        "acc_pa_rms": st_acc_pa[2],
        "acc_is_acc_pa_psd_ratio": sp_acc_is[0] / (sp_acc_pa[0] + 1e-12) if need_acc_psd else np.empty(0),
        "acc_is_median": med_acc_is,
        "acc_jerk_std_norm": st_acc_nm[14],
        "gyr_is_mean": st_gyr_is[0],
        "gyr_ml_lf_hf_ratio": _safe_divide(sp_gyr_ml[2], sp_gyr_ml[3])
        if "gyr_ml_lf_hf_ratio" in requested
        else np.empty(0),
        "acc_is_max": st_acc_is[4],
        "acc_norm_spectral_centroid": sp_acc_nm[4],
        "gyr_ml_gyr_pa_energy_ratio": st_gyr_ml[8] / (st_gyr_pa[8] + 1e-12),
        "acc_pa_median": med_acc_pa,
        "acc_pa_second_peak_freq": sp_acc_pa[7][:, 1] if sp_acc_pa[7].size else np.empty(0),
        "acc_is_spectral_slope": sp_acc_is[6],
        "acc_is_acc_ml_psd_ratio": sp_acc_is[0] / (sp_acc_ml[0] + 1e-12) if need_acc_psd else np.empty(0),
        "gyr_is_perm_entropy": st_gyr_is[11],
        "gyr_is_gyr_pa_psd_ratio": sp_gyr_is[0] / (sp_gyr_pa[0] + 1e-12) if need_gyr_psd else np.empty(0),
        "moving_range_mean_norm": st_gyr_nm[16],
        "acc_norm_dom_freq": sp_acc_nm[7][:, 0] if sp_acc_nm[7].size else np.empty(0),
        "gyr_pa_jerk_mean": st_gyr_pa[12],
        "acc_is_perm_entropy": st_acc_is[11],
        "acc_ml_mean": st_acc_ml[0],
        "gyr_is_jerk_mean": st_gyr_is[12],
        "acc_jerk_rms_norm": st_acc_nm[13],
        "acc_pa_dom_freq": sp_acc_pa[7][:, 0] if sp_acc_pa[7].size else np.empty(0),
        "acc_norm_median": med_acc_nm,
        "gyr_is_kurtosis": st_gyr_is[6],
        "acc_ml_median": med_acc_ml,
        "gyr_pa_iqr": iqr_gyr_pa,
        "acc_ml_perm_entropy": st_acc_ml[11],
        "acc_pa_mean": st_acc_pa[0],
        "acc_jerk_peak_norm": st_acc_nm[15],
        "acc_ml_acc_pa_energy_ratio": st_acc_ml[8] / (st_acc_pa[8] + 1e-12),
        "gyr_norm_spectral_slope": sp_gyr_nm[6],
        "gyr_is_gyr_ml_energy_ratio": st_gyr_is[8] / (st_gyr_ml[8] + 1e-12),
        "acc_pa_max": st_acc_pa[4],
        "gyr_is_zcr": st_gyr_is[9],
        "acc_pa_perm_entropy": st_acc_pa[11],
        "acc_is_acc_ml_energy_ratio": st_acc_is[8] / (st_acc_ml[8] + 1e-12),
        "gyr_is_jerk_rms": st_gyr_is[13],
        "acc_norm_second_peak_freq": sp_acc_nm[7][:, 1] if sp_acc_nm[7].size else np.empty(0),
        "acc_is_jerk_std": st_acc_is[14],
        "gyr_norm_skew": st_gyr_nm[5],
        "acc_ml_spectral_slope": sp_acc_ml[6],
        "acc_pa_min": st_acc_pa[3],
        "acc_norm_mean": st_acc_nm[0],
        "acc_pa_psd_total": sp_acc_pa[1],
        "acc_pa_third_peak_freq": sp_acc_pa[7][:, 2] if sp_acc_pa[7].size else np.empty(0),
        "burst_count_norm": st_gyr_nm[10],
        "acc_is_zcr": st_acc_is[9],
        "acc_norm_rms": st_acc_nm[2],
        "gyr_pa_zcr": st_gyr_pa[9],
        "acc_ml_rms": st_acc_ml[2],
        "acc_pa_spectral_slope": sp_acc_pa[6],
        "acc_norm_spectral_slope": sp_acc_nm[6],
        "gyr_ml_jerk_rms": st_gyr_ml[13],
        "gyr_ml_gyr_pa_psd_ratio": sp_gyr_ml[0] / (sp_gyr_pa[0] + 1e-12) if need_gyr_psd else np.empty(0),
        "gyr_pa_spectral_entropy": sp_gyr_pa[5],
        "time_gyr_norm_to_dominant_ratio": st_gyr_nm[0] / (gyr_axis_mean[rows, gyr_dominant_idx] + 1e-12),
        "acc_ml_acc_pa_psd_ratio": sp_acc_ml[0] / (sp_acc_pa[0] + 1e-12) if need_acc_psd else np.empty(0),
        "gyr_ml_dom_freq": sp_gyr_ml[7][:, 0] if sp_gyr_ml[7].size else np.empty(0),
        "gyr_is_rms": st_gyr_is[2],
        "gyr_norm_perm_entropy": st_gyr_nm[11],
    }
    return features


def _extract_features_90pct_dict(  # noqa: PLR0915, PLR0917 - Preserve established extraction API.
    df: pd.DataFrame | np.ndarray,
    window_start_end: np.ndarray,
    acc_axes: tuple[str, str, str] = ("acc_is", "acc_ml", "acc_pa"),
    gyr_axes: tuple[str, str, str] = ("gyr_is", "gyr_ml", "gyr_pa"),
    fs: float = 100.0,
    dt: float = 0.01,
    lf_band: tuple[float, float] = (0.0, 0.5),
    rolling_win: int = 10,
    feature_names: Sequence[str] = (),
    *,
    _prepared: _PreparedRecording | None = None,
) -> tuple[Sequence[str], dict[str, np.ndarray]]:
    """Extract the 90% XGBoost feature dictionary for a batch of fixed-size windows."""
    selected_names = feature_names or FEATURE_ORDER_90PCT
    starts = window_start_end[:, 0].astype(np.int64, copy=False)
    window_samples = int(window_start_end[0, 1] - window_start_end[0, 0])
    if not np.all(window_start_end[:, 1] - window_start_end[:, 0] == window_samples):
        raise ValueError("Batched feature extraction requires fixed-size windows.")

    expected_samples = int(5.0 * fs)
    if window_samples != expected_samples:
        warnings.warn(
            f"Input window duration is {window_samples / fs:.2f}s. "
            f"Model was trained on 5.0s windows. Performance may be affected.",
            UserWarning,
            stacklevel=3,
        )

    sensor_values = _prepared.sensor_data if _prepared is not None else _sensor_array_anatomical(df, acc_axes, gyr_axes)
    step = int(starts[1] - starts[0]) if len(starts) > 1 else window_samples
    if (
        starts[0] >= 0
        and starts[-1] + window_samples <= len(sensor_values)
        and step >= 3
        and window_samples % step == 0
        and window_samples > rolling_win
        and (len(starts) == 1 or np.all(np.diff(starts) == step))
    ):
        features = _extract_features_90pct_dict_fast(
            sensor_values,
            starts,
            window_samples,
            step,
            fs,
            dt,
            lf_band,
            rolling_win,
            set(selected_names),
        )
        return selected_names, features

    acc_data, gyr_data = _windowed_sensor_arrays(
        sensor_values, starts, window_samples, BF_SENSOR_COLS[:3], BF_SENSOR_COLS[3:]
    )

    acc_is = acc_data[:, :, 0]
    acc_ml = acc_data[:, :, 1]
    acc_pa = acc_data[:, :, 2]
    gyr_is = gyr_data[:, :, 0]
    gyr_ml = gyr_data[:, :, 1]
    gyr_pa = gyr_data[:, :, 2]
    acc_norm = _vector_norm(acc_data)
    gyr_norm = _vector_norm(gyr_data)

    stats = {
        name: _batched_time_statistics(values, name in {"gyr_is", "gyr_norm"})
        for name, values in (
            ("acc_is", acc_is),
            ("acc_ml", acc_ml),
            ("acc_pa", acc_pa),
            ("acc_norm", acc_norm),
            ("gyr_is", gyr_is),
            ("gyr_ml", gyr_ml),
            ("gyr_pa", gyr_pa),
            ("gyr_norm", gyr_norm),
        )
    }

    f_acc_is, pxx_acc_is = _batched_welch(acc_is, fs)
    f_acc_ml, pxx_acc_ml = _batched_welch(acc_ml, fs)
    f_acc_pa, pxx_acc_pa = _batched_welch(acc_pa, fs)
    f_acc_norm, pxx_acc_norm = _batched_welch(acc_norm, fs)
    f_gyr_is, pxx_gyr_is = _batched_welch(gyr_is, fs)
    f_gyr_ml, pxx_gyr_ml = _batched_welch(gyr_ml, fs)
    _, pxx_gyr_pa = _batched_welch(gyr_pa, fs)
    f_gyr_norm, pxx_gyr_norm = _batched_welch(gyr_norm, fs)

    acc_fft = np.abs(rfft(acc_data, axis=1, workers=1)).sum(axis=1)
    gyr_fft = np.abs(rfft(gyr_data, axis=1, workers=1)).sum(axis=1)
    acc_abs_sum = np.abs(acc_data).sum(axis=1)
    gyr_abs_sum = np.abs(gyr_data).sum(axis=1)

    jerk_acc_is = np.diff(acc_is, axis=1) / dt
    jerk_acc_norm = np.diff(acc_norm, axis=1) / dt
    jerk_gyr_is = np.diff(gyr_is, axis=1) / dt
    jerk_gyr_ml = np.diff(gyr_ml, axis=1) / dt
    jerk_gyr_pa = np.diff(gyr_pa, axis=1) / dt

    permutation_entropies = {
        name: _batched_permutation_entropy_order3(values)
        for name, values in (
            ("gyr_is", gyr_is),
            ("acc_is", acc_is),
            ("acc_ml", acc_ml),
            ("acc_pa", acc_pa),
            ("gyr_norm", gyr_norm),
        )
    }

    acc_axis_energy = np.column_stack([stats[name].mean_square for name in ("acc_is", "acc_ml", "acc_pa")])
    acc_dominant_idx = np.argmax(acc_axis_energy, axis=1)
    acc_axis_mean = np.column_stack([stats[name].mean for name in ("acc_is", "acc_ml", "acc_pa")])
    gyr_axis_energy = np.column_stack([stats[name].mean_square for name in ("gyr_is", "gyr_ml", "gyr_pa")])
    gyr_dominant_idx = np.argmax(gyr_axis_energy, axis=1)
    gyr_axis_mean = np.column_stack([stats[name].mean for name in ("gyr_is", "gyr_ml", "gyr_pa")])

    acc_pa_peak_freqs = _batched_top_peak_freqs(f_acc_pa, pxx_acc_pa, 3)
    acc_norm_peak_freqs = _batched_top_peak_freqs(f_acc_norm, pxx_acc_norm, 2)
    gyr_ml_peak_freqs = _batched_top_peak_freqs(f_gyr_ml, pxx_gyr_ml, 1)

    total_acc_pa = pxx_acc_pa.sum(axis=1)
    lf_mask = (f_gyr_ml >= lf_band[0]) & (f_gyr_ml <= lf_band[1])
    hf_mask = f_gyr_ml > lf_band[1]
    gyr_ml_lf_power = pxx_gyr_ml[:, lf_mask].sum(axis=1)
    gyr_ml_hf_power = pxx_gyr_ml[:, hf_mask].sum(axis=1)

    features = {
        "acc_pa_std": stats["acc_pa"].std,
        "gyr_ml_spectral_centroid": _batched_spectral_centroid(f_gyr_ml, pxx_gyr_ml),
        "gyr_is_spectral_centroid": _batched_spectral_centroid(f_gyr_is, pxx_gyr_is),
        "time_acc_norm_to_dominant_ratio": stats["acc_norm"].mean
        / (acc_axis_mean[np.arange(len(acc_axis_mean)), acc_dominant_idx] + 1e-12),
        "gyr_ml_lf_power": gyr_ml_lf_power,
        "gyr_ml_spectral_slope": _batched_spectral_slope(f_gyr_ml, pxx_gyr_ml),
        "acc_pa_spectral_centroid": _batched_spectral_centroid(f_acc_pa, pxx_acc_pa),
        "gyr_is_spectral_slope": _batched_spectral_slope(f_gyr_is, pxx_gyr_is),
        "gyr_pa_mean": stats["gyr_pa"].mean,
        "acc_is_jerk_mean": np.mean(np.abs(jerk_acc_is), axis=1),
        "gyr_is_std": stats["gyr_is"].std,
        "gyr_is_gyr_pa_energy_ratio": gyr_abs_sum[:, 0] / (gyr_abs_sum[:, 2] + 1e-12),
        "gyr_ml_mean": stats["gyr_ml"].mean,
        "acc_is_mean": stats["acc_is"].mean,
        "axis_dominance_ratio": _safe_divide(np.max(gyr_axis_energy, axis=1), np.sum(gyr_axis_energy, axis=1)),
        "gyr_pa_rms": stats["gyr_pa"].rms,
        "gyr_ml_iqr": _batched_iqr(gyr_ml),
        "acc_is_min": stats["acc_is"].minimum,
        "acc_pa_rms": stats["acc_pa"].rms,
        "acc_is_acc_pa_psd_ratio": acc_fft[:, 0] / (acc_fft[:, 2] + 1e-12),
        "acc_is_median": np.median(acc_is, axis=1),
        "acc_jerk_std_norm": np.std(jerk_acc_norm, axis=1, ddof=1),
        "gyr_is_mean": stats["gyr_is"].mean,
        "gyr_ml_lf_hf_ratio": _safe_divide(gyr_ml_lf_power, gyr_ml_hf_power),
        "acc_is_max": stats["acc_is"].maximum,
        "acc_norm_spectral_centroid": _batched_spectral_centroid(f_acc_norm, pxx_acc_norm),
        "gyr_ml_gyr_pa_energy_ratio": gyr_abs_sum[:, 1] / (gyr_abs_sum[:, 2] + 1e-12),
        "acc_pa_median": np.median(acc_pa, axis=1),
        "acc_pa_second_peak_freq": acc_pa_peak_freqs[:, 1],
        "acc_is_spectral_slope": _batched_spectral_slope(f_acc_is, pxx_acc_is),
        "acc_is_acc_ml_psd_ratio": acc_fft[:, 0] / (acc_fft[:, 1] + 1e-12),
        "gyr_is_perm_entropy": (permutation_entropies["gyr_is"]),
        "gyr_is_gyr_pa_psd_ratio": gyr_fft[:, 0] / (gyr_fft[:, 2] + 1e-12),
        "moving_range_mean_norm": _batched_moving_range_mean(gyr_norm, rolling_win),
        "acc_norm_dom_freq": acc_norm_peak_freqs[:, 0],
        "gyr_pa_jerk_mean": np.mean(np.abs(jerk_gyr_pa), axis=1),
        "acc_is_perm_entropy": (permutation_entropies["acc_is"]),
        "acc_ml_mean": stats["acc_ml"].mean,
        "gyr_is_jerk_mean": np.mean(np.abs(jerk_gyr_is), axis=1),
        "acc_jerk_rms_norm": _batched_rms(jerk_acc_norm),
        "acc_pa_dom_freq": acc_pa_peak_freqs[:, 0],
        "acc_norm_median": np.median(acc_norm, axis=1),
        "gyr_is_kurtosis": stats["gyr_is"].kurtosis,
        "acc_ml_median": np.median(acc_ml, axis=1),
        "gyr_pa_iqr": _batched_iqr(gyr_pa),
        "acc_ml_perm_entropy": (permutation_entropies["acc_ml"]),
        "acc_pa_mean": stats["acc_pa"].mean,
        "acc_jerk_peak_norm": np.max(np.abs(jerk_acc_norm), axis=1),
        "acc_ml_acc_pa_energy_ratio": acc_abs_sum[:, 1] / (acc_abs_sum[:, 2] + 1e-12),
        "gyr_norm_spectral_slope": _batched_spectral_slope(f_gyr_norm, pxx_gyr_norm),
        "gyr_is_gyr_ml_energy_ratio": gyr_abs_sum[:, 0] / (gyr_abs_sum[:, 1] + 1e-12),
        "acc_pa_max": stats["acc_pa"].maximum,
        "gyr_is_zcr": _batched_zero_crossing_rate(gyr_is),
        "acc_pa_perm_entropy": (permutation_entropies["acc_pa"]),
        "acc_is_acc_ml_energy_ratio": acc_abs_sum[:, 0] / (acc_abs_sum[:, 1] + 1e-12),
        "gyr_is_jerk_rms": _batched_rms(jerk_gyr_is),
        "acc_norm_second_peak_freq": acc_norm_peak_freqs[:, 1],
        "acc_is_jerk_std": np.std(jerk_acc_is, axis=1, ddof=1),
        "gyr_norm_skew": stats["gyr_norm"].skew,
        "acc_ml_spectral_slope": _batched_spectral_slope(f_acc_ml, pxx_acc_ml),
        "acc_pa_min": stats["acc_pa"].minimum,
        "acc_norm_mean": stats["acc_norm"].mean,
        "acc_pa_psd_total": total_acc_pa,
        "acc_pa_third_peak_freq": acc_pa_peak_freqs[:, 2],
        "burst_count_norm": np.sum(
            (gyr_norm[:, 1:-1] > gyr_norm[:, :-2]) & (gyr_norm[:, 1:-1] > gyr_norm[:, 2:]),
            axis=1,
        ),
        "acc_is_zcr": _batched_zero_crossing_rate(acc_is),
        "acc_norm_rms": stats["acc_norm"].rms,
        "gyr_pa_zcr": _batched_zero_crossing_rate(gyr_pa),
        "acc_ml_rms": stats["acc_ml"].rms,
        "acc_pa_spectral_slope": _batched_spectral_slope(f_acc_pa, pxx_acc_pa),
        "acc_norm_spectral_slope": _batched_spectral_slope(f_acc_norm, pxx_acc_norm),
        "gyr_ml_jerk_rms": _batched_rms(jerk_gyr_ml),
        "gyr_ml_gyr_pa_psd_ratio": gyr_fft[:, 1] / (gyr_fft[:, 2] + 1e-12),
        "gyr_pa_spectral_entropy": _batched_spectral_entropy(pxx_gyr_pa),
        "time_gyr_norm_to_dominant_ratio": stats["gyr_norm"].mean
        / (gyr_axis_mean[np.arange(len(gyr_axis_mean)), gyr_dominant_idx] + 1e-12),
        "acc_ml_acc_pa_psd_ratio": acc_fft[:, 1] / (acc_fft[:, 2] + 1e-12),
        "gyr_ml_dom_freq": gyr_ml_peak_freqs[:, 0],
        "gyr_is_rms": stats["gyr_is"].rms,
        "gyr_norm_perm_entropy": (permutation_entropies["gyr_norm"]),
    }
    return selected_names, features


def extract_features_90pct_batched(  # noqa: PLR0917 - Preserve the established feature extraction API.
    df: pd.DataFrame | np.ndarray,
    window_start_end: np.ndarray,
    acc_axes: tuple[str, str, str] = ("acc_is", "acc_ml", "acc_pa"),
    gyr_axes: tuple[str, str, str] = ("gyr_is", "gyr_ml", "gyr_pa"),
    fs: float = 100.0,
    dt: float = 0.01,
    lf_band: tuple[float, float] = (0.0, 0.5),
    rolling_win: int = 10,
    feature_names: Sequence[str] = (),
    *,
    _prepared: _PreparedRecording | None = None,
) -> pd.DataFrame:
    """Extract the 90% XGBoost feature set for a batch of fixed-size windows."""
    if len(window_start_end) == 0:
        return pd.DataFrame(columns=list(feature_names or FEATURE_ORDER_90PCT))
    selected_names, features = _extract_features_90pct_dict(
        df,
        window_start_end,
        acc_axes=acc_axes,
        gyr_axes=gyr_axes,
        fs=fs,
        dt=dt,
        lf_band=lf_band,
        rolling_win=rolling_win,
        feature_names=feature_names,
        _prepared=_prepared,
    )
    return pd.DataFrame({feature_name: features[feature_name] for feature_name in selected_names})


def _extract_features_90pct_float32(
    df: pd.DataFrame | np.ndarray,
    window_start_end: np.ndarray,
    *,
    fs: float = 100.0,
    dt: float = 0.01,
    feature_names: Sequence[str] = (),
    _prepared: _PreparedRecording | None = None,
) -> np.ndarray:
    """Extract lightweight features directly into a C-contiguous float32 array."""
    selected_names, features = _extract_features_90pct_dict(
        df,
        window_start_end,
        fs=fs,
        dt=dt,
        feature_names=feature_names,
        _prepared=_prepared,
    )
    out = np.empty((len(window_start_end), len(selected_names)), dtype=np.float32)
    for col_idx, feature_name in enumerate(selected_names):
        out[:, col_idx] = features[feature_name]
    return out


def _batched_psd_features(
    values: np.ndarray,
    prefix: str,
    fs: float,
    lf_band: tuple[float, float],
) -> dict[str, np.ndarray]:
    frequencies, power = _batched_welch(values, fs)
    total_power = power.sum(axis=1)
    lf_mask = (frequencies >= lf_band[0]) & (frequencies <= lf_band[1])
    hf_mask = frequencies > lf_band[1]
    lf_power = power[:, lf_mask].sum(axis=1)
    hf_power = power[:, hf_mask].sum(axis=1)
    peak_freqs = _batched_top_peak_freqs(frequencies, power, 3)
    return {
        f"{prefix}_psd_total": total_power,
        f"{prefix}_lf_power": lf_power,
        f"{prefix}_lf_hf_ratio": _safe_divide(lf_power, hf_power),
        f"{prefix}_dom_freq": peak_freqs[:, 0],
        f"{prefix}_second_peak_freq": peak_freqs[:, 1],
        f"{prefix}_third_peak_freq": peak_freqs[:, 2],
        f"{prefix}_spectral_centroid": _batched_spectral_centroid(frequencies, power),
        f"{prefix}_spectral_entropy": _batched_spectral_entropy(power),
        f"{prefix}_spectral_skewness": skew(power, axis=1, bias=False),
        f"{prefix}_spectral_kurtosis": kurtosis(power, axis=1, fisher=False, bias=False),
        f"{prefix}_spectral_slope": _batched_spectral_slope(frequencies, power),
        f"{prefix}_perm_entropy": _batched_permutation_entropy_order3(values),
    }


def extract_full_features_batched(  # noqa: PLR0915, PLR0917 - Preserve the established feature extraction API.
    df: pd.DataFrame | np.ndarray,
    window_start_end: np.ndarray,
    acc_axes: tuple[str, str, str] = ("acc_is", "acc_ml", "acc_pa"),
    gyr_axes: tuple[str, str, str] = ("gyr_is", "gyr_ml", "gyr_pa"),
    fs: float = 100.0,
    dt: float = 0.01,
    lf_band: tuple[float, float] = (0.0, 0.5),
    noise_floor: float = 0.05,
    near_zero_thr: float = 0.02,
    rolling_win: int = 10,
    feature_names: Sequence[str] = (),
) -> pd.DataFrame:
    """Extract the full XGBoost feature set for a batch of fixed-size windows."""
    if len(window_start_end) == 0:
        return pd.DataFrame(columns=list(feature_names or FULL_FEATURE_ORDER))

    starts = window_start_end[:, 0].astype(np.int64, copy=False)
    window_samples = int(window_start_end[0, 1] - window_start_end[0, 0])
    if not np.all(window_start_end[:, 1] - window_start_end[:, 0] == window_samples):
        raise ValueError("Batched feature extraction requires fixed-size windows.")

    expected_samples = int(5.0 * fs)
    if window_samples != expected_samples:
        warnings.warn(
            f"Input window duration is {window_samples / fs:.2f}s. "
            f"Model was trained on 5.0s windows. Performance may be affected.",
            UserWarning,
            stacklevel=2,
        )

    acc_data, gyr_data = _windowed_sensor_arrays(df, starts, window_samples, acc_axes, gyr_axes)
    acc_axes, gyr_axes = tuple(BF_SENSOR_COLS[:3]), tuple(BF_SENSOR_COLS[3:])

    acc_is = acc_data[:, :, 0]
    acc_ml = acc_data[:, :, 1]
    acc_pa = acc_data[:, :, 2]
    gyr_is = gyr_data[:, :, 0]
    gyr_ml = gyr_data[:, :, 1]
    gyr_pa = gyr_data[:, :, 2]
    acc_norm = _vector_norm(acc_data)
    gyr_norm = _vector_norm(gyr_data)

    stats = {
        name: _batched_time_statistics(values)
        for name, values in (
            *((name, acc_data[:, :, i]) for i, name in enumerate(acc_axes)),
            *((name, gyr_data[:, :, i]) for i, name in enumerate(gyr_axes)),
            ("acc_norm", acc_norm),
            ("gyr_norm", gyr_norm),
        )
    }

    jerk_acc = np.diff(acc_data, axis=1) / dt
    jerk_gyr = np.diff(gyr_data, axis=1) / dt
    jerk_acc_norm = np.diff(acc_norm, axis=1) / dt
    jerk_gyr_norm = np.diff(gyr_norm, axis=1) / dt

    acc_abs_sum = np.abs(acc_data).sum(axis=1)
    gyr_abs_sum = np.abs(gyr_data).sum(axis=1)
    acc_fft = np.abs(rfft(acc_data, axis=1, workers=1)).sum(axis=1)
    gyr_fft = np.abs(rfft(gyr_data, axis=1, workers=1)).sum(axis=1)

    acc_axis_energy = np.column_stack([stats[name].mean_square for name in acc_axes])
    gyr_axis_energy = np.column_stack([stats[name].mean_square for name in gyr_axes])
    acc_dominant_idx = np.argmax(acc_axis_energy, axis=1)
    gyr_dominant_idx = np.argmax(gyr_axis_energy, axis=1)
    acc_axis_mean = np.column_stack([stats[name].mean for name in acc_axes])
    gyr_axis_mean = np.column_stack([stats[name].mean for name in gyr_axes])
    rows = np.arange(len(acc_data))

    acc_near_zero_median, acc_near_zero_max = _batched_true_run_median_max(acc_norm < near_zero_thr, dt)
    gyr_near_zero_median, _ = _batched_true_run_median_max(gyr_norm < near_zero_thr, dt)
    acc_rolling_var_mean, acc_rolling_var_std = _batched_rolling_var_mean_std(acc_norm, rolling_win)
    gyr_rolling_var_mean, _ = _batched_rolling_var_mean_std(gyr_norm, rolling_win)

    features: dict[str, np.ndarray] = {
        "gyr_norm_mean": stats["gyr_norm"].mean,
        "gyr_norm_std": stats["gyr_norm"].std,
        "gyr_norm_rms": stats["gyr_norm"].rms,
        "gyr_norm_range": (stats["gyr_norm"].maximum - stats["gyr_norm"].minimum),
        "gyr_norm_iqr": _batched_iqr(gyr_norm),
        "gyr_norm_skew": stats["gyr_norm"].skew,
        "gyr_norm_kurtosis": stats["gyr_norm"].kurtosis,
        "gyr_jerk_rms_norm": _batched_rms(jerk_gyr_norm),
        "gyr_jerk_peak_norm": np.max(np.abs(jerk_gyr_norm), axis=1),
        "pct_above_noise_norm": np.mean(gyr_norm > noise_floor, axis=1),
        "duty_cycle_norm": np.mean(gyr_norm > noise_floor, axis=1),
        "median_near_zero_duration_norm": gyr_near_zero_median,
        "burst_count_norm": np.sum(
            (gyr_norm[:, 1:-1] > gyr_norm[:, :-2]) & (gyr_norm[:, 1:-1] > gyr_norm[:, 2:]),
            axis=1,
        ),
        "rolling_var_mean_norm": gyr_rolling_var_mean,
        "moving_range_mean_norm": _batched_moving_range_mean(gyr_norm, rolling_win),
        "corr_is_ml": _batched_corrcoef(gyr_is, gyr_ml),
        "corr_is_pa": _batched_corrcoef(gyr_is, gyr_pa),
        "corr_ml_pa": _batched_corrcoef(gyr_ml, gyr_pa),
        "axis_dominance_ratio": _safe_divide(np.max(gyr_axis_energy, axis=1), np.sum(gyr_axis_energy, axis=1)),
        "time_gyr_norm_to_dominant_ratio": stats["gyr_norm"].mean / (gyr_axis_mean[rows, gyr_dominant_idx] + 1e-12),
        "freq_gyr_norm_to_dominant_ratio": stats["gyr_norm"].mean / (gyr_axis_mean[rows, gyr_dominant_idx] + 1e-12),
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
        "acc_norm_range": (stats["acc_norm"].maximum - stats["acc_norm"].minimum),
        "acc_norm_iqr": _batched_iqr(acc_norm),
        "acc_norm_skew": stats["acc_norm"].skew,
        "acc_norm_kurtosis": stats["acc_norm"].kurtosis,
        "acc_jerk_rms_norm": _batched_rms(jerk_acc_norm),
        "acc_jerk_peak_norm": np.max(np.abs(jerk_acc_norm), axis=1),
        "acc_jerk_std_norm": np.std(jerk_acc_norm, axis=1, ddof=1),
        "max_near_zero_duration_norm": acc_near_zero_max,
        "rolling_var_std_norm": acc_rolling_var_std,
        "time_acc_norm_to_dominant_ratio": stats["acc_norm"].mean / (acc_axis_mean[rows, acc_dominant_idx] + 1e-12),
        "freq_acc_norm_to_dominant_ratio": stats["acc_norm"].mean / (acc_axis_mean[rows, acc_dominant_idx] + 1e-12),
        "acc_is_acc_ml_energy_ratio": acc_abs_sum[:, 0] / (acc_abs_sum[:, 1] + 1e-12),
        "acc_is_acc_pa_energy_ratio": acc_abs_sum[:, 0] / (acc_abs_sum[:, 2] + 1e-12),
        "acc_ml_acc_pa_energy_ratio": acc_abs_sum[:, 1] / (acc_abs_sum[:, 2] + 1e-12),
        "acc_is_acc_ml_psd_ratio": acc_fft[:, 0] / (acc_fft[:, 1] + 1e-12),
        "acc_is_acc_pa_psd_ratio": acc_fft[:, 0] / (acc_fft[:, 2] + 1e-12),
        "acc_ml_acc_pa_psd_ratio": acc_fft[:, 1] / (acc_fft[:, 2] + 1e-12),
        "gyr_is_gyr_ml_coherence_mean": _batched_coherence_mean(gyr_is, gyr_ml, fs),
        "gyr_is_gyr_pa_coherence_mean": _batched_coherence_mean(gyr_is, gyr_pa, fs),
        "gyr_ml_gyr_pa_coherence_mean": _batched_coherence_mean(gyr_ml, gyr_pa, fs),
        "acc_is_acc_ml_coherence_mean": _batched_coherence_mean(acc_is, acc_ml, fs),
        "acc_is_acc_pa_coherence_mean": _batched_coherence_mean(acc_is, acc_pa, fs),
        "acc_ml_acc_pa_coherence_mean": _batched_coherence_mean(acc_ml, acc_pa, fs),
    }

    for axis_index, axis_name in enumerate(gyr_axes):
        axis_values = gyr_data[:, :, axis_index]
        axis_stats = stats[axis_name]
        axis_jerk = jerk_gyr[:, :, axis_index]
        features.update(
            {
                f"{axis_name}_mean": axis_stats.mean,
                f"{axis_name}_std": axis_stats.std,
                f"{axis_name}_rms": axis_stats.rms,
                f"{axis_name}_skew": axis_stats.skew,
                f"{axis_name}_kurtosis": axis_stats.kurtosis,
                f"{axis_name}_range": (axis_stats.maximum - axis_stats.minimum),
                f"{axis_name}_iqr": _batched_iqr(axis_values),
                f"{axis_name}_zcr": _batched_zero_crossing_rate(axis_values),
                f"{axis_name}_jerk_mean": np.mean(np.abs(axis_jerk), axis=1),
                f"{axis_name}_jerk_rms": _batched_rms(axis_jerk),
                f"{axis_name}_jerk_peak": np.max(np.abs(axis_jerk), axis=1),
            }
        )
        features.update(_batched_psd_features(axis_values, axis_name, fs, lf_band))

    for axis_index, axis_name in enumerate(acc_axes):
        axis_values = acc_data[:, :, axis_index]
        axis_stats = stats[axis_name]
        axis_jerk = jerk_acc[:, :, axis_index]
        features.update(
            {
                f"{axis_name}_mean": axis_stats.mean,
                f"{axis_name}_std": axis_stats.std,
                f"{axis_name}_rms": axis_stats.rms,
                f"{axis_name}_median": np.median(axis_values, axis=1),
                f"{axis_name}_min": axis_stats.minimum,
                f"{axis_name}_max": axis_stats.maximum,
                f"{axis_name}_range": (axis_stats.maximum - axis_stats.minimum),
                f"{axis_name}_iqr": _batched_iqr(axis_values),
                f"{axis_name}_skew": axis_stats.skew,
                f"{axis_name}_kurtosis": axis_stats.kurtosis,
                f"{axis_name}_zcr": _batched_zero_crossing_rate(axis_values),
                f"{axis_name}_jerk_mean": np.mean(np.abs(axis_jerk), axis=1),
                f"{axis_name}_jerk_rms": _batched_rms(axis_jerk),
                f"{axis_name}_jerk_peak": np.max(np.abs(axis_jerk), axis=1),
                f"{axis_name}_jerk_std": np.std(axis_jerk, axis=1, ddof=1),
            }
        )
        features.update(_batched_psd_features(axis_values, axis_name, fs, lf_band))

    features.update(_batched_psd_features(gyr_norm, "gyr_norm", fs, lf_band))
    features.update(_batched_psd_features(acc_norm, "acc_norm", fs, lf_band))

    # Keep the historical full-feature semantics where these shared names are produced by the gyroscope path.
    del acc_rolling_var_mean
    del acc_near_zero_median

    feature_names = feature_names or FULL_FEATURE_ORDER
    return pd.DataFrame({feature_name: features[feature_name] for feature_name in feature_names})


def extract_features_batched(  # noqa: PLR0917 - Preserve the established feature extraction API.
    df: pd.DataFrame | np.ndarray,
    window_start_end: np.ndarray,
    acc_axes: tuple[str, str, str] = ("acc_is", "acc_ml", "acc_pa"),
    gyr_axes: tuple[str, str, str] = ("gyr_is", "gyr_ml", "gyr_pa"),
    fs: float = 100.0,
    dt: float = 0.01,
    lf_band: tuple[float, float] = (0.0, 0.5),
    rolling_win: int = 10,
    feature_names: Sequence[str] = (),
    version: str = "lightweight",
    *,
    _prepared: _PreparedRecording | None = None,
) -> pd.DataFrame:
    """Extract XGBoost wear-time features using only batched feature calculators."""
    if version == "full":
        return extract_full_features_batched(
            df,
            window_start_end,
            acc_axes=acc_axes,
            gyr_axes=gyr_axes,
            fs=fs,
            dt=dt,
            lf_band=lf_band,
            rolling_win=rolling_win,
            feature_names=feature_names,
        )

    requested_features = tuple(feature_names or FEATURE_ORDER_90PCT)
    unsupported_features = set(requested_features) - set(FEATURE_ORDER_90PCT)
    if unsupported_features:
        raise ValueError(
            "The lightweight XGBoost feature set only supports `FEATURE_ORDER_90PCT` features. "
            f"Unsupported features: {sorted(unsupported_features)}"
        )
    return extract_features_90pct_batched(
        df,
        window_start_end,
        acc_axes=acc_axes,
        gyr_axes=gyr_axes,
        fs=fs,
        dt=dt,
        lf_band=lf_band,
        rolling_win=rolling_win,
        feature_names=requested_features,
        _prepared=_prepared,
    )
