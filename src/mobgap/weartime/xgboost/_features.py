"""IMU feature extraction preserving the original feature definitions.

The historical ``*_energy_ratio`` keys calculate ``sum(abs(x)) / (sum(abs(y)) + 1e-12)``.
The ``*_psd_ratio`` keys calculate ``sum(abs(rfft(x))) / (sum(abs(rfft(y))) + 1e-12)``.
These are amplitude ratios, not ratios of squared energy or power spectral density.
Both extraction variants retain these names and formulas from the original implementation.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence  # noqa: TC003 - Keep annotations available for runtime inspection.
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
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


@njit(cache=True, nogil=True)
def _recording_permutation_entropy(values: np.ndarray, window: int, step: int) -> np.ndarray:
    """Reuse ordinal patterns across overlapping windows without changing their tie-breaking."""
    if window < 3:
        return np.zeros((len(values) - window) // step + 1)
    patterns = np.empty(len(values) - 2, dtype=np.uint8)
    for i in range(len(patterns)):
        patterns[i] = _ordinal_pattern_order3(values[i], values[i + 1], values[i + 2])
    count = np.zeros(6, dtype=np.int64)
    for i in range(window - 2):
        count[patterns[i]] += 1
    out = np.empty((len(values) - window) // step + 1)
    for row in range(len(out)):
        start = row * step
        if row:
            old = start - step
            for i in range(old, min(start, old + window - 2)):
                count[patterns[i]] -= 1
            for i in range(max(start, old + window - 2), start + window - 2):
                count[patterns[i]] += 1
        result = 0.0
        for i in range(6):
            if count[i]:
                p = count[i] / (window - 2)
                result -= p * log2(p)
        out[row] = result / log2(6.0)
    return out


_ACC_AXES: tuple[str, str, str] = ("acc_is", "acc_ml", "acc_pa")
_GYR_AXES: tuple[str, str, str] = ("gyr_is", "gyr_ml", "gyr_pa")
_AXIS_CHANNELS: tuple[str, ...] = (*_ACC_AXES, *_GYR_AXES)
_ALL_CHANNELS: tuple[str, ...] = (*_ACC_AXES, "acc_norm", *_GYR_AXES, "gyr_norm")

_CHANNEL_JERK_FEATURES: dict[str, frozenset[str]] = {
    **{ch: frozenset((f"{ch}_jerk_mean", f"{ch}_jerk_rms", f"{ch}_jerk_peak", f"{ch}_jerk_std")) for ch in _ACC_AXES},
    **{ch: frozenset((f"{ch}_jerk_mean", f"{ch}_jerk_rms", f"{ch}_jerk_peak")) for ch in _GYR_AXES},
    "acc_norm": frozenset(("acc_jerk_rms_norm", "acc_jerk_peak_norm", "acc_jerk_std_norm")),
    "gyr_norm": frozenset(("gyr_jerk_rms_norm", "gyr_jerk_peak_norm")),
}


class _PreparedRecording(NamedTuple):
    """Recording-level intermediates shared across overlapping feature batches."""

    signals: dict[str, np.ndarray]
    entropies: dict[str, np.ndarray]
    step_samples: int

    def window(self, name: str, starts: np.ndarray, width: int) -> np.ndarray:
        windows = np.lib.stride_tricks.sliding_window_view(self.signals[name], width)
        return windows[starts[0] : starts[-1] + 1 : self.step_samples]


def _prepare_recording(
    sensor_data: np.ndarray,
    window_samples: int,
    step_samples: int,
    dt: float,
    feature_names: Sequence[str],
) -> _PreparedRecording | None:
    """Precompute only the recording-level norms, jerks, and ordinal patterns needed for ``feature_names``."""
    requested = set(feature_names)
    entropy_channels = [ch for ch in _ALL_CHANNELS if f"{ch}_perm_entropy" in requested]
    jerk_channels = [ch for ch, names in _CHANNEL_JERK_FEATURES.items() if requested & names]
    need_acc_norm = (
        "acc_norm" in entropy_channels
        or "acc_norm" in jerk_channels
        or any(
            name.startswith("acc_norm_")
            or name
            in {
                "max_near_zero_duration_norm",
                "rolling_var_std_norm",
                "time_acc_norm_to_dominant_ratio",
                "freq_acc_norm_to_dominant_ratio",
            }
            for name in requested
        )
    )
    need_gyr_norm = (
        "gyr_norm" in entropy_channels
        or "gyr_norm" in jerk_channels
        or any(
            name.startswith("gyr_norm_")
            or name
            in {
                "pct_above_noise_norm",
                "duty_cycle_norm",
                "median_near_zero_duration_norm",
                "burst_count_norm",
                "rolling_var_mean_norm",
                "moving_range_mean_norm",
                "time_gyr_norm_to_dominant_ratio",
                "freq_gyr_norm_to_dominant_ratio",
            }
            for name in requested
        )
    )
    if not (entropy_channels or jerk_channels or need_acc_norm or need_gyr_norm):
        return None

    signals: dict[str, np.ndarray] = {name: sensor_data[:, col] for col, name in enumerate(_AXIS_CHANNELS)}
    if need_acc_norm:
        signals["acc_norm"] = _vector_norm(sensor_data[:, :3])
    if need_gyr_norm:
        signals["gyr_norm"] = _vector_norm(sensor_data[:, 3:])
    entropies = {
        ch: _recording_permutation_entropy(signals[ch], window_samples, step_samples) for ch in entropy_channels
    }
    for ch in jerk_channels:
        signals[f"jerk_{ch}"] = np.diff(signals[ch]) / dt
    return _PreparedRecording(signals, entropies, step_samples)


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
class _BatchContext:
    """Lazy shared intermediates for one batch of fixed-size IMU windows."""

    acc: np.ndarray
    gyr: np.ndarray
    fs: float
    dt: float
    starts: np.ndarray | None = None
    lf_band: tuple[float, float] = (0.0, 0.5)
    rolling_win: int = 10
    noise_floor: float = 0.05
    near_zero_thr: float = 0.02
    prepared: _PreparedRecording | None = None
    _time_stats_cache: dict[str, _TimeStatistics] = field(default_factory=dict, repr=False)

    @property
    def window_samples(self) -> int:
        return int(self.acc.shape[1])

    @cached_property
    def acc_norm(self) -> np.ndarray:
        if self.prepared is not None and self.starts is not None and "acc_norm" in self.prepared.signals:
            return self.prepared.window("acc_norm", self.starts, self.window_samples)
        return _vector_norm(self.acc)

    @cached_property
    def gyr_norm(self) -> np.ndarray:
        if self.prepared is not None and self.starts is not None and "gyr_norm" in self.prepared.signals:
            return self.prepared.window("gyr_norm", self.starts, self.window_samples)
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
        return self.acc_centered.swapaxes(1, 2) @ self.acc_centered / max(self.window_samples, 1)

    @cached_property
    def cov_gyr(self) -> np.ndarray:
        return self.gyr_centered.swapaxes(1, 2) @ self.gyr_centered / max(self.window_samples, 1)

    def channel(self, name: str) -> np.ndarray:
        if name == "acc_norm":
            return self.acc_norm
        if name == "gyr_norm":
            return self.gyr_norm
        if name in _ACC_AXES:
            return self.acc[:, :, _ACC_AXES.index(name)]
        return self.gyr[:, :, _GYR_AXES.index(name)]

    def jerk(self, name: str) -> np.ndarray:
        key = f"jerk_{name}"
        if self.prepared is not None and self.starts is not None and key in self.prepared.signals:
            return self.prepared.window(key, self.starts, self.window_samples - 1)
        return np.diff(self.channel(name), axis=1) / self.dt

    def time_stats(self, name: str) -> _TimeStatistics:
        stats = self._time_stats_cache.get(name)
        if stats is None:
            stats = _batched_time_statistics(self.channel(name))
            self._time_stats_cache[name] = stats
        return stats


@dataclass(frozen=True)
class _FeatureGroup:
    """Declarative computational subgroup sharing an expensive upstream calculation."""

    name: str
    features: frozenset[str]
    compute: Callable[[_BatchContext], dict[str, np.ndarray]]


def _make_channel_time_group(channel: str, *, include_extrema_and_median: bool, include_zcr: bool) -> _FeatureGroup:
    names = [
        f"{channel}_mean",
        f"{channel}_std",
        f"{channel}_rms",
        f"{channel}_skew",
        f"{channel}_kurtosis",
        f"{channel}_range",
        f"{channel}_iqr",
    ]
    if include_extrema_and_median:
        names.extend((f"{channel}_median", f"{channel}_min", f"{channel}_max"))
    if include_zcr:
        names.append(f"{channel}_zcr")

    def compute(ctx: _BatchContext) -> dict[str, np.ndarray]:
        values = ctx.channel(channel)
        stats = ctx.time_stats(channel)
        out = {
            f"{channel}_mean": stats.mean,
            f"{channel}_std": stats.std,
            f"{channel}_rms": stats.rms,
            f"{channel}_skew": stats.skew,
            f"{channel}_kurtosis": stats.kurtosis,
            f"{channel}_range": stats.maximum - stats.minimum,
            f"{channel}_iqr": _batched_iqr(values),
        }
        if include_extrema_and_median:
            out[f"{channel}_median"] = np.median(values, axis=1)
            out[f"{channel}_min"] = stats.minimum
            out[f"{channel}_max"] = stats.maximum
        if include_zcr:
            out[f"{channel}_zcr"] = _batched_zero_crossing_rate(values)
        return out

    return _FeatureGroup(name=f"{channel}_time", features=frozenset(names), compute=compute)


def _make_channel_jerk_group(channel: str) -> _FeatureGroup:
    is_norm = channel.endswith("_norm")
    is_acc = channel.startswith("acc_")
    names = _CHANNEL_JERK_FEATURES[channel]

    def compute(ctx: _BatchContext) -> dict[str, np.ndarray]:
        jerk = ctx.jerk(channel)
        if is_norm:
            prefix = "acc" if is_acc else "gyr"
            out = {
                f"{prefix}_jerk_rms_norm": _batched_rms(jerk),
                f"{prefix}_jerk_peak_norm": np.max(np.abs(jerk), axis=1),
            }
            if is_acc:
                out["acc_jerk_std_norm"] = np.std(jerk, axis=1, ddof=1)
            return out
        out = {
            f"{channel}_jerk_mean": np.mean(np.abs(jerk), axis=1),
            f"{channel}_jerk_rms": _batched_rms(jerk),
            f"{channel}_jerk_peak": np.max(np.abs(jerk), axis=1),
        }
        if is_acc:
            out[f"{channel}_jerk_std"] = np.std(jerk, axis=1, ddof=1)
        return out

    return _FeatureGroup(name=f"{channel}_jerk", features=names, compute=compute)


def _make_channel_spectral_group(channel: str) -> _FeatureGroup:
    names = frozenset(
        f"{channel}_{suffix}"
        for suffix in (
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
    )

    def compute(ctx: _BatchContext) -> dict[str, np.ndarray]:
        frequencies, power = _batched_welch(ctx.channel(channel), ctx.fs)
        lf_mask = (frequencies >= ctx.lf_band[0]) & (frequencies <= ctx.lf_band[1])
        hf_mask = frequencies > ctx.lf_band[1]
        lf_power = power[:, lf_mask].sum(axis=1)
        hf_power = power[:, hf_mask].sum(axis=1)
        peak_freqs = _batched_top_peak_freqs(frequencies, power, 3)
        return {
            f"{channel}_psd_total": power.sum(axis=1),
            f"{channel}_lf_power": lf_power,
            f"{channel}_lf_hf_ratio": _safe_divide(lf_power, hf_power),
            f"{channel}_dom_freq": peak_freqs[:, 0],
            f"{channel}_second_peak_freq": peak_freqs[:, 1],
            f"{channel}_third_peak_freq": peak_freqs[:, 2],
            f"{channel}_spectral_centroid": _batched_spectral_centroid(frequencies, power),
            f"{channel}_spectral_entropy": _batched_spectral_entropy(power),
            f"{channel}_spectral_skewness": skew(power, axis=1, bias=False),
            f"{channel}_spectral_kurtosis": kurtosis(power, axis=1, fisher=False, bias=False),
            f"{channel}_spectral_slope": _batched_spectral_slope(frequencies, power),
        }

    return _FeatureGroup(name=f"{channel}_spectral", features=names, compute=compute)


def _make_channel_perm_entropy_group(channel: str) -> _FeatureGroup:
    feature_name = f"{channel}_perm_entropy"

    def compute(ctx: _BatchContext) -> dict[str, np.ndarray]:
        if ctx.prepared is not None and ctx.starts is not None and channel in ctx.prepared.entropies:
            return {feature_name: ctx.prepared.entropies[channel][ctx.starts // ctx.prepared.step_samples]}
        return {feature_name: _batched_permutation_entropy_order3(ctx.channel(channel))}

    return _FeatureGroup(name=feature_name, features=frozenset((feature_name,)), compute=compute)


def _make_triad_ratio_group(triad: str, kind: str) -> _FeatureGroup:
    axes = _ACC_AXES if triad == "acc" else _GYR_AXES
    pairs = ((0, 1), (0, 2), (1, 2))
    names = frozenset(f"{axes[i]}_{axes[j]}_{kind}_ratio" for i, j in pairs)

    def compute(ctx: _BatchContext) -> dict[str, np.ndarray]:
        data = ctx.acc if triad == "acc" else ctx.gyr
        totals = np.abs(data).sum(axis=1) if kind == "energy" else np.abs(rfft(data, axis=1, workers=1)).sum(axis=1)
        return {f"{axes[i]}_{axes[j]}_{kind}_ratio": totals[:, i] / (totals[:, j] + 1e-12) for i, j in pairs}

    return _FeatureGroup(name=f"{triad}_{kind}_ratios", features=names, compute=compute)


def _make_axis_dominance_group(triad: str) -> _FeatureGroup:
    axes = _ACC_AXES if triad == "acc" else _GYR_AXES
    norm_channel = f"{triad}_norm"
    names = [f"time_{norm_channel}_to_dominant_ratio", f"freq_{norm_channel}_to_dominant_ratio"]
    if triad == "gyr":
        names.append("axis_dominance_ratio")

    def compute(ctx: _BatchContext) -> dict[str, np.ndarray]:
        axis_energy = np.column_stack([ctx.time_stats(ax).mean_square for ax in axes])
        axis_mean = np.column_stack([ctx.time_stats(ax).mean for ax in axes])
        dominant_idx = np.argmax(axis_energy, axis=1)
        rows = np.arange(len(axis_mean))
        norm_ratio = ctx.time_stats(norm_channel).mean / (axis_mean[rows, dominant_idx] + 1e-12)
        out = {
            f"time_{norm_channel}_to_dominant_ratio": norm_ratio,
            f"freq_{norm_channel}_to_dominant_ratio": norm_ratio,
        }
        if triad == "gyr":
            out["axis_dominance_ratio"] = _safe_divide(np.max(axis_energy, axis=1), np.sum(axis_energy, axis=1))
        return out

    return _FeatureGroup(name=f"{triad}_axis_dominance", features=frozenset(names), compute=compute)


def _make_coherence_group(first: str, second: str) -> _FeatureGroup:
    feature_name = f"{first}_{second}_coherence_mean"

    def compute(ctx: _BatchContext) -> dict[str, np.ndarray]:
        return {feature_name: _batched_coherence_mean(ctx.channel(first), ctx.channel(second), ctx.fs)}

    return _FeatureGroup(name=feature_name, features=frozenset((feature_name,)), compute=compute)


def _compute_gyr_correlations(ctx: _BatchContext) -> dict[str, np.ndarray]:
    return {
        "corr_is_ml": _batched_corrcoef(ctx.channel("gyr_is"), ctx.channel("gyr_ml")),
        "corr_is_pa": _batched_corrcoef(ctx.channel("gyr_is"), ctx.channel("gyr_pa")),
        "corr_ml_pa": _batched_corrcoef(ctx.channel("gyr_ml"), ctx.channel("gyr_pa")),
    }


def _compute_gyr_noise_activity(ctx: _BatchContext) -> dict[str, np.ndarray]:
    active = np.mean(ctx.gyr_norm > ctx.noise_floor, axis=1)
    return {"pct_above_noise_norm": active, "duty_cycle_norm": active}


def _compute_gyr_burst_count(ctx: _BatchContext) -> dict[str, np.ndarray]:
    g = ctx.gyr_norm
    return {"burst_count_norm": np.sum((g[:, 1:-1] > g[:, :-2]) & (g[:, 1:-1] > g[:, 2:]), axis=1)}


_ORIENTED_FEATURE_GROUPS: tuple[_FeatureGroup, ...] = (
    # Per-channel time statistics (8 groups)
    *(_make_channel_time_group(ch, include_extrema_and_median=True, include_zcr=True) for ch in _ACC_AXES),
    _make_channel_time_group("acc_norm", include_extrema_and_median=True, include_zcr=False),
    *(_make_channel_time_group(ch, include_extrema_and_median=False, include_zcr=True) for ch in _GYR_AXES),
    _make_channel_time_group("gyr_norm", include_extrema_and_median=False, include_zcr=False),
    # Per-channel jerk, Welch PSD, and permutation entropy (24 groups)
    *(_make_channel_jerk_group(ch) for ch in _ALL_CHANNELS),
    *(_make_channel_spectral_group(ch) for ch in _ALL_CHANNELS),
    *(_make_channel_perm_entropy_group(ch) for ch in _ALL_CHANNELS),
    # Cross-axis ratios, dominance, correlations, and coherence (13 groups)
    _make_triad_ratio_group("acc", "energy"),
    _make_triad_ratio_group("gyr", "energy"),
    _make_triad_ratio_group("acc", "psd"),
    _make_triad_ratio_group("gyr", "psd"),
    _make_axis_dominance_group("acc"),
    _make_axis_dominance_group("gyr"),
    _FeatureGroup(
        "gyr_axis_correlations", frozenset(("corr_is_ml", "corr_is_pa", "corr_ml_pa")), _compute_gyr_correlations
    ),
    _make_coherence_group("gyr_is", "gyr_ml"),
    _make_coherence_group("gyr_is", "gyr_pa"),
    _make_coherence_group("gyr_ml", "gyr_pa"),
    _make_coherence_group("acc_is", "acc_ml"),
    _make_coherence_group("acc_is", "acc_pa"),
    _make_coherence_group("acc_ml", "acc_pa"),
    # Norm temporal dynamics (7 independent groups)
    _FeatureGroup(
        "gyr_norm_noise_activity", frozenset(("pct_above_noise_norm", "duty_cycle_norm")), _compute_gyr_noise_activity
    ),
    _FeatureGroup("gyr_norm_burst_count", frozenset(("burst_count_norm",)), _compute_gyr_burst_count),
    _FeatureGroup(
        "gyr_norm_moving_range",
        frozenset(("moving_range_mean_norm",)),
        lambda ctx: {"moving_range_mean_norm": _batched_moving_range_mean(ctx.gyr_norm, ctx.rolling_win)},
    ),
    _FeatureGroup(
        "gyr_norm_near_zero",
        frozenset(("median_near_zero_duration_norm",)),
        lambda ctx: {
            "median_near_zero_duration_norm": _batched_true_run_median_max(ctx.gyr_norm < ctx.near_zero_thr, ctx.dt)[0]
        },
    ),
    _FeatureGroup(
        "acc_norm_near_zero",
        frozenset(("max_near_zero_duration_norm",)),
        lambda ctx: {
            "max_near_zero_duration_norm": _batched_true_run_median_max(ctx.acc_norm < ctx.near_zero_thr, ctx.dt)[1]
        },
    ),
    _FeatureGroup(
        "gyr_norm_rolling_var",
        frozenset(("rolling_var_mean_norm",)),
        lambda ctx: {"rolling_var_mean_norm": _batched_rolling_var_mean_std(ctx.gyr_norm, ctx.rolling_win)[0]},
    ),
    _FeatureGroup(
        "acc_norm_rolling_var",
        frozenset(("rolling_var_std_norm",)),
        lambda ctx: {"rolling_var_std_norm": _batched_rolling_var_mean_std(ctx.acc_norm, ctx.rolling_win)[1]},
    ),
)

_FULL_FEATURE_SET = frozenset(FULL_FEATURE_ORDER)
_FEATURE_SET_90PCT = frozenset(FEATURE_ORDER_90PCT)


@lru_cache(maxsize=1)
def _feature_registry() -> tuple[tuple[_FeatureGroup, ...], dict[str, _FeatureGroup]]:
    from mobgap.weartime.xgboost._orientation_invariant import (  # noqa: PLC0415 - Avoid circular import with helper module.
        ORIENTATION_INVARIANT_FEATURE_GROUPS,
    )

    all_groups = (*_ORIENTED_FEATURE_GROUPS, *ORIENTATION_INVARIANT_FEATURE_GROUPS)
    feature_to_group: dict[str, _FeatureGroup] = {}
    for group in all_groups:
        for feature_name in group.features:
            feature_to_group[feature_name] = group
    return all_groups, feature_to_group


class _FeatureExtractionPlan(NamedTuple):
    """Resolved execution plan mapping requested features to computational subgroups."""

    requested: tuple[str, ...]
    groups: tuple[_FeatureGroup, ...]
    has_oriented: bool
    partial_groups: tuple[tuple[str, int, int], ...]


def _plan_feature_extraction(feature_names: Sequence[str] = ()) -> _FeatureExtractionPlan:
    _, feature_to_group = _feature_registry()
    requested = tuple(feature_names or FEATURE_ORDER_90PCT)
    unknown = set(requested) - feature_to_group.keys()
    if unknown:
        raise ValueError(f"Unsupported XGBoost feature(s): {sorted(unknown)}")

    groups = tuple(dict.fromkeys(feature_to_group[name] for name in requested))
    requested_set = frozenset(requested)
    partial_groups = (
        tuple(
            (group.name, len(requested_set & group.features), len(group.features))
            for group in groups
            if not group.features.issubset(requested_set)
        )
        if requested_set != _FEATURE_SET_90PCT
        else ()
    )
    return _FeatureExtractionPlan(
        requested=requested,
        groups=groups,
        has_oriented=bool(requested_set & _FULL_FEATURE_SET),
        partial_groups=partial_groups,
    )


def _warn_partial_feature_groups(plan: _FeatureExtractionPlan, *, stacklevel: int = 3) -> None:
    if not plan.partial_groups:
        return
    details = ", ".join(f"{selected}/{total} from '{name}'" for name, selected, total in plan.partial_groups)
    warnings.warn(
        f"Selected a subset of batched feature group(s) ({details}). "
        "Each triggered group computes all of its coupled features before slicing the requested columns, "
        "which may incur some extra computation overhead.",
        UserWarning,
        stacklevel=stacklevel,
    )


def extract_features_batched(  # noqa: PLR0917 - Preserve the established feature extraction API.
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
    *,
    _prepared: _PreparedRecording | None = None,
    _plan: _FeatureExtractionPlan | None = None,
) -> pd.DataFrame:
    """Extract any subset or mix of supported XGBoost wear-time features using declarative subgroups."""
    if _plan is None:
        plan = _plan_feature_extraction(feature_names)
        _warn_partial_feature_groups(plan, stacklevel=2)
    else:
        plan = _plan

    if len(window_start_end) == 0:
        return pd.DataFrame(columns=list(plan.requested))

    starts = window_start_end[:, 0].astype(np.int64, copy=False)
    window_samples = int(window_start_end[0, 1] - window_start_end[0, 0])
    if not np.all(window_start_end[:, 1] - window_start_end[:, 0] == window_samples):
        raise ValueError("Batched feature extraction requires fixed-size windows.")

    if plan.has_oriented and window_samples != int(5.0 * fs):
        warnings.warn(
            f"Input window duration is {window_samples / fs:.2f}s. "
            f"Model was trained on 5.0s windows. Performance may be affected.",
            UserWarning,
            stacklevel=2,
        )

    acc_data, gyr_data = _windowed_sensor_arrays(df, starts, window_samples, acc_axes, gyr_axes)
    ctx = _BatchContext(
        acc=acc_data,
        gyr=gyr_data,
        fs=fs,
        dt=dt,
        starts=starts,
        lf_band=lf_band,
        rolling_win=rolling_win,
        noise_floor=noise_floor,
        near_zero_thr=near_zero_thr,
        prepared=_prepared,
    )
    computed: dict[str, np.ndarray] = {}
    for group in plan.groups:
        computed.update(group.compute(ctx))
    return pd.DataFrame({name: computed[name] for name in plan.requested})
