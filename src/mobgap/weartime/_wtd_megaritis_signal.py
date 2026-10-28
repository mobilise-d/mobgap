# Copyright 2026 Dr Dimitrios Megaritis
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from datetime import time
from typing import Any, Self, Union, Unpack

import numpy as np
import pandas as pd
from joblib import Memory
from scipy.signal import welch
from tpcp import cf
from tpcp.caching import hybrid_cache

from mobgap._utils_internal.misc import timed_action_method
from mobgap.utils.intervals import (
    bool_array_to_start_end_array,
)
from mobgap.weartime.base import BaseWeartimeDetector, _unify_weartime_df, base_weartime_docfiller
from mobgap.weartime.utils._intervals import _validate_waking_hours, _with_local_datetimes
from mobgap.weartime.utils.windows_to_weartime import (
    remove_isolated_short_periods_from_intervals,
    remove_short_wear_bouts_by_ratio_from_intervals,
)

_MIN_SAMPLING_RATE_HZ = 50.0


def _window_starts(n_samples: int, window_samples: int, step_samples: int) -> np.ndarray:
    if n_samples < window_samples:
        return np.array([], dtype=np.int64)
    return np.arange(0, n_samples - window_samples + 1, step_samples, dtype=np.int64)


def _aggregate_macro_votes(macro_decisions: list[dict[str, Any]], data_length: int) -> tuple[np.ndarray, np.ndarray]:
    """Count wear and non-wear votes on segments between macro-window boundaries."""
    macro_bounds = np.array([(row["start"], row["end"]) for row in macro_decisions], dtype=np.int64)
    boundaries, boundary_indices = np.unique(
        np.concatenate(([0, data_length], macro_bounds.ravel())), return_inverse=True
    )
    macro_indices = boundary_indices[2:].reshape(-1, 2)
    vote_columns = np.array([row["macro_non_wear"] for row in macro_decisions], dtype=np.intp)
    vote_diff = np.zeros((len(boundaries), 2), dtype=np.int32)
    np.add.at(vote_diff, (macro_indices[:, 0], vote_columns), 1)
    np.add.at(vote_diff, (macro_indices[:, 1], vote_columns), -1)
    return boundaries, np.cumsum(vote_diff[:-1], axis=0)


def _spectral_centroid_batched(
    signal: np.ndarray,
    starts: np.ndarray,
    offsets: np.ndarray,
    *,
    sampling_rate_hz: float,
) -> np.ndarray:
    windows = signal[starts[:, None] + offsets]
    frequencies, power = welch(windows, fs=sampling_rate_hz, nperseg=len(offsets), axis=1)
    total_power = power.sum(axis=1)
    weighted_power = (power * frequencies).sum(axis=1)
    centroid = np.full(len(starts), np.nan, dtype=np.float64)
    signal_range = np.ptp(windows, axis=1)
    has_variation = signal_range > np.finfo(np.float64).eps * np.maximum(1.0, np.max(np.abs(windows), axis=1))
    np.divide(weighted_power, total_power, out=centroid, where=(total_power > 0) & has_variation)
    return centroid


def _extract_micro_window_features(
    data: pd.DataFrame,
    *,
    starts: np.ndarray,
    window_samples: int,
    sampling_rate_hz: float,
    feature_batch_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-micro-window acceleration std and gyroscope spectral centroids."""
    acc_pa = data["acc_pa"].to_numpy(copy=False)
    gyr_ml = data["gyr_ml"].to_numpy(copy=False)
    gyr_is = data["gyr_is"].to_numpy(copy=False)
    offsets = np.arange(window_samples, dtype=np.int64)

    acc_pa_std = np.empty(len(starts), dtype=np.float64)
    gyr_ml_centroid = np.empty(len(starts), dtype=np.float64)
    gyr_is_centroid = np.empty(len(starts), dtype=np.float64)

    for batch_start in range(0, len(starts), feature_batch_size):
        batch = starts[batch_start : batch_start + feature_batch_size]
        batch_end = batch_start + len(batch)
        batch_offsets = batch[:, None] + offsets
        acc_pa_std[batch_start:batch_end] = np.std(acc_pa[batch_offsets], axis=1, ddof=1, dtype=np.float64)
        gyr_ml_centroid[batch_start:batch_end] = _spectral_centroid_batched(
            gyr_ml, batch, offsets, sampling_rate_hz=sampling_rate_hz
        )
        gyr_is_centroid[batch_start:batch_end] = _spectral_centroid_batched(
            gyr_is, batch, offsets, sampling_rate_hz=sampling_rate_hz
        )

    return acc_pa_std, gyr_ml_centroid, gyr_is_centroid


def _cached_micro_window_features(
    data: pd.DataFrame,
    *,
    starts: np.ndarray,
    window_samples: int,
    sampling_rate_hz: float,
    feature_batch_size: int,
    memory: Memory,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    extract = _extract_micro_window_features
    if memory.location is not None:
        extract = hybrid_cache(memory, False, fast_inaccurate_hashing=True)(extract)
    return extract(
        data,
        starts=starts,
        window_samples=window_samples,
        sampling_rate_hz=sampling_rate_hz,
        feature_batch_size=feature_batch_size,
    )


@base_weartime_docfiller
class WtdMegaritisSignal(BaseWeartimeDetector):
    """Detect wear-time intervals from lower-back acceleration variability and gyroscope spectral centroids.

    The algorithm uses gyroscopes to detect angular (rotational) movement during true wear-time.
    Natural body movements show characteristic low-frequency rotational patterns (<15-17 Hz).
    Movement variability is intended to capture micro-movements during wear, including low-intensity activity.
    Performance has not been evaluated separately across activity intensities.

    **Data Requirements:** Requires body-frame ``acc_pa``, ``gyr_ml``, and ``gyr_is`` at a sampling rate of at least
    50 Hz.

    Parameters
    ----------
    macro_win_size_min : int
        Macro window size in minutes (default: 60).
    macro_win_step_min : float
        Macro window step in minutes; fractional minutes are supported (default: 15).
    micro_win_size_s : float
        Micro window size in seconds; fractional seconds are supported and converted to sample counts (default: 5).
    micro_win_overlap : float
        Fraction of each micro window that overlaps the next, in ``[0.0, 1.0)`` (default: 0.5).
    macro_nonwear_thresh : float
        Minimum fraction of non-wear micro windows for a macro window to count as non-wear (default: 0.4).
    gyr_ml_centroid_thresh_hz : float
        Upper threshold in Hz for the ML gyroscope spectral centroid; micro windows strictly below this value pass
        the ML criterion (default: 16.0).
    gyr_is_centroid_thresh_hz : float
        Upper threshold in Hz for the IS gyroscope spectral centroid; micro windows strictly below this value pass
        the IS criterion (default: 18.0).
    acc_pa_std_thresh_ms2 : float
        Lower threshold in m/s² for PA acceleration sample standard deviation; micro windows strictly above this
        value pass the PA criterion (default: 0.17).
    voting_mode : bool
        When ``True`` (default), a micro window counts as wear if at least ``min_features_required`` of the three
        feature criteria pass. When ``False``, all three criteria must pass and ``min_features_required`` is ignored.
    min_features_required : int
        Minimum number of the three feature criteria (1 to 3) required to classify a micro window as wear when
        ``voting_mode=True`` (default: 2).
    waking_hours : tuple[datetime.time, datetime.time]
        Local waking-hours window used for ``total_weartime_during_waking_min_`` as ``(start, end)``.
    feature_batch_size : int
        Number of micro windows processed together during feature extraction. Their duration is set by
        ``micro_win_size_s`` (five seconds by default). Larger batches reduce overhead; smaller batches reduce peak
        memory use.
    store_sample_votes : bool
        Store per-sample vote counts in ``diagnostics_["sample_votes"]``. Disabled by default. Enable only when
        individual votes are needed, because the DataFrame uses large amounts of memory on full-day recordings.
    memory : joblib.Memory, optional
        Optional joblib cache for the extracted micro-window features (acceleration standard deviation and gyroscope
        spectral centroids). Useful when testing multiple threshold settings on the same recordings. Defaults to
        ``Memory(None)`` (no caching).

    Other Parameters
    ----------------
    %(other_parameters)s

    Attributes
    ----------
    %(weartime_list_)s
    %(total_weartime_samples_)s
    %(total_weartime_min_)s
    %(total_weartime_during_waking_min_)s
    %(perf_)s
    diagnostics_ : dict
        Macro-window diagnostics and, when requested, per-sample votes.

    Notes
    -----
    Paper under submission.

    The default parameters were tuned on the SUSTAIN lower-back wear-time dataset, so they may need to be adjusted
    for other sensor hardware, placements, sampling rates, or populations. The 50 Hz minimum gives a 25 Hz Nyquist
    frequency, above both default gyroscope centroid thresholds (16 Hz and 18 Hz). This is only a technical minimum,
    not a validation of performance at 50 Hz; validate or re-tune the thresholds when using a different sampling rate.

    **Algorithm Workflow**

    1. Sliding macro windows are defined over the input data
    2. Complete macro windows with the same micro-step phase share a grid of micro windows whose duration is
       ``micro_win_size_s`` (five seconds by default)
    3. Three features are extracted per micro window:
       gyr_ml_spectral_centroid (Welch power-weighted mean frequency of mediolateral gyroscope data),
       gyr_is_spectral_centroid (Welch power-weighted mean frequency of vertical gyroscope data),
       acc_pa_std (variability of anteroposterior acceleration)
       Each spectral centroid is ``sum(frequency * Welch power) / sum(Welch power)``.
    4. Each micro window is classified using 2-out-of-3 voting
    5. Macro-level decision via probability threshold (default 0.4)
    6. Per-sample votes accumulated from overlapping macro windows
    7. Final wear/non-wear determined by vote majority
    8. Two-stage post-processing removes artifacts

    Post-processing rationale: Stage 1 (15-second filter) removes brief isolated periods
    from sensor noise or voting conflicts. Stage 2 (20-minute ratio filter) removes short
    wear bouts surrounded by disproportionate non-wear (ratio <0.3), likely device handling
    rather than true wear events.

    **Waking Hours Calculation**

    In addition to total wear-time, this algorithm calculates wear-time during waking hours
    (07:00-22:00 by default), required for Mobilise-D DMO weekly aggregation. The waking hours value is
    extracted from the post-processed sample-level predictions by filtering wear-time to the
    configured waking-hours window.

    Recordings must be segmented per day. A timezone-aware ``DatetimeIndex`` defines the local waking-hours window.
    Otherwise, sample zero is assumed to be midnight with a warning, and DST cannot be considered. Partial days
    contribute only wear-time within the configured window. Accessing ``total_weartime_during_waking_min_`` raises an
    error for localized recordings that cross local midnight, or recordings without localized timestamps that exceed
    24 hours.

    When the input has a timezone-aware ``DatetimeIndex``, ``weartime_list_`` also contains
    ``local_datetime_start`` and ``local_datetime_end`` in that timezone.
    """

    diagnostics_: dict[str, Union[pd.DataFrame, list]]

    def __init__(
        self,
        *,
        macro_win_size_min: int = 60,
        macro_win_step_min: float = 15,
        micro_win_size_s: float = 5,
        micro_win_overlap: float = 0.5,
        macro_nonwear_thresh: float = 0.4,
        gyr_ml_centroid_thresh_hz: float = 16.0,
        gyr_is_centroid_thresh_hz: float = 18.0,
        acc_pa_std_thresh_ms2: float = 0.17,
        voting_mode: bool = True,
        min_features_required: int = 2,
        waking_hours: tuple[time, time] = (time(7), time(22)),
        feature_batch_size: int = 4096,
        store_sample_votes: bool = False,
        memory: Memory = cf(Memory(None)),
    ) -> None:
        self.macro_win_size_min = macro_win_size_min
        self.macro_win_step_min = macro_win_step_min
        self.micro_win_size_s = micro_win_size_s
        self.micro_win_overlap = micro_win_overlap
        self.macro_nonwear_thresh = macro_nonwear_thresh
        self.gyr_ml_centroid_thresh_hz = gyr_ml_centroid_thresh_hz
        self.gyr_is_centroid_thresh_hz = gyr_is_centroid_thresh_hz
        self.acc_pa_std_thresh_ms2 = acc_pa_std_thresh_ms2
        self.voting_mode = voting_mode
        self.min_features_required = min_features_required
        self.waking_hours = waking_hours
        self.feature_batch_size = feature_batch_size
        self.store_sample_votes = store_sample_votes
        self.memory = memory

    @timed_action_method
    @base_weartime_docfiller
    def detect(
        self,
        data: pd.DataFrame,
        *,
        sampling_rate_hz: float,
        **_: Unpack[dict[str, Any]],
    ) -> Self:
        """
        %(detect_short)s using multi-level voting on gyroscope and accelerometer features.

        The algorithm processes data through three levels of decision-making plus two-stage post-processing:
        1. Micro-level: Feature-based classification (2/3 voting on gyro + accel features)
        2. Macro-level: Aggregation of micro windows via probability threshold
        3. Sample-level: Majority voting across overlapping macro windows
        4. Post-processing Stage 1: Remove brief isolated periods (<15 seconds)
        5. Post-processing Stage 2: Remove short wear bouts (≤20 min) with low contextual ratio (<0.3)

        Parameters
        ----------
        %(detect_para)s

        %(detect_return)s

        Attributes
        ----------
        diagnostics_ : dict
            Diagnostic information containing:

            - 'macro': DataFrame with per-macro-window statistics
            - 'sample_votes': DataFrame with per-sample vote distributions, if ``store_sample_votes=True``
        """
        # The 18 Hz gyro centroid threshold needs a Nyquist frequency above 18 Hz. Use 50 Hz as a practical floor
        # so both default gyro thresholds remain within the measured frequency range.
        if sampling_rate_hz < _MIN_SAMPLING_RATE_HZ:
            raise ValueError(f"WtdMegaritisSignal requires a sampling rate of at least {_MIN_SAMPLING_RATE_HZ:g} Hz.")

        # cwa-reader-rs 0.3 omits gyro axes that were not recorded. This detector needs both body-frame gyro axes;
        # absent axes must not be treated as zero-valued measurements.
        missing_columns = {"acc_pa", "gyr_ml", "gyr_is"} - set(data.columns)
        if missing_columns:
            raise ValueError(f"Missing required body-frame channels: {sorted(missing_columns)}")

        sensor_data = data.filter(regex=r"^(acc|gyr)_")
        if sensor_data.isna().to_numpy().any():
            raise ValueError("Accelerometer and gyroscope data must not contain NaN values.")

        self.data = data
        self.sampling_rate_hz = sampling_rate_hz
        data_length = len(data)
        self.diagnostics_ = {"macro": []}
        _validate_waking_hours(self.waking_hours)
        if not 0 <= self.micro_win_overlap < 1:
            raise ValueError("`micro_win_overlap` must be between 0 (inclusive) and 1 (exclusive).")

        window_samples = int(self.macro_win_size_min * 60 * self.sampling_rate_hz)
        step_samples = int(self.macro_win_step_min * 60 * self.sampling_rate_hz)
        micro_window_samples = int(self.micro_win_size_s * self.sampling_rate_hz)
        micro_step_samples = int(micro_window_samples * (1 - self.micro_win_overlap))

        if micro_step_samples <= 0:
            raise ValueError(
                "The micro-window step must be positive. Check `micro_win_size_s` and `micro_win_overlap`."
            )
        if self.feature_batch_size <= 0:
            raise ValueError("`feature_batch_size` must be a positive integer.")

        if data_length < window_samples:
            self._process_single_macro_window(
                data=data,
                start_idx=0,
                end_idx=data_length,
                sampling_rate_hz=sampling_rate_hz,
                micro_window_samples=micro_window_samples,
                micro_step_samples=micro_step_samples,
                is_boundary=True,
                is_short_recording=True,
            )
        else:
            complete_macro_starts = _window_starts(data_length, window_samples, step_samples)
            self._process_complete_macro_windows(
                data=data,
                macro_starts=complete_macro_starts,
                window_samples=window_samples,
                micro_window_samples=micro_window_samples,
                micro_step_samples=micro_step_samples,
                sampling_rate_hz=sampling_rate_hz,
            )

            last_complete_macro_end = int(complete_macro_starts[-1] + window_samples)
            if last_complete_macro_end < data_length:
                # The final boundary window is anchored to the recording end and can be shifted relative to the shared
                # global micro-window grid, so it is classified separately.
                self._process_single_macro_window(
                    data=data,
                    start_idx=max(0, data_length - window_samples),
                    end_idx=data_length,
                    sampling_rate_hz=sampling_rate_hz,
                    micro_window_samples=micro_window_samples,
                    micro_step_samples=micro_step_samples,
                    is_boundary=True,
                    is_short_recording=False,
                )

        # Votes are constant between macro-window boundaries, so aggregate those segments without per-sample arrays.
        boundaries, votes = _aggregate_macro_votes(self.diagnostics_["macro"], data_length)
        wear_votes, non_wear_votes = votes.T
        # Equal votes favor wear when a window has voted; samples without evidence remain non-wear.
        weartime_flags = (wear_votes >= non_wear_votes) & ((wear_votes + non_wear_votes) > 0)
        interval_indices = bool_array_to_start_end_array(weartime_flags).astype(np.int64, copy=False).reshape(-1, 2)
        weartime_intervals = boundaries[interval_indices]

        # Stage 1 removes brief isolated periods caused by sensor noise, voting edge effects, or transient artifacts.
        weartime_intervals = remove_isolated_short_periods_from_intervals(
            weartime_intervals,
            data_length=data_length,
            min_period_s=15.0,
            sampling_rate_hz=self.sampling_rate_hz,
        )
        # Stage 2 removes short wear bouts that are likely device handling rather than sustained wear.
        weartime_intervals = remove_short_wear_bouts_by_ratio_from_intervals(
            weartime_intervals,
            data_length=data_length,
            max_wear_bout_duration_min=20.0,
            min_wear_to_nonwear_ratio=0.3,
            sampling_rate_hz=self.sampling_rate_hz,
        )

        self.diagnostics_["macro"].sort(key=lambda row: row["start"])
        self.diagnostics_["macro"] = pd.DataFrame(self.diagnostics_["macro"])
        if self.store_sample_votes:
            wear_votes = np.repeat(wear_votes, np.diff(boundaries))
            non_wear_votes = np.repeat(non_wear_votes, np.diff(boundaries))
            self.diagnostics_["sample_votes"] = pd.DataFrame(
                {
                    "wear_votes": wear_votes,
                    "non_wear_votes": non_wear_votes,
                    "vote_margin": wear_votes - non_wear_votes,
                }
            )

        self.weartime_list_ = pd.DataFrame(weartime_intervals, columns=["start", "end"]).rename_axis(index="wt_id")
        self.weartime_list_["end"] = self.weartime_list_["end"].clip(upper=data_length)
        self.weartime_list_ = _unify_weartime_df(self.weartime_list_)
        self.weartime_list_ = _with_local_datetimes(self.weartime_list_, data, sampling_rate_hz)

        return self

    def _process_complete_macro_windows(
        self,
        *,
        data: pd.DataFrame,
        macro_starts: np.ndarray,
        window_samples: int,
        micro_window_samples: int,
        micro_step_samples: int,
        sampling_rate_hz: float,
    ) -> None:
        if len(macro_starts) == 0:
            return

        n_micro_per_macro = len(_window_starts(window_samples, micro_window_samples, micro_step_samples))
        if n_micro_per_macro == 0:
            return

        # A macro start may have a different phase on the micro-step grid. Reuse features only within matching phases.
        phases = macro_starts % micro_step_samples
        for phase in np.unique(phases):
            phase_macro_starts = macro_starts[phases == phase]
            first_micro_start = int(phase_macro_starts[0])
            last_micro_start = int(phase_macro_starts[-1] + (n_micro_per_macro - 1) * micro_step_samples)
            global_micro_starts = np.arange(
                first_micro_start,
                last_micro_start + micro_step_samples,
                micro_step_samples,
                dtype=np.int64,
            )
            micro_wear_flags = self._classify_micro_windows_from_starts(
                data=data,
                starts=global_micro_starts,
                window_samples=micro_window_samples,
                sampling_rate_hz=sampling_rate_hz,
            )
            non_wear_prefix = np.concatenate([[0], np.cumsum(~micro_wear_flags, dtype=np.int64)])

            for start_idx in phase_macro_starts:
                end_idx = int(start_idx + window_samples)
                micro_start_idx = int((start_idx - first_micro_start) // micro_step_samples)
                n_non_wear = int(
                    non_wear_prefix[micro_start_idx + n_micro_per_macro] - non_wear_prefix[micro_start_idx]
                )
                self._add_macro_decision(
                    start_idx=int(start_idx),
                    end_idx=end_idx,
                    n_micro_windows=n_micro_per_macro,
                    n_non_wear=n_non_wear,
                    is_boundary=False,
                    is_short_recording=False,
                )

    def _process_single_macro_window(
        self,
        *,
        data: pd.DataFrame,
        start_idx: int,
        end_idx: int,
        sampling_rate_hz: float,
        micro_window_samples: int,
        micro_step_samples: int,
        is_boundary: bool,
        is_short_recording: bool,
    ) -> None:
        relative_micro_starts = _window_starts(end_idx - start_idx, micro_window_samples, micro_step_samples)
        if len(relative_micro_starts) == 0:
            return

        micro_wear_flags = self._classify_micro_windows_from_starts(
            data=data,
            starts=relative_micro_starts + start_idx,
            window_samples=micro_window_samples,
            sampling_rate_hz=sampling_rate_hz,
        )
        self._add_macro_decision(
            start_idx=start_idx,
            end_idx=end_idx,
            n_micro_windows=len(micro_wear_flags),
            n_non_wear=int((~micro_wear_flags).sum()),
            is_boundary=is_boundary,
            is_short_recording=is_short_recording,
        )

    def _classify_micro_windows_from_starts(
        self,
        *,
        data: pd.DataFrame,
        starts: np.ndarray,
        window_samples: int,
        sampling_rate_hz: float,
    ) -> np.ndarray:
        if len(starts) == 0:
            return np.empty(0, dtype=bool)
        if window_samples == 1:
            return np.zeros(len(starts), dtype=bool)

        acc_pa_std, gyr_ml_centroid, gyr_is_centroid = _cached_micro_window_features(
            data,
            starts=starts,
            window_samples=window_samples,
            sampling_rate_hz=sampling_rate_hz,
            feature_batch_size=self.feature_batch_size,
            memory=self.memory,
        )
        return self._classify_feature_arrays(
            acc_pa_std=acc_pa_std,
            gyr_ml_centroid=gyr_ml_centroid,
            gyr_is_centroid=gyr_is_centroid,
        )

    def _classify_feature_arrays(
        self,
        *,
        acc_pa_std: np.ndarray,
        gyr_ml_centroid: np.ndarray,
        gyr_is_centroid: np.ndarray,
    ) -> np.ndarray:
        gyr_ml_wear = gyr_ml_centroid < self.gyr_ml_centroid_thresh_hz
        gyr_is_wear = gyr_is_centroid < self.gyr_is_centroid_thresh_hz
        acc_pa_wear = acc_pa_std > self.acc_pa_std_thresh_ms2

        if self.voting_mode:
            wear_score = gyr_ml_wear.astype(np.int8) + gyr_is_wear.astype(np.int8) + acc_pa_wear.astype(np.int8)
            wear_flags = wear_score >= self.min_features_required
        else:
            wear_flags = gyr_ml_wear & gyr_is_wear & acc_pa_wear

        return wear_flags

    def _add_macro_decision(
        self,
        *,
        start_idx: int,
        end_idx: int,
        n_micro_windows: int,
        n_non_wear: int,
        is_boundary: bool,
        is_short_recording: bool,
    ) -> None:
        n_wear = n_micro_windows - n_non_wear
        macro_score = n_non_wear / n_micro_windows
        macro_non_wear = macro_score >= self.macro_nonwear_thresh

        self.diagnostics_["macro"].append(
            {
                "start": start_idx,
                "end": end_idx,
                "macro_score": macro_score,
                "macro_non_wear": macro_non_wear,
                "n_micro_windows": n_micro_windows,
                "micro_non_wear_rate": macro_score,
                "n_wear": n_wear,
                "n_non_wear": n_non_wear,
                "is_boundary_window": is_boundary,
                "is_short_recording": is_short_recording,
            }
        )
