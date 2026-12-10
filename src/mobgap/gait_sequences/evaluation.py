"""Class to validate gait sequence detection results."""

import warnings
from typing import Any, Literal, Optional, Union, Unpack

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from mobgap.gait_sequences._evaluation_scorer import (
    gsd_final_agg,
    gsd_per_datapoint_score,
    gsd_score,
)
from mobgap.gait_sequences._intervals import (
    _coerce_common_interval_dtype,
    _ensure_integer_intervals,
    _sweep_interval_states,
)
from mobgap.utils.evaluation import (
    accuracy_score,
    combine_detected_and_reference_metrics,
    count_samples_in_intervals,
    count_samples_in_match_intervals,
    extract_tp_matches,
    npv_score,
    precision_recall_f1_score,
    specificity_score,
)


def calculate_matched_gsd_performance_metrics(
    matches: pd.DataFrame, *, zero_division: Literal["warn", 0, 1] = "warn"
) -> dict[str, Union[float, int]]:
    """
    Calculate commonly known performance metrics for based on the matched overlap with the reference.

    This method assumes that you already calculated the overlapping regions between the ground truth and the detected
    gait sequences using the :func:`~mobgap.gait_sequences.evaluation.categorize_intervals_per_sample` method.
    This function then calculates the performance metrics based on the number of true positive, false positive,
    false negative, and true negative matches between detected and reference.
    All calculations are performed on the sample level.
    This means the intervals provided by the input dataframe are used to calculate the number of samples in each
    category.

    The following metrics are always returned:

    - `tp_samples`: Number of samples that are correctly detected as gait sequences.
    - `fp_samples`: Number of samples that are falsely detected as gait sequences.
    - `fn_samples`: Number of samples that are not detected as gait sequences.
    - `precision`: Precision of the detected gait sequences.
    - `recall`: Recall of the detected gait sequences.
    - `f1_score`: F1 score of the detected gait sequences.
    - `tn_samples`: Number of samples that are correctly not detected as gait sequences.
    - `specificity`: Specificity of the detected gait sequences.
    - `accuracy`: Accuracy of the detected gait sequences.
    - `npv`: Negative predictive value of the detected gait sequences.

    See the documentation of :func:`~mobgap.utils.evaluation.precision_recall_f1_score` for more details.

    Note, that some of the metrics might run into zero division errors depending on the input data.
    The resulting value can be controlled by the `zero_division` parameter.
    See the documentation of :func:`~mobgap.utils.evaluation.specificity_score`,
    :func:`~mobgap.utils.evaluation.accuracy_score`, and :func:`~mobgap.utils.evaluation.npv_score` for more
    details.
    Note, that you can only control the behavior of the zero division for all metrics at once.
    If you need individual control, you need to calculate the metrics separately.

    Parameters
    ----------
    matches: pd.DataFrame
        A DataFrame as returned by :func:`~mobgap.gait_sequences.evaluation.categorize_intervals_per_sample`.
        It contains the matched intervals between algorithm output and reference with their `start` and `end` index
        and the respective `match_type`.
    zero_division : "warn", 0 or 1, default="warn"
        Sets the value to return when there is a zero division. If set to
        "warn", this acts as 0, but warnings are also raised.

    Returns
    -------
    gsd_metrics: dict

    See Also
    --------
    calculate_unmatched_gsd_performance_metrics
        For calculating performance metrics without matching the detected and reference gait sequences.
    categorize_intervals_per_sample
        For categorizing the detected and reference gait sequences on a sample-wise level.
        This is required to calculate the ``matches`` parameter for this function.

    """
    matches = _check_sample_level_matches_sanity(matches)

    tp_samples = count_samples_in_match_intervals(matches, match_type="tp")
    fp_samples = count_samples_in_match_intervals(matches, match_type="fp")
    fn_samples = count_samples_in_match_intervals(matches, match_type="fn")
    tn_samples = count_samples_in_match_intervals(matches, match_type="tn")

    # estimate performance metrics
    precision_recall_f1 = precision_recall_f1_score(matches, zero_division=zero_division)

    gsd_metrics = {
        "tp_samples": tp_samples,
        "fp_samples": fp_samples,
        "fn_samples": fn_samples,
        **precision_recall_f1,
        "tn_samples": tn_samples,
        "specificity": specificity_score(matches, zero_division=zero_division),
        "accuracy": accuracy_score(matches, zero_division=zero_division),
        "npv": npv_score(matches, zero_division=zero_division),
    }
    return gsd_metrics


def calculate_unmatched_gsd_performance_metrics(
    *,
    gsd_list_detected: pd.DataFrame,
    gsd_list_reference: pd.DataFrame,
    sampling_rate_hz: float,
    zero_division_hint: Union[Literal["warn", "raise"], float] = "warn",
) -> dict[str, Union[float, int]]:
    """
    Calculate general performance metrics that don't rely on matching the detected and reference gait sequences.

    Metrics calculated by this function are just based on the overall amount of gait detected.
    The following metrics are calculated:

    - `reference_gs_duration_s`: Total duration of the reference gait sequences in seconds.
    - `detected_gs_duration_s`: Total duration of the detected gait sequences in seconds.
    - `gs_duration_error_s`: Difference between the detected and reference gait sequence duration in seconds.
    - `gs_relative_duration_error`: gs_duration_error_s divided by reference_gs_duration_s.
    - `gs_absolute_duration_error_s`: Absolute value of gs_duration_error_s.
    - `gs_absolute_relative_duration_error`: gs_absolute_duration_error_s divided by reference_gs_duration_s.
    - `gs_absolute_relative_duration_error_log`: np.log(1 + gs_duration_error_abs_rel)
    - `detected_num_gs`: Total number of detected gait sequences.
    - `reference_num_gs`: Total number of reference gait sequences.
    - `num_gs_error`: Difference between the detected and reference number of gait sequences.
    - `num_gs_relative_error`: num_gs_error divided by reference_num_gs.
    - `num_gs_absolute_error`: Absolute value of num_gs_error.
    - `num_gs_absolute_relative_error`: num_gs_absolute_error divided by reference_num_gs.
    - `num_gs_absolute_relative_error_log`: np.log(1 + num_gs_absolute_relative_error)

    Parameters
    ----------
    gsd_list_detected
       Each row contains a detected gait sequence interval as output from the GSD algorithms.
       The respective start index is stored in a column named `start` and the stop index in a column named `end`.
    gsd_list_reference
       Gold standard to validate the detected gait sequences against.
       Should have the same format as `gsd_list_detected`.
    sampling_rate_hz
        Sampling frequency of the recording in Hz.
    zero_division_hint : "warn", "raise" or np.nan, default="warn"
        Controls the behavior when there is a zero division. If set to "warn",
        affected metrics are set to NaN and a warning is raised.
        If set to "raise", a ZeroDivisionError is raised.
        If set to `np.nan`, the warning is suppressed and the affected metrics are set to NaN.
        Zero division can occur if there are no gait sequences in the reference data, i.e., reference_gs_duration_s = 0

    Returns
    -------
    gsd_metrics: dict

    See Also
    --------
    calculate_matched_gsd_performance_metrics
        For calculating performance metrics based on the matched overlap with the reference.
    categorize_intervals_per_sample
        For categorizing the detected and reference gait sequences on a sample-wise level.

    """
    if sampling_rate_hz <= 0:
        raise ValueError("The sampling rate must be larger than 0.")

    # estimate basic duration metrics
    reference_gs_duration_s = count_samples_in_intervals(gsd_list_reference) / sampling_rate_hz
    detected_gs_duration_s = count_samples_in_intervals(gsd_list_detected) / sampling_rate_hz
    gs_duration_error_s = detected_gs_duration_s - reference_gs_duration_s
    gs_absolute_duration_error_s = abs(gs_duration_error_s)

    # estimate basic gs count metrics
    detected_num_gs = len(gsd_list_detected)
    reference_num_gs = len(gsd_list_reference)
    num_gs_error = detected_num_gs - reference_num_gs
    num_gs_absolute_error = abs(num_gs_error)

    # check if reference gs are present to prevent zero division
    if reference_gs_duration_s == 0:
        if zero_division_hint not in ["warn", "raise", np.nan]:
            raise ValueError('"zero_division" must be set to "warn", "raise" or `np.nan`!')
        if zero_division_hint == "raise":
            raise ZeroDivisionError(
                "Zero division occurred because no gait sequences were detected in the reference data."
            )
        if zero_division_hint == "warn":
            warnings.warn(
                "Zero division occurred because no gait sequences were detected in the reference data. "
                "Affected metrics are set to NaN.",
                UserWarning,
                stacklevel=2,
            )
        gs_relative_duration_error = np.nan
        gs_absolute_relative_duration_error = np.nan
        num_gs_relative_error = np.nan
        num_gs_absolute_relative_error = np.nan
    # no zero division, calculate relative metrics
    else:
        gs_relative_duration_error = np.array(gs_duration_error_s) / reference_gs_duration_s
        gs_absolute_relative_duration_error = np.array(gs_absolute_duration_error_s) / reference_gs_duration_s
        num_gs_relative_error = num_gs_error / np.array(reference_num_gs)
        num_gs_absolute_relative_error = num_gs_absolute_error / np.array(reference_num_gs)

    # logarithmic relative metrics
    gs_absolute_relative_duration_error_log = np.log(1 + gs_absolute_relative_duration_error)
    num_gs_absolute_relative_error_log = np.log(1 + num_gs_absolute_relative_error)

    gsd_metrics = {
        "reference_gs_duration_s": reference_gs_duration_s,
        "detected_gs_duration_s": detected_gs_duration_s,
        "gs_duration_error_s": gs_duration_error_s,
        "gs_relative_duration_error": gs_relative_duration_error,
        "gs_absolute_duration_error_s": gs_absolute_duration_error_s,
        "gs_absolute_relative_duration_error": gs_absolute_relative_duration_error,
        "gs_absolute_relative_duration_error_log": gs_absolute_relative_duration_error_log,
        "detected_num_gs": detected_num_gs,
        "reference_num_gs": reference_num_gs,
        "num_gs_error": num_gs_error,
        "num_gs_relative_error": num_gs_relative_error,
        "num_gs_absolute_error": num_gs_absolute_error,
        "num_gs_absolute_relative_error": num_gs_absolute_relative_error,
        "num_gs_absolute_relative_error_log": num_gs_absolute_relative_error_log,
    }

    # Convert all np.floats to floats
    gsd_metrics = {k: float(v) if isinstance(v, np.float64) else v for k, v in gsd_metrics.items()}

    return gsd_metrics


def categorize_intervals_per_sample(
    *, gsd_list_detected: pd.DataFrame, gsd_list_reference: pd.DataFrame, n_overall_samples: Optional[int] = None
) -> pd.DataFrame:
    """
    Evaluate detected gait sequence intervals against a reference on a sample-wise level.

    The detected and reference dataframes are expected to have columns namend "start" and "end" containing the
    start and end indices of the respective gait sequences.
    Each sample from the detected interval list is categorized as true positive (tp), false positive (fp),
    false negative (fn), or - if the total length of the recording (``n_overall_samples``) is provided - true negative
    (tn).
    The results are concatenated into intervals of tp, fp, fn, and tn matches and returned as a DataFrame.

    The output of this method can be used to calculate performance metrics using the
    :func:`~mobgap.gait_sequences.evaluation.calculate_matched_gsd_performance_metrics` method.

    Parameters
    ----------
    gsd_list_detected
       Each row contains a detected gait sequence interval as output from the GSD algorithms.
       The respective start index is stored in a column named `start` and the stop index in a column named `end`.
    gsd_list_reference
       Gold standard to validate the detected gait sequences against.
       Should have the same format as `gsd_list_detected`.
    n_overall_samples
        Number of samples in the analyzed recording. If provided, true negative intervals will be added to the result.

    Returns
    -------
    pd.DataFrame
        A DataFrame containing the categorized intervals with their `start` and `end` index and the respective
        `match_type`.
        Keep in mind that the intervals are not identical to the intervals in `gsd_list_detected`, but are rather split
        into subsequences according to their match type with the reference.

    Examples
    --------
    >>> from mobgap.gait_sequences.evaluation import categorize_intervals_per_sample
    >>> detected = pd.DataFrame([[0, 10], [20, 30]], columns=["start", "end"])
    >>> reference = pd.DataFrame([[0, 10], [15, 25]], columns=["start", "end"])
    >>> result = categorize_intervals_per_sample(detected, reference)
    >>> result.tp_intervals
           start  end match_type
    0      0   10         tp
    1     15   20         fn
    2     20   25         tp
    3     25   30         fp

    See Also
    --------
    calculate_matched_gsd_performance_metrics
        For calculating performance metrics based on the matches returned by this function.
    calculate_unmatched_gsd_performance_metrics
        For calculating performance metrics without matching the detected and reference gait sequences.

    """
    detected, reference = _check_input_sanity(gsd_list_detected, gsd_list_reference)

    det = _df_to_integer_intervals(detected)
    ref = _df_to_integer_intervals(reference)
    _validate_n_overall_samples(det, ref, n_overall_samples)

    seg_starts, seg_ends, seg_states = _sweep_interval_states(det, ref, merge_adjacent=False)

    if len(seg_states) == 0:
        if n_overall_samples is not None:
            return pd.DataFrame([[0, n_overall_samples - 1, "tn"]], columns=["start", "end", "match_type"])
        return pd.DataFrame(columns=["start", "end", "match_type"])

    seg_starts, seg_ends = _promote_integer_bounds(seg_starts, seg_ends, n_overall_samples)

    if n_overall_samples is None:
        mask = seg_states != 0
        seg_starts = seg_starts[mask]
        seg_ends = seg_ends[mask]
        seg_states = seg_states[mask]
    else:
        seg_starts, seg_ends, seg_states = _add_tn_boundary_segments(
            seg_starts, seg_ends, seg_states, n_overall_samples
        )

    return pd.DataFrame(
        {
            "start": seg_starts,
            "end": seg_ends,
            "match_type": _MATCH_TYPE_LABELS[seg_states],
        }
    )


def _check_sample_level_matches_sanity(matches: pd.DataFrame) -> pd.DataFrame:
    # check if input is a dataframe
    if not isinstance(matches, pd.DataFrame):
        raise TypeError("`matches` must be of type `pandas.DataFrame`.")
    # check for correct columns
    try:
        matches = matches[["start", "end", "match_type"]]
    except KeyError as e:
        raise ValueError("`matches` must have columns named `start`, `end`, and `match_type`.") from e
    # check if `match_type` column contains only valid values
    if not matches["match_type"].isin(["tp", "fp", "fn", "tn"]).all():
        raise ValueError("`match_type` must contain only the values 'tp', 'fp', 'fn', and 'tn'.")
    return matches


_MATCH_TYPE_LABELS = np.array(["tn", "fn", "fp", "tp"])


def _validate_n_overall_samples(det: np.ndarray, ref: np.ndarray, n_overall_samples: Optional[int]) -> None:
    if n_overall_samples is None:
        return
    if not isinstance(n_overall_samples, (int, np.integer)) or isinstance(n_overall_samples, bool):
        raise TypeError("`n_overall_samples` must be an integer or None.")
    if n_overall_samples < 0:
        raise ValueError("`n_overall_samples` must be non-negative.")
    max_ends = [arr[:, 1].max() for arr in (det, ref) if len(arr) > 0]
    if max_ends and n_overall_samples < max(max_ends):
        raise ValueError(
            "The provided `n_overall_samples` parameter is implausible. The number of samples must be at least the "
            "highest end value in the detected and reference gait sequences."
        )


def _promote_integer_bounds(
    starts: np.ndarray,
    ends: np.ndarray,
    n_overall_samples: Optional[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Promote narrow or unsigned integer bounds so ``end - start + 1`` cannot wrap."""
    if starts.dtype == object:
        return starts, ends
    int64_max = np.iinfo(np.int64).max
    max_val = int(ends.max())
    if n_overall_samples is not None:
        max_val = max(max_val, n_overall_samples)
    if np.issubdtype(starts.dtype, np.unsignedinteger) or starts.dtype.itemsize < 8 or max_val >= int64_max:
        target_dtype = np.int64 if max_val < int64_max else object
        return starts.astype(target_dtype), ends.astype(target_dtype)
    return starts, ends


def _add_tn_boundary_segments(
    seg_starts: np.ndarray,
    seg_ends: np.ndarray,
    seg_states: np.ndarray,
    n_overall_samples: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    start_parts = []
    end_parts = []
    state_parts = []
    if seg_starts[0] > 0:
        start_parts.append(np.array([0], dtype=seg_starts.dtype))
        end_parts.append(seg_starts[:1])
        state_parts.append(np.array([0], dtype=np.int8))
    start_parts.append(seg_starts)
    end_parts.append(seg_ends)
    state_parts.append(seg_states)
    if seg_ends[-1] < n_overall_samples - 1:
        start_parts.append(seg_ends[-1:])
        end_parts.append(np.array([n_overall_samples - 1], dtype=seg_ends.dtype))
        state_parts.append(np.array([0], dtype=np.int8))
    if len(start_parts) == 1:
        return seg_starts, seg_ends, seg_states
    return np.concatenate(start_parts), np.concatenate(end_parts), np.concatenate(state_parts)


def _df_to_integer_intervals(df: pd.DataFrame) -> np.ndarray:
    """Extract ``(n, 2)`` integer interval endpoints without mixed-column float64 promotion."""
    if len(df) == 0:
        return np.empty((0, 2), dtype=np.int64)
    starts = _ensure_integer_intervals(df["start"].to_numpy())
    ends = _ensure_integer_intervals(df["end"].to_numpy())
    starts, ends = _coerce_common_interval_dtype(starts, ends)
    return np.column_stack((starts, ends))


def _check_input_sanity(
    gsd_list_detected: pd.DataFrame, gsd_list_reference: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # check if inputs are dataframes
    if not isinstance(gsd_list_detected, pd.DataFrame) or not isinstance(gsd_list_reference, pd.DataFrame):
        raise TypeError("`gsd_list_detected` and `gsd_list_reference` must be of type `pandas.DataFrame`.")
    # check if start and end columns are present
    try:
        detected, reference = gsd_list_detected[["start", "end"]], gsd_list_reference[["start", "end"]]
    except KeyError as e:
        raise ValueError(
            "`gsd_list_detected` and `gsd_list_reference` must have columns named 'start' and 'end'."
        ) from e
    return detected, reference


def plot_categorized_intervals(
    gsd_list_detected: pd.DataFrame, gsd_list_reference: pd.DataFrame, categorized_intervals: pd.DataFrame
) -> Figure:
    """Plot the categorized intervals together with the detected and reference intervals."""
    fig, ax = plt.subplots(figsize=(10, 3))
    _plot_intervals_from_df(gsd_list_reference, 3, ax, color="orange")
    _plot_intervals_from_df(gsd_list_detected, 2, ax, color="blue")
    _plot_intervals_from_df(categorized_intervals.query("match_type == 'tp'"), 1, ax, color="green", label="TP")
    _plot_intervals_from_df(categorized_intervals.query("match_type == 'fp'"), 1, ax, color="red", label="FP")
    _plot_intervals_from_df(categorized_intervals.query("match_type == 'fn'"), 1, ax, color="purple", label="FN")
    plt.yticks([1, 2, 3], ["Categorized", "Detected", "Reference"])
    plt.ylim(0, 4)
    plt.xlabel("Index")
    leg = plt.legend(loc="upper right", bbox_to_anchor=(1, 1.2), ncol=3, frameon=False)
    for handle in leg.legend_handles:
        handle.set_linewidth(10)
    plt.tight_layout()
    return fig


def _sanitize_index(ic_list: pd.DataFrame, list_type: Literal["detected", "reference"]) -> tuple[pd.DataFrame, bool]:
    is_multindex = False
    # check if index is a multiindex and raise warning if it is
    if isinstance(ic_list.index, pd.MultiIndex):
        is_multindex = True
        ic_list.index = ic_list.index.to_flat_index()
        ic_list.index.name = f"gs_id_{list_type}"
    # check if indices are unique
    if not ic_list.index.is_unique:
        raise ValueError(f"The index of `gs_list_{list_type}` must be unique!")
    return ic_list, is_multindex


def _plot_intervals_from_df(df: pd.DataFrame, y: int, ax: Axes, **kwargs: Unpack[dict[str, Any]]) -> None:
    label_set = False
    for _, row in df.iterrows():
        label = kwargs.pop("label", None)
        if label and not label_set:
            ax.hlines(y, row["start"], row["end"], lw=20, label=label, **kwargs)
            label_set = True
        else:
            ax.hlines(y, row["start"], row["end"], lw=20, **kwargs)


def categorize_intervals(
    *,
    gsd_list_detected: pd.DataFrame,
    gsd_list_reference: pd.DataFrame,
    overlap_threshold: float = 0.8,
    multiindex_warning: bool = True,
) -> pd.DataFrame:
    """Evaluate a gait sequence list against a reference sequence-by-sequence with a minimum overlap threshold.

    This compares a gait sequence list against a reference list and classifies each detected sequence as true positive,
    false positive, or false negative.
    A gait sequence is classified as true positive when having at least ``overlap_threshold`` overlap with a reference
    sequence. If a detected sequence has no overlap with any reference sequence, it is classified as false positive.
    If a reference sequence has no overlap with any detected sequence, it is classified as false negative.

    Note, that the threshold is enforced in both directions. That means, that the relative overlap of the detected gait
    sequence with respect to the overall length of the detected interval AND to the overall length of the matched
    reference interval must be at least `overlap_threshold`.

    The detected and reference dataframes are expected to have columns namend "start" and "end" containing the
    start and end indices of the respective gait sequences.
    As index, we support either a single or a multiindex without duplicates
    (i.e., the index must identify each gait sequence uniquely).
    If a multiindex is provided, the single index levels will be ignored for the comparison and matches across different
    index groups will be possible.
    If this is not the intended use case, consider grouping your input data before calling this function
    (see :func:`~mobgap.utils.array_handling.create_multi_groupby`).

    Note, we assume that ``gsd_list_detected`` has no overlaps, but we don't enforce it!
    Additionally, note that this method won't return any new intervals
    (as done in :func:`~mobgap.gait_sequences.evaluation.categorize_intervals_per_sample`).
    Instead, the comparison is done on a sequence-by-sequence level based on the provided intervals.

    Parameters
    ----------
    gsd_list_detected: pd.DataFrame
       Each row contains a detected gait sequence interval as output from the GSD algorithms.
       The respective start index is stored in a column named `start` and the stop index in a column named `stop`.
    gsd_list_reference: pd.DataFrame
       Gold standard to validate the detected gait sequences against.
       Should have the same format as `gsd_list_detected`.
    overlap_threshold: float
        The minimum relative overlap between a detected sequence and its reference with respect to the length of both
        intervals.
        Must be larger than 0.5 and smaller than or equal to 1.
    multiindex_warning
        If True, a warning will be raised if the index of the input data is a MultiIndex, explaining that the index
        levels will be ignored for the matching process.
        This exists, as this is a common source of error, when this function is used together with a typical pipeline
        that iterates over individual gait sequences during the processing using :class:`~mobgap.pipeline.GsIterator`.
        Only set this to False, once you understand the two different usecases.

    Returns
    -------
    matches: pandas.DataFrame
        A 3 column dataframe with the column names `gsd_id_detected`,
        `gsd_id_reference`, and `match_type`.
        Each row is a match containing the index value of the detected and the reference list, that belong together,
        or a tuple of index values in case of a multiindex input.
        The `match_type` column indicates the type of match.
        For all gait sequences that have a match in the reference list, this will be "tp" (true positive).
        Gait sequences that do not have a match will be mapped to a NaN and the match-type will be "fp" (false
        positive).
        All reference gait sequences that do not have a counterpart in the detected list
        are marked as "fn" (false negative).

    Examples
    --------
    >>> from mobgap.gait_sequences.evaluation import categorize_intervals
    >>> detected = pd.DataFrame(
    ...     [[0, 10, 0], [20, 30, 1]], columns=["start", "end", "id"]
    ... ).set_index("id")
    >>> reference = pd.DataFrame(
    ...     [[0, 10, 0], [15, 25, 1]], columns=["start", "end", "id"]
    ... ).set_index("id")
    >>> result = categorize_intervals(detected, reference)
       gsd_id_detected  gs_id_reference match_type
    0               0               0         tp
    1               1               NaN       fp
    2               NaN             1         fn
    """
    detected, reference = _check_input_sanity(gsd_list_detected, gsd_list_reference)
    detected, is_multindex_detected = _sanitize_index(detected, "detected")
    reference, is_multindex_reference = _sanitize_index(reference, "reference")

    if multiindex_warning and (is_multindex_detected or is_multindex_reference):
        warnings.warn(
            "The index of `gsd_list_detected` or `gsd_list_reference` is a MultiIndex. "
            "Please be aware that the index levels will not be regarded separately for the matching process, "
            "and gait sequences might be matched across different index groups, such as recording sessions or "
            "participants.\n"
            "If this is not the intended use case for you, consider grouping your input data before calling the "
            "evaluation function.\n\n"
            "This can be done using the `create_multi_groupby` function from the `mobgap.utils.array_handling`. ",
            stacklevel=1,
        )

    if overlap_threshold <= 0.5:
        raise ValueError(
            "overlap_threshold must be greater than 0.5.Otherwise multiple matches between intervals are possible."
        )
    if overlap_threshold > 1:
        raise ValueError("overlap_threshold must be less than 1.Otherwise no matches can be returned.")

    detected_index, reference_index = _match_intervals_by_overlap(
        _df_to_integer_intervals(detected),
        _df_to_integer_intervals(reference),
        overlap_threshold,
    )

    detected_index_name = "gs_id_detected"
    reference_index_name = "gs_id_reference"

    matches_detected = pd.DataFrame(index=detected.index.copy(), columns=[reference_index_name])
    matches_detected.index.name = detected_index_name

    matches_reference = pd.DataFrame(index=reference.index.copy(), columns=[detected_index_name])
    matches_reference.index.name = reference_index_name

    ic_list_detected_idx = detected.iloc[detected_index].index
    ic_list_reference_idx = reference.iloc[reference_index].index

    matches_detected.loc[ic_list_detected_idx, reference_index_name] = ic_list_reference_idx
    matches_reference.loc[ic_list_reference_idx, detected_index_name] = ic_list_detected_idx

    matches_detected = matches_detected.reset_index()
    matches_reference = matches_reference.reset_index()

    matches = (
        pd.concat([matches_detected, matches_reference])
        .drop_duplicates()
        .sort_values([detected_index_name, reference_index_name])
        .reset_index(drop=True)
    )

    matches.index.name = "match_id"
    if matches.empty:
        # return empty dataframe with the correct column names
        matches.loc[:, "match_type"] = pd.Series()
        return matches

    matches.loc[~matches.isna().any(axis=1), "match_type"] = "tp"
    matches.loc[matches[reference_index_name].isna(), "match_type"] = "fp"
    matches.loc[matches[detected_index_name].isna(), "match_type"] = "fn"

    return matches


def _check_valid_intervals(intervals: np.ndarray) -> None:
    if len(intervals) > 0 and not np.all(intervals[:, 0] < intervals[:, 1]):
        raise ValueError("All intervals must satisfy `start < end`.")


def _compute_overlap_valid(
    d_s: np.ndarray,
    d_e: np.ndarray,
    r_s: np.ndarray,
    r_e: np.ndarray,
    overlap_threshold: float,
) -> np.ndarray:
    """Return boolean mask of candidate pairs meeting the mutual relative overlap threshold."""
    ov_start = np.maximum(d_s, r_s)
    ov_end = np.minimum(d_e, r_e)
    has_overlap = ov_end > ov_start
    # Clamp ov_end >= ov_start before subtracting so unsigned dtypes never underflow.
    overlap = (np.maximum(ov_end, ov_start) - ov_start).astype(np.float64)
    ref_len = (r_e - r_s).astype(np.float64)
    det_len = (d_e - d_s).astype(np.float64)
    threshold = float(overlap_threshold)
    return has_overlap & (overlap / ref_len >= threshold) & (overlap / det_len >= threshold)


def _match_single_candidates(
    *,
    counts: np.ndarray,
    left: np.ndarray,
    det_order: np.ndarray,
    sorted_det: np.ndarray,
    ref: np.ndarray,
    overlap_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    single_ref = np.flatnonzero(counts == 1)
    if len(single_ref) == 0:
        empty = np.empty(0, dtype=np.intp)
        return empty, empty

    det_pos = left[single_ref]
    valid = _compute_overlap_valid(
        sorted_det[det_pos, 0],
        sorted_det[det_pos, 1],
        ref[single_ref, 0],
        ref[single_ref, 1],
        overlap_threshold,
    )
    return det_order[det_pos[valid]], single_ref[valid]


def _match_multi_candidates(
    *,
    multi_ref: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    det_order: np.ndarray,
    sorted_det: np.ndarray,
    ref: np.ndarray,
    overlap_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    matched_det: list[int] = []
    matched_ref: list[int] = []
    for ref_idx in multi_ref:
        l_idx = left[ref_idx]
        r_idx = right[ref_idx]
        valid = _compute_overlap_valid(
            sorted_det[l_idx:r_idx, 0],
            sorted_det[l_idx:r_idx, 1],
            ref[ref_idx : ref_idx + 1, 0],
            ref[ref_idx : ref_idx + 1, 1],
            overlap_threshold,
        )
        if np.any(valid):
            match_pos = l_idx + int(np.argmax(valid))
            matched_det.append(int(det_order[match_pos]))
            matched_ref.append(int(ref_idx))
    return np.asarray(matched_det, dtype=np.intp), np.asarray(matched_ref, dtype=np.intp)


def _match_intervals_by_overlap(
    det: np.ndarray,
    ref: np.ndarray,
    overlap_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    det = _ensure_integer_intervals(det)
    ref = _ensure_integer_intervals(ref)
    _check_valid_intervals(det)
    if len(det) == 0 or len(ref) == 0:
        empty = np.empty(0, dtype=np.intp)
        return empty, empty

    valid_ref_idx = np.flatnonzero(ref[:, 0] < ref[:, 1])
    if len(valid_ref_idx) == 0:
        empty = np.empty(0, dtype=np.intp)
        return empty, empty

    det, valid_ref = _coerce_common_interval_dtype(det, ref[valid_ref_idx])

    det_order = np.argsort(det[:, 0], kind="mergesort")
    sorted_det = det[det_order]
    prefix_max_ends = np.maximum.accumulate(sorted_det[:, 1])

    left = np.searchsorted(prefix_max_ends, valid_ref[:, 0], side="right")
    right = np.searchsorted(sorted_det[:, 0], valid_ref[:, 1], side="left")
    counts = right - left

    matched_det, matched_ref = _match_single_candidates(
        counts=counts,
        left=left,
        det_order=det_order,
        sorted_det=sorted_det,
        ref=valid_ref,
        overlap_threshold=overlap_threshold,
    )
    multi_ref = np.flatnonzero(counts > 1)
    if len(multi_ref) == 0:
        return matched_det, valid_ref_idx[matched_ref]

    extra_det, extra_ref = _match_multi_candidates(
        multi_ref=multi_ref,
        left=left,
        right=right,
        det_order=det_order,
        sorted_det=sorted_det,
        ref=valid_ref,
        overlap_threshold=overlap_threshold,
    )
    return np.concatenate((matched_det, extra_det)), valid_ref_idx[np.concatenate((matched_ref, extra_ref))]


def get_matching_intervals(
    *, metrics_detected: pd.DataFrame, metrics_reference: pd.DataFrame, matches: pd.DataFrame
) -> pd.DataFrame:
    """
    Extract the detected and reference gait sequences that are considered as matches sequence-by-sequence.

    Additionally, the metrics of the detected and reference gait sequences are extracted and returned in a DataFrame
    for further comparison.
    When your metrics are already aggregated on a higher level, such as daily, participant-wise, or session-wise,
    refer to ~func:`~mobgap.gait_sequences.evaluation.combine_det_with_ref_without_matching` instead.

    Parameters
    ----------
    metrics_detected
       Each row corresponds to a detected gait sequence interval as output from the GSD algorithms.
       The columns contain the metrics estimated for each respective gait sequence based on these detected intervals.
       The columns present in both `metrics_detected` and `metrics_reference` are regarded for the matching,
       while the other columns are discarded.
    metrics_reference
       Each row corresponds to a reference gait sequence interval as retrieved from the reference system.
       The columns contain the metrics estimated for each respective gait sequence based on these reference intervals.
       The columns present in both `metrics_detected` and `metrics_reference` are regarded for the matching,
       while the other columns are discarded.
    matches
        A DataFrame containing the matched gait sequences
        as output by :func:`~mobgap.gait_sequences.evaluation.find_matches_with_min_overlap`.
        Must have been calculated based on the same interval data as `metrics_detected` and `metrics_reference`.
        Expected to have the columns `gs_id_detected`, `gs_id_reference`, and `match_type`.

    Returns
    -------
    matches: pd.DataFrame
        The detected gait sequences that are considered as matches assigned to the reference sequences
        they are matching with.
        As index, the unique identifier for each matched gait sequence assigned in the `matches` DataFrame is used.
        The columns are two-level MultiIndex columns, consisting of a `metrics` and an `origin` level.
        As first column level, all columns present in both `metrics_detected` and `metrics_reference` are included.
        The second column level indicates the origin of the respective value, either `detected` or `reference` for
        metrics that were estimated based on the detected or reference gait sequences, respectively.

    Examples
    --------
    >>> from mobgap.gait_sequences.evaluation import categorize_intervals
    >>> detected = pd.DataFrame(
    ...     [[0, 10, 0], [20, 30, 1]], columns=["start", "end", "id"]
    ... ).set_index("id")
    >>> reference = pd.DataFrame(
    ...     [[0, 10, 0], [21, 29, 1]], columns=["start", "end", "id"]
    ... ).set_index("id")
    >>> detected_metrics = pd.DataFrame(
    ...     [[1, 2, 0], [1, 2, 1]], columns=["metric_1", "metric_2", "id"]
    ... ).set_index("id")
    >>> reference_metrics = pd.DataFrame(
    ...     [[2, 3, 0], [2, 3, 1]], columns=["metric_1", "metric_2", "id"]
    ... ).set_index("id")
    >>> matches = categorize_intervals(
    ...     gsd_list_detected=detected, gsd_list_reference=reference
    ... )
    >>> matched_gs = get_matching_intervals(
    ...     metrics_detected=detected_metrics,
    ...     metrics_reference=reference_metrics,
    ...     matches=matches,
    ... )
        metric metric_1           metric_2
        origin detected reference detected reference
    id
    0             1         2        2         3
    1             1         2        2         3

    """
    matches = _check_gs_level_matches_sanity(matches)

    tp_matches = matches.query("match_type == 'tp'")

    detected_matches = extract_tp_matches(metrics_detected, tp_matches["gs_id_detected"])
    reference_matches = extract_tp_matches(metrics_reference, tp_matches["gs_id_reference"])

    combined_matches = combine_detected_and_reference_metrics(
        detected_matches, reference_matches, tp_matches=tp_matches
    )

    return combined_matches


def _check_gs_level_matches_sanity(matches: pd.DataFrame) -> pd.DataFrame:
    # check if input is a dataframe
    if not isinstance(matches, pd.DataFrame):
        raise TypeError("`matches` must be of type `pandas.DataFrame`.")
    # check for correct columns
    try:
        matches = matches[["gs_id_detected", "gs_id_reference", "match_type"]]
    except KeyError as e:
        raise ValueError(
            "`matches` must have columns named `gs_id_detected`, `gs_id_reference`, and `match_type`."
        ) from e
    # check if `match_type` column contains only valid values
    if not matches["match_type"].isin(["tp", "fp", "fn"]).all():
        raise ValueError("`match_type` must contain only the values 'tp', 'fp', and 'fn'.")
    return matches


__all__ = [
    "calculate_matched_gsd_performance_metrics",
    "calculate_unmatched_gsd_performance_metrics",
    "categorize_intervals",
    "categorize_intervals_per_sample",
    "get_matching_intervals",
    "gsd_final_agg",
    "gsd_per_datapoint_score",
    "gsd_score",
    "plot_categorized_intervals",
]
