"""Helper functions to perform interpolation and resampling tasks."""

import numpy as np
import pandas as pd
from pandas.core.dtypes.common import is_float_dtype

from mobgap.data_transform import HampelFilter
from mobgap.data_transform.base import BaseFilter
from mobgap.utils.intervals import interval_mean
from mobgap.utils.per_second import SEC_BOUND_COLS, SEC_ID_INDEX_NAME, validate_sec_bounds


def robust_step_para_to_sec(
    ics: np.ndarray,
    step_para: np.ndarray,
    sec_start_ends: np.ndarray,
    max_interpolation_gap_s: float,
    smoothing_filter: BaseFilter = HampelFilter(2, 3.0),
) -> np.ndarray:
    """Interpolate a per-step parameter to a per-second parameter.

    This will first smooth the per-step parameter and then average it per second using closed intervals
    ``[start, end]``.
    The per-second parameters are then "gap-filled" by linear interpolation.
    The final per-second parameter is then smoothed again.

    Parameters
    ----------
    ics
        The sorted initial contacts marking the start of each step, in the same coordinate unit as
        ``sec_start_ends`` (typically integer sample indices).
    step_para
        The per-step parameter.
        Must have the same length as ``ics``.
        For the averaging, we assume that the position ``step_para`` is measured at is the start of the step.
    sec_start_ends
        2D array of shape ``(n_seconds, 2)`` containing the ``[start, end]`` boundaries of each second in the same
        coordinate unit as ``ics`` (for example ``sec_grid[["sec_start_samples", "sec_end_samples"]].to_numpy()`` from
        :func:`~mobgap.utils.per_second.create_sec_grid`).
    max_interpolation_gap_s
        The maximum gap in seconds that is interpolated.
        If the gap is larger than this value, the second is filled with NaNs.
        We don't fill "gaps" at the start and end of the recording, as we assume that gait sequences are cut anyway
        to start and end with a valid initial contact.
    smoothing_filter
        The filter used to smooth the per-step parameter.
        The filter is applied twice, once to the raw step parameter and a second time on the per-second values.
        We recommend to use a Hampel filter for this.

    Returns
    -------
    The per-second parameter.

    See Also
    --------
    interval_mean
        The method used to average the per-step parameter into each second interval.

    """
    if len(ics) != len(step_para):
        raise ValueError("The number of initial contacts and step parameters must be equal.")

    sec_bounds = np.asarray(sec_start_ends, dtype=np.float64)
    if sec_bounds.ndim != 2 or sec_bounds.shape[1] != 2:
        raise ValueError(
            f"`sec_start_ends` must be a 2D array with shape (n_seconds, 2), got shape {sec_bounds.shape}."
        )
    if len(sec_bounds) == 0:
        return np.empty(0, dtype=np.float64)
    if not np.all(np.isfinite(sec_bounds)):
        raise ValueError("`sec_start_ends` must contain only finite values.")
    if np.any(sec_bounds[:, 1] <= sec_bounds[:, 0]):
        raise ValueError("All intervals in `sec_start_ends` must satisfy `end > start`.")

    if len(ics) == 0:
        return np.full(len(sec_bounds), np.nan)

    # 1. Smoothing
    step_time_smooth = smoothing_filter.reset().filter(step_para).transformed_data_
    # Average step parameter per second
    step_time_per_sec = interval_mean(ics, step_time_smooth, sec_bounds)
    # 2. Smoothing
    step_time_per_sec_smooth = pd.Series(smoothing_filter.reset().filter(step_time_per_sec).transformed_data_)
    # Interpolate missing values (only inside the recording and only if the gap is smaller than the specified maximum)
    # This is not directly supported by Pandas (as the pandas ``limit`` parameter will interpolate the edges of larger
    # gaps, but can not skip larger gaps) entirely.
    # Instead, we need to segment the regions ourselves and use this as mask for the interpolation.
    missing = step_time_per_sec_smooth.isna().to_numpy()
    boundaries = np.flatnonzero(np.r_[True, missing[1:] != missing[:-1], True])
    run_lengths = np.diff(boundaries)
    # Only missing runs receive a length; long runs of valid values must stay unmasked.
    n_nan_mask = np.where(missing, np.repeat(run_lengths, run_lengths), np.nan)
    step_time_per_sec_smooth = (
        pd.Series(step_time_per_sec_smooth)
        .interpolate(method="linear", limit_area="inside")
        .mask(n_nan_mask > max_interpolation_gap_s)
    )
    return step_time_per_sec_smooth.to_numpy()


def _validate_single_sequence_index(sec_paras: pd.DataFrame) -> None:
    if not isinstance(sec_paras.index, pd.MultiIndex) or sec_paras.index.nlevels <= 1:
        return
    outer_levels = [i for i, name in enumerate(sec_paras.index.names) if name != SEC_ID_INDEX_NAME]
    if not outer_levels:
        return
    outer_index = sec_paras.index.droplevel([i for i in range(sec_paras.index.nlevels) if i not in outer_levels])
    if len(outer_index.unique()) > 1:
        outer_names = [sec_paras.index.names[i] for i in outer_levels]
        raise ValueError(
            f"`sec_paras` contains multiple groups across outer index level(s) {outer_names}. "
            "Group `region_list` and `sec_paras` per sequence (for example with `create_multi_groupby`) "
            "before calling `naive_sec_paras_to_regions`."
        )


def _validate_regions(region_list: pd.DataFrame, *, min_edge: float, max_edge: float) -> tuple[np.ndarray, np.ndarray]:
    missing_cols = [col for col in ("start", "end") if col not in region_list.columns]
    if missing_cols:
        raise ValueError(f"`region_list` is missing required columns: {missing_cols}.")
    try:
        r_start = region_list["start"].to_numpy(dtype=np.float64, na_value=np.nan)
        r_end = region_list["end"].to_numpy(dtype=np.float64, na_value=np.nan)
    except (TypeError, ValueError) as exc:
        raise ValueError("`region_list` columns 'start' and 'end' must contain finite numeric coordinates.") from exc
    if not (np.all(np.isfinite(r_start)) and np.all(np.isfinite(r_end))):
        raise ValueError("`region_list` columns 'start' and 'end' must contain only finite values.")
    if np.any(r_end < r_start):
        raise ValueError("All regions in `region_list` must satisfy `end >= start`.")
    positive = r_end > r_start
    if np.any(positive):
        below = r_start[positive] < min_edge
        if np.any(below):
            bad_val = r_start[positive][below][0]
            raise ValueError(f"Region start ({bad_val}) is below the per-second coverage minimum ({min_edge}).")
        above = r_end[positive] > max_edge
        if np.any(above):
            bad_val = r_end[positive][above][0]
            raise ValueError(f"Region end ({bad_val}) is above the per-second coverage maximum ({max_edge}).")
    return r_start, r_end


def _overlap_weighted_region_means(
    edges: np.ndarray,
    sec_values: np.ndarray,
    r_start: np.ndarray,
    r_end: np.ndarray,
) -> np.ndarray:
    n_regions = len(r_start)
    n_cols = sec_values.shape[1]
    result = np.full((n_regions, n_cols), np.nan, dtype=np.float64)
    if n_cols == 0:
        return result

    positive = r_end > r_start
    if not np.any(positive):
        return result

    a = r_start[positive]
    b = r_end[positive]
    # Because edges are strictly increasing and edges[0] <= a < b <= edges[-1],
    # lo is the first bin with edges[lo + 1] > a and hi is the exclusive last bin with edges[hi - 1] < b.
    lo = np.searchsorted(edges[1:], a, side="right")
    hi = np.searchsorted(edges[:-1], b, side="left")

    is_nan = np.isnan(sec_values)
    safe_vals = np.where(is_nan, 0.0, sec_values)
    widths = np.diff(edges)
    nan_prefix = np.vstack([np.zeros((1, n_cols), dtype=np.int64), np.cumsum(is_nan, axis=0)])
    area_prefix = np.vstack([np.zeros((1, n_cols), dtype=np.float64), np.cumsum(safe_vals * widths[:, None], axis=0)])

    out = np.empty((len(a), n_cols), dtype=np.float64)
    single_bin = (hi - lo) == 1
    if np.any(single_bin):
        out[single_bin] = sec_values[lo[single_bin]]

    multi_bin = ~single_bin
    if np.any(multi_bin):
        m_lo = lo[multi_bin]
        m_hi = hi[multi_bin]
        m_a = a[multi_bin]
        m_b = b[multi_bin]
        left_w = edges[m_lo + 1] - m_a
        right_w = m_b - edges[m_hi - 1]
        interior = area_prefix[m_hi - 1] - area_prefix[m_lo + 1]
        total = left_w[:, None] * safe_vals[m_lo] + interior + right_w[:, None] * safe_vals[m_hi - 1]
        means = total / (m_b - m_a)[:, None]
        has_missing = (nan_prefix[m_hi] - nan_prefix[m_lo]) > 0
        means[has_missing] = np.nan
        out[multi_bin] = means

    result[positive] = out
    return result


def naive_sec_paras_to_regions(region_list: pd.DataFrame, sec_paras: pd.DataFrame) -> pd.DataFrame:
    """Map per-second parameters to regions using exact sample-coordinate overlap weighting.

    Each row of ``sec_paras`` is treated as constant across its half-open interval
    ``[sec_start_samples, sec_end_samples)``. For each region ``[start, end)`` in ``region_list``,
    this calculates the overlap-weighted mean of every parameter column in ``sec_paras``.
    A region with positive overlap with a ``NaN`` interval receives ``NaN`` for that parameter, while
    non-overlapping regions and exact boundary touches remain unaffected.

    Parameters
    ----------
    region_list
        The list of regions.
        Must contain ``start`` and ``end`` columns in the same sample coordinate system as ``sec_paras``
        with ``end >= start``. Regions with ``start == end`` receive ``NaN`` for all parameters.
    sec_paras
        Per-second parameter table for a single contiguous gait sequence or walking bout.
        Must contain ``sec_start_samples`` and ``sec_end_samples`` columns describing contiguous,
        strictly increasing half-open intervals, along with float parameter columns.
        Parameter columns may contain ``NaN``, but must not contain infinite values.
        Pass grouped sequences (for example via :func:`~mobgap.utils.df_operations.create_multi_groupby`)
        when mapping multiple gait sequences or walking bouts.

    Returns
    -------
    region_list_with_paras
        ``region_list`` with all parameter columns from ``sec_paras`` (excluding ``sec_start_samples``
        and ``sec_end_samples``) appended.

    """
    value_cols = [col for col in sec_paras.columns if col not in SEC_BOUND_COLS]

    if region_list.empty:
        empty_paras = pd.DataFrame(
            {
                col: pd.Series(
                    index=region_list.index,
                    dtype=sec_paras[col].dtype if is_float_dtype(sec_paras[col].dtype) else np.float64,
                )
                for col in value_cols
            },
            index=region_list.index,
        )
        return pd.concat([region_list, empty_paras], axis=1)

    if sec_paras.empty:
        empty_paras = pd.DataFrame(
            {
                col: pd.Series(
                    np.nan,
                    index=region_list.index,
                    dtype=sec_paras[col].dtype if is_float_dtype(sec_paras[col].dtype) else np.float64,
                )
                for col in value_cols
            },
            index=region_list.index,
        )
        return pd.concat([region_list, empty_paras], axis=1)

    _validate_single_sequence_index(sec_paras)
    sec_starts, sec_ends = validate_sec_bounds(sec_paras, require_sec_id=False)

    if len(sec_starts) > 1 and not np.allclose(sec_starts[1:], sec_ends[:-1], rtol=0.0, atol=1e-9):
        raise ValueError(
            "`sec_paras` intervals must be sorted and contiguous (`sec_start_samples[i + 1] == sec_end_samples[i]`). "
            "Group separate gait sequences or walking bouts before calling `naive_sec_paras_to_regions`."
        )

    if non_float_dtypes := [k for k, v in sec_paras[value_cols].dtypes.items() if not is_float_dtype(v)]:
        raise ValueError(
            f"The following columns of sec_paras are not of float dtype: {non_float_dtypes}. "
            "Cast to float dtype before interpolation."
        )

    edges = np.concatenate([sec_starts[:1], sec_ends])
    r_start, r_end = _validate_regions(region_list, min_edge=float(edges[0]), max_edge=float(edges[-1]))

    sec_values = sec_paras[value_cols].to_numpy(dtype=np.float64, na_value=np.nan)
    if np.any(np.isinf(sec_values)):
        inf_cols = [col for col, has_inf in zip(value_cols, np.any(np.isinf(sec_values), axis=0)) if has_inf]
        raise ValueError(
            f"The following columns of `sec_paras` contain infinite values: {inf_cols}. "
            "Replace or remove infinite values before mapping per-second parameters to regions."
        )
    mean_per_region = _overlap_weighted_region_means(edges, sec_values, r_start, r_end)

    mean_df = pd.DataFrame(mean_per_region, columns=value_cols, index=region_list.index).astype(
        sec_paras[value_cols].dtypes
    )
    return pd.concat([region_list, mean_df], axis=1)
