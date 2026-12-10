"""Internal NumPy interval helpers for gait sequence algorithms and evaluation."""

import numpy as np


def _ensure_integer_intervals(intervals: np.ndarray) -> np.ndarray:
    """Validate that non-empty interval endpoints are integers (rejecting floats and booleans)."""
    if len(intervals) == 0:
        return intervals
    if np.issubdtype(intervals.dtype, np.integer):
        return intervals
    if intervals.dtype == object and all(
        isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in intervals.flat
    ):
        int64_info = np.iinfo(np.int64)
        vals = [int(v) for v in intervals.flat]
        if min(vals) >= int64_info.min and max(vals) <= int64_info.max:
            return np.array(vals, dtype=np.int64).reshape(intervals.shape)
        return np.array(vals, dtype=object).reshape(intervals.shape)
    raise TypeError("Interval `start` and `end` values must be integers.")


def _coerce_common_interval_dtype(
    intervals_a: np.ndarray,
    intervals_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Ensure two non-empty integer interval arrays share an exact integer dtype (never float64)."""
    if len(intervals_a) == 0 or len(intervals_b) == 0:
        return intervals_a, intervals_b
    if object in {intervals_a.dtype, intervals_b.dtype}:
        return intervals_a.astype(object), intervals_b.astype(object)
    if np.issubdtype(np.result_type(intervals_a.dtype, intervals_b.dtype), np.integer):
        return intervals_a, intervals_b

    int64_max = np.iinfo(np.int64).max
    a_fits = np.issubdtype(intervals_a.dtype, np.signedinteger) or int(intervals_a.max()) <= int64_max
    b_fits = np.issubdtype(intervals_b.dtype, np.signedinteger) or int(intervals_b.max()) <= int64_max
    target_dtype = np.int64 if (a_fits and b_fits) else object
    return intervals_a.astype(target_dtype), intervals_b.astype(target_dtype)


def _sweep_interval_states(
    intervals_a: np.ndarray,
    intervals_b: np.ndarray,
    *,
    merge_adjacent: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sweep two sets of integer half-open ``[start, end)`` intervals into state segments.

    Returns ``(starts, ends, states)`` where each segment ``[starts[i], ends[i])``
    satisfies ``starts[i] < ends[i]`` and ``states[i]`` is a bitmask:

    - ``0``: neither ``intervals_a`` nor ``intervals_b`` is active
    - ``1``: only ``intervals_b`` is active
    - ``2``: only ``intervals_a`` is active
    - ``3``: both ``intervals_a`` and ``intervals_b`` are active

    When ``merge_adjacent`` is True, adjacent segments with the same state are merged.
    """
    intervals_a = _ensure_integer_intervals(intervals_a)
    intervals_b = _ensure_integer_intervals(intervals_b)

    n_a = len(intervals_a)
    n_b = len(intervals_b)
    if n_a == 0 and n_b == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, np.empty(0, dtype=np.int8)

    if (n_a > 0 and not np.all(intervals_a[:, 0] < intervals_a[:, 1])) or (
        n_b > 0 and not np.all(intervals_b[:, 0] < intervals_b[:, 1])
    ):
        raise ValueError("All intervals must satisfy `start < end`.")

    intervals_a, intervals_b = _coerce_common_interval_dtype(intervals_a, intervals_b)

    point_parts = []
    delta_a_parts = []
    delta_b_parts = []
    if n_a > 0:
        point_parts.extend((intervals_a[:, 0], intervals_a[:, 1]))
        delta_a_parts.extend((np.ones(n_a, dtype=np.int64), -np.ones(n_a, dtype=np.int64)))
        delta_b_parts.append(np.zeros(2 * n_a, dtype=np.int64))
    if n_b > 0:
        point_parts.extend((intervals_b[:, 0], intervals_b[:, 1]))
        delta_a_parts.append(np.zeros(2 * n_b, dtype=np.int64))
        delta_b_parts.extend((np.ones(n_b, dtype=np.int64), -np.ones(n_b, dtype=np.int64)))

    points = np.concatenate(point_parts)
    delta_a = np.concatenate(delta_a_parts)
    delta_b = np.concatenate(delta_b_parts)

    order = np.argsort(points)
    sorted_points = points[order]
    active_a = np.cumsum(delta_a[order]) > 0
    active_b = np.cumsum(delta_b[order]) > 0

    # Each index where the coordinate changes is the last event at that coordinate,
    # so the cumulative counts hold the state for [sorted_points[i], sorted_points[i + 1]).
    change_idx = np.flatnonzero(sorted_points[:-1] != sorted_points[1:])
    seg_starts = sorted_points[change_idx]
    seg_ends = sorted_points[change_idx + 1]
    seg_states = (active_a[change_idx].astype(np.int8) << 1) | active_b[change_idx].astype(np.int8)

    if merge_adjacent and len(seg_states) > 1:
        run_starts = np.r_[0, np.flatnonzero(seg_states[1:] != seg_states[:-1]) + 1]
        run_ends = np.r_[run_starts[1:] - 1, len(seg_states) - 1]
        seg_starts = seg_starts[run_starts]
        seg_ends = seg_ends[run_ends]
        seg_states = seg_states[run_starts]

    return seg_starts, seg_ends, seg_states
