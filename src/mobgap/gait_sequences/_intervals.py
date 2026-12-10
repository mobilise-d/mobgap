"""Internal NumPy interval helpers for gait sequence algorithms and evaluation."""

import numpy as np


def _as_int64_intervals(intervals: np.ndarray) -> np.ndarray:
    """Convert non-empty integer intervals to a 2D ``int64`` array."""
    if len(intervals) == 0:
        return np.empty((0, 2), dtype=np.int64)
    if not np.issubdtype(intervals.dtype, np.integer):
        raise TypeError("Interval `start` and `end` values must be integers.")
    return np.asarray(intervals, dtype=np.int64)


def _sweep_interval_states(
    intervals_a: np.ndarray,
    intervals_b: np.ndarray,
    *,
    merge_adjacent: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sweep two sets of half-open ``[start, end)`` integer intervals into state segments.

    Returns ``(starts, ends, states)`` where each segment ``[starts[i], ends[i])``
    satisfies ``starts[i] < ends[i]`` and ``states[i]`` is a bitmask:

    - ``0``: neither ``intervals_a`` nor ``intervals_b`` is active
    - ``1``: only ``intervals_b`` is active
    - ``2``: only ``intervals_a`` is active
    - ``3``: both ``intervals_a`` and ``intervals_b`` are active

    When ``merge_adjacent`` is True, adjacent segments with the same state are merged.
    """
    a = _as_int64_intervals(intervals_a)
    b = _as_int64_intervals(intervals_b)
    n_a, n_b = len(a), len(b)
    if n_a == 0 and n_b == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, np.empty(0, dtype=np.int8)

    if (n_a > 0 and not np.all(a[:, 0] < a[:, 1])) or (n_b > 0 and not np.all(b[:, 0] < b[:, 1])):
        raise ValueError("All intervals must satisfy `start < end`.")

    points = np.concatenate((a[:, 0], a[:, 1], b[:, 0], b[:, 1]))
    delta_a = np.concatenate(
        (np.ones(n_a, dtype=np.int64), -np.ones(n_a, dtype=np.int64), np.zeros(2 * n_b, dtype=np.int64))
    )
    delta_b = np.concatenate(
        (np.zeros(2 * n_a, dtype=np.int64), np.ones(n_b, dtype=np.int64), -np.ones(n_b, dtype=np.int64))
    )

    order = np.argsort(points)
    sorted_points = points[order]
    active_a = np.cumsum(delta_a[order]) > 0
    active_b = np.cumsum(delta_b[order]) > 0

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
