"""Internal NumPy interval sweep helpers shared across gait-sequence and wear-time evaluation."""

import numpy as np


def _as_int64_intervals(intervals: np.ndarray) -> np.ndarray:
    """Convert non-empty integer intervals to a 2D ``int64`` array."""
    if len(intervals) == 0:
        return np.empty((0, 2), dtype=np.int64)
    if not np.issubdtype(intervals.dtype, np.integer):
        raise TypeError("Interval `start` and `end` values must be integers.")
    return np.asarray(intervals, dtype=np.int64)


def _sweep_interval_states(
    *interval_sets: np.ndarray,
    merge_adjacent: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sweep half-open ``[start, end)`` integer interval sets into bitmask state segments.

    Each input set ``interval_sets[i]`` controls bit ``i`` (``1 << i``) of the returned
    ``states`` array. Returns ``(starts, ends, states)`` where each segment
    ``[starts[j], ends[j])`` satisfies ``starts[j] < ends[j]``.

    When ``merge_adjacent`` is True, adjacent segments with the same bitmask state are merged.
    """
    normalized = [_as_int64_intervals(intervals) for intervals in interval_sets]
    lengths = [len(arr) for arr in normalized]
    total = sum(lengths)
    if total == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, np.empty(0, dtype=np.int64)

    for arr in normalized:
        if len(arr) > 0 and not np.all(arr[:, 0] < arr[:, 1]):
            raise ValueError("All intervals must satisfy `start < end`.")

    points = np.concatenate([coord for arr in normalized if len(arr) for coord in (arr[:, 0], arr[:, 1])])
    order = np.argsort(points)
    sorted_points = points[order]
    change_idx = np.flatnonzero(sorted_points[:-1] != sorted_points[1:])

    seg_starts = sorted_points[change_idx]
    seg_ends = sorted_points[change_idx + 1]
    seg_states = np.zeros(len(change_idx), dtype=np.int64)

    offset = 0
    for bit, n in enumerate(lengths):
        if n == 0:
            continue
        delta = np.zeros(2 * total, dtype=np.int64)
        delta[offset : offset + n] = 1
        delta[offset + n : offset + 2 * n] = -1
        active = np.cumsum(delta[order]) > 0
        seg_states |= active[change_idx].astype(np.int64) << bit
        offset += 2 * n

    if merge_adjacent and len(seg_states) > 1:
        run_starts = np.r_[0, np.flatnonzero(seg_states[1:] != seg_states[:-1]) + 1]
        run_ends = np.r_[run_starts[1:] - 1, len(seg_states) - 1]
        seg_starts = seg_starts[run_starts]
        seg_ends = seg_ends[run_ends]
        seg_states = seg_states[run_starts]

    return seg_starts, seg_ends, seg_states
