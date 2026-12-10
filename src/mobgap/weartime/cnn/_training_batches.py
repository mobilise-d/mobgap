"""Bounded-memory, source-balanced batch sampling for CNN wear-time training.

Wear-time training datasets can span hundreds of multi-hour recordings that are
too large to hold in RAM at once, while iterating recordings strictly one by one
produces strongly correlated batches (for example, entire batches of wear from
one human day followed by entire batches of simulated non-wear).

This module bridges both constraints with a rotating pool of active recordings:

1. :func:`_make_day_pools` groups recordings by source label (such as
   ``"human_movement"`` and ``"simulated_movements"``), shuffles each source's
   queue for the epoch, and divides ``pool_size`` residency slots across sources
   with at least one slot per source.
2. Each :class:`_DayPool` lazily loads only up to its assigned slot ``capacity``
   into memory as :class:`_ActiveDay` entries. Each active day stores a single
   ``float32`` sensor array wrapped in a zero-copy sliding-window view together
   with its pre-shuffled eligible window start indices and labels.
3. For every output batch, :func:`_iter_mixed_batches` allocates the requested
   ``batch_size`` across pools using a multinomial draw proportional to each
   pool's :attr:`_DayPool.estimated_remaining` windows so all sources finish at
   roughly the same point in the epoch.
4. Inside each pool, :meth:`_DayPool.draw` splits its draw across active days
   via a multivariate hypergeometric draw (sampling without replacement
   proportional to remaining windows per day), releasing exhausted days before
   loading their replacements.
5. :func:`_shuffle_batch` scatters the gathered per-day window slices directly
   into one preallocated shuffled batch array without creating a second
   full-batch copy.

Every eligible window (excluding windows intersecting ``uncertain`` reference
regions) is visited exactly once per epoch, while peak memory stays bounded by
``pool_size`` active recordings plus one batch.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from mobgap.utils.array_handling import sliding_window_view
from mobgap.weartime.utils.ml_feature_extraction import known_window_mask, labels_from_interval_centers

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    import pandas as pd

    from mobgap.weartime._model_config import WearTimeModelConfig
    from mobgap.weartime.base import TrainingRecording


@dataclass
class _ActiveDay:
    """In-memory sampling state for one currently admitted recording.

    Attributes
    ----------
    windows
        Zero-copy 1-sample-step sliding-window view of shape
        ``(n_samples - window_size + 1, window_size, n_channels)`` backed by a
        single contiguous ``float32`` sensor array. Indexed directly by
        ``starts`` (sample offsets, not stride indices).
    starts
        Remaining unused eligible window start sample indices for this epoch,
        already shuffled in random draw order.
    labels
        Binary wear labels aligned one-to-one with ``starts``.
    """

    windows: np.ndarray
    starts: np.ndarray
    labels: np.ndarray


class _DayPool:
    """Bounded residency pool for recordings belonging to a single source.

    At most ``capacity`` recordings are held in memory at once. Exhausted
    recordings are deleted from :attr:`_active` before their replacements are
    loaded so peak memory stays bounded by ``capacity``.

    Parameters
    ----------
    pending
        Shuffled queue of recording positions waiting to be loaded in this epoch.
    load_day
        Callback that loads a recording position into an :class:`_ActiveDay`, or
        returns ``None`` when the recording has no eligible windows.
    known_counts
        Shared ``position -> eligible_window_count`` cache populated as
        recordings are loaded. Entries learned in epoch 1 provide exact counts
        on epochs 2+ and let :meth:`_refill` skip 0-window recordings without
        reloading them.
    capacity
        Maximum number of recordings kept resident simultaneously in this pool.

    Examples
    --------
    Suppose a pool has ``pending = deque([0, 1, 2])`` and ``capacity = 2``:

    - On construction, :meth:`_refill` loads positions ``0`` and ``1`` into
      ``_active`` and leaves ``2`` pending.
    - Calling ``draw(count=5, rng=rng)`` splits 5 windows across days ``0`` and
      ``1`` without replacement. If day ``0`` runs out, it is deleted from
      ``_active`` before position ``2`` is admitted on the next refill.
    """

    def __init__(
        self,
        pending: deque[int],
        load_day: Callable[[int], _ActiveDay | None],
        known_counts: dict[int, int],
        capacity: int,
    ) -> None:
        self._pending = pending
        self._load_day = load_day
        self._known_counts = known_counts
        self._capacity = capacity
        self._active: dict[int, _ActiveDay] = {}
        self._loaded_days = 0
        self._loaded_windows = 0
        self._refill()

    @property
    def estimated_remaining(self) -> float:
        """Estimate total undrawn eligible windows left in this pool.

        Combines three pieces:

        1. Exact remaining window counts of all currently active recordings.
        2. Exact counts from ``known_counts`` for pending recordings already
           seen in an earlier epoch.
        3. For unseen pending recordings (epoch 1), the running mean eligible
           window count of non-empty recordings loaded by this pool so far
           (``_loaded_windows / _loaded_days``).

        Because :meth:`_refill` runs in ``__init__`` with ``capacity >= 1``, any
        pool that still has unseen pending recordings has already loaded at
        least one non-empty recording, so ``_loaded_days >= 1``.

        Examples
        --------
        If a pool has 1 active day with 40 windows left (having loaded 2 days
        averaging 100 windows each), 1 known pending day with 80 windows, and
        3 unseen pending days, ``estimated_remaining`` is
        ``40 + 80 + 3 * 100 = 420.0``.
        """
        remaining = float(sum(len(day.starts) for day in self._active.values()))
        unknown = 0
        for position in self._pending:
            count = self._known_counts.get(position)
            if count is None:
                unknown += 1
            else:
                remaining += count
        if unknown:
            remaining += unknown * (self._loaded_windows / self._loaded_days)
        return remaining

    def _refill(self) -> None:
        """Admit pending recordings until reaching ``capacity`` or draining ``_pending``.

        Pending recordings already known from an earlier epoch to have zero
        eligible windows are skipped without calling ``_load_day``.
        """
        while self._pending and len(self._active) < self._capacity:
            position = self._pending.popleft()
            if self._known_counts.get(position) == 0:
                continue
            day = self._load_day(position)
            if day is not None:
                self._active[position] = day
                self._loaded_days += 1
                self._loaded_windows += len(day.starts)
            del day

    def draw(self, count: int, rng: np.random.Generator) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Draw up to ``count`` unused windows from this pool without replacement.

        Parameters
        ----------
        count
            Number of windows requested from this pool.
        rng
            Random number generator used for the multivariate hypergeometric
            split across currently active days.

        Yields
        ------
        tuple[np.ndarray, np.ndarray, np.ndarray]
            ``(day_windows, starts, labels)`` triples, one per active day that
            contributed at least one window. ``day_windows[starts]`` yields the
            actual window tensor for that day.

        Notes
        -----
        When ``count`` exceeds the total windows currently active, the loop
        drains the active days, deletes them (freeing their sensor arrays),
        calls :meth:`_refill` to admit replacement recordings, and continues
        until ``count`` windows are yielded or the pool is completely empty.
        """
        while count:
            self._refill()
            if not self._active:
                return
            sizes = [len(day.starts) for day in self._active.values()]
            draws = rng.multivariate_hypergeometric(sizes, min(count, sum(sizes)))
            for (position, day), take in zip(tuple(self._active.items()), draws):
                if take == 0:
                    continue
                count -= int(take)
                starts, labels = day.starts[:take], day.labels[:take]
                day.starts, day.labels = day.starts[take:], day.labels[take:]
                if not len(day.starts):
                    del self._active[position]
                yield day.windows, starts, labels
            del day


def _make_day_pools(
    load_day: Callable[[int], _ActiveDay | None],
    sources: Sequence[str],
    known_counts: dict[int, int],
    pool_size: int,
    rng: np.random.Generator,
) -> list[_DayPool]:
    """Partition recordings by source and allocate ``pool_size`` residency slots.

    Each distinct source receives at least one slot so rare recording types
    (such as simulated non-wear days) remain represented throughout the epoch.
    Any remaining slots up to ``min(pool_size, len(sources))`` are assigned
    greedily to the source with the highest ``len(queue) / slots`` ratio.

    Parameters
    ----------
    load_day
        Callback loading one recording index into an :class:`_ActiveDay`.
    sources
        Source label per recording position (e.g. ``"human_movement"`` or
        ``"simulated_movements"``).
    known_counts
        Shared per-position eligible window count cache passed to each pool.
    pool_size
        Total maximum number of simultaneously resident recordings across all
        pools. Must be at least the number of distinct sources.
    rng
        Random number generator used to shuffle recording admission order.

    Returns
    -------
    list[_DayPool]
        Initialized pools (each already refilled up to its slot allocation).

    Raises
    ------
    ValueError
        If ``pool_size`` is smaller than the number of distinct sources.

    Examples
    --------
    With 60 ``"human_movement"`` recordings, 5 ``"simulated_movements"``
    recordings, and ``pool_size = 16``, slot allocation gives 15 slots to
    ``"human_movement"`` and 1 slot to ``"simulated_movements"`` (keeping at
    most 16 recordings resident at once while ensuring simulated non-wear is
    always available).
    """
    queues: dict[str, deque[int]] = {}
    for position in rng.permutation(len(sources)):
        queues.setdefault(sources[position], deque()).append(int(position))

    if pool_size < len(queues):
        raise ValueError("The training day pool needs at least one slot per recording type.")
    slots = dict.fromkeys(queues, 1)
    for _ in range(len(queues), min(pool_size, len(sources))):
        source = max(queues, key=lambda source: len(queues[source]) / slots[source])
        slots[source] += 1
    return [_DayPool(queue, load_day, known_counts, slots[source]) for source, queue in queues.items()]


def _sensor_array(data: pd.DataFrame, sensor_cols: Sequence[str]) -> np.ndarray:
    """Copy selected sensor columns into one C-contiguous ``float32`` array.

    Parameters
    ----------
    data
        Recording DataFrame containing ``sensor_cols``.
    sensor_cols
        Ordered channel column names to extract.

    Returns
    -------
    np.ndarray
        Contiguous array of shape ``(len(data), len(sensor_cols))`` with dtype
        ``float32``.

    Notes
    -----
    AX6 recordings often store channels across separate pandas blocks. Calling
    ``data[sensor_cols].to_numpy(dtype=np.float32)`` can allocate an
    intermediate stacked ``float64`` copy before casting. Preallocating the
    final ``float32`` array and assigning column-by-column avoids that extra
    full-recording allocation.
    """
    # AX6 channels can occupy separate pandas blocks. Copy directly into the final layout.
    output = np.empty((len(data), len(sensor_cols)), dtype=np.float32)
    for index, col in enumerate(sensor_cols):
        output[:, index] = data[col].to_numpy(copy=False)
    return output


def _shuffle_batch(
    windows: list[np.ndarray], labels: list[np.ndarray], rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Combine and randomly shuffle per-day window chunks in a single allocation.

    Parameters
    ----------
    windows
        Non-empty list of per-day window arrays, each of shape
        ``(n_i, window_size, n_channels)``.
    labels
        Corresponding 1-D label arrays, each of length ``n_i``.
    rng
        Random number generator producing the within-batch permutation.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(shuffled_windows, shuffled_labels)`` with ``shuffled_windows`` of
        dtype ``float32`` and aligned ``shuffled_labels``.

    Notes
    -----
    Instead of concatenating all chunks and then indexing by ``order`` (which
    temporarily holds two full-size batch arrays), this computes the inverse
    permutation ``destinations = np.argsort(order)`` and writes each chunk
    directly into its final shuffled positions in ``output``.

    Examples
    --------
    If two chunks of lengths 2 and 1 have concatenated items ``[A, B, C]`` and
    ``order = [2, 0, 1]`` (meaning ``output`` should be ``[C, A, B]``), then
    ``destinations = [1, 2, 0]``. Chunk 1 ``[A, B]`` is scattered to indices
    ``[1, 2]`` and chunk 2 ``[C]`` is written to index ``[0]``, yielding
    ``output == [C, A, B]`` matching ``targets[order]``.
    """
    targets = np.concatenate(labels)
    order = rng.permutation(len(targets))
    destinations = np.argsort(order)
    output = np.empty((len(targets), *windows[0].shape[1:]), dtype=np.float32)
    offset = 0
    for chunk in windows:
        end = offset + len(chunk)
        output[destinations[offset:end]] = chunk
        offset = end
    return output, targets[order]


def _iter_mixed_batches(
    load_recording: Callable[[int], TrainingRecording],
    *,
    sources: Sequence[str],
    config: WearTimeModelConfig,
    training_overlap: float,
    pool_size: int,
    batch_size: int,
    rng: np.random.Generator,
    known_counts: dict[int, int] | None = None,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield one epoch of shuffled, source-mixed training batches with bounded RAM.

    Each eligible window across all recordings is yielded exactly once. Windows
    that overlap any ``uncertain`` reference interval are excluded; remaining
    windows are labeled by whether their center sample falls inside a ``wear``
    interval.

    Parameters
    ----------
    load_recording
        Loader mapping a recording index ``0 .. len(sources) - 1`` to
        ``(signal_df, reference_weartime_df)``.
    sources
        Source type label per recording (for example, ``"human_movement"`` or
        ``"simulated_movements"`` for SUSTAIN, or a single constant label for
        homogeneous datasets).
    config
        Model input configuration supplying ``sampling_rate_hz``, ``window_sec``
        and ``sensor_cols``.
    training_overlap
        Fractional overlap in ``[0, 1)`` between consecutive training windows.
    pool_size
        Maximum number of recordings kept resident simultaneously across all
        source pools.
    batch_size
        Target number of windows per yielded batch (the final batch may be
        smaller).
    rng
        Random number generator controlling recording order, per-day window
        order, cross-pool draws, and within-batch shuffling.
    known_counts
        Optional mutable ``position -> eligible_window_count`` dictionary shared
        across epochs. Updated in place whenever a recording is loaded so later
        epochs use exact pool weights and skip 0-window recordings without
        reloading them.

    Yields
    ------
    tuple[np.ndarray, np.ndarray]
        ``(windows, labels)`` where ``windows`` has shape
        ``(n, window_size, n_channels)`` (``float32``) and ``labels`` has shape
        ``(n,)`` (``int32``).

    Raises
    ------
    ValueError
        If no recording contains any eligible training windows at the configured
        ``training_overlap``, or if ``pool_size`` is smaller than the number of
        distinct sources.

    Examples
    --------
    Reuse ``known_counts`` across epochs in a training loop:

    >>> known_counts: dict[int, int] = {}
    >>> for epoch in range(2):
    ...     for x_batch, y_batch in _iter_mixed_batches(
    ...         load_recording,
    ...         sources=["human"] * 4 + ["simulated"] * 2,
    ...         config=config,
    ...         training_overlap=0.0,
    ...         pool_size=3,
    ...         batch_size=64,
    ...         rng=np.random.default_rng(epoch),
    ...         known_counts=known_counts,
    ...     ):
    ...         ...  # doctest: +SKIP
    """
    window_size, stride = config.window_parameters(training_overlap)
    if known_counts is None:
        known_counts = {}

    def load_day(position: int) -> _ActiveDay | None:
        signal, reference = load_recording(position)
        starts = np.arange(0, len(signal) - window_size + 1, stride)
        starts = starts[known_window_mask(starts, starts + window_size, reference)]
        known_counts[position] = len(starts)
        rng.shuffle(starts)
        if not len(starts):
            return None
        labels = labels_from_interval_centers(starts + window_size // 2, reference)
        windows = sliding_window_view(_sensor_array(signal, config.sensor_cols), window_size, window_size - 1)
        return _ActiveDay(windows, starts, labels)

    pools = _make_day_pools(load_day, sources, known_counts, pool_size, rng)
    remaining = np.array([pool.estimated_remaining for pool in pools], dtype=float)
    if not remaining.any():
        raise ValueError(f"No eligible training windows at training_overlap={training_overlap}.")
    while remaining.any():
        windows = []
        labels = []
        filled = 0
        while filled < batch_size and remaining.any():
            draws = rng.multinomial(batch_size - filled, remaining / remaining.sum())
            for pool, count in zip(pools, draws):
                for day_windows, starts, target in pool.draw(int(count), rng):
                    windows.append(day_windows[starts])
                    del day_windows
                    labels.append(target)
                    filled += len(starts)
            remaining = np.array([pool.estimated_remaining for pool in pools], dtype=float)
        if filled:
            batch = _shuffle_batch(windows, labels, rng)
            del windows, labels
            yield batch
            del batch
