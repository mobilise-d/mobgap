"""Bounded, recording-aware sampling of CNN training windows."""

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
    windows: np.ndarray
    starts: np.ndarray
    labels: np.ndarray


class _DayPool:
    """Load days on admission, draw unused windows, and replace exhausted days."""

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
        """Yield grouped draws, admitting new days when a draw exhausts the pool."""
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
    # AX6 channels can occupy separate pandas blocks. Copy directly into the final layout.
    output = np.empty((len(data), len(sensor_cols)), dtype=np.float32)
    for index, col in enumerate(sensor_cols):
        output[:, index] = data[col].to_numpy(copy=False)
    return output


def _shuffle_batch(
    windows: list[np.ndarray], labels: list[np.ndarray], rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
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
    """Use each eligible window once, with bounded day residency and source-aware batch draws."""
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
