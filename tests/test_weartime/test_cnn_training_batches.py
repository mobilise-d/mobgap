"""Verify mixed CNN training across recording pool refills."""

from weakref import ref

import numpy as np
import pandas as pd
import pytest

from mobgap.consts import BF_SENSOR_COLS
from mobgap.weartime._model_config import WearTimeModelConfig

pytest.importorskip("tensorflow")

from mobgap.weartime.cnn import WtdMegaritisCNNTrainer, _training_batches
from mobgap.weartime.cnn._training_batches import _iter_mixed_batches

_CONFIG = WearTimeModelConfig(sampling_rate_hz=1, window_sec=2)
_EMPTY_REF = pd.DataFrame(columns=["start", "end", "label"])


def _const_signal(n_samples: int, value: float = 0.0) -> pd.DataFrame:
    return pd.DataFrame(np.full((n_samples, len(BF_SENSOR_COLS)), value), columns=BF_SENSOR_COLS)


def _ramp_signal(n_samples: int, offset: int) -> pd.DataFrame:
    return pd.DataFrame(
        np.broadcast_to(np.arange(n_samples)[:, None] + offset, (n_samples, len(BF_SENSOR_COLS))),
        columns=BF_SENSOR_COLS,
    )


def test_mixed_batches_refill_days_and_use_each_known_window_once() -> None:
    """Preserve eligible windows while mixing the active days."""
    recordings = [
        (
            _ramp_signal(16, day * 100),
            pd.DataFrame({"start": [0, 3], "end": [3, 5], "label": ["wear", "uncertain"]}) if day < 2 else _EMPTY_REF,
        )
        for day in range(6)
    ]
    loaded: list[int] = []

    def load(day: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        loaded.append(day)
        return recordings[day]

    batches = _iter_mixed_batches(
        load,
        sources=["human"] * 2 + ["simulated"] * 4,
        config=_CONFIG,
        training_overlap=0,
        pool_size=4,
        batch_size=6,
        rng=np.random.default_rng(42),
    )
    first_batch = next(batches)
    assert len(loaded) == 4
    batches = [first_batch, *batches]
    assert sorted(loaded) == list(range(6))
    assert all(len(labels) == 6 for _, labels in batches[:-1])
    observed = {int(window[0, 0]): int(label) for windows, labels in batches for window, label in zip(windows, labels)}
    expected = {
        day * 100 + start: int(day < 2 and start == 0)
        for day in range(6)
        for start in range(0, 16, 2)
        if day >= 2 or start not in (2, 4)
    }
    assert observed == expected
    for windows, _ in batches:
        expected_windows = np.broadcast_to(windows[:, :1, :1] + np.arange(2)[None, :, None], windows.shape)
        np.testing.assert_array_equal(windows, expected_windows)
    assert sum(len(labels) for _, labels in batches) == len(expected)
    first_batch_days = {int(window[0, 0]) // 100 for window in first_batch[0]}
    assert first_batch_days.intersection({0, 1})
    assert first_batch_days.intersection({2, 3, 4, 5})


def test_mixed_batches_explain_why_no_windows_are_available() -> None:
    """An all-uncertain training recording cannot yield any batch."""
    recordings = [(_const_signal(8), pd.DataFrame({"start": [0], "end": [8], "label": ["uncertain"]}))]

    with pytest.raises(ValueError, match="No eligible training windows at training_overlap=0"):
        next(
            _iter_mixed_batches(
                recordings.__getitem__,
                sources=["human"],
                config=_CONFIG,
                training_overlap=0,
                pool_size=4,
                batch_size=6,
                rng=np.random.default_rng(42),
            )
        )


def test_mixed_batches_release_exhausted_days_before_refilling(monkeypatch: pytest.MonkeyPatch) -> None:
    """The iterator releases an exhausted signal before loading its replacement."""
    uncertain = pd.DataFrame({"start": [0], "end": [4], "label": ["uncertain"]})
    loaded, prepared = [], []
    sensor_array = _training_batches._sensor_array

    def track_sensor_array(data, sensor_cols):
        array = sensor_array(data, sensor_cols)
        prepared.append(ref(array))
        return array

    monkeypatch.setattr(_training_batches, "_sensor_array", track_sensor_array)

    def load(day: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        assert sum(previous() is not None for previous in loaded) < 2
        assert sum(previous() is not None for previous in prepared) < 2
        signal = _const_signal(4, day)
        loaded.append(ref(signal))
        return signal, uncertain if day == 0 else _EMPTY_REF

    batches = list(
        _iter_mixed_batches(
            load,
            sources=["human"] * 5,
            config=_CONFIG,
            training_overlap=0,
            pool_size=2,
            batch_size=7,
            rng=np.random.default_rng(42),
        )
    )
    assert len(loaded) == 5
    assert [len(labels) for _, labels in batches] == [7, 1]


def test_mixed_batches_pace_epoch_one_pools_from_loaded_day_means() -> None:
    """Pools with very different recording lengths stay paced across epoch 1 without precomputed counts."""
    # 10 short recordings (2 windows each = 20 total) vs 10 long recordings (50 windows each = 500 total).
    recordings = [(_const_signal(4, 0.0), _EMPTY_REF)] * 10 + [(_const_signal(100, 1.0), _EMPTY_REF)] * 10

    batches = list(
        _iter_mixed_batches(
            recordings.__getitem__,
            sources=["short"] * 10 + ["long"] * 10,
            config=_CONFIG,
            training_overlap=0,
            pool_size=2,
            batch_size=26,
            rng=np.random.default_rng(42),
        )
    )

    assert len(batches) == 20
    short_per_batch = [int(np.count_nonzero(windows[:, 0, 0] == 0.0)) for windows, _ in batches]
    assert sum(short_per_batch) == 20
    # Per-pool running means (2 vs 50) keep the short pool spread across both halves of the epoch.
    assert sum(short_per_batch[:10]) < 16
    assert sum(short_per_batch[10:]) >= 5


def test_mixed_batches_reuse_known_counts_and_skip_empty_recordings_across_epochs() -> None:
    """Epoch 1 learns exact eligible counts; epoch 2 reuses them and skips 0-window recordings."""
    recordings = [
        (_ramp_signal(12, 0), pd.DataFrame({"start": [4], "end": [12], "label": ["uncertain"]})),  # 2 eligible
        (_ramp_signal(12, 1000), pd.DataFrame({"start": [0], "end": [12], "label": ["uncertain"]})),  # 0 eligible
        (_ramp_signal(12, 2000), _EMPTY_REF),  # 6 eligible
        (_ramp_signal(8, 3000), pd.DataFrame({"start": [0], "end": [8], "label": ["uncertain"]})),  # 0 (empty source)
        (_ramp_signal(20, 4000), _EMPTY_REF),  # 10 eligible
        (_ramp_signal(20, 5000), _EMPTY_REF),  # 10 eligible
    ]
    sources = ["human", "human", "human", "empty_source", "simulated", "simulated"]
    known_counts: dict[int, int] = {}
    loaded: list[int] = []

    def load(position: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        loaded.append(position)
        return recordings[position]

    epoch_1 = list(
        _iter_mixed_batches(
            load,
            sources=sources,
            known_counts=known_counts,
            config=_CONFIG,
            training_overlap=0,
            pool_size=3,
            batch_size=7,
            rng=np.random.default_rng(7),
        )
    )
    assert sorted(loaded) == [0, 1, 2, 3, 4, 5]
    assert known_counts == {0: 2, 1: 0, 2: 6, 3: 0, 4: 10, 5: 10}
    epoch_1_ids = sorted(int(window[0, 0]) for windows, _ in epoch_1 for window in windows)
    assert len(epoch_1_ids) == 28

    for seed in range(5):
        loaded.clear()
        epoch_2 = list(
            _iter_mixed_batches(
                load,
                sources=sources,
                known_counts=known_counts,
                config=_CONFIG,
                training_overlap=0,
                pool_size=3,
                batch_size=7,
                rng=np.random.default_rng(seed),
            )
        )
        assert sorted(loaded) == [0, 2, 4, 5]
        assert sorted(int(window[0, 0]) for windows, _ in epoch_2 for window in windows) == epoch_1_ids


def test_mixed_batches_epoch_two_uses_exact_known_counts_for_pool_pacing() -> None:
    """When one pool has skewed eligible counts, epoch 2 paces using exact known counts."""
    # "skewed": 1x100 + 9x2 = 118 eligible windows; "steady": 10x12 = 120 eligible windows (~50/50 split).
    mostly_uncertain = pd.DataFrame({"start": [4], "end": [200], "label": ["uncertain"]})
    recordings = (
        [(_const_signal(200, 0.0), _EMPTY_REF)]
        + [(_const_signal(200, 0.0), mostly_uncertain)] * 9
        + [(_const_signal(24, 1.0), _EMPTY_REF)] * 10
    )
    sources = ["skewed"] * 10 + ["steady"] * 10
    known_counts: dict[int, int] = {}

    list(
        _iter_mixed_batches(
            recordings.__getitem__,
            sources=sources,
            known_counts=known_counts,
            config=_CONFIG,
            training_overlap=0,
            pool_size=2,
            batch_size=34,
            rng=np.random.default_rng(0),
        )
    )

    for seed in range(4):
        epoch_2 = list(
            _iter_mixed_batches(
                recordings.__getitem__,
                sources=sources,
                known_counts=known_counts,
                config=_CONFIG,
                training_overlap=0,
                pool_size=2,
                batch_size=34,
                rng=np.random.default_rng(seed),
            )
        )
        skewed_per_batch = [int(np.count_nonzero(windows[:, 0, 0] == 0.0)) for windows, _ in epoch_2]
        assert sum(skewed_per_batch) == 118
        assert 10 <= skewed_per_batch[0] <= 24
        assert 24 <= sum(skewed_per_batch[:2]) <= 44


def test_trainer_mixed_tf_dataset_reuses_known_counts_across_epochs() -> None:
    """WtdMegaritisCNNTrainer shares learned counts across epochs and skips empty recordings."""
    recordings = [
        (_const_signal(8, 0.0), _EMPTY_REF),
        (_const_signal(8, 1.0), pd.DataFrame({"start": [0], "end": [8], "label": ["uncertain"]})),
        (_const_signal(8, 2.0), _EMPTY_REF),
    ]
    loaded: list[int] = []

    class _FakeTrainingData:
        dataset = recordings

        def load_recording(self, position: int) -> tuple[pd.DataFrame, pd.DataFrame]:
            loaded.append(position)
            return recordings[position]

    trainer = WtdMegaritisCNNTrainer(
        max_recordings_in_pool=2, training_batch_size=4, training_overlap=0, random_seed=42
    )
    tf_dataset = trainer._make_mixed_tf_dataset(_FakeTrainingData(), _CONFIG)

    assert sum(len(labels) for _, labels in tf_dataset) == 8
    assert sorted(loaded) == [0, 1, 2]

    loaded.clear()
    assert sum(len(labels) for _, labels in tf_dataset) == 8
    assert sorted(loaded) == [0, 2]
