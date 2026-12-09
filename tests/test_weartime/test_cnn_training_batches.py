"""Verify mixed CNN training across recording pool refills."""

from weakref import ref

import numpy as np
import pandas as pd
import pytest

from mobgap.consts import BF_SENSOR_COLS
from mobgap.weartime._model_config import WearTimeModelConfig

pytest.importorskip("tensorflow")

from mobgap.weartime.cnn import _training_batches
from mobgap.weartime.cnn._training_batches import _iter_mixed_batches


def test_mixed_batches_refill_days_and_use_each_known_window_once() -> None:
    """Preserve eligible windows while mixing the active days."""
    config = WearTimeModelConfig(sampling_rate_hz=1, window_sec=2)
    recordings = []
    for day in range(6):
        data = pd.DataFrame(
            np.broadcast_to(np.arange(16)[:, None] + day * 100, (16, len(BF_SENSOR_COLS))),
            columns=BF_SENSOR_COLS,
        )
        reference = pd.DataFrame({"start": [0, 3], "end": [3, 5], "label": ["wear", "uncertain"]})
        if day >= 2:
            reference = reference.iloc[0:0]
        recordings.append((data, reference))

    loaded = []

    def load(day: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        loaded.append(day)
        return recordings[day]

    batches = _iter_mixed_batches(
        load,
        sources=["human"] * 2 + ["simulated"] * 4,
        estimated_counts=[8] * 6,
        config=config,
        training_overlap=0,
        pool_size=4,
        batch_size=6,
        window_batch_size=2,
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


def test_mixed_batches_reject_invalid_window_extraction_size() -> None:
    """Reject an invalid limit before trying to decode a recording."""
    config = WearTimeModelConfig(sampling_rate_hz=1, window_sec=2)

    def unexpected_load(day: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        pytest.fail(f"Loaded day {day} with invalid configuration")

    with pytest.raises(ValueError, match="window_batch_size"):
        next(
            _iter_mixed_batches(
                unexpected_load,
                sources=["human"],
                estimated_counts=[8],
                config=config,
                training_overlap=0,
                pool_size=4,
                batch_size=6,
                window_batch_size=-1,
                rng=np.random.default_rng(42),
            )
        )


def test_mixed_batches_explain_why_no_windows_are_available() -> None:
    """An all-uncertain training recording cannot yield any batch."""
    config = WearTimeModelConfig(sampling_rate_hz=1, window_sec=2)
    signal = pd.DataFrame(np.zeros((8, len(BF_SENSOR_COLS))), columns=BF_SENSOR_COLS)
    reference = pd.DataFrame({"start": [0], "end": [8], "label": ["uncertain"]})
    recordings = [(signal, reference)]

    with pytest.raises(ValueError, match="No eligible training windows at training_overlap=0"):
        next(
            _iter_mixed_batches(
                recordings.__getitem__,
                sources=["human"],
                estimated_counts=[4],
                config=config,
                training_overlap=0,
                pool_size=4,
                batch_size=6,
                window_batch_size=2,
                rng=np.random.default_rng(42),
            )
        )


def test_mixed_batches_release_exhausted_days_before_refilling(monkeypatch: pytest.MonkeyPatch) -> None:
    """The iterator releases an exhausted signal before loading its replacement."""
    config = WearTimeModelConfig(sampling_rate_hz=1, window_sec=2)
    reference = pd.DataFrame(columns=["start", "end", "label"])
    uncertain = pd.DataFrame({"start": [0], "end": [4], "label": ["uncertain"]})
    loaded = []
    prepared = []
    sensor_array = _training_batches._sensor_array

    def track_sensor_array(data, sensor_cols):
        array = sensor_array(data, sensor_cols)
        prepared.append(ref(array))
        return array

    monkeypatch.setattr(_training_batches, "_sensor_array", track_sensor_array)

    def load(day: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        assert sum(previous() is not None for previous in loaded) < 2
        assert sum(previous() is not None for previous in prepared) < 2
        signal = pd.DataFrame(np.full((4, len(BF_SENSOR_COLS)), day), columns=BF_SENSOR_COLS)
        loaded.append(ref(signal))
        return signal, uncertain if day == 0 else reference

    batches = list(
        _iter_mixed_batches(
            load,
            sources=["human"] * 5,
            estimated_counts=[2] * 5,
            config=config,
            training_overlap=0,
            pool_size=2,
            batch_size=7,
            window_batch_size=4,
            rng=np.random.default_rng(42),
        )
    )
    assert len(loaded) == 5
    assert [len(labels) for _, labels in batches] == [7, 1]
