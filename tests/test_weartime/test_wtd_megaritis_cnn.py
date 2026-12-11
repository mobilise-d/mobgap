"""Tests for the Megaritis CNN wear-time detector."""

from __future__ import annotations

import json
import pickle
import subprocess
import sys
from datetime import time
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from pandas.testing import assert_frame_equal
from tpcp.misc import custom_hash
from tpcp.testing import TestAlgorithmMixin

pytest.importorskip("tensorflow")

from mobgap.consts import BF_SENSOR_COLS
from mobgap.weartime import WearTimeModelConfig
from mobgap.weartime.cnn import (
    KerasWeartimeModel,
    MegaritisCnnLstmWeartimeModel,
    MegaritisCnnWeartimeModel,
    WtdMegaritisCNN,
    WtdMegaritisCNNTrainer,
    load_keras_weartime_model,
)
from mobgap.weartime.cnn._model import PerWindowStandardization

if TYPE_CHECKING:
    from pathlib import Path


class _FixedPredictionModel:
    """Small stateless test double that returns fixed per-window wear probabilities."""

    def __init__(self, predictions: list[float], expected_windows: np.ndarray | None = None) -> None:
        self.predictions = np.asarray(predictions, dtype=float)
        self.expected_windows = expected_windows

    def predict(self, x_batch: np.ndarray, **_kwargs: Any) -> np.ndarray:
        if len(x_batch) != len(self.predictions):
            raise AssertionError(f"Expected {len(self.predictions)} windows, got {len(x_batch)}.")
        if self.expected_windows is not None:
            assert_array_equal(x_batch, self.expected_windows)
        return self.predictions.reshape(-1, 1)


def _keras_window_model(
    predictions: list[float], *, window_sec: float = 20.0, overlap: float = 0.0
) -> KerasWeartimeModel:
    return KerasWeartimeModel(
        model=_FixedPredictionModel(predictions),
        model_config=WearTimeModelConfig(1.0, window_sec),
        overlap=overlap,
    )


def _sensor_data(n_samples: int) -> pd.DataFrame:
    return pd.DataFrame(np.ones((n_samples, len(BF_SENSOR_COLS))), columns=BF_SENSOR_COLS)


def _weartime_list(intervals: list[tuple[int, int]]) -> pd.DataFrame:
    return pd.DataFrame(intervals, columns=["start", "end"]).rename_axis(index="wt_id").astype("int64")


class TestMetaWtdMegaritisCNN(TestAlgorithmMixin):
    """Test tpcp algorithm compatibility."""

    __test__ = True

    ALGORITHM_CLASS = WtdMegaritisCNN

    @pytest.fixture
    def after_action_instance(self) -> WtdMegaritisCNN:
        """Create a detector after action for the algorithm mixin."""
        return self.ALGORITHM_CLASS(
            model=_keras_window_model([0, 0, 0, 0, 0, 0]), waking_hours=(time(0), time(0, 2))
        ).detect(
            _sensor_data(120),
            sampling_rate_hz=1.0,
        )


class TestMetaKerasWeartimeModel(TestAlgorithmMixin):
    """Test tpcp algorithm compatibility for the low-level Keras model."""

    __test__ = True

    ALGORITHM_CLASS = KerasWeartimeModel

    @pytest.fixture
    def after_action_instance(self) -> KerasWeartimeModel:
        """Create a low-level model after action for the algorithm mixin."""
        return _keras_window_model([0, 1, 0], window_sec=20.0, overlap=0.0).run(
            _sensor_data(60),
            sampling_rate_hz=1.0,
        )


class TestKerasWeartimeModel:
    """Test the low-level Keras model wrapper behavior."""

    @pytest.mark.parametrize("window_chunk_size", [0, -1])
    def test_run_rejects_nonpositive_window_chunk_size(self, window_chunk_size: int) -> None:
        """Reject a chunk size that cannot produce inference batches."""
        model = _keras_window_model([0, 1, 0]).set_params(window_chunk_size=window_chunk_size)

        with pytest.raises(ValueError, match="window_chunk_size must be at least one"):
            model.run(_sensor_data(60), sampling_rate_hz=1.0)

    def test_run_rejects_sampling_rate_mismatch(self) -> None:
        """Reject inference at a sampling rate that differs from the loaded model."""
        model = KerasWeartimeModel(
            model=_FixedPredictionModel([0]),
            model_config=WearTimeModelConfig(100.0, 20),
            overlap=0.0,
        )

        with pytest.raises(ValueError, match=r"requires 100\.0 Hz"):
            model.run(_sensor_data(60), sampling_rate_hz=1.0)

    @pytest.mark.parametrize("overlap", [-0.1, 1.0])
    def test_run_rejects_invalid_overlap(self, overlap: float) -> None:
        """Reject window strides that leave gaps or cannot advance."""
        with pytest.raises(ValueError, match="overlap"):
            _keras_window_model([0, 0, 0], overlap=overlap).run(_sensor_data(60), sampling_rate_hz=1.0)

    def test_run_outputs_window_predictions_and_passes_raw_windows(self) -> None:
        """Pass raw windowed sensor values to the model and expose window boundaries."""
        data = pd.DataFrame(
            np.arange(60 * len(BF_SENSOR_COLS), dtype=np.float32).reshape(60, len(BF_SENSOR_COLS)),
            columns=BF_SENSOR_COLS,
        )
        expected_windows = data.to_numpy(dtype=np.float32).reshape(3, 20, len(BF_SENSOR_COLS))
        result = KerasWeartimeModel(
            model=_FixedPredictionModel([0.0, 0.5, 1.0], expected_windows=expected_windows),
            model_config=WearTimeModelConfig(1.0, 20.0),
            overlap=0.0,
        ).run(data, sampling_rate_hz=1.0)

        assert_array_equal(result.window_predictions_, np.array([0, 1, 1], dtype=np.int32))
        assert_array_equal(result.window_start_end_, np.array([[0, 20], [20, 40], [40, 60]], dtype=np.int64))
        assert result.window_samples_ == 20
        assert result.step_samples_ == 20

    @pytest.mark.parametrize("model_type", [MegaritisCnnWeartimeModel, MegaritisCnnLstmWeartimeModel])
    def test_builtin_inference_matches_keras_prediction(self, model_type: type) -> None:
        """Keep traced inference probabilities, order, and decisions identical to Keras predict across chunks."""
        tf = pytest.importorskip("tensorflow")
        tf.keras.utils.set_random_seed(42)
        config = WearTimeModelConfig(1, 20)
        model = model_type(
            filters=(2, 3, 4),
            dense_units=3,
            model_config=config,
            predict_batch_size=4,
            window_chunk_size=11,
        )
        model.model = model._create_model(config)
        data = pd.DataFrame(np.random.default_rng(42).normal(size=(185, len(BF_SENSOR_COLS))), columns=BF_SENSOR_COLS)
        # Exercise learned batch-normalization state and dropout's inference behavior.
        model.model(np.ones((4, 20, len(BF_SENSOR_COLS)), dtype=np.float32), training=True)

        reference = KerasWeartimeModel(
            model=model.model, model_config=config, predict_batch_size=4, window_chunk_size=11
        ).run(data, sampling_rate_hz=1)
        before = custom_hash(model.get_params())
        actual = model.run(data, sampling_rate_hz=1)
        from mobgap.weartime.cnn import _model as cnn_model_module

        hits_before = cnn_model_module._cached_traced_inference.cache_info().hits
        repeated = model.run(data, sampling_rate_hz=1)

        assert cnn_model_module._cached_traced_inference.cache_info().hits == hits_before + 1
        assert_allclose(actual.window_probabilities_, reference.window_probabilities_, rtol=1e-6, atol=1e-7)
        assert_allclose(repeated.window_probabilities_, reference.window_probabilities_, rtol=1e-6, atol=1e-7)
        assert_array_equal(actual.window_predictions_, reference.window_predictions_)
        assert_array_equal(actual.window_start_end_, reference.window_start_end_)
        assert custom_hash(model.get_params()) == before

    def test_builtin_wrapper_preserves_custom_prediction_hooks(self) -> None:
        """Supplied native models with custom prediction behavior retain Keras predict."""
        tf = pytest.importorskip("tensorflow")

        class CustomPrediction(tf.keras.Sequential):
            def predict_step(self, data: Any) -> Any:
                return tf.ones((tf.shape(data)[0], 1))

        native = CustomPrediction(
            [
                tf.keras.layers.Input((20, len(BF_SENSOR_COLS))),
                tf.keras.layers.Flatten(),
                tf.keras.layers.Dense(1, activation="sigmoid"),
            ]
        )
        result = MegaritisCnnWeartimeModel(model=native, model_config=WearTimeModelConfig(1, 20)).run(
            _sensor_data(40), sampling_rate_hz=1
        )
        assert_array_equal(result.window_probabilities_, np.ones(5))

    def test_standardization_layer_matches_numpy_reference(self) -> None:
        """Standardize each channel per window and keep constant channels finite."""
        tf = pytest.importorskip("tensorflow")
        rng = np.random.default_rng(42)
        windows = rng.normal(loc=9.81, scale=0.2, size=(8, 20, len(BF_SENSOR_COLS))).astype(np.float32)
        windows[0] = 3.0

        result = PerWindowStandardization()(tf.constant(windows)).numpy()
        centered = windows - windows.mean(axis=1, keepdims=True)
        expected = centered / np.sqrt(np.maximum(np.mean(centered**2, axis=1, keepdims=True), 1e-16))

        assert_allclose(result, expected, rtol=1e-6, atol=1e-6)

    def test_serialized_model_and_pickled_trainer_load_in_fresh_process(self, tmp_path: Path) -> None:
        """Saved Keras artifacts and pickled trainers preserve predictions without prior layer registration."""
        config = WearTimeModelConfig(1, 20)
        window_model = MegaritisCnnWeartimeModel(filters=(2, 2, 2), dense_units=2, model_config=config)
        window_model.model = window_model._create_model(config)
        trainer = WtdMegaritisCNNTrainer(algo=WtdMegaritisCNN(model=window_model))

        model_path = tmp_path / "trained.keras"
        window_model.model.save(model_path)
        (tmp_path / "trainer.pkl").write_bytes(pickle.dumps(trainer))

        windows = np.random.default_rng(42).normal(size=(2, 20, len(BF_SENSOR_COLS))).astype(np.float32)
        expected = window_model.model(windows, training=False).numpy()
        np.save(tmp_path / "windows.npy", windows)
        np.save(tmp_path / "expected.npy", expected)

        script = """import pickle, sys
from pathlib import Path
import numpy as np
from mobgap.weartime.cnn import load_keras_weartime_model

root = Path(sys.argv[1])
windows = np.load(root / "windows.npy")
expected = np.load(root / "expected.npy")

loaded_model = load_keras_weartime_model(root / "trained.keras")
np.testing.assert_allclose(loaded_model(windows, training=False).numpy(), expected, rtol=1e-6)

trainer = pickle.loads((root / "trainer.pkl").read_bytes())
np.testing.assert_allclose(trainer.algo.model.model(windows, training=False).numpy(), expected, rtol=1e-6)
(root / "returned.pkl").write_bytes(pickle.dumps(trainer))
"""
        result = subprocess.run(
            [sys.executable, "-c", script, str(tmp_path)],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert result.returncode == 0, result.stderr
        restored = pickle.loads((tmp_path / "returned.pkl").read_bytes())
        assert_allclose(restored.algo.model.model(windows, training=False).numpy(), expected, rtol=1e-6)


class TestWtdMegaritisCNN:
    """Test the CNN detector behavior, presets, and artifact export."""

    @pytest.mark.parametrize(
        ("preset", "model_type"),
        [
            ("sustain_weartime_cnn", MegaritisCnnWeartimeModel),
            ("sustain_weartime_cnn_lstm", MegaritisCnnLstmWeartimeModel),
        ],
    )
    def test_packaged_presets_load_and_match_keras_prediction(self, preset: str, model_type: type) -> None:
        """Load packaged detector and trainer presets independently and verify inference parity."""
        detector = WtdMegaritisCNN(**getattr(WtdMegaritisCNN.PredefinedParameters, preset))
        model = detector.model.clone().set_params(predict_batch_size=4, window_chunk_size=7)
        assert type(model) is model_type

        trainer = WtdMegaritisCNNTrainer(
            WtdMegaritisCNN(model=model_type()), **getattr(WtdMegaritisCNNTrainer.PredefinedParameters, preset)
        )
        assert type(trainer.algo.model) is model_type
        assert trainer.algo.model.model is None

        data = pd.DataFrame(np.random.default_rng(42).normal(size=(2500, len(BF_SENSOR_COLS))), columns=BF_SENSOR_COLS)
        reference = KerasWeartimeModel(
            model=model.model, model_config=model.model_config, predict_batch_size=4, window_chunk_size=7
        ).run(data, sampling_rate_hz=model.model_config.sampling_rate_hz)
        actual = model.run(data, sampling_rate_hz=model.model_config.sampling_rate_hz)

        assert_allclose(actual.window_probabilities_, reference.window_probabilities_, rtol=1e-6, atol=1e-7)
        assert_array_equal(actual.window_predictions_, reference.window_predictions_)

    def test_trainer_save_model_persists_model_and_separated_metadata(self, tmp_path: Path) -> None:
        """Persist the Keras network separately from its input config, model params, and training recipe."""
        config = WearTimeModelConfig(1, 20)
        blueprint = MegaritisCnnWeartimeModel(dropout_rate=0.5, filters=(2, 2, 2), dense_units=2)
        native = blueprint._create_model(config)
        trainer = WtdMegaritisCNNTrainer(
            WtdMegaritisCNN(model=blueprint.set_params(model=native, model_config=config)),
            learning_rate=0.007,
            training_batch_size=512,
            gradient_clipnorm=1,
            epochs=7,
        )

        trainer.save_model(tmp_path, prefix="custom_cnn")

        saved_config = WearTimeModelConfig.from_dict(
            json.loads((tmp_path / "custom_cnn_model_config.json").read_text())
        )
        model_params = json.loads((tmp_path / "custom_cnn_model_params.json").read_text())
        training_params = json.loads((tmp_path / "custom_cnn_training_params.json").read_text())
        loaded_native = load_keras_weartime_model(tmp_path / "custom_cnn_model.keras")

        assert saved_config == config
        assert "model" not in model_params
        assert "model_config" not in model_params
        assert model_params["dropout_rate"] == 0.5
        assert "algo" not in training_params
        assert training_params["learning_rate"] == 0.007
        assert training_params["training_batch_size"] == 512
        assert training_params["gradient_clipnorm"] == 1
        assert training_params["epochs"] == 7

        windows = np.random.default_rng(42).normal(size=(2, 20, len(BF_SENSOR_COLS))).astype(np.float32)
        assert_allclose(loaded_native(windows, training=False).numpy(), native(windows, training=False).numpy())

    def test_fixed_window_predictions_regression(self) -> None:
        """Convert deterministic window predictions to expected wear-time intervals."""
        result = WtdMegaritisCNN(
            model=_keras_window_model([1, 1, 0, 0, 1, 1]),
            waking_hours=(time(0), time(0, 2)),
        ).detect(
            _sensor_data(120),
            sampling_rate_hz=1.0,
        )

        assert_frame_equal(result.weartime_list_, _weartime_list([(0, 40), (80, 120)]))
        assert result.total_weartime_samples_ == 80
        assert result.total_weartime_min_ == pytest.approx(80 / 60)
        assert result.total_weartime_during_waking_min_ == pytest.approx(80 / 60)

    def test_short_recording_without_full_windows_returns_empty_weartime(self) -> None:
        """Recordings shorter than one model window yield no wear intervals."""
        result = WtdMegaritisCNN(
            model=_keras_window_model([]),
            waking_hours=(time(0), time(0, 1)),
        ).detect(_sensor_data(10), sampling_rate_hz=1.0)

        assert_frame_equal(result.weartime_list_, _weartime_list([]))
        assert result.model_.window_predictions_.size == 0
        assert result.total_weartime_samples_ == 0

    def test_bn_folding_falls_back_cleanly_for_unfoldable_batch_norm(self) -> None:
        """Skip BN folding without mutating the source graph when BatchNormalization disables centering."""
        tf = pytest.importorskip("tensorflow")
        tf.keras.utils.set_random_seed(42)
        config = WearTimeModelConfig(1, 20)
        native = tf.keras.Sequential(
            [
                tf.keras.layers.Input((20, len(BF_SENSOR_COLS))),
                tf.keras.layers.Conv1D(4, 3, padding="same"),
                tf.keras.layers.BatchNormalization(center=False),
                tf.keras.layers.Activation("relu"),
                tf.keras.layers.Flatten(),
                tf.keras.layers.Dense(1, activation="sigmoid"),
            ]
        )
        data = pd.DataFrame(np.random.default_rng(42).normal(size=(80, len(BF_SENSOR_COLS))), columns=BF_SENSOR_COLS)
        reference = KerasWeartimeModel(model=native, model_config=config, predict_batch_size=4).run(
            data, sampling_rate_hz=1
        )
        actual = MegaritisCnnWeartimeModel(model=native, model_config=config, predict_batch_size=4).run(
            data, sampling_rate_hz=1
        )

        assert_allclose(actual.window_probabilities_, reference.window_probabilities_, rtol=1e-6, atol=1e-7)
        assert_array_equal(actual.window_predictions_, reference.window_predictions_)

    def test_localized_signal_adds_interval_datetimes(self) -> None:
        """Attach local timestamps to detected intervals."""
        data = _sensor_data(120)
        data.index = pd.date_range("2026-03-29 12:00", periods=120, freq="s", tz="Europe/London")
        result = WtdMegaritisCNN(model=_keras_window_model([1, 1, 0, 0, 1, 1])).detect(data, sampling_rate_hz=1.0)

        assert result.weartime_list_.local_datetime_start.iloc[0] == data.index[0]
        assert result.weartime_list_.local_datetime_end.iloc[-1] == data.index[-1] + pd.Timedelta(seconds=1)
