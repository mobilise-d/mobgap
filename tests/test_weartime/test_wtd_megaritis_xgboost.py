"""Tests for the Megaritis XGBoost wear-time detector."""

from __future__ import annotations

from datetime import time
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
from joblib import Memory, parallel_config
from numpy.testing import assert_allclose, assert_array_equal
from pandas.testing import assert_frame_equal
from scipy.signal import welch
from scipy.spatial.transform import Rotation
from scipy.stats import kurtosis, skew
from sklearn.base import BaseEstimator
from tpcp import Dataset
from tpcp.misc import warning_error_context
from tpcp.optimize import Optimize
from tpcp.testing import TestAlgorithmMixin

pytest.importorskip("xgboost")

from mobgap.consts import BF_ACC_COLS, BF_SENSOR_COLS
from mobgap.re_orientation.pipeline import REORIENTATION_ROTATIONS
from mobgap.utils.conversions import to_sensor_frame
from mobgap.weartime import WearTimeModelConfig
from mobgap.weartime.pipeline import WtdEmulationPipeline
from mobgap.weartime.xgboost import WtdMegaritisXGBoost, WtdMegaritisXGBoostTrainer
from mobgap.weartime.xgboost import _detector as xgb_module
from mobgap.weartime.xgboost._features import (
    _FEATURE_SPECS,
    ACC_ONLY_ORIENTATION_INVARIANT_FEATURE_SET,
    FULL_FEATURE_SET,
    ORIENTATION_INVARIANT_FEATURE_SET,
    REDUCED_FEATURE_SET,
    _batched_iqr,
    _batched_time_statistics,
    _batched_top_peak_freqs,
    _batched_welch,
    extract_features_batched,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


class _FeatureProbabilityClassifier(BaseEstimator):
    """Stateless sklearn-compatible classifier returning one extracted feature as wear probability."""

    def __init__(self, feature_name: str = "acc_pa_mean") -> None:
        self.feature_name = feature_name
        self.classes_ = np.array([0, 1])
        self.is_fitted_ = True

    def fit(self, _features: pd.DataFrame, _labels: np.ndarray) -> _FeatureProbabilityClassifier:
        return self

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        wear_probabilities = np.clip(features[self.feature_name].to_numpy(dtype=np.float32), 0.0, 1.0)
        return np.column_stack([1.0 - wear_probabilities, wear_probabilities])


def _sensor_data(n_samples: int) -> pd.DataFrame:
    return pd.DataFrame(np.ones((n_samples, len(BF_SENSOR_COLS))), columns=BF_SENSOR_COLS)


def _windowed_sensor_data(window_probs: list[float], *, window_samples: int = 20) -> pd.DataFrame:
    data = _sensor_data(len(window_probs) * window_samples)
    data["acc_pa"] = np.repeat(np.asarray(window_probs, dtype=float), window_samples)
    return data


def _weartime_list(intervals: list[tuple[int, int]]) -> pd.DataFrame:
    return pd.DataFrame(intervals, columns=["start", "end"]).rename_axis(index="wt_id").astype("int64")


class TestMetaWtdMegaritisXGBoost(TestAlgorithmMixin):
    """Test tpcp algorithm compatibility."""

    __test__ = True

    ALGORITHM_CLASS = WtdMegaritisXGBoost

    @pytest.fixture
    def after_action_instance(self) -> WtdMegaritisXGBoost:
        """Create a detector after action for the algorithm mixin."""
        return self.ALGORITHM_CLASS(
            clf=_FeatureProbabilityClassifier(),
            model_config=WearTimeModelConfig(1.0, 20.0, feature_names=("acc_pa_mean",)),
            overlap=0.0,
            waking_hours=(time(0), time(0, 2)),
        ).detect(_windowed_sensor_data([0, 0, 0]), sampling_rate_hz=1.0)


class TestWtdMegaritisXGBoost:
    """Test the XGBoost detector behavior with real feature extraction."""

    @pytest.mark.parametrize("overlap", [-0.1, 1.0])
    def test_detect_rejects_invalid_overlap(self, overlap: float) -> None:
        """Reject window strides that leave gaps or cannot advance."""
        with pytest.raises(ValueError, match="overlap"):
            WtdMegaritisXGBoost(
                model_config=WearTimeModelConfig(1.0, 20.0, feature_names=("acc_pa_mean",)),
                clf=_FeatureProbabilityClassifier(),
                overlap=overlap,
            ).detect(_sensor_data(60), sampling_rate_hz=1.0)

    def test_fixed_window_predictions_regression(self) -> None:
        """Convert deterministic window predictions to expected wear-time intervals across chunks."""
        result = WtdMegaritisXGBoost(
            model_config=WearTimeModelConfig(1.0, 20.0, feature_names=("acc_pa_mean",)),
            clf=_FeatureProbabilityClassifier(),
            overlap=0.0,
            window_chunk_size=2,
            waking_hours=(time(0), time(0, 2)),
        ).detect(_windowed_sensor_data([1, 1, 0, 0, 1, 1]), sampling_rate_hz=1.0)

        assert_frame_equal(result.weartime_list_, _weartime_list([(0, 40), (80, 120)]))
        assert_array_equal(result.window_predictions_, np.array([1, 1, 0, 0, 1, 1], dtype=np.int32))
        assert_array_equal(
            result.window_start_end_,
            np.array([[0, 20], [20, 40], [40, 60], [60, 80], [80, 100], [100, 120]]),
        )
        assert result.total_weartime_samples_ == 80
        assert result.total_weartime_min_ == pytest.approx(80 / 60)
        assert result.total_weartime_during_waking_min_ == pytest.approx(80 / 60)

    def test_probability_at_threshold_counts_as_wear(self) -> None:
        """Use the same inclusive probability threshold as the CNN detector."""
        result = WtdMegaritisXGBoost(
            clf=_FeatureProbabilityClassifier(),
            model_config=WearTimeModelConfig(1, 20, feature_names=("acc_pa_mean",)),
            overlap=0,
        ).detect(_windowed_sensor_data([0.5]), sampling_rate_hz=1)
        assert_array_equal(result.window_predictions_, [1])

    def test_localized_signal_adds_interval_datetimes(self) -> None:
        """Attach local timestamps to detected intervals."""
        data = _windowed_sensor_data([1, 1, 0, 0, 1, 1])
        data.index = pd.date_range("2026-03-29 12:00", periods=120, freq="s", tz="Europe/London")
        result = WtdMegaritisXGBoost(
            model_config=WearTimeModelConfig(1.0, 20.0, feature_names=("acc_pa_mean",)),
            clf=_FeatureProbabilityClassifier(),
            overlap=0.0,
        ).detect(data, sampling_rate_hz=1.0)

        assert result.weartime_list_.local_datetime_start.iloc[0] == data.index[0]
        assert result.weartime_list_.local_datetime_end.iloc[-1] == data.index[-1] + pd.Timedelta(seconds=1)

    @pytest.mark.parametrize("n_samples", [10, 19])
    def test_no_full_windows_returns_empty_result(self, n_samples: int) -> None:
        """Handle recordings shorter than one feature window."""
        result = WtdMegaritisXGBoost(
            model_config=WearTimeModelConfig(1.0, 20.0, feature_names=("acc_pa_mean",)),
            clf=_FeatureProbabilityClassifier(),
            overlap=0.0,
            waking_hours=(time(0), time(0, 2)),
        ).detect(_sensor_data(n_samples), sampling_rate_hz=1.0)

        assert_frame_equal(result.weartime_list_, _weartime_list([]))
        assert result.window_predictions_.size == 0
        assert result.total_weartime_min_ == 0

    @pytest.mark.parametrize("preset", ["sustain_weartime", "sustain_weartime_orientation_invariant"])
    def test_packaged_sustain_preset_loads_and_predicts(self, preset: str) -> None:
        """Load each packaged SUSTAIN XGBoost classifier and run end-to-end inference."""
        algo = WtdMegaritisXGBoost(**getattr(WtdMegaritisXGBoost.PredefinedParameters, preset))
        data = pd.DataFrame(np.random.default_rng(42).normal(size=(625, len(BF_SENSOR_COLS))), columns=BF_SENSOR_COLS)
        result = algo.detect(data, sampling_rate_hz=algo.model_config.sampling_rate_hz)

        assert result.window_probabilities_.shape == (2,)
        assert np.all((result.window_probabilities_ >= 0.0) & (result.window_probabilities_ <= 1.0))
        assert set(result.window_predictions_.tolist()).issubset({0, 1})

    def test_detect_rejects_mismatched_sampling_rate(self) -> None:
        """Raise ValueError rather than resampling when input rate does not match training."""
        algo = WtdMegaritisXGBoost(**WtdMegaritisXGBoost.PredefinedParameters.sustain_weartime_orientation_invariant)
        data = pd.DataFrame(np.random.default_rng(42).normal(size=(500, len(BF_SENSOR_COLS))), columns=BF_SENSOR_COLS)
        with pytest.raises(ValueError, match=r"requires 100\.0 Hz"):
            algo.clone().detect(data, sampling_rate_hz=50.0)

    def test_orientation_invariance_properties(self) -> None:
        """Report whether configured features are all SO(3)-invariant and list any that are not."""
        inv = WtdMegaritisXGBoost(**WtdMegaritisXGBoost.PredefinedParameters.empty_orientation_invariant)
        assert inv.is_orientation_invariant is True
        assert inv.orientation_dependent_features == ()

        oriented = WtdMegaritisXGBoost(**WtdMegaritisXGBoost.PredefinedParameters.empty_xgboost)
        assert oriented.is_orientation_invariant is False
        assert "acc_pa_std" in oriented.orientation_dependent_features
        assert "acc_norm_mean" not in oriented.orientation_dependent_features

        custom_inv = WtdMegaritisXGBoost(
            model_config=WearTimeModelConfig(
                feature_names=("acc_norm_mean", "burst_count_norm", "pw_acc_norm_mean", "rot3d_acc_3d_psd_total")
            )
        )
        assert custom_inv.is_orientation_invariant is True
        assert custom_inv.orientation_dependent_features == ()

        custom_mixed = WtdMegaritisXGBoost(
            model_config=WearTimeModelConfig(feature_names=("acc_norm_mean", "pw_acc_norm_mean", "acc_pa_mean"))
        )
        assert custom_mixed.is_orientation_invariant is False
        assert custom_mixed.orientation_dependent_features == ("acc_pa_mean",)

        custom_unknown = WtdMegaritisXGBoost(
            model_config=WearTimeModelConfig(feature_names=("acc_norm_mean", "does_not_exist"))
        )
        with pytest.raises(ValueError, match="Unsupported XGBoost feature"):
            _ = custom_unknown.is_orientation_invariant

        acc_only = WtdMegaritisXGBoost(**WtdMegaritisXGBoost.PredefinedParameters.empty_acc_only_orientation_invariant)
        assert acc_only.is_orientation_invariant is True
        assert acc_only.orientation_dependent_features == ()
        assert acc_only.requires_gyroscope is False
        assert acc_only.gyroscope_dependent_features == ()
        assert inv.requires_gyroscope is True
        assert oriented.requires_gyroscope is True


class TestWtdMegaritisXGBoostFeatureExtraction:
    """Verify extracted feature contracts and numerical precision."""

    def test_untrained_feature_extraction_uses_supplied_sampling_rate(self) -> None:
        """Extract rate-dependent features before fitting without mutating the untrained configuration."""
        data = _sensor_data(40)
        data["acc_is"] = np.arange(40, dtype=float)
        algo = WtdMegaritisXGBoost(
            model_config=WearTimeModelConfig(window_sec=2.0, feature_names=("acc_is_jerk_mean",)),
            overlap=0.0,
        )

        features = algo.extract_features(data, sampling_rate_hz=10.0)

        assert_allclose(features["acc_is_jerk_mean"].to_numpy(), [10.0, 10.0])
        assert algo.model_config.sampling_rate_hz is None

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_fused_statistics_match_reference(self, dtype: type) -> None:
        """Preserve corrected moments, sample variance, and constant/NaN windows."""
        values = np.random.default_rng(42).normal(size=(8, 500)).astype(dtype)
        values[0] = 0
        values[1] = 7
        values[2] += 1e6
        values[3, 0] = np.nan
        values[4] = 0.1
        reference = values.astype(np.float64)
        with np.errstate(invalid="ignore"):
            expected = (
                reference.mean(axis=1),
                reference.std(axis=1, ddof=1),
                np.sqrt((reference * reference).mean(axis=1)),
                reference.min(axis=1),
                reference.max(axis=1),
                skew(reference, axis=1, bias=False),
                kurtosis(reference, axis=1, bias=False, fisher=False),
                (reference * reference).mean(axis=1),
            )
        for actual, target in zip(_batched_time_statistics(values), expected):
            assert_allclose(actual, target, rtol=1e-8, atol=1e-8)

    @pytest.mark.parametrize("include_full_only", [False, True])
    def test_feature_axes_follow_names_under_reordered_channels(self, include_full_only: bool, tmp_path: Path) -> None:
        """Reordered native inputs retain anatomical features, including cached recording intermediates."""
        data = pd.DataFrame(np.random.default_rng(42).normal(size=(1000, 6)).astype(np.float32), columns=BF_SENSOR_COLS)
        columns = ("acc_pa", "acc_ml", "acc_is", "gyr_pa", "gyr_is", "gyr_ml")
        names = ("acc_pa_std", "gyr_is_mean", "acc_is_acc_pa_psd_ratio", "gyr_is_gyr_pa_energy_ratio")
        if include_full_only:
            names += ("gyr_norm_range",)
        windows = np.array([[0, 500], [500, 1000]])
        expected = extract_features_batched(data, windows, fs=100.0, feature_names=names)
        reordered = extract_features_batched(data[list(columns)], windows, fs=100.0, feature_names=names)
        assert_frame_equal(reordered, expected)
        algo = WtdMegaritisXGBoost(
            model_config=WearTimeModelConfig(100, 5, sensor_cols=columns, feature_names=names),
            overlap=0,
            window_chunk_size=1,
            n_jobs_features=1,
            memory=Memory(tmp_path, verbose=0),
        )
        for _ in range(2):
            assert_frame_equal(algo.extract_features(data, 100), expected.astype(np.float32))

    def test_symmetric_gyro_mean_preserves_dominant_axis_ratio(self) -> None:
        """Do not amplify summation residuals through a near-zero dominant-axis denominator."""
        amplitude = 1024 + 2**-39
        values = np.zeros((500, 6), dtype=np.float64)
        values[:, 3] = np.tile([amplitude, -amplitude], 250)
        features = extract_features_batched(
            values,
            np.array([[0, 500]]),
            fs=100.0,
            feature_names=("gyr_is_mean", "time_gyr_norm_to_dominant_ratio"),
        )
        assert features.iloc[0, 0] == 0
        assert_allclose(features.iloc[0, 1], amplitude / 1e-12, rtol=1e-12)

    def test_small_axis_motion_survives_float32_storage(self) -> None:
        """Calculate norms wide enough to retain representable low-intensity axis movements."""
        values = np.zeros((500, 6), dtype=np.float32)
        values[:, 3] = 1
        values[1::2, 4] = 2**-13
        features = extract_features_batched(
            values,
            np.array([[0, 500]]),
            fs=100.0,
            feature_names=("gyr_norm_perm_entropy", "burst_count_norm"),
        )
        assert_allclose(features.iloc[0], [1 / np.log2(6), 249], rtol=1e-12)

    def test_near_constant_float32_moments_match_float64_reference(self) -> None:
        """Retain finite corrected moments for small motion around a large gyroscope baseline."""
        values = np.zeros((500, 6), dtype=np.float32)
        values[:, 3] = 100
        values[0, 3] += 2**-17
        features = extract_features_batched(values, np.array([[0, 500]]), fs=100.0, feature_names=("gyr_is_kurtosis",))
        expected = kurtosis(values[:, 3].astype(np.float64), fisher=False, bias=False)
        assert_allclose(features.iloc[0, 0], expected, rtol=1e-8)

    def test_nullable_sensor_frame_matches_nan_array(self) -> None:
        """Keep nullable pandas sensors compatible with missing-value feature extraction."""
        data = pd.DataFrame(np.ones((625, 6), dtype=np.float32), columns=BF_SENSOR_COLS).astype("Float32")
        data.iloc[0, 0] = pd.NA
        algo = WtdMegaritisXGBoost(
            model_config=WearTimeModelConfig(100.0, 5.0, feature_names=REDUCED_FEATURE_SET),
        )
        expected = algo.extract_features(data.astype(np.float64), 100)
        assert_frame_equal(algo.extract_features(data, 100), expected)

    @pytest.mark.parametrize("step", [125, 500])
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_recording_features_match_independent_windows(self, step: int, dtype: type) -> None:
        """Reuse overlapping and non-overlapping intermediates without shifting batches or ordinal patterns."""
        values = np.random.default_rng(42).normal(size=(1750, 6)).astype(dtype)
        values[300:400] = 0  # Repeated values exercise the ordinal tie-breaking rules.
        data = pd.DataFrame(values, columns=BF_SENSOR_COLS)
        starts = np.arange(0, len(data) - 499, step)
        windows = np.column_stack([starts, starts + 500])
        expected = extract_features_batched(data, windows, fs=100.0, feature_names=REDUCED_FEATURE_SET).to_numpy(
            dtype=np.float32
        )
        algo = WtdMegaritisXGBoost(
            model_config=WearTimeModelConfig(100.0, 5.0, feature_names=REDUCED_FEATURE_SET),
            window_chunk_size=2,
            overlap=1 - step / 500,
            n_jobs_features=1,
        )
        assert_array_equal(algo.extract_features(data, 100).to_numpy(), expected)
        parallel = algo.clone().set_params(n_jobs_features=2)
        assert_array_equal(parallel.extract_features(data, 100).to_numpy(), expected)

    def test_worker_count_shares_recording_cache(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A threaded cache hit reuses features previously extracted serially."""
        data = pd.DataFrame(np.zeros((625, 6), dtype=np.float32), columns=BF_SENSOR_COLS)
        algo = WtdMegaritisXGBoost(
            model_config=WearTimeModelConfig(100.0, 5.0, feature_names=REDUCED_FEATURE_SET),
            memory=Memory(tmp_path, verbose=0),
            n_jobs_features=1,
        )
        expected = algo.extract_features(data, 100)

        def unexpected_extraction(*_args: object, **_kwargs: object) -> None:
            pytest.fail("Worker count must not invalidate the recording cache")

        monkeypatch.setattr(xgb_module, "extract_features_batched", unexpected_extraction)
        assert_frame_equal(algo.clone().set_params(n_jobs_features=2).extract_features(data, 100), expected)

    def test_threaded_extraction_preserves_warning_context_under_process_preference(self) -> None:
        """Keep caller warning records and allow an outer joblib process preference."""
        data = pd.DataFrame(np.ones((625, 6), dtype=np.float32), columns=BF_SENSOR_COLS)
        algo = WtdMegaritisXGBoost(
            model_config=WearTimeModelConfig(100.0, 2, feature_names=REDUCED_FEATURE_SET),
            window_chunk_size=1,
            n_jobs_features=2,
        )
        with (
            parallel_config(prefer="processes"),
            warning_error_context("recording", {"id": "sample"}, record_only=True) as context,
        ):
            features = algo.extract_features(data, 100)
        assert len(features) > 1
        assert context.records
        assert all("recording: id='sample'" in record.context for record in context.records)
        assert any("Input window duration" in str(record.message) for record in context.records)

    def test_batched_90pct_features_match_full_subset(self) -> None:
        """Extracting REDUCED_FEATURE_SET directly matches slicing it from FULL_FEATURE_SET."""
        rng = np.random.default_rng(42)
        data = pd.DataFrame(rng.normal(size=(875, len(BF_SENSOR_COLS))), columns=BF_SENSOR_COLS)
        window_start_end = np.array([[0, 500], [125, 625], [250, 750], [375, 875]])

        lightweight = extract_features_batched(
            data,
            window_start_end,
            fs=100.0,
            feature_names=REDUCED_FEATURE_SET,
        )
        full_subset = extract_features_batched(
            data,
            window_start_end,
            fs=100.0,
            feature_names=FULL_FEATURE_SET,
        )[list(REDUCED_FEATURE_SET)]

        assert tuple(lightweight.columns) == REDUCED_FEATURE_SET
        assert_allclose(lightweight.to_numpy(), full_subset.to_numpy(), rtol=1e-10, atol=1e-10)

    @pytest.mark.parametrize("dtype", [np.int16, np.float16])
    def test_batched_features_match_for_numeric_array_and_dataframe(self, dtype: type) -> None:
        """Array input uses the same floating-point feature calculations as a DataFrame."""
        rng = np.random.default_rng(42)
        values = rng.integers(900, 1100, size=(625, len(BF_SENSOR_COLS))).astype(dtype)
        data = pd.DataFrame(values, columns=BF_SENSOR_COLS)
        windows = np.array([[0, 500], [125, 625]])
        feature_names = ("acc_norm_rms", "gyr_pa_rms")

        from_dataframe = extract_features_batched(data, windows, fs=100.0, feature_names=feature_names)
        from_array = extract_features_batched(values, windows, fs=100.0, feature_names=feature_names)

        assert_allclose(from_array.to_numpy(), from_dataframe.to_numpy(), rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize(("column", "baseline"), [(3, 100.0), (0, 9.81)])
    def test_full_features_preserve_small_float32_rolling_variance(self, column: int, baseline: float) -> None:
        """Retain small movement variability around a large baseline with float32 sensor storage."""
        values = np.zeros((500, len(BF_SENSOR_COLS)), dtype=np.float32)
        values[:, column] = baseline
        values[::3, column] += 2**-10
        gyr_windows = np.lib.stride_tricks.sliding_window_view(values[:, 3].astype(np.float64), 10)
        acc_windows = np.lib.stride_tricks.sliding_window_view(values[:, 0].astype(np.float64), 10)
        expected = [np.var(gyr_windows, axis=1, ddof=1).mean(), np.var(acc_windows, axis=1, ddof=1).std(ddof=1)]
        features = extract_features_batched(
            values,
            np.array([[0, 500]]),
            fs=100.0,
            feature_names=("rolling_var_mean_norm", "rolling_var_std_norm"),
        )
        assert_allclose(features.iloc[0], expected, rtol=1e-8, atol=1e-14)

    def test_batched_full_features_cover_all_features(self) -> None:
        """Extract every supported feature cleanly and finitely."""
        rng = np.random.default_rng(1234)
        data = pd.DataFrame(rng.normal(size=(625, len(BF_SENSOR_COLS))), columns=BF_SENSOR_COLS)
        window_start_end = np.array([[0, 500], [125, 625]])

        full_features = extract_features_batched(
            data,
            window_start_end,
            fs=100.0,
            feature_names=FULL_FEATURE_SET,
        )

        assert tuple(full_features.columns) == FULL_FEATURE_SET
        assert full_features.shape == (2, len(FULL_FEATURE_SET))
        assert np.isfinite(full_features.to_numpy()).all()

    def test_batched_peak_frequencies_match_find_peaks_plateau_behavior(self) -> None:
        """Match scipy find_peaks for flat-topped PSD peaks."""
        frequencies = np.arange(5, dtype=np.float64)
        power = np.array(
            [
                [0.0, 1.0, 1.0, 0.0, 0.0],
                [0.0, 1.0, 1.0, 1.0, 0.0],
                [0.0, 1.0, 1.0, 2.0, 0.0],
            ]
        )

        assert_allclose(_batched_top_peak_freqs(frequencies, power, 2), np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]))

    def test_batched_iqr_matches_percentile_reference(self) -> None:
        """Preserve NaN propagation and float64 quartile interpolation for float32 inputs."""
        with_nan = np.array([[1.0, 2.0, 3.0, 4.0], [1.0, np.nan, 3.0, 4.0]])
        q75, q25 = np.percentile(with_nan, [75, 25], axis=1)
        assert_allclose(_batched_iqr(with_nan), q75 - q25)

        near_const = np.full((1, 500), 100, dtype=np.float32)
        near_const[:, :125] = np.nextafter(np.float32(100), np.float32(-np.inf))
        near_const[:, -125:] = np.nextafter(np.float32(100), np.float32(np.inf))
        q25_f64, q75_f64 = np.percentile(near_const.astype(np.float64), [25, 75], axis=1)
        assert_allclose(_batched_iqr(near_const), q75_f64 - q25_f64, rtol=1e-12)

    def test_batched_welch_matches_scipy_welch(self) -> None:
        """Match scipy.signal.welch and produce zero power on constant float32 signals."""
        values = np.random.default_rng(123).normal(size=(4, 50))
        frequencies, power = _batched_welch(values, fs=100.0)
        expected_frequencies, expected_power = welch(values, fs=100.0, nperseg=values.shape[1], axis=1)

        assert_array_equal(frequencies, expected_frequencies)
        assert_allclose(power, expected_power, rtol=1e-14, atol=1e-14)

        constant = np.full((2, 500), 1.5 + 2**-17, dtype=np.float32)
        _, constant_power = _batched_welch(constant, fs=100.0)
        assert_array_equal(constant_power, np.zeros_like(constant_power))

    def test_mixed_feature_extraction_and_edge_cases(self) -> None:
        """Support arbitrary feature mixes, skip unused invalid channels, and guard 1-sample windows."""
        assert tuple(_FEATURE_SPECS) == FULL_FEATURE_SET
        assert len(ORIENTATION_INVARIANT_FEATURE_SET) == 74

        rng = np.random.default_rng(7)
        data = pd.DataFrame(rng.normal(size=(625, len(BF_SENSOR_COLS))), columns=BF_SENSOR_COLS)
        windows = np.array([[0, 500], [125, 625]])
        mixed = ("acc_pa_mean", "rot3d_acc_3d_psd_total", "pw_acc_norm_mean", "gyr_ml_spectral_centroid")
        full = extract_features_batched(data, windows, fs=100.0, feature_names=FULL_FEATURE_SET)
        assert_frame_equal(
            extract_features_batched(data, windows, fs=100.0, feature_names=mixed),
            full.loc[:, list(mixed)],
        )

        # Accelerometer-only features do not touch invalid gyroscope channels.
        bad_gyr = data.copy()
        bad_gyr[["gyr_is", "gyr_ml", "gyr_pa"]] = np.inf
        with np.errstate(invalid="raise"):
            acc_only = extract_features_batched(
                bad_gyr,
                np.array([[0, 500]]),
                fs=100.0,
                feature_names=("acc_pa_psd_total", "rot3d_acc_3d_psd_total"),
            )
        assert np.isfinite(acc_only.to_numpy()).all()

        # Single-sample window does not fail or emit RuntimeWarning.
        with pytest.warns(UserWarning, match="Input window duration"):
            single = extract_features_batched(
                data,
                np.array([[0, 1], [1, 2]]),
                fs=100.0,
                feature_names=("acc_is_mean",),
            )
        assert_allclose(single["acc_is_mean"].to_numpy(), data["acc_is"].iloc[:2].to_numpy())

        with pytest.raises(ValueError, match="Unsupported XGBoost feature"):
            extract_features_batched(data, np.array([[0, 500]]), fs=100.0, feature_names=("does_not_exist",))


def _synthetic_acc_day(seed: int = 0, duration_s: int = 40, sampling_rate_hz: float = 100.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_samples = int(duration_s * sampling_rate_hz)
    t = np.arange(n_samples, dtype=np.float64) / sampling_rate_hz
    half = n_samples // 2
    acc = np.zeros((n_samples, 3), dtype=np.float64)
    acc[:half, 0] = 9.81 + 1.4 * np.sin(2 * np.pi * 1.8 * t[:half]) + rng.normal(0, 0.2, half)
    acc[:half, 1] = 0.7 * np.cos(2 * np.pi * 0.9 * t[:half]) + rng.normal(0, 0.15, half)
    acc[:half, 2] = 0.5 * np.sin(2 * np.pi * 1.2 * t[:half] + 0.4) + rng.normal(0, 0.15, half)
    acc[half:] = np.array([6.9, 5.1, 4.9]) + rng.normal(0, 0.005, (n_samples - half, 3))
    index = pd.date_range("2026-01-01 08:00:00", periods=n_samples, freq="10ms", tz="Europe/London")
    return pd.DataFrame(acc, index=index, columns=BF_ACC_COLS)


def _rotate_acc_frame(data: pd.DataFrame, rotation: Rotation) -> pd.DataFrame:
    out = data.copy()
    out[BF_ACC_COLS] = data[BF_ACC_COLS].to_numpy() @ rotation.as_matrix().T
    return out


class _ToyAccOnlyWearTimeDataset(Dataset):
    def __init__(
        self,
        recordings: list[pd.DataFrame],
        *,
        groupby_cols: Sequence[str] | str | None = None,
        subset_index: pd.DataFrame | None = None,
    ) -> None:
        self.recordings = recordings
        super().__init__(groupby_cols=groupby_cols, subset_index=subset_index)

    def create_index(self) -> pd.DataFrame:
        return pd.DataFrame({"participant_id": [f"p{i}" for i in range(len(self.recordings))]})

    @property
    def data_ss(self) -> pd.DataFrame:
        self.assert_is_single(None, "data_ss")
        return to_sensor_frame(self.recordings[int(self.index.index[0])])

    @property
    def data(self) -> dict[str, pd.DataFrame]:
        return {"LowerBack": self.data_ss}

    @property
    def sampling_rate_hz(self) -> float:
        return 100.0

    @property
    def participant_metadata(self) -> dict[str, object]:
        return {}

    @property
    def recording_metadata(self) -> dict[str, object]:
        return {}

    @property
    def reference_weartime_(self) -> pd.DataFrame:
        n = len(self.data_ss)
        return pd.DataFrame(
            {
                "start": [0],
                "end": [n // 2],
                "duration": [n // 2],
                "duration_s": [(n // 2) / self.sampling_rate_hz],
                "label": pd.Categorical(["wear"], categories=["wear", "uncertain"]),
            }
        ).rename_axis("weartime_id")


class TestAccOnlyOrientationInvariantXGBoost:
    """Tests for the 77-feature accelerometer-only SO(3)-invariant XGBoost detector."""

    def test_feature_set_metadata_and_sensor_cols(self) -> None:
        """Verify the curated acc-only feature set has 77 unique acc-only SO(3)-invariant features."""
        assert len(ACC_ONLY_ORIENTATION_INVARIANT_FEATURE_SET) == 77
        assert len(set(ACC_ONLY_ORIENTATION_INVARIANT_FEATURE_SET)) == 77
        det = WtdMegaritisXGBoost(**WtdMegaritisXGBoost.PredefinedParameters.empty_acc_only_orientation_invariant)
        assert det.model_config.sensor_cols == tuple(BF_ACC_COLS)
        assert det.model_config.feature_names == ACC_ONLY_ORIENTATION_INVARIANT_FEATURE_SET
        assert det.is_orientation_invariant is True
        assert det.requires_gyroscope is False

    @pytest.mark.parametrize(
        "rotation",
        [
            *REORIENTATION_ROTATIONS.values(),
            Rotation.from_euler("xyz", [37.0, -53.0, 129.0], degrees=True),
        ],
    )
    def test_acc_only_features_exact_so3_invariance_and_6axis_parity(self, rotation: Rotation) -> None:
        """Verify all 77 acc-only features are SO(3)-invariant and ignore gyroscope columns when present."""
        data_acc = _synthetic_acc_day(seed=7, duration_s=20)
        data_6axis = data_acc.assign(gyr_is=np.inf, gyr_ml=np.nan, gyr_pa=-np.inf)
        detector = WtdMegaritisXGBoost(**WtdMegaritisXGBoost.PredefinedParameters.empty_acc_only_orientation_invariant)

        base_acc = detector.extract_features(data_acc, sampling_rate_hz=100.0)
        base_6axis = detector.extract_features(data_6axis, sampling_rate_hz=100.0)
        rotated_acc = detector.extract_features(_rotate_acc_frame(data_acc, rotation), sampling_rate_hz=100.0)

        assert tuple(base_acc.columns) == ACC_ONLY_ORIENTATION_INVARIANT_FEATURE_SET
        assert_frame_equal(base_acc, base_6axis)
        assert_allclose(base_acc.to_numpy(), rotated_acc.to_numpy(), rtol=1e-6, atol=1e-6)

    @pytest.mark.parametrize("gravity", [9.81, 0.0])
    def test_constant_gravity_and_zero_windows_are_invariant_and_finite(self, gravity: float) -> None:
        """Verify constant-gravity and all-zero acc-only windows are finite and rotation-invariant."""
        index = pd.date_range("2026-01-01", periods=1000, freq="10ms", tz="Europe/London")
        data = pd.DataFrame(np.zeros((1000, 3)), index=index, columns=BF_ACC_COLS)
        data["acc_is"] = gravity
        detector = WtdMegaritisXGBoost(**WtdMegaritisXGBoost.PredefinedParameters.empty_acc_only_orientation_invariant)
        oblique = Rotation.from_euler("xyz", [41.0, 62.0, -28.0], degrees=True)

        base = detector.extract_features(data, sampling_rate_hz=100.0)
        rotated = detector.extract_features(_rotate_acc_frame(data, oblique), sampling_rate_hz=100.0)
        assert np.isfinite(base.to_numpy()).all()
        assert_allclose(base.to_numpy(), rotated.to_numpy(), rtol=1e-6, atol=1e-6)

    def test_train_and_detect_end_to_end_ax3_acc_only_rotation_invariance(self) -> None:
        """Verify end-to-end training, detection, and pipeline execution on AX3-style acc-only data."""
        ds = _ToyAccOnlyWearTimeDataset([_synthetic_acc_day(seed=21), _synthetic_acc_day(seed=22)])
        trainer = WtdMegaritisXGBoostTrainer(
            **WtdMegaritisXGBoostTrainer.PredefinedParameters.empty_acc_only_orientation_invariant
        ).set_params(algo__clf__n_estimators=20, algo__clf__max_depth=3)
        detector = Optimize(trainer).optimize(ds).optimized_pipeline_.algo
        assert detector.model_config.sensor_cols == tuple(BF_ACC_COLS)

        test_acc = _synthetic_acc_day(seed=99)
        ref = detector.clone().detect(test_acc, sampling_rate_hz=100.0)
        for label, rot in [
            *REORIENTATION_ROTATIONS.items(),
            ("oblique", Rotation.from_euler("xyz", [51.0, -34.0, 142.0], degrees=True)),
        ]:
            out = detector.clone().detect(_rotate_acc_frame(test_acc, rot), sampling_rate_hz=100.0)
            assert_allclose(out.window_probabilities_, ref.window_probabilities_, rtol=0, atol=1e-6)
            assert_frame_equal(out.weartime_list_, ref.weartime_list_, obj=label)

        pipe_out = WtdEmulationPipeline(detector).run(_ToyAccOnlyWearTimeDataset([test_acc])[0])
        assert_frame_equal(pipe_out.weartime_list_, ref.weartime_list_)

    def test_acc_only_rejects_gyroscope_features_and_supports_subsets(self) -> None:
        """Reject gyroscope-dependent features when gyro is absent, and match reordered acc-only subsets."""
        data_acc = _synthetic_acc_day(seed=3, duration_s=20)
        gyr_cfg = WearTimeModelConfig(sensor_cols=tuple(BF_ACC_COLS), feature_names=("rot3d_gyr_3d_psd_total",))
        gyr_det = WtdMegaritisXGBoost(
            **{**WtdMegaritisXGBoost.PredefinedParameters.empty_acc_only_orientation_invariant, "model_config": gyr_cfg}
        )
        with pytest.raises(ValueError, match="Gyroscope data is required"):
            gyr_det.extract_features(data_acc, sampling_rate_hz=100.0)

        full_det = WtdMegaritisXGBoost(**WtdMegaritisXGBoost.PredefinedParameters.empty_acc_only_orientation_invariant)
        full_feats = full_det.extract_features(data_acc, sampling_rate_hz=100.0)
        subset = (
            ACC_ONLY_ORIENTATION_INVARIANT_FEATURE_SET[55],
            ACC_ONLY_ORIENTATION_INVARIANT_FEATURE_SET[0],
            ACC_ONLY_ORIENTATION_INVARIANT_FEATURE_SET[42],
            ACC_ONLY_ORIENTATION_INVARIANT_FEATURE_SET[-1],
        )
        sub_det = WtdMegaritisXGBoost(
            **{
                **WtdMegaritisXGBoost.PredefinedParameters.empty_acc_only_orientation_invariant,
                "model_config": WearTimeModelConfig(sensor_cols=tuple(BF_ACC_COLS), feature_names=subset),
            }
        )
        assert_frame_equal(sub_det.extract_features(data_acc, sampling_rate_hz=100.0), full_feats.loc[:, list(subset)])

    def test_acc_only_search_preset_has_expected_keys(self) -> None:
        """Verify acc-only orientation-invariant Optuna preset exposes the expected search settings."""
        preset = WtdMegaritisXGBoostTrainer.HyperparameterSearchPresets.sustain_weartime_acc_only_orientation_invariant
        assert "create_search_space" in preset
        assert preset["n_trials"] == 50
