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
from tpcp.misc import warning_error_context
from tpcp.testing import TestAlgorithmMixin

pytest.importorskip("xgboost")

from mobgap.consts import BF_SENSOR_COLS, SF_SENSOR_COLS
from mobgap.weartime import WearTimeModelConfig
from mobgap.weartime.xgboost import WtdMegaritisXGBoost
from mobgap.weartime.xgboost import _detector as xgb_module
from mobgap.weartime.xgboost._features import (
    _FEATURE_SPECS,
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

    @pytest.mark.parametrize("preset", ["sustain_weartime", "sustain_weartime_oriented"])
    def test_packaged_sustain_preset_loads_and_predicts(self, preset: str) -> None:
        """Load each packaged SUSTAIN XGBoost classifier and run end-to-end inference."""
        algo = WtdMegaritisXGBoost(**getattr(WtdMegaritisXGBoost.PredefinedParameters, preset))
        data = pd.DataFrame(np.random.default_rng(42).normal(size=(625, len(BF_SENSOR_COLS))), columns=BF_SENSOR_COLS)
        result = algo.detect(data, sampling_rate_hz=algo.model_config.sampling_rate_hz)

        assert result.window_probabilities_.shape == (2,)
        assert np.all((result.window_probabilities_ >= 0.0) & (result.window_probabilities_ <= 1.0))
        assert set(result.window_predictions_.tolist()).issubset({0, 1})

    def test_requires_body_frame_enforced_by_presets(self) -> None:
        """Default orientation-invariant preset accepts sensor frame; oriented preset rejects it."""
        sensor_df = pd.DataFrame(
            np.random.default_rng(7).normal(size=(625, len(SF_SENSOR_COLS))), columns=SF_SENSOR_COLS
        )
        inv = WtdMegaritisXGBoost(**WtdMegaritisXGBoost.PredefinedParameters.sustain_weartime)
        assert inv.requires_body_frame is False
        assert inv.detect(sensor_df, sampling_rate_hz=100.0).window_probabilities_.shape == (2,)

        oriented = WtdMegaritisXGBoost(**WtdMegaritisXGBoost.PredefinedParameters.sustain_weartime_oriented)
        assert oriented.requires_body_frame is True
        with pytest.raises(AssertionError, match="body frame"):
            oriented.detect(sensor_df, sampling_rate_hz=100.0)

        with pytest.raises(ValueError, match="requires_body_frame=False"):
            WtdMegaritisXGBoost(
                model_config=WearTimeModelConfig(feature_names=("acc_pa_mean",), requires_body_frame=False)
            ).detect(sensor_df, sampling_rate_hz=100.0)

    def test_detect_rejects_mismatched_sampling_rate(self) -> None:
        """Raise ValueError rather than resampling when input rate does not match training."""
        algo = WtdMegaritisXGBoost(**WtdMegaritisXGBoost.PredefinedParameters.sustain_weartime)
        data = pd.DataFrame(np.random.default_rng(42).normal(size=(500, len(BF_SENSOR_COLS))), columns=BF_SENSOR_COLS)
        with pytest.raises(ValueError, match=r"requires 100\.0 Hz"):
            algo.clone().detect(data, sampling_rate_hz=50.0)

    def test_orientation_invariance_properties(self) -> None:
        """Report whether configured features are all SO(3)-invariant and list any that are not."""
        inv = WtdMegaritisXGBoost(**WtdMegaritisXGBoost.PredefinedParameters.empty_xgboost)
        assert inv.is_orientation_invariant is True
        assert inv.requires_body_frame is False
        assert inv.orientation_dependent_features == ()

        oriented = WtdMegaritisXGBoost(**WtdMegaritisXGBoost.PredefinedParameters.empty_oriented)
        assert oriented.is_orientation_invariant is False
        assert oriented.requires_body_frame is True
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

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    def test_orientation_invariant_preset_is_invariant_under_oblique_rotation(self, dtype: type) -> None:
        """Preserve features and wear probabilities under an oblique 3D rotation, including degenerate axes."""
        rng = np.random.default_rng(28)
        t = np.arange(500) / 100.0
        # Window 1: pure vertical gyroscope motion (guards against horizontal FFT cancellation).
        w_vert_gyr = np.zeros((500, 6), dtype=np.float64)
        w_vert_gyr[:, :3] = rng.normal(0, 0.05, (500, 3))
        w_vert_gyr[:, :3] -= w_vert_gyr[:, :3].mean(axis=0)
        w_vert_gyr[:, 0] += 9.81
        w_vert_gyr[:, 3] = 25.0 * np.sin(2 * np.pi * 12.0 * t) + rng.normal(0, 1.0, 500)

        # Window 2: pure horizontal acceleration (guards against -0.0 sign-bit ZCR flips).
        w_horiz_acc = np.zeros((500, 6), dtype=np.float64)
        w_horiz_acc[:, 0] = 9.81
        w_horiz_acc[:, 1] = 2.0 * np.sin(2 * np.pi * 2.0 * t)
        w_horiz_acc[:, 2] = 1.5 * np.cos(2 * np.pi * 3.0 * t)

        # Window 3: general 3D wear-like motion.
        w_general = rng.normal(0, 0.5, (500, 6))
        w_general[:, 0] += 9.81

        # Window 4: zero-mean degenerate gravity.
        w_zero_g = np.zeros((500, 6), dtype=np.float64)

        # Quantizing rotated constant gravity to float32 adds ~1e-6 vertical jitter above 1e-8 rounding,
        # so the noiseless pure-horizontal window is an exact float64 regression case.
        windows = (
            [w_vert_gyr, w_horiz_acc, w_general, w_zero_g] if dtype is np.float64 else [w_vert_gyr, w_general, w_zero_g]
        )
        raw = np.vstack(windows)
        rot = Rotation.from_euler("xyz", [37.0, -53.0, 129.0], degrees=True).as_matrix()
        rotated = (raw.reshape(-1, 3) @ rot.T).reshape(-1, 6)

        df_base = pd.DataFrame(raw.astype(dtype), columns=BF_SENSOR_COLS)
        df_rot = pd.DataFrame(rotated.astype(dtype), columns=BF_SENSOR_COLS)

        det = WtdMegaritisXGBoost(
            **WtdMegaritisXGBoost.PredefinedParameters.sustain_weartime,
            overlap=0.0,
        )
        feats_base = det.extract_features(df_base, sampling_rate_hz=100.0)
        feats_rot = det.extract_features(df_rot, sampling_rate_hz=100.0)
        assert list(feats_base.columns) == list(ORIENTATION_INVARIANT_FEATURE_SET)
        assert np.isfinite(feats_base.to_numpy()).all()
        if dtype is np.float64:
            assert feats_base["rot3d_acc_vert_zcr"].iloc[1] == 0.0
            assert feats_rot["rot3d_acc_vert_zcr"].iloc[1] == 0.0
        tol = 1e-5 if dtype is np.float64 else 1e-4
        assert_allclose(feats_base.to_numpy(), feats_rot.to_numpy(), rtol=tol, atol=tol)

        out_base = det.clone().detect(df_base, sampling_rate_hz=100.0)
        out_rot = det.clone().detect(df_rot, sampling_rate_hz=100.0)
        assert_allclose(out_base.window_probabilities_, out_rot.window_probabilities_, rtol=0, atol=1e-6)
        assert_array_equal(out_base.window_predictions_, out_rot.window_predictions_)

    @pytest.mark.parametrize(
        "bad_cols",
        [
            ("acc_pa",),
            ("gyr_is", "gyr_ml", "gyr_pa"),
            ("acc_is", "acc_ml", "gyr_is", "gyr_ml", "gyr_pa"),
            ("acc_is", "acc_is", "acc_pa", "gyr_is", "gyr_ml", "gyr_pa"),
        ],
    )
    def test_rejects_incomplete_or_duplicate_sensor_cols(self, bad_cols: tuple[str, ...]) -> None:
        """Refuse partial or duplicate sensor_cols instead of slicing mismatched channels."""
        data = pd.DataFrame(np.ones((500, len(BF_SENSOR_COLS))), columns=BF_SENSOR_COLS)
        algo = WtdMegaritisXGBoost(
            model_config=WearTimeModelConfig(sensor_cols=bad_cols, feature_names=("acc_is_mean",)),
        )
        with pytest.raises(ValueError, match="requires all six unique body-frame IMU columns"):
            algo.extract_features(data, sampling_rate_hz=100.0)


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

        with pytest.raises(ValueError, match="Expected a 2D array with 6 columns"):
            extract_features_batched(
                np.ones((500, 3)),
                np.array([[0, 500]]),
                fs=100.0,
                feature_names=("acc_is_mean",),
            )


def test_oriented_xgboost_trainer_rejects_sensor_frame_dataset() -> None:
    """Oriented XGBoost trainer enforces body-frame input during self_optimize."""
    from mobgap.consts import SF_SENSOR_COLS
    from mobgap.data import GaitDatasetFromData
    from mobgap.weartime.xgboost import WtdMegaritisXGBoostTrainer

    class _WearDataset(GaitDatasetFromData):
        @property
        def reference_weartime_(self) -> pd.DataFrame:
            return pd.DataFrame(
                {
                    "start": [0],
                    "end": [len(self.data_ss)],
                    "label": pd.Categorical(["wear"], categories=["wear", "uncertain"]),
                }
            )

    sensor_df = pd.DataFrame(np.random.default_rng(0).normal(size=(600, len(SF_SENSOR_COLS))), columns=SF_SENSOR_COLS)
    dataset = _WearDataset({"p1": {"LowerBack": sensor_df}}, 100.0)
    trainer = WtdMegaritisXGBoostTrainer(**WtdMegaritisXGBoostTrainer.PredefinedParameters.empty_oriented)

    with pytest.raises(AssertionError, match="body frame"):
        trainer.self_optimize(dataset)


def test_oriented_extractor_and_trainer_use_body_frame_when_both_frames_present() -> None:
    """When both sensor and body columns exist, oriented extraction and training must read body columns."""
    from mobgap.data import GaitDatasetFromData
    from mobgap.weartime.xgboost import WtdMegaritisXGBoostTrainer

    class _WearDataset(GaitDatasetFromData):
        @property
        def reference_weartime_(self) -> pd.DataFrame:
            return pd.DataFrame(
                {
                    "start": [0],
                    "end": [len(self.data_ss) // 2],
                    "label": pd.Categorical(["wear"], categories=["wear", "uncertain"]),
                }
            )

    n = 1200
    mixed_df = pd.DataFrame(
        {
            **{col: np.full(n, 23.0) for col in SF_SENSOR_COLS},
            **{col: np.full(n, 1.0) for col in BF_SENSOR_COLS},
        }
    )
    oriented = WtdMegaritisXGBoost(
        model_config=WearTimeModelConfig(100.0, 5.0, feature_names=("acc_is_mean", "gyr_ml_mean")),
        overlap=0.0,
    )
    feats = oriented.extract_features(mixed_df, sampling_rate_hz=100.0)
    assert_allclose(feats["acc_is_mean"].to_numpy(), 1.0)
    assert_allclose(feats["gyr_ml_mean"].to_numpy(), 1.0)

    seen_means: list[np.ndarray] = []

    class _RecordingClassifier(BaseEstimator):
        def fit(self, features: pd.DataFrame, _labels: np.ndarray) -> _RecordingClassifier:
            seen_means.append(features["acc_is_mean"].to_numpy())
            self.classes_ = np.array([0, 1])
            self.is_fitted_ = True
            return self

        def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
            return np.tile([0.5, 0.5], (len(features), 1))

    dataset = _WearDataset({"p1": {"LowerBack": mixed_df}}, 100.0)
    trainer = WtdMegaritisXGBoostTrainer(
        algo=oriented.clone().set_params(clf=_RecordingClassifier()),
        training_overlap=0.0,
    )
    trainer.self_optimize(dataset)
    assert seen_means
    assert_allclose(seen_means[0], 1.0)


def test_trainer_rejects_contradictory_requires_body_frame_config() -> None:
    """self_optimize fails fast when requires_body_frame=False is paired with oriented features."""
    from mobgap.data import GaitDatasetFromData
    from mobgap.weartime.xgboost import WtdMegaritisXGBoostTrainer

    class _WearDataset(GaitDatasetFromData):
        @property
        def reference_weartime_(self) -> pd.DataFrame:
            return pd.DataFrame(
                {
                    "start": [0],
                    "end": [len(self.data_ss)],
                    "label": pd.Categorical(["wear"], categories=["wear", "uncertain"]),
                }
            )

    sensor_df = pd.DataFrame(np.zeros((600, len(SF_SENSOR_COLS))), columns=SF_SENSOR_COLS)
    dataset = _WearDataset({"p1": {"LowerBack": sensor_df}}, 100.0)
    bad_algo = WtdMegaritisXGBoost(
        model_config=WearTimeModelConfig(feature_names=("acc_pa_mean",), requires_body_frame=False)
    )
    trainer = WtdMegaritisXGBoostTrainer(algo=bad_algo)

    with pytest.raises(ValueError, match="requires_body_frame=False"):
        trainer.self_optimize(dataset)


def test_trainer_predefined_parameters_pair_matching_detectors() -> None:
    """Trainer presets always pair the matching untrained detector architecture."""
    from mobgap.weartime.xgboost import WtdMegaritisXGBoostTrainer

    for name in ("empty_xgboost", "sustain_weartime"):
        trainer = WtdMegaritisXGBoostTrainer(**getattr(WtdMegaritisXGBoostTrainer.PredefinedParameters, name))
        assert trainer.algo.is_orientation_invariant is True
        assert trainer.algo.requires_body_frame is False

    for name in ("empty_oriented", "sustain_weartime_oriented"):
        trainer = WtdMegaritisXGBoostTrainer(**getattr(WtdMegaritisXGBoostTrainer.PredefinedParameters, name))
        assert trainer.algo.is_orientation_invariant is False
        assert trainer.algo.requires_body_frame is True
