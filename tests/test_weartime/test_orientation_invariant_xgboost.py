from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation
from tpcp import Dataset
from tpcp.optimize import Optimize

pytest.importorskip("xgboost")

from mobgap.consts import BF_ACC_COLS, BF_GYR_COLS, BF_SENSOR_COLS
from mobgap.re_orientation.evaluation import MisorientedDataset
from mobgap.re_orientation.pipeline import REORIENTATION_ROTATIONS
from mobgap.utils.conversions import to_sensor_frame
from mobgap.utils.rotations import flip_dataset
from mobgap.weartime import WearTimeModelConfig
from mobgap.weartime.xgboost import WtdMegaritisXGBoost, WtdMegaritisXGBoostTrainer
from mobgap.weartime.xgboost._features import (
    FEATURE_ORDER_90PCT,
    FULL_FEATURE_ORDER,
    _feature_registry,
    extract_features_batched,
)
from mobgap.weartime.xgboost._orientation_invariant import ORIENTATION_INVARIANT_FEATURES


def _synthetic_day(seed: int = 0, duration_s: int = 60, sampling_rate_hz: float = 100.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_samples = int(duration_s * sampling_rate_hz)
    t = np.arange(n_samples, dtype=np.float64) / sampling_rate_hz
    half = n_samples // 2

    acc = np.zeros((n_samples, 3), dtype=np.float64)
    gyr = np.zeros((n_samples, 3), dtype=np.float64)

    # First half: active wear-like 3D motion + gravity on vertical axis.
    acc[:half, 0] = 9.81 + 1.4 * np.sin(2 * np.pi * 1.8 * t[:half]) + rng.normal(0, 0.2, half)
    acc[:half, 1] = 0.7 * np.cos(2 * np.pi * 0.9 * t[:half]) + rng.normal(0, 0.15, half)
    acc[:half, 2] = 0.5 * np.sin(2 * np.pi * 1.2 * t[:half] + 0.4) + rng.normal(0, 0.15, half)
    gyr[:half, 0] = 0.4 * np.sin(2 * np.pi * 1.1 * t[:half]) + rng.normal(0, 0.08, half)
    gyr[:half, 1] = 0.6 * np.cos(2 * np.pi * 1.7 * t[:half]) + rng.normal(0, 0.08, half)
    gyr[:half, 2] = 0.3 * np.sin(2 * np.pi * 0.6 * t[:half]) + rng.normal(0, 0.08, half)

    # Second half: stationary non-wear with tilted gravity + sensor noise.
    acc[half:, 0] = 6.9
    acc[half:, 1] = 5.1
    acc[half:, 2] = 4.9
    acc[half:] += rng.normal(0, 0.005, (n_samples - half, 3))
    gyr[half:] = rng.normal(0, 0.002, (n_samples - half, 3))

    index = pd.date_range("2026-01-01 08:00:00", periods=n_samples, freq="10ms", tz="Europe/London")
    return pd.DataFrame(np.hstack([acc, gyr]), index=index, columns=BF_SENSOR_COLS)


def _rotate_frame(data: pd.DataFrame, rotation: Rotation) -> pd.DataFrame:
    mat = rotation.as_matrix()
    out = data.copy()
    out[BF_ACC_COLS] = data[BF_ACC_COLS].to_numpy() @ mat.T
    out[BF_GYR_COLS] = data[BF_GYR_COLS].to_numpy() @ mat.T
    return out


class _ToyWearTimeDataset(Dataset):
    def __init__(self, recordings: list[pd.DataFrame], *, groupby_cols=None, subset_index=None) -> None:
        self.recordings = recordings
        super().__init__(groupby_cols=groupby_cols, subset_index=subset_index)

    def create_index(self) -> pd.DataFrame:
        return pd.DataFrame({"participant_id": [f"p{i}" for i in range(len(self.recordings))]})

    @property
    def data_ss(self) -> pd.DataFrame:
        self.assert_is_single(None, "data_ss")
        idx = int(self.index.index[0])
        return to_sensor_frame(self.recordings[idx])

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

    @property
    def reference_nonwear_(self) -> pd.DataFrame:
        n = len(self.data_ss)
        return pd.DataFrame(
            {
                "start": [n // 2],
                "end": [n],
                "duration": [n - n // 2],
                "duration_s": [(n - n // 2) / self.sampling_rate_hz],
            }
        ).rename_axis("nonwear_id")


class TestInvariantXGBoost:
    def test_feature_count_and_uniqueness(self) -> None:
        assert len(ORIENTATION_INVARIANT_FEATURES) == 74
        assert len(set(ORIENTATION_INVARIANT_FEATURES)) == 74

    @pytest.mark.parametrize(
        "rotation",
        [
            *REORIENTATION_ROTATIONS.values(),
            Rotation.from_euler("xyz", [37.0, -53.0, 129.0], degrees=True),
        ],
    )
    def test_features_exact_so3_invariance(self, rotation: Rotation) -> None:
        data = _synthetic_day(seed=7, duration_s=20)
        detector = WtdMegaritisXGBoost(**WtdMegaritisXGBoost.PredefinedParameters.empty_orientation_invariant)
        base = detector.extract_features(data, sampling_rate_hz=100.0)
        rotated = detector.extract_features(_rotate_frame(data, rotation), sampling_rate_hz=100.0)
        assert list(base.columns) == list(ORIENTATION_INVARIANT_FEATURES)
        np.testing.assert_allclose(base.to_numpy(), rotated.to_numpy(), rtol=1e-5, atol=1e-5)

    def test_constant_gravity_stationary_window_is_invariant(self) -> None:
        n_samples = 1000
        index = pd.date_range("2026-01-01", periods=n_samples, freq="10ms", tz="Europe/London")
        data = pd.DataFrame(np.zeros((n_samples, 6)), index=index, columns=BF_SENSOR_COLS)
        data["acc_is"] = 9.81
        detector = WtdMegaritisXGBoost(**WtdMegaritisXGBoost.PredefinedParameters.empty_orientation_invariant)
        base = detector.extract_features(data, sampling_rate_hz=100.0)
        oblique = Rotation.from_euler("xyz", [41.0, 62.0, -28.0], degrees=True)
        rotated = detector.extract_features(_rotate_frame(data, oblique), sampling_rate_hz=100.0)
        assert np.isfinite(base.to_numpy()).all()
        np.testing.assert_allclose(base.to_numpy(), rotated.to_numpy(), rtol=1e-6, atol=1e-6)

    def test_train_and_detect_end_to_end_rotation_invariance(self) -> None:
        ds = _ToyWearTimeDataset([_synthetic_day(seed=1, duration_s=40), _synthetic_day(seed=2, duration_s=40)])
        trainer = WtdMegaritisXGBoostTrainer(
            **WtdMegaritisXGBoostTrainer.PredefinedParameters.empty_orientation_invariant
        )
        trainer = trainer.set_params(algo__clf__n_estimators=20, algo__clf__max_depth=3)
        fitted = Optimize(trainer).optimize(ds).optimized_pipeline_
        detector = fitted.algo

        test_day = _synthetic_day(seed=99, duration_s=40)
        ref = detector.clone().detect(test_day, sampling_rate_hz=100.0)
        for label, rot in REORIENTATION_ROTATIONS.items():
            rot_day = flip_dataset(test_day, rot)
            out = detector.clone().detect(rot_day, sampling_rate_hz=100.0)
            np.testing.assert_allclose(out.window_probabilities_, ref.window_probabilities_, rtol=0, atol=1e-6)
            pd.testing.assert_frame_equal(out.weartime_list_, ref.weartime_list_, obj=label)

    def test_reordered_subset_matches_full_extraction(self) -> None:
        data = _synthetic_day(seed=3, duration_s=20)
        full_det = WtdMegaritisXGBoost(**WtdMegaritisXGBoost.PredefinedParameters.empty_orientation_invariant)
        full_feats = full_det.extract_features(data, sampling_rate_hz=100.0)

        subset = (
            ORIENTATION_INVARIANT_FEATURES[50],
            ORIENTATION_INVARIANT_FEATURES[0],
            ORIENTATION_INVARIANT_FEATURES[35],
            ORIENTATION_INVARIANT_FEATURES[-1],
        )
        sub_cfg = full_det.model_config.__class__(feature_names=subset)
        sub_det = WtdMegaritisXGBoost(
            **{**WtdMegaritisXGBoost.PredefinedParameters.empty_orientation_invariant, "model_config": sub_cfg}
        )
        sub_feats = sub_det.extract_features(data, sampling_rate_hz=100.0)
        pd.testing.assert_frame_equal(sub_feats, full_feats.loc[:, list(subset)])

    def test_misoriented_dataset_forwards_weartime_references(self) -> None:
        ds = _ToyWearTimeDataset([_synthetic_day(seed=4, duration_s=20)])
        wrapped = MisorientedDataset(wrapped_dataset=ds, orientations=["identity", "pa_flipped__rot_pa_180"])
        assert len(wrapped) == 2
        for dp in wrapped:
            pd.testing.assert_frame_equal(dp.reference_weartime_, ds[0].reference_weartime_)
            pd.testing.assert_frame_equal(dp.reference_nonwear_, ds[0].reference_nonwear_)

    def test_invariant_search_preset_has_expected_keys(self) -> None:
        preset = WtdMegaritisXGBoostTrainer.HyperparameterSearchPresets.sustain_weartime_orientation_invariant
        assert "create_search_space" in preset
        assert preset["n_trials"] == 50

    def test_packaged_orientation_invariant_preset_loads_and_is_rotation_invariant(self) -> None:
        detector = WtdMegaritisXGBoost(
            **WtdMegaritisXGBoost.PredefinedParameters.sustain_weartime_orientation_invariant
        )
        assert list(detector.model_config.feature_names) == list(ORIENTATION_INVARIANT_FEATURES)
        assert detector.model_config.sampling_rate_hz == 100.0
        training_params = WtdMegaritisXGBoostTrainer.PredefinedParameters.sustain_weartime_orientation_invariant
        assert training_params["training_overlap"] == 0.75

        test_day = _synthetic_day(seed=17, duration_s=30)
        ref = detector.clone().detect(test_day, sampling_rate_hz=100.0)
        assert len(ref.window_probabilities_) > 0
        for label, rot in REORIENTATION_ROTATIONS.items():
            out = detector.clone().detect(flip_dataset(test_day, rot), sampling_rate_hz=100.0)
            np.testing.assert_allclose(out.window_probabilities_, ref.window_probabilities_, rtol=0, atol=1e-6)
            pd.testing.assert_frame_equal(out.weartime_list_, ref.weartime_list_, obj=label)

    @pytest.mark.parametrize(
        "mixed_features",
        [
            ("acc_pa_mean", "rot3d_acc_3d_psd_total", "pw_acc_norm_mean", "gyr_ml_spectral_centroid"),
            ("gyr_norm_range", "rot3d_gyr_3d_spectral_centroid", "acc_pa_mean", "pw_gyr_norm_mean"),
        ],
    )
    def test_mixed_oriented_and_invariant_features_extract_and_train(self, mixed_features: tuple[str, ...]) -> None:
        data = _synthetic_day(seed=11, duration_s=20)
        full_oriented = WtdMegaritisXGBoost(
            **{
                **WtdMegaritisXGBoost.PredefinedParameters.empty_xgboost,
                "model_config": WearTimeModelConfig(feature_names=tuple(FULL_FEATURE_ORDER)),
            }
        ).extract_features(data, sampling_rate_hz=100.0)
        full_inv = WtdMegaritisXGBoost(
            **WtdMegaritisXGBoost.PredefinedParameters.empty_orientation_invariant
        ).extract_features(data, sampling_rate_hz=100.0)

        mixed_det = WtdMegaritisXGBoost(
            **{
                **WtdMegaritisXGBoost.PredefinedParameters.empty_xgboost,
                "model_config": WearTimeModelConfig(feature_names=mixed_features),
            }
        )
        with pytest.warns(UserWarning, match="Selected a subset of batched feature group"):
            mixed = mixed_det.extract_features(data, sampling_rate_hz=100.0)

        assert tuple(mixed.columns) == mixed_features
        expected = pd.concat([full_oriented, full_inv], axis=1).loc[:, list(mixed_features)]
        pd.testing.assert_frame_equal(mixed, expected)

        ds = _ToyWearTimeDataset([_synthetic_day(seed=12, duration_s=30), _synthetic_day(seed=13, duration_s=30)])
        trainer = WtdMegaritisXGBoostTrainer(algo=mixed_det).set_params(
            algo__clf__n_estimators=10, algo__clf__max_depth=2
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            fitted = Optimize(trainer).optimize(ds).optimized_pipeline_
            out = fitted.algo.clone().detect(data, sampling_rate_hz=100.0)
        assert len(out.window_probabilities_) == len(mixed)

    def test_partial_group_warning_fires_once_per_recording_and_not_for_full_groups(self) -> None:
        data = _synthetic_day(seed=14, duration_s=20)
        subset = ("acc_pa_mean", "rot3d_acc_3d_psd_total")
        det = WtdMegaritisXGBoost(
            **{
                **WtdMegaritisXGBoost.PredefinedParameters.empty_xgboost,
                "model_config": WearTimeModelConfig(feature_names=subset),
                "window_chunk_size": 2,
            }
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            feats = det.extract_features(data, sampling_rate_hz=100.0)
        assert len(feats) > 4
        subset_warnings = [w for w in caught if "Selected a subset of batched feature group" in str(w.message)]
        assert len(subset_warnings) == 1
        assert "1/11 from 'acc_pa_time'" in str(subset_warnings[0].message)
        assert "1/16 from 'rot3d_acc_spectral'" in str(subset_warnings[0].message)

        for full_set in (tuple(FEATURE_ORDER_90PCT), tuple(FULL_FEATURE_ORDER), ORIENTATION_INVARIANT_FEATURES):
            full_det = WtdMegaritisXGBoost(
                **{
                    **WtdMegaritisXGBoost.PredefinedParameters.empty_xgboost,
                    "model_config": WearTimeModelConfig(feature_names=full_set),
                }
            )
            with warnings.catch_warnings(record=True) as full_caught:
                warnings.simplefilter("always")
                full_det.extract_features(data, sampling_rate_hz=100.0)
            assert not [w for w in full_caught if "Selected a subset of batched feature group" in str(w.message)]

    def test_declarative_registry_covers_all_features_without_overlap(self) -> None:
        all_groups, feature_to_group = _feature_registry()
        total_group_features = sum(len(group.features) for group in all_groups)
        expected = set(FULL_FEATURE_ORDER) | set(ORIENTATION_INVARIANT_FEATURES)
        assert total_group_features == len(expected)
        assert set(feature_to_group) == expected

    def test_unknown_feature_name_raises_value_error(self) -> None:
        data = _synthetic_day(seed=15, duration_s=10)
        windows = np.array([[0, 500]])
        with pytest.raises(ValueError, match="Unsupported XGBoost feature"):
            extract_features_batched(data, windows, feature_names=("acc_pa_mean", "does_not_exist"))
