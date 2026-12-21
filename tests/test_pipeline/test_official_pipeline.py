import gc
import weakref
from enum import IntEnum
from typing import Any, Self

import numpy as np
import pandas as pd
import pytest
from tpcp.testing import TestAlgorithmMixin

from mobgap.consts import BF_SENSOR_COLS, SF_SENSOR_COLS
from mobgap.data import GaitDatasetFromData, LabExampleDataset
from mobgap.gait_sequences.base import BaseGsDetector
from mobgap.initial_contacts.base import BaseIcDetector
from mobgap.laterality import LrcBenMansour
from mobgap.laterality.base import BaseLRClassifier
from mobgap.pipeline import (
    GenericMobilisedPipeline,
    MobilisedPipelineHealthy,
    MobilisedPipelineImpaired,
    MobilisedPipelineUniversal,
)
from mobgap.re_orientation import ReorientationMethodDM
from mobgap.re_orientation.base import BaseReorientationCorrector
from mobgap.stride_length.base import BaseSlCalculator
from mobgap.utils.df_operations import flatten_multiindex
from mobgap.utils.per_second import create_sec_grid
from mobgap.wba import StrideSelection, WbAssembly


class _EmptyGsDetector(BaseGsDetector):
    def detect(self, data, **kwargs):
        self.gs_list_ = pd.DataFrame(columns=["start", "end"]).rename_axis("gs_id")
        return self


class _OrientationCorrection(IntEnum):
    ALIGNED = 1
    FLIPPED = -1


class _FullRecordingGsDetector(BaseGsDetector):
    def detect(self, data: pd.DataFrame, *, sampling_rate_hz: float, **_kwargs: Any) -> Self:
        del sampling_rate_hz
        self.data_columns_ = tuple(data.columns)
        self.gs_list_ = pd.DataFrame({"start": [0], "end": [len(data)]}).rename_axis("gs_id")
        return self


class _SensorToBodyFrameReorientation(BaseReorientationCorrector[None]):
    def detect_correct(self, data: pd.DataFrame, *, sampling_rate_hz: float, **_kwargs: Any) -> Self:
        del sampling_rate_hz
        self.input_columns_ = tuple(data.columns)
        from mobgap.utils.conversions import to_body_frame

        self.corrected_data_ = to_body_frame(data)
        self.correction_ = None
        self.correction_applied_ = False
        return self


class _EmptyIcDetector(BaseIcDetector):
    def detect(self, _data: pd.DataFrame, *, sampling_rate_hz: float, **_kwargs: Any) -> Self:
        del sampling_rate_hz
        self.ic_list_ = pd.DataFrame({"ic": pd.Series(dtype="int64")}).rename_axis("step_id")
        return self


class _FixedIcDetector(BaseIcDetector):
    def detect(self, _data: pd.DataFrame, *, sampling_rate_hz: float, **_kwargs: Any) -> Self:
        del sampling_rate_hz
        self.ic_list_ = pd.DataFrame({"ic": [50, 150, 250]}).rename_axis("step_id")
        return self


class _PassthroughLrc(BaseLRClassifier):
    def predict(self, _data: pd.DataFrame, ic_list: pd.DataFrame, *, sampling_rate_hz: float, **_kwargs: Any) -> Self:
        del sampling_rate_hz
        self.ic_lr_list_ = ic_list.copy()
        self.ic_lr_list_["lr_label"] = pd.Series(
            pd.Categorical(["left"] * len(ic_list), categories=["left", "right"]),
            index=ic_list.index,
        )
        return self


class _MeanAccIsSlCalculator(BaseSlCalculator):
    def calculate(
        self, data: pd.DataFrame, initial_contacts: pd.DataFrame, *, sampling_rate_hz: float, **_kwargs: Any
    ) -> Self:
        self.data = data
        self.initial_contacts = initial_contacts
        self.sampling_rate_hz = sampling_rate_hz
        self.stride_length_per_sec_ = create_sec_grid(len(data), sampling_rate_hz=sampling_rate_hz).assign(
            stride_length_m=float(data["acc_is"].mean())
        )
        return self


def _sensor_frame_test_dataset(*, assume_single_sensor_aligned_to_body_frame: bool = False) -> GaitDatasetFromData:
    sensor_data = pd.DataFrame(
        {
            "acc_x": 9.81,
            "acc_y": 1.0,
            "acc_z": 2.0,
            "gyr_x": 0.0,
            "gyr_y": 0.0,
            "gyr_z": 0.0,
        },
        index=range(300),
    )[SF_SENSOR_COLS]
    return GaitDatasetFromData(
        {"test": {"LowerBack": sensor_data}},
        100.0,
        _participant_metadata={"test": {"height_m": 1.7, "sensor_height_m": 1.0, "cohort": "HA"}},
        _recording_metadata={"test": {"measurement_condition": "laboratory"}},
        assume_single_sensor_aligned_to_body_frame=assume_single_sensor_aligned_to_body_frame,
    )[0]


def _body_frame_test_dataset() -> GaitDatasetFromData:
    return _sensor_frame_test_dataset(assume_single_sensor_aligned_to_body_frame=True)


def _minimal_pipeline(**overrides: Any) -> GenericMobilisedPipeline:
    params = dict(GenericMobilisedPipeline.PredefinedParameters.regular_walking)
    params.update(
        {
            "gait_sequence_detection": _FullRecordingGsDetector(),
            "initial_contact_detection": _FixedIcDetector(),
            "laterality_classification": _PassthroughLrc(),
            "cadence_calculation": None,
            "stride_length_calculation": _MeanAccIsSlCalculator(),
            "walking_speed_calculation": None,
            "turn_detection": None,
            "stride_selection": StrideSelection(rules=None, incompatible_rules="raise"),
            "wba": WbAssembly(rules=None),
            "dmo_thresholds": None,
            "dmo_aggregation": None,
        }
    )
    params.update(overrides)
    return GenericMobilisedPipeline(**params)


class TestMetaBaseMobilisedPipeline(TestAlgorithmMixin):
    __test__ = True

    ALGORITHM_CLASS = GenericMobilisedPipeline
    ONLY_DEFAULT_PARAMS = False

    @pytest.fixture
    def after_action_instance(self):
        return self.ALGORITHM_CLASS(**self.ALGORITHM_CLASS.PredefinedParameters.regular_walking).run(
            LabExampleDataset()[0]
        )


class TestMetaMobilisedPipelineHealth(TestAlgorithmMixin):
    __test__ = True

    ALGORITHM_CLASS = MobilisedPipelineHealthy

    @pytest.fixture
    def after_action_instance(self):
        return self.ALGORITHM_CLASS().run(LabExampleDataset()[0])


class TestMetaMobilisedPipelineImpaired(TestAlgorithmMixin):
    __test__ = True

    ALGORITHM_CLASS = MobilisedPipelineImpaired

    @pytest.fixture
    def after_action_instance(self):
        return self.ALGORITHM_CLASS().run(LabExampleDataset()[0])


class TestMetaMobilisedMetaPipeline(TestAlgorithmMixin):
    __test__ = True

    ALGORITHM_CLASS = MobilisedPipelineUniversal

    @pytest.fixture
    def after_action_instance(self):
        return self.ALGORITHM_CLASS().run(LabExampleDataset()[0])


class TestFullPipelineRegression:
    @pytest.mark.parametrize("pipeline", [MobilisedPipelineHealthy, MobilisedPipelineImpaired])
    def test_full_pipeline(self, pipeline, snapshot):
        # Test the full pipeline with a sample dataset (note, that this is really short, and does not cover all edge
        # cases, the pipeline is ready to handle)
        dataset = LabExampleDataset(reference_system="INDIP").get_subset(
            cohort="MS", participant_id="001", test="Test11", trial="Trial1"
        )
        result = pipeline().run(dataset)

        turn_columns = ["n_turns", "n_overlapping_turns", "turning_percentage"]
        pd.testing.assert_frame_equal(
            result.wba_.wb_meta_parameters_[turn_columns], result.per_wb_parameters_[turn_columns]
        )
        assert result.gs_list_.index.names == ["gs_group_id", "gs_id"]
        assert result.raw_ic_list_.index.names == ["gs_group_id", "gs_id", "step_id"]
        assert result.raw_turn_list_.index.names == ["gs_group_id", "gs_id", "turn_id"]
        assert result.raw_per_stride_parameters_.index.names == ["gs_group_id", "gs_id", "s_id"]
        assert result.raw_per_sec_parameters_.index.names == ["gs_group_id", "gs_id", "r_gs_id", "sec_id"]
        strides = result.per_stride_parameters_
        assert all(isinstance(key, tuple) and key in result.gs_list_.index for key in strides.original_gs_id)
        # Compare the original detector IDs and all gait parameters with the published layout.
        snapshot.assert_match(
            strides.assign(original_gs_id=strides.original_gs_id.str[1]), name="per_stride_parameters"
        )
        snapshot.assert_match(result.per_wb_parameters_.drop(columns="rule_obj"), name="per_wb_parameters")
        snapshot.assert_match(flatten_multiindex(result.aggregated_parameters_), name="aggregated_parameters")


class TestFullPipelineEdgeCases:
    @pytest.mark.parametrize("run_first", [False, True])
    def test_disabled_aggregation_clears_previous_aggregator(self, run_first):
        dataset = LabExampleDataset(reference_system="INDIP").get_subset(
            cohort="MS", participant_id="001", test="Test11", trial="Trial1"
        )
        pipeline = MobilisedPipelineImpaired()
        if run_first:
            pipeline.run(dataset)
            assert pipeline.dmo_aggregation_ is not None
        pipeline.set_params(dmo_aggregation=None).run(dataset)
        assert pipeline.aggregated_parameters_ is None
        assert pipeline.dmo_aggregation_ is None

    def test_acceleration_only_pipeline_with_acceleration_based_algorithms(self) -> None:
        from mobgap.consts import BF_ACC_COLS

        example = LabExampleDataset().get_subset(cohort="HA", participant_id="001", test="Test5", trial="Trial2")
        dataset = GaitDatasetFromData(
            {"test": {"LowerBack": example.data_ss[BF_ACC_COLS]}},
            example.sampling_rate_hz,
            _participant_metadata={"test": example.participant_metadata},
            _recording_metadata={"test": example.recording_metadata},
            assume_single_sensor_aligned_to_body_frame=True,
        )[0]
        pipeline = GenericMobilisedPipeline(
            **(
                GenericMobilisedPipeline.PredefinedParameters.regular_walking
                | {"laterality_classification": LrcBenMansour(), "turn_detection": None}
            )
        )

        result = pipeline.run(dataset)

        assert not result.gs_list_.empty
        assert not result.raw_ic_list_.empty
        assert not result.raw_per_sec_parameters_.empty
        assert list(result.iter_preprocessed_gs_groups(intersections=result.raw_turn_list_)) == []
        assert {"n_turns", "n_overlapping_turns", "turning_percentage"}.isdisjoint(result.per_wb_parameters_)
        assert {"n_turns", "n_overlapping_turns", "turning_percentage"}.isdisjoint(
            result.aggregated_parameters_.columns.get_level_values("measure")
        )

    def test_no_gait_sequences_with_turn_detection(self):
        result = MobilisedPipelineImpaired(gait_sequence_detection=_EmptyGsDetector()).run(LabExampleDataset()[0])
        assert result.raw_turn_list_.empty
        retained = result.gs_iterator_.results_
        pd.testing.assert_frame_equal(retained.ic_list, result.raw_ic_list_)
        pd.testing.assert_frame_equal(retained.turn_list, result.raw_turn_list_)
        assert retained.cadence_per_sec.index.names == result.raw_per_sec_parameters_.index.names
        assert list(result.iter_preprocessed_gs_groups()) == []
        assert list(result.iter_preprocessed_gs_groups(intersections=result.per_wb_parameters_)) == []
        assert list(result.iter_preprocessed_gs_groups(intersections=result.raw_turn_list_)) == []
        assert result.per_wb_parameters_[["n_turns", "n_overlapping_turns", "turning_percentage"]].empty
        row = result.aggregated_parameters_.loc["all_wbs"]
        assert row["wb_all", "n_turns", "sum"] == row["wb_all", "n_overlapping_turns", "sum"] == 0
        assert pd.isna(row["wb_all", "turning_percentage", "weighted_mean"])

    def test_without_per_gs_reorientation_gsd_receives_body_frame_data(self) -> None:
        dataset = _body_frame_test_dataset()
        pipeline = _minimal_pipeline().run(dataset)

        assert pipeline.gait_sequence_detection_.data_columns_ == tuple(BF_SENSOR_COLS)
        pd.testing.assert_frame_equal(pipeline.preprocessed_data_per_gs_group_[0], dataset.data_ss)

    def test_without_per_gs_reorientation_rejects_sensor_frame_data(self) -> None:
        with pytest.raises(ValueError, match="assume_single_sensor_aligned_to_body_frame=True"):
            _minimal_pipeline().run(_sensor_frame_test_dataset())

    def test_with_per_gs_reorientation_rejects_body_frame_data(self) -> None:
        with pytest.raises(ValueError, match="assume_single_sensor_aligned_to_body_frame=False"):
            _minimal_pipeline(per_gs_reorientation=_SensorToBodyFrameReorientation()).run(_body_frame_test_dataset())

    def test_per_gs_reorientation_keeps_gsd_in_sensor_frame_and_downstream_data_in_body_frame(self) -> None:
        pipeline = _minimal_pipeline(per_gs_reorientation=_SensorToBodyFrameReorientation()).run(
            _sensor_frame_test_dataset()
        )

        assert pipeline.gait_sequence_detection_.data_columns_ == tuple(SF_SENSOR_COLS)
        assert pipeline.gs_list_.loc[(0, 0), "orientation"] is None
        assert not pipeline.gs_list_.loc[(0, 0), "correction_applied"]
        assert pipeline.raw_per_sec_parameters_["stride_length_m"].iloc[0] == pytest.approx(9.81)

    @pytest.mark.parametrize("retain", [True, False])
    def test_gs_list_exposes_correction_regardless_of_intermediate_retention(self, retain):
        from scipy.spatial.transform import Rotation

        from mobgap.utils.conversions import to_body_frame
        from mobgap.utils.rotations import flip_dataset

        nominal = _sensor_frame_test_dataset()
        rotated = flip_dataset(nominal.data_ss, Rotation.from_euler("z", 90, degrees=True))
        dataset = GaitDatasetFromData(
            {"test": {"LowerBack": rotated}},
            100.0,
            _participant_metadata={"test": nominal.participant_metadata},
            _recording_metadata={"test": nominal.recording_metadata},
        )[0]
        pipeline = _minimal_pipeline(
            per_gs_reorientation=ReorientationMethodDM(
                correction_mode="trust_gravity", pa_direction_detection_error_type="ignore"
            ),
            retain_intermediate_results=retain,
        ).run(dataset)

        assert pipeline.gs_list_.loc[(0, 0), "correction_applied"]
        correction = pipeline.gs_list_.loc[(0, 0), "orientation"]
        assert correction[0].approx_equal(Rotation.from_euler("z", -90, degrees=True))
        assert correction[1].approx_equal(Rotation.identity())
        pd.testing.assert_frame_equal(
            pipeline.gs_list_[["start", "end"]].droplevel("gs_group_id"),
            pd.DataFrame({"start": [0], "end": [300]}).rename_axis("gs_id"),
        )
        assert hasattr(pipeline, "gs_iterator_") is retain
        if retain:
            pd.testing.assert_frame_equal(pipeline.preprocessed_data_per_gs_group_[0], to_body_frame(nominal.data_ss))
            assert pipeline.gait_sequence_detection_.gs_list_.columns.tolist() == ["start", "end"]
        else:
            assert not hasattr(pipeline, "preprocessed_data_per_gs_group_")

    @pytest.mark.parametrize("column_ids", [False, True])
    @pytest.mark.parametrize("retain", [True, False])
    def test_gs_corrections_keep_original_identifiers_and_recording_intervals(self, column_ids, retain):
        from scipy.spatial.transform import Rotation

        from mobgap.utils.conversions import to_body_frame
        from mobgap.utils.rotations import flip_dataset

        class SplitGsDetector(BaseGsDetector):
            def detect(self, data, *, sampling_rate_hz, **kwargs):
                self.gs_list_ = pd.DataFrame(
                    {"start": [0, 150], "end": [149, 300]}, index=pd.Index([42, 7], name="gs_id")
                )
                if column_ids:
                    self.gs_list_ = self.gs_list_.reset_index().set_axis(pd.Index([7, 42], name="detector_row"))
                return self

        nominal = _sensor_frame_test_dataset()
        data = pd.concat(
            [
                nominal.data_ss.iloc[:150],
                flip_dataset(nominal.data_ss.iloc[150:], Rotation.from_euler("z", 90, degrees=True)),
            ]
        )
        dataset = GaitDatasetFromData(
            {"test": {"LowerBack": data}},
            100.0,
            _participant_metadata={"test": nominal.participant_metadata},
            _recording_metadata={"test": nominal.recording_metadata},
        )[0]
        pipeline = _minimal_pipeline(
            gait_sequence_detection=SplitGsDetector(),
            gs_group_max_gap_s=0,
            initial_contact_detection=_EmptyIcDetector(),
            per_gs_reorientation=ReorientationMethodDM(pa_direction_detection_error_type="ignore"),
            retain_intermediate_results=retain,
        ).run(dataset)

        if retain:
            windows = list(pipeline.iter_preprocessed_gs_groups())
            assert [gs.id for gs, _ in windows] == [0, 1]
            assert windows[1].data is pipeline.preprocessed_data_per_gs_group_[1]
            query = pd.DataFrame({"start": [160], "end": [200]}, index=["query"])
            [(region, window)] = pipeline.iter_preprocessed_gs_groups(intersections=query)
            assert (region.id, region.start, region.end) == ("query", 160, 200)
            pd.testing.assert_frame_equal(window, to_body_frame(nominal.data_ss.iloc[160:200]))
            with pytest.raises(ValueError, match="Overlapping GS group IDs.*0, 1"):
                list(pipeline.iter_preprocessed_gs_groups(intersections=query.assign(start=140)))
            assert list(pipeline.preprocessed_data_per_gs_group_) == [0, 1]
            pd.testing.assert_frame_equal(
                pipeline.preprocessed_data_per_gs_group_[1], to_body_frame(nominal.data_ss.iloc[150:])
            )
        expected_index = pd.MultiIndex.from_tuples([(0, 42), (1, 7)], names=["gs_group_id", "gs_id"])
        pd.testing.assert_index_equal(pipeline.gs_list_.index, expected_index)
        assert pipeline.gs_list_.correction_applied.tolist() == [False, True]
        assert pipeline.gs_list_.orientation.iloc[0][0].approx_equal(Rotation.identity())
        assert pipeline.gs_list_.orientation.iloc[1][0].approx_equal(Rotation.from_euler("z", -90, degrees=True))
        # Disabling correction removes its metadata and keeps the grouped index.
        pipeline.set_params(per_gs_reorientation=None).run(
            dataset.clone().set_params(assume_single_sensor_aligned_to_body_frame=True)
        )
        assert pipeline.gs_list_.columns.tolist() == ["start", "end"]

    @pytest.mark.parametrize("retain", [True, False])
    @pytest.mark.parametrize("scalar_kind", ["enum", "large_int"])
    def test_gs_list_preserves_opaque_scalar_correction_types(self, retain, scalar_kind):
        from mobgap.utils.conversions import to_body_frame

        corrections = (
            [_OrientationCorrection.ALIGNED, _OrientationCorrection.FLIPPED]
            if scalar_kind == "enum"
            else [-1, 2**63 + 1]
        )

        class TwoGsDetector(BaseGsDetector):
            def detect(self, data, *, sampling_rate_hz, **kwargs):
                self.gs_list_ = pd.DataFrame({"start": [0, 150], "end": [149, 300]}).rename_axis("gs_id")
                return self

        class ScalarCorrector(BaseReorientationCorrector):
            def detect_correct(self, data, *, sampling_rate_hz, **kwargs):
                self.correction_ = corrections[int(data.index[0] >= 150)]
                self.correction_applied_ = data.index[0] >= 150
                self.corrected_data_ = to_body_frame(data)
                if self.correction_applied_:
                    self.corrected_data_[["acc_ml", "acc_pa", "gyr_ml", "gyr_pa"]] *= -1
                return self

        dataset = _sensor_frame_test_dataset()
        pipeline = _minimal_pipeline(
            gait_sequence_detection=TwoGsDetector(),
            gs_group_max_gap_s=0,
            initial_contact_detection=_EmptyIcDetector(),
            per_gs_reorientation=ScalarCorrector(),
            retain_intermediate_results=retain,
        ).run(dataset)
        for gs_id, expected_correction in enumerate(corrections):
            correction = pipeline.gs_list_.loc[(gs_id, gs_id), "orientation"]
            assert correction == expected_correction
            if scalar_kind == "enum":
                assert correction is expected_correction

    def test_empty_gs_list_retains_reorientation_schema(self):
        class NoGsDetector(BaseGsDetector):
            def detect(self, data, *, sampling_rate_hz, **kwargs):
                self.gs_list_ = pd.DataFrame(
                    {"start": pd.Series(dtype="int64"), "end": pd.Series(dtype="int64")}
                ).rename_axis("gs_id")
                return self

        pipeline = _minimal_pipeline(
            gait_sequence_detection=NoGsDetector(),
            per_gs_reorientation=ReorientationMethodDM(),
            retain_intermediate_results=False,
        ).run(_sensor_frame_test_dataset())
        expected = pd.DataFrame(
            {
                "start": pd.Series(dtype="int64"),
                "end": pd.Series(dtype="int64"),
                "orientation": pd.Series(dtype=object),
                "correction_applied": pd.Series(dtype=bool),
            }
        ).rename_axis("gs_id")
        pd.testing.assert_frame_equal(pipeline.gs_list_.droplevel("gs_group_id"), expected)

    def test_healthy_pipeline_with_per_gs_reorientation_fails_because_gsd_iluz_requires_body_frame(self) -> None:
        trial = LabExampleDataset().get_subset(cohort="HA", participant_id="001", test="Test5", trial="Trial2")[0]
        dataset = GaitDatasetFromData(
            {"trial": trial.data},
            trial.sampling_rate_hz,
            _participant_metadata={"trial": trial.participant_metadata},
            _recording_metadata={"trial": trial.recording_metadata},
        )[0]

        with pytest.raises(AssertionError, match="no valid imu data in the body frame"):
            MobilisedPipelineHealthy(per_gs_reorientation=ReorientationMethodDM()).run(dataset)

    def test_impaired_pipeline_handles_no_detected_ics(self):
        dataset = LabExampleDataset(reference_system="INDIP").get_subset(
            cohort="MS", participant_id="001", test="Test11", trial="Trial1"
        )

        result = MobilisedPipelineImpaired(
            initial_contact_detection=_EmptyIcDetector(),
            laterality_classification=_PassthroughLrc(),
        ).run(dataset)

        assert result.raw_ic_list_.empty
        assert result.raw_per_sec_parameters_.empty
        retained = result.gs_iterator_.results_
        for frame in (retained.cadence_per_sec, retained.stride_length_per_sec, retained.walking_speed_per_sec):
            pd.testing.assert_frame_equal(frame, result.raw_per_sec_parameters_[frame.columns])
        assert list(result.raw_per_sec_parameters_.index.names) == ["gs_group_id", "gs_id", "r_gs_id", "sec_id"]
        assert list(result.raw_per_sec_parameters_.columns) == [
            "sec_start_samples",
            "sec_end_samples",
            "cadence_spm",
            "stride_length_m",
            "walking_speed_mps",
        ]
        assert result.raw_per_stride_parameters_.empty
        assert "sec_start_samples" not in result.raw_per_stride_parameters_.columns
        assert "sec_end_samples" not in result.raw_per_stride_parameters_.columns
        assert result.per_stride_parameters_.empty
        assert result.per_wb_parameters_.empty
        assert list(result.iter_preprocessed_gs_groups(intersections=result.per_wb_parameters_)) == []
        assert "n_turns" in result.per_wb_parameters_
        assert result.aggregated_parameters_["wb_all", "n_turns", "sum"].item() == 0

    def test_per_gs_reorientation_is_used_for_refined_gs_data(self) -> None:
        sensor_data = pd.DataFrame(
            {
                "acc_x": 0.0,
                "acc_y": 9.81,
                "acc_z": 1.0,
                "gyr_x": 0.0,
                "gyr_y": 0.0,
                "gyr_z": 0.0,
            },
            index=range(300),
        )[SF_SENSOR_COLS]
        gs_list = pd.DataFrame({"start": [0], "end": [len(sensor_data)]}).rename_axis("gs_id")
        pipeline = GenericMobilisedPipeline(
            **(
                GenericMobilisedPipeline.PredefinedParameters.regular_walking
                | {
                    "per_gs_reorientation": ReorientationMethodDM(
                        correction_mode="full", pa_direction_detection_error_type="ignore"
                    ),
                    "initial_contact_detection": _FixedIcDetector(),
                    "laterality_classification": _PassthroughLrc(),
                    "cadence_calculation": None,
                    "stride_length_calculation": _MeanAccIsSlCalculator(),
                    "walking_speed_calculation": None,
                    "turn_detection": None,
                    "dmo_thresholds": None,
                    "dmo_aggregation": None,
                }
            )
        )

        result = pipeline._run_per_gs(gs_list, sensor_data, {"sampling_rate_hz": 100.0}).results_

        assert result.reorientation_result[0].family == "ml_up"
        assert result.stride_length_per_sec["stride_length_m"].iloc[0] == pytest.approx(9.81)


class TestIterPreprocessedGsGroups:
    @pytest.fixture
    def pipeline(self):
        return _minimal_pipeline(retain_intermediate_results=True).run(_body_frame_test_dataset())

    def test_group_preprocessing_preserves_gs_and_includes_gap(self):
        calls = []
        contact_inputs = []

        class NearbySequences(BaseGsDetector):
            def detect(self, data, **kwargs):
                self.gs_list_ = pd.DataFrame(
                    {"start": [10, 70, 131], "end": [50, 110, 180], "wb_id": [1, 2, 3]},
                    index=pd.Index([42, 7, 9], name="gs_id"),
                )
                return self

        class Corrector(_SensorToBodyFrameReorientation):
            def detect_correct(self, data, **kwargs):
                calls.append(data.index.tolist())
                super().detect_correct(data, **kwargs)
                self.corrected_data_["acc_is"] = np.arange(len(data))
                self.correction_ = data.index[0]
                return self

        class Contacts(BaseIcDetector):
            def detect(self, data, **kwargs):
                contact_inputs.append((data.index[0], data.acc_is.tolist()))
                self.ic_list_ = pd.DataFrame({"ic": [len(data) - 1]}).rename_axis("step_id")
                return self

        pipeline = _minimal_pipeline(
            gait_sequence_detection=NearbySequences(),
            per_gs_reorientation=Corrector(),
            initial_contact_detection=Contacts(),
            gs_group_max_gap_s=np.float32(0.2),
        ).run(_sensor_frame_test_dataset())
        assert calls == [list(range(10, 110)), list(range(131, 180))]
        assert contact_inputs == [(10, list(range(40))), (70, list(range(60, 100))), (131, list(range(49)))]
        assert pipeline.gs_list_.wb_id.tolist() == [1, 2, 3]
        assert pipeline.gs_list_.orientation.tolist() == [10, 10, 131]
        assert pipeline.gs_iterator_.results_.ic_list.index.tolist() == [(0, 42, 0), (0, 7, 0), (1, 9, 0)]
        assert pipeline.raw_ic_list_.ic.tolist() == [49, 109, 179]
        assert pipeline.raw_ic_list_.index.get_level_values("gs_id").tolist() == [42, 7, 9]
        assert pipeline.gs_group_list_.values.tolist() == [[10, 110], [131, 180]]
        assert [r.id for r, _ in pipeline.iter_preprocessed_gs_groups()] == [0, 1]
        bouts = pd.DataFrame({"start": [40], "end": [85]}, index=["wb"])
        [(region, signal)] = pipeline.iter_preprocessed_gs_groups(intersections=bouts)
        assert (region.id, region.start, region.end) == ("wb", 40, 85)
        assert signal.index.tolist() == list(range(40, 85))
        assert signal.acc_is.tolist() == list(range(30, 75))
        bouts.loc["across"] = [90, 150]
        with pytest.raises(ValueError, match="across.*gs_group_max_gap_s.*max_break_s"):
            next(pipeline.iter_preprocessed_gs_groups(intersections=bouts))

    def test_default_group_gap(self):
        class Sequences(BaseGsDetector):
            def detect(self, data, **kwargs):
                self.gs_list_ = pd.DataFrame({"start": [0, 1020, 2041], "end": [20, 1040, 2061]}).rename_axis("gs_id")
                return self

        pipeline = _minimal_pipeline(gait_sequence_detection=Sequences(), initial_contact_detection=_EmptyIcDetector())
        data = LabExampleDataset().get_subset(cohort="HA", participant_id="001", test="Test11", trial="Trial1")
        universal = MobilisedPipelineUniversal(pipelines=[("regular", pipeline)]).run(data)
        assert universal.gs_group_list_.values.tolist() == [[0, 1040], [2041, 2061]]
        assert [len(signal) for _, signal in universal.iter_preprocessed_gs_groups()] == [1040, 20]

    @pytest.mark.parametrize("layout", ["index", "column", "multiindex"])
    def test_detector_ids_and_stride_order_are_independent_of_grouping(self, layout):
        class NonmonotonicIds(BaseGsDetector):
            def detect(self, data, **kwargs):
                self.gs_list_ = pd.DataFrame({"start": [100, 550], "end": [400, 850], "gs_id": [42, 7]})
                if layout == "index":
                    self.gs_list_ = self.gs_list_.set_index("gs_id")
                if layout == "multiindex":
                    self.gs_list_ = self.gs_list_.assign(recording=1).set_index(["recording", "gs_id"])
                return self

        dataset = LabExampleDataset().get_subset(cohort="HA", participant_id="001", test="Test11", trial="Trial1")
        pipeline = _minimal_pipeline(gait_sequence_detection=NonmonotonicIds()).run(dataset)
        assert pipeline.gs_list_.index.tolist() == [(0, 42), (0, 7)]
        assert pipeline.raw_ic_list_.index.get_level_values("gs_id").tolist() == [42] * 3 + [7] * 3
        together = pipeline.raw_per_stride_parameters_.droplevel("gs_group_id")
        pipeline.set_params(gs_group_max_gap_s=0).run(dataset)
        assert pipeline.gs_list_.index.tolist() == [(0, 42), (1, 7)]
        pd.testing.assert_frame_equal(together, pipeline.raw_per_stride_parameters_.droplevel("gs_group_id"))

    def test_bout_spanning_groups_can_be_sliced_after_rerun(self):
        from mobgap.utils.conversions import to_body_frame

        class TwoSequences(BaseGsDetector):
            def detect(self, data, **kwargs):
                self.gs_list_ = pd.DataFrame({"start": [100, 550], "end": [400, 850]}).rename_axis("gs_id")
                return self

        dataset = LabExampleDataset().get_subset(cohort="HA", participant_id="001", test="Test11", trial="Trial1")
        pipeline = _minimal_pipeline(gait_sequence_detection=TwoSequences(), gs_group_max_gap_s=1).run(dataset)
        bouts = pipeline.per_wb_parameters_
        assert len(bouts) == 1
        assert pipeline.per_stride_parameters_.original_gs_id.tolist() == [(0, 0), (0, 0), (1, 1), (1, 1)]
        with pytest.raises(ValueError, match="rerun.*gs_group_max_gap_s larger than max_break_s"):
            list(pipeline.iter_preprocessed_gs_groups(intersections=bouts))

        pipeline.set_params(gs_group_max_gap_s=3.5).run(dataset)
        pd.testing.assert_frame_equal(
            pipeline.per_wb_parameters_.drop(columns="rule_obj"), bouts.drop(columns="rule_obj")
        )
        [(region, signal)] = pipeline.iter_preprocessed_gs_groups(intersections=bouts)
        assert pipeline.per_stride_parameters_.original_gs_id.tolist() == [(0, 0), (0, 0), (0, 1), (0, 1)]
        refined = pipeline.gs_iterator_.results_.stride_length_per_sec
        assert refined.index.names == ["gs_group_id", "gs_id", "r_gs_id", "sec_id"]
        first_second = refined.loc[(0, 1, 0, 0)]
        assert first_second["sec_start_samples"] == 600
        assert first_second["sec_end_samples"] == 700
        assert first_second["stride_length_m"] == pytest.approx(
            to_body_frame(dataset.data_ss.iloc[600:801]).acc_is.mean()
        )
        assert (region.start, region.end) == (150, 800)
        pd.testing.assert_frame_equal(signal, to_body_frame(dataset.data_ss.iloc[150:800]))

    @pytest.mark.parametrize("gap", [-0.001, float("inf"), float("nan")])
    def test_invalid_group_gap(self, gap):
        with pytest.raises(ValueError, match="gs_group_max_gap_s"):
            _minimal_pipeline(gs_group_max_gap_s=gap).run(_sensor_frame_test_dataset())

    def test_intersections_preserve_order_ids_and_samples(self, pipeline):
        turns = pd.DataFrame(
            {"start": [20, 0, 10], "end": [30, 20, 25]},
            index=pd.MultiIndex.from_tuples([(0, 2), (0, 0), (0, 1)], names=["gs_id", "turn_id"]),
        )
        windows = list(pipeline.iter_preprocessed_gs_groups(intersections=turns))
        assert [region.id for region, _ in windows] == turns.index.tolist()
        for (region, data), (_, start, end) in zip(windows, turns.itertuples(), strict=True):
            assert (region.start, region.end, region.id_origin) == (start, end, None)
            pd.testing.assert_frame_equal(data, pipeline.preprocessed_data_per_gs_group_[0].iloc[start:end])
        assert list(pipeline.iter_preprocessed_gs_groups(intersections=turns.iloc[:0])) == []

    def test_no_retention(self):
        pipeline = _minimal_pipeline(retain_intermediate_results=False).run(_body_frame_test_dataset())
        with pytest.raises(RuntimeError, match="retain_intermediate_results=True"):
            list(pipeline.iter_preprocessed_gs_groups())

    @pytest.mark.parametrize("start,end", [(-1, 4), (290, 301), (301, 310)])
    def test_validate_all_before_yielding(self, pipeline, start, end):
        wbs = pd.DataFrame({"start": [0, start], "end": [10, end]}, index=["ok", "invalid"])
        with pytest.raises(ValueError, match="invalid.*not fully contained"):
            next(pipeline.iter_preprocessed_gs_groups(intersections=wbs))

    @pytest.mark.parametrize("start,end", [(5, 3), (0.5, 3), (None, 3)])
    def test_invalid_bounds(self, pipeline, start, end):
        with pytest.raises(ValueError, match="Intersection"):
            list(pipeline.iter_preprocessed_gs_groups(intersections=pd.DataFrame({"start": [start], "end": [end]})))

    def test_duplicate_ids(self, pipeline):
        duplicated = pd.concat([pipeline.gs_list_] * 2)
        with pytest.raises(ValueError, match="unique"):
            list(pipeline.iter_preprocessed_gs_groups(intersections=duplicated))

    def test_nested_sequences_share_one_group(self):
        class OverlappingSequences(BaseGsDetector):
            def detect(self, data, **kwargs):
                self.gs_list_ = pd.DataFrame(
                    {"start": [5, 10, 25], "end": [30, 15, 40]}, index=pd.Index([8, 2, 4], name="gs_id")
                ).astype({"end": "uint64"})
                return self

        pipeline = _minimal_pipeline(
            gait_sequence_detection=OverlappingSequences(),
            initial_contact_detection=_EmptyIcDetector(),
            gs_group_max_gap_s=0,
        ).run(_sensor_frame_test_dataset())
        assert pipeline.gs_group_list_.values.tolist() == [[5, 40]]
        assert pipeline.gs_list_.index.tolist() == [(0, 8), (0, 2), (0, 4)]
        query = pd.DataFrame({"start": [10], "end": [15]})
        [(_, signal)] = pipeline.iter_preprocessed_gs_groups(intersections=query)
        assert signal.index.tolist() == list(range(10, 15))

    def test_empty_gs_list(self, pipeline):
        pipeline.gs_group_list_ = pipeline.gs_group_list_.iloc[:0]
        pipeline.preprocessed_data_per_gs_group_ = {}
        assert list(pipeline.iter_preprocessed_gs_groups()) == []
        with pytest.raises(ValueError, match="not fully contained"):
            list(pipeline.iter_preprocessed_gs_groups(intersections=pd.DataFrame({"start": [0], "end": [1]})))

    def test_universal(self, pipeline):
        universal = MobilisedPipelineUniversal(pipelines=[("regular", pipeline)]).run(_body_frame_test_dataset())
        [(region, data)] = universal.iter_preprocessed_gs_groups()
        assert region.id == 0
        pd.testing.assert_frame_equal(data, pipeline.preprocessed_data_per_gs_group_[0])


class TestIntermediateRetention:
    @pytest.mark.parametrize("pipeline_cls", [MobilisedPipelineHealthy, MobilisedPipelineImpaired])
    @pytest.mark.parametrize("aggregate", [True, False])
    def test_disabling_retention_preserves_tables(self, pipeline_cls, aggregate):
        dataset = LabExampleDataset(reference_system="INDIP").get_subset(
            cohort="MS", participant_id="001", test="Test11", trial="Trial1"
        )
        options = {} if aggregate else {"dmo_aggregation": None}
        retained = pipeline_cls(**options).safe_run(dataset)
        compact = pipeline_cls(retain_intermediate_results=False, **options).safe_run(dataset)

        for name in (
            "gs_list_",
            "gs_group_list_",
            "raw_ic_list_",
            "raw_turn_list_",
            "raw_per_sec_parameters_",
            "raw_per_stride_parameters_",
            "per_stride_parameters_",
            "per_wb_parameters_",
            "per_wb_parameter_mask_",
            "aggregated_parameters_",
        ):
            expected, actual = getattr(retained, name), getattr(compact, name)
            if expected is None:
                assert actual is None
            else:
                pd.testing.assert_frame_equal(
                    actual.drop(columns="rule_obj", errors="ignore"),
                    expected.drop(columns="rule_obj", errors="ignore"),
                )
        assert retained.datapoint is dataset
        pd.testing.assert_frame_equal(
            retained.gait_sequence_detection_.gs_list_, retained.gs_list_.droplevel("gs_group_id")
        )
        assert retained.gs_iterator_.raw_results_
        for name in (
            "datapoint",
            "gait_sequence_detection_",
            "gs_iterator_",
            "stride_selection_",
            "wba_",
            "dmo_aggregation_",
        ):
            assert not hasattr(compact, name)
        assert not hasattr(compact, "perf_")
        assert not hasattr(retained, "perf_")

    @pytest.mark.parametrize("retain", [True, False])
    def test_retention_controls_input_lifetime(self, retain):
        dataset = _body_frame_test_dataset()
        dataset_ref = weakref.ref(dataset)
        backing = dataset.data_ss.to_numpy()
        while isinstance(backing.base, np.ndarray):
            backing = backing.base
        backing_ref = weakref.ref(backing)
        pipeline = _minimal_pipeline(retain_intermediate_results=retain).safe_run(dataset)
        del dataset, backing
        gc.collect()

        assert (dataset_ref() is not None) is retain
        assert (backing_ref() is not None) is retain
        assert not pipeline.per_stride_parameters_.empty

    def test_disabling_retention_on_reused_pipeline_releases_previous_run(self):
        first = _body_frame_test_dataset()
        first_ref = weakref.ref(first)
        pipeline = _minimal_pipeline().run(first)
        del first
        assert first_ref() is not None

        pipeline.set_params(retain_intermediate_results=False).run(_body_frame_test_dataset())
        gc.collect()
        assert first_ref() is None
        assert not hasattr(pipeline, "datapoint")
        assert not hasattr(pipeline, "gs_iterator_")
        assert not hasattr(pipeline, "preprocessed_data_per_gs_group_")

        # Re-enabling retention on the same object restores the normal debugging API.
        third = _body_frame_test_dataset()
        pipeline.set_params(retain_intermediate_results=True).run(third)
        assert pipeline.datapoint is third
        assert pipeline.gs_iterator_.raw_results_

    def test_failed_run_does_not_leave_intermediate_attributes(self):
        # Missing cohort raises after GSD, per-GS processing and WB assembly have completed.
        dataset = _body_frame_test_dataset()
        dataset._participant_metadata["test"].pop("cohort")
        dataset_ref = weakref.ref(dataset)
        pipeline = _minimal_pipeline(
            retain_intermediate_results=False,
            dmo_thresholds=MobilisedPipelineHealthy().dmo_thresholds,
        )
        with pytest.raises(ValueError, match="cohort of the participant"):
            pipeline.run(dataset)
        del dataset
        gc.collect()
        assert dataset_ref() is None
        for name in ("datapoint", "gait_sequence_detection_", "gs_iterator_", "stride_selection_", "wba_"):
            assert not hasattr(pipeline, name)

    @pytest.mark.parametrize("target_fs", [51.2, 75.0])
    def test_healthy_pipeline_handles_fractional_and_odd_sampling_rates(self, target_fs):
        from mobgap.data_transform import Resample

        dp = LabExampleDataset(reference_system="INDIP").get_subset(cohort="HA", participant_id="001")[0]
        resampled = (
            Resample(target_sampling_rate_hz=target_fs)
            .transform(dp.data_ss, sampling_rate_hz=dp.sampling_rate_hz)
            .transformed_data_
        )
        dataset = GaitDatasetFromData(
            {"resampled": {"LowerBack": resampled}},
            target_fs,
            _participant_metadata={"resampled": dp.participant_metadata},
            _recording_metadata={"resampled": dp.recording_metadata},
        )[0]

        result = MobilisedPipelineHealthy().run(dataset)

        assert list(result.raw_per_sec_parameters_.index.names) == ["gs_group_id", "gs_id", "r_gs_id", "sec_id"]
        assert list(result.raw_per_sec_parameters_.columns) == [
            "sec_start_samples",
            "sec_end_samples",
            "cadence_spm",
            "stride_length_m",
            "walking_speed_mps",
        ]
        assert not result.per_stride_parameters_.empty
        assert "sec_start_samples" not in result.per_stride_parameters_.columns
        assert "sec_end_samples" not in result.per_stride_parameters_.columns
        assert not result.per_wb_parameters_.empty

    def test_all_per_sec_calculators_disabled_produces_bounds_only_empty_schema(self):
        dataset = _body_frame_test_dataset()
        pipeline = _minimal_pipeline(
            cadence_calculation=None,
            stride_length_calculation=None,
            walking_speed_calculation=None,
        ).run(dataset)

        assert pipeline.raw_per_sec_parameters_.empty
        assert list(pipeline.raw_per_sec_parameters_.index.names) == ["gs_group_id", "gs_id", "r_gs_id", "sec_id"]
        assert list(pipeline.raw_per_sec_parameters_.columns) == ["sec_start_samples", "sec_end_samples"]
        assert "sec_start_samples" not in pipeline.raw_per_stride_parameters_.columns
        assert "sec_end_samples" not in pipeline.raw_per_stride_parameters_.columns
