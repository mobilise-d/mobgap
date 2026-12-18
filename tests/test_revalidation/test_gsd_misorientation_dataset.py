import pandas as pd

from mobgap.consts import BF_SENSOR_COLS, SF_SENSOR_COLS
from mobgap.data import GaitDatasetFromData
from mobgap.data.base import ReferenceData
from mobgap.re_orientation.evaluation import MisorientedDataset


class ReferenceGaitDatasetFromData(GaitDatasetFromData):
    def __init__(
        self,
        _data,
        _sampling_rate_hz,
        _participant_metadata=None,
        _recording_metadata=None,
        *,
        single_sensor_name="LowerBack",
        index_cols=None,
        assume_single_sensor_aligned_to_body_frame=False,
        groupby_cols=None,
        subset_index=None,
        reference_parameters=None,
    ) -> None:
        self.reference_parameters = reference_parameters
        super().__init__(
            _data,
            _sampling_rate_hz,
            _participant_metadata,
            _recording_metadata,
            single_sensor_name=single_sensor_name,
            index_cols=index_cols,
            assume_single_sensor_aligned_to_body_frame=assume_single_sensor_aligned_to_body_frame,
            groupby_cols=groupby_cols,
            subset_index=subset_index,
        )

    @property
    def reference_parameters_(self) -> ReferenceData:
        return self.reference_parameters

    @property
    def reference_parameters_relative_to_wb_(self) -> ReferenceData:
        return self.reference_parameters

    @property
    def reference_sampling_rate_hz_(self) -> float:
        return self.sampling_rate_hz


def _minimal_reference() -> ReferenceData:
    return ReferenceData(
        wb_list=pd.DataFrame({"start": [0], "end": [3]}),
        ic_list=None,
        turn_parameters=None,
        stride_parameters=None,
    )


def test_misoriented_dataset_extends_index_with_orientation() -> None:
    wrapped_dataset = ReferenceGaitDatasetFromData(
        {("p1", "r1"): {"LowerBack": pd.DataFrame(index=range(3))}},
        100.0,
        {("p1", "r1"): {"cohort": "HA", "height_m": 1.7, "sensor_height_m": 1.0}},
        {("p1", "r1"): {"measurement_condition": "laboratory"}},
        index_cols=["participant_id", "recording"],
        reference_parameters=_minimal_reference(),
    )

    dataset = MisorientedDataset(
        wrapped_dataset=wrapped_dataset,
        orientations=["identity", "pa_normal__rot_pa_180"],
    )

    assert dataset.wrapped_dataset is wrapped_dataset
    assert list(dataset.index.columns) == ["participant_id", "recording", "orientation"]
    assert dataset.index.to_dict("records") == [
        {"participant_id": "p1", "recording": "r1", "orientation": "identity"},
        {"participant_id": "p1", "recording": "r1", "orientation": "pa_normal__rot_pa_180"},
    ]

    datapoint = dataset.get_subset(participant_id="p1", recording="r1", orientation="identity")
    pd.testing.assert_frame_equal(
        datapoint.reference_parameters_.wb_list,
        wrapped_dataset.reference_parameters_.wb_list,
    )
    assert datapoint.reference_sampling_rate_hz_ == 100.0


def test_misoriented_dataset_preserves_wrapped_grouping() -> None:
    wrapped_dataset = ReferenceGaitDatasetFromData(
        {
            ("p1", "r1"): {"LowerBack": pd.DataFrame(index=range(3))},
            ("p1", "r2"): {"LowerBack": pd.DataFrame(index=range(3))},
            ("p2", "r1"): {"LowerBack": pd.DataFrame(index=range(3))},
        },
        100.0,
        index_cols=["participant_id", "recording"],
        groupby_cols="participant_id",
        reference_parameters=_minimal_reference(),
    )

    dataset = MisorientedDataset(
        wrapped_dataset=wrapped_dataset,
        orientations=["identity", "pa_normal__rot_pa_180"],
    )

    assert len(dataset) == 4
    assert dataset.groupby_cols == ["participant_id", "orientation"]
    assert dataset[0].index.to_dict("records") == [
        {"participant_id": "p1", "recording": "r1", "orientation": "identity"},
        {"participant_id": "p1", "recording": "r2", "orientation": "identity"},
    ]
    assert dataset[0].orientation_label == "identity"


def test_misoriented_dataset_returns_sensor_frame_by_default_and_body_frame_when_requested() -> None:
    body_frame_data = pd.DataFrame(
        [[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]],
        columns=BF_SENSOR_COLS,
    )
    wrapped_dataset = ReferenceGaitDatasetFromData(
        {"p1": {"LowerBack": body_frame_data}},
        100.0,
        {"p1": {"cohort": "HA", "height_m": 1.7, "sensor_height_m": 1.0}},
        {"p1": {"measurement_condition": "laboratory"}},
        index_cols="participant_id",
        reference_parameters=_minimal_reference(),
    )

    sensor_datapoint = MisorientedDataset(
        wrapped_dataset=wrapped_dataset,
        orientations=["pa_normal__rot_pa_180"],
    )[0]
    expected_sensor = pd.DataFrame(
        [[-1.0, -2.0, 3.0, -4.0, -5.0, 6.0]],
        columns=SF_SENSOR_COLS,
    )
    pd.testing.assert_frame_equal(sensor_datapoint.data_ss, expected_sensor)

    body_datapoint = MisorientedDataset(
        wrapped_dataset=wrapped_dataset,
        orientations=["pa_normal__rot_pa_180"],
        assume_single_sensor_aligned_to_body_frame=True,
    )[0]
    expected_body = pd.DataFrame(
        [[-1.0, -2.0, 3.0, -4.0, -5.0, 6.0]],
        columns=BF_SENSOR_COLS,
    )
    pd.testing.assert_frame_equal(body_datapoint.data_ss, expected_body)
    pd.testing.assert_frame_equal(body_datapoint.data["LowerBack"], expected_sensor)


def test_misoriented_dataset_preserves_sensor_frame_data() -> None:
    sensor_frame_data = pd.DataFrame(
        [[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]],
        columns=SF_SENSOR_COLS,
    )
    wrapped_dataset = ReferenceGaitDatasetFromData(
        {"p1": {"LowerBack": sensor_frame_data}},
        100.0,
        {"p1": {"cohort": "HA", "height_m": 1.7, "sensor_height_m": 1.0}},
        {"p1": {"measurement_condition": "laboratory"}},
        index_cols="participant_id",
        reference_parameters=_minimal_reference(),
    )

    datapoint = MisorientedDataset(
        wrapped_dataset=wrapped_dataset,
        orientations=["pa_normal__rot_pa_180"],
    )[0]

    expected = pd.DataFrame(
        [[-1.0, -2.0, 3.0, -4.0, -5.0, 6.0]],
        columns=SF_SENSOR_COLS,
    )
    pd.testing.assert_frame_equal(datapoint.data_ss, expected)


def test_misoriented_dataset_forwards_weartime_references() -> None:
    sensor_frame_data = pd.DataFrame([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]], columns=SF_SENSOR_COLS)
    wear_df = pd.DataFrame({"start": [0], "end": [1]})
    nonwear_df = pd.DataFrame({"start": [], "end": []})

    class _WearDataset(ReferenceGaitDatasetFromData):
        @property
        def reference_weartime_(self) -> pd.DataFrame:
            return wear_df

        @property
        def reference_nonwear_(self) -> pd.DataFrame:
            return nonwear_df

    wrapped_dataset = _WearDataset(
        {"p1": {"LowerBack": sensor_frame_data}},
        100.0,
        {"p1": {"cohort": "HA", "height_m": 1.7, "sensor_height_m": 1.0}},
        {"p1": {"measurement_condition": "laboratory"}},
        index_cols="participant_id",
        reference_parameters=_minimal_reference(),
    )
    wrapped = MisorientedDataset(wrapped_dataset=wrapped_dataset, orientations=["identity", "pa_flipped__rot_pa_180"])
    assert len(wrapped) == 2
    for dp in wrapped:
        pd.testing.assert_frame_equal(dp.reference_weartime_, wear_df)
        pd.testing.assert_frame_equal(dp.reference_nonwear_, nonwear_df)
