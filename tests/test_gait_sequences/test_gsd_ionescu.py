import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from tpcp.testing import TestAlgorithmMixin

from mobgap.consts import BF_ACC_COLS, BF_SENSOR_COLS, SF_ACC_COLS, SF_SENSOR_COLS
from mobgap.data import LabExampleDataset
from mobgap.gait_sequences import GsdAdaptiveIonescu
from mobgap.gait_sequences._gsd_ionescu import GsdIonescu, find_intersections
from mobgap.utils.conversions import to_body_frame


class TestMetaGsdParaschivIonescu(TestAlgorithmMixin):
    __test__ = True

    ALGORITHM_CLASS = GsdAdaptiveIonescu

    @pytest.fixture
    def after_action_instance(self):
        return self.ALGORITHM_CLASS().detect(
            pd.DataFrame(np.zeros((1000, 6)), columns=BF_SENSOR_COLS), sampling_rate_hz=40.0
        )


class TestIntersect:
    def test_non_overlapping_intervals(self):
        a = np.array([[1, 2], [3, 4]])
        b = np.array([[5, 6], [7, 8]])
        expected = []
        result = find_intersections(a, b)
        assert np.array_equal(result, expected), "Should return an empty array for non-overlapping intervals"

    def test_overlapping_intervals(self):
        a = np.array([[1, 5], [6, 10]])
        b = np.array([[4, 7], [8, 12]])
        expected = np.array([[4, 5], [6, 7], [8, 10]])
        result = find_intersections(a, b)
        assert np.array_equal(result, expected), "Should return correct intersections for overlapping intervals"

    @pytest.mark.parametrize(
        ("a", "b"),
        [
            (np.empty((0, 2), dtype=np.int32), np.array([[1, 5]], dtype=np.int32)),
            (np.array([[1, 5]], dtype=np.int32), np.empty((0, 2), dtype=np.int32)),
            (np.array([]), np.array([[1, 5]])),
            ([], []),
        ],
    )
    def test_empty_inputs(self, a, b):
        result = find_intersections(a, b)
        assert result.size == 0

    def test_touching_intervals_between_sets_do_not_intersect(self):
        a = np.array([[0, 5], [10, 15]])
        b = np.array([[5, 10], [15, 20]])
        result = find_intersections(a, b)
        assert result.size == 0

    def test_touching_and_overlapping_intervals_within_sets_are_merged(self):
        a = np.array([[5, 10], [0, 5], [12, 18], [14, 20]], dtype=np.int32)
        b = np.array([[13, 19], [0, 10]], dtype=np.int32)
        result = find_intersections(a, b)
        expected = np.array([[0, 10], [13, 19]], dtype=np.int32)
        assert np.array_equal(result, expected)
        assert result.dtype == np.int32

    def test_mixed_signed_and_unsigned_inputs_stay_integer(self):
        a = np.array([[10, 20]], dtype=np.int64)
        b = np.array([[15, 25]], dtype=np.uint64)
        result = find_intersections(a, b)
        assert np.array_equal(result, np.array([[15, 20]], dtype=np.int64))
        assert np.issubdtype(result.dtype, np.integer)

    def test_invalid_interval_bounds_raise(self):
        with pytest.raises(ValueError, match="start < end"):
            find_intersections(np.array([[5, 5]]), np.array([[0, 10]]))
        with pytest.raises(ValueError, match="start < end"):
            find_intersections(np.array([[0, 10]]), np.array([[8, 4]]))

    @pytest.mark.parametrize(
        "bad_intervals",
        [
            np.array([[1.0, 5.0]], dtype=np.float32),
            np.array([[1.0, 5.0]], dtype=np.float64),
            np.array([[False, True]], dtype=bool),
        ],
    )
    def test_non_integer_bounds_raise_type_error(self, bad_intervals):
        valid = np.array([[0, 10]])
        with pytest.raises(TypeError, match="integers"):
            find_intersections(bad_intervals, valid)
        with pytest.raises(TypeError, match="integers"):
            find_intersections(valid, bad_intervals)
        with pytest.raises(TypeError, match="integers"):
            find_intersections(bad_intervals, np.array([]))


class TestGsdIonescu:
    """Tests for GsdAdaptiveIonescu.

    Note, we don't test the influence of any single parameter here.
    We don't even really know, how they all influence the results.
    We just test the happy path and some potential edege cases.
    If people run into bugs when changing parameters, we can add more tests.
    """

    @pytest.fixture(autouse=True, params=[GsdIonescu, GsdAdaptiveIonescu])
    def algorithm_instance(self, request):
        self.algorithm = request.param

    def test_no_gsds(self):
        data = pd.DataFrame(np.zeros((1000, 6)), columns=BF_SENSOR_COLS)

        output = self.algorithm().detect(data, sampling_rate_hz=40.0).gs_list_

        assert_frame_equal(output, pd.DataFrame(columns=["start", "end", "gs_id"]).astype("int64").set_index("gs_id"))

    def test_single_gsd(self):
        data = LabExampleDataset().get_subset(cohort="HA", participant_id="001", test="Test5", trial="Trial2").data_ss

        output = self.algorithm().detect(to_body_frame(data), sampling_rate_hz=100.0).gs_list_

        assert len(output) == 1
        assert set(output.columns) == {"start", "end"}

    def test_sensor_and_body_frame_same_result(self):
        data = LabExampleDataset().get_subset(cohort="HA", participant_id="001", test="Test11", trial="Trial1").data_ss

        output_sf = self.algorithm().detect(data, sampling_rate_hz=100.0).gs_list_
        output_bf = self.algorithm().detect(to_body_frame(data), sampling_rate_hz=100.0).gs_list_

        assert_frame_equal(output_sf, output_bf)

    @pytest.mark.parametrize("all_columns,acc_columns", [(SF_SENSOR_COLS, SF_ACC_COLS), (BF_SENSOR_COLS, BF_ACC_COLS)])
    def test_acceleration_only_matches_full_input(self, all_columns, acc_columns):
        data = pd.DataFrame(np.zeros((1000, 6)), columns=all_columns)

        expected = self.algorithm().detect(data, sampling_rate_hz=40.0).gs_list_
        actual = self.algorithm().detect(data[acc_columns], sampling_rate_hz=40.0).gs_list_

        assert_frame_equal(actual, expected)


class TestGsdAdaptiveIonescuRegression:
    @pytest.mark.parametrize("datapoint", LabExampleDataset(reference_system="INDIP", reference_para_level="wb"))
    def test_example_lab_data(self, datapoint, snapshot):
        data = datapoint.data_ss
        sampling_rate_hz = datapoint.sampling_rate_hz

        gs_list = GsdAdaptiveIonescu().detect(to_body_frame(data), sampling_rate_hz=sampling_rate_hz).gs_list_
        snapshot.assert_match(gs_list, str(tuple(datapoint.group_label)))


class TestGsdIonescuRegression:
    @pytest.mark.parametrize("datapoint", LabExampleDataset(reference_system="INDIP", reference_para_level="wb"))
    def test_example_lab_data(self, datapoint, snapshot):
        data = datapoint.data_ss
        sampling_rate_hz = datapoint.sampling_rate_hz

        gs_list = GsdIonescu().detect(to_body_frame(data), sampling_rate_hz=sampling_rate_hz).gs_list_
        snapshot.assert_match(gs_list, str(tuple(datapoint.group_label)))
