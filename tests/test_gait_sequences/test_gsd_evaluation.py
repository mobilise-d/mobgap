import warnings
from itertools import product

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_equal
from pandas.testing import assert_frame_equal

from mobgap.gait_sequences.evaluation import (
    calculate_matched_gsd_performance_metrics,
    calculate_unmatched_gsd_performance_metrics,
    categorize_intervals,
    categorize_intervals_per_sample,
    get_matching_intervals,
)


@pytest.fixture
def intervals_example():
    return [[1, 3], [5, 7]]


@pytest.fixture
def intervals_example_more_samples():
    return [[0, 5], [8, 13]]


@pytest.fixture
def intervals_example_with_id():
    return pd.DataFrame([[1, 3, 0], [5, 7, 1]], columns=["start", "end", "id"]).set_index("id")


@pytest.fixture
def dmo_df():
    df = pd.DataFrame([[1, 2, 3], [4, 5, 6]], columns=["metric_a", "metric_b", "metric_c"])
    df.index = pd.MultiIndex.from_tuples([("a", 1), ("a", 2)], names=["group", "wb_id"])
    return df


@pytest.fixture
def matches_df():
    return pd.DataFrame(
        {
            "gs_id_detected": [("a", 1), ("a", 2), np.nan],
            "gs_id_reference": [("a", 2), np.nan, ("a", 1)],
            "match_type": ["tp", "fp", "fn"],
        }
    )


class TestCategorizeIntervalsPerSample:
    """Tests for categorize_intervals_per_sample method for gsd validation."""

    def test_raise_type_error_no_df(self, intervals_example):
        with pytest.raises(TypeError):
            categorize_intervals_per_sample(gsd_list_detected=intervals_example, gsd_list_reference=intervals_example)

    def test_raise_value_error_wrong_input_columns(self, intervals_example):
        with pytest.raises(ValueError):
            # only default column names
            categorize_intervals_per_sample(
                gsd_list_detected=pd.DataFrame(intervals_example), gsd_list_reference=pd.DataFrame(intervals_example)
            )

    def test_raise_wrong_num_samples(self, intervals_example_with_id):
        with pytest.raises(ValueError):
            categorize_intervals_per_sample(
                gsd_list_detected=pd.DataFrame(intervals_example_with_id),
                gsd_list_reference=pd.DataFrame(intervals_example_with_id),
                n_overall_samples=2,
            )

    @pytest.mark.parametrize(
        ("detected", "reference", "tp_fp_fn_list"),
        [
            ("intervals_example", pd.DataFrame(), [[], [[1, 3], [5, 7]], []]),
            (pd.DataFrame(), "intervals_example", [[], [], [[1, 3], [5, 7]]]),
            (pd.DataFrame(), pd.DataFrame(), [[], [], []]),
        ],
    )
    def test_empty_df_as_input(self, detected, reference, tp_fp_fn_list, request):
        detected = detected if isinstance(detected, pd.DataFrame) else request.getfixturevalue(detected)
        reference = reference if isinstance(reference, pd.DataFrame) else request.getfixturevalue(reference)

        self._assert_equal_tp_fp_fn(detected, reference, *tp_fp_fn_list)

    def test_validation_all_tp(self, intervals_example):
        expected_tp, expected_fp, expected_fn = intervals_example, [], []
        self._assert_equal_tp_fp_fn(intervals_example, intervals_example, expected_tp, expected_fp, expected_fn)

    def test_validation_all_false(self, intervals_example):
        intervals_no_overlap_with_example = [[0, 1], [3, 5]]
        overlap = []
        self._assert_equal_tp_fp_fn(
            intervals_example,
            intervals_no_overlap_with_example,
            overlap,
            intervals_example,
            intervals_no_overlap_with_example,
        )
        self._assert_equal_tp_fp_fn(
            intervals_no_overlap_with_example,
            intervals_example,
            overlap,
            intervals_no_overlap_with_example,
            intervals_example,
        )

    def test_partial_overlap_start_and_end(self, intervals_example):
        intervals_partial_overlap_with_example = [[2, 4], [6, 8]]
        overlap = [[2, 3], [6, 7]]
        no_overlap_1 = [[1, 2], [5, 6]]
        no_overlap_2 = [[3, 4], [7, 8]]
        self._assert_equal_tp_fp_fn(
            intervals_example, intervals_partial_overlap_with_example, overlap, no_overlap_1, no_overlap_2
        )
        self._assert_equal_tp_fp_fn(
            intervals_partial_overlap_with_example, intervals_example, overlap, no_overlap_2, no_overlap_1
        )

    def test_partial_and_complete_overlap(self, intervals_example):
        interval_partial_and_complete_overlap_with_example = [[1, 3], [4, 6]]
        overlap = [[1, 3], [5, 6]]
        no_overlap_1 = [[6, 7]]
        no_overlap_2 = [[4, 5]]
        self._assert_equal_tp_fp_fn(
            intervals_example, interval_partial_and_complete_overlap_with_example, overlap, no_overlap_1, no_overlap_2
        )
        self._assert_equal_tp_fp_fn(
            interval_partial_and_complete_overlap_with_example, intervals_example, overlap, no_overlap_2, no_overlap_1
        )

    def test_partial_overlap_one(self, intervals_example):
        interval_partial_overlap_with_example = [[2, 4]]
        overlap = [[2, 3]]
        no_overlap_1 = [[1, 2], [5, 7]]
        no_overlap_2 = [[3, 4]]
        self._assert_equal_tp_fp_fn(
            intervals_example, interval_partial_overlap_with_example, overlap, no_overlap_1, no_overlap_2
        )
        self._assert_equal_tp_fp_fn(
            interval_partial_overlap_with_example, intervals_example, overlap, no_overlap_2, no_overlap_1
        )

    def test_partial_overlap_start_or_end(self, intervals_example):
        intervals_partial_overlap_with_example = [[2, 3], [5, 8]]
        overlap = [[2, 3], [5, 7]]
        fp_overlap = [[1, 2]]
        fn_overlap = [[7, 8]]
        self._assert_equal_tp_fp_fn(
            intervals_example, intervals_partial_overlap_with_example, overlap, fp_overlap, fn_overlap
        )
        self._assert_equal_tp_fp_fn(
            intervals_partial_overlap_with_example, intervals_example, overlap, fn_overlap, fp_overlap
        )

    def test_several_intervals_overlap_one(self, intervals_example):
        interval_several_overlaps_with_example = [[0, 9]]
        fp_overlap = []
        fn_overlap = [[0, 1], [3, 5], [7, 9]]
        self._assert_equal_tp_fp_fn(
            intervals_example, interval_several_overlaps_with_example, intervals_example, fp_overlap, fn_overlap
        )
        self._assert_equal_tp_fp_fn(
            interval_several_overlaps_with_example, intervals_example, intervals_example, fn_overlap, fp_overlap
        )

    def test_several_intervals_partially_overlap_one(self, intervals_example):
        interval_partial_overlaps_with_example = [[2, 6]]
        overlap = [[2, 3], [5, 6]]
        fp_overlap = [[1, 2], [6, 7]]
        fn_overlap = [[3, 5]]
        self._assert_equal_tp_fp_fn(
            intervals_example, interval_partial_overlaps_with_example, overlap, fp_overlap, fn_overlap
        )
        self._assert_equal_tp_fp_fn(
            interval_partial_overlaps_with_example, intervals_example, overlap, fn_overlap, fp_overlap
        )

    def test_several_intervals_partially_overlap_several(self):
        intervals_example = [[0, 3], [4, 7], [8, 9]]
        intervals_example_shifted = [[0, 1], [2, 5], [6, 9]]
        overlap = [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]
        fp_overlap = [[1, 2], [5, 6]]
        fn_overlap = [[3, 4], [7, 8]]
        self._assert_equal_tp_fp_fn(intervals_example, intervals_example_shifted, overlap, fp_overlap, fn_overlap)
        self._assert_equal_tp_fp_fn(intervals_example_shifted, intervals_example, overlap, fn_overlap, fp_overlap)

    def test_several_intervals_partially_overlap_several_with_tn(self):
        intervals_example = [[0, 3], [4, 7], [8, 9]]
        intervals_example_shifted = [[0, 1], [2, 5], [6, 9]]
        overlap = [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]
        fp_overlap = [[1, 2], [5, 6]]
        fn_overlap = [[3, 4], [7, 8]]
        tn_overlap = [[9, 11]]
        self._assert_equal_tp_fp_fn(
            intervals_example,
            intervals_example_shifted,
            overlap,
            fp_overlap,
            fn_overlap,
            tn_overlap,
            n_overall_samples=12,
        )
        self._assert_equal_tp_fp_fn(
            intervals_example_shifted,
            intervals_example,
            overlap,
            fn_overlap,
            fp_overlap,
            tn_overlap,
            n_overall_samples=12,
        )

    def test_touching_intervals_preserve_rows_and_metrics(self):
        detected = pd.DataFrame([[0, 5], [5, 10], [20, 25]], columns=["start", "end"])
        reference = pd.DataFrame([[0, 5], [5, 10]], columns=["start", "end"])
        result = categorize_intervals_per_sample(gsd_list_detected=detected, gsd_list_reference=reference)
        self._assert_equal_tp_fp_fn(detected, reference, [[0, 5], [5, 10]], [[20, 25]], [])

        metrics = calculate_matched_gsd_performance_metrics(result, zero_division=0)
        assert metrics["tp_samples"] == 12
        assert metrics["fp_samples"] == 6
        assert metrics["precision"] == pytest.approx(12 / 18)

        self._assert_equal_tp_fp_fn([[0, 5], [5, 10]], [[0, 10]], [[0, 5], [5, 10]], [], [])
        self._assert_equal_tp_fp_fn([[0, 10]], [[0, 5], [5, 10]], [[0, 5], [5, 10]], [], [])

    def test_overlapping_and_unsorted_intervals_within_inputs(self):
        detected = [[4, 10], [0, 6]]
        reference = [[2, 8]]
        self._assert_equal_tp_fp_fn(detected, reference, [[2, 4], [4, 6], [6, 8]], [[0, 2], [8, 10]], [])

    @pytest.mark.parametrize(("dtype", "upper", "expected_samples"), [(np.uint8, 255, 256), (np.uint16, 65535, 65536)])
    def test_narrow_unsigned_bounds_do_not_wrap_sample_counts(self, dtype, upper, expected_samples):
        intervals = pd.DataFrame(np.array([[0, upper]], dtype=dtype), columns=["start", "end"])
        result = categorize_intervals_per_sample(gsd_list_detected=intervals, gsd_list_reference=intervals)
        metrics = calculate_matched_gsd_performance_metrics(result, zero_division=0)
        assert metrics["tp_samples"] == expected_samples

    def test_mixed_signed_and_unsigned_bounds_preserve_integer_slicing(self):
        detected = pd.DataFrame(np.array([[10, 20]], dtype=np.int64), columns=["start", "end"])
        reference = pd.DataFrame(np.array([[10, 20]], dtype=np.uint64), columns=["start", "end"])
        result = categorize_intervals_per_sample(
            gsd_list_detected=detected, gsd_list_reference=reference, n_overall_samples=30
        )
        assert np.issubdtype(result["start"].dtype, np.integer)
        assert np.issubdtype(result["end"].dtype, np.integer)
        series = pd.Series(np.arange(30))
        for start, end in result[["start", "end"]].itertuples(index=False):
            _ = series.iloc[start:end]

    @pytest.mark.parametrize(
        "bad_intervals",
        [
            pd.DataFrame(np.array([[0.0, 10.0]], dtype=np.float32), columns=["start", "end"]),
            pd.DataFrame(np.array([[0.0, 10.0]], dtype=np.float64), columns=["start", "end"]),
            pd.DataFrame([[False, True]], columns=["start", "end"]),
            pd.DataFrame([[0, 10.0]], columns=["start", "end"], dtype=object),
        ],
    )
    def test_non_integer_bounds_raise_type_error(self, bad_intervals):
        valid = pd.DataFrame([[0, 10]], columns=["start", "end"])
        with pytest.raises(TypeError, match="integers"):
            categorize_intervals_per_sample(gsd_list_detected=bad_intervals, gsd_list_reference=valid)
        with pytest.raises(TypeError, match="integers"):
            categorize_intervals_per_sample(gsd_list_detected=valid, gsd_list_reference=bad_intervals)

    @pytest.mark.parametrize("bad_n_samples", [10.5, True])
    def test_non_integer_n_overall_samples_raises_type_error(self, bad_n_samples):
        valid = pd.DataFrame([[0, 10]], columns=["start", "end"])
        with pytest.raises(TypeError, match="integer"):
            categorize_intervals_per_sample(
                gsd_list_detected=valid, gsd_list_reference=valid, n_overall_samples=bad_n_samples
            )

    def test_nullable_int64_bounds_are_accepted(self):
        intervals = pd.DataFrame({"start": pd.array([0, 5], dtype="Int64"), "end": pd.array([3, 10], dtype="Int64")})
        result = categorize_intervals_per_sample(gsd_list_detected=intervals, gsd_list_reference=intervals)
        assert result["match_type"].tolist() == ["tp", "tp"]
        assert result["start"].dtype == np.int64

    def test_mixed_signed_and_unsigned_columns_within_dataframe(self):
        intervals = pd.DataFrame({"start": np.array([0], dtype=np.int64), "end": np.array([10], dtype=np.uint64)})
        result = categorize_intervals_per_sample(gsd_list_detected=intervals, gsd_list_reference=intervals)
        assert result["match_type"].tolist() == ["tp"]
        assert result["start"].tolist() == [0]
        assert result["end"].tolist() == [10]
        assert np.issubdtype(result["start"].dtype, np.integer)

    @pytest.mark.parametrize(
        ("detected", "reference"),
        [
            ([[5, 5]], [[0, 10]]),
            ([[6, 4]], [[0, 10]]),
            ([[0, 10]], [[3, 3]]),
            ([[0, 10]], [[7, 2]]),
        ],
    )
    def test_invalid_interval_bounds_raise(self, detected, reference):
        with pytest.raises(ValueError, match="start < end"):
            categorize_intervals_per_sample(
                gsd_list_detected=pd.DataFrame(detected, columns=["start", "end"]),
                gsd_list_reference=pd.DataFrame(reference, columns=["start", "end"]),
            )

    @pytest.mark.parametrize(
        ("detected", "reference", "n_overall_samples", "expected_tn"),
        [
            ([[0, 2]], [[0, 1], [2, 4]], 5, []),
            ([[1, 2]], [[2, 4]], 5, [[0, 1]]),
            ([[0, 2]], [[0, 1]], 5, [[2, 4]]),
            ([[1, 2], [7, 8]], [[3, 4], [10, 12]], 15, [[0, 1], [2, 3], [4, 7], [8, 10], [12, 14]]),
            ([], [], 10, [[0, 9]]),
            ([], [], 1, [[0, 0]]),
            ([], [], 0, [[0, -1]]),
            ([[1, 3]], [[1, 3]], 3, [[0, 1]]),
            ([[1, 3]], [[1, 3]], 4, [[0, 1]]),
            ([[1, 3]], [[1, 3]], 5, [[0, 1], [3, 4]]),
        ],
    )
    def test_tn_intervals_edge_cases(self, detected, reference, n_overall_samples, expected_tn):
        result = categorize_intervals_per_sample(
            gsd_list_detected=pd.DataFrame(detected, columns=["start", "end"]),
            gsd_list_reference=pd.DataFrame(reference, columns=["start", "end"]),
            n_overall_samples=n_overall_samples,
        )
        tn = result.query("match_type == 'tn'").drop(columns=["match_type"]).reset_index(drop=True)
        expected_tn_df = pd.DataFrame(expected_tn, columns=["start", "end"])
        assert_frame_equal(tn, expected_tn_df, check_dtype=False)
        assert result["start"].is_monotonic_increasing

    @pytest.mark.parametrize(
        ("detected", "reference", "n_overall_samples"),
        [
            ([[1, 5]], [], 4),
            ([], [[1, 5]], 4),
            ([[1, 5]], [[1, 5]], 0),
            ([], [], -1),
        ],
    )
    def test_n_overall_samples_validation(self, detected, reference, n_overall_samples):
        with pytest.raises(ValueError):
            categorize_intervals_per_sample(
                gsd_list_detected=pd.DataFrame(detected, columns=["start", "end"]),
                gsd_list_reference=pd.DataFrame(reference, columns=["start", "end"]),
                n_overall_samples=n_overall_samples,
            )

    def test_randomized_parity_against_sample_mask_oracle(self):
        rng = np.random.default_rng(12345)
        n_samples = 80
        label_map = {0: "tn", 1: "fn", 2: "fp", 3: "tp"}

        def make_strictly_disjoint(max_end):
            intervals = []
            cursor = int(rng.integers(0, 6))
            while cursor < max_end - 2 and len(intervals) < 6:
                end = int(rng.integers(cursor + 1, min(cursor + 15, max_end)))
                intervals.append([cursor, end])
                cursor = end + int(rng.integers(1, 8))
            return intervals

        for _ in range(30):
            det_intervals = make_strictly_disjoint(n_samples - 1)
            ref_intervals = make_strictly_disjoint(n_samples - 1)
            det_df = pd.DataFrame(det_intervals, columns=["start", "end"])
            ref_df = pd.DataFrame(ref_intervals, columns=["start", "end"])

            # Independent per-unit-interval brute-force oracle over half-open [k, k+1)
            det_mask = np.zeros(n_samples - 1, dtype=np.int8)
            ref_mask = np.zeros(n_samples - 1, dtype=np.int8)
            for s, e in det_intervals:
                det_mask[s:e] = 1
            for s, e in ref_intervals:
                ref_mask[s:e] = 1
            states = (det_mask << 1) | ref_mask

            boundaries = np.r_[0, np.flatnonzero(states[1:] != states[:-1]) + 1, n_samples - 1]
            expected_all = pd.DataFrame(
                {
                    "start": boundaries[:-1],
                    "end": boundaries[1:],
                    "match_type": [label_map[int(s)] for s in states[boundaries[:-1]]],
                }
            )
            expected_no_tn = expected_all.query("match_type != 'tn'").reset_index(drop=True)

            actual_with_tn = categorize_intervals_per_sample(
                gsd_list_detected=det_df,
                gsd_list_reference=ref_df,
                n_overall_samples=n_samples,
            )
            actual_no_tn = categorize_intervals_per_sample(
                gsd_list_detected=det_df,
                gsd_list_reference=ref_df,
                n_overall_samples=None,
            )

            assert_frame_equal(actual_with_tn, expected_all, check_dtype=False)
            assert_frame_equal(actual_no_tn, expected_no_tn, check_dtype=False)

    @staticmethod
    def _assert_equal_tp_fp_fn(
        detected, reference, expected_tp, expected_fp, expected_fn, expected_tn=None, n_overall_samples=None
    ):
        result = categorize_intervals_per_sample(
            gsd_list_detected=pd.DataFrame(detected, columns=["start", "end"]),
            gsd_list_reference=pd.DataFrame(reference, columns=["start", "end"]),
            n_overall_samples=n_overall_samples,
        )
        expected_tp = pd.DataFrame(expected_tp, columns=["start", "end"])
        expected_fp = pd.DataFrame(expected_fp, columns=["start", "end"])
        expected_fn = pd.DataFrame(expected_fn, columns=["start", "end"])
        expected_tn = (
            pd.DataFrame(expected_tn, columns=["start", "end"])
            if expected_tn is not None
            else pd.DataFrame(columns=["start", "end"])
        )

        tp = result.query("match_type == 'tp'").drop(columns=["match_type"]).reset_index(drop=True)
        fp = result.query("match_type == 'fp'").drop(columns=["match_type"]).reset_index(drop=True)
        fn = result.query("match_type == 'fn'").drop(columns=["match_type"]).reset_index(drop=True)
        tn = result.query("match_type == 'tn'").drop(columns=["match_type"]).reset_index(drop=True)

        assert_frame_equal(tp, expected_tp, check_dtype=False)
        assert_frame_equal(fp, expected_fp, check_dtype=False)
        assert_frame_equal(fn, expected_fn, check_dtype=False)
        assert_frame_equal(tn, expected_tn, check_dtype=False)


class TestCategorizeIntervals:
    """`Tests for categorize_intervals` method for gsd validation."""

    def test_raise_type_error_no_df(self, intervals_example):
        with pytest.raises(TypeError):
            categorize_intervals(gsd_list_detected=intervals_example, gsd_list_reference=intervals_example)

    def test_raise_value_error_wrong_input_columns(self, intervals_example, intervals_example_with_id):
        with pytest.raises(ValueError):
            # only default columns
            categorize_intervals(
                gsd_list_detected=pd.DataFrame(intervals_example),
                gsd_list_reference=pd.DataFrame(intervals_example_with_id),
            )

    @pytest.mark.parametrize("min_overlap", [0, 0.5, 2])
    def test_raise_value_error_invalid_overlap(self, intervals_example_with_id, min_overlap):
        with pytest.raises(ValueError):
            categorize_intervals(
                gsd_list_detected=self._to_interval_df(intervals_example_with_id),
                gsd_list_reference=self._to_interval_df(intervals_example_with_id),
                overlap_threshold=min_overlap,
            )

    def test_raise_value_error_invalid_index(self, intervals_example_with_id):
        index_not_unique = pd.DataFrame(intervals_example_with_id)
        index_not_unique["id"] = ["id"] * len(intervals_example_with_id)
        index_not_unique = index_not_unique.set_index("id")
        with pytest.raises(ValueError):
            categorize_intervals(
                gsd_list_detected=index_not_unique, gsd_list_reference=index_not_unique, overlap_threshold=1
            )

    def test_input_multiindex_warning(self, intervals_example_with_id):
        multiindex = intervals_example_with_id.copy()
        multiindex.index = pd.MultiIndex.from_tuples([("a", 1), ("a", 2)], names=["something", "gsd_id"])
        with pytest.warns(Warning):
            categorize_intervals(gsd_list_detected=multiindex, gsd_list_reference=intervals_example_with_id)
        with pytest.warns(Warning):
            categorize_intervals(gsd_list_detected=intervals_example_with_id, gsd_list_reference=multiindex)
        with pytest.warns(Warning):
            categorize_intervals(gsd_list_detected=multiindex, gsd_list_reference=multiindex)

    def test_input_multiindex_warning_suppressed(self, intervals_example_with_id):
        multiindex = intervals_example_with_id.copy()
        multiindex.index = pd.MultiIndex.from_tuples([("a", 1), ("a", 2)], names=["something", "ic_id"])
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            categorize_intervals(
                gsd_list_detected=multiindex, gsd_list_reference=intervals_example_with_id, multiindex_warning=False
            )
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            categorize_intervals(
                gsd_list_detected=intervals_example_with_id, gsd_list_reference=multiindex, multiindex_warning=False
            )
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            categorize_intervals(gsd_list_detected=multiindex, gsd_list_reference=multiindex, multiindex_warning=False)

    @pytest.mark.parametrize(
        ("detected", "reference", "match_type"),
        [
            ("intervals_example", pd.DataFrame(), "fp"),
            (pd.DataFrame(), "intervals_example", "fn"),
            (pd.DataFrame(), pd.DataFrame(), None),
        ],
    )
    def test_empty_df_as_input(self, detected, reference, match_type, request):
        detected = detected if isinstance(detected, pd.DataFrame) else request.getfixturevalue(detected)
        reference = reference if isinstance(reference, pd.DataFrame) else request.getfixturevalue(reference)

        detected = self._to_interval_df(detected)
        reference = self._to_interval_df(reference)

        matches = categorize_intervals(gsd_list_detected=detected, gsd_list_reference=reference)
        assert len(matches) == max(len(detected), len(reference))
        if match_type:
            assert len(matches["match_type"].unique()) == 1
            assert matches["match_type"].unique()[0] == match_type
        else:
            assert matches.empty
            assert matches.columns.tolist() == ["gs_id_detected", "gs_id_reference", "match_type"]

    def test_validation_all_tp(self, intervals_example):
        matches = categorize_intervals(
            gsd_list_detected=self._to_interval_df(intervals_example),
            gsd_list_reference=self._to_interval_df(intervals_example),
            overlap_threshold=1,
        )
        assert len(matches) == len(intervals_example)
        assert_array_equal(matches.query("match_type == 'tp'")["gs_id_detected"].to_numpy(), [0, 1])
        assert_array_equal(matches.query("match_type == 'tp'")["gs_id_reference"].to_numpy(), [0, 1])

    def test_input_multiindex(self, intervals_example_with_id):
        ic_list_multiindex = intervals_example_with_id.copy()
        ic_list_multiindex.index = pd.MultiIndex.from_tuples(
            [("a", 1), ("a", 2)], names=["something", "something_else"]
        )
        matches = categorize_intervals(gsd_list_detected=ic_list_multiindex, gsd_list_reference=ic_list_multiindex)
        assert np.all(matches["match_type"] == "tp")
        assert len(matches) == len(ic_list_multiindex)
        assert_array_equal(matches["gs_id_detected"].to_numpy(), ic_list_multiindex.index.to_flat_index())
        assert_array_equal(matches["gs_id_reference"].to_numpy(), ic_list_multiindex.index.to_flat_index())

    def test_validation_all_tp_with_id(self, intervals_example_with_id):
        ref = intervals_example_with_id.copy()
        ref["id"] = ["ref"] * len(ref)
        matches = categorize_intervals(
            gsd_list_detected=intervals_example_with_id, gsd_list_reference=ref, overlap_threshold=1
        )
        assert len(matches) == len(intervals_example_with_id)
        assert_array_equal(
            matches.query("match_type == 'tp'")["gs_id_detected"].to_numpy(), intervals_example_with_id.index
        )
        assert_array_equal(
            matches.query("match_type == 'tp'")["gs_id_reference"].to_numpy(), intervals_example_with_id.index
        )

    def test_validation_all_false(self, intervals_example):
        intervals_no_overlap_with_example = [[0, 1], [3, 5]]
        matches = categorize_intervals(
            gsd_list_detected=self._to_interval_df(intervals_example),
            gsd_list_reference=self._to_interval_df(intervals_no_overlap_with_example),
            overlap_threshold=1,
        )
        assert len(matches) == len(intervals_example) + len(intervals_no_overlap_with_example)
        assert_array_equal(
            matches.query("match_type == 'fp'")["gs_id_reference"].to_numpy().astype(float), [np.nan, np.nan]
        )
        assert_array_equal(matches.query("match_type == 'fp'")["gs_id_detected"].to_numpy(), [0, 1])
        assert_array_equal(matches.query("match_type == 'fn'")["gs_id_reference"].to_numpy(), [0, 1])
        assert_array_equal(
            matches.query("match_type == 'fn'")["gs_id_detected"].to_numpy().astype(float), [np.nan, np.nan]
        )

    def test_complete_overlap_one(self, intervals_example):
        intervals_partial_overlap_with_example = [[0, 3]]  # overlapping region is [[1, 3]]

        # threshold small enough for overlap
        matches = categorize_intervals(
            gsd_list_detected=self._to_interval_df(intervals_example),
            gsd_list_reference=self._to_interval_df(intervals_partial_overlap_with_example),
            overlap_threshold=0.6,
        )

        assert len(matches) == len(intervals_example)
        assert_array_equal(matches.query("match_type == 'tp'")["gs_id_reference"].to_numpy(), [0])
        assert_array_equal(matches.query("match_type == 'tp'")["gs_id_detected"].to_numpy(), [0])
        assert_array_equal(matches.query("match_type == 'fp'")["gs_id_reference"].to_numpy().astype(float), [np.nan])
        assert_array_equal(matches.query("match_type == 'fp'")["gs_id_detected"].to_numpy(), [1])

    def test_min_overlap_not_reached(self, intervals_example):
        intervals_partial_overlap_with_example = [[0, 3]]  # overlapping region is [[1, 3]]
        matches = categorize_intervals(
            gsd_list_detected=self._to_interval_df(intervals_example),
            gsd_list_reference=self._to_interval_df(intervals_partial_overlap_with_example),
            overlap_threshold=1,
        )

        assert len(matches) == len(intervals_example) + len(intervals_partial_overlap_with_example)
        assert_array_equal(
            matches.query("match_type == 'fp'")["gs_id_reference"].to_numpy().astype(float), [np.nan, np.nan]
        )
        assert_array_equal(matches.query("match_type == 'fp'")["gs_id_detected"].to_numpy(), [0, 1])
        assert_array_equal(matches.query("match_type == 'fn'")["gs_id_reference"].to_numpy(), [0])

    def test_partial_overlap_start_and_end(self, intervals_example_more_samples):
        intervals_partial_overlap_with_example = [[2, 6], [7, 11]]  # overlapping regions are [[2, 5], [8, 11]]

        matches = categorize_intervals(
            gsd_list_detected=self._to_interval_df(intervals_example_more_samples),
            gsd_list_reference=self._to_interval_df(intervals_partial_overlap_with_example),
            overlap_threshold=0.6,
        )

        assert len(matches) == len(intervals_example_more_samples)
        assert_array_equal(matches.query("match_type == 'tp'")["gs_id_reference"].to_numpy(), [0, 1])
        assert_array_equal(matches.query("match_type == 'tp'")["gs_id_detected"].to_numpy(), [0, 1])

    def test_partial_overlap_start_or_end(self, intervals_example_more_samples):
        intervals_partial_overlap_with_example = [[2, 5], [8, 11]]  # overlapping regions are [[2, 5], [8, 11]]

        matches = categorize_intervals(
            gsd_list_detected=self._to_interval_df(intervals_example_more_samples),
            gsd_list_reference=self._to_interval_df(intervals_partial_overlap_with_example),
            overlap_threshold=0.6,
        )

        assert len(matches) == len(intervals_example_more_samples)
        assert_array_equal(matches.query("match_type == 'tp'")["gs_id_reference"].to_numpy(), [0, 1])
        assert_array_equal(matches.query("match_type == 'tp'")["gs_id_detected"].to_numpy(), [0, 1])

    def test_several_intervals_overlap_one(self, intervals_example_more_samples):
        interval_several_overlaps_with_example = [[0, 9]]  # overlapping regions are [[0, 5], [8, 9]]
        matches = categorize_intervals(
            gsd_list_detected=self._to_interval_df(intervals_example_more_samples),
            gsd_list_reference=self._to_interval_df(interval_several_overlaps_with_example),
            overlap_threshold=5 / 9,
        )

        assert len(matches) == len(intervals_example_more_samples)
        assert_array_equal(matches.query("match_type == 'tp'")["gs_id_reference"].to_numpy(), [0])
        assert_array_equal(matches.query("match_type == 'tp'")["gs_id_detected"].to_numpy(), [0])
        assert_array_equal(matches.query("match_type == 'fp'")["gs_id_reference"].to_numpy().astype(float), [np.nan])
        assert_array_equal(matches.query("match_type == 'fp'")["gs_id_detected"].to_numpy(), [1])

    def test_several_intervals_overlap_several(self, intervals_example_more_samples):
        intervals_several_overlaps_with_example = [[0, 9], [9, 12]]  # overlapping regions are [[0, 5], [8, 9], [9, 12]]
        matches = categorize_intervals(
            gsd_list_detected=self._to_interval_df(intervals_example_more_samples),
            gsd_list_reference=self._to_interval_df(intervals_several_overlaps_with_example),
            overlap_threshold=5 / 9,
        )

        assert len(matches) == len(intervals_example_more_samples)
        assert_array_equal(matches.query("match_type == 'tp'")["gs_id_reference"].to_numpy(), [0, 1])
        assert_array_equal(matches.query("match_type == 'tp'")["gs_id_detected"].to_numpy(), [0, 1])

    def test_unsorted_inputs_with_custom_indices(self):
        detected = pd.DataFrame([[20, 30], [0, 10], [40, 50]], columns=["start", "end"], index=["d2", "d0", "d4"])
        reference = pd.DataFrame([[40, 50], [0, 10], [60, 70]], columns=["start", "end"], index=["r4", "r0", "r6"])

        matches = categorize_intervals(gsd_list_detected=detected, gsd_list_reference=reference, overlap_threshold=0.8)
        expected = pd.DataFrame(
            {
                "gs_id_detected": ["d0", "d2", "d4", np.nan],
                "gs_id_reference": ["r0", np.nan, "r4", "r6"],
                "match_type": ["tp", "fp", "tp", "fn"],
            },
            index=pd.RangeIndex(4, name="match_id"),
        )
        assert_frame_equal(matches, expected, check_dtype=False)

    def test_asymmetric_overlap_threshold_enforced_both_ways(self):
        # Overlap is [2, 10) = 8; det length = 8 (100% overlap), ref length = 10 (80% overlap).
        detected = self._to_interval_df([[2, 10]])
        reference = self._to_interval_df([[0, 10]])

        at_threshold = categorize_intervals(
            gsd_list_detected=detected, gsd_list_reference=reference, overlap_threshold=0.8
        )
        assert at_threshold["match_type"].tolist() == ["tp"]

        above_threshold = categorize_intervals(
            gsd_list_detected=detected, gsd_list_reference=reference, overlap_threshold=0.81
        )
        assert sorted(above_threshold["match_type"].tolist()) == ["fn", "fp"]

        # Swapped: det length = 10 (80% overlap), ref length = 8 (100% overlap).
        swapped_above = categorize_intervals(
            gsd_list_detected=reference, gsd_list_reference=detected, overlap_threshold=0.81
        )
        assert sorted(swapped_above["match_type"].tolist()) == ["fn", "fp"]

    def test_overlapping_detected_intervals_find_enclosing_match(self):
        # Longer interval [0, 100) precedes shorter nested [10, 20); prefix max end must retain [0, 100).
        detected = self._to_interval_df([[0, 100], [10, 20]])
        reference = self._to_interval_df([[5, 95]])

        matches = categorize_intervals(gsd_list_detected=detected, gsd_list_reference=reference, overlap_threshold=0.85)
        tp = matches.query("match_type == 'tp'")
        assert tp["gs_id_detected"].tolist() == [0]
        assert tp["gs_id_reference"].tolist() == [0]
        assert matches.query("match_type == 'fp'")["gs_id_detected"].tolist() == [1]

    @pytest.mark.parametrize("dtype", [np.uint8, np.uint64])
    def test_unsigned_nested_detections_do_not_underflow_disjoint_candidate(self, dtype):
        # Nested [10, 20) sits inside [0, 100) so the search slice for [30, 40) includes disjoint [10, 20).
        detected = pd.DataFrame(np.array([[0, 100], [10, 20]], dtype=dtype), columns=["start", "end"])
        reference = pd.DataFrame(np.array([[30, 40]], dtype=dtype), columns=["start", "end"])

        matches = categorize_intervals(gsd_list_detected=detected, gsd_list_reference=reference, overlap_threshold=0.8)
        assert matches.query("match_type == 'tp'").empty
        assert sorted(matches.query("match_type == 'fp'")["gs_id_detected"].tolist()) == [0, 1]
        assert matches.query("match_type == 'fn'")["gs_id_reference"].tolist() == [0]

    def test_empty_reference_intervals_return_fn_without_raising(self):
        detected = self._to_interval_df([[0, 10]])
        reference = pd.DataFrame([[5, 5], [8, 4]], columns=["start", "end"], index=["empty", "inverted"])

        matches = categorize_intervals(gsd_list_detected=detected, gsd_list_reference=reference, overlap_threshold=0.8)
        assert matches.query("match_type == 'tp'").empty
        assert matches.query("match_type == 'fp'")["gs_id_detected"].tolist() == [0]
        assert sorted(matches.query("match_type == 'fn'")["gs_id_reference"].tolist()) == ["empty", "inverted"]

    @pytest.mark.parametrize(
        "bad_intervals",
        [
            pd.DataFrame(np.array([[1.0, 9.0]], dtype=np.float32), columns=["start", "end"]),
            pd.DataFrame(np.array([[1.0, 9.0]], dtype=np.float64), columns=["start", "end"]),
            pd.DataFrame([[False, True]], columns=["start", "end"]),
        ],
    )
    def test_non_integer_bounds_raise_type_error(self, bad_intervals):
        valid = self._to_interval_df([[0, 10]])
        with pytest.raises(TypeError, match="integers"):
            categorize_intervals(gsd_list_detected=bad_intervals, gsd_list_reference=valid)
        with pytest.raises(TypeError, match="integers"):
            categorize_intervals(gsd_list_detected=valid, gsd_list_reference=bad_intervals)

    def test_mixed_signed_and_unsigned_columns_within_dataframe(self):
        intervals = pd.DataFrame({"start": np.array([0], dtype=np.int64), "end": np.array([10], dtype=np.uint64)})
        matches = categorize_intervals(gsd_list_detected=intervals, gsd_list_reference=intervals, overlap_threshold=0.8)
        assert matches["match_type"].tolist() == ["tp"]

    @pytest.mark.parametrize(
        ("detected", "reference"),
        [
            ([[5, 5]], [[0, 10]]),
            ([[6, 4]], []),
        ],
    )
    def test_invalid_detected_interval_bounds_raise(self, detected, reference):
        with pytest.raises(ValueError, match="start < end"):
            categorize_intervals(
                gsd_list_detected=self._to_interval_df(detected),
                gsd_list_reference=self._to_interval_df(reference),
            )

    @pytest.mark.parametrize("overlap_threshold", [0.51, 0.8, 1.0])
    def test_randomized_parity_against_bruteforce_oracle(self, overlap_threshold):
        rng = np.random.default_rng(54321)

        def make_disjoint(n):
            if n == 0:
                return np.empty((0, 2), dtype=np.int64)
            lens = rng.integers(1, 30, size=n)
            gaps = rng.integers(0, 20, size=n)
            starts = np.cumsum(gaps + np.r_[0, lens[:-1]])
            arr = np.column_stack((starts, starts + lens))
            return arr[rng.permutation(n)]

        for _ in range(25):
            det_arr = make_disjoint(int(rng.integers(0, 15)))
            ref_arr = make_disjoint(int(rng.integers(0, 15)))
            det_df = pd.DataFrame(det_arr, columns=["start", "end"])
            ref_df = pd.DataFrame(ref_arr, columns=["start", "end"])

            actual = categorize_intervals(
                gsd_list_detected=det_df,
                gsd_list_reference=ref_df,
                overlap_threshold=overlap_threshold,
            )

            expected_tp = set()
            for r_idx, (rs, re) in enumerate(ref_arr):
                for d_idx, (ds, de) in enumerate(det_arr):
                    ov = min(de, re) - max(ds, rs)
                    if ov > 0 and ov / (re - rs) >= overlap_threshold and ov / (de - ds) >= overlap_threshold:
                        expected_tp.add((d_idx, r_idx))
                        break

            actual_tp = set(
                zip(
                    actual.query("match_type == 'tp'")["gs_id_detected"].astype(int),
                    actual.query("match_type == 'tp'")["gs_id_reference"].astype(int),
                )
            )
            assert actual_tp == expected_tp
            assert set(actual.query("match_type == 'fp'")["gs_id_detected"].astype(int)) == set(range(len(det_arr))) - {
                d for d, _ in expected_tp
            }
            assert set(actual.query("match_type == 'fn'")["gs_id_reference"].astype(int)) == set(
                range(len(ref_arr))
            ) - {r for _, r in expected_tp}

    @staticmethod
    def _to_interval_df(array):
        return pd.DataFrame(array, columns=["start", "end"])


class TestGeneralGsdPerformanceMetrics:
    """Tests for calculate_matched_gsd_performance_metrics method for gsd validation."""

    def test_raise_type_error_no_df(self, intervals_example):
        with pytest.raises(TypeError):
            calculate_matched_gsd_performance_metrics([1, 2, 3])

    @pytest.mark.parametrize(
        "column_names",
        [
            ["start", "end", "not_match_type"],
            ["something", "something_else", "match_type"],
            ["not_even", "enough_columns"],
        ],
    )
    def test_raise_error_on_invalid_columns(self, column_names):
        with pytest.raises(ValueError):
            calculate_matched_gsd_performance_metrics(pd.DataFrame(columns=column_names))

    def test_raise_error_on_invalid_match_type(self):
        with pytest.raises(ValueError):
            calculate_matched_gsd_performance_metrics(
                pd.DataFrame(
                    {
                        "start": [0, 1, 2, 3, 4],
                        "end": [0, 1, 3, 2, 4],
                        "match_type": ["tp", "tp", "fn", "tn", "not_valid"],
                    }
                )
            )

    def test_output(self, snapshot):
        categorized_intervals = pd.DataFrame(
            [[1, 2, "tp"], [3, 4, "fp"], [7, 8, "tn"], [10, 12, "fn"]], columns=["start", "end", "match_type"]
        )
        metrics = calculate_matched_gsd_performance_metrics(categorized_intervals)
        snapshot.assert_match(pd.DataFrame(metrics, index=[0]), "metrics")

    def test_output_no_matches(self, snapshot):
        categorized_intervals = pd.DataFrame(
            [[1, 2, "fp"], [3, 4, "fp"], [5, 6, "tn"]], columns=["start", "end", "match_type"]
        )
        metrics = calculate_matched_gsd_performance_metrics(categorized_intervals)
        snapshot.assert_match(pd.DataFrame(metrics, index=[0]), "metrics_no_match")


class TestMobilisedGsdPerformanceMetrics:
    """Tests for calculate_unmatched_gsd_performance_metrics method for gsd validation."""

    def test_raise_implausible_sampling_rate(self):
        data = pd.DataFrame([[0, 10], [15, 25]], columns=["start", "end"])
        with pytest.raises(ValueError):
            calculate_unmatched_gsd_performance_metrics(
                gsd_list_detected=data, gsd_list_reference=data, sampling_rate_hz=0
            )
        with pytest.raises(ValueError):
            calculate_unmatched_gsd_performance_metrics(
                gsd_list_detected=data, gsd_list_reference=data, sampling_rate_hz=-1
            )

    def test_output(self, snapshot):
        reference = pd.DataFrame([[0, 10], [15, 25]], columns=["start", "end"])
        detected = pd.DataFrame([[0, 10], [20, 30]], columns=["start", "end"])
        metrics = calculate_unmatched_gsd_performance_metrics(
            gsd_list_detected=detected, gsd_list_reference=reference, sampling_rate_hz=10
        )
        snapshot.assert_match(pd.DataFrame(metrics, index=[0]), "metrics")

    def test_output_no_matches(self, snapshot):
        reference = pd.DataFrame([[0, 10], [15, 25]], columns=["start", "end"])
        detected = pd.DataFrame([[10, 15], [30, 35]], columns=["start", "end"])
        metrics = calculate_unmatched_gsd_performance_metrics(
            gsd_list_detected=detected, gsd_list_reference=reference, sampling_rate_hz=10
        )
        snapshot.assert_match(pd.DataFrame(metrics, index=[0]), "metrics_no_match")

    def test_raise_zero_division_no_reference(self):
        reference = pd.DataFrame(columns=["start", "end"])
        detected = pd.DataFrame([[10, 15], [30, 35]], columns=["start", "end"])
        with pytest.raises(ZeroDivisionError):
            calculate_unmatched_gsd_performance_metrics(
                gsd_list_detected=detected,
                gsd_list_reference=reference,
                sampling_rate_hz=10,
                zero_division_hint="raise",
            )

    def test_warning_zero_division_no_reference(self):
        reference = pd.DataFrame(columns=["start", "end"])
        detected = pd.DataFrame([[10, 15], [30, 35]], columns=["start", "end"])
        with pytest.warns(UserWarning):
            calculate_unmatched_gsd_performance_metrics(
                gsd_list_detected=detected, gsd_list_reference=reference, sampling_rate_hz=10, zero_division_hint="warn"
            )

    def test_raise_invalid_zero_division_hint(self):
        reference = pd.DataFrame(columns=["start", "end"])
        with pytest.raises(ValueError):
            calculate_unmatched_gsd_performance_metrics(
                gsd_list_detected=reference,
                gsd_list_reference=reference,
                sampling_rate_hz=10,
                zero_division_hint="invalid",
            )

    def test_output_no_reference(self, snapshot):
        reference = pd.DataFrame(columns=["start", "end"])
        detected = pd.DataFrame([[10, 15], [30, 35]], columns=["start", "end"])
        metrics = calculate_unmatched_gsd_performance_metrics(
            gsd_list_detected=detected, gsd_list_reference=reference, sampling_rate_hz=10
        )
        snapshot.assert_match(pd.DataFrame(metrics, index=[0]), "metrics_no_reference")


class TestCombineDetectedReference:
    def test_get_matching_gs_empty_df(self, dmo_df, matches_df):
        with pytest.raises(ValueError):
            get_matching_intervals(metrics_detected=pd.DataFrame(), metrics_reference=dmo_df, matches=matches_df)
        with pytest.raises(ValueError):
            get_matching_intervals(metrics_detected=dmo_df, metrics_reference=pd.DataFrame(), matches=matches_df)
        with pytest.raises(ValueError):
            get_matching_intervals(
                metrics_detected=pd.DataFrame(), metrics_reference=pd.DataFrame(), matches=matches_df
            )

    def test_get_matching_gs_no_matches(self, dmo_df, matches_df):
        matches_df["match_type"] = "fp"
        combined = get_matching_intervals(
            metrics_detected=dmo_df,
            metrics_reference=dmo_df,
            matches=pd.DataFrame(columns=matches_df.columns),
        )
        assert combined.empty
        cols = np.array(combined.columns.to_list())
        cols.sort()
        expected_cols = np.array(list(product([*dmo_df.columns, "orig_index"], ["detected", "reference"])))
        expected_cols.sort()
        assert_array_equal(cols, expected_cols)

    def test_get_matching_gs_invalid_matches(self, dmo_df, matches_df):
        with pytest.raises(TypeError):
            get_matching_intervals(metrics_detected=dmo_df, metrics_reference=dmo_df, matches="wrong_type")

        matches_wrong_columns = matches_df.copy()
        matches_wrong_columns.columns = ["a", "b", "c"]
        with pytest.raises(ValueError):
            get_matching_intervals(metrics_detected=dmo_df, metrics_reference=dmo_df, matches=matches_wrong_columns)

        matches_wrong_match_type = matches_df.copy()
        matches_wrong_match_type["match_type"] = "wrong"
        with pytest.raises(ValueError):
            get_matching_intervals(metrics_detected=dmo_df, metrics_reference=dmo_df, matches=matches_wrong_match_type)

    def test_get_matching_gs_no_common_columns(self, dmo_df, matches_df):
        dummy_dmo_df_other_columns = dmo_df.copy()
        dummy_dmo_df_other_columns.columns = ["a", "b", "c"]
        dummy_dmo_df_other_columns.rename_axis(index=["something", "else"], inplace=True)
        with pytest.raises(ValueError):
            get_matching_intervals(
                metrics_detected=dmo_df, metrics_reference=dummy_dmo_df_other_columns, matches=matches_df
            )
        with pytest.raises(ValueError):
            get_matching_intervals(
                metrics_detected=dummy_dmo_df_other_columns, metrics_reference=dmo_df, matches=matches_df
            )

    def test_get_matching_gs(self, snapshot, dmo_df, matches_df):
        combined = get_matching_intervals(metrics_detected=dmo_df, metrics_reference=dmo_df, matches=matches_df)
        assert combined.shape[0] == len(matches_df.query("match_type == 'tp'"))
        assert combined.shape[1] == 2 * dmo_df.shape[1] + 2
        assert_array_equal(combined.index, matches_df.query("match_type == 'tp'").index)
        assert_array_equal(
            list(combined.columns.to_numpy()),
            list(product(dmo_df.columns, ["detected", "reference"]))
            + [("orig_index", "detected"), ("orig_index", "reference")],
        )
        # We combine the columns for the snapshot test
        combined.columns = ["_".join(col) for col in combined.columns]
        snapshot.assert_match(combined, "combined")
