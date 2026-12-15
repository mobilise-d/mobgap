import inspect

import numpy as np
import pandas as pd
import pytest
from pandas._testing import assert_frame_equal

from mobgap import PROJECT_ROOT
from mobgap.aggregation import DmoAggregator
from mobgap.aggregation.base import BaseAggregator, base_aggregator_docfiller
from mobgap.aggregation.clinical_dmos import select_dmo_outcomes, to_legacy_mobilised_format
from mobgap.utils.df_operations import flatten_multiindex

DATA_PATH = PROJECT_ROOT / "example_data/original_results/mobilised_aggregator"


@pytest.fixture
def example_dmo_data():
    return (
        pd.read_csv(DATA_PATH / "aggregation_test_input.csv")
        .astype({"measurement_date": "string", "visit_type": "string", "participant_id": "string"})
        .set_index(["visit_type", "participant_id", "measurement_date", "wb_id"])
    )


@pytest.fixture
def example_dmo_reference():
    return (
        pd.read_csv(DATA_PATH / "aggregation_test_reference.csv")
        .astype({"measurement_date": "string", "visit_type": "string", "participant_id": "string"})
        .set_index(["visit_type", "participant_id", "measurement_date"])
    )


@pytest.fixture
def dummy_dmo_data_mask(example_dmo_data):
    return example_dmo_data.astype(bool)


class TestDmoAggregator:
    """Tests for DmoAggregator."""

    # columns that show deviations from reference data because of differences in quantile calculation.
    # Walkdur was also rounded differently in the reference data, so we also include it here.
    uncertain_columns = ["ws_30_p90", "cadence_30_p90", "walkdur_all_sum"]

    def test_reference_data(self, example_dmo_data, example_dmo_reference):
        data = example_dmo_data.rename(columns={"n_steps": "n_raw_initial_contacts"})
        reference = example_dmo_reference.sort_index(axis=1)
        reference["walkdur_all_sum"] *= 60  # 10.7.2025: we decided to change the reference data to use minutes instead
        # of hours

        agg = DmoAggregator(**DmoAggregator.PredefinedParameters.primary_multi_day).aggregate(
            data, expected_groups=reference.index
        )
        output = (
            agg.aggregated_data_.pipe(select_dmo_outcomes, "mobilised_original")
            .pipe(to_legacy_mobilised_format)
            .sort_index(axis=1)
        )
        partial = (
            DmoAggregator(**DmoAggregator.PredefinedParameters.primary_multi_day)
            .aggregate(data.drop(columns=["n_turns", "n_raw_initial_contacts"]), expected_groups=reference.index)
            .aggregated_data_
        )
        assert_frame_equal(
            partial, agg.aggregated_data_.drop(columns=["n_turns", "n_raw_initial_contacts"], level="measure")
        )

        # For compatibility, we transform the stride length to cm
        for c in ["strlen_1030_avg", "strlen_30_avg"]:
            output[c] *= 100

        # Further we reintroduce rounding:
        output = output.round(3)

        assert_frame_equal(
            output.drop(columns=self.uncertain_columns),
            reference.drop(columns=self.uncertain_columns),
            check_dtype=False,
        )
        assert_frame_equal(output[self.uncertain_columns], reference[self.uncertain_columns], atol=0.05)

    def test_non_overlapping_duration_groups(self):
        data = pd.DataFrame(
            {
                "wb_id": range(7),
                "duration_s": [5, 10, 11, 30, 31, 60, 61],
                "walking_speed_mps": [1, 3, 5, 7, 9, 11, 13],
                "stride_length_m": [1, 2, 3, 4, 5, 6, 7],
            }
        )
        row = DmoAggregator().aggregate(data).aggregated_data_.pipe(flatten_multiindex).iloc[0]
        counts = [row[f"wb_{group}__count"] for group in ("0_10", "10_30", "30_60", "60")]
        assert counts == [2, 2, 2, 1]
        assert sum(counts) == row["wb_all__count"]
        assert row["wb_0_10__walking_speed_mps__mean"] == 2
        assert row["wb_0_10__stride_length_m__mean"] == 1.5
        assert row["wb_30_60__walking_speed_mps__mean"] == 10
        assert row["wb_30_60__stride_length_m__mean"] == 5.5

    def test_empty_duration_ranges_have_zero_counts_and_missing_means(self):
        data = pd.DataFrame({"wb_id": [0], "duration_s": [20.0], "walking_speed_mps": [1.0], "stride_length_m": [1.2]})
        row = DmoAggregator().aggregate(data).aggregated_data_.pipe(flatten_multiindex).iloc[0]
        for group in ("0_10", "30_60"):
            assert row[f"wb_{group}__count"] == 0
            assert pd.isna(row[f"wb_{group}__walking_speed_mps__mean"])
            assert pd.isna(row[f"wb_{group}__stride_length_m__mean"])

    def test_reference_data_with_duration_mask(self, example_dmo_data, dummy_dmo_data_mask, example_dmo_reference):
        data = example_dmo_data.rename(columns={"n_steps": "n_raw_initial_contacts"})
        dummy_dmo_data_mask = dummy_dmo_data_mask.rename(columns={"n_steps": "n_raw_initial_contacts"}).copy()
        # If all durations are false, all data should be dropped
        dummy_dmo_data_mask.loc[:, "duration_s"] = False
        agg = DmoAggregator(
            **DmoAggregator.PredefinedParameters.primary_multi_day,
        ).aggregate(data, wb_dmos_mask=dummy_dmo_data_mask, expected_groups=example_dmo_reference.index)
        for col, values in agg.aggregated_data_.items():
            if col[-1] in ("count", "sum"):
                assert values.eq(0).fillna(False).all(), col
            else:
                assert values.isna().all(), col

    def test_raise_error_on_wrong_groupby(self, example_dmo_data):
        expected_groups = pd.MultiIndex.from_tuples([("a", "b", "c")], names=["do", "not", "exist"])
        with pytest.raises(ValueError, match="groupby columns"):
            DmoAggregator(
                **{**DmoAggregator.PredefinedParameters.primary_multi_day, "groupby": ["do", "not", "exist"]}
            ).aggregate(example_dmo_data, expected_groups=expected_groups)

    def test_raise_error_on_wrong_data_mask(self, example_dmo_data, dummy_dmo_data_mask, example_dmo_reference):
        with pytest.raises(ValueError, match="wb_dmos_mask"):
            DmoAggregator(
                **DmoAggregator.PredefinedParameters.primary_multi_day,
            ).aggregate(
                example_dmo_data,
                wb_dmos_mask=dummy_dmo_data_mask.iloc[:10],
                expected_groups=example_dmo_reference.index,
            )

    def test_raise_warning_on_missing_duration_column(self, example_dmo_data, example_dmo_reference):
        with pytest.warns(UserWarning):
            DmoAggregator(
                **DmoAggregator.PredefinedParameters.primary_multi_day,
            ).aggregate(example_dmo_data.drop(columns=["duration_s"]), expected_groups=example_dmo_reference.index)

    def test_input_not_modified(self, example_dmo_data, dummy_dmo_data_mask, example_dmo_reference):
        data = example_dmo_data.copy()
        data_mask = dummy_dmo_data_mask.copy()
        expected_groups = example_dmo_reference.index.copy()
        agg = DmoAggregator(
            **DmoAggregator.PredefinedParameters.primary_multi_day,
        ).aggregate(data, wb_dmos_mask=data_mask, expected_groups=expected_groups)
        # check that no rows were dropped
        assert data.shape == agg.filtered_wb_dmos_.shape
        # check that input data is still the same
        assert_frame_equal(data, agg.wb_dmos)
        assert_frame_equal(data_mask, agg.wb_dmos_mask)
        assert expected_groups.equals(agg.expected_groups)

    def test_nan_considered_true(self, example_dmo_data, dummy_dmo_data_mask, example_dmo_reference):
        data = example_dmo_data.copy()
        data_mask = dummy_dmo_data_mask.copy()
        data_mask_wit_nan = data_mask.copy().replace(True, np.nan).infer_objects()

        agg_with_nan = DmoAggregator(
            **DmoAggregator.PredefinedParameters.primary_multi_day,
        ).aggregate(data, wb_dmos_mask=data_mask_wit_nan, expected_groups=example_dmo_reference.index)
        agg_without_nan = DmoAggregator(
            **DmoAggregator.PredefinedParameters.primary_multi_day,
        ).aggregate(data, wb_dmos_mask=data_mask, expected_groups=example_dmo_reference.index)

        assert_frame_equal(agg_with_nan.aggregated_data_, agg_without_nan.aggregated_data_)

    def test_no_grouping(self, example_dmo_data, dummy_dmo_data_mask):
        data = example_dmo_data.copy()
        data_mask = dummy_dmo_data_mask.copy()
        agg = DmoAggregator(**(DmoAggregator.PredefinedParameters.primary_multi_day | dict(groupby=None))).aggregate(
            data, wb_dmos_mask=data_mask
        )

        assert len(agg.aggregated_data_) == 1
        assert agg.aggregated_data_.index[0] == "all_wbs"

    def test_expected_groups_zero_wb_matches_masked_day(
        self, example_dmo_data, dummy_dmo_data_mask, example_dmo_reference
    ):
        data = example_dmo_data.rename(columns={"n_steps": "n_raw_initial_contacts"})
        mask = dummy_dmo_data_mask.rename(columns={"n_steps": "n_raw_initial_contacts"}).copy()
        mask.loc[:, "duration_s"] = False

        params = DmoAggregator.PredefinedParameters.primary_multi_day
        masked_agg = DmoAggregator(**params).aggregate(
            data, wb_dmos_mask=mask, expected_groups=example_dmo_reference.index
        )
        observed_agg = DmoAggregator(**params).aggregate(data, expected_groups=example_dmo_reference.index)

        expected_groups = pd.MultiIndex.from_arrays(
            [
                pd.Index(["T1", "T1"], dtype="string"),
                pd.Index(["12345", "12345"], dtype="string"),
                pd.Index(["2023-01-01", "2023-01-02"], dtype="string"),
            ],
            names=["visit_type", "participant_id", "measurement_date"],
        )
        agg = DmoAggregator(**params).aggregate(data, expected_groups=expected_groups)

        assert agg.aggregated_data_.index.equals(expected_groups)
        assert_frame_equal(
            agg.aggregated_data_.loc[[("T1", "12345", "2023-01-01")]],
            observed_agg.aggregated_data_,
        )
        expected_zero_row = masked_agg.aggregated_data_.copy()
        expected_zero_row.index = pd.MultiIndex.from_arrays(
            [
                pd.Index(["T1"], dtype="string"),
                pd.Index(["12345"], dtype="string"),
                pd.Index(["2023-01-02"], dtype="string"),
            ],
            names=["visit_type", "participant_id", "measurement_date"],
        )
        assert_frame_equal(
            agg.aggregated_data_.loc[[("T1", "12345", "2023-01-02")]],
            expected_zero_row,
        )
        assert agg.filtered_wb_dmos_.shape == data.shape

    @pytest.mark.parametrize("empty_kind", ["typed", "object_columns", "with_empty_mask"])
    def test_expected_groups_empty_wb_dmos(
        self, example_dmo_data, dummy_dmo_data_mask, example_dmo_reference, empty_kind
    ):
        data = example_dmo_data.rename(columns={"n_steps": "n_raw_initial_contacts"})
        mask = dummy_dmo_data_mask.rename(columns={"n_steps": "n_raw_initial_contacts"}).copy()
        mask.loc[:, "duration_s"] = False

        params = DmoAggregator.PredefinedParameters.primary_multi_day
        masked_row = (
            DmoAggregator(**params)
            .aggregate(data, wb_dmos_mask=mask, expected_groups=example_dmo_reference.index)
            .aggregated_data_
        )

        expected_groups = pd.MultiIndex.from_arrays(
            [
                pd.Index(["T1", "T1"], dtype="string"),
                pd.Index(["12345", "12345"], dtype="string"),
                pd.Index(["2023-01-02", "2023-01-01"], dtype="string"),
            ],
            names=["visit_type", "participant_id", "measurement_date"],
        )

        if empty_kind == "typed":
            empty_data = data.iloc[0:0].copy()
            empty_mask = None
        elif empty_kind == "object_columns":
            empty_data = pd.DataFrame(columns=[*data.index.names, *data.columns])
            empty_mask = None
        else:
            empty_data = data.iloc[0:0].copy()
            empty_mask = mask.iloc[0:0].copy()

        agg = DmoAggregator(**params).aggregate(
            empty_data,
            wb_dmos_mask=empty_mask,
            expected_groups=expected_groups,
        )

        sorted_expected = expected_groups.sort_values()
        expected_df = pd.concat([masked_row, masked_row])
        expected_df.index = sorted_expected
        assert_frame_equal(agg.aggregated_data_, expected_df)
        assert agg.filtered_wb_dmos_.empty

    def test_expected_groups_single_groupby_column(self, example_dmo_data):
        data = example_dmo_data.rename(columns={"n_steps": "n_raw_initial_contacts"})
        params = {"groupby": ["measurement_date"], "unique_wb_id_column": "wb_id"}

        idx_1d = pd.Index(["2023-01-01", "2023-01-02"], dtype="string", name="measurement_date")
        res_1d = DmoAggregator(**params).aggregate(data, expected_groups=idx_1d).aggregated_data_

        assert res_1d.index.equals(idx_1d)
        assert res_1d.loc["2023-01-02", ("wb_all", "", "count")] == 0
        assert res_1d.loc["2023-01-02", ("wb_all", "duration_s", "sum")] == 0.0
        assert pd.isna(res_1d.loc["2023-01-02", ("wb_all", "duration_s", "median")])

        idx_multi_1lvl = pd.MultiIndex.from_arrays([idx_1d], names=["measurement_date"])
        with pytest.raises(ValueError, match="single-level"):
            DmoAggregator(**params).aggregate(data, expected_groups=idx_multi_1lvl)

    def test_expected_groups_union_deduplication_and_empty_expected(self, example_dmo_data):
        data = example_dmo_data.rename(columns={"n_steps": "n_raw_initial_contacts"})
        params = DmoAggregator.PredefinedParameters.primary_multi_day

        # Expected groups containing only a new group (observed group must still be kept) + duplicates
        expected_with_dups = pd.MultiIndex.from_arrays(
            [
                pd.Index(["T1", "T1"], dtype="string"),
                pd.Index(["12345", "12345"], dtype="string"),
                pd.Index(["2023-01-02", "2023-01-02"], dtype="string"),
            ],
            names=["visit_type", "participant_id", "measurement_date"],
        )
        agg = DmoAggregator(**params).aggregate(data, expected_groups=expected_with_dups)
        assert list(agg.aggregated_data_.index) == [
            ("T1", "12345", "2023-01-01"),
            ("T1", "12345", "2023-01-02"),
        ]
        assert agg.aggregated_data_.loc[("T1", "12345", "2023-01-01"), ("wb_all", "", "count")] == len(data)
        assert agg.aggregated_data_.loc[("T1", "12345", "2023-01-02"), ("wb_all", "", "count")] == 0

        # Empty expected_groups still keeps observed groups
        empty_expected = expected_with_dups[:0]
        agg_empty_exp = DmoAggregator(**params).aggregate(data, expected_groups=empty_expected)
        agg_observed_only = DmoAggregator(**params).aggregate(data, expected_groups=data.index.droplevel("wb_id"))
        assert_frame_equal(agg_empty_exp.aggregated_data_, agg_observed_only.aggregated_data_)

    def test_expected_groups_partial_columns_without_duration(self, example_dmo_data):
        data = example_dmo_data.rename(columns={"n_steps": "n_raw_initial_contacts"}).drop(columns=["duration_s"])
        params = DmoAggregator.PredefinedParameters.primary_multi_day
        expected_groups = pd.MultiIndex.from_arrays(
            [
                pd.Index(["T1", "T1"], dtype="string"),
                pd.Index(["12345", "12345"], dtype="string"),
                pd.Index(["2023-01-01", "2023-01-02"], dtype="string"),
            ],
            names=["visit_type", "participant_id", "measurement_date"],
        )
        with pytest.warns(UserWarning):
            agg = DmoAggregator(**params).aggregate(data, expected_groups=expected_groups)

        assert ("wb_all", "duration_s", "sum") not in agg.aggregated_data_.columns
        assert ("wb_all", "", "count") not in agg.aggregated_data_.columns
        assert agg.aggregated_data_.loc[("T1", "12345", "2023-01-02"), ("wb_all", "n_raw_initial_contacts", "sum")] == 0
        assert agg.aggregated_data_.loc[("T1", "12345", "2023-01-02"), ("wb_all", "n_turns", "sum")] == 0
        assert agg.aggregated_data_[("wb_all", "n_raw_initial_contacts", "sum")].dtype == "Int64"
        assert agg.aggregated_data_[("wb_all", "n_turns", "sum")].dtype == "Int64"
        assert pd.isna(agg.aggregated_data_.loc[("T1", "12345", "2023-01-02"), ("wb_all", "cadence_spm", "mean")])

    @pytest.mark.parametrize("groupby", [["measurement_date"], ["visit_type", "participant_id", "measurement_date"]])
    def test_expected_groups_required_when_groupby_set(self, example_dmo_data, groupby):
        with pytest.raises(ValueError, match="expected_groups"):
            DmoAggregator(groupby=groupby).aggregate(example_dmo_data)

    @pytest.mark.parametrize("groupby", [None, []])
    def test_expected_groups_raises_when_groupby_disabled(self, example_dmo_data, groupby):
        expected_groups = pd.Index(["2023-01-01"], name="measurement_date")
        with pytest.raises(ValueError, match="groupby"):
            DmoAggregator(groupby=groupby).aggregate(example_dmo_data, expected_groups=expected_groups)

    @pytest.mark.parametrize(
        "bad_expected_groups",
        [
            pd.Index(["2023-01-01"]),  # unnamed 1D index
            pd.MultiIndex.from_tuples([("T1", "12345", "2023-01-01")], names=["visit_type", None, "measurement_date"]),
            pd.MultiIndex.from_tuples([("T1", "12345")], names=["visit_type", "participant_id"]),  # missing level
            pd.MultiIndex.from_tuples(
                [("T1", "12345", "2023-01-01", 0)],
                names=["visit_type", "participant_id", "measurement_date", "wb_id"],
            ),  # extra level
            pd.MultiIndex.from_tuples(
                [("T1", "12345", "2023-01-01")],
                names=["visit_type", "wrong_name", "measurement_date"],
            ),
            pd.MultiIndex.from_tuples(
                [("12345", "T1", "2023-01-01")],
                names=["participant_id", "visit_type", "measurement_date"],
            ),  # wrong level order
        ],
    )
    def test_expected_groups_raises_on_mismatched_names(self, example_dmo_data, bad_expected_groups):
        with pytest.raises(ValueError, match="index level names"):
            DmoAggregator(**DmoAggregator.PredefinedParameters.primary_multi_day).aggregate(
                example_dmo_data, expected_groups=bad_expected_groups
            )

    @pytest.mark.parametrize(
        "invalid_expected_groups",
        [
            [("T1", "12345", "2023-01-01")],
            pd.DataFrame({"visit_type": ["T1"], "participant_id": ["12345"], "measurement_date": ["2023-01-01"]}),
        ],
    )
    def test_expected_groups_raises_on_invalid_type(self, example_dmo_data, invalid_expected_groups):
        with pytest.raises(TypeError, match="expected_groups"):
            DmoAggregator(**DmoAggregator.PredefinedParameters.primary_multi_day).aggregate(
                example_dmo_data, expected_groups=invalid_expected_groups
            )

    @pytest.mark.parametrize(
        ("groupby", "expected_groups"),
        [
            (["measurement_date"], pd.Index(["2023-01-01", None], name="measurement_date")),
            (
                ["visit_type", "participant_id", "measurement_date"],
                pd.MultiIndex.from_tuples(
                    [("T1", "12345", "2023-01-01"), ("T1", "12345", np.nan)],
                    names=["visit_type", "participant_id", "measurement_date"],
                ),
            ),
            (
                ["visit_type", "participant_id", "measurement_date"],
                pd.MultiIndex.from_arrays(
                    [
                        pd.Index(["T1", "T1"], dtype="string"),
                        pd.Index(["12345", pd.NA], dtype="string"),
                        pd.Index(["2023-01-01", "2023-01-02"], dtype="string"),
                    ],
                    names=["visit_type", "participant_id", "measurement_date"],
                ),
            ),
        ],
    )
    def test_expected_groups_raises_on_missing_keys(self, example_dmo_data, groupby, expected_groups):
        with pytest.raises(ValueError, match="missing"):
            DmoAggregator(groupby=groupby).aggregate(example_dmo_data, expected_groups=expected_groups)

    def test_expected_groups_preserves_ordered_categorical_levels(self):
        cat_dtype = pd.CategoricalDtype(categories=["T2", "T1"], ordered=True)
        wb_dmos = pd.DataFrame(
            {
                "visit_type": pd.Categorical(["T1"], dtype=cat_dtype),
                "measurement_date": pd.Series(["2023-01-01"], dtype="string"),
                "wb_id": [0],
                "duration_s": [15.0],
                "walking_speed_mps": [1.1],
            }
        )
        expected = pd.MultiIndex.from_tuples(
            [("T2", "2023-01-01"), ("T1", "2023-01-01")],
            names=["visit_type", "measurement_date"],
        )
        agg = DmoAggregator(groupby=["visit_type", "measurement_date"]).aggregate(wb_dmos, expected_groups=expected)
        assert agg.aggregated_data_.index.levels[0].dtype == cat_dtype
        assert list(agg.aggregated_data_.index) == [("T2", "2023-01-01"), ("T1", "2023-01-01")]

        # Also check 1D ordered Categorical index
        agg_1d = DmoAggregator(groupby=["visit_type"]).aggregate(
            wb_dmos, expected_groups=pd.Index(["T1", "T2"], name="visit_type")
        )
        assert agg_1d.aggregated_data_.index.dtype == cat_dtype
        assert list(agg_1d.aggregated_data_.index) == ["T2", "T1"]

    def test_empty_expected_groups_preserves_observed_index_dtype_and_timezone(self):
        # Large int64 IDs must not be coerced to float64 by an empty float64 expected_groups index
        large_id = (1 << 53) + 1
        wb_int = pd.DataFrame(
            {
                "participant_id": pd.Series([large_id], dtype="int64"),
                "wb_id": [0],
                "duration_s": [15.0],
                "walking_speed_mps": [1.1],
            }
        )
        empty_float_expected = pd.Index([], dtype="float64", name="participant_id")
        agg_int = DmoAggregator(groupby=["participant_id"]).aggregate(wb_int, expected_groups=empty_float_expected)
        assert agg_int.aggregated_data_.index.dtype == "int64"
        assert agg_int.aggregated_data_.index[0] == large_id

        # Timezone-aware DatetimeIndex must not lose its timezone when expected_groups is empty tz-naive
        ts = pd.Timestamp("2023-01-01 00:00:00", tz="Europe/Berlin")
        wb_tz = pd.DataFrame(
            {
                "measurement_date": pd.DatetimeIndex([ts]),
                "wb_id": [0],
                "duration_s": [15.0],
                "walking_speed_mps": [1.1],
            }
        )
        empty_naive_expected = pd.DatetimeIndex([], name="measurement_date")
        agg_tz = DmoAggregator(groupby=["measurement_date"]).aggregate(wb_tz, expected_groups=empty_naive_expected)
        assert agg_tz.aggregated_data_.index.tz == ts.tz
        assert agg_tz.aggregated_data_.index[0] == ts

    def test_expected_groups_mixed_incomparable_labels_on_empty_wb_dmos(self):
        empty_wb = pd.DataFrame(columns=["participant_id", "wb_id", "duration_s", "walking_speed_mps"])
        expected = pd.Index([2, "b", 1, "a"], dtype="object", name="participant_id")
        agg = DmoAggregator(groupby=["participant_id"]).aggregate(empty_wb, expected_groups=expected)
        assert list(agg.aggregated_data_.index) == [2, "b", 1, "a"]
        assert (agg.aggregated_data_["wb_all", "", "count"] == 0).fillna(False).all()

    def test_expected_groups_duration_only_empty_wb_dmos(self):
        empty_dur_only = pd.DataFrame(columns=["participant_id", "wb_id", "duration_s"])
        expected = pd.Index(["p1", "p2"], dtype="string", name="participant_id")
        agg = DmoAggregator(groupby=["participant_id"]).aggregate(empty_dur_only, expected_groups=expected)
        assert agg.aggregated_data_.index.equals(expected)
        for col, values in agg.aggregated_data_.items():
            if col[-1] in ("count", "sum"):
                assert values.eq(0).fillna(False).all()
            else:
                assert values.isna().all()

    @pytest.mark.parametrize("float_dtype", ["float32", "Float32", "Float64"])
    def test_float_dtypes_preserved_with_and_without_expected_groups(self, float_dtype):
        wb_dmos = pd.DataFrame(
            {
                "measurement_date": pd.Series(["2023-01-01", "2023-01-01"], dtype="string"),
                "wb_id": [0, 1],
                "duration_s": pd.Series([15.0, 35.0], dtype=float_dtype),
                "walking_speed_mps": pd.Series([1.1, 1.2], dtype=float_dtype),
            }
        ).set_index(["measurement_date", "wb_id"])
        mask = wb_dmos.notna()
        mask["duration_s"] = False

        # Ungrouped call without expected_groups preserves float dtype
        agg_pop = DmoAggregator(groupby=None).aggregate(wb_dmos)
        assert agg_pop.aggregated_data_[("wb_all", "duration_s", "sum")].dtype == float_dtype
        assert agg_pop.aggregated_data_[("wb_30", "walking_speed_mps", "mean")].dtype == float_dtype

        # Expected-only zero-WB group matches masked-day dtypes and values
        day1 = pd.Index(["2023-01-01"], dtype="string", name="measurement_date")
        masked_row = (
            DmoAggregator(groupby=["measurement_date"])
            .aggregate(wb_dmos, wb_dmos_mask=mask, expected_groups=day1)
            .aggregated_data_
        )
        expected = pd.Index(["2023-01-01", "2023-01-02"], dtype="string", name="measurement_date")
        agg_exp = DmoAggregator(groupby=["measurement_date"]).aggregate(wb_dmos, expected_groups=expected)
        expected_zero = masked_row.copy()
        expected_zero.index = pd.Index(["2023-01-02"], dtype="string", name="measurement_date")
        assert_frame_equal(agg_exp.aggregated_data_.loc[["2023-01-02"]], expected_zero)


class TestBaseAggregator:
    def test_expected_groups_interface_and_subclass_helpers(self):
        sig = inspect.signature(BaseAggregator.aggregate)
        assert "expected_groups" in sig.parameters
        assert sig.parameters["expected_groups"].default is None
        assert sig.parameters["expected_groups"].kind is inspect.Parameter.KEYWORD_ONLY

        @base_aggregator_docfiller
        class _DummyAggregator(BaseAggregator):
            """Dummy aggregator.

            Other Parameters
            ----------------
            %(other_parameters)s

            Attributes
            ----------
            %(aggregated_data_)s
            """

            def __init__(self, groupby: list[str] | None = None) -> None:
                self.groupby = groupby

            def aggregate(self, wb_dmos: pd.DataFrame, *, expected_groups=None, **_):
                self.wb_dmos = wb_dmos
                self.expected_groups = expected_groups
                expected_index = self._normalize_expected_groups(expected_groups, self.groupby)
                agg = wb_dmos.groupby(self.groupby).agg(wb_count=("duration_s", "count"))
                if expected_index is not None:
                    agg = self._reindex_expected_groups(agg, expected_index)
                    agg["wb_count"] = agg["wb_count"].fillna(0).astype("Int64")
                self.aggregated_data_ = agg
                return self

        wb = pd.DataFrame({"day": ["2023-01-01"], "duration_s": [15.0]})
        with pytest.raises(ValueError, match="expected_groups"):
            _DummyAggregator(groupby=["day"]).aggregate(wb)

        expected = pd.Index(["2023-01-01", "2023-01-02"], name="day")
        result = _DummyAggregator(groupby=["day"]).aggregate(wb, expected_groups=expected)
        assert list(result.aggregated_data_.index) == ["2023-01-01", "2023-01-02"]
        assert list(result.aggregated_data_["wb_count"]) == [1, 0]

        # Sequence (e.g., tuple) groupby is also supported by _normalize_expected_groups
        normalized = BaseAggregator._normalize_expected_groups(expected, ("day",))
        assert normalized.equals(expected)


def test_turning_percentage_weighted_by_valid_duration():
    column = ("wb_all", "turning_percentage", "weighted_mean")
    bouts = pd.DataFrame(
        {"day": [1, 1, 1, 2], "duration_s": [10, 30, 20, 10], "turning_percentage": [100, 0, 50, 0]}
    ).rename_axis("wb_id")
    mask = pd.DataFrame(True, index=bouts.index, columns=["duration_s", "turning_percentage"])
    mask.loc[2, "turning_percentage"] = False
    mask["day"] = bouts["day"]
    result = (
        DmoAggregator(groupby=["day"])
        .aggregate(bouts, wb_dmos_mask=mask, expected_groups=pd.Index([1, 2, 3], name="day"))
        .aggregated_data_
    )
    assert result.loc[1, column] == 25
    assert result.loc[2, column] == 0
    assert pd.isna(result.loc[3, column])


@pytest.mark.parametrize("dtype", ["int8", "uint8", "UInt8", "float64"])
def test_turning_percentage_with_compact_inputs(dtype):
    bouts = pd.DataFrame({"duration_s": [10, 30], "turning_percentage": [100, 0]}, dtype=dtype).rename_axis("wb_id")
    result = DmoAggregator().aggregate(bouts).aggregated_data_
    assert result["wb_all", "turning_percentage", "weighted_mean"].item() == 25


def test_speed_available_without_duration():
    bouts = pd.DataFrame({"walking_speed_mps": [1.0]}).rename_axis("wb_id")
    with pytest.warns(UserWarning, match="duration_s"):
        result = DmoAggregator().aggregate(bouts).aggregated_data_
    assert result["wb_all", "walking_speed_mps", "mean"].item() == 1
    assert "wb_60" not in result
