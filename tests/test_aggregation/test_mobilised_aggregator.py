import numpy as np
import pandas as pd
import pytest
from pandas._testing import assert_frame_equal
from tpcp.testing import TestAlgorithmMixin

from mobgap import PROJECT_ROOT
from mobgap.aggregation import MobilisedAggregator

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


@pytest.fixture
def example_dmo_data_partial(example_dmo_data):
    drop_columns = ["n_steps", "n_turns"]
    return example_dmo_data.drop(columns=drop_columns)


@pytest.fixture
def example_dmo_reference_partial(example_dmo_reference):
    drop_columns = ["wbsteps_all_sum", "turns_all_sum"]
    return example_dmo_reference.drop(columns=drop_columns)


class TestMetaMobilisedAggregator(TestAlgorithmMixin):
    __test__ = True

    ALGORITHM_CLASS = MobilisedAggregator

    @pytest.fixture
    def after_action_instance(self, example_dmo_data):
        return self.ALGORITHM_CLASS().aggregate(
            example_dmo_data.iloc[:10],
            wb_dmos_mask=None,
        )


class TestMobilisedAggregator:
    """Tests for MobilisedAggregator."""

    # columns that show deviations from reference data because of differences in quantile calculation.
    # Walkdur was also rounded differently in the reference data, so we also include it here.
    uncertain_columns = ["ws_30_p90", "cadence_30_p90", "walkdur_all_sum"]

    @pytest.mark.parametrize(
        ("data", "reference"),
        [("example_dmo_data", "example_dmo_reference"), ("example_dmo_data_partial", "example_dmo_reference_partial")],
    )
    def test_reference_data(self, data, reference, request):
        data = request.getfixturevalue(data).rename(columns={"n_steps": "n_raw_initial_contacts"})
        reference = request.getfixturevalue(reference).sort_index(axis=1)
        reference["walkdur_all_sum"] *= 60  # 10.7.2025: we decided to change the reference data to use minutes instead
        # of hours

        agg = MobilisedAggregator(**MobilisedAggregator.PredefinedParameters.cvs_dmo_data).aggregate(data)
        output = agg.aggregated_data_.sort_index(axis=1)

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

    def test_reference_data_with_duration_mask(self, example_dmo_data, dummy_dmo_data_mask, example_dmo_reference):
        data = example_dmo_data.rename(columns={"n_steps": "n_raw_initial_contacts"})
        dummy_dmo_data_mask = dummy_dmo_data_mask.rename(columns={"n_steps": "n_raw_initial_contacts"}).copy()
        # If all durations are false, all data should be dropped
        dummy_dmo_data_mask.loc[:, "duration_s"] = False
        agg = MobilisedAggregator(
            **MobilisedAggregator.PredefinedParameters.cvs_dmo_data,
        ).aggregate(data, wb_dmos_mask=dummy_dmo_data_mask)
        count_cols = [
            "wb_all_sum",
            "wb_10_sum",
            "wb_1030_sum",
            "wb_30_sum",
            "wb_60_sum",
            "wbsteps_all_sum",
            "turns_all_sum",
        ]
        for col in count_cols:
            assert (agg.aggregated_data_[col] == 0).all(), col
            assert agg.aggregated_data_[col].dtype == "Int64", col
        assert (agg.aggregated_data_["walkdur_all_sum"] == 0.0).all()
        assert agg.aggregated_data_["walkdur_all_sum"].dtype == "float64"
        # Check for all non-count/non-sum columns that they are all NaN
        metric_cols = [c for c in agg.aggregated_data_.columns if c not in [*count_cols, "walkdur_all_sum"]]
        for col in metric_cols:
            assert agg.aggregated_data_[col].isna().all(), col

    def test_raise_error_on_wrong_data(self):
        with pytest.raises(ValueError):
            MobilisedAggregator(
                **MobilisedAggregator.PredefinedParameters.cvs_dmo_data,
            ).aggregate(pd.DataFrame(np.random.rand(10, 10)))

    def test_raise_error_on_wrong_groupby(self, example_dmo_data):
        with pytest.raises(ValueError):
            MobilisedAggregator(
                **{**MobilisedAggregator.PredefinedParameters.cvs_dmo_data, "groupby": ["do", "not", "exist"]}
            ).aggregate(example_dmo_data)

    def test_raise_error_on_wrong_data_mask(self, example_dmo_data, dummy_dmo_data_mask):
        with pytest.raises(ValueError):
            MobilisedAggregator(
                **MobilisedAggregator.PredefinedParameters.cvs_dmo_data,
            ).aggregate(example_dmo_data, wb_dmos_mask=dummy_dmo_data_mask.iloc[:10])

    def test_raise_warning_on_missing_duration_column(self, example_dmo_data):
        with pytest.warns(UserWarning):
            MobilisedAggregator(
                **MobilisedAggregator.PredefinedParameters.cvs_dmo_data,
            ).aggregate(example_dmo_data.drop(columns=["duration_s"]))

    def test_input_not_modified(self, example_dmo_data, dummy_dmo_data_mask):
        data = example_dmo_data.copy()
        data_mask = dummy_dmo_data_mask.copy()
        agg = MobilisedAggregator(
            **MobilisedAggregator.PredefinedParameters.cvs_dmo_data,
        ).aggregate(data, wb_dmos_mask=data_mask)
        # check that no rows were dropped
        assert data.shape == agg.filtered_wb_dmos_.shape
        # check that input data is still the same
        assert_frame_equal(data, agg.wb_dmos)
        assert_frame_equal(data_mask, agg.wb_dmos_mask)

    def test_nan_considered_true(self, example_dmo_data, dummy_dmo_data_mask):
        data = example_dmo_data.copy()
        data_mask = dummy_dmo_data_mask.copy()
        data_mask_wit_nan = data_mask.copy().replace(True, np.nan).infer_objects()

        agg_with_nan = MobilisedAggregator(
            **MobilisedAggregator.PredefinedParameters.cvs_dmo_data,
        ).aggregate(data, wb_dmos_mask=data_mask_wit_nan)
        agg_without_nan = MobilisedAggregator(
            **MobilisedAggregator.PredefinedParameters.cvs_dmo_data,
        ).aggregate(data, wb_dmos_mask=data_mask)

        assert_frame_equal(agg_with_nan.aggregated_data_, agg_without_nan.aggregated_data_)

    def test_no_grouping(self, example_dmo_data, dummy_dmo_data_mask):
        data = example_dmo_data.copy()
        data_mask = dummy_dmo_data_mask.copy()
        agg = MobilisedAggregator(
            **(MobilisedAggregator.PredefinedParameters.cvs_dmo_data | dict(groupby=None))
        ).aggregate(data, wb_dmos_mask=data_mask)

        assert len(agg.aggregated_data_) == 1
        assert agg.aggregated_data_.index[0] == "all_wbs"

    def test_alternative_names(self, example_dmo_data):
        data = example_dmo_data.copy()
        # With alternative names
        agg = MobilisedAggregator().aggregate(data)
        # Without alternative names
        agg_original = MobilisedAggregator(**MobilisedAggregator.PredefinedParameters.cvs_dmo_data).aggregate(data)

        assert len(set(agg.aggregated_data_.columns).intersection(set(agg_original.aggregated_data_.columns))) == 0
        assert len(agg_original.aggregated_data_.columns) == len(agg.aggregated_data_.columns)

    @pytest.mark.parametrize("use_original_names", [True, False])
    def test_expected_groups_zero_wb_matches_masked_day(
        self, example_dmo_data, dummy_dmo_data_mask, use_original_names
    ):
        data = example_dmo_data.rename(columns={"n_steps": "n_raw_initial_contacts"})
        mask = dummy_dmo_data_mask.rename(columns={"n_steps": "n_raw_initial_contacts"}).copy()
        mask.loc[:, "duration_s"] = False

        params = MobilisedAggregator.PredefinedParameters.cvs_dmo_data | {"use_original_names": use_original_names}
        masked_agg = MobilisedAggregator(**params).aggregate(data, wb_dmos_mask=mask)
        observed_agg = MobilisedAggregator(**params).aggregate(data)

        expected_groups = pd.MultiIndex.from_arrays(
            [
                pd.Index(["T1", "T1"], dtype="string"),
                pd.Index(["12345", "12345"], dtype="string"),
                pd.Index(["2023-01-01", "2023-01-02"], dtype="string"),
            ],
            names=["visit_type", "participant_id", "measurement_date"],
        )
        agg = MobilisedAggregator(**params).aggregate(data, expected_groups=expected_groups)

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

    @pytest.mark.parametrize("use_original_names", [True, False])
    @pytest.mark.parametrize("empty_kind", ["typed", "object_columns", "with_empty_mask"])
    def test_expected_groups_empty_wb_dmos(self, example_dmo_data, dummy_dmo_data_mask, use_original_names, empty_kind):
        data = example_dmo_data.rename(columns={"n_steps": "n_raw_initial_contacts"})
        mask = dummy_dmo_data_mask.rename(columns={"n_steps": "n_raw_initial_contacts"}).copy()
        mask.loc[:, "duration_s"] = False

        params = MobilisedAggregator.PredefinedParameters.cvs_dmo_data | {"use_original_names": use_original_names}
        masked_row = MobilisedAggregator(**params).aggregate(data, wb_dmos_mask=mask).aggregated_data_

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

        agg = MobilisedAggregator(**params).aggregate(
            empty_data,
            wb_dmos_mask=empty_mask,
            expected_groups=expected_groups,
        )

        sorted_expected = expected_groups.sort_values()
        expected_df = pd.concat([masked_row, masked_row])
        expected_df.index = sorted_expected
        assert_frame_equal(agg.aggregated_data_, expected_df)
        assert agg.filtered_wb_dmos_.empty

    def test_expected_groups_input_formats(self, example_dmo_data):
        data = example_dmo_data.rename(columns={"n_steps": "n_raw_initial_contacts"})
        params = MobilisedAggregator.PredefinedParameters.cvs_dmo_data

        idx_expected = pd.MultiIndex.from_arrays(
            [
                pd.Index(["T1", "T1"], dtype="string"),
                pd.Index(["12345", "12345"], dtype="string"),
                pd.Index(["2023-01-01", "2023-01-02"], dtype="string"),
            ],
            names=["visit_type", "participant_id", "measurement_date"],
        )
        reordered_idx = idx_expected.reorder_levels(["measurement_date", "visit_type", "participant_id"])
        df_columns = pd.DataFrame(
            {
                "visit_type": pd.Series(["T1", "T1"], dtype="string"),
                "participant_id": pd.Series(["12345", "12345"], dtype="string"),
                "measurement_date": pd.Series(["2023-01-01", "2023-01-02"], dtype="string"),
                "wear_time_min": [720.0, 680.0],
            }
        )
        df_index = pd.DataFrame({"wear_time_min": [720.0, 680.0]}, index=idx_expected)
        df_mixed = pd.DataFrame(
            {"measurement_date": pd.array(["2023-01-01", "2023-01-02"], dtype="string")},
            index=idx_expected.droplevel("measurement_date"),
        )

        df_columns_before = df_columns.copy()
        baseline = MobilisedAggregator(**params).aggregate(data, expected_groups=idx_expected).aggregated_data_
        assert baseline.index.equals(idx_expected)
        for candidate in [reordered_idx, df_columns, df_index, df_mixed]:
            result = MobilisedAggregator(**params).aggregate(data, expected_groups=candidate).aggregated_data_
            assert_frame_equal(result, baseline)
        assert_frame_equal(df_columns, df_columns_before)

    def test_expected_groups_single_groupby_column(self, example_dmo_data):
        data = example_dmo_data.rename(columns={"n_steps": "n_raw_initial_contacts"})
        params = {"groupby": ["measurement_date"], "unique_wb_id_column": "wb_id", "use_original_names": False}

        idx_1d = pd.Index(["2023-01-01", "2023-01-02"], dtype="string", name="measurement_date")
        idx_multi_1lvl = pd.MultiIndex.from_arrays([idx_1d], names=["measurement_date"])
        df_1d = pd.DataFrame({"measurement_date": idx_1d, "valid": [True, True]})

        res_1d = MobilisedAggregator(**params).aggregate(data, expected_groups=idx_1d).aggregated_data_
        res_multi = MobilisedAggregator(**params).aggregate(data, expected_groups=idx_multi_1lvl).aggregated_data_
        res_df = MobilisedAggregator(**params).aggregate(data, expected_groups=df_1d).aggregated_data_

        assert res_1d.index.equals(idx_1d)
        assert res_1d.loc["2023-01-02", "wb_all__count"] == 0
        assert res_1d.loc["2023-01-02", "total_walking_duration_min"] == 0.0
        assert pd.isna(res_1d.loc["2023-01-02", "wb_all__duration_s__avg"])
        assert_frame_equal(res_multi, res_1d)
        assert_frame_equal(res_df, res_1d)

    def test_expected_groups_union_deduplication_and_empty_expected(self, example_dmo_data):
        data = example_dmo_data.rename(columns={"n_steps": "n_raw_initial_contacts"})
        params = MobilisedAggregator.PredefinedParameters.cvs_dmo_data

        # Expected groups containing only a new group (observed group must still be kept) + duplicates
        expected_with_dups = pd.MultiIndex.from_arrays(
            [
                pd.Index(["T1", "T1"], dtype="string"),
                pd.Index(["12345", "12345"], dtype="string"),
                pd.Index(["2023-01-02", "2023-01-02"], dtype="string"),
            ],
            names=["visit_type", "participant_id", "measurement_date"],
        )
        agg = MobilisedAggregator(**params).aggregate(data, expected_groups=expected_with_dups)
        assert list(agg.aggregated_data_.index) == [
            ("T1", "12345", "2023-01-01"),
            ("T1", "12345", "2023-01-02"),
        ]
        assert agg.aggregated_data_.loc[("T1", "12345", "2023-01-01"), "wb_all_sum"] == len(data)
        assert agg.aggregated_data_.loc[("T1", "12345", "2023-01-02"), "wb_all_sum"] == 0

        # Empty expected_groups still keeps observed groups
        empty_expected = expected_with_dups[:0]
        agg_empty_exp = MobilisedAggregator(**params).aggregate(data, expected_groups=empty_expected)
        agg_default = MobilisedAggregator(**params).aggregate(data)
        assert_frame_equal(agg_empty_exp.aggregated_data_, agg_default.aggregated_data_)

    def test_expected_groups_partial_columns_without_duration(self, example_dmo_data):
        data = example_dmo_data.rename(columns={"n_steps": "n_raw_initial_contacts"}).drop(columns=["duration_s"])
        params = MobilisedAggregator.PredefinedParameters.cvs_dmo_data
        expected_groups = pd.MultiIndex.from_arrays(
            [
                pd.Index(["T1", "T1"], dtype="string"),
                pd.Index(["12345", "12345"], dtype="string"),
                pd.Index(["2023-01-01", "2023-01-02"], dtype="string"),
            ],
            names=["visit_type", "participant_id", "measurement_date"],
        )
        with pytest.warns(UserWarning):
            agg = MobilisedAggregator(**params).aggregate(data, expected_groups=expected_groups)

        assert "walkdur_all_sum" not in agg.aggregated_data_.columns
        assert "wb_all_sum" not in agg.aggregated_data_.columns
        assert agg.aggregated_data_.loc[("T1", "12345", "2023-01-02"), "wbsteps_all_sum"] == 0
        assert agg.aggregated_data_.loc[("T1", "12345", "2023-01-02"), "turns_all_sum"] == 0
        assert agg.aggregated_data_["wbsteps_all_sum"].dtype == "Int64"
        assert agg.aggregated_data_["turns_all_sum"].dtype == "Int64"
        assert pd.isna(agg.aggregated_data_.loc[("T1", "12345", "2023-01-02"), "cadence_all_avg"])

    @pytest.mark.parametrize("groupby", [None, []])
    def test_expected_groups_raises_when_groupby_disabled(self, example_dmo_data, groupby):
        expected_groups = pd.Index(["2023-01-01"], name="measurement_date")
        with pytest.raises(ValueError, match="groupby"):
            MobilisedAggregator(groupby=groupby).aggregate(example_dmo_data, expected_groups=expected_groups)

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
            pd.DataFrame({"visit_type": ["T1"], "participant_id": ["12345"]}),  # missing column
            pd.DataFrame(
                [["T1", "T1", "12345", "2023-01-01"]],
                columns=["visit_type", "visit_type", "participant_id", "measurement_date"],
            ),  # duplicate column name
        ],
    )
    def test_expected_groups_raises_on_mismatched_names(self, example_dmo_data, bad_expected_groups):
        with pytest.raises(ValueError):
            MobilisedAggregator(**MobilisedAggregator.PredefinedParameters.cvs_dmo_data).aggregate(
                example_dmo_data, expected_groups=bad_expected_groups
            )

    def test_expected_groups_raises_on_invalid_type(self, example_dmo_data):
        with pytest.raises(TypeError, match="expected_groups"):
            MobilisedAggregator(**MobilisedAggregator.PredefinedParameters.cvs_dmo_data).aggregate(
                example_dmo_data, expected_groups=[("T1", "12345", "2023-01-01")]
            )
