import numpy as np
import pandas as pd
import pytest
from pandas._testing import assert_frame_equal
from tpcp.testing import TestAlgorithmMixin

from mobgap.aggregation import DmoAggregator, get_default_sdmo_aggregations
from mobgap.utils.df_operations import flatten_multiindex

DAILY_GROUPS = ("visit_type", "participant_id", "measurement_date")


@pytest.fixture
def example_sdmo_data():
    return pd.DataFrame(
        {
            "visit_type": ["T1"] * 4,
            "participant_id": ["P001", "P001", "P002", "P002"],
            "measurement_date": ["2026-01-01"] * 4,
            "wb_id": [0, 1, 0, 1],
            "duration_s": [12.0, 20.0, 35.0, 75.0],
            "rms_acc_is": [1.0, 3.0, 2.0, 6.0],
            "cv_stride_duration_s": [5.0, 15.0, 10.0, 30.0],
        }
    ).set_index(["visit_type", "participant_id", "measurement_date", "wb_id"])


@pytest.fixture
def expected_groups(example_sdmo_data):
    return example_sdmo_data.index.droplevel("wb_id").unique()


@pytest.fixture
def dummy_dmo_data_mask(example_sdmo_data):
    return pd.DataFrame(
        np.full(example_sdmo_data.shape, True), index=example_sdmo_data.index, columns=example_sdmo_data.columns
    )


class TestMetaDmoAggregator(TestAlgorithmMixin):
    __test__ = True

    ALGORITHM_CLASS = DmoAggregator

    @pytest.fixture
    def after_action_instance(self, example_sdmo_data, expected_groups):
        return self.ALGORITHM_CLASS(
            **DmoAggregator.PredefinedParameters.sensor_based_outcomes, groupby=DAILY_GROUPS
        ).aggregate(example_sdmo_data, expected_groups=expected_groups)


class TestSecondaryDmos:
    def test_default_statistics_are_calculated_separately_per_group(self, example_sdmo_data, expected_groups):
        result = DmoAggregator(
            **DmoAggregator.PredefinedParameters.sensor_based_outcomes, groupby=DAILY_GROUPS
        ).aggregate(example_sdmo_data, expected_groups=expected_groups)
        expected = pd.DataFrame(
            {
                "wb_all__rms_acc_is__mean": [2.0, 4.0],
                "wb_all__rms_acc_is__median": [2.0, 4.0],
                "wb_all__rms_acc_is__std": [np.sqrt(2), np.sqrt(8)],
                "wb_all__rms_acc_is__p10": [1.2, 2.4],
                "wb_all__rms_acc_is__p90": [2.8, 5.6],
            },
            index=example_sdmo_data.index.droplevel("wb_id").unique(),
        )
        assert_frame_equal(flatten_multiindex(result.aggregated_data_)[expected.columns], expected)

    @pytest.mark.parametrize("n_rows", [0, 2])
    def test_expected_groups_without_bouts_have_missing_statistics(self, example_sdmo_data, expected_groups, n_rows):
        result = (
            DmoAggregator(**DmoAggregator.PredefinedParameters.sensor_based_outcomes, groupby=DAILY_GROUPS)
            .aggregate(example_sdmo_data.iloc[:n_rows], expected_groups=expected_groups)
            .aggregated_data_
        )
        pd.testing.assert_index_equal(result.index, expected_groups)
        assert ("wb_all", "rms_acc_is", "median") in result
        assert result.iloc[n_rows // 2 :].drop(columns="count", level="aggregation").isna().all().all()

    def test_observed_and_expected_groups_survive_duration_filter(self, example_sdmo_data):
        data = example_sdmo_data.iloc[:2].reset_index()[["participant_id", "wb_id", "duration_s", "rms_acc_is"]]
        result = (
            DmoAggregator(
                groupby=["participant_id"],
                duration_bins=[("long", (60, None))],
                aggregations=get_default_sdmo_aggregations,
            )
            .aggregate(data, expected_groups=pd.Index(["P002"], name="participant_id"))
            .aggregated_data_
        )
        pd.testing.assert_index_equal(result.index, pd.Index(["P001", "P002"], name="participant_id"))
        assert result["long", "rms_acc_is", "mean"].isna().all()
        assert result["long", "", "count"].eq(0).fillna(False).all()

    def test_reuse_without_measurements_replaces_filtered_bouts(self):
        data = pd.DataFrame({"wb_id": [0, 1], "duration_s": [12.0, 20.0], "x": [1.0, 3.0]})
        aggregator = DmoAggregator(aggregations=get_default_sdmo_aggregations).aggregate(data)
        durations = data.loc[[1], ["wb_id", "duration_s"]]
        aggregator.aggregate(durations, wb_dmos_mask=durations.assign(duration_s=False))
        assert_frame_equal(aggregator.filtered_wb_dmos_, durations.set_index("wb_id").assign(duration_s=np.nan))
        assert "x" not in aggregator.aggregated_data_.columns.get_level_values("measure")
        assert aggregator.aggregated_data_["wb_all", "", "count"].item() == 0

    def test_expected_groups_required_only_when_grouping(self, example_sdmo_data, expected_groups):
        with pytest.raises(ValueError, match="expected_groups.*must be provided"):
            DmoAggregator(**DmoAggregator.PredefinedParameters.sensor_based_outcomes, groupby=DAILY_GROUPS).aggregate(
                example_sdmo_data
            )
        with pytest.raises(ValueError, match="expected_groups.*can only be used"):
            DmoAggregator().aggregate(example_sdmo_data, expected_groups=expected_groups)

    def test_mask_is_applied_per_measure(self):
        wb_dmos = pd.DataFrame(
            {"duration_s": [12.0, 20.0], "x": [1.0, 3.0], "y": [10.0, 20.0]},
            index=pd.Index([0, 1], name="wb_id"),
        )
        wb_dmos_mask = pd.DataFrame(True, index=wb_dmos.index, columns=wb_dmos.columns)
        wb_dmos_mask.loc[0, "x"] = False
        original_data = wb_dmos.copy(deep=True)
        original_mask = wb_dmos_mask.copy(deep=True)

        result = DmoAggregator(
            groupby=None,
            duration_bins=[("wb_all", None)],
            aggregations=get_default_sdmo_aggregations,
            unique_wb_id_column="wb_id",
        ).aggregate(wb_dmos, wb_dmos_mask=wb_dmos_mask)

        assert result.aggregated_data_.loc["all_wbs", ("wb_all", "x", "mean")] == 3.0
        assert result.aggregated_data_.loc["all_wbs", ("wb_all", "y", "mean")] == 15.0
        assert_frame_equal(wb_dmos, original_data)
        assert_frame_equal(wb_dmos_mask, original_mask)

    def test_wb_id_can_be_a_column(self):
        wb_dmos = pd.DataFrame({"wb_id": [0, 1], "duration_s": [12.0, 20.0], "x": [1.0, 3.0]})

        result = DmoAggregator(
            groupby=None,
            duration_bins=[("wb_all", None)],
            aggregations=get_default_sdmo_aggregations,
            unique_wb_id_column="wb_id",
        ).aggregate(wb_dmos)

        assert result.aggregated_data_.loc["all_wbs", ("wb_all", "x", "mean")] == 2.0
        assert all("wb_id" not in column for column in result.aggregated_data_.columns)

    def test_empty_recording_calls_each_custom_metric(self):
        data = pd.DataFrame({"wb_id": [0], "duration_s": [10.0], "x": [1.0]}).iloc[:0]
        calls = []

        def custom(x):
            calls.append((x.name, len(x)))
            return None

        result = DmoAggregator(duration_bins=[("wb_all", None)], aggregations=[("x", [len, custom])]).aggregate(data)
        assert calls == [("x", 0)]
        assert result.aggregated_data_["wb_all", "x", "len"].item() == 0
        assert pd.isna(result.aggregated_data_["wb_all", "x", "custom"].item())

    def test_raise_error_on_wrong_data(self, expected_groups):
        with pytest.raises(ValueError, match="Not all groupby columns"):
            DmoAggregator(
                **DmoAggregator.PredefinedParameters.sensor_based_outcomes,
                groupby=DAILY_GROUPS,
            ).aggregate(pd.DataFrame({"duration_s": [12.0], "rms_acc_is": [1.0]}), expected_groups=expected_groups)

    def test_raise_error_on_wrong_groupby(self, example_sdmo_data, expected_groups):
        with pytest.raises(ValueError, match="index level names"):
            DmoAggregator(
                **DmoAggregator.PredefinedParameters.sensor_based_outcomes, groupby=["do", "not", "exist"]
            ).aggregate(example_sdmo_data, expected_groups=expected_groups)

    def test_raise_error_on_wrong_data_mask(self, example_sdmo_data, dummy_dmo_data_mask, expected_groups):
        with pytest.raises(ValueError):
            DmoAggregator(
                **DmoAggregator.PredefinedParameters.sensor_based_outcomes,
                groupby=DAILY_GROUPS,
            ).aggregate(example_sdmo_data, expected_groups=expected_groups, wb_dmos_mask=dummy_dmo_data_mask.iloc[:-1])

    def test_raise_warning_on_missing_duration_column(self, example_sdmo_data, expected_groups):
        with pytest.warns(UserWarning):
            DmoAggregator(
                **DmoAggregator.PredefinedParameters.sensor_based_outcomes,
                groupby=DAILY_GROUPS,
            ).aggregate(example_sdmo_data.drop(columns=["duration_s"]), expected_groups=expected_groups)

    def test_nan_considered_true(self, example_sdmo_data, dummy_dmo_data_mask, expected_groups):
        data = example_sdmo_data.copy()
        data_mask_wit_nan = dummy_dmo_data_mask.copy().replace(True, np.nan)

        agg_with_nan = DmoAggregator(
            **DmoAggregator.PredefinedParameters.sensor_based_outcomes,
            groupby=DAILY_GROUPS,
        ).aggregate(data, expected_groups=expected_groups, wb_dmos_mask=data_mask_wit_nan)
        agg_without_nan = DmoAggregator(
            **DmoAggregator.PredefinedParameters.sensor_based_outcomes,
            groupby=DAILY_GROUPS,
        ).aggregate(data, expected_groups=expected_groups, wb_dmos_mask=dummy_dmo_data_mask)

        assert_frame_equal(agg_with_nan.aggregated_data_, agg_without_nan.aggregated_data_)


def test_infinities_are_missing_per_measure_without_changing_original_bouts():
    data = pd.DataFrame(
        {
            "wb_id": [1, 2, 3, 4, 5],
            "duration_s": [15.0] * 5,
            "x": [1.0, np.inf, -np.inf, np.nan, 3.0],
            "y": [2.0, 4.0, 6.0, 8.0, 20.0],
            "z": [np.inf] * 5,
        }
    )
    original = data.copy()
    agg = DmoAggregator(**DmoAggregator.PredefinedParameters.sensor_based_outcomes).aggregate(data)
    assert_frame_equal(data, original)
    assert_frame_equal(agg.filtered_wb_dmos_, original.set_index("wb_id").replace([np.inf, -np.inf], np.nan))
    row = flatten_multiindex(agg.aggregated_data_).loc["all_wbs"]
    assert row["wb_all__x__median"] == 2
    assert row["wb_all__x__p90"] == pytest.approx(2.8)
    assert row["wb_all__y__median"] == 6
    assert row["wb_all__y__mean"] == 8
    assert row["wb_all__x__mean"] == 2
    assert pd.isna(row["wb_all__z__median"])
