import numpy as np
import pandas as pd
import pytest
from pandas._testing import assert_frame_equal
from tpcp.testing import TestAlgorithmMixin

from mobgap.aggregation import GenericAggregator, MobilisedAggregator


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


class TestMetaGenericAggregator(TestAlgorithmMixin):
    __test__ = True

    ALGORITHM_CLASS = GenericAggregator

    @pytest.fixture
    def after_action_instance(self, example_sdmo_data, expected_groups):
        return self.ALGORITHM_CLASS(**self.ALGORITHM_CLASS.PredefinedParameters.cvs_sdmo_data).aggregate(
            example_sdmo_data, expected_groups=expected_groups
        )


class TestGenericAggregator:
    def test_default_statistics_are_calculated_separately_per_group(self, example_sdmo_data, expected_groups):
        result = GenericAggregator(**GenericAggregator.PredefinedParameters.cvs_sdmo_data).aggregate(
            example_sdmo_data, expected_groups=expected_groups
        )
        expected = pd.DataFrame(
            {
                "all__rms_acc_is__mean": [2.0, 4.0],
                "all__rms_acc_is__median": [2.0, 4.0],
                "all__rms_acc_is__std": [np.sqrt(2), np.sqrt(8)],
                "all__rms_acc_is__p10": [1.2, 2.4],
                "all__rms_acc_is__p90": [2.8, 5.6],
            },
            index=example_sdmo_data.index.droplevel("wb_id").unique(),
        )
        assert_frame_equal(result.aggregated_data_[expected.columns], expected)

    @pytest.mark.parametrize("n_rows", [0, 2])
    def test_expected_groups_without_bouts_have_missing_statistics(self, example_sdmo_data, expected_groups, n_rows):
        result = (
            GenericAggregator(**GenericAggregator.PredefinedParameters.cvs_sdmo_data)
            .aggregate(example_sdmo_data.iloc[:n_rows], expected_groups=expected_groups)
            .aggregated_data_
        )
        pd.testing.assert_index_equal(result.index, expected_groups)
        assert "all__rms_acc_is__median" in result
        assert result.iloc[n_rows // 2 :].isna().all().all()

    def test_observed_and_expected_groups_survive_duration_filter(self, example_sdmo_data):
        data = example_sdmo_data.iloc[:2].reset_index()[["participant_id", "wb_id", "duration_s", "rms_acc_is"]]
        result = (
            GenericAggregator(groupby=["participant_id"], duration_filters={"long": (60, np.inf)})
            .aggregate(data, expected_groups=pd.Index(["P002"], name="participant_id"))
            .aggregated_data_
        )
        pd.testing.assert_index_equal(result.index, pd.Index(["P001", "P002"], name="participant_id"))
        assert result.isna().all().all()

    def test_observed_and_expected_groups_without_measurements(self, example_sdmo_data):
        data = example_sdmo_data.iloc[:2].reset_index()[["participant_id", "wb_id", "duration_s"]]
        with pytest.warns(UserWarning, match="No valid columns"):
            result = GenericAggregator(groupby=["participant_id"]).aggregate(
                data, expected_groups=pd.Index(["P002"], name="participant_id")
            )
        assert_frame_equal(
            result.aggregated_data_, pd.DataFrame(index=pd.Index(["P001", "P002"], name="participant_id"))
        )

    def test_reuse_without_measurements_replaces_filtered_bouts(self):
        data = pd.DataFrame({"wb_id": [0, 1], "duration_s": [12.0, 20.0], "x": [1.0, 3.0]})
        aggregator = GenericAggregator().aggregate(data)
        durations = data.loc[[1], ["wb_id", "duration_s"]]
        mask = durations.assign(duration_s=False)

        with pytest.warns(UserWarning, match="No valid columns"):
            aggregator.aggregate(durations, wb_dmos_mask=mask)

        assert_frame_equal(aggregator.filtered_wb_dmos_, durations.set_index("wb_id").assign(duration_s=np.nan))
        assert aggregator.aggregated_data_.empty

        with pytest.warns(UserWarning, match="No valid columns"):
            aggregator.aggregate(pd.DataFrame())
        assert_frame_equal(aggregator.filtered_wb_dmos_, pd.DataFrame())

    def test_empty_expected_groups_preserve_integer_keys_without_measurements(self):
        data = pd.DataFrame({"participant_id": [2**53 + 1], "wb_id": [0], "duration_s": [3.0]})
        expected = pd.Index([], dtype=float, name="participant_id")
        with pytest.warns(UserWarning, match="No valid columns"):
            result = GenericAggregator(groupby=["participant_id"]).aggregate(data, expected_groups=expected)
        pd.testing.assert_index_equal(result.aggregated_data_.index, pd.Index(data["participant_id"]))

    def test_expected_groups_required_only_when_grouping(self, example_sdmo_data, expected_groups):
        with pytest.raises(ValueError, match="expected_groups.*must be provided"):
            GenericAggregator(**GenericAggregator.PredefinedParameters.cvs_sdmo_data).aggregate(example_sdmo_data)
        with pytest.raises(ValueError, match="expected_groups.*can only be used"):
            GenericAggregator().aggregate(example_sdmo_data, expected_groups=expected_groups)

    def test_mask_is_applied_per_measure(self):
        wb_dmos = pd.DataFrame(
            {"duration_s": [12.0, 20.0], "x": [1.0, 3.0], "y": [10.0, 20.0]},
            index=pd.Index([0, 1], name="wb_id"),
        )
        wb_dmos_mask = pd.DataFrame(True, index=wb_dmos.index, columns=wb_dmos.columns)
        wb_dmos_mask.loc[0, "x"] = False
        original_data = wb_dmos.copy(deep=True)
        original_mask = wb_dmos_mask.copy(deep=True)

        result = GenericAggregator(
            groupby=None,
            duration_filters={"all": (0, np.inf)},
            metrics={"mean": "mean"},
            unique_wb_id_column="wb_id",
        ).aggregate(wb_dmos, wb_dmos_mask=wb_dmos_mask)

        assert result.aggregated_data_.loc["all_wbs", "all__x__mean"] == 3.0
        assert result.aggregated_data_.loc["all_wbs", "all__y__mean"] == 15.0
        assert_frame_equal(wb_dmos, original_data)
        assert_frame_equal(wb_dmos_mask, original_mask)

    def test_wb_id_can_be_a_column(self):
        wb_dmos = pd.DataFrame({"wb_id": [0, 1], "duration_s": [12.0, 20.0], "x": [1.0, 3.0]})

        result = GenericAggregator(
            groupby=None,
            duration_filters={"all": (0, np.inf)},
            metrics={"mean": "mean"},
            unique_wb_id_column="wb_id",
        ).aggregate(wb_dmos)

        assert result.aggregated_data_.loc["all_wbs", "all__x__mean"] == 2.0
        assert all("wb_id" not in column for column in result.aggregated_data_.columns)

    def test_default_duration_groups_match_mobilised_for_each_bout(self):
        # One bout per recording lets us compare membership, even when two groups have the same count.
        recordings = pd.Index(range(7), name="recording")
        data = pd.DataFrame({"wb_id": 0, "duration_s": [5, 10, 11, 30, 31, 60, 61], "x": 1}, index=recordings)
        generic = GenericAggregator(groupby=["recording"], metrics={"n": "count"})
        primary = MobilisedAggregator(groupby=["recording"])
        counts = generic.aggregate(data, expected_groups=recordings).aggregated_data_
        reference = primary.aggregate(data, expected_groups=recordings).aggregated_data_
        for group in ("all", "wb_0_10", "wb_10_30", "wb_10", "wb_30", "wb_30_60", "wb_60"):
            primary_group = "wb_all" if group == "all" else group
            assert counts[f"{group}__x__n"].eq(reference[f"{primary_group}__count"]).all()
        ranges = [f"wb_{group}__x__n" for group in ("0_10", "10_30", "30_60", "60")]
        assert counts[ranges].sum(axis=1).eq(1).all()

    def test_empty_groups_use_the_reduction_to_identify_counts(self):
        data = pd.DataFrame({"id": [1], "wb_id": [0], "duration_s": [10.0], "x": [np.nan]})
        result = (
            GenericAggregator(
                groupby=["id"],
                duration_filters={"all": (0, np.inf), "long": (30, np.inf)},
                metrics={
                    "valid": "count",
                    "rows": "size",
                    "unique": "nunique",
                    "count": "mean",
                    "custom": lambda x: 7 if x.empty else None,
                },
            )
            .aggregate(data, expected_groups=pd.Index([1, 2], name="id"))
            .aggregated_data_
        )
        assert result.loc[1, "all__x__valid"] == 0
        assert result.loc[1, "all__x__rows"] == 1
        assert pd.isna(result.loc[1, "all__x__custom"])
        for key, group in [(1, "long"), (2, "all"), (2, "long")]:
            for metric in ("valid", "rows", "unique"):
                assert result.loc[key, f"{group}__x__{metric}"] == 0
            assert pd.isna(result.loc[key, f"{group}__x__count"])
            assert result.loc[key, f"{group}__x__custom"] == 7

    def test_empty_recording_calls_each_custom_metric(self):
        data = pd.DataFrame({"wb_id": [0], "duration_s": [10.0], "x": [1.0]}).iloc[:0]
        calls = []

        def custom(x):
            calls.append((x.name, len(x)))
            return None

        result = (
            GenericAggregator(duration_filters={"all": (0, np.inf)}, metrics={"n": len, "custom": custom})
            .aggregate(data)
            .aggregated_data_
        )
        assert calls == [("x", 0)]
        assert result.loc["all_wbs", "all__x__n"] == 0
        assert pd.isna(result.loc["all_wbs", "all__x__custom"])

    def test_single_recording_with_no_qualifying_bouts(self):
        data = pd.DataFrame({"wb_id": [0], "duration_s": [10.0], "x": [1.0]})
        result = (
            GenericAggregator(duration_filters={"long": (30, np.inf)}, metrics={"n": "count", "mean": "mean"})
            .aggregate(data)
            .aggregated_data_
        )
        assert result.loc["all_wbs", "long__x__n"] == 0
        assert pd.isna(result.loc["all_wbs", "long__x__mean"])

    def test_duration_filters_follow_mobilised_boundaries(self):
        wb_dmos = pd.DataFrame(
            {"duration_s": [10.0, 30.0, 60.0, 61.0], "x": [10.0, 30.0, 60.0, 61.0]},
            index=pd.Index(range(4), name="wb_id"),
        )

        result = GenericAggregator(
            groupby=None,
            duration_filters={"wb_10_30": (10, 30), "wb_30": (30, np.inf), "wb_60": (60, np.inf)},
            metrics={"mean": "mean"},
            unique_wb_id_column="wb_id",
        ).aggregate(wb_dmos)

        row = result.aggregated_data_.loc["all_wbs"]
        assert row["wb_10_30__x__mean"] == 30.0
        assert row["wb_30__x__mean"] == 60.5
        assert row["wb_60__x__mean"] == 61.0

    def test_raise_error_on_wrong_data(self, expected_groups):
        with pytest.raises(ValueError, match="Not all groupby columns"):
            GenericAggregator(
                **GenericAggregator.PredefinedParameters.cvs_sdmo_data,
            ).aggregate(pd.DataFrame({"duration_s": [12.0], "rms_acc_is": [1.0]}), expected_groups=expected_groups)

    def test_raise_error_on_wrong_groupby(self, example_sdmo_data, expected_groups):
        with pytest.raises(ValueError, match="index level names"):
            GenericAggregator(
                **{**GenericAggregator.PredefinedParameters.cvs_sdmo_data, "groupby": ["do", "not", "exist"]}
            ).aggregate(example_sdmo_data, expected_groups=expected_groups)

    def test_raise_error_on_wrong_data_mask(self, example_sdmo_data, dummy_dmo_data_mask, expected_groups):
        with pytest.raises(ValueError):
            GenericAggregator(
                **GenericAggregator.PredefinedParameters.cvs_sdmo_data,
            ).aggregate(example_sdmo_data, expected_groups=expected_groups, wb_dmos_mask=dummy_dmo_data_mask.iloc[:-1])

    def test_raise_warning_on_missing_duration_column(self, example_sdmo_data, expected_groups):
        with pytest.warns(UserWarning):
            GenericAggregator(
                **GenericAggregator.PredefinedParameters.cvs_sdmo_data,
            ).aggregate(example_sdmo_data.drop(columns=["duration_s"]), expected_groups=expected_groups)

    def test_nan_considered_true(self, example_sdmo_data, dummy_dmo_data_mask, expected_groups):
        data = example_sdmo_data.copy()
        data_mask_wit_nan = dummy_dmo_data_mask.copy().replace(True, np.nan)

        agg_with_nan = GenericAggregator(
            **GenericAggregator.PredefinedParameters.cvs_sdmo_data,
        ).aggregate(data, expected_groups=expected_groups, wb_dmos_mask=data_mask_wit_nan)
        agg_without_nan = GenericAggregator(
            **GenericAggregator.PredefinedParameters.cvs_sdmo_data,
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
    agg = GenericAggregator().aggregate(data)
    assert_frame_equal(data, original)
    assert_frame_equal(agg.filtered_wb_dmos_, original.set_index("wb_id").replace([np.inf, -np.inf], np.nan))
    row = agg.aggregated_data_.loc["all_wbs"]
    assert row["all__x__median"] == 2
    assert row["all__x__p90"] == pytest.approx(2.8)
    assert row["all__y__median"] == 6
    assert row["all__y__mean"] == 8
    assert row["all__x__mean"] == 2
    assert np.isnan(row["all__z__median"])
