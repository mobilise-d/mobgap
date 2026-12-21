import pandas as pd
import pytest
from tpcp.testing import TestAlgorithmMixin

from mobgap.aggregation import DmoAggregator, get_default_dmo_aggregations
from mobgap.clinical_dmos import DMO_OUTCOME_SETS, select_dmo_outcomes, to_legacy_mobilised_format
from mobgap.utils.df_operations import CustomOperation, flatten_multiindex


@pytest.fixture
def bouts():
    return pd.DataFrame(
        {
            "duration_s": [10, 30, 60, 100],
            "walking_speed_mps": [1.0, 2.0, 3.0, 4.0],
            "stride_length_m": [1.0, 1.0, 1.0, 2.0],
            "cadence_spm": [100.0, 110.0, 120.0, 130.0],
            "stride_duration_s": [1.0, 2.0, 3.0, 4.0],
            "n_raw_initial_contacts": [1, 2, 3, 4],
            "n_turns": [0, 1, 2, 3],
            "turning_percentage": [100.0, 0.0, 0.0, 10.0],
            "n_overlapping_turns": [0, 1, 2, 4],
            "extra": [1, 2, 3, 4],
        }
    ).rename_axis("wb_id")


class TestDmoMeta(TestAlgorithmMixin):
    __test__ = True
    ALGORITHM_CLASS = DmoAggregator

    @pytest.fixture
    def after_action_instance(self, bouts):
        return DmoAggregator().aggregate(bouts)


def test_duration_bins_respect_open_and_closed_edges():
    bouts = pd.DataFrame({"duration_s": [969 / 32.3, 1938 / 32.3, 60 + 1e-8]}).rename_axis("wb_id")
    row = DmoAggregator().aggregate(bouts).aggregated_data_.pipe(flatten_multiindex).iloc[0]
    assert row["wb_10_30__count"] == 1
    assert row["wb_30_60__count"] == 1
    assert row["wb_60__count"] == 1
    assert row["wb_30__count"] == 2


def test_primary(bouts):
    mask = bouts.notna()
    mask.loc[1, "cadence_spm"] = False
    mask.loc[2, "duration_s"] = False
    result = DmoAggregator().aggregate(bouts, wb_dmos_mask=mask).aggregated_data_
    assert result.columns.names == ["duration_bin", "measure", "aggregation"]
    row = result.pipe(flatten_multiindex).iloc[0]
    assert row["wb_all__count"] == row["wb_all__duration_s__count"] == 3
    assert row["wb_all__walking_speed_mps__mean"] == 2.5
    assert row["wb_60__walking_speed_mps__mean"] == 4
    assert row["wb_all__turning_percentage__weighted_mean"] == pytest.approx(2000 / 140)
    assert row["wb_30__turning_percentage__weighted_mean"] == 10
    assert row["wb_30_60__count"] == 0
    assert pd.isna(row["wb_30_60__walking_speed_mps__mean"])
    assert "extra" not in result.columns.get_level_values("measure")


def test_select_clinical_validation_study_and_convert(bouts):
    result = DmoAggregator().aggregate(bouts).aggregated_data_
    selected = result.pipe(select_dmo_outcomes, "mobilised_clinical_validation_study")
    assert set(selected.columns) == set(DMO_OUTCOME_SETS["mobilised_clinical_validation_study"])
    assert len(selected.columns) == 26
    assert ("wb_0_10", "", "count") not in selected
    assert list(DMO_OUTCOME_SETS) == ["mobilised_clinical_validation_study"]
    custom = [("wb_30_60", "", "count")]
    assert result.pipe(select_dmo_outcomes, custom).columns.tolist() == custom
    legacy = selected.iloc[:, ::-1].pipe(to_legacy_mobilised_format)
    assert legacy["walkdur_all_sum"].item() == pytest.approx(200 / 60)
    assert legacy["wbdur_all_avg"].item() == 45
    assert legacy["ws_30_avg"].item() == 3.5
    for invalid in [result, selected.iloc[:, 1:], pd.concat([selected, selected.iloc[:, :1]], axis=1)]:
        with pytest.raises(ValueError, match="mobilised_clinical_validation_study"):
            to_legacy_mobilised_format(invalid)


def test_custom_factory_and_bins(bouts):
    def factory(columns):
        assert columns == list(bouts.columns)
        return [
            ("duration_s", None),
            ("extra", []),
            ("n_turns", "sum"),
            CustomOperation("extra", max, ("maximum", "extra")),
        ]

    result = DmoAggregator(aggregations=factory, duration_bins=[("middle", (10, 60))]).aggregate(bouts).aggregated_data_
    assert result.iloc[0].to_dict() == {("middle", "n_turns", "sum"): 3, ("middle", "extra", "maximum"): 3}
    assert DmoAggregator(aggregations=[]).aggregate(bouts).aggregated_data_.shape == (1, 0)


@pytest.mark.parametrize("kind", ["primary_outcomes", "sensor_based_outcomes"])
def test_grouped(bouts, kind):
    params = getattr(DmoAggregator.PredefinedParameters, kind)
    groups = ["visit_type", "participant_id", "measurement_date"]
    data = bouts.assign(visit_type="T1", participant_id="p", measurement_date=1)
    expected = pd.MultiIndex.from_tuples([("T1", "p", 2)], names=groups)
    result = DmoAggregator(groupby=groups, **params).aggregate(data, expected_groups=expected).aggregated_data_
    assert result.index.tolist() == [("T1", "p", 1), ("T1", "p", 2)]
    assert result["wb_all", "", "count"].tolist() == [4, 0]
    assert pd.isna(result["wb_60", "walking_speed_mps", "mean"].iloc[1])
    assert (("wb_all", "extra", "mean") in result) == (kind == "sensor_based_outcomes")
    empty = DmoAggregator(groupby=groups, **params).aggregate(data.iloc[:0], expected_groups=expected).aggregated_data_
    pd.testing.assert_frame_equal(empty, result.iloc[1:], check_dtype=False)


def test_static_configuration(bouts):
    config = get_default_dmo_aggregations(["walking_speed_mps"])
    result = DmoAggregator(aggregations=config).aggregate(bouts).aggregated_data_
    assert set(result.columns.get_level_values("measure")) == {"walking_speed_mps"}


def test_unknown_turn_total_vs_no_bouts():
    data = pd.DataFrame({"day": [1, 2, 3], "duration_s": [10, 20, 30], "n_turns": [None, 0, 3]}).rename_axis("wb_id")
    mask = data.assign(duration_s=[True, True, False], n_turns=True)
    expected = pd.Index([4], name="day")
    result = (
        DmoAggregator(groupby=["day"]).aggregate(data, wb_dmos_mask=mask, expected_groups=expected).aggregated_data_
    )
    assert result["wb_all", "", "count"].tolist() == [1, 1, 0, 0]
    totals = result["wb_all", "n_turns", "sum"]
    assert pd.isna(totals.loc[1])
    assert totals.loc[[2, 3, 4]].eq(0).fillna(False).all()
    assert result["wb_60", "n_turns", "sum"].eq(0).fillna(False).all()
    assert result["wb_60", "duration_s", "mean"].isna().all()


def test_cvs_measurement_mask_preserves_metadata():
    from mobgap.data import MobilisedCvsDmoDataset, get_example_cvs_dmo_data_path

    folder = get_example_cvs_dmo_data_path()
    ds = MobilisedCvsDmoDataset(folder / "cvs-T1-test_data.csv", folder / "cvs-T1-test_data_mapping.csv")
    data = ds.data
    expected = data.index.droplevel("wb_id").unique()
    agg = DmoAggregator(groupby=expected.names)
    result = agg.aggregate(data, wb_dmos_mask=ds.data_mask, expected_groups=expected).aggregated_data_
    legacy = result.pipe(select_dmo_outcomes, "mobilised_clinical_validation_study").pipe(to_legacy_mobilised_format)
    assert legacy.index.equals(expected.sort_values())
    assert legacy.shape[1] == 26
    assert agg.filtered_wb_dmos_["site"].notna().any()


@pytest.mark.parametrize("kind", ["primary_outcomes", "sensor_based_outcomes"])
def test_presets_leave_grouping_to_the_caller(bouts, kind):
    params = getattr(DmoAggregator.PredefinedParameters, kind)
    first = DmoAggregator(**params)
    second = DmoAggregator(**getattr(DmoAggregator.PredefinedParameters, kind))
    first.duration_bins.clear()
    assert second.duration_bins == DmoAggregator().duration_bins
    assert second.groupby is None
    data = bouts.assign(day=[1, 1, 2, 2])
    assert second.aggregate(data).aggregated_data_["wb_all", "", "count"].tolist() == [4]


def test_input_bin_name_and_custom_count(bouts):
    data = bouts.assign(duration_bin="test")
    assert DmoAggregator().aggregate(data).aggregated_data_["wb_all", "", "count"].item() == 4
    result = DmoAggregator(
        groupby="duration_bin",
        aggregations=[CustomOperation("n_turns", lambda s: s.sum(min_count=1), ("count", "turns"))],
    ).aggregate(data.assign(n_turns=float("nan")), expected_groups=pd.Index(["test"], name="duration_bin"))
    assert pd.isna(result.aggregated_data_["wb_all", "turns", "count"].item())


def test_object_numeric_with_missing_values():
    data = pd.DataFrame(
        {"duration_s": [10, 20], "walking_speed_mps": [1.0, pd.NA], "cadence_spm": [pd.NA, pd.NA]}
    ).rename_axis("wb_id")
    row = DmoAggregator().aggregate(data).aggregated_data_.iloc[0]
    assert row["wb_all", "walking_speed_mps", "mean"] == 1
    assert row["wb_all", "cadence_spm", "count"] == 0
    assert pd.isna(row["wb_all", "cadence_spm", "mean"])


def test_partial_table_respects_all_mask_dependencies(bouts):
    mask = pd.DataFrame(True, index=bouts.index, columns=["duration_s", "cadence_spm", "stride_length_m"])
    for i, col in enumerate(mask.columns):
        mask.loc[i, col] = False
    agg = DmoAggregator(duration_bins=[("all", None)])
    result = agg.aggregate(bouts[["walking_speed_mps", "n_turns"]], wb_dmos_mask=mask).aggregated_data_
    assert result["all", "walking_speed_mps", "mean"].item() == 4
    assert result["all", "n_turns", "sum"].item() == bouts["n_turns"].iloc[1:].sum()


def test_weighted_turning_skips_object_missing_values(bouts):
    data = bouts.iloc[:2].copy()
    data["turning_percentage"] = [25, pd.NA]
    result = DmoAggregator().aggregate(data).aggregated_data_
    assert result["wb_all", "turning_percentage", "weighted_mean"].item() == 25
    assert pd.isna(result["wb_10", "turning_percentage", "weighted_mean"].item())
