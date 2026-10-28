import pandas as pd


def test_mobilised_aggregator(snapshot):
    from examples.aggregation._01_mobilised_aggregator import (
        agg,
        agg_with_zero_wb_day,
        weekly_agg,
    )

    snapshot.assert_match(agg.aggregated_data_, "aggregated_data")
    snapshot.assert_match(weekly_agg, "weekly_aggregated_data")

    for prefix in ("wb_0_10__", "wb_30_60__"):
        assert agg.aggregated_data_.columns.str.startswith(prefix).any()
        assert not weekly_agg.columns.str.startswith(prefix).any()

    zero_day = agg_with_zero_wb_day.aggregated_data_.loc[("T1", 12345, "2023-01-02")]
    assert zero_day["wb_all__count"] == 0
    assert zero_day["total_walking_duration_min"] == 0.0
    assert pd.isna(zero_day["wb_all__duration_s__avg"])


def test_apply_thresholds(snapshot):
    from examples.aggregation._02_threshold_check import data_mask

    snapshot.assert_match(data_mask, "data_mask")


def test_generic_aggregator(snapshot):
    from examples.aggregation._03_generic_aggregator import agg

    snapshot.assert_match(agg.aggregated_data_, "aggregated_data_sdmo")
