import pandas as pd

from mobgap.utils.df_operations import flatten_multiindex


def test_mobilised_aggregator(snapshot):
    from examples.aggregation._01_mobilised_aggregator import (
        agg,
        agg_with_zero_wb_day,
        custom_data,
        original,
        weekly_agg,
    )

    snapshot.assert_match(flatten_multiindex(agg.aggregated_data_), "aggregated_data")
    snapshot.assert_match(weekly_agg, "weekly_aggregated_data")

    assert original.shape[1] == 26
    assert "wb_10_60" not in agg.aggregated_data_
    assert ("wb_10_60", "walking_speed_mps", "mean") in custom_data
    speeds = agg.filtered_wb_dmos_
    selected = speeds.loc[speeds["duration_s"].between(10, 60, inclusive="right"), "walking_speed_mps"]
    assert custom_data["wb_10_60", "walking_speed_mps", "iqr"].item() == selected.quantile(0.75) - selected.quantile(
        0.25
    )
    for name in ("wb_0_10", "wb_30_60"):
        assert name in agg.aggregated_data_
    assert "wb_010_sum" not in weekly_agg and "wb_3060_sum" not in weekly_agg

    zero_day = agg_with_zero_wb_day.aggregated_data_.loc[("T1", 12345, "2023-01-02")]
    assert zero_day["wb_all", "", "count"] == 0
    assert zero_day["wb_all", "duration_s", "sum"] == 0.0
    assert pd.isna(zero_day["wb_all", "duration_s", "median"])


def test_apply_thresholds(snapshot):
    from examples.aggregation._02_threshold_check import data_mask

    snapshot.assert_match(data_mask, "data_mask")
