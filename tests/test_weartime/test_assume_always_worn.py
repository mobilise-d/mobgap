from datetime import time

import pandas as pd
import pytest

from mobgap.weartime import AssumeAlwaysWornWearTimeDetector


def test_partial_recording():
    index = pd.date_range("2025-01-01 06:45", periods=1800, freq="s", tz="Europe/Berlin")
    data = pd.DataFrame(index=index)
    result = AssumeAlwaysWornWearTimeDetector().detect(data, sampling_rate_hz=1)
    expected = pd.DataFrame(
        {
            "start": [0],
            "end": [1800],
            "local_datetime_start": [index[0]],
            "local_datetime_end": [index[0] + pd.Timedelta(minutes=30)],
        }
    ).rename_axis("wt_id")
    pd.testing.assert_frame_equal(result.weartime_list_, expected)
    assert result.total_weartime_min_ == 30
    assert result.total_weartime_during_waking_min_ == 15

    session = AssumeAlwaysWornWearTimeDetector(waking_hours=(time(0), time(0))).reset().detect(data, sampling_rate_hz=1)
    assert session.total_weartime_during_waking_min_ == 30


@pytest.mark.parametrize("n_samples", [0, 1, 123])
def test_sample_boundaries(n_samples):
    data = pd.DataFrame(index=range(n_samples))
    result = AssumeAlwaysWornWearTimeDetector().detect(data, sampling_rate_hz=2)
    assert result.weartime_list_.to_numpy().tolist() == ([[0, n_samples]] if n_samples else [])
    assert result.total_weartime_samples_ == n_samples
    assert result.total_weartime_min_ == n_samples / 120


@pytest.mark.parametrize("rate", [0, -1, float("nan"), float("inf")])
def test_invalid_sampling_rate(rate):
    with pytest.raises(ValueError, match="sampling_rate_hz"):
        AssumeAlwaysWornWearTimeDetector().detect(pd.DataFrame(), sampling_rate_hz=rate)


@pytest.mark.parametrize(("start", "hours", "waking_hours"), [("10:00", 14, 12), ("00:00", 15, 8)])
def test_partial_days_with_default_waking_hours(start, hours, waking_hours):
    index = pd.date_range(f"2025-01-01 {start}", periods=hours * 60, freq="min", tz="Europe/Berlin")
    result = AssumeAlwaysWornWearTimeDetector().detect(pd.DataFrame(index=index), sampling_rate_hz=1 / 60)
    assert result.total_weartime_min_ == hours * 60
    assert result.total_weartime_during_waking_min_ == waking_hours * 60
