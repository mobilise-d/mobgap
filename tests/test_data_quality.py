"""Recording integrity and calibration tests."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mobgap.consts import SF_ACC_COLS
from mobgap.data_quality import check_imu_data, estimate_imu_thresholds


def _recording(scale: float) -> SimpleNamespace:
    data = pd.DataFrame([[1, 2, 9], [2, 1, 10]], columns=SF_ACC_COLS, dtype=float)
    return SimpleNamespace(data_ss=data * scale, sampling_rate_hz=100)


@pytest.mark.parametrize("value", [0, 1, np.nan, np.inf, "bad"])
def test_integrity(value: float | str) -> None:
    """Identify the invalid axis."""
    data = _recording(1).data_ss
    data["acc_x"] = value
    report = check_imu_data(data, sampling_rate_hz=100)
    assert not report.is_valid
    with pytest.raises(ValueError, match="acc_x"):
        report.raise_for_errors()


def test_missing_axis() -> None:
    """Reject partial triplets."""
    report = check_imu_data(_recording(1).data_ss.drop(columns="acc_y"), sampling_rate_hz=100)
    assert not report.is_valid


def test_wrong_units() -> None:
    """Warn on acceleration in g."""
    report = check_imu_data(_recording(0.1).data_ss, sampling_rate_hz=100)
    assert report.is_valid
    assert "may be in g" in report.warnings.loc["acc_median", "hint"]


@pytest.mark.parametrize("median", [1.0, 6.9, 7.0, 10.34, 13.0, 13.1, 25.0])
def test_default_median_range(median: float) -> None:
    """Allow everyday variation and flag large deviations on either side of gravity."""
    data = pd.DataFrame([[median, 0, 0], [0, median, 0], [0, 0, median]], columns=SF_ACC_COLS)
    report = check_imu_data(data, sampling_rate_hz=100)
    assert ("acc_median" in report.warnings.index) == (median < 7 or median > 13)


def test_custom_calibration() -> None:
    """Apply the fitted callable and inclusive limits."""
    def metric(data: pd.DataFrame, rate: float) -> dict[str, float]:
        return {"peak": data.acc_x.max() * rate}

    thresholds = estimate_imu_thresholds(map(_recording, [1, 3]), metric_function=metric, quantiles=(0, 1), margin=0.25)
    assert thresholds.bounds.loc["peak"].tolist() == [100, 700]
    for scale, expected in [(3.5, []), (4, ["peak"])]:
        report = check_imu_data(_recording(scale).data_ss, sampling_rate_hz=100, thresholds=thresholds)
        assert list(report.warnings.index) == expected


def test_invalid_reference() -> None:
    """Reject corrupt calibration data."""
    with pytest.raises(ValueError, match="recording 1"):
        estimate_imu_thresholds(map(_recording, [1, 0]))
