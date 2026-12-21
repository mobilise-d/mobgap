"""Recording-level integrity checks and reference-based IMU warnings."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from mobgap.consts import COLS_PER_FRAME
from mobgap.utils.dtypes import _get_frame_and_complete_sensor_groups


class _Recording(Protocol):
    data_ss: pd.DataFrame
    sampling_rate_hz: float


MetricFunction = Callable[[pd.DataFrame, float], Mapping[str, float]]


def calculate_imu_metrics(data: pd.DataFrame, sampling_rate_hz: float) -> dict[str, float]:  # noqa: ARG001
    """Summarize acceleration and angular speed magnitudes in m/s² and deg/s.

    Expects finite, complete sensor triplets. The default statistics are independent of axis orientation.
    The sampling rate is supplied for compatibility with custom metrics.
    """
    _, groups = _get_frame_and_complete_sensor_groups(data, list(COLS_PER_FRAME))
    metrics = {}
    for group in groups:
        name = group[0][:3]
        norm = np.linalg.norm(data[group].to_numpy(dtype=float), axis=1)
        low, median, high = np.quantile(norm, [0.01, 0.5, 0.99])
        metrics.update(
            {
                f"{name}_{key}": float(value)
                for key, value in {
                    "q01": low,
                    "median": median,
                    "q99": high,
                    "std": norm.std(),
                    "max": norm.max(),
                }.items()
            }
        )
    return metrics


def _errors(data: pd.DataFrame) -> list[str]:
    if data.empty or not data.columns.is_unique:
        return ["Expected non-empty data with unique columns."]
    try:
        _, groups = _get_frame_and_complete_sensor_groups(data, list(COLS_PER_FRAME))
    except AssertionError as exc:
        return [str(exc)]
    errors = []
    for group in groups:
        for column in group:
            axis = data[column]
            if axis.dtype.kind not in "iuf":
                errors.append(f"{column} is not numeric.")
                continue
            values = axis.to_numpy(dtype=float, na_value=np.nan)
            if not np.isfinite(values).all():
                errors.append(f"{column} contains NaN or infinity.")
            elif (values == values[0]).all():
                errors.append(f"{column} is all zeros." if values[0] == 0 else f"{column} is constant.")
    return errors


@dataclass
class ImuQualityReport:
    """Recording metrics, integrity errors and warnings indexed by metric with value and limits."""

    metrics: pd.Series
    errors: list[str]
    warnings: pd.DataFrame

    @property
    def is_valid(self) -> bool:
        """Return whether integrity checks passed, even if warnings are present."""
        return not self.errors

    def raise_for_errors(self) -> None:
        """Raise ValueError with all integrity failures."""
        if self.errors:
            raise ValueError("\n".join(self.errors))


@dataclass
class ImuThresholds:
    """Warning limits indexed by metric and the function used to compute them."""

    bounds: pd.DataFrame
    metric_function: MetricFunction = calculate_imu_metrics


def _metrics(data: pd.DataFrame, rate: float, function: MetricFunction) -> pd.Series:
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("Expected a positive finite sampling rate.")
    metrics = pd.Series(function(data, rate), dtype=float, name="value")
    if metrics.empty or not np.isfinite(metrics).all():
        raise ValueError("Expected at least one metric and finite metric values.")
    return metrics


def estimate_imu_thresholds(
    dataset: Iterable[_Recording],
    *,
    metric_function: MetricFunction = calculate_imu_metrics,
    quantiles: tuple[float, float] = (0.01, 0.99),
    margin: float = 0.2,
) -> ImuThresholds:
    """Fit warning bounds to a reference dataset, giving each recording equal weight.

    Each datapoint supplies data_ss and sampling_rate_hz. The callable receives both positionally
    and returns a consistent mapping of names to finite scalar values. Invalid recordings stop fitting.
    Each quantile interval expands on both ends by margin times its width. Constant metrics retain
    exact bounds. Use comparable durations, activities and sensor configurations for calibration.
    """
    if not 0 <= quantiles[0] < quantiles[1] <= 1 or not np.isfinite(margin) or margin < 0:
        raise ValueError("Expected increasing quantiles in [0, 1] and a finite nonnegative margin.")
    rows = []
    for i, dp in enumerate(dataset):
        data = dp.data_ss
        if errors := _errors(data):
            raise ValueError(f"Invalid reference recording {i}: {errors}")
        rows.append(_metrics(data, dp.sampling_rate_hz, metric_function))
    table = pd.DataFrame(rows)
    if len(rows) < 2 or table.isna().any().any():
        raise ValueError("Expected at least two recordings with identical metric names.")
    lower, upper = table.quantile(list(quantiles)).to_numpy()
    padding = (upper - lower) * margin
    return ImuThresholds(
        pd.DataFrame({"lower": lower - padding, "upper": upper + padding}, index=table.columns), metric_function
    )


def check_imu_data(
    data: pd.DataFrame, *, sampling_rate_hz: float, thresholds: ImuThresholds | None = None
) -> ImuQualityReport:
    """Check a recording for integrity errors and report metrics outside the inclusive bounds.

    Accepts acceleration and/or gyroscope triplets in one mobgap frame. Errors skip metric evaluation.
    Defaults are calibrated on TVS Free Living Recording4 (lower back, gravity included).
    The packaged bounds use 103 recordings, the 1st and 99th percentiles and a 20% margin.
    For median acceleration magnitude, a broader heuristic range of 7 to 13 m/s² replaces the fitted
    interval to flag large scaling errors while allowing everyday variation around gravity.
    Maxima are reported without warnings because they depend strongly on recording length.
    Short, stationary or non-wear recordings can legitimately trigger distribution warnings.
    """
    if errors := _errors(data):
        return ImuQualityReport(pd.Series(dtype=float), errors, pd.DataFrame(columns=["value", "lower", "upper"]))
    using_defaults = thresholds is None
    if thresholds is None:
        thresholds = ImuThresholds(pd.read_csv(Path(__file__).with_name("_tvs_imu_thresholds.csv"), index_col=0))
    values = _metrics(data, sampling_rate_hz, thresholds.metric_function)
    bounds = thresholds.bounds.reindex(values.index)
    if bounds.isna().any().any() or (bounds.lower > bounds.upper).any():
        raise ValueError("Expected ordered lower and upper bounds for every calculated metric.")
    outside = ~values.between(bounds.lower, bounds.upper)
    warnings = values.to_frame().join(bounds).loc[outside].copy()
    if using_defaults and "acc_median" in warnings.index:
        warnings.loc["acc_median", "hint"] = (
            "Acceleration may be in g. Expected m/s² including gravity."
            if 0.7 <= values["acc_median"] <= 1.3
            else "Check acceleration scaling and gravity inclusion. Expected m/s²."
        )
    return ImuQualityReport(values, [], warnings)
