# ruff: noqa: D205
"""
Calibrate and check IMU recordings
==================================

This example requires local TVS and SUSTAIN wear-time data. Each point gives
one set of metrics, irrespective of recording length.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from mobgap.data import SustainWearTimeDataset, TVSFreeLivingDataset
from mobgap.data_quality import (
    calculate_imu_metrics,
    check_imu_data,
    estimate_imu_thresholds,
)
from mobgap.utils.misc import get_env_var

# %%
# Reproduce the packaged defaults. Long recordings have more chances for
# extreme peaks than a short recording. Keep maxima available for inspection.
tvs = TVSFreeLivingDataset(
    Path(get_env_var("MOBGAP_TVS_DATASET_PATH").strip('"'))
).get_subset(recording="Recording4")
thresholds = estimate_imu_thresholds(tvs, quantiles=(0.01, 0.99), margin=0.2)
# Allow ordinary variation around gravity while catching large scale errors.
thresholds.bounds.loc["acc_median", :] = [7.0, 13.0]
thresholds.bounds.loc[["acc_max", "gyr_max"], :] = [-np.inf, np.inf]
print(thresholds.bounds)

# %%
# Check complete human recordings, including non-wear. Omit thresholds to
# use the packaged defaults without loading TVS.
sustain = SustainWearTimeDataset(
    Path(get_env_var("MOBGAP_SUSTAIN_WEARTIME_DATASET_PATH").strip('"')),
    splitter=None,
).get_subset(recording_type="human_movement")
for recording in sustain:
    report = check_imu_data(
        recording.data_ss,
        sampling_rate_hz=recording.sampling_rate_hz,
        thresholds=thresholds,
    )
    print(report.errors, report.warnings)


# %%
# To learn a different profile, pass a function returning named scalars.
# The resulting thresholds retain the function for use by check_imu_data.
def custom_metrics(
    data: pd.DataFrame, sampling_rate_hz: float
) -> dict[str, float]:
    metrics = calculate_imu_metrics(data, sampling_rate_hz)
    metrics["zero_fraction_x"] = (data["acc_x"] == 0).mean()
    return metrics


custom_thresholds = estimate_imu_thresholds(tvs, metric_function=custom_metrics)
