r"""
.. _example_weartime_and_pipeline:

Combining wear-time detection with the full Mobilise-D pipeline
===============================================================

.. note::
    This example is not executed during documentation builds because it targets
    multi-day free-living recordings (typically 7 days per participant), which
    are not bundled with MobGap.

Wear-time detection (:mod:`mobgap.weartime`) is intentionally decoupled from the
main gait pipelines (:class:`~mobgap.pipeline.MobilisedPipelineHealthy` and
:class:`~mobgap.pipeline.MobilisedPipelineImpaired`). In a multi-day analysis,
you can run wear-time detection either:

1. **Before the gait pipeline** — compute daily waking wear time first and skip
   the more expensive gait pipeline on days that do not meet your minimum wear
   threshold (e.g. ``< 12 h`` during waking hours).
2. **After (or independently of) the gait pipeline** — run both pipelines on
   every day, then join daily wear-time totals onto the daily aggregated DMOs
   before filtering valid days and computing weekly outcomes. This keeps raw
   per-day gait results for all days so you can adjust compliance thresholds
   later without rerunning gait extraction.

Both workflows converge at the same daily-to-weekly aggregation step shown
below. For a standalone comparison of all wear-time detectors, see
:ref:`example_weartime_detection`; for the full CVS aggregation script using
external wear-time reports, see
:ref:`examples-aggregation`.
"""

from datetime import time

import pandas as pd
from mobgap.aggregation import (
    MobilisedAggregator,
    apply_thresholds,
    get_mobilised_dmo_thresholds,
)
from mobgap.pipeline import MobilisedPipelineHealthy
from mobgap.utils.conversions import to_body_frame
from mobgap.weartime.xgboost import WtdMegaritisXGBoost

# %%
# Setup: multi-day dataset and pipelines
# --------------------------------------
# Assume ``dataset`` is a daily-split ``BaseGaitDataset`` (for example, an AX6
# dataset split with :func:`~mobgap.data.ax6.split_by_local_days`) whose index
# identifies ``(participant_id, recording_day)`` and whose ``data_ss`` carries a
# localized ``DatetimeIndex`` so waking hours can be evaluated in local time.
#
# Replace ``dataset = ...`` with your own dataset instance.
dataset = ...  # BaseGaitDataset with daily datapoints

# Choose any wear-time detector — all share the same interface:
# - WtdMegaritisSignal()
# - WtdMegaritisXGBoost(
#       **WtdMegaritisXGBoost.PredefinedParameters.sustain_weartime
#   )
# - WtdMegaritisCNN(
#       **WtdMegaritisCNN.PredefinedParameters.sustain_weartime_cnn
#   )
waking_hours = (time(7, 0), time(22, 0))
wtd_detector = WtdMegaritisXGBoost(
    **WtdMegaritisXGBoost.PredefinedParameters.sustain_weartime,
    waking_hours=waking_hours,
)
# Or without ML extras:
# wtd_detector = WtdMegaritisSignal(waking_hours=waking_hours)

# Set ``retain_intermediate_results=False`` to keep memory bounded across days.
gait_pipeline = MobilisedPipelineHealthy(retain_intermediate_results=False)

MIN_WAKING_WEAR_H = 12.0
MIN_VALID_DAYS_PER_WEEK = 3

# %%
# Step 1: Run wear-time detection per day
# ---------------------------------------
# Convert each day's sensor data to the body frame and call ``detect`` directly
# on the chosen wear-time detector. Converting the minute totals to hours
# matches the Mobilise-D aggregation convention (``total_worn_h`` and
# ``total_worn_during_waking_h``).
weartime_rows = []
for day in dataset:
    wtd_result = wtd_detector.clone().detect(
        to_body_frame(day.data_ss),
        sampling_rate_hz=day.sampling_rate_hz,
    )
    label = day.group_label
    weartime_rows.append(
        {
            "participant_id": label.participant_id,
            "recording_day": label.recording_day,
            "total_worn_h": wtd_result.total_weartime_min_ / 60.0,
            "total_worn_during_waking_h": (
                wtd_result.total_weartime_during_waking_min_ / 60.0
            ),
        }
    )

daily_weartime = pd.DataFrame(weartime_rows).set_index(
    ["participant_id", "recording_day"]
)

# %%
# Step 2: Run the gait pipeline (optionally skipping invalid days)
# ----------------------------------------------------------------
# **Option A (skip non-compliant days before gait extraction):**
# Check ``daily_weartime`` before calling ``gait_pipeline.run(day)`` so days
# with insufficient waking wear time do not consume compute.
#
# **Option B (run on all days and filter only during aggregation):**
# Remove the ``if ... continue`` guard below. Because Step 4 still joins and
# filters on ``daily_weartime``, both options produce the exact same valid-day
# and weekly results.
valid_days = set(
    daily_weartime.index[
        daily_weartime["total_worn_during_waking_h"] >= MIN_WAKING_WEAR_H
    ]
)

per_day_wb_results = {}
participant_heights = {}
participant_cohorts = {}
for day in dataset:
    label = day.group_label
    key = (label.participant_id, label.recording_day)
    # Option A: skip gait extraction on days below the wear-time threshold.
    # Comment out these two lines for Option B (run on all days).
    if key not in valid_days:
        continue

    gait_result = gait_pipeline.clone().run(day)
    per_day_wb_results[key] = gait_result.per_wb_parameters_
    participant_heights[label.participant_id] = day.participant_metadata[
        "height_m"
    ]
    participant_cohorts[label.participant_id] = day.participant_metadata[
        "cohort"
    ]

wb_dmos = pd.concat(
    per_day_wb_results,
    names=["participant_id", "recording_day", "wb_id"],
)

# %%
# Step 3: Threshold check and daily aggregation
# ---------------------------------------------
# Apply Mobilise-D plausibility thresholds per participant (since thresholds
# depend on cohort and height) and aggregate walking bouts to one row per day
# with :class:`~mobgap.aggregation.MobilisedAggregator`.
thresholds = get_mobilised_dmo_thresholds()
data_mask = pd.concat(
    {
        participant_id: apply_thresholds(
            group.droplevel("participant_id"),
            thresholds,
            cohort=participant_cohorts[participant_id],
            height_m=participant_heights[participant_id],
            measurement_condition="free_living",
        )
        for participant_id, group in wb_dmos.groupby(level="participant_id")
    },
    names=["participant_id"],
)

aggregator = MobilisedAggregator(
    **(
        MobilisedAggregator.PredefinedParameters.cvs_dmo_data
        | {"groupby": ["participant_id", "recording_day"]}
    )
)
daily_dmos = aggregator.aggregate(
    wb_dmos, wb_dmos_mask=data_mask
).aggregated_data_

# %%
# Step 4: Inject daily wear time and compute weekly outcomes
# ----------------------------------------------------------
# Merge the daily wear-time table onto the daily aggregated DMOs, keep only
# compliant days, and average across valid days per participant. Requiring at
# least ``MIN_VALID_DAYS_PER_WEEK`` valid days follows the Mobilise-D weekly
# reporting convention.
daily_with_weartime = daily_dmos.join(daily_weartime, how="inner")

valid_daily_dmos = daily_with_weartime.loc[
    daily_with_weartime["total_worn_during_waking_h"] >= MIN_WAKING_WEAR_H
]

weekly_dmos = (
    valid_daily_dmos.drop(
        columns=["total_worn_h", "total_worn_during_waking_h"]
    )
    .groupby("participant_id")
    .mean(numeric_only=True)
    .assign(
        n_valid_days=valid_daily_dmos.groupby("participant_id").size(),
        mean_worn_h=valid_daily_dmos.groupby("participant_id")[
            "total_worn_h"
        ].mean(),
        mean_worn_during_waking_h=valid_daily_dmos.groupby("participant_id")[
            "total_worn_during_waking_h"
        ].mean(),
    )
)

weekly_dmos_valid = weekly_dmos.loc[
    weekly_dmos["n_valid_days"] >= MIN_VALID_DAYS_PER_WEEK
]

# %%
# Notes on valid days without walking bouts
# -----------------------------------------
# A participant can wear the sensor for ``>= 12 h`` on a day with zero detected
# walking bouts. If your study counts such days as valid zero-activity days in
# weekly averages, reindex ``daily_dmos`` to ``daily_weartime.index`` (filling
# count/duration sums with ``0`` and leaving gait-quality averages as ``NaN``)
# before computing ``weekly_dmos``.
