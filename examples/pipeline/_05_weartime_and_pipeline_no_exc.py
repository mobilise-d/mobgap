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
you can combine them in two ways:

1. **Before the gait pipeline.** Compute daily waking wear time first and skip
   the more expensive gait pipeline on days that do not meet your minimum wear
   threshold (for example, ``< 12 h`` during waking hours).
2. **After (or independently of) the gait pipeline.** Run both pipelines on
   every day, then join daily wear-time totals onto the daily aggregated DMOs
   before filtering valid days and computing weekly outcomes. This keeps raw
   per-day gait results for all days so you can adjust compliance thresholds
   later without rerunning gait extraction.

Both workflows converge at the same daily-to-weekly aggregation step shown
below. For a standalone comparison of the signal and ML detectors, see
:ref:`Wear-Time Detection <example_weartime_detection>`. If you already have
external wear-time reports and want the CVS aggregation script, see
:ref:`Aggregation <examples-aggregation>`.
"""

import pandas as pd
import tpcp
from mobgap.aggregation import (
    DmoAggregator,
    apply_thresholds,
    get_mobilised_dmo_thresholds,
)
from mobgap.pipeline import MobilisedPipelineHealthy
from mobgap.weartime.xgboost import WtdMegaritisXGBoost

# %%
# Setup: multi-day dataset and pipelines
# --------------------------------------
# Assume ``dataset`` is a daily-split ``BaseGaitDataset`` (for example, an AX6
# dataset split with :func:`~mobgap.data.ax6.split_by_local_days`) whose index
# identifies ``(participant_id, recording_day)`` and whose ``data_ss`` carries a
# localized ``DatetimeIndex`` so waking hours can be evaluated in local time.
#
# Disable tpcp runtime safety checks for full multi-day processing once your
# pipeline has passed an initial smoke test (see :ref:`runtime_safety_checks`).
tpcp.set_config(runtime_safety_checks=False)

# Replace ``dataset = ...`` with your own dataset instance.
dataset = ...  # BaseGaitDataset with daily datapoints

# %%
# Choosing a wear-time detector
# -----------------------------
# The gait pipeline runs without wear-time detection by default. Choose a
# detector separately to supply the daily wear-time filter.
#
# - :class:`~mobgap.weartime.WtdMegaritisSignal` estimates wear from acceleration
#   and gyroscope signals without extra ML dependencies (requires body-frame data).
# - :class:`~mobgap.weartime.xgboost.WtdMegaritisXGBoost` uses a pretrained
#   orientation-invariant classifier with the ``sustain_weartime`` preset used
#   below (``requires_body_frame=False``, accepts both sensor-frame and body-frame
#   data, and works alongside ``per_gs_reorientation``). The oriented variant
#   (``sustain_weartime_oriented``) requires body-frame data.
# - :class:`~mobgap.weartime.cnn.WtdMegaritisCNN` offers two pretrained models
#   through the ``sustain_weartime_cnn`` and ``sustain_weartime_cnn_lstm`` presets
#   (both require body-frame data).
# - :class:`~mobgap.weartime.AssumeAlwaysWornWearTimeDetector` counts all
#   recorded samples as worn when the mounting protocol guarantees continuous wear
#   (accepts both sensor-frame and body-frame data).
#
# Body-frame-only detectors (``WtdMegaritisSignal``, ``WtdMegaritisCNN``, and
# ``WtdMegaritisXGBoost.PredefinedParameters.sustain_weartime_oriented``) cannot
# handle misoriented data and are therefore not compatible with automatic
# ``per_gs_reorientation`` active in the gait pipeline (which requires
# sensor-frame ``day.data_ss``).
#
# All use 07:00 to 22:00 local time as the default waking window.
wtd_detector = WtdMegaritisXGBoost(
    **WtdMegaritisXGBoost.PredefinedParameters.sustain_weartime
)

# Set ``retain_intermediate_results=False`` to keep memory bounded across days.
gait_pipeline = MobilisedPipelineHealthy(retain_intermediate_results=False)

MIN_WAKING_WEAR_H = 12.0
MIN_VALID_DAYS_PER_WEEK = 3

# %%
# Partial days with known continuous wear
# ----------------------------------------
# If the mounting protocol ensures that the sensor was worn whenever it was
# recording, replace the XGBoost import and detector above with the following.
# Leave the gait pipeline, thresholds and aggregation steps unchanged.
#
# .. code-block:: python
#
#    from mobgap.weartime import AssumeAlwaysWornWearTimeDetector
#
#    wtd_detector = AssumeAlwaysWornWearTimeDetector()
#
# Each partial day contributes only its recorded time within the default
# 07:00–22:00 local window to the waking wear-time filter. A first day recorded
# from 10:00 to midnight contributes 12 waking hours and qualifies. A last day
# recorded from midnight to 15:00 contributes 8 waking hours and is excluded.
# The weekly summary still requires at least three qualifying days.
#
# Wear time determines which days contribute. The gait pipeline processes all
# samples on each included day, without masking individual non-wear intervals.

# %%
# Step 1: Run wear-time detection and the gait pipeline per day
# -------------------------------------------------------------
# Running both inside a single loop avoids loading each day's sensor file from
# disk twice. For every day, we pass ``day.data_ss`` directly to the wear-time
# detector and convert the minute totals to hours to match Mobilise-D's
# aggregation convention (``total_worn_h`` and ``total_worn_during_waking_h``).
# Make sure the coordinate frame returned by ``day.data_ss`` matches your gait
# pipeline (body frame without ``per_gs_reorientation``, or sensor frame with
# ``per_gs_reorientation``).
#
# - **Option A (skip invalid days early).** Keep the ``if waking_worn_h < ...``
#   check below so days with insufficient waking wear time skip the more
#   expensive gait pipeline.
# - **Option B (run on all days and filter later).** Remove those two lines.
#   Because Step 3 still joins and filters on ``daily_weartime``, both options
#   produce the exact same valid-day and weekly outcomes.
weartime_rows = []
per_day_wb_results = {}
participant_heights = {}
participant_cohorts = {}

for day in dataset:
    label = day.group_label
    key = (label.participant_id, label.recording_day)

    wtd_result = wtd_detector.reset().detect(
        day.data_ss,
        sampling_rate_hz=day.sampling_rate_hz,
    )
    worn_h = wtd_result.total_weartime_min_ / 60.0
    waking_worn_h = wtd_result.total_weartime_during_waking_min_ / 60.0
    weartime_rows.append(
        {
            "participant_id": label.participant_id,
            "recording_day": label.recording_day,
            "total_worn_h": worn_h,
            "total_worn_during_waking_h": waking_worn_h,
        }
    )

    # Option A: skip gait extraction on days below the wear-time threshold.
    # Comment out these two lines for Option B (run on all days).
    if waking_worn_h < MIN_WAKING_WEAR_H:
        continue

    gait_result = gait_pipeline.reset().run(day)
    per_day_wb_results[key] = gait_result.per_wb_parameters_
    participant_heights[label.participant_id] = day.participant_metadata[
        "height_m"
    ]
    participant_cohorts[label.participant_id] = day.participant_metadata[
        "cohort"
    ]

daily_weartime = pd.DataFrame(weartime_rows).set_index(
    ["participant_id", "recording_day"]
)
wb_dmos = pd.concat(
    per_day_wb_results,
    names=["participant_id", "recording_day", "wb_id"],
)

# %%
# Step 2: Threshold check and daily aggregation
# ---------------------------------------------
# Apply Mobilise-D plausibility thresholds per participant (because thresholds
# depend on cohort and height) and aggregate walking bouts to one row per day
# with :class:`~mobgap.aggregation.DmoAggregator`. Passing
# ``expected_groups=processed_days`` keeps processed days with zero detected
# walking bouts in the output, with ``0`` for counts and duration and ``NaN``
# for gait-quality metrics.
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

processed_days = pd.MultiIndex.from_tuples(
    per_day_wb_results.keys(),
    names=["participant_id", "recording_day"],
)
aggregator = DmoAggregator(groupby=["participant_id", "recording_day"])
daily_dmos = aggregator.aggregate(
    wb_dmos,
    wb_dmos_mask=data_mask,
    expected_groups=processed_days,
).aggregated_data_

# %%
# Step 3: Inject daily wear time and compute weekly outcomes
# ----------------------------------------------------------
# Merge the daily wear-time table onto the daily aggregated DMOs, keep only
# compliant days, and average across valid days per participant. Requiring at
# least ``MIN_VALID_DAYS_PER_WEEK`` valid days follows the Mobilise-D weekly
# reporting convention.
from mobgap.utils.df_operations import flatten_multiindex

daily_with_weartime = daily_dmos.pipe(flatten_multiindex).join(
    daily_weartime, how="inner"
)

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
