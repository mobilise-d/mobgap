"""
Processing a week of AX6 data
=============================

We'll use a seven-day AX6 recording from one participant's lower back to
estimate their average daily walking time.

In the Mobilise-D approach, we run the pipeline separately for each
calendar day and combine the daily results for the final aggregation.

1. Split the recording into calendar days at local midnight.
2. Run the pipeline separately on each day to calculate outcomes for
   walking bouts and turns.
3. Combine the daily results, select the days with enough waking wear
   time and average their summaries over the week.

This gives each valid day equal weight, even if the participant walked
much more on some days than on others. We'll also save the individual
bouts and turns so we can inspect the events behind each day's summary.

The same workflow applies to recordings from other sensors. If you use
your own loader, you're responsible for assigning timestamps to the samples,
using the correct time zone and splitting the recording at each local
midnight. Check the dates around daylight saving time changes. A local day
can last 23 or 25 hours, and the wear-time detector uses local time to
identify waking hours.

.. note::
   To run this example, install MobGap with ``pip install 'mobgap[weartime]'``
   and supply a CWA file with accelerometer and gyroscope data sampled at
   **100 Hz**. This is the expected sampling rate for the Mobilise-D
   pipeline. The pretrained SUSTAIN wear-time model requires this rate
   and rejects other rates. The AX6 loader preserves the recording's rate.
   We don't bundle a week of data, so the documentation build skips this example.

Split the recording at local midnight
-------------------------------------
Replace the path, the timezone of the computer that set the sensor clock
and the participant measurements below. We assume a healthy adult (HA).
Here the computer and the participant are in the same time zone. If they
differ, keep the computer's zone for interpreting the sensor clock and
use the participant's local time for both midnight boundaries and waking
hours. That requires adapting the splitter and the wear-time input.

Check the first and last rows of the index. If recording started at noon,
you'll see eight dates for seven days of data. We'll keep both partial
days until we've calculated how long the participant wore the sensor.
"""

from pathlib import Path

from mobgap.data import AX6Dataset, split_by_local_days

dataset = AX6Dataset(
    path=Path("week.cwa"),
    tz="Europe/London",
    splitter=split_by_local_days,
    assume_single_sensor_aligned_to_body_frame=True,
    participant_metadata={
        "height_m": 1.7,
        "sensor_height_m": 1.0,
        "cohort": "HA",
    },
    recording_metadata={"measurement_condition": "free_living"},
)
print(dataset.index[["recording", "start_time", "end_time"]])

# %%
# Decide whether to reorient the sensor
# -------------------------------------
# Leave reorientation off if you verified the mounting throughout the week
# (with ``assume_single_sensor_aligned_to_body_frame=True`` above).
# If you expect frequent mounting errors, set
# ``assume_single_sensor_aligned_to_body_frame=False`` on ``AX6Dataset`` and
# read the wear-time guidance below before enabling this option. The commented
# block corrects flipped or sideways mounting during walking. The adaptive
# detector finds gait before we correct each gait sequence group. We assume the
# sensor's z axis still points along the anatomical PA axis in either direction.
from mobgap.pipeline import MobilisedPipelineHealthy

pipeline = MobilisedPipelineHealthy(retain_intermediate_results=True)

# from mobgap.gait_sequences import GsdIluzAdaptiveGravity
# from mobgap.re_orientation import ReorientationMethodDM
#
# pipeline.set_params(
#     gait_sequence_detection=GsdIluzAdaptiveGravity(
#         expected_pa_axis="z", pa_peak_aggregation="max"
#     ),
#     per_gs_reorientation=ReorientationMethodDM(correction_mode="full"),
# )

# %%
# Decide how to measure wear time
# -------------------------------
# If the participant could remove the sensor, estimate wear from the signals.
# The pretrained SUSTAIN XGBoost model expects 100 Hz signals aligned with
# the body axes throughout the day (provided by
# ``assume_single_sensor_aligned_to_body_frame=True`` on ``AX6Dataset``). The
# gait pipeline's optional correction only applies within gait sequence groups
# and does not change the wear detector's input.
#
# .. warning::
#    If you expect frequent sensor misorientation, you can't rely on any
#    of MobGap's current wear-time detectors to estimate wear from the
#    uncorrected signals. The signal-based, XGBoost and CNN detectors all
#    use measurements along specific body axes. We recommend a separate
#    orientation check before running the full pipeline.
#
#    1. Run :class:`~mobgap.re_orientation.ReorientationMethodDM` in
#       ``full`` mode on detected gait sequences outside the main pipeline.
#    2. Inspect the results and the raw signals manually. Check whether
#       the same rotation explains the whole recording or whether the
#       mounting changed, for example after the sensor was reattached.
#    3. Where you can establish the orientation, manually rotate the
#       entire affected interval, including periods without walking.
#       For right-angle rotations, use :func:`~mobgap.utils.rotations.flip_dataset`.
#       Supply the corrected recording to both wear detection and the
#       gait pipeline, leaving automatic reorientation off.
#
#    See :ref:`reorientation_method_dm` for help interpreting the results.
#    If you can't establish the orientation throughout the day, use
#    independent wear-time measurements for the daily totals in ``process_day``.
#
# If the sensor was fixed in place and you know it was worn throughout
# the recording, replace the XGBoost import and detector with the commented
# alternative below. It assumes continuous wear and counts recorded time
# without using the sensor axes. It cannot detect when the participant
# removed the device. For this option, installing ``mobgap[ax6]`` is sufficient.
from mobgap.weartime.xgboost import WtdMegaritisXGBoost

detector = WtdMegaritisXGBoost(
    **WtdMegaritisXGBoost.PredefinedParameters.sustain_weartime
)

# from mobgap.weartime import AssumeAlwaysWornWearTimeDetector
#
# detector = AssumeAlwaysWornWearTimeDetector()

# %%
# Calculate secondary outcomes on the same signals
# ------------------------------------------------
# We keep the prepared signals for one day so the calculators see the same
# axes as the gait pipeline. The pipeline numbers samples from the start
# of the day's recording. If a walking bout (WB) starts at sample 500,
# a stride starting at sample 520 starts at sample 20 in the bout signal.
# We need the latter position when we pass the strides to the calculators.
# See :ref:`sphx_glr_auto_examples_secondary_outcomes__02_secondary_outcomes_after_pipeline.py`
# for a walkthrough of both calculations.
import pandas as pd
from mobgap.secondary_outcomes import (
    DEFAULT_WB_SDMO_CALCULATORS,
    TurnKinematics,
)


def calculate_bout_outcomes(gait, sampling_rate_hz):
    bouts = gait.per_wb_parameters_
    rows = []
    for bout, signal in gait.iter_preprocessed_gs_groups(intersections=bouts):
        strides = gait.per_stride_parameters_.loc[bout.id].copy()
        strides.loc[:, ["start", "end"]] -= bout.start
        measures = [
            calculator.reset()
            .calculate(
                signal,
                sampling_rate_hz=sampling_rate_hz,
                stride_list=strides,
            )
            .signal_based_parameters_
            for calculator in DEFAULT_WB_SDMO_CALCULATORS.values()
        ]
        rows.append(pd.concat(measures))
    return pd.DataFrame(rows, index=bouts.index)


# %%
# A turn can extend beyond the final bout boundaries. Use every raw turn
# once, retaining its original group, gait sequence and turn IDs.
def calculate_turn_outcomes(gait, sampling_rate_hz):
    turns = gait.raw_turn_list_
    # Without gait sequences the pipeline returns a table without columns.
    # Preserve the same event index and a zero turn count on these days.
    if turns.columns.empty:
        return pd.DataFrame(
            columns=["start", "end", "duration_s", "angle_deg", "direction"],
            index=turns.index,
            dtype=float,
        ).astype(
            {
                "start": "int64",
                "end": "int64",
                "direction": pd.CategoricalDtype(["left", "right"]),
            }
        )
    rows = []
    for _, signal in gait.iter_preprocessed_gs_groups(intersections=turns):
        turn = TurnKinematics().calculate(
            signal, sampling_rate_hz=sampling_rate_hz
        )
        rows.append(turn.signal_based_parameters_)
    return turns.join(pd.DataFrame(rows, index=turns.index))


# %%
# Collect results by local date
# -----------------------------
# Each iteration produces two event tables and two single-row tables.
# The iterator adds the date to the event IDs, which restart each day.
# For the summaries we replace the single-recording index with the date.
from dataclasses import dataclass
from functools import partial

from tpcp.misc import TypedIterator, measure_time


@dataclass
class DayResults:
    bouts: pd.DataFrame
    turns: pd.DataFrame
    daily: pd.DataFrame
    day_info: pd.DataFrame


def combine_days(results, field, *, events=False):
    dates = pd.Index(
        [row.input.group_label.start_time.date() for row in results],
        name="date",
    )
    frames = [getattr(row.result, field) for row in results]
    if events:
        return pd.concat(frames, keys=dates)
    return pd.concat(frames, ignore_index=True).set_axis(dates)


iterator = TypedIterator(
    DayResults,
    aggregations=[
        ("bouts", partial(combine_days, field="bouts", events=True)),
        ("turns", partial(combine_days, field="turns", events=True)),
        ("daily", partial(combine_days, field="daily")),
        ("day_info", partial(combine_days, field="day_info")),
    ],
)

# %%
# Summarize secondary outcomes across walking bouts
# -------------------------------------------------
# The gait pipeline already reports primary outcomes for each duration bin.
# We'll reuse those bins and pass along the pipeline's mask. The default
# thresholds check primary gait measures only. They leave bout duration
# and the secondary measures unchecked.
# Selecting only the secondary measures avoids duplicating the bout and
# duration counts already present in the primary summaries.
from mobgap.aggregation import DmoAggregator


def summarize_secondary_outcomes(gait, secondary):
    bout_data = gait.per_wb_parameters_[["duration_s"]].join(secondary)
    aggregator = DmoAggregator(
        **DmoAggregator.PredefinedParameters.sensor_based_outcomes
    )
    summaries = aggregator.aggregate(
        bout_data, wb_dmos_mask=gait.per_wb_parameter_mask_
    ).aggregated_data_
    return summaries.loc[
        :, summaries.columns.get_level_values("measure").isin(secondary.columns)
    ]


# %%
# Summarize turns
# ---------------
# We summarize all turns together, including those outside walking bouts.
# Taking the absolute angle keeps left and right turns from cancelling out.
# We use the same column layout as the primary summaries, with ``turn_all``
# in place of a walking bout duration bin.
def summarize_turns(turns, primary):
    measures = turns.drop(columns=["start", "end", "direction", "angle_deg"])
    measures = measures.assign(abs_angle_deg=turns["angle_deg"].abs())
    stats = measures.agg(["count", "mean", "median", "std"]).unstack()
    summary = pd.DataFrame([stats], index=primary.index)
    summary.columns = pd.MultiIndex.from_tuples(
        [("turn_all", measure, stat) for measure, stat in stats.index],
        names=primary.columns.names,
    )
    return summary


# %%
# Process every day before filtering
# ----------------------------------
# Wear time determines which days contribute to the week. We don't remove
# individual non-wear intervals from the gait signal. Keeping the daily rows
# lets us change the inclusion criteria without rerunning the pipeline.
#
# The pipeline has already applied the Mobilise-D plausibility thresholds
# and aggregated the primary outcomes. We can use ``aggregated_parameters_``
# directly alongside the two summaries above.
#
# We time each day from loading the signals through computing the summaries.
# The difference between the split boundaries gives us the recording duration,
# including any time the participant spent without the sensor.
def process_day(day, result: DayResults) -> DayResults:
    with measure_time() as day_timer:
        sampling_rate_hz = day.sampling_rate_hz
        wear = detector.reset().detect(
            day.data_ss, sampling_rate_hz=sampling_rate_hz
        )

        gait = pipeline.reset().run(day)
        secondary = calculate_bout_outcomes(gait, sampling_rate_hz)
        result.bouts = gait.per_wb_parameters_.join(secondary)
        result.turns = calculate_turn_outcomes(gait, sampling_rate_hz)

        primary_summary = gait.aggregated_parameters_
        secondary_summary = summarize_secondary_outcomes(gait, secondary)
        turn_summary = summarize_turns(result.turns, primary_summary)
        result.daily = pd.concat(
            [primary_summary, secondary_summary, turn_summary], axis=1
        )

    label = day.group_label
    result.day_info = pd.DataFrame(
        {
            "recording_duration_s": [
                (label.end_time - label.start_time).total_seconds()
            ],
            "processing_time_s": [day_timer["runtime_s"]],
            "total_worn_h": [wear.total_weartime_min_ / 60],
            "waking_worn_h": [wear.total_weartime_during_waking_min_ / 60],
        }
    )
    return result


# %%
# Run one day at a time or in parallel
# ------------------------------------
# After checking your configuration on a short recording, disable the
# :ref:`runtime_safety_checks` for the full recording to reduce overhead.
# Each call loads one day's signals and keeps only the result tables.
from tpcp import config_context

with config_context(runtime_safety_checks=False), measure_time() as loop_timer:
    for day, result in iterator.iterate(dataset):
        process_day(day, result)

# %%
# To process multiple days at once, replace the entire ``with`` block above
# with the commented code below. With ``n_jobs=2``, two worker processes
# each handle a different day. Both days' signals must fit in memory at once.
#
# Many numerical operations in the pipeline release Python's global
# interpreter lock (GIL), including parts of the wear-time feature extraction.
# Some libraries also use multiple threads internally. Starting processes
# and transferring results can outweigh the time saved by processing days
# in parallel. Time the sequential loop on your recording, then try a few
# values of ``n_jobs`` and compare the total runtime and peak memory use.
#
# Each process updates its own copy of the result. ``Parallel`` returns the
# tables in submission order, so we can match them to the iterator's
# original result objects before reading ``results_``.
# Use the parallel helpers from tpcp to pass the runtime settings to workers.

# from tpcp.parallel import Parallel, delayed
#
# with config_context(runtime_safety_checks=False), measure_time() as loop_timer:
#     jobs = list(iterator.iterate(dataset))
#     completed = Parallel(n_jobs=2)(
#         delayed(process_day)(day, result) for day, result in jobs
#     )
#     for (_, result), finished in zip(jobs, completed, strict=True):
#         result.bouts = finished.bouts
#         result.turns = finished.turns
#         result.daily = finished.daily
#         result.day_info = finished.day_info

# %%
# Compare the elapsed time for the whole loop across runs. With multiple
# workers, the daily processing times overlap, so their sum can exceed
# the elapsed time.
print(f"Processing all days took {loop_timer['runtime_s']:.1f} seconds.")
results = iterator.results_

# %%
# On days without events there were no secondary measures to summarize.
# Fill only missing counts. A missing mean or percentile stays missing.
counts = results.daily.columns.get_level_values("aggregation") == "count"
results.daily.loc[:, counts] = results.daily.loc[:, counts].fillna(0)

# %%
# Average valid days over the week
# --------------------------------
# We'll require at least 12 hours of wear during the default 07:00–22:00
# local waking window on at least three days. This example includes days
# with exactly 12 hours. Use ``> 12`` to match the stricter threshold in
# the Mobilise-D Clinical Validation Study (CVS) export.
#
# Each valid day has equal weight. Weekly walking duration is the mean number of
# seconds walked per valid day. A day without walking contributes zero
# duration, while missing gait-quality values are skipped in the mean.
from mobgap.clinical_dmos import select_dmo_outcomes
from mobgap.utils.df_operations import flatten_multiindex

day_info = results.day_info
day_info["valid_day"] = day_info["waking_worn_h"] >= 12
print(day_info)

# %%
# Look at the first date. If recording started at noon, even continuous
# wear gives us only ten hours before 22:00. That date stays in the daily
# file, but its walking time won't contribute to the weekly average.
#
# .. note::
#    MobGap doesn't provide a standard weekly aggregation for secondary
#    outcomes because there is no established method. In this example,
#    we average the daily summaries. A day with two bouts therefore has
#    the same weight as a day with twenty. If you want each bout to have
#    equal weight, use the individual bouts from the valid days instead.
valid_days = results.daily.loc[day_info["valid_day"]]
weekly = valid_days.mean().to_frame().T
if len(valid_days) < 3:
    weekly = weekly.iloc[:0]

# %%
# Select the 26 digital mobility outcomes (DMOs) in the CVS reference
# table while the columns still identify the duration bin, measure and
# statistic. In addition to the 24 outcomes in the `aggregation recommendations
# <https://doi.org/10.1038/s41746-026-03222-z>`_, the table includes the
# count of bouts over 10 and up to 30 seconds and the total number of turns
# fully contained in bouts. The ``turn_all`` summaries include all detected
# turns in gait sequences. See the :ref:`mobilised_turn_validation` note.
# The same selection works on the daily and weekly tables.
outcome_set = "mobilised_clinical_validation_study"
daily_primary = select_dmo_outcomes(results.daily, outcome_set)
weekly_primary = select_dmo_outcomes(weekly, outcome_set)

# %%
# Save the results
# ----------------
# Keep the raw primary and secondary outcomes side by side in each event
# file. The date and event IDs link the rows back to the recording.
# Combine only the three DMO column levels into labels such as
# ``wb_all__duration_s__sum``. Grouping keys such as the local date stay
# in the row index and appear as separate fields in the CSV.
# The full daily file includes recording duration and processing time in
# seconds alongside wear time and the decision to include each date.
# If fewer than three days qualify, both weekly files contain only headers.
#
# Each gait sequence ID is unique within a day, so we drop the redundant
# ``gs_group_id`` when saving turns. If you enable reorientation
# and need to trace mounting changes, omit ``droplevel`` to keep the group ID.
# During daily processing, also save ``orientation`` and ``correction_applied``
# from ``gait.gs_list_`` once per group. Use the date and group ID to look up
# the correction for each turn.
flatten_dmo_columns = partial(
    flatten_multiindex, levels=["duration_bin", "measure", "aggregation"]
)

output = Path("results")
output.mkdir(exist_ok=True)
results.bouts.to_csv(output / "walking_bouts.csv")
results.turns.droplevel("gs_group_id").to_csv(output / "turns.csv")
flatten_dmo_columns(results.daily).join(day_info).to_csv(output / "daily.csv")
flatten_dmo_columns(daily_primary).to_csv(output / "daily_primary.csv")
flatten_dmo_columns(weekly).assign(n_valid_days=len(valid_days)).to_csv(
    output / "weekly.csv", index=False
)
flatten_dmo_columns(weekly_primary).to_csv(
    output / "weekly_primary.csv", index=False
)

# %%
# Read the six CSV files
# ----------------------
# These shortened headers show selected columns in file order. Each
# ``...`` stands for omitted columns. In the two event files, ``start``
# and ``end`` are sample positions within that day's recording.
# The calculators supply the secondary column names. If a recording has
# no turns at all, its files omit the secondary turn measures. The same
# applies to secondary bout measures when no bouts were detected.
#
# **walking_bouts.csv** has one row per walking bout. Use the date and
# bout ID together to identify a bout. Walking bout assembly assigns its
# own IDs because a bout can include strides from several gait sequences.
#
# .. code-block:: text
#
#    date,wb_id,start,end,...,duration_s,...,walking_speed_mps,...,rms_acc_is,...
#
# **turns.csv** has one row per detected turn. Turn IDs restart within
# each gait sequence, so use the date, gait sequence ID and turn ID together.
#
# .. code-block:: text
#
#    date,gs_id,turn_id,start,end,duration_s,angle_deg,direction,...,turn_smoothness,...
#
# **daily.csv** has one row per local date, including days with too little
# wear time. Check ``valid_day`` to see which dates contributed to the week.
#
# .. code-block:: text
#
#    date,...,wb_all__duration_s__sum,...,wb_all__rms_acc_is__mean,...,
#    turn_all__turn_peak_ang_vel__mean,...,recording_duration_s,processing_time_s,
#    total_worn_h,waking_worn_h,valid_day
#
# **daily_primary.csv** keeps the same dates and the 26 primary Mobilise-D
# outcomes. Use the date to look up wear time in ``daily.csv``.
#
# .. code-block:: text
#
#    date,wb_all__duration_s__median,...,wb_all__duration_s__sum,...,wb_60__count
#
# **weekly.csv** has one row of averages across valid days. For example,
# ``wb_all__duration_s__sum`` is the mean of the daily walking times in
# seconds. The last column tells you how many days qualified.
#
# .. code-block:: text
#
#    wb_all__duration_s__count,...,wb_all__duration_s__sum,...,
#    wb_all__rms_acc_is__mean,...,turn_all__turn_peak_ang_vel__mean,...,n_valid_days
#
# **weekly_primary.csv** contains the same weekly averages for just the
# 26 primary outcomes. Both weekly files are header-only if fewer than
# three days qualify.
#
# .. code-block:: text
#
#    wb_all__duration_s__median,...,wb_all__duration_s__sum,...,wb_60__count
