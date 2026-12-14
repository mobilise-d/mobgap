"""
Calculating secondary outcomes after running a Mobilise-D pipeline
==================================================================

Usually, you'll want to calculate secondary digital mobility outcomes (SDMOs) alongside
the primary outcomes for each recording in your dataset. As support for SDMOs is still
experimental, the Mobilise-D pipelines leave this step to you.

In practice, you can add the calculations to the same script you use to generate your
primary results. Immediately after ``safe_run``, loop over the final walking bouts (WBs)
in ``pipeline.per_wb_parameters_`` and calculate the measures you're interested in.
You can then save the results alongside the primary outcomes using the same WB IDs.
If you're also interested in turns, use a separate loop over the detected turns.

We'll do this for one recording and follow the root mean square (RMS) of vertical
acceleration from the first WB to the recording summary. The
:ref:`previous example <sphx_glr_auto_examples_secondary_outcomes__01_secondary_outcome_calculators.py>`
explains the inputs and results of the individual calculators.

Running the primary pipeline
----------------------------
We'll use the pipeline for healthy participants. If you've already run one of the
:ref:`preconfigured pipelines <sphx_glr_auto_examples_pipeline__03_preconfigured_mobilised_pipelines.py>`
with ``retain_intermediate_results=True`` (the default), you can start at the next section.

.. important::
    If you enable reorientation, calculate SDMOs on the **reoriented signal**.
    Slicing the raw recording at the correct WB boundaries would still give you the
    original sensor axes. The pipeline can apply a different correction to each gait
    sequence (GS), so even the channel representing vertical acceleration can change
    within a recording.

    :meth:`~mobgap.pipeline.MobilisedPipelineHealthy.iter_preprocessed_gs` gives you
    the body-frame data the pipeline actually used, including any correction.
    You don't need to estimate or apply the orientation again.

With ``retain_intermediate_results=False``, the pipeline keeps the result tables
but releases the prepared signals after the run. The tables tell us where each
bout and turn starts and ends, but the SDMO calculators also need the signal
between those boundaries. Without it, ``iter_preprocessed_gs()`` raises a
``RuntimeError`` and you'll need to rerun the pipeline with retention enabled.
"""

from mobgap.data import LabExampleDataset
from mobgap.gait_sequences import GsdIluzAdaptiveGravity
from mobgap.pipeline import MobilisedPipelineHealthy
from mobgap.re_orientation import ReorientationMethodDM

short_trial = LabExampleDataset().get_subset(
    cohort="HA", participant_id="001", test="Test11", trial="Trial1"
)

# %%
# We'll also enable :ref:`sensor reorientation <reorientation_method_dm>` to show
# how to reuse the corrected signals. This step is optional. As we have to detect
# the GSs before we can reorient them, we use a detector that works directly on
# sensor-frame data. Here we assume the forward axis of the sensor is known.
pipeline = MobilisedPipelineHealthy(
    gait_sequence_detection=GsdIluzAdaptiveGravity(),
    per_gs_reorientation=ReorientationMethodDM(),
    # Keep the prepared signal for each GS, including any reorientation.
    # This costs extra memory, but lets us use iter_preprocessed_gs() to
    # extract the signal for each WB and turn after safe_run() returns.
    retain_intermediate_results=True,
).safe_run(short_trial)

# %%
# From gait sequences to walking bouts
# ------------------------------------
# We can get everything we need from the executed pipeline. Let's first look
# at the sections of the recording for which we have a prepared signal.
sampling_rate_hz = pipeline.datapoint.sampling_rate_hz
pipeline.gs_list_.filter(items=["start", "end", "correction_applied"])

# %%
# Here ``correction_applied`` is false for all GSs. We deliberately use the
# same iterator whether a correction was necessary or not. If you enabled
# reorientation, you can inspect ``pipeline.gs_list_["orientation"]`` as well.
# The flag alone doesn't tell you whether the orientation could be resolved.
#
# Without arguments, ``iter_preprocessed_gs()`` gives us one signal per row
# of this table.
#
# For our analysis we want one result per accepted WB. The pipeline can discard
# strides or split a GS into several WBs, so let's look at the WB boundaries.
wbs = pipeline.per_wb_parameters_
wbs[["start", "end", "duration_s"]]

# %%
# We get four WBs here. INDIP identified six in the same trial. In particular,
# the reference WB 2 we used in the previous example starts at sample 3853.
# It overlaps the detected WB 1, which starts at 3975. The IDs are local to
# each table, so joining the two tables on ``wb_id`` would pair unrelated bouts.
#
# Passing this table as ``intersections`` gives us one slice per WB, in table
# order. Let's take just the first one to see what the iterator returns.
first_wb, first_signal = next(pipeline.iter_preprocessed_gs(intersections=wbs))
first_wb, first_signal.shape

# %%
# The first WB starts at sample 398 and ends just before sample 1172.
# That gives us 774 samples, including any turns and gaps between strides.
# The signal keeps its original index, so use ``iloc`` for positions within
# the slice. Treat the signal as read-only, as it can share data with the pipeline.
#
# .. note:: Each requested interval has to fit entirely within one GS. If any
#           interval crosses a GS boundary, the iterator raises a ``ValueError``
#           before yielding the first slice. If this happens for WBs, check
#           whether the break allowed by the walking bout assembly
#           (``max_break_s``) lets it join strides across a gap that the GS
#           detector kept separate (``max_gap_s``).
#
# Selecting the calculators
# -------------------------
# We can try different sets of calculators on the same pipeline results.
# Let's start with the collection of WB calculators provided by mobgap.
from mobgap.secondary_outcomes import DEFAULT_WB_SDMO_CALCULATORS

wb_calculators = dict(DEFAULT_WB_SDMO_CALCULATORS)
list(wb_calculators)

# %%
# This is just a dictionary of configured algorithms. The keys will become
# column labels in our result. Let's try one of them on the first WB.
rms = wb_calculators["rms"].clone().calculate(first_signal)
rms.signal_based_parameters_["rms_acc_is"]

# %%
# We get about 1.87 m/s². To calculate only these RMS measures for all bouts,
# you could use ``wb_calculators = {"rms": wb_calculators["rms"]}`` below.
# You can also add your own configured calculators to the copy. We'll keep the
# full collection, including the calculators that need stride information.
#
# Matching strides to the signal
# ------------------------------
# The iterator gives us the ID of the WB, so we can use it to look up exactly
# the strides the pipeline retained for this bout.
pipeline.per_stride_parameters_.loc[first_wb.id, ["start", "end"]].head()

# %%
# The first stride runs from sample 398 to 530 in the recording. In our slice
# it starts at position 0 and ends at 132. This is easy to miss, in particular
# because 398 and 530 would also be valid positions in the 774-sample slice.
# We'd simply be looking at the wrong part of the signal.
#
# Collecting one row per walking bout
# -----------------------------------
# We'll use :class:`~tpcp.misc.TypedIterator` to collect the results. If you have
# used the :ref:`gait sequence iterator <gs_iterator_example>` before, the pattern
# should look familiar. We define a small dataclass with the fields we want to
# store for each iteration. Here we only need one Series per bout.
from dataclasses import dataclass

import pandas as pd
from tpcp.misc import TypedIterator


@dataclass
class OutcomeResult:
    parameters: pd.Series


# %%
# We can pass the same three inputs to every WB calculator. Each calculator
# uses the inputs it needs and accepts the others as extra keyword arguments.
# As ``calculate`` stores the result on the instance, we clone the configured
# algorithms for each bout.
wb_iterator = TypedIterator(OutcomeResult)
for (wb, prepared), result in wb_iterator.iterate(
    pipeline.iter_preprocessed_gs(intersections=wbs)
):
    strides = pipeline.per_stride_parameters_.loc[wb.id].copy()
    # This is essential. All calculators that use stride boundaries expect
    # positions relative to this WB, while the pipeline reports recording positions.
    strides.loc[:, ["start", "end"]] -= wb.start

    parameters = {}
    for name, calculator in wb_calculators.items():
        calculated = calculator.clone().calculate(
            prepared, sampling_rate_hz=sampling_rate_hz, stride_list=strides
        )
        parameters[name] = calculated.signal_based_parameters_
    result.parameters = pd.concat(parameters, names=["algorithm", "parameter"])

# %%
# ``results_.parameters`` contains the Series in iteration order. We can use
# the original WB index to turn them into a table. Let's select just the RMS
# columns so we can compare the first row with our earlier calculation.
per_wb_sdmos = pd.DataFrame(wb_iterator.results_.parameters, index=wbs.index)
per_wb_sdmos["rms"]

# %%
# The first value in ``rms_acc_is`` is the 1.87 m/s² we calculated above.
# As both tables use the same WB IDs we can also place this column directly
# next to the primary outcomes.
wbs[["duration_s"]].join(per_wb_sdmos["rms"][["rms_acc_is"]])

# %%
# Summarizing walking bouts
# -------------------------
# We'd also like a single value for vertical acceleration RMS across WBs.
# If we only need the median, we can calculate it directly.
per_wb_sdmos["rms", "rms_acc_is"].median()

# %%
# This gives us about 1.96 m/s². Each of the four WBs contributes one value,
# regardless of its duration. If we also want the usual summaries for different
# bout durations, we can use :class:`~mobgap.aggregation.GenericAggregator`.
#
# The default duration groups require a flat table with a ``duration_s`` column. We therefore
# select one calculator at a time and add the duration from the original WB
# table. Concatenating the results restores the calculator names.
from mobgap.aggregation import GenericAggregator

summaries = {}
for name in per_wb_sdmos.columns.get_level_values("algorithm").unique():
    bout_data = per_wb_sdmos[name].join(wbs[["duration_s"]])
    summaries[name] = GenericAggregator().aggregate(bout_data).aggregated_data_

aggregated_sdmos = pd.concat(
    summaries, axis=1, names=["algorithm", "parameter"]
)
aggregated_sdmos["rms"].filter(like="rms_acc_is__median").T

# %%
# ``all__rms_acc_is__median`` matches our calculation above. The median for
# ``wb_10`` is about 2.05 m/s² because the first WB lasted only 7.74 seconds
# and drops out. No WB lasted longer than 30 seconds, hence the missing values
# for ``wb_30`` and ``wb_60``.
#
# For grouped analyses, pass ``groupby`` and ``expected_groups`` to the aggregator
# so recordings with no detected bouts can still be represented. The validity
# thresholds for primary outcomes are not applied automatically.

# %%
# Calculating outcomes for individual turns
# -----------------------------------------
# If you're only interested in WB outcomes, you can stop here. For turn
# outcomes we'll go back to the turns detected in each GS before WB assembly.
# Let's put the beginning of the first detected turn next to the beginning
# of the WB it overlaps.
turns = pipeline.raw_turn_list_
pd.concat({"First turn": turns.iloc[0], "Second WB": wbs.iloc[1]}, axis=1).loc[
    ["start", "end"]
]

# %%
# The turn starts at sample 3934, but the WB only starts at 3975. Had we
# looked for this turn within the WB, we'd have cut off the first 41 samples.
# Let's look at the actual signal we would lose. We can pass just the first
# row of the turn table to the same method we used for the WBs.
import matplotlib.pyplot as plt
import numpy as np

first_turn, turn_signal = next(
    pipeline.iter_preprocessed_gs(intersections=turns.head(1))
)
time_s = np.arange(len(turn_signal)) / sampling_rate_hz
wb_start_s = (wbs.iloc[1].start - first_turn.start) / sampling_rate_hz

fig, ax = plt.subplots(figsize=(7, 3))
ax.plot(time_s, turn_signal["gyr_is"], color="C0")
ax.axvspan(0, wb_start_s, color="C1", alpha=0.2, label="Outside the WB")
ax.axvline(wb_start_s, color="C1", label="Start of the WB")
ax.set(xlabel="Time since turn onset [s]", ylabel="Yaw velocity [°/s]")
ax.legend()
fig.tight_layout()
plt.show()

# %%
# Look at the lowest point of the blue line. It falls in the shaded area,
# during the first 0.41 s of the turn. Cutting the turn at the WB boundary
# would actually remove the peak we're trying to measure.
# A detected turn can even fall entirely outside the accepted WBs.
#
# This is why we use a second loop over the original turns. The only change
# to the iterator call is the table we pass as ``intersections``. This time
# we only need the signal and sampling rate. We'll keep the same two column
# levels as before so we can select results in the same way.
from mobgap.secondary_outcomes import TurnKinematics

turn_iterator = TypedIterator(OutcomeResult)
for (turn, prepared), result in turn_iterator.iterate(
    pipeline.iter_preprocessed_gs(intersections=turns)
):
    calculated_turn = TurnKinematics().calculate(
        prepared, sampling_rate_hz=sampling_rate_hz
    )
    result.parameters = pd.concat(
        {"turn": calculated_turn.signal_based_parameters_},
        names=["algorithm", "parameter"],
    )

per_turn_sdmos = pd.DataFrame(
    turn_iterator.results_.parameters, index=turns.index
)
per_turn_metadata = turns
per_turn_metadata[["direction", "duration_s"]].join(per_turn_sdmos["turn"])

# %%
# Here the index is ``(gs_id, turn_id)``. We can look up the direction and
# duration of the first turn and see its peak angular velocity of about
# 122 degrees/s on the same row. Keep the duration with the smoothness score,
# as the score depends on the length of the turn.
#
# Adding the results to your generation script
# --------------------------------------------
# Before moving on to the next recording, save ``per_wb_sdmos`` and, if needed,
# ``aggregated_sdmos``, ``per_turn_sdmos`` and ``per_turn_metadata``. Keep the
# recording identifier with each table, as WB and turn IDs can repeat across
# recordings. Check for empty WB and turn tables independently before selecting
# individual rows or summarizing results.
#
# See the :doc:`secondary outcomes guide </guides/secondary_outcomes>` for advice
# on comparing bouts and turns of different durations.
