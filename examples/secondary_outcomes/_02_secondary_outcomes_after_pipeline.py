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

With retention disabled, the pipeline keeps the result tables but releases the signals.
In that case, ``iter_preprocessed_gs()`` raises a ``RuntimeError`` and you'll need to
rerun the pipeline with retention enabled.
"""

from mobgap.data import LabExampleDataset
from mobgap.pipeline import MobilisedPipelineHealthy

short_trial = LabExampleDataset().get_subset(
    cohort="HA", participant_id="001", test="Test11", trial="Trial1"
)
pipeline = MobilisedPipelineHealthy(
    # Keep the prepared signals in memory so we can extract the data for
    # each walking bout and turn after safe_run() returns.
    retain_intermediate_results=True,
).safe_run(short_trial)

# %%
# Selecting the final walking bouts
# ---------------------------------
# :meth:`~mobgap.pipeline.MobilisedPipelineHealthy.iter_preprocessed_gs` returns
# the body-frame signal for each gait sequence (GS), including any reorientation
# applied by the pipeline.
# To get one slice per final WB, we pass the WB table as ``intersections``.
sampling_rate_hz = pipeline.datapoint.sampling_rate_hz
wbs = pipeline.per_wb_parameters_
wbs[["start", "end", "duration_s"]]

# %%
# WB IDs are local to each table. Use the pipeline's IDs to look up the
# corresponding strides, even if you have reference data for the same trial.
#
# .. note:: Each requested interval has to fit entirely within one GS. If any
#           interval crosses a GS boundary, the iterator raises a ``ValueError``
#           before yielding the first slice. If this happens for WBs, check
#           whether the break allowed by the walking bout assembly
#           (``max_break_s``) lets it join strides across a gap that the GS
#           detector kept separate (``max_gap_s``).
#
# Calculating outcomes for each walking bout
# ------------------------------------------
# We'll use the default collection of WB calculators. If you only need the
# RMS, you can select just that entry with ``{"rms": DEFAULT_WB_SDMO_CALCULATORS["rms"]}``.
import pandas as pd

from mobgap.secondary_outcomes import DEFAULT_WB_SDMO_CALCULATORS

wb_calculators = DEFAULT_WB_SDMO_CALCULATORS
list(wb_calculators)

# %%
# Some of these calculators also need the strides belonging to each WB.
# Have a look at the sample positions for the first few strides.
pipeline.per_stride_parameters_[["start", "end"]].head()

# %%
# The stride positions refer to the full recording. In the signal returned
# by the iterator, position zero is the start of the WB. We therefore
# subtract the WB start from both stride boundaries on a copy of the table.
#
# Each iteration gives us the WB with its original ID and the signal for
# that WB. We use ``reset()`` to get a fresh instance of each calculator
# with the same settings for every bout.
# Each calculator uses the inputs it needs and ignores the remaining arguments.
wb_rows = []
for wb, signal in pipeline.iter_preprocessed_gs(intersections=wbs):
    strides = pipeline.per_stride_parameters_.loc[wb.id].copy()
    # Essential here. Stride positions must be relative to the WB, whereas
    # the pipeline reports them relative to the start of the recording.
    strides.loc[:, ["start", "end"]] -= wb.start

    parameters = {}
    for name, calculator in wb_calculators.items():
        calculated = calculator.reset().calculate(
            signal, sampling_rate_hz=sampling_rate_hz, stride_list=strides
        )
        parameters[name] = calculated.signal_based_parameters_
    wb_rows.append(pd.concat(parameters, names=["algorithm", "parameter"]))

# %%
# The iterator yields one slice per row of ``wbs``, in the same order. We can
# reuse its index and select results by calculator and parameter name.
per_wb_sdmos = pd.DataFrame(wb_rows, index=wbs.index)
per_wb_sdmos["rms"]

# %%
# The shared WB index lets us put vertical acceleration RMS next to the
# duration of each bout.
wbs[["duration_s"]].join(per_wb_sdmos["rms"][["rms_acc_is"]])

# %%
# Summarizing walking bouts
# -------------------------
# To summarize the recording, we use :class:`~mobgap.aggregation.GenericAggregator`.
# It calculates summary statistics across all WBs and within duration groups.
# Each contributing bout carries the same weight within its group.
#
# The aggregator expects a flat table. We select one calculator at a time
# and add ``duration_s`` so the aggregator can assign bouts to duration groups.
# We then put the calculator names back on the outer column level.
from mobgap.aggregation import GenericAggregator

summaries = {}
for name in per_wb_sdmos.columns.unique("algorithm"):
    bout_data = per_wb_sdmos[name].join(wbs[["duration_s"]])
    summaries[name] = GenericAggregator().aggregate(bout_data).aggregated_data_

aggregated_sdmos = pd.concat(
    summaries, axis=1, names=["algorithm", "parameter"]
)
aggregated_sdmos["rms"].filter(like="rms_acc_is__median").T

# %%
# Read ``all__rms_acc_is__median`` as the median vertical acceleration RMS
# across all bouts. Compare the other rows with the durations above. If no
# bout qualifies for a duration group, its median is missing.
#
# For grouped analyses, pass ``groupby`` and ``expected_groups`` to the aggregator
# so recordings with no detected bouts can still be represented. The validity
# thresholds for primary outcomes are not applied automatically.

# %%
# Calculating outcomes for individual turns
# -----------------------------------------
# The pipeline detects turns before it assembles WBs. To get the complete
# signal for each turn, we pass the original turn table to the same iterator.
# We only need one calculator here and we don't need to look up any strides.
from mobgap.secondary_outcomes import TurnKinematics

turns = pipeline.raw_turn_list_
turn_rows = []
for turn, signal in pipeline.iter_preprocessed_gs(intersections=turns):
    calculated_turn = TurnKinematics().calculate(
        signal, sampling_rate_hz=sampling_rate_hz
    )
    turn_rows.append(calculated_turn.signal_based_parameters_)

# %%
# We'll keep the same column layout as for the WBs so we can select all
# turn parameters with ``per_turn_sdmos["turn"]``.
per_turn_sdmos = pd.concat(
    {"turn": pd.DataFrame(turn_rows, index=turns.index)},
    axis=1,
    names=["algorithm", "parameter"],
)
per_turn_metadata = turns
per_turn_metadata[["direction", "duration_s"]].join(per_turn_sdmos["turn"])

# %%
# The ``(gs_id, turn_id)`` index links each result to the original direction
# and duration. Keep the duration alongside the smoothness score, as the
# score depends on the length of the turn.
#
# To see why we use a separate loop, let's plot the first turn and mark
# the start of the WB it overlaps.
import matplotlib.pyplot as plt
import numpy as np

first_turn, turn_signal = next(
    pipeline.iter_preprocessed_gs(intersections=turns.head(1))
)
time_s = np.arange(len(turn_signal)) / sampling_rate_hz
overlapping_wbs = wbs[
    (wbs.start < first_turn.end) & (wbs.end > first_turn.start)
]
wb_start_s = (
    overlapping_wbs.iloc[0].start - first_turn.start
) / sampling_rate_hz

fig, ax = plt.subplots(figsize=(7, 3))
ax.plot(time_s, turn_signal["gyr_is"], color="C0")
ax.axvspan(0, wb_start_s, color="C1", alpha=0.2, label="Outside the WB")
ax.axvline(wb_start_s, color="C1", label="Start of the WB")
ax.set(xlabel="Time since turn onset [s]", ylabel="Yaw velocity [°/s]")
ax.legend()
fig.tight_layout()
plt.show()

# %%
# The shaded part of the signal falls outside the WB. Cutting the turn at
# the WB boundary would remove the peak we're trying to measure. A detected
# turn can even fall entirely outside the accepted WBs.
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
