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
# The pipeline already gives us the individual windows. We can pass them
# straight to a ``TypedIterator`` and tell it what we want to keep for each
# WB. Here we only need one Series with all the parameters for that bout.
from dataclasses import dataclass

from tpcp.misc import TypedIterator

from mobgap.pipeline import aggregate_series


@dataclass
class OutcomeResult:
    parameters: pd.Series


# %%
# We use ``reset()`` to start each bout with the same calculator settings.
# Each calculator uses the inputs it needs and ignores the remaining arguments.
wb_iterator = TypedIterator(OutcomeResult)
wb_windows = pipeline.iter_preprocessed_gs(intersections=wbs)
for (wb, signal), result in wb_iterator.iterate(wb_windows):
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
    result.parameters = pd.concat(parameters, names=["algorithm", "parameter"])

# %%
# :func:`~mobgap.pipeline.aggregate_series` checks the WB IDs against the
# index we supply and puts the Series for each WB into one row. The two
# levels of the Series index become the columns of the table.
wb_tables = aggregate_series(
    OutcomeResult, wb_iterator.raw_results_, index=wbs.index
)
per_wb_sdmos = wb_tables["parameters"]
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
# If you're interested in turn outcomes, we recommend using all turns in
# ``pipeline.raw_turn_list_``. The pipeline often misses strides during turns,
# so a turn can fall partly or entirely outside the final WBs.
#
# Passing the turn list directly to ``iter_preprocessed_gs`` gives us the
# complete signal for each detected turn. As the mean yaw rate here reflects
# the change in heading, we keep it when calculating the peak for LDLJ.
from mobgap.secondary_outcomes import TurnKinematics

turns = pipeline.raw_turn_list_
turn_iterator = TypedIterator(OutcomeResult)
turn_windows = pipeline.iter_preprocessed_gs(intersections=turns)
for (turn, signal), result in turn_iterator.iterate(turn_windows):
    calculated_turn = TurnKinematics(zero_mean_normalisation=False).calculate(
        signal, sampling_rate_hz=sampling_rate_hz
    )
    result.parameters = pd.concat(
        {"turn": calculated_turn.signal_based_parameters_},
        names=["algorithm", "parameter"],
    )

# %%
# This time we pass the full ``(gs_id, turn_id)`` index. We can use it
# directly to look up the direction and duration of each turn.
turn_tables = aggregate_series(
    OutcomeResult, turn_iterator.raw_results_, index=turns.index
)
per_turn_sdmos = turn_tables["parameters"]
per_turn_metadata = turns
per_turn_metadata[["direction", "duration_s"]].join(per_turn_sdmos["turn"])

# %%
# Keep the duration alongside the smoothness score, as the
# score depends on the length of the turn. See the
# :doc:`secondary outcomes guide </guides/secondary_outcomes>` for details.
