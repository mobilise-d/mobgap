"""
Calculating secondary outcomes after running a Mobilise-D pipeline
==================================================================

Usually, you'll want to calculate secondary digital mobility outcomes (SDMOs)
alongside the primary outcomes for each recording in your dataset. There is
little consensus on which SDMOs to include in a mobility pipeline, which parts
of the recording to use and how to summarize the results across a recording.

That's why we haven't settled on a high-level interface for this step.
For now, we give you direct access to the individual calculators and the
signals the pipeline used. This makes it easy to try different combinations,
add your own calculations or change how you aggregate the results.

In this example, we'll put these pieces together for one recording. We'll
calculate SDMOs for each final walking bout (WB), join them to the primary
outcomes and summarize them across WBs. We'll handle individual turns
separately.

For the default WB measures, you can reuse the first loop in your own script.
For details on individual measures, see the
:ref:`previous example <sphx_glr_auto_examples_secondary_outcomes__01_secondary_outcome_calculators.py>`.

Running the primary pipeline
----------------------------
We'll use the pipeline for healthy participants. If you've already run one of the
:ref:`preconfigured pipelines <sphx_glr_auto_examples_pipeline__03_preconfigured_mobilised_pipelines.py>`
with ``retain_intermediate_results=True`` (the default), you can start at the next section.

With retention disabled, the pipeline keeps the result tables but releases the signals.
In that case, ``iter_preprocessed_gs_groups()`` raises a ``RuntimeError`` and you'll need to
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
# :meth:`~mobgap.pipeline.MobilisedPipelineHealthy.iter_preprocessed_gs_groups` returns
# one body-frame signal per gait sequence (GS) group. By default, sequences
# separated by at most 10 seconds share a group. The signal includes the
# samples between sequences and any reorientation applied to the group.
# To get one slice per final WB, we pass the WB table as ``intersections``.
sampling_rate_hz = pipeline.datapoint.sampling_rate_hz
wbs = pipeline.per_wb_parameters_
wbs[["start", "end", "duration_s"]]

# %%
# WB IDs are local to each table. Use the pipeline's IDs to look up the
# corresponding strides, even if you have reference data for the same trial.
#
# .. note:: A bout can span several gait sequences but normally stays within
#           one group. The default grouping threshold (10 seconds) exceeds
#           the maximum break allowed within a bout (3 seconds).
#           If you change either threshold and a bout crosses a group
#           boundary, the iterator raises a
#           ``ValueError`` before yielding the first slice. Rerun the pipeline
#           with ``gs_group_max_gap_s`` larger than the ``max_break_s`` used in
#           walking bout assembly.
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
# We'll use this calculation again later, so let's put it in a function.
# We use ``reset()`` to start each bout with the same calculator settings.
# Each calculator uses the inputs it needs and ignores the remaining arguments.
def calculate_wb_sdmos(wb, signal):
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
    return pd.concat(parameters, names=["algorithm", "parameter"])


# %%
# Now we can collect one Series per WB.
wb_rows = []
for wb, signal in pipeline.iter_preprocessed_gs_groups(intersections=wbs):
    wb_rows.append(calculate_wb_sdmos(wb, signal))

# %%
# The iterator yields one slice per WB in the order of the input table.
# We can therefore use the same WB IDs for our results.
per_wb_sdmos = pd.DataFrame(wb_rows, index=wbs.index)
per_wb_sdmos

# %%
# Combining primary and secondary outcomes
# ----------------------------------------
# Most of the time, we'll want the secondary outcomes alongside the primary
# outcomes the pipeline already calculated for each WB.
#
# The first column level tells us which calculator produced each parameter.
# With the default collection, the parameter names alone are unique, so we
# can drop the ``algorithm`` level and join the two tables on ``wb_id``.
# If you run the same calculator with different settings, give the resulting
# parameters distinct names before dropping that level.
sdmos = per_wb_sdmos.droplevel("algorithm", axis="columns")
per_wb_parameters = wbs.join(sdmos)
per_wb_parameters

# %%
# Summarizing walking bouts
# -------------------------
# There is no established way of summarizing secondary outcomes across WBs.
# Feel free to experiment with different summaries for your research question.
#
# As a starting point, we provide :class:`~mobgap.aggregation.DmoAggregator`.
# We use the WB duration groups from the original Mobilise-D studies and
# include two more groups to give you a fuller picture of how outcomes vary
# with bout duration. The original studies did not use the groups up to
# 10 seconds and over 30 and up to 60 seconds. These additional groups have
# not been validated for deriving clinically relevant outcomes.
#
# For each group, it calculates the mean, median, standard deviation and the
# 10th and 90th percentiles of each measure. Each WB contributes equally.
#
# The pipeline has already aggregated the primary outcomes, so we only pass
# the secondary outcomes and the WB duration. Let's look at all the summaries
# we get for the RMS of vertical acceleration.
from mobgap.aggregation import DmoAggregator

wb_sdmos = per_wb_parameters[["duration_s", *sdmos.columns]]
defaults = DmoAggregator.PredefinedParameters.sensor_based_outcomes
aggregated_sdmos = (
    DmoAggregator(**defaults).aggregate(wb_sdmos).aggregated_data_
)
aggregated_sdmos.xs("rms_acc_is", axis=1, level="measure").T

# %%
# Each column identifies a duration bin, a measure and an aggregation.
# For example, we can compare the median across all bouts with the median
# for bouts longer than 30 seconds. Each measure has its own count of valid
# observations. The separate bout count includes every bout with a known duration.
aggregated_sdmos.loc[
    :, [("wb_all", "rms_acc_is", "median"), ("wb_30", "rms_acc_is", "median")]
]

# %%
# To add a bin for bouts longer than two minutes, extend the ordered list.
# A missing upper bound leaves the interval open. We can also add a summary
# for just one of the secondary outcomes.
from mobgap.aggregation import get_default_sdmo_aggregations


def summaries(columns):
    return [*get_default_sdmo_aggregations(columns), ("rms_acc_is", "max")]


custom_aggregator = DmoAggregator(**defaults).set_params(
    aggregations=summaries,
    duration_bins=[*defaults["duration_bins"], ("wb_120", (120, None))],
)
custom_sdmos = custom_aggregator.aggregate(wb_sdmos).aggregated_data_
custom_sdmos.xs("max", level="aggregation", axis=1).T

# %%
# For grouped analyses, supply ``groupby`` and ``expected_groups`` to include
# recordings with no detected bouts. To count each bout once, use the four
# nonoverlapping ranges up to 10 seconds, 10 to 30, 30 to 60 and over 60.
# A bout of exactly 10, 30 or 60 seconds belongs to the shorter range.

# %%
# Calculating outcomes for individual turns
# -----------------------------------------
# If you're interested in turn outcomes, we recommend using all turns in
# ``pipeline.raw_turn_list_``. The pipeline often misses strides during turns,
# so a turn can fall partly or entirely outside the final WBs.
#
# Passing the turn list directly to ``iter_preprocessed_gs_groups`` gives us the
# complete signal for each detected turn.
from mobgap.secondary_outcomes import TurnKinematics

turns = pipeline.raw_turn_list_
turn_rows = []
for turn, signal in pipeline.iter_preprocessed_gs_groups(intersections=turns):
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
# The ``(gs_group_id, gs_id, turn_id)`` index links each result to the original direction
# and duration. Keep the duration alongside the smoothness score, as the
# score depends on the length of the turn. See the
# :doc:`secondary outcomes guide </guides/secondary_outcomes>` for details.

# %%
# Generic post-processing
# -----------------------
# If you want to do more than calculate secondary outcomes, you can often
# combine the calculations in a single loop over all WBs or a single loop
# over all turns. A ``TypedIterator`` from tpcp can help you collect the
# results, especially if they have different shapes.
#
# For example, let's also keep track of which turns overlap each WB.
# We get one row of SDMOs per WB, but we might find several turns in
# the same WB or none at all.
#
# We first tell the iterator what we'll collect in each iteration.
from dataclasses import dataclass
from functools import partial

from tpcp.misc import TypedIterator

from mobgap.pipeline import aggregate_series


@dataclass
class WbResult:
    sdmos: pd.Series
    turns: pd.DataFrame


# %%
# Now we can tell the iterator how to combine each field. For ``sdmos``,
# :func:`~mobgap.pipeline.aggregate_series` puts each Series into one row
# and uses the WB IDs as the index.
#
# For ``turns`` we want to keep all rows and their original turn IDs.
# We can concatenate the tables and add the WB ID as an outer index level.
def combine_turns(raw_results):
    return pd.concat([row.result.turns for row in raw_results], keys=wbs.index)


iterator = TypedIterator(
    WbResult,
    aggregations=[
        ("sdmos", partial(aggregate_series, "sdmos", index=wbs.index)),
        ("turns", combine_turns),
    ],
)

# %%
# We can reuse our function with the default calculators. To find the turns,
# we compare the original recording positions. A turn that ends exactly
# where the WB starts doesn't overlap it.
for (wb, signal), result in iterator.iterate(
    pipeline.iter_preprocessed_gs_groups(intersections=wbs)
):
    result.sdmos = calculate_wb_sdmos(wb, signal)
    result.turns = turns.loc[
        (turns["start"] < wb.end) & (turns["end"] > wb.start)
    ]

# %%
# Both tables are now available on ``results_``. The first one has the
# same layout as ``per_wb_sdmos`` above.
typed_wb_sdmos = iterator.results_.sdmos
typed_wb_sdmos["rms"]

# %%
# In the second table we can look up each turn by its ``gs_group_id``, ``gs_id``,
# and ``turn_id``, even if it overlaps two WBs.
turns_by_wb = iterator.results_.turns
turns_by_wb[["start", "end", "direction"]]

# %%
# See the `tpcp TypedIterator example
# <https://tpcp.readthedocs.io/en/stable/auto_examples/recipies/_04_typed_iterator.html>`__
# for more ways to collect and combine results.
