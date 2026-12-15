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

If you just want the default set of WB parameters, copy the code blocks from
**Selecting the final walking bouts** through **Calculating outcomes for each
walking bout** into your results generation script, right after
``pipeline.safe_run(...)``. You can stop once you have ``per_wb_sdmos``.
For details on individual measures, see the
:ref:`previous example <sphx_glr_auto_examples_secondary_outcomes__01_secondary_outcome_calculators.py>`.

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
for wb, signal in pipeline.iter_preprocessed_gs(intersections=wbs):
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
# As a starting point, we provide :class:`~mobgap.aggregation.GenericAggregator`.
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
from mobgap.aggregation import GenericAggregator

wb_sdmos = per_wb_parameters[["duration_s", *sdmos.columns]]
aggregated_sdmos = GenericAggregator().aggregate(wb_sdmos).aggregated_data_
aggregated_sdmos.filter(like="__rms_acc_is__").T

# %%
# The first part of each name tells us which WBs contributed to the summary.
# For example, ``all__rms_acc_is__mean`` includes all WBs, while
# ``wb_30__rms_acc_is__mean`` only includes WBs longer than 30 seconds.
# If a group contains a single WB, we can calculate its mean, but the sample
# standard deviation is undefined.
#
# For grouped analyses, pass ``groupby`` and ``expected_groups`` to the aggregator
# so recordings with no detected bouts can still be represented. The validity
# thresholds for primary outcomes are not applied automatically.

# %%
# Of course, you can aggregate the DataFrame any way you like. If you only
# want to tweak the defaults, you can extend the predefined parameters.
#
# For example, let's count how many WBs contributed a value to each summary.
# We use pandas' ``count`` as it skips missing values. While we're at it,
# let's also calculate all summaries for WBs longer than two minutes.
import numpy as np

defaults = GenericAggregator.PredefinedParameters.single_recording
custom_aggregator = GenericAggregator(
    metrics={**defaults["metrics"], "n_not_nan": "count"},
    duration_filters={**defaults["duration_filters"], "wb_120": (120, np.inf)},
)
custom_sdmos = custom_aggregator.aggregate(wb_sdmos).aggregated_data_
custom_sdmos.filter(like="__rms_acc_is__n_not_nan").T

# %%
# To count each WB once, use ``wb_0_10``, ``wb_10_30``, ``wb_30_60`` and
# ``wb_60``. Their counts add up to the count for ``all``. A WB of exactly
# 10, 30 or 60 seconds belongs to the shorter of the two neighboring groups.
#
# A count of zero means that no WB contributed a valid value. Either no WB
# fell into this duration group or the measure was missing for every WB in
# the group. In both cases the mean and the other default summaries are missing.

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
turn_rows = []
for turn, signal in pipeline.iter_preprocessed_gs(intersections=turns):
    calculated_turn = TurnKinematics(zero_mean_normalisation=False).calculate(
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
    pipeline.iter_preprocessed_gs(intersections=wbs)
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
# In the second table we can look up each turn by its original ``gs_id``
# and ``turn_id``, even if it overlaps two WBs.
turns_by_wb = iterator.results_.turns
turns_by_wb[["start", "end", "direction"]]

# %%
# See the `tpcp TypedIterator example
# <https://tpcp.readthedocs.io/en/stable/auto_examples/recipies/_04_typed_iterator.html>`__
# for more ways to collect and combine results.
