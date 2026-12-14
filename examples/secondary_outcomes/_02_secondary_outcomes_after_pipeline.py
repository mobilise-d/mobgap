"""
Secondary outcomes after the primary pipeline
=============================================

In the previous example, we calculated secondary digital mobility outcomes (SDMOs) for a single
walking bout (WB). But how do we get from a recording to a table with all our secondary outcomes?

Here, we use the walking bouts and turns detected by the primary pipeline. This also allows us to
reuse the signals the pipeline has already prepared for each gait sequence (GS).

If you want to see what each individual calculator expects and outputs on a single signal window
first, check out the
:ref:`calculator example <sphx_glr_auto_examples_secondary_outcomes__01_secondary_outcome_calculators.py>`.
For more on how to interpret these measures and why we consider them a research preview, see the
:doc:`secondary mobility outcomes guide </guides/secondary_outcomes>`.
"""

# %%
# Run the primary pipeline
# ------------------------
# We start by running :class:`~mobgap.pipeline.MobilisedPipelineHealthy` on a single lab trial
# (see the
# :ref:`preconfigured pipelines example <sphx_glr_auto_examples_pipeline__03_preconfigured_mobilised_pipelines.py>`
# for general pipeline usage).
#
# We want to use the same data that the pipeline used to detect initial contacts. For this, we
# set ``retain_intermediate_results=True``. This costs some extra memory, as we retain
# the prepared signal for each GS. We can then access these signals using
# :meth:`~mobgap.pipeline.MobilisedPipelineHealthy.iter_preprocessed_gs`.
#
# In this example we also reorient the sensor data for each GS (see the
# :ref:`reorientation example <reorientation_method_dm>`). As we have to detect the GSs before
# we can reorient them, we use :class:`~mobgap.gait_sequences.GsdIluzAdaptiveGravity`, which
# works directly on the sensor-frame data.
#
# .. note:: If unresolved sensor orientation matters for axis-dependent outcomes, inspect the
#           ``orientation`` and ``correction_applied`` columns in ``pipeline.gs_list_`` after the
#           run.
from dataclasses import dataclass

import pandas as pd
from tpcp.misc import TypedIterator

from mobgap.data import LabExampleDataset
from mobgap.gait_sequences import GsdIluzAdaptiveGravity
from mobgap.pipeline import MobilisedPipelineHealthy
from mobgap.re_orientation import ReorientationMethodDM

short_trial = LabExampleDataset(reference_system="INDIP").get_subset(
    cohort="HA", participant_id="001", test="Test11", trial="Trial1"
)
pipeline = MobilisedPipelineHealthy(
    gait_sequence_detection=GsdIluzAdaptiveGravity(),
    per_gs_reorientation=ReorientationMethodDM(),
    retain_intermediate_results=True,
).safe_run(short_trial)

sampling_rate_hz = pipeline.datapoint.sampling_rate_hz

# %%
# Walking-bout outcomes
# ---------------------
# Let's start with the walking bouts. We could calculate the turn parameters in the same loop.
# However, what would happen to a turn that starts just before a WB? We would miss at least
# part of it. So we will come back to the turns in a separate loop.
#
# To collect the results, we use :class:`~tpcp.misc.TypedIterator` (following the
# same pattern as in the :ref:`Gait Sequence Iterator example <gs_iterator_example>`). We start by
# defining a small dataclass for the result of each iteration.
from mobgap.secondary_outcomes import (
    DEFAULT_WB_SDMO_CALCULATORS,
    TurnKinematics,
)


@dataclass
class OutcomeResult:
    parameters: pd.Series


# %%
# Next, we iterate over the accepted walking bouts in ``pipeline.per_wb_parameters_``. Passing
# ``intersections=wbs`` to :meth:`~mobgap.pipeline.MobilisedPipelineHealthy.iter_preprocessed_gs`
# slices each complete bout window (keeping any turns and inter-stride gaps intact) from its
# containing GS. For each bout, we clone the prototypes in
# :data:`~mobgap.secondary_outcomes.DEFAULT_WB_SDMO_CALCULATORS` and pass both the bout signal and
# its retained strides from ``pipeline.per_stride_parameters_``.
#
# .. note:: Both ``wbs`` and ``pipeline.per_stride_parameters_`` use recording-relative half-open
#           ``[start, end)`` sample bounds, while stride-consuming calculators expect sample
#           positions relative to the start of the sliced WB window. That is why we subtract
#           ``wb.start`` from each bout's stride bounds before calling ``calculate``.
#
# If a WB spans multiple GSs, the iterator raises a ``ValueError``. In this case, check how
# ``max_gap_s`` in the GS detector compares with ``max_break_s`` in the WB assembly.
wbs = pipeline.per_wb_parameters_
wb_calculators = dict(DEFAULT_WB_SDMO_CALCULATORS)
wb_iterator = TypedIterator(OutcomeResult)
for (wb, prepared), result in wb_iterator.iterate(
    pipeline.iter_preprocessed_gs(intersections=wbs)
):
    strides = pipeline.per_stride_parameters_.loc[wb.id].copy()
    # ESSENTIAL. Stride bounds in per_stride_parameters_ are recording-relative, and all
    # stride-consuming calculators expect sample positions relative to the WB start.
    strides.loc[:, ["start", "end"]] -= wb.start
    result.parameters = pd.concat(
        {
            name: calculator.clone()
            .calculate(
                prepared,
                sampling_rate_hz=sampling_rate_hz,
                stride_list=strides,
            )
            .signal_based_parameters_
            for name, calculator in wb_calculators.items()
        },
        names=["algorithm", "parameter"],
    )

per_wb_sdmos = pd.DataFrame(wb_iterator.results_.parameters, index=wbs.index)
per_wb_sdmos

# %%
# We now have one row per WB. The first column level contains the names we gave the calculators.
# For example, ``per_wb_sdmos["rms"]`` gives us all the parameters calculated by ``RootMeanSquare``.
# To select just the vertical acceleration RMS, we can use ``per_wb_sdmos["rms", "rms_acc_is"]``.
#
# Individual turn outcomes
# ------------------------
# Let's come back to the turns. The pipeline detects them within each GS, before assembling the
# walking bouts. By iterating over ``pipeline.raw_turn_list_`` we get the entire signal for
# each detected turn, even if only part of it falls inside an accepted WB.
#
# We can reuse our ``OutcomeResult`` from above. This time, we only need the turn signal and
# the sampling rate to calculate the parameters with :class:`~mobgap.secondary_outcomes.TurnKinematics`.
turns = pipeline.raw_turn_list_
turn_calculators = {"turn": TurnKinematics()}
turn_iterator = TypedIterator(OutcomeResult)
for (turn, prepared), result in turn_iterator.iterate(
    pipeline.iter_preprocessed_gs(intersections=turns)
):
    result.parameters = pd.concat(
        {
            name: calculator.clone()
            .calculate(prepared, sampling_rate_hz=sampling_rate_hz)
            .signal_based_parameters_
            for name, calculator in turn_calculators.items()
        },
        names=["algorithm", "parameter"],
    )

per_turn_sdmos = pd.DataFrame(turn_iterator.results_.parameters, index=turns.index)
per_turn_sdmos

# %%
# Notice that the index now consists of ``gs_id`` and ``turn_id``. We can use it to look up
# the start, end and direction of each turn in the original turn list.
per_turn_metadata = turns
per_turn_metadata

# %%
# If you compare the start of the first turn with the start of the second WB in ``wbs``,
# you can see why we used two loops. In this trial, the turn starts at sample 3934, but the
# WB only starts at sample 3975. Slicing the turn from the WB would have cut off 41 samples.
#
# Aggregate secondary outcomes across WBs
# ---------------------------------------
# So far, we have one set of results per WB and one per turn. What if we want a single value
# for the entire recording, e.g. the median vertical acceleration RMS across all WBs?
#
# We can use :class:`~mobgap.aggregation.GenericAggregator` for this. Each WB contributes
# equally to the median. We keep the turn results separate.
#
# We join ``duration_s`` from ``wbs`` onto each algorithm block so the aggregator can compute its
# default summary statistics across duration groups. Note that primary-DMO validity thresholds are
# not applied automatically to secondary outcomes. See
# :class:`~mobgap.aggregation.GenericAggregator` for the exact weighting, duration-bin, and
# missing-value rules, and the
# :ref:`Mobilised Aggregator example <mobilised_aggregator_example>` for the general aggregation
# conventions in mobgap.
from mobgap.aggregation import GenericAggregator

# GenericAggregator expects flat outcome columns, so aggregate each algorithm block individually
# and keep the algorithm names as the outer column level.
if per_wb_sdmos.empty:
    aggregated_sdmos = pd.DataFrame()
else:
    aggregated_sdmos = pd.concat(
        {
            name: GenericAggregator()
            .aggregate(per_wb_sdmos[name].join(wbs[["duration_s"]]))
            .aggregated_data_
            for name in per_wb_sdmos.columns.get_level_values(
                "algorithm"
            ).unique()
        },
        axis=1,
        names=["algorithm", "parameter"],
    )
aggregated_sdmos

# %%
# We can now find the median we were looking for in
# ``aggregated_sdmos["rms", "all__rms_acc_is__median"]``. The other columns follow the
# ``<duration_group>__<parameter>__<statistic>`` naming scheme under its outer ``algorithm`` level.
# Notice that the longer duration groups (such as ``wb_30`` and ``wb_60``) are ``NaN`` here simply
# because this short lab trial contains no walking bouts longer than 30 seconds.
#
# For multi-recording datasets, configure ``groupby`` on
# :class:`~mobgap.aggregation.GenericAggregator` and pass ``expected_groups`` from independent
# recording or wear-time metadata so eligible groups with zero detected bouts remain in the output.
#
# .. note:: Keep bout durations alongside smoothness outcomes such as log dimensionless jerk (LDLJ),
#           since repeating the same movement over a longer bout makes LDLJ more negative. See the
#           :doc:`secondary mobility outcomes guide </guides/secondary_outcomes>` for this and other
#           interpretation caveats before comparing recordings or groups.
