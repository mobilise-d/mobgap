"""
Secondary outcomes after the primary pipeline
=============================================

We have one lab recording. How much does vertical acceleration vary during a typical
walking bout (WB)? And how fast does the participant turn?

We'll run the primary pipeline once and reuse the signals it prepares for each gait
sequence (GS). We'll end up with two tables, one row per WB in the first and one row
per turn in the second. We'll then use the first table to calculate the median
vertical acceleration RMS across the recording.

If you already have a signal and the corresponding stride or turn boundaries, the
:ref:`calculator example <sphx_glr_auto_examples_secondary_outcomes__01_secondary_outcome_calculators.py>`
shows how to work with a single window.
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
# Without arguments, this gives us one complete GS at a time. If you ran the pipeline
# with retention disabled, the iterator raises a ``RuntimeError``. You'll need to rerun
# the pipeline with retention enabled.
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
# Passing ``intersections=wbs`` gives us one slice per WB in the order of the rows in
# ``wbs``. Each slice includes everything between the start and end of the bout,
# including turns and gaps between strides.
#
# The first bout starts at sample 398 in the recording. In ``prepared``, that same
# sample is at position zero. We'll shift the stride boundaries by the same amount
# on a copy so we can still use the original table with the full recording.
#
# Each calculator returns a Series. We clone the calculators for each bout and
# keep their names as the outer column level so we can find their results again.
# To try just one calculator, keep only its entry in ``wb_calculators``.
#
# Every WB must fit inside a single GS. Otherwise we get a ``ValueError`` before
# the first slice is returned. If a bout bridges two sequences, check how
# ``max_gap_s`` in the GS detector compares with ``max_break_s`` in the WB assembly.
wbs = pipeline.per_wb_parameters_
wb_calculators = dict(DEFAULT_WB_SDMO_CALCULATORS)
wb_iterator = TypedIterator(OutcomeResult)
for (wb, prepared), result in wb_iterator.iterate(
    pipeline.iter_preprocessed_gs(intersections=wbs)
):
    strides = pipeline.per_stride_parameters_.loc[wb.id].copy()
    # Essential here. All calculators that use strides expect [start, end) relative
    # to the WB. The pipeline reports both positions relative to the recording.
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
# We have four rows, one for each WB.
# For example, ``per_wb_sdmos["rms"]`` gives us all the parameters calculated by ``RootMeanSquare``.
# Look at ``per_wb_sdmos["rms", "rms_acc_is"]``. The four values are about 1.87, 2.05,
# 1.12 and 2.65 m/s². We'll come back to these when we summarize the recording.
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

per_turn_sdmos = pd.DataFrame(
    turn_iterator.results_.parameters, index=turns.index
)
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
# Why do we need to add ``duration_s`` if each WB gets the same weight? The aggregator
# also calculates the median for subsets of bouts, for example those longer than
# 30 seconds. Duration determines which bouts qualify for each subset.
# The primary pipeline's validity thresholds do not apply automatically to these measures.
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
# Sorting the four values from above leaves 1.87 and 2.05 in the middle.
# Their average, about 1.96 m/s², is the median we find in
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
