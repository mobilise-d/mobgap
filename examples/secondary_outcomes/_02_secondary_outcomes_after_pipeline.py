"""
Secondary outcomes after the primary pipeline
=============================================

This example walks through computing secondary digital mobility outcomes (SDMOs) from a completed
primary pipeline run on the exact body-frame gait sequence (GS) signals produced by that pipeline.

The workflow produces three output tables with distinct shapes.

- ``per_wb_sdmos`` has one row per accepted walking bout (indexed by ``wb_id``) and a two-level
  ``(algorithm, parameter)`` column index.
- ``per_turn_sdmos`` has one row per raw detected turn (indexed by ``(gs_id, turn_id)``) with the
  same ``(algorithm, parameter)`` column layout, paired with a separate ``per_turn_metadata`` table
  that shares the ``(gs_id, turn_id)`` index.
- ``aggregated_sdmos`` is an optional WB-only summary table across duration groups with one row per
  recording (or one row per group across multiple recordings) and the same ``(algorithm, parameter)``
  column levels.

Read the :doc:`secondary mobility outcomes guide </guides/secondary_outcomes>` for research-preview
limitations and interpretation caveats. See
:ref:`sphx_glr_auto_examples_secondary_outcomes__01_secondary_outcome_calculators.py` for the inputs,
options, and outputs of each individual calculator on a single window.
"""

# %%
# Run the primary pipeline
# ------------------------
# Setting ``retain_intermediate_results=True`` keeps one preprocessed body-frame signal in memory for
# every detected gait sequence. That retention trades extra memory for exact reuse of the pipeline's
# prepared signals, because ``pipeline.iter_preprocessed_gs()`` yields those stored signals directly
# and never estimates or replays an orientation correction. Calling ``iter_preprocessed_gs()`` after a
# run with retention disabled raises a ``RuntimeError``.
#
# When ``per_gs_reorientation`` is enabled, use a gait sequence detector that supports sensor-frame
# inputs, such as ``GsdIluzAdaptiveGravity``. After the run, inspect the ``orientation`` and
# ``correction_applied`` columns in ``pipeline.gs_list_`` if unresolved sensor orientation matters for
# axis-dependent outcomes.
#
# Without arguments, ``pipeline.iter_preprocessed_gs()`` yields each complete detected gait sequence in
# GS order. Passing an ``intersections`` table slices each requested interval from its containing GS
# and preserves the table's identifiers and row order, which we use in both loops below.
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
# Each interval passed to ``iter_preprocessed_gs(intersections=...)`` must fit completely inside a
# single detected gait sequence. If any walking bout crosses a GS boundary, the helper raises a
# ``ValueError`` before yielding any windows and reports the offending interval together with the
# overlapping GS IDs. Coordinate the gait sequence detector's gap-merging rule with the maximum gap
# allowed during walking bout assembly so accepted bouts remain inside single sequences.
#
# Walking bouts and turns require two independent ``TypedIterator`` loops. Accepted bouts are indexed
# by ``wb_id`` and use the WB calculator suite, and turns are detected per gait sequence under
# ``(gs_id, turn_id)`` with their own turn calculator. Because a detected turn can cross a bout
# boundary or fall outside all accepted bouts, separate loops keep each outcome table aligned to its
# own observational unit.
#
# Interval bounds in ``wbs`` and in each yielded ``wb`` region are recording-relative integer sample
# positions using half-open ``[start, end)`` bounds (start inclusive, end exclusive). Slicing with
# ``wbs`` passes the complete walking bout signal from ``wb.start`` to ``wb.end``, keeping any turns
# and gaps between strides intact. For stride-based measures, ``pipeline.per_stride_parameters_``
# supplies the retained stride rows for each ``wb_id``.
#
# Clone each calculator prototype before calling ``calculate``. Each calculator returns a ``Series`` of
# scalar parameters in ``signal_based_parameters_`` for that region, and concatenating those ``Series``
# under the calculator keys produces the two-level ``(algorithm, parameter)`` columns in
# ``per_wb_sdmos``.
from mobgap.secondary_outcomes import (
    DEFAULT_WB_SDMO_CALCULATORS,
    TurnKinematics,
)


@dataclass
class OutcomeResult:
    parameters: pd.Series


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
# Individual turn outcomes
# ------------------------
# The second ``TypedIterator`` loop processes ``pipeline.raw_turn_list_``, which contains every raw
# turn detected inside the detected gait sequences, including turns that cross a bout boundary or fall
# outside all accepted walking bouts. Turns outside detected gait sequences are never searched for.
#
# Turn intervals also use recording-relative half-open ``[start, end)`` bounds, so
# ``iter_preprocessed_gs(intersections=turns)`` slices each turn's body-frame window from its parent
# GS. Keep the original ``(gs_id, turn_id)`` identity from ``raw_turn_list_`` without inferring WB
# membership from ``gs_id``. Each cloned ``TurnKinematics`` calculator receives one prepared turn
# window and returns a parameter ``Series``, which assembles into ``per_turn_sdmos`` with
# ``(algorithm, parameter)`` columns indexed by ``(gs_id, turn_id)``.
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
# Keep turn metadata such as bounds, duration, and turn angle in a separate table aligned to
# ``per_turn_sdmos`` by the ``(gs_id, turn_id)`` index.
per_turn_metadata = turns
per_turn_metadata

# %%
# Aggregate secondary outcomes across WBs
# ---------------------------------------
# Statistical aggregation is an explicit, optional step separate from building the per-region tables.
# ``GenericAggregator`` summarizes WB-only outcomes, leaving ``per_turn_sdmos`` and
# ``per_turn_metadata`` separate. Pass only the outcome columns together with ``duration_s`` (and any
# grouping columns for multi-recording tables). Primary-DMO validity thresholds are not applied
# automatically to secondary outcomes.
#
# Each contributing WB carries equal weight in every metric, and missing values are excluded separately
# per metric. By default, ``GenericAggregator`` computes the median, sample standard deviation
# (``ddof=1``), and 10th and 90th percentiles across all WBs and the default duration groups, naming
# each output column by duration group, source parameter, and statistic. Duration filters use an
# exclusive lower bound and an inclusive upper bound. A median or percentile requires at least one
# contributing value, and sample SD requires at least two.
#
# Keep bout durations alongside smoothness outcomes such as log dimensionless jerk (LDLJ). Repeating
# the same movement over a longer bout makes LDLJ more negative, so comparing smoothness across
# recordings depends on reporting bout durations or comparing matching duration groups.
#
# For multi-recording datasets, configure ``groupby`` on ``GenericAggregator`` and pass
# ``expected_groups`` to ``aggregate`` from independent recording or wear-time metadata. Doing so
# keeps eligible groups with zero detected bouts in the result alongside observed groups.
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
