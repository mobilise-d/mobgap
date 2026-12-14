"""
Secondary outcomes after the primary pipeline
=============================================

Calculate secondary outcomes on the same body-frame signals used by the primary pipeline. Two independent loops
process accepted walking bouts (WBs) and all detected turns. Finally, summarize the WB outcomes across the recording.
For the inputs and options of individual calculators, see
:ref:`sphx_glr_auto_examples_secondary_outcomes__01_secondary_outcome_calculators.py`.
"""

# %%
# Run the primary pipeline
# ------------------------
# Retaining intermediate results keeps one body-frame signal per detected GS in memory. Calling
# ``pipeline.iter_preprocessed_gs()`` yields the complete signals in GS order. If retention is disabled,
# the helper raises an error. It never estimates or replays an orientation correction.
# Gait detection must support sensor-frame inputs when per-GS reorientation is enabled.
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
# Each requested interval must fit entirely inside one detected GS. The iterator raises an error before
# yielding any windows if a WB crosses a GS boundary. Coordinate gait sequence merging with the maximum
# gap allowed by walking bout assembly. Retain the full WB signal, including turns and gaps between strides.
# Inspect the correction metadata in the GS table if unresolved orientation matters for your analysis.
#
# The helper preserves the identifiers and order of the intersections table. Window bounds remain relative
# to the recording. Each calculator returns a Series for one WB. Concatenating the Series gives two column
# levels, one for the algorithm name and one for the parameter. Clone each prototype before use.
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
    # This shift is essential. All calculators that use strides expect sample positions relative to the WB start.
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
# Every detected turn is processed, including turns outside accepted WBs. Its full identity remains
# ``(gs_id, turn_id)``; we do not infer WB membership from the GS identifier.
# TurnKinematics receives exactly one prepared turn window and returns its parameter Series. Keep metadata in its own
# table, aligned to the parameter matrix by the original turn index.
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
per_turn_metadata = turns
per_turn_metadata

# %%
# Aggregate secondary outcomes across WBs
# ---------------------------------------
# Iterator assembly and statistical aggregation are separate operations. Supply only outcome columns and required
# duration/grouping metadata to GenericAggregator. Each WB has equal weight.
# Primary-DMO validity thresholds are not automatically applied to secondary outcomes. Turn rows remain separate.
# The defaults calculate median, sample standard deviation, and 10th/90th percentiles for all WBs and the configured
# duration groups. Each output column identifies its duration group, source parameter and statistic.
# The lower duration bound is exclusive and the upper bound inclusive. A median or percentile needs one
# contributing value and sample SD needs two. Keep WB durations when comparing smoothness.
#
# For multiple recordings, pass ``groupby`` to the aggregator and supply ``expected_groups`` to
# ``aggregate`` from independent recording or wear-time metadata. This retains eligible groups with
# zero detected bouts alongside observed groups.
from mobgap.aggregation import GenericAggregator

# Aggregate each algorithm's parameter table with the existing flat-column aggregator, then retain the algorithm
# keys as the outer column level. No parameter names are flattened or merged across algorithms.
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
