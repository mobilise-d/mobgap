"""
.. _mobilised_pipeline_step_by_step:

The Mobilise-D pipeline: Step-by-Step Breakdown
===============================================

This example shows how to build a full gait analysis pipeline using the mobgap package.
Note, that we provide pre-built pipelines for common use-cases.
Checkout the examples for those, if you want to understand how to use them.

This example is meant to provide a better understanding of the individual steps and should serve as a blueprint to
build completely custom pipelines.
We are following the pipeline explained in [1]_ (Fig. 7) step by step.

For more information about the individual steps, please refer to the respective examples for the algorithms.

.. [1] Kirk, C., Küderle, A., Micó-Amigo, M.E. et al. Mobilise-D insights to estimate real-world walking speed in
       multiple conditions with a wearable device. Sci Rep 14, 1754 (2024).
       https://doi.org/10.1038/s41598-024-51766-5

"""

# %%
# Load example data
# -----------------
# We load example data from the lab dataset, and we will use a single long trial from an "MS" participant for
# this example.
#
import pandas as pd
from mobgap.data import LabExampleDataset

lab_example_data = LabExampleDataset(reference_system="INDIP")
long_trial = lab_example_data.get_subset(
    cohort="MS", participant_id="001", test="Test11", trial="Trial1"
)
sampling_rate_hz = long_trial.sampling_rate_hz
participant_metadata = long_trial.participant_metadata

# %%
# Step 1: Detect gait sequences
# -----------------------------
# ``LabExampleDataset`` already returns body-frame ``data_ss`` because the
# sensor mounting is verified, so we can use ``GsdIluz`` directly. Set
# ``use_reorientation=True`` to try the optional correction below. In that case
# we use the raw sensor-frame data from ``long_trial.data["LowerBack"]`` and a
# detector that accepts sensor-frame input. Here we know the sensor's z axis
# lies along the anterior-posterior axis, but allow either direction.
from mobgap.gait_sequences import GsdIluz, GsdIluzAdaptiveGravity
from mobgap.re_orientation import ReorientationMethodDM

use_reorientation = False
if use_reorientation:
    imu_data = long_trial.data["LowerBack"]
    gsd = GsdIluzAdaptiveGravity(
        expected_pa_axis="z", pa_peak_aggregation="max"
    )
    reorientation = ReorientationMethodDM(correction_mode="full")
else:
    imu_data = long_trial.data_ss
    gsd = GsdIluz()
    reorientation = None

gsd.detect(imu_data, sampling_rate_hz=sampling_rate_hz, **participant_metadata)
gait_sequences = gsd.gs_list_
gait_sequences

# %%
# Group nearby sequences for preprocessing
# ----------------------------------------
# We assume the mounting stays fixed across gaps of up to 10 seconds.
# Merge the intervals to get the signal windows for preprocessing, then
# look up the group of each original detection. A group includes the samples
# in the gaps, so a walking bout can span two sequences in the same signal.
from mobgap.utils.conversions import as_samples
from mobgap.utils.intervals import map_intervals_to_regions, merge_intervals

gs_group_max_gap_s = 10
group_bounds = merge_intervals(
    gait_sequences[["start", "end"]].to_numpy(),
    gap_size=as_samples(gs_group_max_gap_s, sampling_rate_hz),
)
gs_groups = pd.DataFrame(group_bounds, columns=["start", "end"]).rename_axis(
    "gs_group_id"
)
group_ids = map_intervals_to_regions(gait_sequences, gs_groups)
members = gait_sequences.assign(gs_group_id=group_ids).groupby("gs_group_id")
gs_groups

# %%
# First step within a group: optional reorientation
# -------------------------------------------------
# Estimate one correction on the entire group and apply it before slicing
# individual sequences. Walking bout assembly allows breaks of up to
# 3 seconds by default, so a bout can span several gait sequences. Since
# the grouping threshold is longer (10 seconds), the whole bout normally
# falls within one group. We can then extract a single continuous signal
# with consistent body axes for secondary outcomes.
# See :ref:`Reorientation Method DM <reorientation_method_dm>` for guidance
# on when to enable correction and how to choose the mode. Note that this
# correction only applies within gait sequence groups: if you combine the
# pipeline with wear-time detection on sensor-frame data (``use_reorientation=True``),
# use an orientation-invariant detector such as the default
# :class:`~mobgap.weartime.xgboost.WtdMegaritisXGBoost` (``sustain_weartime``)
# or :class:`~mobgap.weartime.AssumeAlwaysWornWearTimeDetector`; body-frame-only
# wear-time detectors cannot handle misoriented data and are not compatible
# with automatic reorientation active in the pipeline.
first_group = gs_groups.iloc[0]
group_data = imu_data.iloc[first_group.start : first_group.end]
if reorientation is not None:
    group_data = (
        reorientation.reset()
        .detect_correct(group_data, sampling_rate_hz=sampling_rate_hz)
        .corrected_data_
    )

# %%
# For the next steps we use only the first original sequence. Its bounds
# are recording-relative, so subtract the group's start before slicing.
first_gait_sequence = gait_sequences.iloc[0]
first_gait_sequence_data = group_data.iloc[
    first_gait_sequence.start - first_group.start : first_gait_sequence.end
    - first_group.start
]
first_gait_sequence_data.head()

# %%
# Step 2: Initial Contact Detection
# ---------------------------------

from mobgap.initial_contacts import IcdShinImproved

icd = IcdShinImproved()
icd.detect(first_gait_sequence_data, sampling_rate_hz=sampling_rate_hz)
ic_list = icd.ic_list_
ic_list

# %%
# Step 2.5: Laterality Detection
# ------------------------------
# For each IC we want to detect the laterality.
from mobgap.laterality import LrcUllrich

lrc = LrcUllrich()
lrc.predict(
    first_gait_sequence_data, ic_list, sampling_rate_hz=sampling_rate_hz
)
ic_list = lrc.ic_lr_list_

# %%
# Gait Sequence Refinement
# ------------------------
# After detecting the ICs within the gait sequence, we can refine the gait sequence using the ICs.
# Basically, we restrict the area of the gait sequence to the area between the first and the last IC.
# This should ensure that the subsequent steps are only getting data that contains detectable gait.
from mobgap.initial_contacts import refine_gs

refined_gait_sequence, refined_ic_list = refine_gs(ic_list)
refined_gait_sequence_data = first_gait_sequence_data.iloc[
    refined_gait_sequence.iloc[0].start : refined_gait_sequence.iloc[0].end
]


# %%
# Step 3: Cadence Calculation
# ---------------------------
from mobgap.cadence import CadFromIc

cad = CadFromIc()
cad.calculate(
    refined_gait_sequence_data,
    initial_contacts=refined_ic_list,
    sampling_rate_hz=sampling_rate_hz,
)

cad_per_sec = cad.cadence_per_sec_
cad_per_sec

# %%
# Step 4: Stride Length Calculation
# ---------------------------------
from mobgap.stride_length import SlZijlstra

sl = SlZijlstra()
sl.calculate(
    refined_gait_sequence_data,
    initial_contacts=refined_ic_list,
    sampling_rate_hz=sampling_rate_hz,
    **participant_metadata,
)

sl_per_sec = sl.stride_length_per_sec_
sl_per_sec

# %%
# Step 5: Walking Speed Calculation
# ---------------------------------
# Finally, we can calculate the walking speed.
# This could be done by another sophisticated algorithm that uses the raw data to estimate the walking speed.
# However, in the Mobilise-D pipeline we opted to base the walking speed calculation on the cadence and stride length
# to avoid adding a walking speed that would not be coherent with the other results.
#
# To allow to modify this in the future and to allow for different walking speed calculation algorithms, we still
# encapsulate the walking speed calculation in a separate class that takes all the previous results as input.
from mobgap.walking_speed import WsNaive

ws = WsNaive()
ws.calculate(
    refined_gait_sequence_data,
    initial_contacts=refined_ic_list,
    cadence_per_sec=cad_per_sec,
    stride_length_per_sec=sl_per_sec,
    sampling_rate_hz=sampling_rate_hz,
    **participant_metadata,
)
ws_per_sec = ws.walking_speed_per_sec_
ws_per_sec

# %%
# .. _mobilised_turn_validation:
#
# Step 6: Turn Detection
# ----------------------
# Independent of all other parameters, we detect turns in the gait sequence.
# We use these detections to count fully contained turns (``n_turns``) and turns with any positive overlap
# (``n_overlapping_turns``), and to calculate the percentage of each bout spent turning (``turning_percentage``).
# We detect turns on the original gait sequence. Trimming it to the first and last initial contacts before
# detection can change which turns are detected near the edges. Walking-bout assembly later counts the turns
# and clips their intervals to each final bout when calculating time spent turning.
#
# .. warning:: The turning algorithm is not evaluated. If you are planning to use detailed turning information, you
#              should perform your own evaluation for your specific use-case.
from mobgap.turning import TdElGohary

turn = TdElGohary()
turn.detect(first_gait_sequence_data, sampling_rate_hz=sampling_rate_hz)
turn_list = turn.turn_list_
turn_list

# %%
# After going through the steps for a single gait sequence,
# we would then put all the data together to calculate the final results per WB.
# But let's first put all the processing into an easy-to-read loop.
#
# Actual Pipeline
# ---------------
# To run the full example from here, start with a single recording
# (``long_trial``) and set ``use_reorientation`` to ``True`` or ``False``.
import pandas as pd

from mobgap.cadence import CadFromIc
from mobgap.gait_sequences import GsdIluz, GsdIluzAdaptiveGravity
from mobgap.initial_contacts import IcdShinImproved, refine_gs
from mobgap.laterality import LrcUllrich
from mobgap.re_orientation import ReorientationMethodDM
from mobgap.stride_length import SlZijlstra
from mobgap.turning import TdElGohary
from mobgap.utils.conversions import as_samples
from mobgap.utils.intervals import map_intervals_to_regions, merge_intervals
from mobgap.walking_speed import WsNaive

sampling_rate_hz = long_trial.sampling_rate_hz
participant_metadata = long_trial.participant_metadata
if use_reorientation:
    imu_data = long_trial.data["LowerBack"]
    gsd = GsdIluzAdaptiveGravity(
        expected_pa_axis="z", pa_peak_aggregation="max"
    )
    reorientation = ReorientationMethodDM(correction_mode="full")
else:
    imu_data = long_trial.data_ss
    gsd = GsdIluz()
    reorientation = None

icd = IcdShinImproved()
lrc = LrcUllrich()
cad = CadFromIc()
sl = SlZijlstra()
speed = WsNaive()
turn = TdElGohary()

# %%
# Detect gait sequences and group them for preprocessing.
gsd.detect(imu_data, sampling_rate_hz=sampling_rate_hz, **participant_metadata)
gait_sequences = gsd.gs_list_
gs_group_max_gap_s = 10
group_bounds = merge_intervals(
    gait_sequences[["start", "end"]].to_numpy(),
    gap_size=as_samples(gs_group_max_gap_s, sampling_rate_hz),
)
gs_groups = pd.DataFrame(group_bounds, columns=["start", "end"]).rename_axis(
    "gs_group_id"
)
group_ids = map_intervals_to_regions(gait_sequences, gs_groups)
members = gait_sequences.assign(gs_group_id=group_ids).groupby("gs_group_id")

# %%
# The outer loop prepares each group once.
# The inner loop takes the original sequence boundaries
# relative to the group and slices the prepared signal. The
# :ref:`Gait Sequence Iterator <gs_iterator_example>` adds the offsets back
# when it combines the results.
from mobgap.pipeline import GsIterator

gs_iterator = GsIterator()

for (group, group_data), _ in gs_iterator.iterate(imu_data, gs_groups):
    prepared = group_data
    if reorientation is not None:
        prepared = (
            reorientation.reset()
            .detect_correct(group_data, sampling_rate_hz=sampling_rate_hz)
            .corrected_data_
        )

    sequences = members.get_group(group.id).copy()
    sequences[["start", "end"]] -= group.start
    for (_, gs_data), r in gs_iterator.iterate_subregions(
        sequences, data=prepared
    ):
        icd = icd.reset().detect(
            gs_data, sampling_rate_hz=sampling_rate_hz, **participant_metadata
        )
        lrc = lrc.reset().predict(
            gs_data, icd.ic_list_, sampling_rate_hz=sampling_rate_hz
        )
        r.ic_list = lrc.ic_lr_list_
        turn = turn.reset().detect(gs_data, sampling_rate_hz=sampling_rate_hz)
        r.turn_list = turn.turn_list_

        # Keep contacts and turns even if there is no complete step.
        if len(r.ic_list) < 2:
            continue
        refined_gs, refined_ic_list = refine_gs(r.ic_list)

        with gs_iterator.subregion(refined_gs) as ((_, refined_gs_data), rr):
            cad = cad.reset().calculate(
                refined_gs_data,
                initial_contacts=refined_ic_list,
                sampling_rate_hz=sampling_rate_hz,
                **participant_metadata,
            )
            rr.cadence_per_sec = cad.cadence_per_sec_
            sl = sl.reset().calculate(
                refined_gs_data,
                initial_contacts=refined_ic_list,
                sampling_rate_hz=sampling_rate_hz,
                **participant_metadata,
            )
            rr.stride_length_per_sec = sl.stride_length_per_sec_
            speed = speed.reset().calculate(
                refined_gs_data,
                initial_contacts=refined_ic_list,
                cadence_per_sec=cad.cadence_per_sec_,
                stride_length_per_sec=sl.stride_length_per_sec_,
                sampling_rate_hz=sampling_rate_hz,
                **participant_metadata,
            )
            rr.walking_speed_per_sec = speed.walking_speed_per_sec_

# %%
# Now we can access all accumulated and offset-corrected results from the iterator.
results = gs_iterator.results_

results.ic_list

# %%
# We combine all per-sec results into one.
#
# Keep the group, gait sequence and refined sequence IDs alongside the
# recording-relative sample positions.
from mobgap.utils.per_second import combine_sec_parameters

combined_results = combine_sec_parameters(
    results.cadence_per_sec,
    results.stride_length_per_sec,
    results.walking_speed_per_sec,
)
combined_results

# %%
# Using the combined results, we want to define walking bouts.
# As walking bouts in the context of Mobilise-D are defined based on strides, we need to turn the ICs into strides and
# map the per-second values onto each half-open stride interval.
# We also calculate the stride duration here.
from mobgap.laterality import strides_list_from_ic_lr_list

stride_list = (
    results.ic_list.groupby(["gs_id", "gs_group_id"], group_keys=False)
    .apply(strides_list_from_ic_lr_list)
    .assign(
        stride_duration_s=lambda df_: (df_.end - df_.start) / sampling_rate_hz
    )
)
stride_list

# %%
# This initial stride list is completely unfiltered, and might contain very long strides, in areas where initial
# contacts were not detected, or the participant was not walking for a short moment.
# The stride list will be filtered later as part of the WB assembly.
#
# For now, we treat each per-second cadence, stride-length, and walking-speed value as constant over its
# half-open sample interval ``[sec_start_samples, sec_end_samples)`` and compute the overlap-weighted mean across each
# stride interval (separate from the linear gap-filling performed internally when estimating per-second values).
# Any positive overlap with a missing (NaN) second marks that metric as NaN for the stride.
from mobgap.utils.df_operations import create_multi_groupby
from mobgap.utils.interpolation import naive_sec_paras_to_regions

stride_list_with_approx_paras = create_multi_groupby(
    stride_list,
    combined_results,
    ["gs_id", "gs_group_id"],
    group_keys=False,
).apply(naive_sec_paras_to_regions)

stride_list_with_approx_paras
# %%
# Now the final strides are regrouped into walking bouts.
# Keep the pair of IDs in ``original_gs_id`` so each stride can be traced
# back to one row of ``pipeline.gs_list_``. Detector GS IDs are unique
# within the recording, so we can reuse them to build the stride IDs.
from mobgap.wba import StrideSelection, WbAssembly

stride_index = stride_list_with_approx_paras.index
stride_list_with_approx_paras.insert(
    0, "original_gs_id", stride_index.droplevel("s_id").to_flat_index()
)
stride_list_with_approx_paras.index = pd.Index(
    [f"{gs_id}_{s_id}" for _, gs_id, s_id in stride_index], name="s_id"
)

# %%
# Then we apply the stride selection (note that we have additional rules in case the stride length is available) and
# then group the remaining strides into walking bouts.
ss = StrideSelection().filter(
    stride_list_with_approx_paras, sampling_rate_hz=sampling_rate_hz
)
wba = WbAssembly().assemble(
    ss.filtered_stride_list_,
    raw_initial_contacts=results.ic_list,
    raw_turn_list=results.turn_list,
    sampling_rate_hz=sampling_rate_hz,
)

final_strides = wba.annotated_stride_list_
final_strides

# %%
# We also have meta information about the WBs available.
per_wb_params = wba.wb_meta_parameters_
per_wb_params.drop(columns="rule_obj").T

# %%
# We extend them further with the per-stride parameters.
params_to_aggregate = [
    "stride_duration_s",
    "cadence_spm",
    "stride_length_m",
    "walking_speed_mps",
]
per_wb_params = pd.concat(
    [
        per_wb_params,
        final_strides.reindex(columns=params_to_aggregate)
        .groupby(["wb_id"])
        .mean(),
    ],
    axis=1,
)

per_wb_params.drop(columns="rule_obj").T

# %%
# For each WB we can then apply thresholds to check if the calculated parameters are within the expected range.
from mobgap.aggregation import apply_thresholds, get_mobilised_dmo_thresholds

thresholds = get_mobilised_dmo_thresholds()

per_wb_params_mask = apply_thresholds(
    per_wb_params,
    thresholds,
    cohort=long_trial.participant_metadata["cohort"],
    height_m=long_trial.participant_metadata["height_m"],
    measurement_condition=long_trial.recording_metadata[
        "measurement_condition"
    ],
)
per_wb_params_mask.T

# %%
# We can see that we either get NaN (for parameters that are not checked) or True/False values for each parameter.
#
# This output together with the per-WB parameters would then normally be used in some aggregation step to calculate
# single values per participant, day, or other grouping criteria.
# Depending on the use-case, this aggregation can be performed within the "per-recording" pipeline or as a separate
# step after processing all recordings.
#
# Here, we perform it per recording and calculate a single value from all the WBs.
# When aggregating across multiple recordings or days using ``groupby``,
# ``expected_groups`` is required (see :ref:`mobilised_aggregator_example`) so processed groups with zero detected
# walking bouts are preserved in the aggregated output.
from mobgap.aggregation import DmoAggregator

agg = DmoAggregator()
agg_results = agg.aggregate(
    per_wb_params, wb_dmos_mask=per_wb_params_mask
).aggregated_data_
agg_results.T


# %%
# The groups up to 10 seconds and over 30 and up to 60 seconds help us explore
# how outcomes vary with WB duration. The original Mobilise-D studies did
# not use these groups, and they have not been validated for deriving
# clinically relevant outcomes. See :ref:`mobilised_aggregator_example`
# for how to select groups that count each WB once.

# %%
# Running as a single pipeline
# ----------------------------
# Run these steps together with the same algorithms and grouping threshold.
from mobgap.pipeline import GenericMobilisedPipeline

pipeline = GenericMobilisedPipeline(
    gait_sequence_detection=gsd,
    per_gs_reorientation=reorientation,
    gs_group_max_gap_s=gs_group_max_gap_s,
    initial_contact_detection=icd,
    laterality_classification=lrc,
    cadence_calculation=cad,
    stride_length_calculation=sl,
    turn_detection=turn,
    walking_speed_calculation=speed,
    stride_selection=ss,
    wba=wba,
    dmo_thresholds=thresholds,
    dmo_aggregation=agg,
)

pipeline.safe_run(long_trial)

# %%
# The results are stored in the pipeline object.
# And basically all the individual results that are shown above are also available in the pipeline object.
#
# For example the per-second parameters:
pipeline.raw_per_sec_parameters_

# %%
# The per-stride parameters:
pipeline.raw_per_stride_parameters_

# %%
# The per-wb parameters:
pipeline.per_wb_parameters_

# %%
# And the aggregated parameters:
pipeline.aggregated_parameters_
