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
# Note, that we directly convert it into the body frame, as basically all algorithms require the body frame
# data (and all others support it).
# We can do that, because we know that the data is already well aligned with the sensor frame conventions.
# If this would not be the case, the data would need to be rotated/aligned before running through the
# pipeline. Only use automatic reorientation when the orientation can change within a recording and when the
# gait sequence detector can handle the uncorrected sensor-frame data.
#
# In the "real" pipeline, the conversion from sensor to body frame either runs at the start or waits until after gait
# sequence detection, depending on whether ``per_gs_reorientation`` is set.
# This changes which GSD algorithms you can use, because some require body-frame input and others work on sensor-frame
# data. Below we run without reorientation and show the reorientation interface briefly in Step 1.5.
import pandas as pd
from mobgap.data import LabExampleDataset
from mobgap.utils.conversions import to_body_frame
from mobgap.utils.interpolation import naive_sec_paras_to_regions

lab_example_data = LabExampleDataset(reference_system="INDIP")
long_trial = lab_example_data.get_subset(
    cohort="MS", participant_id="001", test="Test11", trial="Trial1"
)
imu_data = to_body_frame(long_trial.data_ss)
sampling_rate_hz = long_trial.sampling_rate_hz
participant_metadata = long_trial.participant_metadata

# %%
# Step 1: Gait Sequence Detection
# -------------------------------
from mobgap.gait_sequences import GsdIluz

gsd = GsdIluz()
gsd.detect(imu_data, sampling_rate_hz=sampling_rate_hz)

gait_sequences = gsd.gs_list_
gait_sequences

# %%
# We calculate gait parameters separately for each detected gait sequence.
# We will go through the steps just for a single gait sequence first and later put everything in a loop.
first_gait_sequence = gait_sequences.iloc[0]
first_gait_sequence_data = imu_data.iloc[
    first_gait_sequence.start : first_gait_sequence.end
]

# %%
# Step 1.5: Reorientation Correction Interface (Optional)
# -------------------------------------------------------
# When a pipeline uses a gait sequence detector that accepts sensor-frame data, it can reorient
# each group of nearby gait sequences before extracting gait parameters.
# Here we demonstrate the corrector on a single sequence.
#
# Here we pass raw sensor-frame data into :class:`~mobgap.re_orientation.ReorientationMethodDM` and inspect
# ``corrected_data_``, which returns body-frame columns (``acc_is``, ``acc_ml``, ``acc_pa``). Because this lab sensor
# is already aligned, the values stay unchanged; the rest of this walkthrough continues with the body-frame data
# detected by ``GsdIluz``. For a full walkthrough of misorientation handling and mode choice, see
# :ref:`Reorientation Method DM <reorientation_method_dm>`.
#
# .. note:: A reorientation algorithm takes sensor-frame gait-sequence data and returns body-frame data.
#           Because it runs after gait sequence detection, enable it only when mounting orientation cannot be resolved
#           from protocol records and every step before it supports sensor-frame input.
#           The standard ``GsdIluz`` requires aligned body-frame data. To enable reorientation in the healthy
#           pipeline, use :class:`~mobgap.gait_sequences.GsdIluzAdaptiveGravity` with the known PA sensor axis passed via
#           ``expected_pa_axis``. Pair ``pa_peak_aggregation="max"`` with
#           ``ReorientationMethodDM(correction_mode="full")`` when the PA direction may be reversed.
from mobgap.re_orientation import ReorientationMethodDM

first_gait_sequence_sensor_data = long_trial.data_ss.iloc[
    first_gait_sequence.start : first_gait_sequence.end
]
reorient = ReorientationMethodDM()
reorient.detect_correct(
    first_gait_sequence_sensor_data, sampling_rate_hz=sampling_rate_hz
)

# The pipeline slices each original gait sequence from its corrected group
# before detecting initial contacts.
example_reoriented_gs_data = reorient.corrected_data_
example_reoriented_gs_data.head()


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
# We first define all the algorithms we want to use.
from mobgap.cadence import CadFromIc
from mobgap.gait_sequences import GsdIluz
from mobgap.initial_contacts import IcdShinImproved, refine_gs
from mobgap.laterality import LrcUllrich
from mobgap.stride_length import SlZijlstra
from mobgap.turning import TdElGohary
from mobgap.walking_speed import WsNaive

gsd = GsdIluz()
icd = IcdShinImproved()
lrc = LrcUllrich()
cad = CadFromIc()
sl = SlZijlstra()
speed = WsNaive()
turn = TdElGohary()

# %%
# Then we calculate the gait sequences as before.
#
# Note that some of the algorithms might need the participant metadata.
# Hence, we pass it as keyword argument to all the algorithms.
gsd.detect(imu_data, sampling_rate_hz=sampling_rate_hz, **participant_metadata)
gait_sequences = gsd.gs_list_

# %%
# Group nearby sequences before processing the individual detections.
# The detector returns sequences in time order. A gap of exactly 3.5 seconds
# still belongs to the same group. The samples in the gap are available
# for group reorientation and for walking bouts that span both sequences.
from mobgap.pipeline import GsIterator
from mobgap.utils.conversions import as_samples

gap = gait_sequences.start - gait_sequences.end.cummax().shift()
group_ids = (gap > as_samples(3.5, sampling_rate_hz)).cumsum()
members = gait_sequences.assign(gs_group_id=group_ids).groupby("gs_group_id")
gs_groups = members.agg(start=("start", "min"), end=("end", "max"))
gs_groups

# %%
# Each nested loop uses coordinates relative to its parent. The
# :ref:`Gait Sequence Iterator <gs_iterator_example>` adds the offsets back
# when it combines the results. Here the signal is already aligned, so we
# can use each group's data directly.
gs_iterator = GsIterator()

for (group, group_data), _ in gs_iterator.iterate(imu_data, gs_groups):
    sequences = members.get_group(group.id).copy()
    sequences[["start", "end"]] -= group.start
    for (_, gs_data), r in gs_iterator.iterate_subregions(sequences):
        icd = icd.reset().detect(
            gs_data, sampling_rate_hz=sampling_rate_hz, **participant_metadata
        )
        lrc = lrc.reset().predict(
            gs_data, icd.ic_list_, sampling_rate_hz=sampling_rate_hz
        )
        r.ic_list = lrc.ic_lr_list_
        turn = turn.reset().detect(gs_data, sampling_rate_hz=sampling_rate_hz)
        r.turn_list = turn.turn_list_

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
    results.ic_list.groupby(["gs_group_id", "gs_id"], group_keys=False)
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

stride_list_with_approx_paras = create_multi_groupby(
    stride_list,
    combined_results,
    ["gs_group_id", "gs_id"],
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
# The steps that are shown above, are exactly the steps that are performed in the Mobilise-D pipeline.
# Hence, we can also use the pre-built pipeline to perform the same steps.
# This is shown below.
from mobgap.pipeline import GenericMobilisedPipeline

pipeline = GenericMobilisedPipeline(
    gait_sequence_detection=gsd,
    per_gs_reorientation=None,
    initial_contact_detection=icd,
    laterality_classification=lrc,
    cadence_calculation=cad,
    stride_length_calculation=sl,
    turn_detection=turn,
    walking_speed_calculation=ws,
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
