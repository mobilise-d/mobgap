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
# pipeline. Only use per-gait-sequence reorientation when the orientation can change within a recording and when the
# gait sequence detector can handle the uncorrected sensor-frame data.
#
# In the "real" pipeline, the conversion from sensor to body frame will either happen at the very start or will be
# postponed until after the gait sequence detection, depending on whether an automatic reorientation algorithm is used
# via `per_gs_reorientation` or not.
# This changes the set of supported GSD algorithms, as some of them are orientation-dependent and some are not.
# For this example, we will go through the steps as if we would not apply a reorientation algorithm, but briefly show
# the reorientation interface in step 1.5.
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
# Starting from here, all the processing will happen per gait sequence.
# We will go through the steps just for a single gait sequence first and later put everything in a loop.
first_gait_sequence = gait_sequences.iloc[0]
first_gait_sequence_data = imu_data.iloc[
    first_gait_sequence.start : first_gait_sequence.end
]

# %%
# Step 1.5: Reorientation Correction Interface (Optional)
# -------------------------------------------------------
# If a pipeline uses a suitable orientation-independent gait sequence detector on sensor-frame data, it can apply
# per-gait-sequence reorientation to align the sensor axes to the anatomical frame before any gait parameter extraction.
#
# We use the raw sensor-frame data here and let the reorientation algorithm convert it back to body-frame data.
# In this example, this will not change the data, as the sensor is already well aligned with the sensor frame
# conventions. The result is only shown to demonstrate the interface; the rest of this walkthrough continues with the
# body-frame data detected by `GsdIluz`.
#
# .. note:: A reorientation algorithm takes sensor-frame gait-sequence data and returns body-frame data.
#           Because it runs after gait sequence detection, only use it if you have no way to solve the
#           orientation from prior mounting knowledge and if all algorithms before it are orientation-independent or
#           explicitly support sensor-frame input.
#           The standard `GsdIluz` requires aligned body-frame data. To enable per-GS reorientation in the healthy
#           pipeline, use `GsdIluzAdaptiveGravity` as the gait sequence detector on sensor-frame data, with the known
#           PA sensor axis supplied through `expected_pa_axis`. Use `pa_peak_aggregation="max"` and
#           `ReorientationMethodDM(correction_mode="full")` when the PA direction may be reversed.
from mobgap.re_orientation import ReorientationMethodDM

first_gait_sequence_sensor_data = long_trial.data_ss.iloc[
    first_gait_sequence.start : first_gait_sequence.end
]
reorient = ReorientationMethodDM()
reorient.detect_correct(
    first_gait_sequence_sensor_data, sampling_rate_hz=sampling_rate_hz
)

# A real per-gait-sequence reorientation pipeline would use this corrected body-frame data for all downstream
# processing.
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
# Then we use a nested iterator to go through all the gait sequences and process them.
# To learn more about this iterator,
# check out the example about the :ref:`Gait Sequence Iterator <gs_iterator_example>`.
# Note, that we use the special ``r`` object to store the results of each step and the ``subregion`` method to
# elegantly handle the refined gait sequence.
from mobgap.pipeline import GsIterator

gs_iterator = GsIterator()

for (_, gs_data), r in gs_iterator.iterate(imu_data, gait_sequences):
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
# Note, that we remove the ``r_gs_id`` index, as we don't need it anymore and each normal ``gs`` is mapped to a single
# refined ``gs`` anyway.
# In case we would have multiple refined ``gs`` per normal ``gs``, we might need to keep the ``r_gs_id`` index around.
combined_results = pd.concat(
    [
        results.cadence_per_sec,
        results.stride_length_per_sec,
        results.walking_speed_per_sec,
    ],
    axis=1,
).reset_index("r_gs_id", drop=True)
combined_results

# %%
# Using the combined results, we want to define walking bouts.
# As walking bouts in the context of Mobilise-D are defined based on strides, we need to turn the ICs into strides and
# the per-second values into per-stride values by using interpolation.
# We also calculate the stride duration here.
from mobgap.laterality import strides_list_from_ic_lr_list

stride_list = (
    results.ic_list.groupby("gs_id", group_keys=False)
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
# For now, we are using linear interpolation to map the per-second cadence values to per-stride values and derive
# approximated stride parameters.
from mobgap.utils.df_operations import create_multi_groupby

stride_list_with_approx_paras = create_multi_groupby(
    stride_list,
    combined_results,
    "gs_id",
    group_keys=False,
).apply(naive_sec_paras_to_regions, sampling_rate_hz=sampling_rate_hz)

stride_list_with_approx_paras
# %%
# Now the final strides are regrouped into walking bouts.
# For this we ignore which gait sequence the strides belong to, hence we remove the ``gs_id`` from the index, but keep
# it around as column for debugging.
from mobgap.wba import StrideSelection, WbAssembly

flat_index = pd.Index(
    [
        "_".join(str(e) for e in s_id)
        for s_id in stride_list_with_approx_paras.index
    ],
    name="s_id",
)
stride_list_with_approx_paras = (
    stride_list_with_approx_paras.reset_index("gs_id")
    .rename(columns={"gs_id": "original_gs_id"})
    .set_index(flat_index)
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
# Depending on the use-case, this aggregation can be performed withing the "per-recording" pipeline or as a separate
# step after processing all recordings.
#
# Here, we perform it per recording and calculate a single values from all the WBs.
# When aggregating across multiple recordings or days using ``groupby`` instead of ``single_recording``,
# ``expected_groups`` is required (see :ref:`mobilised_aggregator_example`) so processed groups with zero detected
# walking bouts are preserved in the aggregated output.
from mobgap.aggregation import MobilisedAggregator

agg = MobilisedAggregator(
    **MobilisedAggregator.PredefinedParameters.single_recording
)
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
# For example the per stride parameters:
pipeline.raw_per_stride_parameters_

# %%
# The per-wb parameters:
pipeline.per_wb_parameters_

# %%
# And the aggregated parameters:
pipeline.aggregated_parameters_
