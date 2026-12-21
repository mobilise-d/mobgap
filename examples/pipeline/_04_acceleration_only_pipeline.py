"""
Experimental acceleration-only pipeline
=======================================

.. warning:: This acceleration-only pipeline has not been properly validated. Its results must not be treated as
             validated Mobilise-D outcomes.

.. warning:: This is not the approved Mobilise-D pipeline. The approved pipeline always requires gyroscope data.

We'll remove the gyroscope channels from a lab recording and use the remaining
acceleration data to estimate walking speed, cadence and stride length.

To do this, we replace the gyroscope-based left/right classifier with
:class:`~mobgap.laterality.LrcBenMansour` and disable turn detection. We'll then
check which outcomes we get for each walking bout.

Running without a gyroscope can reduce sensor cost and battery use, but without
turn detection and angular velocity, most secondary outcomes are unavailable and
the pipeline cannot produce the full Mobilise-D output set.
"""

# %%
# Use one lab recording and retain only its acceleration channels.
from mobgap.consts import BF_ACC_COLS
from mobgap.data import GaitDatasetFromData, LabExampleDataset
from mobgap.laterality import LrcBenMansour
from mobgap.pipeline import GenericMobilisedPipeline

recording = LabExampleDataset().get_subset(
    cohort="HA", participant_id="001", test="Test5", trial="Trial2"
)
acc_only_recording = GaitDatasetFromData(
    {"test": {"LowerBack": recording.data_ss[BF_ACC_COLS]}},
    recording.sampling_rate_hz,
    _participant_metadata={"test": recording.participant_metadata},
    _recording_metadata={"test": recording.recording_metadata},
    assume_single_sensor_aligned_to_body_frame=True,
)[0]

# %%
# The input contains only acceleration channels.
acc_only_recording.data_ss.head()

# %%
# The regular-walking defaults use acceleration for gait sequences, initial contacts, cadence, stride length, and
# walking speed. Replace gyroscope-based laterality classification and disable gyroscope-based turn detection.
acc_only_pipeline = GenericMobilisedPipeline(
    **(
        GenericMobilisedPipeline.PredefinedParameters.regular_walking
        | {"laterality_classification": LrcBenMansour(), "turn_detection": None}
    )
)
acc_only_pipeline.run(acc_only_recording)

# %%
# One row per detected walking bout. These four columns give the primary
# walking-bout outcomes that can still be computed without gyroscope data;
# turning metrics are omitted because ``turn_detection=None``.
acc_only_pipeline.per_wb_parameters_[
    ["duration_s", "cadence_spm", "stride_length_m", "walking_speed_mps"]
]
