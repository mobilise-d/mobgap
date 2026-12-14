"""
Secondary outcome calculators
=============================

Use one walking bout (WB) to see which inputs each calculator needs and how to interpret its output.
For a complete recording, follow :ref:`sphx_glr_auto_examples_secondary_outcomes__02_secondary_outcomes_after_pipeline.py`.

Select a walking bout
---------------------
This lab trial includes INDIP reference intervals. Select a WB that contains turns. The WB boundaries are
recording-relative, while the reference stride and turn boundaries below are already relative to the WB.
"""

from mobgap.data import LabExampleDataset

lab_example_data = LabExampleDataset(reference_system="INDIP")
short_trial = lab_example_data.get_subset(
    cohort="HA", participant_id="001", test="Test11", trial="Trial1"
)

# %%
# Use the same coordinate system for the stride list, turn list and signal window.
reference_strides = (
    short_trial.reference_parameters_relative_to_wb_.stride_parameters
)
reference_strides

# %%
# Keep the full turn index until we select the bout.
reference_turns = (
    short_trial.reference_parameters_relative_to_wb_.turn_parameters
)
reference_turns

# %%
# We pick the walking bout for this example with turns.
wb_id = 2
reference_strides = reference_strides.loc[wb_id]
reference_turns = reference_turns.loc[wb_id]
wb = short_trial.reference_parameters_relative_to_wb_.wb_list.loc[wb_id]
data_in_wb = short_trial.data["LowerBack"].iloc[wb.start : wb.end]

# %%
# Prepare the inputs
# ------------------
# Acceleration is in m/s² and angular velocity in degrees/s. IS is vertical, PA is front to back and ML is
# side to side. This sensor was aligned, so a coordinate conversion is sufficient. If the sensor was rotated,
# reuse the primary pipeline's corrected signals as shown in the full recording example.
from mobgap.utils.conversions import to_body_frame

data_in_wb_bf = to_body_frame(data_in_wb)

# %%
# Then we can initialize a representative algorithm and call the ``calculate`` method.
# The base calculator contract names the inputs used by the shared WB call. Each calculator consumes the inputs it
# needs and accepts the others through ``**kwargs``. Direct calls can supply only the concrete calculator's inputs.
# The output ``signal_based_parameters_`` is a Series containing all scalar parameters for one prepared window.
# The sampling rate is in Hz. Stride and turn bounds are positional sample offsets with exclusive ends.
# Keep gaps and overlapping strides from different feet. Use each supplied end even if another stride
# starts earlier. Subtracting the WB start again here would shift these reference intervals twice.
params = dict(
    stride_list=reference_strides,
    sampling_rate_hz=short_trial.sampling_rate_hz,
)

# %%
# One detected turn
# -----------------
# Slice the yaw signal to one turn. Mean velocity is the absolute value of the signed mean. Peak velocity
# is the largest absolute velocity. Keep the turn duration with its angular LDLJ score for comparison.
from mobgap.secondary_outcomes import TurnKinematics

turn = TurnKinematics()

# Select one turn window explicitly. Metadata and iteration over turns belong to the caller.
first_turn = reference_turns.iloc[0]
turn_duration_s = (first_turn.end - first_turn.start) / short_trial.sampling_rate_hz
turn.calculate(
    data=data_in_wb_bf.iloc[int(first_turn.start) : int(first_turn.end)],
    sampling_rate_hz=short_trial.sampling_rate_hz,
)

turn_duration_s, turn.signal_based_parameters_

# %%
# Stride variability
# ------------------
# Select retained stride columns. Each CV is 100 times the sample standard deviation divided by the mean,
# pooling both feet. Check the underlying contacts before interpreting a large stride-duration CV.
from mobgap.secondary_outcomes import StrideParameterCV

stride_level = StrideParameterCV(
    stride_list_columns=[
        "stride_duration_s",
        "stride_length_m",
        "cadence_spm",
        "speed_mps",
    ]
)

stride_level.calculate(data=data_in_wb_bf, **params)

stride_level.signal_based_parameters_


# %%
# Movement magnitude
# ------------------
# Choose the accelerometer and gyroscope axes explicitly. Acceleration RMS removes the mean, whereas
# gyroscope RMS uses raw values. The total requires all three axes and axis-to-total ratios are fractions.
from mobgap.secondary_outcomes import RootMeanSquare

rms = RootMeanSquare(
    acc_columns=["acc_is", "acc_ml", "acc_pa"],
    gyr_columns=["gyr_is", "gyr_ml", "gyr_pa"],
)

rms.calculate(data=data_in_wb_bf, **params)

rms.signal_based_parameters_

# %%
# Regularity and symmetry
# -----------------------
# Supply all three acceleration axes. The calculator estimates timing from the signal's autocovariance.
# It smooths over approximately 0.2 s for IS and PA and 0.1 s for ML. The IS step lag, or PA as a fallback,
# sets the earliest ML trough and peak at half and 1.5 times that lag. With fewer than two candidates the
# smoothed heights are retained. The API reference describes the peak correction and symmetry formulas.
from mobgap.secondary_outcomes import GaitRegularityAndSymmetry

# This class uses an odd centered mean with symmetric shrinking edge windows. To use the nominal span with
# truncated edge windows instead, select :class:`~mobgap.secondary_outcomes.GaitRegularityAndSymmetryTruncatedMean`.
regularity_symmetry = GaitRegularityAndSymmetry()

regularity_symmetry.calculate(data=data_in_wb_bf, **params)

regularity_symmetry.signal_based_parameters_


# %%
# Dominant frequency and peak width
# ---------------------------------
# The two-second Welch windows overlap by half. The FFT grid depends on the window size. The strongest
# local peak in each axis's search band supplies frequency and height. Width requires both interpolated
# half-height crossings to fall inside that band.
from mobgap.secondary_outcomes import SpectralPeakFeatures

frequency_amplitude = SpectralPeakFeatures(
    acc_columns=["acc_is", "acc_ml", "acc_pa"]
)

frequency_amplitude.calculate(data=data_in_wb_bf, **params)

frequency_amplitude.signal_based_parameters_


# %%
# Sample entropy
# --------------
# Use two-sample patterns and a tolerance of 0.15 times the population SD. Both pattern lengths use
# the same extendible starting positions. With the default internal rate of 50 Hz, the calculator needs
# more than 200 resampled samples. Changing that rate changes the time scale of the patterns.
from mobgap.secondary_outcomes import SampleEntropy

sample_entropy = SampleEntropy(dim=2, r=0.15, acc_columns=["acc_is"])

sample_entropy.calculate(data=data_in_wb_bf, **params)

sample_entropy.signal_based_parameters_


# %%
# Two harmonic-ratio estimators
# -----------------------------
# Use exactly the same WB and stride boundaries for both estimators. The default method combines
# normalized peak and trough coefficients across strides before computing their ratio.
from mobgap.secondary_outcomes import HarmonicRatioPeakTrough

harmonic_ratio = HarmonicRatioPeakTrough(acc_columns=["acc_is", "acc_pa"])

harmonic_ratio.calculate(data=data_in_wb_bf, **params)

harmonic_ratio.signal_based_parameters_

# %%
# The separate Fourier method reads the same supplied stride intervals, uses actual Fourier amplitudes,
# and averages per-stride ratios. Each stride needs more than 40 samples to resolve all 20 harmonics
# below Nyquist. Its distinct output names allow both methods to be used together.
# The default WB calculator configuration uses the peak/trough estimator above.
from mobgap.secondary_outcomes import HarmonicRatioFourier

harmonic_ratio_fourier = HarmonicRatioFourier(
    acc_columns=["acc_is", "acc_pa", "acc_ml"]
)
harmonic_ratio_fourier.calculate(data=data_in_wb_bf, **params)
harmonic_ratio_fourier.signal_based_parameters_


# %%
# Spread and range
# ----------------
# Select the axes for sample standard deviation and peak-to-peak range.
from mobgap.secondary_outcomes import StandardDeviationAndRange

sd_range = StandardDeviationAndRange()

sd_range.calculate(data=data_in_wb_bf, **params)

sd_range.signal_based_parameters_


# %%
# Whole-bout smoothness
# ---------------------
# Keep the complete WB, including turns. Acceleration is differentiated once and angular velocity twice.
# Keep the duration alongside the scores because repeating the same steps changes whole-bout LDLJ.
from mobgap.secondary_outcomes import LogDimensionlessJerk

log_dimensionless_jerk = LogDimensionlessJerk(
    acc_columns=["acc_is", "acc_ml", "acc_pa"],
    gyr_columns=["gyr_is", "gyr_ml", "gyr_pa"],
)

wb_duration_s = len(data_in_wb_bf) / short_trial.sampling_rate_hz
log_dimensionless_jerk.calculate(data=data_in_wb_bf, **params)

wb_duration_s, log_dimensionless_jerk.signal_based_parameters_

# %%
# Directional jerk ratios
# -----------------------
# The two ratios use the raw first derivative of acceleration. Each reports 10 times the base-10 logarithm
# of horizontal RMS jerk divided by vertical RMS jerk, in dB. The common duration factor cancels.
from mobgap.secondary_outcomes import JerkRMSRatio

rms_jerk_ratio = JerkRMSRatio()

rms_jerk_ratio.calculate(data=data_in_wb_bf, **params)

rms_jerk_ratio.signal_based_parameters_
