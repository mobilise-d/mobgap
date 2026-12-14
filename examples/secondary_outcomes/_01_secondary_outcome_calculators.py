"""
Secondary outcome calculators
=============================

How fast did we turn? And how much did our speed vary from stride to stride?
We can answer both questions using the same recording, but we need different parts of it.

Here we have reference labels for the walking bouts (WBs), strides and turns. We'll use them
to try out the individual calculators. If you want to detect these intervals yourself, you
can go straight to the
:ref:`pipeline example <sphx_glr_auto_examples_secondary_outcomes__02_secondary_outcomes_after_pipeline.py>`.

Select a walking bout
---------------------
Let's load one lab trial and see which strides and turns the INDIP reference system recorded.
"""

from mobgap.data import LabExampleDataset

lab_example_data = LabExampleDataset(reference_system="INDIP")
short_trial = lab_example_data.get_subset(
    cohort="HA", participant_id="001", test="Test11", trial="Trial1"
)

# %%
# The first level of the index tells us which WB each stride belongs to. We'll use
# ``reference_parameters_relative_to_wb_`` so sample zero is the start of that WB.
reference_strides = (
    short_trial.reference_parameters_relative_to_wb_.stride_parameters
)
reference_strides

# %%
# We can use the same WB IDs to find the turns. Let's look for a bout with more than one.
reference_turns = (
    short_trial.reference_parameters_relative_to_wb_.turn_parameters
)
reference_turns

# %%
# WB 2 contains two turns. We use its recording-relative bounds to slice the sensor
# signal. The stride and turn positions already refer to this slice. Subtracting
# ``wb.start`` from them would shift them a second time.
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
# We'll pass the same stride list and sampling rate to each WB calculator. This lets
# us try a different calculator without changing the call. Each one uses the inputs
# it needs and accepts the rest as keyword arguments.
#
# Keep each stride's own end sample, even if the other foot has already started its
# next stride. As with a Python slice, the end sample itself is excluded.
params = dict(
    stride_list=reference_strides,
    sampling_rate_hz=short_trial.sampling_rate_hz,
)

# %%
# How fast did we turn?
# ---------------------
# Our first turn starts at sample 659 and ends at 711. For this calculation we only
# need those 52 samples and the sampling rate. Let's pass them to
# :class:`~mobgap.secondary_outcomes.TurnKinematics` and inspect the resulting
# ``signal_based_parameters_`` Series.
from mobgap.secondary_outcomes import TurnKinematics

turn = TurnKinematics()

first_turn = reference_turns.iloc[0]
turn_duration_s = (
    first_turn.end - first_turn.start
) / short_trial.sampling_rate_hz
turn.calculate(
    data=data_in_wb_bf.iloc[int(first_turn.start) : int(first_turn.end)],
    sampling_rate_hz=short_trial.sampling_rate_hz,
)

turn_duration_s, turn.signal_based_parameters_

# %%
# Over these 0.52 seconds, the peak angular velocity reached about 50 degrees/s.
# The magnitude of the mean was about 30 degrees/s. We can look up the direction
# in ``reference_turns`` if we want to distinguish left and right turns.
#
# How much did our speed vary?
# ----------------------------
# Now we'll use all 16 strides in the bout. For each requested column that exists,
# we pool both feet and divide the sample standard deviation by the mean. Multiplying
# by 100 gives us the coefficient of variation (CV) in percent.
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
# Why did we only get one value back? Look at the column names in the reference
# table above. Only ``speed_mps`` matches our list, giving us a CV of about 39.7%.
# To include stride duration and length here, try replacing ``stride_duration_s``
# and ``stride_length_m`` with ``duration_s`` and ``length_m``.
#
# Movement magnitude
# ------------------
# Let's go back to the signal. Along which axis did the lower back move the most?
# We'll calculate the root mean square (RMS) for all three axes so we can also
# compare each acceleration component with the total.
from mobgap.secondary_outcomes import RootMeanSquare

rms = RootMeanSquare(
    acc_columns=["acc_is", "acc_ml", "acc_pa"],
    gyr_columns=["gyr_is", "gyr_ml", "gyr_pa"],
)

rms.calculate(data=data_in_wb_bf, **params)

rms.signal_based_parameters_

# %%
# The largest acceleration RMS is side to side (``rms_acc_ml``, about 1.92 m/s²).
# Dividing by the total of 2.81 m/s² gives the fraction in ``rms_ratio_acc_ml``.
# The acceleration calculation removes the mean. The gyroscope calculation keeps it.
#
# Regularity and symmetry
# -----------------------
# How well does the signal repeat after one step? What about a whole stride?
# We can estimate both from the autocovariance of the acceleration signal.
# Here we need all three axes, as the timing on one axis helps us find the
# corresponding peaks and troughs on the others.
from mobgap.secondary_outcomes import GaitRegularityAndSymmetry

# To see how smoothing near the edges affects peak selection, try
# :class:`~mobgap.secondary_outcomes.GaitRegularityAndSymmetryTruncatedMean`
# with the same inputs.
regularity_symmetry = GaitRegularityAndSymmetry()

regularity_symmetry.calculate(data=data_in_wb_bf, **params)

regularity_symmetry.signal_based_parameters_


# %%
# Compare ``step_regularity_is`` with ``stride_regularity_is``. Here the vertical
# signal repeats more closely after one step. On the side-to-side axis, the
# ordering is reversed.
#
# Dominant frequency and peak width
# ---------------------------------
# We can also look for the strongest rhythm on each axis. Let's find the dominant
# spectral peak and see how wide it is at half its height.
from mobgap.secondary_outcomes import SpectralPeakFeatures

frequency_amplitude = SpectralPeakFeatures(
    acc_columns=["acc_is", "acc_ml", "acc_pa"]
)

frequency_amplitude.calculate(data=data_in_wb_bf, **params)

frequency_amplitude.signal_based_parameters_


# %%
# Notice that ``freq_ml`` has a value but ``width_ml`` is missing. Finding a peak
# is enough to report its frequency. To measure its width, we need to see the
# spectrum cross half the peak height on both sides within the search band.
#
# Sample entropy
# --------------
# If two short stretches of vertical acceleration look similar, how often do they
# stay similar for one more sample? We'll start with pairs of samples (``dim=2``)
# and use 15% of the signal's population standard deviation as our tolerance.
from mobgap.secondary_outcomes import SampleEntropy

sample_entropy = SampleEntropy(dim=2, r=0.15, acc_columns=["acc_is"])

sample_entropy.calculate(data=data_in_wb_bf, **params)

sample_entropy.signal_based_parameters_


# %%
# The calculator uses 50 Hz internally by default. Our bout easily exceeds the
# minimum of 201 resampled samples. If you're getting missing values on your
# own data, check the durations before changing the sampling rate.
#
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
# Compare the vertical ratios. We get about 3.07 with the peak/trough method and
# 1.13 with the Fourier method, even though we used exactly the same strides.
# Keep the estimator name with the value when reporting your results.
#
# Spread and range
# ----------------
# Select the axes for sample standard deviation and peak-to-peak range.
from mobgap.secondary_outcomes import StandardDeviationAndRange

sd_range = StandardDeviationAndRange()

sd_range.calculate(data=data_in_wb_bf, **params)

sd_range.signal_based_parameters_


# %%
# The vertical acceleration SD is very close to the RMS we calculated earlier.
# Both use the deviations from the mean here, but the sample SD divides the sum
# of squared deviations by one fewer sample.
#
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
# These scores describe all 12.32 seconds of this bout. Compare that with
# the first smoothness score we calculated, which covered just one turn.
# Even with the same movement pattern, duration alone can change the score.
#
# Directional jerk ratios
# -----------------------
# The two ratios use the raw first derivative of acceleration. Each reports 10 times the base-10 logarithm
# of horizontal RMS jerk divided by vertical RMS jerk, in dB. The common duration factor cancels.
from mobgap.secondary_outcomes import JerkRMSRatio

rms_jerk_ratio = JerkRMSRatio()

rms_jerk_ratio.calculate(data=data_in_wb_bf, **params)

rms_jerk_ratio.signal_based_parameters_


# %%
# Both ratios are negative here. The RMS jerk along each horizontal axis is
# smaller than the vertical RMS jerk. Equal magnitudes would give us 0 dB.
#
# Before comparing bouts, have a look at the
# :doc:`secondary mobility outcomes guide </guides/secondary_outcomes>`.
# It explains why bout duration affects some of these measures more than others.
