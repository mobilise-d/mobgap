"""
Calculating secondary outcomes for a single walking bout
========================================================

If you want to calculate the root mean square (RMS) of the acceleration during walking,
all you need is the acceleration signal for the part of the recording you are interested in.
You don't have to run a gait analysis pipeline for that.

We'll start with this simple case and then look at measures for which we need a little more
information. For example, to calculate a harmonic ratio we need to know where each stride
starts and ends. To calculate the peak angular velocity of a turn, we need to know when
the participant turned.

Here we have all this information from a reference system. In the
:ref:`next example <sphx_glr_auto_examples_secondary_outcomes__02_secondary_outcomes_after_pipeline.py>`
we'll use the output of a Mobilise-D pipeline instead.

.. note:: Secondary outcomes are a research preview. See the
          :doc:`secondary outcomes guide </guides/secondary_outcomes>` for the limitations
          of the individual measures and their use in clinical studies.

Selecting the data
------------------
For this example, we'll use a simulated daily living trial from the
:class:`~mobgap.data.LabExampleDataset`. Let's first look at the walking bouts (WBs)
identified by the INDIP reference system.
"""

from mobgap.data import LabExampleDataset

lab_example_data = LabExampleDataset(reference_system="INDIP")
short_trial = lab_example_data.get_subset(
    cohort="HA", participant_id="001", test="Test11", trial="Trial1"
)
reference = short_trial.reference_parameters_relative_to_wb_
reference.wb_list[["start", "end", "n_strides"]]

# %%
# We'll use WB 2, as it contains both straight walking and turns. The start and end
# of the WB refer to the full recording. We can use them directly with ``iloc``.
#
# The sensor was mounted in the expected orientation, so we can use
# :func:`~mobgap.utils.conversions.to_body_frame` to express the data in the
# body frame. This conversion assumes correct placement. If you also need to
# correct the mounting orientation, see the :ref:`reorientation example <reorientation_method_dm>`.
from mobgap.utils.conversions import to_body_frame

wb_id = 2
wb = reference.wb_list.loc[wb_id]
sampling_rate_hz = short_trial.sampling_rate_hz
data_in_wb = short_trial.data["LowerBack"].iloc[wb.start : wb.end]
data_in_wb_bf = to_body_frame(data_in_wb)
data_in_wb_bf.head()

# %%
# The column names tell us which signal we are looking at. For example, ``acc_is``
# is the vertical acceleration in m/s² and ``gyr_is`` is the angular velocity about
# that same axis in degrees/s. The other two axes point side to side (ML) and
# front to back (PA).
#
# Calculating our first set of parameters
# ---------------------------------------
# As with other mobgap algorithms, we specify the configuration when we create
# the instance and pass the data to the action method. For secondary outcomes
# this method is called ``calculate``. Let's select all three axes of both sensors.
from mobgap.secondary_outcomes import RootMeanSquare

acc_columns = ["acc_is", "acc_ml", "acc_pa"]
gyr_columns = ["gyr_is", "gyr_ml", "gyr_pa"]
rms = RootMeanSquare(acc_columns=acc_columns, gyr_columns=gyr_columns)
rms.calculate(data_in_wb_bf)
rms.signal_based_parameters_

# %%
# We get a single pandas Series. Each entry describes the entire 12.32 s we
# passed to ``calculate``, including the turns. We can use the parameter name
# to select an individual value.
rms.signal_based_parameters_["rms_acc_ml"]

# %%
# At about 1.92 m/s², the side-to-side component has the largest acceleration
# RMS in this bout. The calculator removes the mean acceleration on each axis
# before computing the RMS. This also explains why the vertical RMS is so much
# smaller than the acceleration due to gravity.
#
# If you only need the vertical component, you can set ``acc_columns=["acc_is"]``.
# Keep all three acceleration axes if you also want the total and the ratios.
# For example, ``rms_ratio_acc_ml`` is 1.92 divided by the total of about 2.81.
#
# We can use exactly the same data to calculate the standard deviation of each
# channel and the peak-to-peak range of the acceleration.
from mobgap.secondary_outcomes import StandardDeviationAndRange

sd_range = StandardDeviationAndRange().calculate(data_in_wb_bf)
sd_range.signal_based_parameters_

# %%
# Notice how close ``sd_acc_is`` is to ``rms_acc_is``. The sample standard deviation
# divides by N - 1 and the mean-centered RMS by N before taking the square root.
# For the gyroscope the RMS also includes the mean angular velocity.
#
# Using the sampling rate
# -----------------------
# To relate samples to a step or a stride, we also need the sampling rate in Hz.
# For the following calculations we can still use the full bout, even if we
# don't know the positions of the individual foot contacts.
from mobgap.secondary_outcomes import GaitRegularityAndSymmetry

regularity_symmetry = GaitRegularityAndSymmetry()
regularity_symmetry.calculate(data_in_wb_bf, sampling_rate_hz=sampling_rate_hz)
regularity_symmetry.signal_based_parameters_

# %%
# The calculator estimates the step and stride periods from peaks and troughs in
# the autocovariance of the three acceleration signals. Compare ``step_regularity_is``
# with ``stride_regularity_is``. Here the vertical signal repeats more closely after
# one step. On the side-to-side axis, the ordering is reversed.
#
# To try a different treatment of the edges during smoothing, you can substitute
# :class:`~mobgap.secondary_outcomes.GaitRegularityAndSymmetryTruncatedMean` above.
#
# We can also look at the dominant frequency of each acceleration signal.
from mobgap.secondary_outcomes import SpectralPeakFeatures

frequency_amplitude = SpectralPeakFeatures(acc_columns=acc_columns)
frequency_amplitude.calculate(data_in_wb_bf, sampling_rate_hz=sampling_rate_hz)
frequency_amplitude.signal_based_parameters_

# %%
# The dominant vertical peak is at about 1.56 Hz. For the ML axis we get a
# frequency but no width. Measuring the width requires the spectrum to cross
# half the peak height on both sides within the search band. A missing width
# therefore tells us something different from a width of zero.
#
# Sample entropy
# --------------
# So far we've looked for a repeating rhythm. With sample entropy we start much
# smaller. We look for pairs of similar two-sample patterns in the vertical
# acceleration and check how often they still match when we add a third sample.
from mobgap.secondary_outcomes import SampleEntropy

sample_entropy = SampleEntropy(dim=2, r=0.15, acc_columns=["acc_is"])
sample_entropy.calculate(data_in_wb_bf, sampling_rate_hz=sampling_rate_hz)
sample_entropy.signal_based_parameters_

# %%
# Here ``r=0.15`` sets the tolerance to 15% of the signal's population standard
# deviation. The less often a match persists, the larger the entropy.
# By default the calculator resamples to 50 Hz and needs more than 200 samples
# at that rate. Check the duration of short bouts before changing the internal
# rate, as that would also change the time spanned by each pattern.
#
# Adding stride information
# -------------------------
# Let's have a look at the strides in our WB. We deliberately selected
# ``reference_parameters_relative_to_wb_`` above. This means we can use the
# stride positions directly with the slice we passed to the other calculators.
reference_strides = reference.stride_parameters.loc[wb_id]
reference_strides[
    ["start", "end", "lr_label", "duration_s", "length_m", "speed_mps"]
].head()

# %%
# The first left stride covers samples 0 to 127. The first right stride already
# starts at sample 69. This overlap is expected. Use each stride's own exclusive
# end position when slicing the signal.
#
# For the coefficient of variation (CV), we only need the values in the stride
# table. We specify the columns by name, so we can also use our own stride
# parameters. The calculator skips requested columns that aren't present.
from mobgap.secondary_outcomes import StrideParameterCV

stride_level = StrideParameterCV(
    stride_list_columns=["duration_s", "length_m", "speed_mps"]
)
stride_level.calculate(data_in_wb_bf, stride_list=reference_strides)
stride_level.signal_based_parameters_

# %%
# The speed CV is about 39.7%. We can reproduce this value directly from the
# 16 reference strides. Both feet contribute to the same estimate.
speed = reference_strides["speed_mps"]
100 * speed.std() / speed.mean()

# %%
# Comparing two harmonic ratios
# -----------------------------
# Unlike the CV calculation, both harmonic ratio calculators cut the acceleration
# signal into individual strides. They use ``start`` and ``end`` as positions within
# the supplied data. We'll give them the same strides and sampling rate and compare the vertical results.
from mobgap.secondary_outcomes import (
    HarmonicRatioFourier,
    HarmonicRatioPeakTrough,
)

stride_inputs = dict(
    stride_list=reference_strides, sampling_rate_hz=sampling_rate_hz
)
harmonic_ratio = HarmonicRatioPeakTrough(acc_columns=["acc_is", "acc_pa"])
harmonic_ratio.calculate(data_in_wb_bf, **stride_inputs)
harmonic_ratio.signal_based_parameters_

# %%
# This is the estimator used in the default collection in the next example.
# It averages normalized spectral coefficients across strides before forming a
# ratio. The Fourier variant calculates a ratio from the harmonic amplitudes of
# each stride first and then averages the ratios.
harmonic_ratio_fourier = HarmonicRatioFourier(
    acc_columns=["acc_is", "acc_pa", "acc_ml"]
)
harmonic_ratio_fourier.calculate(data_in_wb_bf, **stride_inputs)
harmonic_ratio_fourier.signal_based_parameters_

# %%
# Compare the vertical ratios. We get about 3.07 and 1.13 for the same strides.
# When reproducing a published analysis, check which definition was used.
# For the Fourier variant, each stride also needs more than 40 samples to
# resolve all 20 harmonics below the Nyquist frequency.
#
# A single turn within the bout
# -----------------------------
# The reference system also gives us the positions of two turns relative to
# the start of this WB. Let's look at the first one.
reference_turns = reference.turn_parameters.loc[wb_id]
reference_turns

# %%
# :class:`~mobgap.secondary_outcomes.TurnKinematics` calculates one set of
# parameters for the entire signal we pass in. We therefore have to cut out
# the turn ourselves. It uses the rotation about the vertical axis (``gyr_is``).
from mobgap.secondary_outcomes import TurnKinematics

first_turn = reference_turns.iloc[0]
turn_data = data_in_wb_bf.iloc[int(first_turn.start) : int(first_turn.end)]
turn_duration_s = len(turn_data) / sampling_rate_hz
turn = TurnKinematics().calculate(turn_data, sampling_rate_hz=sampling_rate_hz)
turn_duration_s, turn.signal_based_parameters_

# %%
# The slice from 659 up to, but excluding, 711 contains 52 samples at 100 Hz.
# That's 0.52 s of signal. We use the length of the actual slice here, which
# differs by one sample from the duration reported by INDIP.
#
# The peak angular velocity is about 50 degrees/s and the magnitude of the signed
# mean is about 30 degrees/s. Both are positive. We still need the reference
# table to tell us that this was a right turn.
#
# Smoothness of the whole bout
# ----------------------------
# The third value, ``turn_smoothness``, is the log dimensionless jerk (LDLJ) of
# the yaw signal during that turn. We can run the same calculation on the whole
# bout and also include the other axes and the accelerometer.
from mobgap.secondary_outcomes import LogDimensionlessJerk

log_dimensionless_jerk = LogDimensionlessJerk(
    acc_columns=acc_columns, gyr_columns=gyr_columns
)
wb_duration_s = len(data_in_wb_bf) / sampling_rate_hz
log_dimensionless_jerk.calculate(
    data_in_wb_bf, sampling_rate_hz=sampling_rate_hz
)
wb_duration_s, log_dimensionless_jerk.signal_based_parameters_

# %%
# ``jerk_gyr_is`` now covers both turns and all the walking in between. Keep the
# duration alongside each score. Even repeating exactly the same movement over
# a longer window makes LDLJ more negative.
#
# For the relative magnitude of horizontal and vertical jerk, we can use the
# acceleration signals alone. This time the common duration factor cancels.
from mobgap.secondary_outcomes import JerkRMSRatio

rms_jerk_ratio = JerkRMSRatio().calculate(
    data_in_wb_bf, sampling_rate_hz=sampling_rate_hz
)
rms_jerk_ratio.signal_based_parameters_

# %%
# Both ratios are negative here. The RMS jerk along each horizontal axis is
# smaller than the vertical RMS jerk. Equal magnitudes would give us 0 dB.
#
# In the :ref:`pipeline example <sphx_glr_auto_examples_secondary_outcomes__02_secondary_outcomes_after_pipeline.py>`
# we'll replace the reference intervals with detected bouts, strides and turns
# and collect the Series from each call in a table.
