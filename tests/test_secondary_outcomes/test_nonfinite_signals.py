import numpy as np
import pandas as pd
import pytest

from mobgap.secondary_outcomes import (
    HarmonicRatioFourier,
    HarmonicRatioPeakTrough,
    JerkRMSRatio,
    LogDimensionlessJerk,
    RootMeanSquare,
    SampleEntropy,
    SpectralPeakFeatures,
    StandardDeviationAndRange,
    StrideParameterCV,
    TurnKinematics,
)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_bad_sample_invalidates_only_dependent_outcomes(bad):
    t = np.arange(200) / 100
    signal = np.sin(4 * np.pi * t) + 0.4 * np.sin(6 * np.pi * t)
    data = pd.DataFrame(dict.fromkeys(["acc_is", "acc_ml", "acc_pa", "gyr_is", "gyr_ml"], signal))
    data.loc[10, ["acc_is", "gyr_ml"]] = bad
    original = data.copy()
    strides = pd.DataFrame({"start": [0, 100], "end": [100, 200]})
    for calculator, invalid, valid in [
        (RootMeanSquare(), ["rms_acc_is", "rms_gyr_ml", "rms_total_acc", "rms_ratio_acc_pa"], "rms_acc_pa"),
        (StandardDeviationAndRange(), ["sd_acc_is", "range_acc_is", "sd_gyr_ml"], "range_acc_pa"),
        (HarmonicRatioPeakTrough(), ["harmonic_ratio_acc_is"], "harmonic_ratio_acc_pa"),
        (HarmonicRatioFourier(), ["harmonic_ratio_fourier_acc_is"], "harmonic_ratio_fourier_acc_pa"),
        (LogDimensionlessJerk(), ["jerk_acc_is", "jerk_acc_norm"], "jerk_acc_pa"),
        (TurnKinematics(), ["turn_smoothness_norm"], "turn_smoothness"),
    ]:
        row = calculator.calculate(data, sampling_rate_hz=100, stride_list=strides).signal_based_parameters_
        assert row[invalid].isna().all(), row
        assert np.isfinite(row[valid])
    pd.testing.assert_frame_equal(data, original)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_yaw_invalidates_turn_velocities_and_smoothness(bad):
    data = pd.DataFrame({"gyr_is": [1.0, bad, 3.0, 4.0]})
    row = TurnKinematics().calculate(data, sampling_rate_hz=100).signal_based_parameters_
    assert len(row) == 4
    assert row.isna().all()


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_bad_horizontal_axis_leaves_other_axes_and_ratios_usable(bad):
    t = np.arange(600) / 100
    signal = np.sin(4 * np.pi * t) + 0.4 * np.sin(6 * np.pi * t)
    data = pd.DataFrame(dict.fromkeys(["acc_is", "acc_ml", "acc_pa"], signal))
    data.loc[10, "acc_ml"] = bad
    for calculator, invalid, valid in [
        (SampleEntropy(acc_columns=["acc_ml", "acc_is"]), "sample_entropy_acc_ml", "sample_entropy_acc_is"),
        (SpectralPeakFeatures(), "amplitude_ml", "amplitude_is"),
        (JerkRMSRatio(), "jerk_ratio_ml_is", "jerk_ratio_pa_is"),
    ]:
        row = calculator.calculate(data, sampling_rate_hz=100).signal_based_parameters_
        assert np.isnan(row[invalid])
        assert np.isfinite(row[valid])


def test_stride_cv_skips_missing_estimates_per_column():
    strides = pd.DataFrame({"cadence_spm": [90.0, np.nan, 110.0], "walking_speed_mps": [1.0, 2.0, 3.0]})
    row = StrideParameterCV().calculate(pd.DataFrame(), stride_list=strides).signal_based_parameters_
    assert row.cv_cadence_spm == pytest.approx(np.sqrt(200))
    assert row.cv_walking_speed_mps == pytest.approx(50)
