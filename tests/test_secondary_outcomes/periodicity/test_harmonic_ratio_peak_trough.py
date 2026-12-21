import numpy as np
import pandas as pd
import pytest
from tpcp.testing import TestAlgorithmMixin

from mobgap.secondary_outcomes import (
    HarmonicRatioPeakTrough,
)


class TestMetaHarmonicRatioPeakTrough(TestAlgorithmMixin):
    __test__ = True
    ALGORITHM_CLASS = HarmonicRatioPeakTrough

    @pytest.fixture
    def after_action_instance(self, example_walking_bout):
        data, stride_list, turn_list, sampling_rate_hz = example_walking_bout
        return self.ALGORITHM_CLASS(acc_columns=["acc_is"]).calculate(
            data, stride_list=stride_list, sampling_rate_hz=sampling_rate_hz
        )


class TestHarmonicRatioPeakTrough:
    @pytest.mark.parametrize("offset, accepted", [(1e-12, True), (1e-8, False)])
    def test_trough_at_frequency_cutoff(self, offset, accepted):
        values = np.array([1.0, 0.1, 1.0])
        frequencies = np.array([0.0, 0.25 - offset, 0.5])
        harmonics = HarmonicRatioPeakTrough._extract_harmonics(values, frequencies, 1.0, is_ml=False)
        assert np.isfinite(harmonics[0]) == accepted

    def test_sampling_rate_precision_at_harmonic_edge(self):
        data = pd.DataFrame({"acc_is": np.cos(6 * np.pi * np.arange(192) / 192)})
        strides = pd.DataFrame({"start": [0], "end": [192]})
        ratios = [
            HarmonicRatioPeakTrough(acc_columns=["acc_is"])
            .calculate(data, stride_list=strides, sampling_rate_hz=rate)
            .signal_based_parameters_.iloc[0]
            for rate in (100.0, np.float32(100))
        ]
        assert ratios[0] == ratios[1]

    def test_peak_at_harmonic_window_edge(self):
        values, frequencies = HarmonicRatioPeakTrough._compute_fft_spectrum(np.zeros(96), 100)
        f1 = 1 / (96 / 100)
        # Bin 64 is exactly 3*f1, at the lower edge of the fourth harmonic's window.
        values[64] = 1
        harmonics = HarmonicRatioPeakTrough._extract_harmonics(values, frequencies, f1, is_ml=False)
        assert harmonics[3] == 1

    def test_empty_stride_list_returns_self(self):
        algo = HarmonicRatioPeakTrough(acc_columns=["acc_is"])
        result = algo.calculate(
            pd.DataFrame({"acc_is": np.zeros(100)}), stride_list=pd.DataFrame(), sampling_rate_hz=100
        )
        assert result is algo
        assert result.signal_based_parameters_.empty

    def test_each_supplied_stride_uses_its_exact_half_open_interval(self):
        offset = 23
        phase = np.arange(100) / 100
        stride = np.sin(4 * np.pi * phase) + 0.4 * np.sin(6 * np.pi * phase)
        data = pd.DataFrame({"acc_is": np.r_[np.full(offset, np.nan), stride, np.full(20, np.nan)]})
        strides = pd.DataFrame({"start": [offset], "end": [offset + 100]})
        row = (
            HarmonicRatioPeakTrough(acc_columns=["acc_is"])
            .calculate(data, stride_list=strides, sampling_rate_hz=100)
            .signal_based_parameters_
        )
        # Frozen coefficient-extraction result from the original audit, without endpoint adjustment.
        assert row.harmonic_ratio_acc_is == pytest.approx(25.195295004095286)

    @pytest.mark.parametrize("value,length", [(9.81, 100), (0.1, 73)])
    def test_constant_stride_has_no_harmonic_ratio(self, value, length):
        data = pd.DataFrame({"acc_is": np.full(length, value)})
        strides = pd.DataFrame({"start": [0], "end": [length]})
        calc = HarmonicRatioPeakTrough(acc_columns=["acc_is"])
        row = calc.calculate(data, stride_list=strides, sampling_rate_hz=100).signal_based_parameters_
        assert np.isnan(row.harmonic_ratio_acc_is)

    @pytest.mark.parametrize("start,end", [(5, 5), (10, 5), (-1, 10), (90, 101), (100, 110), (1.5, 10), (None, 10)])
    def test_invalid_stride_identifies_row_and_required_bounds(self, start, end):
        data = pd.DataFrame({"acc_is": np.zeros(100)})
        strides = pd.DataFrame({"start": [0, start], "end": [50, end]}, index=["valid", "bad"], dtype=object)
        calc = HarmonicRatioPeakTrough(acc_columns=["acc_is"])
        with pytest.raises(ValueError, match="bad.*0 <= start < end <= 100"):
            calc.calculate(data, stride_list=strides, sampling_rate_hz=100)
