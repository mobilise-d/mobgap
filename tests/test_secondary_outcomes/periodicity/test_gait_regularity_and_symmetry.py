import numpy as np
import pandas as pd
import pytest
from tpcp.testing import TestAlgorithmMixin

from mobgap.secondary_outcomes import (
    GaitRegularityAndSymmetry,
    GaitRegularityAndSymmetryTruncatedMean,
)


class TestMetaGaitRegularityAndSymmetry(TestAlgorithmMixin):
    __test__ = True
    ALGORITHM_CLASS = GaitRegularityAndSymmetry

    @pytest.fixture
    def after_action_instance(self, example_walking_bout):
        data, stride_list, turn_list, sampling_rate_hz = example_walking_bout
        return self.ALGORITHM_CLASS().calculate(data, sampling_rate_hz=sampling_rate_hz)


class TestGaitRegularityAndSymmetry:
    def test_missing_columns_returns_self(self):
        data_missing = pd.DataFrame({"acc_is": np.random.randn(100)})
        algo = GaitRegularityAndSymmetry()
        result = algo.calculate(data_missing, sampling_rate_hz=100)
        assert result is algo
        assert result.signal_based_parameters_.empty

    @pytest.mark.parametrize("calculator", [GaitRegularityAndSymmetry, GaitRegularityAndSymmetryTruncatedMean])
    @pytest.mark.parametrize("signal", [[], [1.0] * 100, [np.nan, 0.0, 1.0] * 30, [1.0, 2.0, 3.0]])
    def test_unusable_axes_return_missing_metrics(self, calculator, signal):
        data = pd.DataFrame(dict.fromkeys(["acc_is", "acc_pa", "acc_ml"], signal))
        result = calculator().calculate(data, sampling_rate_hz=100).signal_based_parameters_
        assert len(result) == 9
        assert result.isna().all()

    @pytest.mark.parametrize("error", [IndexError, ValueError])
    def test_unexpected_smoothing_error_is_propagated(self, monkeypatch, error):
        def fail(*args):
            raise error("unexpected smoothing error")

        monkeypatch.setattr(GaitRegularityAndSymmetry, "_smooth_autocovariance", fail)
        data = pd.DataFrame(dict.fromkeys(["acc_is", "acc_pa", "acc_ml"], np.arange(100)))
        with pytest.raises(error, match="unexpected smoothing error"):
            GaitRegularityAndSymmetry().calculate(data, sampling_rate_hz=100)
