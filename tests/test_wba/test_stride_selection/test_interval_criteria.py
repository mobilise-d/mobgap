import pandas as pd
import pytest

from mobgap.wba import IntervalDurationCriteria, IntervalParameterCriteria
from tests.test_wba.conftest import window


class TestIntervalParameterCriteria:
    def test_stride_length_precision_and_missing_values(self):
        rule = IntervalParameterCriteria("stride_length_m", 0.15, 0.7)
        # The nearest float32 to 0.7 lies just below the upper bound.
        strides = pd.DataFrame({"stride_length_m": [0.7]}, dtype="float32")
        assert rule.check_multiple(strides).tolist() == [True]

    @pytest.mark.parametrize("dtype", ["Float64", "object"])
    def test_missing_stride_length(self, dtype):
        rule = IntervalParameterCriteria("stride_length_m", 0.15, 0.7)
        nullable = pd.DataFrame({"stride_length_m": [0.5, pd.NA]}, dtype=dtype)
        result = rule.check_multiple(nullable)
        assert result.dtype == bool
        assert result.tolist() == [True, False]

    def test_roundoff_at_stride_length_limits(self):
        # Equal contributions from two seconds at 100 Hz.
        length = (31 * 0.14 + 31 * 0.16) / 62
        strides = pd.DataFrame({"stride_length_m": [length, 0.15 + 1e-8, 1.0 + 1e-12, 1.0 + 1e-8]})
        rule = IntervalParameterCriteria("stride_length_m", 0.15, 1.0)
        assert rule.check_multiple(strides).tolist() == [False, True, True, False]
        rule.set_params(inclusive=(True, False))
        assert rule.check_multiple(strides).tolist() == [True, True, False, False]

    @pytest.mark.parametrize(
        ("lower", "upper", "value", "result"),
        (
            (0, 1, 0.5, True),
            (0, 1, 0, False),
            (0, 1, 1, True),
            (0, 1, 1.2, False),
            (0, 1, -1, False),
            (None, 1, -1, True),
            (0, None, 1, True),
        ),
    )
    def test_check_stride(self, lower, upper, value, result):
        c = IntervalParameterCriteria("length", lower, upper)
        test_stride = pd.Series(window(0, 0, length=value))

        assert c.check(test_stride) == result

    @pytest.mark.parametrize("para_value", (-1, 0, 40, 100))
    @pytest.mark.parametrize("lower_upper", (0, 1))
    def test_inclusive(self, lower_upper, para_value):
        interval = pd.Series(window(0, 0, para=para_value))
        rule = IntervalParameterCriteria(
            "para",
            para_value if lower_upper == 0 else None,
            para_value if lower_upper == 1 else None,
            inclusive=(False, False),
        )
        # First we test that it is rejected
        assert not rule.check(interval)

        # Now we test that it is accepted
        inclusive_value = (True, False) if lower_upper == 0 else (False, True)
        rule.set_params(inclusive=inclusive_value)

        assert rule.check(interval) is True

        # Now we check that it is true if both are true
        rule.set_params(inclusive=(True, True))

        assert rule.check(interval) is True


class TestIntervalDurationCriteria:
    def test_float32_seconds_at_exclusive_minimum(self):
        intervals = pd.DataFrame({"start": [0.05], "end": [0.25]}, dtype="float32")
        rule = IntervalDurationCriteria(min_duration_s=0.2)
        assert rule.check_multiple(intervals, sampling_rate_hz=1).tolist() == [False]

    @pytest.mark.parametrize("dtype", ["int64", "float32", "float64"])
    def test_duration_precision(self, dtype):
        intervals = pd.DataFrame({"start": [0, 0], "end": [20, 21]}, dtype=dtype)
        rule = IntervalDurationCriteria(min_duration_s=0.2)
        assert rule.check_multiple(intervals, sampling_rate_hz=100).tolist() == [False, True]

    def test_roundoff_at_duration_limit(self):
        intervals = pd.DataFrame({"start": [0, 0], "end": [969, 970]})
        for rule, expected in [
            (IntervalDurationCriteria(max_duration_s=30), [True, False]),
            (IntervalDurationCriteria(min_duration_s=30), [False, True]),
        ]:
            assert rule.check_multiple(intervals, sampling_rate_hz=32.3).tolist() == expected

    @pytest.mark.parametrize(
        ("lower", "upper", "value", "result"),
        (
            (0, 1, 0.5, True),
            (0, 1, 0, False),
            (0, 1, 1, True),
            (0, 1, 1.2, False),
            (0, 1, -1, False),
            (None, 1, -1, True),
            (0, None, 1, True),
        ),
    )
    def test_check_stride(self, lower, upper, value, result):
        c = IntervalDurationCriteria(lower, upper)
        test_stride = pd.Series(window(0, value))

        assert c.check(test_stride, sampling_rate_hz=1) == result

    @pytest.mark.parametrize("duration", (1, 0, 40, 100))
    @pytest.mark.parametrize("lower_upper", (0, 1))
    def test_inclusive(self, lower_upper, duration):
        interval = pd.Series(window(0, duration))
        rule = IntervalDurationCriteria(
            duration if lower_upper == 0 else None,
            duration if lower_upper == 1 else None,
            inclusive=(False, False),
        )
        # First we test that it is rejected
        assert not rule.check(interval, sampling_rate_hz=1)

        # Now we test that it is accepted
        inclusive_value = (True, False) if lower_upper == 0 else (False, True)
        rule.set_params(inclusive=inclusive_value)

        assert rule.check(interval, sampling_rate_hz=1) is True

        # Now we check that it is true if both are true
        rule.set_params(inclusive=(True, True))

        assert rule.check(interval, sampling_rate_hz=1) is True
