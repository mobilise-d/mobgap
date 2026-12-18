import warnings

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_equal
from pandas._testing import assert_series_equal

from mobgap.data_transform import HampelFilter
from mobgap.utils.interpolation import interval_mean, naive_sec_paras_to_regions, robust_step_para_to_sec
from mobgap.utils.per_second import SEC_BOUND_COLS, create_sec_grid


class TestIntervalMean:
    def test_no_samples(self):
        measurement_samples = np.array([])
        measurements = np.array([])
        interval_start_ends = np.array([[0, 2], [1, 3]])
        interval_values = interval_mean(measurement_samples, measurements, interval_start_ends)
        assert np.all(np.isnan(interval_values))
        assert len(interval_values) == len(interval_start_ends)

    def test_no_intervals(self):
        measurement_samples = np.array([0])
        measurements = np.array([1])
        interval_start_ends = np.array([])
        interval_values = interval_mean(measurement_samples, measurements, interval_start_ends)
        assert len(interval_values) == 0

    def test_measurements_match_intervals(self):
        measurement_samples = np.array([0.5, 1.5, 2.5])
        measurements = np.array([1, 2, 3])
        interval_start_ends = pd.DataFrame({"start": [0, 1, 2], "end": [1, 2, 3]}).to_numpy()
        interval_values = interval_mean(measurement_samples, measurements, interval_start_ends)
        assert_equal(interval_values, measurements)
        assert len(interval_values) == len(interval_start_ends)

    def test_no_value_in_single_interval(self):
        measurement_samples = np.array([0.5, 2.5])
        measurements = np.array([1, 3])
        interval_start_ends = np.array([[0, 1], [1, 2], [2, 3]])
        interval_values = interval_mean(measurement_samples, measurements, interval_start_ends)

        expected = np.array([1, np.nan, 3])

        assert_equal(interval_values, expected)
        assert len(interval_values) == len(interval_start_ends)

    def test_multiple_values_in_single_interval(self):
        measurement_samples = np.array([0.5, 1.5, 2.5])
        measurements = np.array([1, 2, 3])
        interval_start_ends = np.array([[0, 2], [1, 3]])
        interval_values = interval_mean(measurement_samples, measurements, interval_start_ends)

        expected = np.array([1.5, 2.5])

        assert_equal(interval_values, expected)
        assert len(interval_values) == len(interval_start_ends)

    def test_measurements_on_start_included(self):
        measurement_samples = np.array([0, 1, 2])
        measurements = np.array([1, 2, 3])
        interval_start_ends = np.array([[0, 0.5], [1, 1.5], [2, 2.5]])
        interval_values = interval_mean(measurement_samples, measurements, interval_start_ends)

        expected = np.array([1, 2, 3])

        assert_equal(interval_values, expected)
        assert len(interval_values) == len(interval_start_ends)

    def test_measurements_on_end_included(self):
        measurement_samples = np.array([1, 2, 3])
        measurements = np.array([1, 2, 3])
        interval_start_ends = np.array([[0.5, 1], [1.5, 2], [2.5, 3]])
        interval_values = interval_mean(measurement_samples, measurements, interval_start_ends)

        expected = np.array([1, 2, 3])

        assert_equal(interval_values, expected)
        assert len(interval_values) == len(interval_start_ends)

    def test_nan_measurement_is_ignored(self):
        measurement_samples = np.array([0, 1, 2])
        measurements = np.array([1, np.nan, 3])
        interval_start_ends = np.array([[0, 1], [1, 2]])
        interval_values = interval_mean(measurement_samples, measurements, interval_start_ends)

        expected = np.array([1, 3])

        assert_equal(interval_values, expected)
        assert len(interval_values) == len(interval_start_ends)


class TestRobustStepParaToSec:
    def test_fractional_rate_exact_integral_boundary_contributes_to_both_seconds(self):
        # At 32.3 Hz, sample 969 == 30 * 32.3 is an exact integral second boundary.
        # In float64, 969 / 32.3 == 30.000000000000004, which used to miss [29, 30].
        sec_grid = create_sec_grid(1002, sampling_rate_hz=32.3)
        sec_start_ends = sec_grid[list(SEC_BOUND_COLS)].to_numpy()
        ics = np.array([950, 969, 985])
        step_para = np.array([10.0, 20.0, 30.0])

        result = robust_step_para_to_sec(
            ics,
            step_para,
            sec_start_ends,
            max_interpolation_gap_s=0,
            smoothing_filter=HampelFilter(2, np.inf),
        )

        # Second 29 is [936.7, 969.0] -> contains 950 and 969 -> mean(10, 20) = 15.
        # Second 30 is [969.0, 1001.3] -> contains 969 and 985 -> mean(20, 30) = 25.
        assert result[29] == pytest.approx(15.0)
        assert result[30] == pytest.approx(25.0)

    def test_empty_and_invalid_sec_start_ends(self):
        empty_bounds = np.empty((0, 2), dtype=np.float64)
        out = robust_step_para_to_sec(np.array([0, 10]), np.array([1.0, 1.0]), empty_bounds, max_interpolation_gap_s=3)
        assert len(out) == 0

        with pytest.raises(ValueError, match="shape"):
            robust_step_para_to_sec(np.array([0, 10]), np.array([1.0, 1.0]), np.array([0.5, 1.5]), 3)

        with pytest.raises(ValueError, match="end > start"):
            robust_step_para_to_sec(np.array([0, 10]), np.array([1.0, 1.0]), np.array([[10.0, 10.0]]), 3)

        with pytest.raises(ValueError, match="finite"):
            robust_step_para_to_sec(np.array([0, 10]), np.array([1.0, 1.0]), np.array([[0.0, np.nan]]), 3)


class TestNaiveSecParasToRegions:
    def test_missing_seconds_only_affect_overlapping_regions(self):
        region_list = pd.DataFrame({"start": [0, 10, 15, 20, 30], "end": [10, 20, 25, 30, 40]})
        sec_paras = create_sec_grid(40, sampling_rate_hz=10.0).assign(
            cadence_spm=[np.nan, 60.0, np.nan, 70.0],
        )

        result = naive_sec_paras_to_regions(region_list, sec_paras)

        assert list(result.columns) == ["start", "end", "cadence_spm"]
        assert_equal(result["cadence_spm"].to_numpy(), [np.nan, 60.0, np.nan, np.nan, 70.0])

    def test_fractional_sampling_rate_keeps_valid_region_finite(self):
        region_list = pd.DataFrame({"start": [13], "end": [25]})
        sec_paras = create_sec_grid(50, sampling_rate_hz=12.5).assign(cadence_spm=[60.0] * 4)

        result = naive_sec_paras_to_regions(region_list, sec_paras)

        assert np.isfinite(result.loc[0, "cadence_spm"])

    def test_fractional_sampling_rate_preserves_constant_values(self):
        sec_paras = create_sec_grid(50, sampling_rate_hz=12.5).assign(cadence_spm=[60.0] * 4)
        region_list = pd.DataFrame({"start": [13, 26], "end": [25, 37]})

        result = naive_sec_paras_to_regions(region_list, sec_paras)

        assert_allclose(result["cadence_spm"], [60.0, 60.0])

    def test_fractional_sampling_rate_exact_nonconstant_boundary_weighting(self):
        sec_paras = create_sec_grid(50, sampling_rate_hz=12.5).assign(cadence_spm=[60.0, 120.0, 80.0, np.nan])
        region_list = pd.DataFrame({"start": [12, 0, 25], "end": [13, 12, 37]})

        result = naive_sec_paras_to_regions(region_list, sec_paras)

        # [12, 13) splits evenly across [0, 12.5) and [12.5, 25.0) -> 0.5*60 + 0.5*120 = 90.
        assert_allclose(result["cadence_spm"].to_numpy(), [90.0, 60.0, 80.0])

    @pytest.mark.parametrize("offset", [0, 1, 130, 369])
    def test_odd_and_fractional_rates_exact_second_boundaries_and_nan_isolation(self, offset):
        # Issue #306: 25 Hz with neighboring NaN second.
        sec_paras_25 = create_sec_grid(100, sampling_rate_hz=25.0).assign(v=[1.0, np.nan, 3.0, 4.0])
        sec_paras_25[["sec_start_samples", "sec_end_samples"]] += offset
        regions_25 = pd.DataFrame(
            {"start": [offset + 0, offset + 50, offset + 50], "end": [offset + 25, offset + 75, offset + 100]}
        )
        res_25 = naive_sec_paras_to_regions(regions_25, sec_paras_25)
        assert_allclose(res_25["v"].to_numpy(), [1.0, 3.0, 3.5])

        # Issue #306: 75 Hz full-range region starting at offset and ending at offset + 225.
        sec_paras_75 = create_sec_grid(225, sampling_rate_hz=75.0).assign(v=[1.0, 2.0, 3.0])
        sec_paras_75[["sec_start_samples", "sec_end_samples"]] += offset
        regions_75 = pd.DataFrame({"start": [offset, offset + 75], "end": [offset + 225, offset + 150]})
        res_75 = naive_sec_paras_to_regions(regions_75, sec_paras_75)
        assert_allclose(res_75["v"].to_numpy(), [2.0, 2.0])

        # Issue #306: 51.2 Hz starting at offset must not raise out-of-bounds.
        sec_paras_512 = create_sec_grid(256, sampling_rate_hz=51.2).assign(v=[10.0, 20.0, 30.0, 40.0, 50.0])
        sec_paras_512[["sec_start_samples", "sec_end_samples"]] += offset
        regions_512 = pd.DataFrame({"start": [offset, offset], "end": [offset + 51, offset + 256]})
        res_512 = naive_sec_paras_to_regions(regions_512, sec_paras_512)
        assert_allclose(res_512["v"].to_numpy(), [10.0, 30.0])

    def test_empty_inputs(self):
        region_list = pd.DataFrame(columns=["start", "end"])
        sec_paras = create_sec_grid(0, sampling_rate_hz=1.0).assign(value=np.array([], dtype=np.float64))
        result = naive_sec_paras_to_regions(region_list, sec_paras)
        assert result.empty
        assert result.columns.tolist() == ["start", "end", "value"]

    def test_empty_region_list(self):
        region_list = pd.DataFrame(columns=["start", "end"])
        sec_paras = create_sec_grid(1, sampling_rate_hz=1.0).assign(value=[1.0])
        result = naive_sec_paras_to_regions(region_list, sec_paras)
        assert result.empty
        assert result.columns.tolist() == ["start", "end", "value"]

    def test_empty_sec_paras(self):
        region_list = pd.DataFrame({"start": [0], "end": [1]}, index=[0])
        sec_paras = create_sec_grid(0, sampling_rate_hz=1.0).assign(value=np.array([], dtype=np.float64))
        result = naive_sec_paras_to_regions(region_list, sec_paras)
        assert result.columns.tolist() == ["start", "end", "value"]
        assert result["value"].isna().all()
        assert len(result) == len(region_list)

    def test_empty_inputs_preserve_float_metric_dtypes(self):
        empty_regions = pd.DataFrame(columns=["start", "end"])
        non_empty_regions = pd.DataFrame({"start": [0], "end": [10]}, index=[0])
        sec_non_empty = create_sec_grid(10, sampling_rate_hz=10.0).assign(
            f32=np.array([1.0], dtype=np.float32),
            nullable=pd.Series([2.0], dtype="Float64"),
        )
        sec_empty = create_sec_grid(0, sampling_rate_hz=10.0).assign(
            f32=np.array([], dtype=np.float32),
            nullable=pd.Series([], dtype="Float64"),
        )

        res_empty_regions = naive_sec_paras_to_regions(empty_regions, sec_non_empty)
        assert res_empty_regions.empty
        assert res_empty_regions["f32"].dtype == np.float32
        assert res_empty_regions["nullable"].dtype == pd.Float64Dtype()

        res_empty_sec = naive_sec_paras_to_regions(non_empty_regions, sec_empty)
        assert res_empty_sec["f32"].dtype == np.float32
        assert res_empty_sec["nullable"].dtype == pd.Float64Dtype()
        assert res_empty_sec["f32"].isna().all()
        assert res_empty_sec["nullable"].isna().all()

    def test_rejects_infinite_metric_values(self):
        sec_paras = create_sec_grid(40, sampling_rate_hz=10.0).assign(
            cadence_spm=[np.inf, 10.0, 30.0, 50.0],
            stride_length_m=[1.0, 1.1, -np.inf, 1.2],
        )
        regions = pd.DataFrame({"start": [10, 20], "end": [30, 40]})
        with pytest.raises(ValueError, match=r"infinite values.*\['cadence_spm', 'stride_length_m'\]"):
            naive_sec_paras_to_regions(regions, sec_paras)

    def test_zero_duration_region_returns_nan_without_warning(self):
        sec_paras = create_sec_grid(20, sampling_rate_hz=10.0).assign(value=[10.0, 20.0])
        region_list = pd.DataFrame({"start": [5, 0], "end": [5, 10]})

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            result = naive_sec_paras_to_regions(region_list, sec_paras)

        assert_equal(result["value"].to_numpy(), [np.nan, 10.0])

    def test_unsorted_and_overlapping_regions_preserve_order(self):
        sec_paras = create_sec_grid(30, sampling_rate_hz=10.0).assign(a=[10.0, 20.0, 30.0], b=[1.0, np.nan, 3.0])
        region_list = pd.DataFrame({"start": [20, 0, 5], "end": [30, 10, 25]}, index=["r2", "r0", "r1"])

        result = naive_sec_paras_to_regions(region_list, sec_paras)

        assert result.index.tolist() == ["r2", "r0", "r1"]
        assert_allclose(result["a"].to_numpy(), [30.0, 10.0, 20.0])
        assert_equal(result["b"].to_numpy(), [3.0, 1.0, np.nan])

    def test_rejects_out_of_bounds_gaps_and_multiple_outer_groups(self):
        sec_paras = create_sec_grid(20, sampling_rate_hz=10.0).assign(value=[1.0, 2.0])
        with pytest.raises(ValueError, match="below"):
            naive_sec_paras_to_regions(pd.DataFrame({"start": [-1], "end": [5]}), sec_paras)
        with pytest.raises(ValueError, match="above"):
            naive_sec_paras_to_regions(pd.DataFrame({"start": [5], "end": [21]}), sec_paras)

        gapped = pd.DataFrame(
            {"sec_start_samples": [0.0, 20.0], "sec_end_samples": [10.0, 30.0], "value": [1.0, 2.0]},
            index=pd.Index([0, 1], name="sec_id"),
        )
        with pytest.raises(ValueError, match="contiguous"):
            naive_sec_paras_to_regions(pd.DataFrame({"start": [0], "end": [10]}), gapped)

        multi_gs = pd.concat(
            {0: sec_paras, 1: sec_paras.assign(sec_start_samples=[20.0, 30.0], sec_end_samples=[30.0, 40.0])},
            names=["gs_id"],
        )
        with pytest.raises(ValueError, match="multiple groups"):
            naive_sec_paras_to_regions(pd.DataFrame({"start": [0], "end": [10]}), multi_gs)

    @pytest.mark.parametrize("n_values", [1, 2, 3, 10])
    def test_exact_second_interpolation(self, n_values):
        values_per_sec = 10
        starts = np.arange(n_values) * values_per_sec
        ends = starts + values_per_sec
        region_list = pd.DataFrame({"start": starts, "end": ends})
        sec_paras = create_sec_grid(n_values * values_per_sec, sampling_rate_hz=values_per_sec).assign(
            value=starts.astype(float)
        )
        result = naive_sec_paras_to_regions(region_list, sec_paras)
        assert not result.empty
        assert_series_equal(result["value"], sec_paras["value"], check_index=False)

    @pytest.mark.parametrize("n_values", [1, 2, 3, 10])
    def test_half_sec_interpolation(self, n_values):
        values_per_sec = 10
        starts = np.arange(n_values) * values_per_sec
        ends = starts + values_per_sec / 2
        region_list = pd.DataFrame({"start": starts, "end": ends})
        sec_paras = create_sec_grid(n_values * values_per_sec, sampling_rate_hz=values_per_sec).assign(
            value=starts.astype(float)
        )
        result = naive_sec_paras_to_regions(region_list, sec_paras)
        assert not result.empty
        assert_series_equal(result["value"], sec_paras["value"], check_index=False)

    @pytest.mark.parametrize("n_values", [1, 2, 3, 10])
    def test_shifted_half_sec_interpolation(self, n_values):
        values_per_sec = 10
        sec_starts = np.arange(n_values + 1) * values_per_sec
        # We can only have one less
        starts = sec_starts[:-1] + values_per_sec / 2
        ends = starts + values_per_sec
        centers = sec_starts + values_per_sec / 2
        region_list = pd.DataFrame({"start": starts, "end": ends})
        sec_paras = create_sec_grid((n_values + 1) * values_per_sec, sampling_rate_hz=values_per_sec).assign(
            value=centers.astype(float)
        )
        result = naive_sec_paras_to_regions(region_list, sec_paras)
        assert not result.empty
        assert_series_equal(result["value"], sec_paras["value"].iloc[:-1] + values_per_sec / 2, check_index=False)
