import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_equal
from pandas._testing import assert_series_equal

from mobgap.utils.conversions import as_samples
from mobgap.utils.interpolation import interval_mean, naive_sec_paras_to_regions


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


class TestNaiveSecParasToRegions:
    def test_missing_seconds_only_affect_overlapping_regions(self):
        region_list = pd.DataFrame({"start": [0, 10, 15, 20, 30], "end": [10, 20, 25, 30, 40]})
        sec_paras = pd.DataFrame(
            {
                "sec_center_samples": [5, 15, 25, 35],
                "cadence_spm": [np.nan, 60.0, np.nan, 70.0],
            }
        ).set_index("sec_center_samples")

        result = naive_sec_paras_to_regions(region_list, sec_paras, sampling_rate_hz=10)

        assert_equal(result["cadence_spm"].to_numpy(), [np.nan, 60.0, np.nan, np.nan, 70.0])

    def test_fractional_sampling_rate_keeps_valid_region_finite(self):
        region_list = pd.DataFrame({"start": [13], "end": [25]})
        sec_paras = pd.DataFrame({"sec_center_samples": [6, 19, 31, 44], "cadence_spm": [60.0] * 4}).set_index(
            "sec_center_samples"
        )

        result = naive_sec_paras_to_regions(region_list, sec_paras, sampling_rate_hz=12.5)

        assert np.isfinite(result.loc[0, "cadence_spm"])

    def test_fractional_sampling_rate_preserves_constant_values(self):
        sec_paras = pd.DataFrame({"sec_center_samples": [6, 19, 31, 44], "cadence_spm": [60.0] * 4}).set_index(
            "sec_center_samples"
        )
        region_list = pd.DataFrame({"start": [13, 26], "end": [25, 37]})

        result = naive_sec_paras_to_regions(region_list, sec_paras, sampling_rate_hz=12.5)

        assert_allclose(result["cadence_spm"], [60.0, 60.0])

    def test_empty_inputs(self):
        region_list = pd.DataFrame(columns=["start", "end"])
        sec_paras = pd.DataFrame(columns=["sec_center_samples", "value"]).set_index("sec_center_samples")
        result = naive_sec_paras_to_regions(region_list, sec_paras, sampling_rate_hz=1)
        assert result.empty
        assert result.columns.tolist() == ["start", "end", "value"]

    def test_empty_region_list(self):
        region_list = pd.DataFrame(columns=["start", "end"])
        sec_paras = pd.DataFrame({"sec_center_samples": [0.5], "value": [1]}, index=[0]).set_index("sec_center_samples")
        result = naive_sec_paras_to_regions(region_list, sec_paras, sampling_rate_hz=1)
        assert result.empty
        assert result.columns.tolist() == ["start", "end", "value"]

    def test_empty_sec_paras(self):
        region_list = pd.DataFrame({"start": [0], "end": [1]}, index=[0])
        sec_paras = pd.DataFrame(columns=["sec_center_samples", "value"]).set_index("sec_center_samples")
        result = naive_sec_paras_to_regions(region_list, sec_paras, sampling_rate_hz=1)
        assert result["value"].isna().all()
        assert len(result) == len(region_list)

    @pytest.mark.parametrize("n_values", [1, 2, 3, 10])
    def test_exact_second_interpolation(self, n_values):
        values_per_sec = 10
        starts = np.arange(n_values) * values_per_sec
        ends = starts + values_per_sec
        centers = starts + values_per_sec / 2
        region_list = pd.DataFrame({"start": starts, "end": ends})
        sec_paras = pd.DataFrame({"sec_center_samples": centers, "value": starts.astype(float)}).set_index(
            "sec_center_samples"
        )
        result = naive_sec_paras_to_regions(region_list, sec_paras, sampling_rate_hz=values_per_sec)
        assert not result.empty
        assert_series_equal(result["value"], sec_paras["value"], check_index=False)

    @pytest.mark.parametrize("n_values", [1, 2, 3, 10])
    def test_half_sec_interpolation(self, n_values):
        values_per_sec = 10
        starts = np.arange(n_values) * values_per_sec
        ends = starts + values_per_sec / 2
        centers = starts + values_per_sec / 2
        region_list = pd.DataFrame({"start": starts, "end": ends})
        sec_paras = pd.DataFrame({"sec_center_samples": centers, "value": starts.astype(float)}).set_index(
            "sec_center_samples"
        )
        result = naive_sec_paras_to_regions(region_list, sec_paras, sampling_rate_hz=values_per_sec)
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
        sec_paras = pd.DataFrame({"sec_center_samples": centers, "value": centers.astype(float)}).set_index(
            "sec_center_samples"
        )
        result = naive_sec_paras_to_regions(region_list, sec_paras, sampling_rate_hz=values_per_sec)
        assert not result.empty
        assert_series_equal(result["value"], sec_paras["value"].iloc[:-1] + values_per_sec / 2, check_index=False)


def _mean_per_sample(values, regions, start, sampling_rate_hz):
    """Mean of the per-second values over each region, with every sample covering the interval [s, s + 1).

    A sample that straddles a second boundary at a fractional boundary counts for both seconds with its overlap.
    """
    out = []
    for region_start, region_end in regions:
        weights = np.zeros(len(values))
        for sample in range(region_start, region_end):
            for sec in range(len(values)):
                sec_start = start + sec * sampling_rate_hz
                weights[sec] += max(0, min(sample + 1, sec_start + sampling_rate_hz) - max(sample, sec_start))
        used = weights > 0
        out.append(np.sum(weights[used] * values[used]) / weights.sum())
    return np.array(out)


class TestNaiveSecParasToRegionsSecondBoundaries:
    """Integer ``sec_center_samples`` as written by ``as_samples`` (rounded half to even) at any sampling rate.

    The regions start and end on second boundaries, so that each sample belongs to exactly one second.
    """

    @staticmethod
    def _run(values, regions, start, fs):
        values = np.asarray(values, dtype=float)
        # The centers are rounded per second, and the offset is added afterwards (as in ``create_aggregate_df``).
        centers = start + as_samples(np.arange(len(values)) + 0.5, fs)
        sec_paras = pd.DataFrame({"v": values}, index=pd.Index(centers, name="sec_center_samples"))
        # The regions start and end on the samples at or before the second boundaries.
        bounds = [(start + int(a * fs), start + int(b * fs)) for a, b in regions]
        region_list = pd.DataFrame(bounds, columns=["start", "end"])
        result = naive_sec_paras_to_regions(region_list, sec_paras, sampling_rate_hz=fs)["v"].to_numpy()
        return result, _mean_per_sample(values, bounds, start, fs)

    @pytest.mark.parametrize("fs", [12.5, 25, 33.3, 51.2, 75, 100, 148.148])
    @pytest.mark.parametrize("start", [130, 131, 16347])
    @pytest.mark.parametrize(
        ("values", "regions"),
        [
            pytest.param([1, 2, np.nan, 4, 5, 6], [(0, 2), (2, 4), (4, 6)], id="nan_neighbor"),
            pytest.param([80, 100, 90, 130, 85, 120], [(0, 2), (2, 4), (4, 6)], id="different_neighbors"),
            pytest.param([80, 100, 90, 130, 85, 120], [(0, 2)], id="starts_with_first_second"),
            pytest.param([80, 100, 90, 130, 85, 120], [(4, 6)], id="ends_with_last_second"),
            pytest.param([95.0], [(0, 0.48)], id="single_second"),
            pytest.param([1, np.nan], [(0, 0.48)], id="single_second_with_nan_next"),
        ],
    )
    def test_matches_mean_per_sample(self, fs, start, values, regions):
        result, expected = self._run(values, regions, start, fs)

        assert_allclose(result, expected)

    @pytest.mark.parametrize(("fs", "second_start"), [(25, 1013), (100, 1013)])
    def test_two_gait_sequences_in_one_table(self, fs, second_start):
        values = np.array([1.0, 2, 3, 10, 20, 30])
        starts = [0, 0, 0, second_start, second_start, second_start]
        centers = np.array(starts) + as_samples(np.array([0, 1, 2, 0, 1, 2]) + 0.5, fs)
        sec_paras = pd.DataFrame({"v": values}, index=pd.Index(centers, name="sec_center_samples"))
        bounds = [(int(fs), int(2 * fs))] + [
            (second_start + int(i * fs), second_start + int((i + 1) * fs)) for i in range(3)
        ]
        region_list = pd.DataFrame(bounds, columns=["start", "end"])

        result = naive_sec_paras_to_regions(region_list, sec_paras, sampling_rate_hz=fs)["v"].to_numpy()

        assert_allclose(result, [2, 10, 20, 30])
