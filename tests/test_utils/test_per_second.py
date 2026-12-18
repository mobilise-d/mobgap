import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from pandas.testing import assert_frame_equal, assert_index_equal, assert_series_equal

from mobgap.utils.per_second import (
    SEC_BOUND_COLS,
    combine_sec_parameters,
    create_sec_grid,
    sec_id_to_center_samples,
    validate_sec_bounds,
)


class TestCreateSecGrid:
    @pytest.mark.parametrize(
        ("n_samples", "fs", "expected_starts", "expected_ends"),
        [
            (0, 100.0, [], []),
            (100, 100.0, [0.0], [100.0]),
            (101, 100.0, [0.0, 100.0], [100.0, 200.0]),
            (75, 75.0, [0.0], [75.0]),
            (151, 75.0, [0.0, 75.0, 150.0], [75.0, 150.0, 225.0]),
            (256, 51.2, [0.0, 51.2, 102.4, 153.6, 204.8], [51.2, 102.4, 153.6, 204.8, 256.0]),
            (50, 12.5, [0.0, 12.5, 25.0, 37.5], [12.5, 25.0, 37.5, 50.0]),
        ],
    )
    def test_exact_bounds_and_shared_edges(self, n_samples, fs, expected_starts, expected_ends):
        grid = create_sec_grid(n_samples, sampling_rate_hz=fs)

        assert list(grid.columns) == list(SEC_BOUND_COLS)
        assert grid.index.name == "sec_id"
        assert grid.index.dtype == np.int64
        assert grid["sec_start_samples"].dtype == np.float64
        assert grid["sec_end_samples"].dtype == np.float64
        assert_allclose(grid["sec_start_samples"].to_numpy(), expected_starts, rtol=0, atol=1e-12)
        assert_allclose(grid["sec_end_samples"].to_numpy(), expected_ends, rtol=0, atol=1e-12)
        if len(grid) > 1:
            assert_array_equal(grid["sec_start_samples"].to_numpy()[1:], grid["sec_end_samples"].to_numpy()[:-1])

    def test_exact_multiple_division_overshoot_does_not_add_extra_second(self):
        # 969 / 32.3 == 30.000000000000004 and 30 * 32.3 == 968.9999999999999 in IEEE 754 float64.
        grid = create_sec_grid(969, sampling_rate_hz=32.3)

        assert len(grid) == 30
        assert grid["sec_start_samples"].iloc[0] == 0.0
        assert grid["sec_end_samples"].iloc[-1] == 969.0
        assert_array_equal(grid["sec_start_samples"].to_numpy()[1:], grid["sec_end_samples"].to_numpy()[:-1])

    def test_interior_integral_edge_is_snapped_without_nan_leakage(self):
        from mobgap.utils.interpolation import naive_sec_paras_to_regions

        # Inside a 1000-sample recording at 32.3 Hz, edge 30 is mathematically 969 (not 968.9999999999999).
        grid = create_sec_grid(1000, sampling_rate_hz=32.3)

        assert len(grid) == 31
        assert grid.loc[29, "sec_end_samples"] == 969.0
        assert grid.loc[30, "sec_start_samples"] == 969.0
        assert grid.loc[0, "sec_end_samples"] == pytest.approx(32.3, rel=0, abs=1e-12)

        vals = np.full(len(grid), 100.0, dtype=np.float64)
        vals[30] = np.nan
        sec_paras = grid.assign(cadence_spm=vals)
        regions = pd.DataFrame({"start": [940, 969, 940], "end": [969, 990, 970]})

        mapped = naive_sec_paras_to_regions(regions, sec_paras)

        assert mapped.loc[0, "cadence_spm"] == 100.0
        assert np.isnan(mapped.loc[1, "cadence_spm"])
        assert np.isnan(mapped.loc[2, "cadence_spm"])

    @pytest.mark.parametrize(
        ("bad_n", "exc_type"), [(-1, ValueError), (1.5, TypeError), (True, TypeError), ("10", TypeError)]
    )
    def test_invalid_n_samples_raises(self, bad_n, exc_type):
        with pytest.raises(exc_type, match="n_samples"):
            create_sec_grid(bad_n, sampling_rate_hz=100.0)

    @pytest.mark.parametrize(
        ("bad_fs", "exc_type"),
        [(0.0, ValueError), (-50.0, ValueError), (np.nan, ValueError), (np.inf, ValueError), (True, TypeError)],
    )
    def test_invalid_sampling_rate_raises(self, bad_fs, exc_type):
        with pytest.raises(exc_type, match="sampling_rate_hz"):
            create_sec_grid(100, sampling_rate_hz=bad_fs)


class TestSecIdToCenterSamples:
    def test_scalar_and_array_and_pandas_containers(self):
        assert sec_id_to_center_samples(0, sampling_rate_hz=75.0) == 37.5
        assert sec_id_to_center_samples(1, sampling_rate_hz=75.0, offset_samples=369) == 481.5

        arr_out = sec_id_to_center_samples([0, 1, 2], sampling_rate_hz=51.2, offset_samples=254.0)
        assert isinstance(arr_out, np.ndarray)
        assert arr_out.dtype == np.float64
        assert_allclose(arr_out, [279.6, 330.8, 382.0], rtol=0, atol=1e-12)

        idx_in = pd.Index([0, 1, 2], name="sec_id")
        idx_out = sec_id_to_center_samples(idx_in, sampling_rate_hz=25.0)
        assert_index_equal(idx_out, pd.Index([12.5, 37.5, 62.5], name="sec_center_samples", dtype=np.float64))

        ser_in = pd.Series([0, 1], index=["a", "b"])
        ser_out = sec_id_to_center_samples(ser_in, sampling_rate_hz=12.5, offset_samples=10.0)
        assert_series_equal(
            ser_out,
            pd.Series([16.25, 28.75], index=["a", "b"], name="sec_center_samples", dtype=np.float64),
        )

    def test_empty_sequences_return_empty_float64_array(self):
        for empty_seq in ([], ()):
            out = sec_id_to_center_samples(empty_seq, sampling_rate_hz=75.0)
            assert isinstance(out, np.ndarray)
            assert out.dtype == np.float64
            assert len(out) == 0

        empty_idx = pd.Index([], dtype=np.int64, name="sec_id")
        idx_out = sec_id_to_center_samples(empty_idx, sampling_rate_hz=75.0)
        assert_index_equal(idx_out, pd.Index([], name="sec_center_samples", dtype=np.float64))

    def test_rejects_multiindex_and_non_integer_or_negative_inputs(self):
        mi = pd.MultiIndex.from_tuples([(0, 0), (0, 1), (1, 0)], names=["gs_id", "sec_id"])
        with pytest.raises(TypeError, match="MultiIndex"):
            sec_id_to_center_samples(mi, sampling_rate_hz=75.0)

        with pytest.raises(ValueError, match="integer"):
            sec_id_to_center_samples(np.array([0.5, 1.5]), sampling_rate_hz=75.0)

        with pytest.raises(ValueError, match="integer"):
            sec_id_to_center_samples(pd.Index(["a", "b"], name="sec_id"), sampling_rate_hz=75.0)

        with pytest.raises(ValueError, match="non-negative"):
            sec_id_to_center_samples(-1, sampling_rate_hz=75.0)

        with pytest.raises(ValueError, match="non-negative"):
            sec_id_to_center_samples([0, -1], sampling_rate_hz=75.0)

        with pytest.raises(ValueError, match="non-negative"):
            sec_id_to_center_samples(pd.Index([0, -2], name="sec_id"), sampling_rate_hz=75.0)

        with pytest.raises(TypeError, match="bool"):
            sec_id_to_center_samples(True, sampling_rate_hz=75.0)


class TestCombineSecParameters:
    def test_combines_aligned_frames_with_single_bounds_pair(self):
        grid = create_sec_grid(225, sampling_rate_hz=75.0)
        cad = grid.assign(cadence_spm=[100.0, 105.0, np.nan])
        sl = grid.assign(stride_length_m=[1.1, 1.2, 1.3])
        ws = grid.assign(walking_speed_mps=[0.9, 1.05, np.nan])

        combined = combine_sec_parameters(cad, sl, ws)

        expected = grid.assign(
            cadence_spm=[100.0, 105.0, np.nan],
            stride_length_m=[1.1, 1.2, 1.3],
            walking_speed_mps=[0.9, 1.05, np.nan],
        )
        assert_frame_equal(combined, expected)

    def test_combines_empty_aligned_frames(self):
        grid = create_sec_grid(0, sampling_rate_hz=75.0)
        cad = grid.assign(cadence_spm=np.array([], dtype=np.float64))
        sl = grid.assign(stride_length_m=np.array([], dtype=np.float64))

        combined = combine_sec_parameters(cad, sl)

        assert combined.empty
        assert list(combined.columns) == ["sec_start_samples", "sec_end_samples", "cadence_spm", "stride_length_m"]
        assert combined.index.name == "sec_id"

    def test_rejects_mismatched_index_names_labels_bounds_and_duplicate_columns(self):
        grid = create_sec_grid(150, sampling_rate_hz=75.0)
        cad = grid.assign(cadence_spm=[100.0, 105.0])

        wrong_name = grid.rename_axis(index="other_id").assign(stride_length_m=[1.1, 1.2])
        with pytest.raises(ValueError, match="sec_id"):
            combine_sec_parameters(cad, wrong_name)

        reordered = grid.iloc[::-1].assign(stride_length_m=[1.2, 1.1])
        with pytest.raises(ValueError, match="identical index labels and row order"):
            combine_sec_parameters(cad, reordered)

        shifted_bounds = grid.copy()
        shifted_bounds["sec_end_samples"] += 1.0
        with pytest.raises(ValueError, match="bounds"):
            combine_sec_parameters(cad, shifted_bounds.assign(stride_length_m=[1.1, 1.2]))

        dup_metric = grid.assign(cadence_spm=[100.0, 105.0])
        with pytest.raises(ValueError, match="Duplicate parameter columns"):
            combine_sec_parameters(cad, dup_metric)

    def test_validate_sec_bounds_checks_invariants(self):
        grid = create_sec_grid(150, sampling_rate_hz=75.0)
        bad_width = grid.copy()
        bad_width.loc[0, "sec_end_samples"] = bad_width.loc[0, "sec_start_samples"]
        with pytest.raises(ValueError, match="sec_end_samples > sec_start_samples"):
            validate_sec_bounds(bad_width)

        nan_bounds = grid.copy()
        nan_bounds.loc[0, "sec_start_samples"] = np.nan
        with pytest.raises(ValueError, match="finite"):
            validate_sec_bounds(nan_bounds)

        str_sec_id = grid.copy()
        str_sec_id.index = pd.Index(["a", "b"], name="sec_id")
        with pytest.raises(ValueError, match="integer"):
            validate_sec_bounds(str_sec_id)
        with pytest.raises(ValueError, match="integer"):
            combine_sec_parameters(str_sec_id)

        neg_sec_id = grid.copy()
        neg_sec_id.index = pd.Index([-1, 0], name="sec_id")
        with pytest.raises(ValueError, match="non-negative"):
            validate_sec_bounds(neg_sec_id)

        float_sec_id = grid.copy()
        float_sec_id.index = pd.Index([0.0, 1.0], name="sec_id")
        with pytest.raises(ValueError, match="integer"):
            validate_sec_bounds(float_sec_id)

        nullable_na_sec_id = grid.copy()
        nullable_na_sec_id.index = pd.Index([0, pd.NA], dtype="Int64", name="sec_id")
        with pytest.raises(ValueError, match="integer"):
            validate_sec_bounds(nullable_na_sec_id)
