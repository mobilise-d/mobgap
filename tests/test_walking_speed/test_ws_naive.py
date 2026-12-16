import numpy as np
import pandas as pd
import pytest
from pandas._testing import assert_frame_equal
from tpcp.testing import TestAlgorithmMixin

from mobgap.utils.per_second import create_sec_grid
from mobgap.walking_speed import WsNaive


class TestMetaWsNaive(TestAlgorithmMixin):
    __test__ = True

    ALGORITHM_CLASS = WsNaive

    @pytest.fixture
    def after_action_instance(self):
        grid = create_sec_grid(500, sampling_rate_hz=100.0)
        return self.ALGORITHM_CLASS().calculate(
            data=pd.DataFrame(np.zeros((500, 3)), columns=["acc_x", "acc_y", "acc_z"]),
            initial_contacts=None,
            cadence_per_sec=grid.assign(cadence_spm=np.arange(0, 5, 1, dtype=float)),
            stride_length_per_sec=grid.assign(stride_length_m=np.arange(0, 5, 1, dtype=float)),
            sampling_rate_hz=100.0,
        )


class TestWsNaive:
    def test_simple(self):
        grid = create_sec_grid(5, sampling_rate_hz=1.0)
        cadence = grid.assign(cadence_spm=[120.0, 130.0, 140.0, 150.0, 160.0])
        stride_length = grid.assign(stride_length_m=[1.2, 1.3, 1.4, 1.5, 1.6])
        # Data can be empty
        data = pd.DataFrame([])
        sampling_rate_hz = 1.0

        ws_naive = WsNaive().calculate(
            data=data, cadence_per_sec=cadence, stride_length_per_sec=stride_length, sampling_rate_hz=sampling_rate_hz
        )

        expected = grid.assign(
            walking_speed_mps=cadence["cadence_spm"].to_numpy() * stride_length["stride_length_m"].to_numpy() / (60 * 2)
        )
        assert_frame_equal(ws_naive.walking_speed_per_sec_, expected)

    def test_preserves_float32_and_nullable_float64_metric_dtypes(self):
        grid = create_sec_grid(150, sampling_rate_hz=75.0)

        cad_f32 = grid.assign(cadence_spm=np.array([120.0, 60.0], dtype=np.float32))
        sl_f32 = grid.assign(stride_length_m=np.array([1.2, 1.0], dtype=np.float32))
        ws_f32 = WsNaive().calculate(
            data=pd.DataFrame([]),
            cadence_per_sec=cad_f32,
            stride_length_per_sec=sl_f32,
            sampling_rate_hz=75.0,
        )
        assert ws_f32.walking_speed_per_sec_["sec_start_samples"].dtype == np.float64
        assert ws_f32.walking_speed_per_sec_["sec_end_samples"].dtype == np.float64
        assert ws_f32.walking_speed_per_sec_["walking_speed_mps"].dtype == np.float32

        cad_nullable = grid.assign(cadence_spm=pd.Series([120.0, pd.NA], index=grid.index, dtype="Float64"))
        sl_nullable = grid.assign(stride_length_m=pd.Series([1.2, 1.0], index=grid.index, dtype="Float64"))
        ws_nullable = WsNaive().calculate(
            data=pd.DataFrame([]),
            cadence_per_sec=cad_nullable,
            stride_length_per_sec=sl_nullable,
            sampling_rate_hz=75.0,
        )
        assert ws_nullable.walking_speed_per_sec_["sec_start_samples"].dtype == np.float64
        assert ws_nullable.walking_speed_per_sec_["sec_end_samples"].dtype == np.float64
        assert ws_nullable.walking_speed_per_sec_["walking_speed_mps"].dtype == pd.Float64Dtype()
        assert ws_nullable.walking_speed_per_sec_["walking_speed_mps"].iloc[0] == pytest.approx(1.2)
        assert pd.isna(ws_nullable.walking_speed_per_sec_["walking_speed_mps"].iloc[1])

    def test_empty_aligned_inputs(self):
        grid = create_sec_grid(0, sampling_rate_hz=75.0)
        cadence = grid.assign(cadence_spm=np.array([], dtype=float))
        stride_length = grid.assign(stride_length_m=np.array([], dtype=float))

        ws_naive = WsNaive().calculate(
            data=pd.DataFrame([]),
            cadence_per_sec=cadence,
            stride_length_per_sec=stride_length,
            sampling_rate_hz=75.0,
        )

        assert_frame_equal(
            ws_naive.walking_speed_per_sec_,
            grid.assign(walking_speed_mps=np.array([], dtype=float)),
        )

    def test_rejects_mismatched_bounds_or_index(self):
        grid = create_sec_grid(150, sampling_rate_hz=75.0)
        cadence = grid.assign(cadence_spm=[100.0, 110.0])
        shifted = grid.copy()
        shifted[["sec_start_samples", "sec_end_samples"]] += 1.0
        stride_length = shifted.assign(stride_length_m=[1.1, 1.2])

        with pytest.raises(ValueError, match="bounds"):
            WsNaive().calculate(
                data=pd.DataFrame([]),
                cadence_per_sec=cadence,
                stride_length_per_sec=stride_length,
                sampling_rate_hz=75.0,
            )

        renamed = grid.rename_axis(index="other").assign(stride_length_m=[1.1, 1.2])
        with pytest.raises(ValueError, match="sec_id"):
            WsNaive().calculate(
                data=pd.DataFrame([]),
                cadence_per_sec=cadence,
                stride_length_per_sec=renamed,
                sampling_rate_hz=75.0,
            )

    @pytest.mark.parametrize("para", ["cadence_per_sec", "stride_length_per_sec"])
    def test_requires_cadence_and_sl(self, para):
        grid = create_sec_grid(5, sampling_rate_hz=1.0)
        cadence = grid.assign(cadence_spm=[120.0, 130.0, 140.0, 150.0, 160.0])
        stride_length = grid.assign(stride_length_m=[1.2, 1.3, 1.4, 1.5, 1.6])
        data = pd.DataFrame([])
        sampling_rate_hz = 1.0

        if para == "cadence_per_sec":
            cadence = None
        else:
            stride_length = None

        with pytest.raises(ValueError):
            WsNaive().calculate(
                data=data,
                cadence_per_sec=cadence,
                stride_length_per_sec=stride_length,
                sampling_rate_hz=sampling_rate_hz,
            )
