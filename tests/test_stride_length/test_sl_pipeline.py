from types import SimpleNamespace

import numpy as np

from mobgap.data import LabExampleDataset
from mobgap.stride_length import SlZijlstra
from mobgap.stride_length.pipeline import SlEmulationPipeline


def _make_dp_with_all_nan_stride_lengths():
    dp = LabExampleDataset(reference_system="INDIP").get_subset(
        cohort="HA", participant_id="001", test="Test5", trial="Trial2"
    )
    ref = dp.reference_parameters_
    nan_strides = ref.stride_parameters.copy()
    nan_strides["length_m"] = np.nan
    masked_ref = ref._replace(stride_parameters=nan_strides)
    return SimpleNamespace(
        data_ss=dp.data_ss,
        sampling_rate_hz=dp.sampling_rate_hz,
        recording_metadata=dp.recording_metadata,
        participant_metadata=dp.participant_metadata,
        group_label=dp.group_label,
        reference_parameters_=masked_ref,
        reference_parameters_relative_to_wb_=dp.reference_parameters_relative_to_wb_,
    )


class TestSlEmulationPipeline:
    def test_handles_all_excluded_reference_strides(self):
        dp = _make_dp_with_all_nan_stride_lengths()
        wb_start = int(dp.reference_parameters_relative_to_wb_.wb_list["start"].iloc[0])
        first_ic = int(dp.reference_parameters_relative_to_wb_.ic_list["ic"].iloc[0])

        pipe = SlEmulationPipeline(SlZijlstra()).run(dp)

        assert not pipe.stride_length_per_sec_.empty
        assert list(pipe.stride_length_per_sec_.index.names) == ["wb_id", "sec_id"]
        assert list(pipe.stride_length_per_sec_.columns) == ["sec_start_samples", "sec_end_samples", "stride_length_m"]
        assert pipe.stride_length_per_sec_["sec_start_samples"].iloc[0] == float(wb_start + first_ic)
        assert pipe.stride_length_per_sec_["sec_end_samples"].iloc[0] == float(
            wb_start + first_ic + dp.sampling_rate_hz
        )

        assert pipe.stride_length_per_stride_.empty
        assert list(pipe.stride_length_per_stride_.index.names) == ["wb_id", "s_id"]
        assert list(pipe.stride_length_per_stride_.columns) == ["start", "end", "lr_label", "stride_length_m"]
        assert "sec_start_samples" not in pipe.stride_length_per_stride_.columns
        assert "sec_end_samples" not in pipe.stride_length_per_stride_.columns

    def test_populates_per_sec_and_per_stride_outputs(self):
        dp = LabExampleDataset(reference_system="INDIP").get_subset(
            cohort="HA", participant_id="001", test="Test5", trial="Trial2"
        )
        pipe = SlEmulationPipeline(SlZijlstra()).run(dp)

        assert list(pipe.stride_length_per_sec_.index.names) == ["wb_id", "sec_id"]
        assert list(pipe.stride_length_per_sec_.columns) == ["sec_start_samples", "sec_end_samples", "stride_length_m"]
        assert not pipe.stride_length_per_stride_.empty
        assert list(pipe.stride_length_per_stride_.columns) == ["start", "end", "lr_label", "stride_length_m"]
