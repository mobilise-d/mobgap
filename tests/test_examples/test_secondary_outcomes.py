import pytest


def test_secondary_outcome_calculators(snapshot):
    from examples.secondary_outcomes._01_secondary_outcome_calculators import (
        frequency_amplitude,
        harmonic_ratio,
        harmonic_ratio_fourier,
        log_dimensionless_jerk,
        reference_strides,
        regularity_symmetry,
        rms,
        rms_jerk_ratio,
        sample_entropy,
        sd_range,
        stride_level,
        turn,
    )

    for column in ("duration_s", "length_m", "speed_mps"):
        values = reference_strides[column]
        assert stride_level.signal_based_parameters_[f"cv_{column}"] == pytest.approx(
            100 * values.std() / values.mean()
        )

    snapshot.assert_match(turn.signal_based_parameters_.to_frame().T, "turn_sdmo")
    snapshot.assert_match(stride_level.signal_based_parameters_.to_frame().T, "stride_level_sdmo")
    snapshot.assert_match(rms.signal_based_parameters_.to_frame().T, "rms_sdmo")
    snapshot.assert_match(regularity_symmetry.signal_based_parameters_.to_frame().T, "regularity_symmetry_sdmo")
    snapshot.assert_match(frequency_amplitude.signal_based_parameters_.to_frame().T, "frequency_amplitude_sdmo")
    snapshot.assert_match(sample_entropy.signal_based_parameters_.to_frame().T, "sample_entropy_sdmo")
    snapshot.assert_match(harmonic_ratio.signal_based_parameters_.to_frame().T, "harmonic_ratio_sdmo")
    snapshot.assert_match(harmonic_ratio_fourier.signal_based_parameters_.to_frame().T, "harmonic_ratio_fourier_sdmo")
    snapshot.assert_match(sd_range.signal_based_parameters_.to_frame().T, "sd_range_sdmo")
    snapshot.assert_match(log_dimensionless_jerk.signal_based_parameters_.to_frame().T, "ldlj_sdmo")
    snapshot.assert_match(rms_jerk_ratio.signal_based_parameters_.to_frame().T, "rms_jerk_ratio_sdmo")


def test_secondary_outcomes_after_pipeline():
    from pandas.testing import assert_frame_equal, assert_index_equal

    from examples.secondary_outcomes._02_secondary_outcomes_after_pipeline import (
        aggregated_sdmos,
        first_signal,
        first_wb,
        per_turn_metadata,
        per_turn_sdmos,
        per_wb_sdmos,
        pipeline,
        rms,
        turn_signal,
        wb_start_s,
    )

    assert {"orientation", "correction_applied"}.issubset(pipeline.gs_list_.columns)
    assert per_wb_sdmos.columns.names == ["algorithm", "parameter"]
    assert per_turn_sdmos.columns.names == ["algorithm", "parameter"]
    assert_index_equal(per_wb_sdmos.index, pipeline.per_wb_parameters_.index)
    assert_index_equal(per_turn_sdmos.index, pipeline.raw_turn_list_.index)
    assert_frame_equal(per_turn_metadata, pipeline.raw_turn_list_)
    # This trial has detected turns extending outside accepted WBs. Keep them as complete turn windows.
    assert per_turn_metadata.loc[(1, 0), "start"] < pipeline.per_wb_parameters_.loc[1, "start"]
    assert wb_start_s == pytest.approx(0.41)
    yaw = turn_signal["gyr_is"].abs()
    assert yaw.argmax() / pipeline.datapoint.sampling_rate_hz < wb_start_s
    assert per_turn_sdmos.loc[(1, 0), ("turn", "turn_peak_ang_vel")] == pytest.approx(yaw.max())
    assert len(turn_signal) == per_turn_metadata.loc[(1, 0), "end"] - per_turn_metadata.loc[(1, 0), "start"]
    assert len(first_signal) == first_wb.end - first_wb.start
    assert per_wb_sdmos.loc[first_wb.id, ("rms", "rms_acc_is")] == pytest.approx(
        rms.signal_based_parameters_["rms_acc_is"]
    )
    assert (per_wb_sdmos["rms", "rms_acc_is"] > 0).all()
    assert (per_turn_sdmos["turn", "turn_peak_ang_vel"] > 0).all()
    assert aggregated_sdmos.columns.names == ["algorithm", "parameter"]
    assert aggregated_sdmos.loc["all_wbs", ("rms", "all__rms_acc_is__median")] == pytest.approx(
        per_wb_sdmos["rms", "rms_acc_is"].median()
    )
