import pandas as pd
import pytest


def test_secondary_outcome_calculators(snapshot):
    from examples.secondary_outcomes._01_secondary_outcome_calculators import (
        frequency_amplitude,
        harmonic_ratio,
        harmonic_ratio_fourier,
        ldlj_acc,
        ldlj_gyr,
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
    ldlj = pd.concat([ldlj_acc.signal_based_parameters_, ldlj_gyr.signal_based_parameters_])
    snapshot.assert_match(ldlj.to_frame().T, "ldlj_sdmo")
    snapshot.assert_match(rms_jerk_ratio.signal_based_parameters_.to_frame().T, "rms_jerk_ratio_sdmo")


def test_secondary_outcomes_after_pipeline():
    from pandas.testing import assert_frame_equal, assert_index_equal

    from examples.secondary_outcomes._02_secondary_outcomes_after_pipeline import (
        aggregated_sdmos,
        custom_sdmos,
        per_turn_metadata,
        per_turn_sdmos,
        per_wb_parameters,
        per_wb_sdmos,
        pipeline,
        turns_by_wb,
        typed_wb_sdmos,
    )

    assert per_wb_sdmos.columns.names == ["algorithm", "parameter"]
    assert per_turn_sdmos.columns.names == ["algorithm", "parameter"]
    assert_index_equal(per_wb_sdmos.index, pipeline.per_wb_parameters_.index)
    assert_index_equal(per_turn_sdmos.index, pipeline.raw_turn_list_.index)
    assert_frame_equal(per_turn_metadata, pipeline.raw_turn_list_)
    for turn, signal in pipeline.iter_preprocessed_gs(intersections=per_turn_metadata):
        assert len(signal) == turn.end - turn.start
        assert per_turn_sdmos.loc[turn.id, ("turn", "turn_peak_ang_vel")] == pytest.approx(signal["gyr_is"].abs().max())
    first_wb, first_signal = next(pipeline.iter_preprocessed_gs(intersections=pipeline.per_wb_parameters_))
    assert len(first_signal) == first_wb.end - first_wb.start
    assert per_wb_sdmos.loc[first_wb.id, ("rms", "rms_acc_is")] == pytest.approx(first_signal["acc_is"].std(ddof=0))
    assert (per_wb_sdmos["rms", "rms_acc_is"] > 0).all()
    assert (per_turn_sdmos["turn", "turn_peak_ang_vel"] > 0).all()
    assert per_turn_sdmos["turn", "turn_smoothness_norm"].notna().all()
    primary = pipeline.per_wb_parameters_
    secondary = per_wb_sdmos.droplevel("algorithm", axis="columns")
    assert per_wb_parameters.columns.is_unique
    assert_index_equal(per_wb_parameters.index, primary.index)
    assert_frame_equal(per_wb_parameters[primary.columns], primary)
    assert_frame_equal(per_wb_parameters[secondary.columns], secondary, check_names=False)
    assert aggregated_sdmos.columns.nlevels == 1
    for parameter in secondary.columns:
        assert aggregated_sdmos.loc["all_wbs", f"all__{parameter}__median"] == pytest.approx(
            secondary[parameter].median(), nan_ok=True
        )
    assert "all__cadence_spm__median" not in aggregated_sdmos
    assert_frame_equal(custom_sdmos[aggregated_sdmos.columns], aggregated_sdmos)
    for parameter in secondary.columns:
        assert custom_sdmos.loc["all_wbs", f"all__{parameter}__n_not_nan"] == secondary[parameter].count()
    assert "wb_120__rms_acc_is__n_not_nan" in custom_sdmos
    assert_frame_equal(typed_wb_sdmos, per_wb_sdmos)
    assert turns_by_wb.index.names == ["wb_id", "gs_id", "turn_id"]
    for wb_id, wb in primary.iterrows():
        expected = per_turn_metadata[(per_turn_metadata.start < wb.end) & (per_turn_metadata.end > wb.start)]
        matches = turns_by_wb.loc[turns_by_wb.index.get_level_values("wb_id") == wb_id].droplevel("wb_id")
        assert_frame_equal(matches, expected)
