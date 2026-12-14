import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from mobgap.wba import IntervalParameterCriteria, MaxBreakCriteria, NStridesCriteria, StrideSelection, WbAssembly
from tests.test_wba.conftest import window


def naive_stride_list(start, stop, duration, foot=None, **paras):
    """A window list full of identical strides."""
    x = np.arange(start, stop + duration, duration, dtype="int64")
    start_end = zip(x[:-1], x[1:])

    return pd.DataFrame.from_records(
        [window(start=s, end=e, foot=foot, duration=duration, **paras) for i, (s, e) in enumerate(start_end)]
    ).set_index("s_id")


@pytest.mark.parametrize("consider_end_as_break", [True, False])
def test_simple_single_wb(consider_end_as_break):
    """Simple single WB test.

    Scenario:
        - Break at the beginning gait, break
        - No left right foot

    Rules:
        - BreakCriterium
        - MinStride Inclusion Rule

    """
    wb_start_time = 5
    n_strides = 10
    strides = pd.DataFrame.from_records(
        [window(wb_start_time + i, wb_start_time + i + 1) for i in range(n_strides)]
    ).set_index("s_id")
    rules = [
        ("break", MaxBreakCriteria(3, consider_end_as_break=consider_end_as_break)),
        ("n_strides", NStridesCriteria(4)),
    ]

    wba = WbAssembly(rules)
    wba.assemble(strides, sampling_rate_hz=1)

    assert len(wba.wbs_) == 1
    single_wb = next(iter(wba.wbs_.values()))
    single_wb_id = next(iter(wba.wbs_.keys()))
    assert len(single_wb) == n_strides
    assert_frame_equal(single_wb, strides)

    assert len(wba.excluded_stride_list_) == 0
    assert len(wba.excluded_wbs_) == 0
    assert len(wba.exclusion_reasons_) == 0
    assert len(wba.termination_reasons_) == 1

    assert wba.termination_reasons_.loc[single_wb_id, "rule_name"] == (
        "break" if consider_end_as_break else "end_of_list"
    )


@pytest.mark.parametrize("consider_end_as_break", [True, False])
def test_simple_break_center(consider_end_as_break):
    """Test gait sequence with a break in the center.

    Scenario:
        - long gait sequence with a break in the center
        - no left right

    Rules:
        - BreakCriterium
        - MinStride Inclusion Rule

    Outcome:
        - Two WBs (one for one after the break)
        - no strides discarded
    """
    wb_start_time = 5
    n_strides = 20
    strides = pd.DataFrame.from_records(
        [window(wb_start_time + i, wb_start_time + i + 1) for i in range(n_strides)]
    ).set_index("s_id")
    strides = strides.drop(strides.index[7:11])
    rules = [
        ("break", MaxBreakCriteria(3, consider_end_as_break=consider_end_as_break)),
        ("n_strides", NStridesCriteria(4)),
    ]

    wba = WbAssembly(rules)
    wba.assemble(strides, sampling_rate_hz=1)

    assert len(wba.excluded_wbs_) == 0
    assert len(wba.excluded_stride_list_) == 0
    assert len(wba.termination_reasons_) == 2
    assert len(wba.exclusion_reasons_) == 0

    assert len(wba.wbs_) == 2
    wbs = list(wba.wbs_.values())
    wb_ids = list(wba.wbs_.keys())
    assert wbs[0].iloc[0]["start"] == wb_start_time
    assert wbs[0].iloc[-1]["end"] == wb_start_time + 7
    assert wba.termination_reasons_.loc[wb_ids[0], "rule_name"] == "break"
    assert_frame_equal(wbs[0], strides.iloc[:7])

    assert wbs[1].iloc[0]["start"] == 16
    assert wbs[1].iloc[-1]["end"] == wb_start_time + n_strides
    assert_frame_equal(wbs[1], strides.iloc[7:])
    assert wba.termination_reasons_.loc[wb_ids[1], "rule_name"] == ("break" if consider_end_as_break else "end_of_list")


def test_full_complicated_example(snapshot):
    stride_list = [
        naive_stride_list(0, 5000, 100, foot="left"),
        naive_stride_list(50, 5050, 100, foot="right"),
        naive_stride_list(5000, 6020, 60, foot="left"),
        naive_stride_list(5050, 6070, 60, foot="right"),
        naive_stride_list(6020, 8000, 90, foot="left"),
        naive_stride_list(6070, 8050, 90, foot="right"),
    ]

    stride_list = pd.concat(stride_list).sort_values("start")
    # We want to have predictable ids
    stride_list = stride_list.reset_index(drop=True).rename_axis(index="s_id")
    # We add some additional parameters, we can use to filter later on.
    large_sl_ids = [10, 11, 12, 13, 14, 18, 19, 20, 21, 56, 90, 91, 121, 122, 176]
    stride_list["stride_length"] = 1
    stride_list.loc[stride_list.index[large_sl_ids], "stride_length"] = 2

    rules = [
        (
            "sl_thres",
            IntervalParameterCriteria("stride_length", lower_threshold=0.5, upper_threshold=1.5),
        )
    ]

    ss = StrideSelection(rules)
    ss.filter(stride_list, sampling_rate_hz=1)

    filtered_stride_list = ss.filtered_stride_list_

    rules = [
        (
            "max_break",
            MaxBreakCriteria(max_break_s=10, remove_last_ic="per_foot", consider_end_as_break=True),
        ),
        ("min_strides", NStridesCriteria(min_strides=5)),
    ]

    wb_assembly = WbAssembly(rules)
    wb_assembly.assemble(filtered_stride_list, sampling_rate_hz=1)

    snapshot.assert_match(wb_assembly.annotated_stride_list_, "wba")
    snapshot.assert_match(ss.filtered_stride_list_, "stride_selection")


def test_n_initial_contacts():
    wb_start_time = 5
    n_strides = 20
    strides = pd.DataFrame.from_records(
        [window(wb_start_time + i, wb_start_time + i + 1) for i in range(n_strides)]
    ).set_index("s_id")
    strides = strides.drop(strides.index[7:11])

    # WB 1: 5-12, WB 2: 16-25
    raw_initial_contacts = pd.DataFrame({"ic": [0, 1, 2, 3, 5, 6, 7, 8, 9, 16, 17, 18]})
    rules = [
        ("break", MaxBreakCriteria(3, consider_end_as_break=True)),
        ("n_strides", NStridesCriteria(4)),
    ]

    wba = WbAssembly(rules)
    wba.assemble(strides, raw_initial_contacts=raw_initial_contacts, sampling_rate_hz=1)
    assert len(wba.wbs_) == 2
    assert_series_equal(
        wba.wb_meta_parameters_["n_raw_initial_contacts"],
        pd.Series([5, 3], index=wba.wb_meta_parameters_.index, name="n_raw_initial_contacts", dtype="Int64"),
    )


def test_turns_in_final_walking_bouts():
    strides = pd.concat([naive_stride_list(5, 12, 1), naive_stride_list(16, 25, 1)])
    rules = [("break", MaxBreakCriteria(3, consider_end_as_break=False))]
    # Only the first two turns are contained in [5, 12]. The others touch or cross a WB boundary.
    turns = pd.DataFrame({"start": [5, 8, 12, 14, 4, 10, 15, 23], "end": [7, 12, 13, 16, 6, 18, 19, 26]})
    wba = WbAssembly(rules).assemble(strides, raw_turn_list=turns, sampling_rate_hz=1)
    assert wba.wb_meta_parameters_["n_turns"].tolist() == [2, 0]

    wba.assemble(strides, raw_turn_list=pd.DataFrame(), sampling_rate_hz=1)
    assert wba.wb_meta_parameters_["n_turns"].tolist() == [0, 0]

    wba.assemble(strides, sampling_rate_hz=1)
    assert "n_turns" not in wba.wb_meta_parameters_


def test_turning_percentage_includes_partial_turns_and_counts_overlapping_time_once():
    strides = pd.DataFrame([window(5.5, 15.5)]).set_index("s_id")
    turns = pd.DataFrame({"start": [14, 4, 6, 14], "end": [15.5, 7, 9, 15.5]})
    params = WbAssembly(None).assemble(strides, raw_turn_list=turns, sampling_rate_hz=1).wb_meta_parameters_
    # The union covers 5.5 to 9 and 14 to 15.5, or five of ten seconds.
    assert params["turning_percentage"].item() == 50
    assert params["n_turns"].item() == 2


def test_turn_spanning_two_bouts_counts_as_overlapping_both():
    strides = pd.concat([naive_stride_list(5, 15, 1), naive_stride_list(20, 30, 1)])
    turns = pd.DataFrame({"start": [4, 13, 30], "end": [5, 23, 31]})
    wba = WbAssembly([("break", MaxBreakCriteria(3, consider_end_as_break=False))])
    params = wba.assemble(strides, raw_turn_list=turns, sampling_rate_hz=1).wb_meta_parameters_
    assert params["n_turns"].tolist() == [0, 0]
    assert params["n_overlapping_turns"].tolist() == [1, 1]
    assert params["turning_percentage"].tolist() == [20, 30]


def test_turn_contained_in_two_bouts():
    strides = pd.DataFrame([window(0, 20), window(1, 2), window(10, 15)]).set_index("s_id")
    turns = pd.DataFrame({"start": [11], "end": [12]})
    wba = WbAssembly([("break", MaxBreakCriteria(3))])
    params = wba.assemble(strides, raw_turn_list=turns, sampling_rate_hz=1).wb_meta_parameters_
    assert params["n_turns"].tolist() == [1, 0]
    assert params["n_overlapping_turns"].tolist() == [1, 1]
    assert params["turning_percentage"].tolist() == [5, 20]
