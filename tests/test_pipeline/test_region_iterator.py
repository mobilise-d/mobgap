from dataclasses import dataclass
from functools import partial

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from tpcp import misc

from mobgap.pipeline import Region, RegionIterator, aggregate_series


@dataclass
class Summaries:
    statistics: pd.Series
    quality: pd.Series


def test_custom_series_fields_are_assembled_as_independent_tables():
    regions = pd.DataFrame({"start": [0, 2], "end": [2, 4]}, index=pd.Index(["a", "b"], name="segment"))
    iterator = RegionIterator(Summaries)
    for (_region, window), result in iterator.iterate(pd.DataFrame({"signal": [1, 3, 8, 10]}), regions):
        result.statistics = pd.Series({"mean": window.signal.mean(), "peak": window.signal.max()}, name="ignored")
        result.quality = pd.Series({"complete": len(window) == 2})

    assert_frame_equal(
        iterator.results_.statistics,
        pd.DataFrame({"mean": [2.0, 9.0], "peak": [3.0, 10.0]}, index=regions.index),
    )
    assert_frame_equal(iterator.results_.quality, pd.DataFrame({"complete": [True, True]}, index=regions.index))


@dataclass
class Values:
    values: pd.Series


def test_windows_preserve_order_and_metadata_stays_in_source_table():
    data = pd.DataFrame({"signal": [1, 2, 3, 4, 5, 6]}, index=range(100, 106))
    regions = pd.DataFrame(
        {"start": [3, 0], "end": [6, 2], "scale": [2, -1]},
        index=pd.Index(["later", "earlier"], name="region_id"),
    )
    iterator = RegionIterator(Values)
    for (region, window), result in iterator.iterate(data, regions):
        result.values = pd.Series({"value": window.signal.sum() * regions.loc[region.id, "scale"]}, name="ignored")
    assert_frame_equal(iterator.results_.values, pd.DataFrame({"value": [30, -3]}, index=regions.index))
    assert_frame_equal(iterator.raw_results_[0].input.data, data.iloc[3:6])


def test_composite_ids_and_overlapping_regions_preserve_identity_without_offsets():
    regions = pd.DataFrame(
        {"start": [4, 1, 3], "end": [6, 3, 5]},
        index=pd.MultiIndex.from_tuples([(8, 0), (2, 0), (8, 1)], names=["recording_id", "event_id"]),
    )
    iterator = RegionIterator(Values)
    seen = []
    for (region, window), result in iterator.iterate(pd.DataFrame({"signal": [0, 10, 20, 30, 40, 50]}), regions):
        seen.append(region.id)
        result.values = pd.Series({"peak": window.signal.max(), "start": 0})
    assert seen == [(8, 0), (2, 0), (8, 1)]
    assert_frame_equal(
        iterator.results_.values,
        pd.DataFrame({"peak": [50, 20, 40], "start": [0, 0, 0]}, index=regions.index),
    )


def test_unset_series_are_omitted_independently_for_each_result_field():
    regions = pd.DataFrame({"start": [0, 1, 2], "end": [1, 2, 3]}, index=pd.Index([5, 2, 8], name="region_id"))
    iterator = RegionIterator(Summaries)
    for (region, window), result in iterator.iterate(pd.DataFrame({"signal": [10, 20, 30]}), regions):
        if region.id != 2:
            result.statistics = pd.Series({"first": window.signal.iloc[0]})
        if region.id != 5:
            result.quality = pd.Series({"complete": True})
    assert_frame_equal(
        iterator.results_.statistics,
        pd.DataFrame({"first": [10, 30]}, index=pd.Index([5, 8], name="region_id")),
    )
    assert_frame_equal(
        iterator.results_.quality,
        pd.DataFrame({"complete": [True, True]}, index=pd.Index([2, 8], name="region_id")),
    )


def test_empty_reuse_clears_cached_results_and_preserves_composite_index():
    iterator = RegionIterator(Values)
    data = pd.DataFrame({"signal": [1]})
    for _, result in iterator.iterate(data, pd.DataFrame({"start": [0], "end": [1]})):
        result.values = pd.Series({"value": 1})
    assert not iterator.results_.values.empty

    empty_regions = pd.DataFrame(
        {"start": pd.Series(dtype=int), "end": pd.Series(dtype=int)},
        index=pd.MultiIndex.from_arrays([[], []], names=["recording_id", "event_id"]),
    )
    list(iterator.iterate(data, empty_regions))
    assert_frame_equal(iterator.results_.values, pd.DataFrame(index=empty_regions.index))


def test_series_labels_align_as_columns_and_names_do_not_replace_region_ids():
    regions = pd.DataFrame({"start": [0, 1], "end": [1, 2]}, index=pd.Index(["z", "a"], name="region_id"))
    iterator = RegionIterator(Values)
    for (region, _), result in iterator.iterate(pd.DataFrame({"signal": [0, 0]}), regions):
        result.values = pd.Series({"left": 1, "right": 2} if region.id == "z" else {"right": 3}, name="same")
    assert_frame_equal(
        iterator.results_.values,
        pd.DataFrame({"left": [1.0, float("nan")], "right": [2.0, 3.0]}, index=regions.index),
    )


def test_keyed_series_keep_two_level_columns_and_repeated_parameter_names():
    regions = pd.DataFrame({"start": [0, 2], "end": [2, 4]}, index=pd.Index([7, 3], name="region_id"))
    iterator = RegionIterator(Values)
    for (_region, window), result in iterator.iterate(pd.DataFrame({"signal": [1, 3, 4, 8]}), regions):
        result.values = pd.concat(
            {
                "offset": pd.Series({"value": window.signal.iloc[0]}),
                "spread": pd.Series({"value": window.signal.iloc[-1] - window.signal.iloc[0]}),
            },
            names=["algorithm", "parameter"],
        )
    expected = pd.DataFrame(
        [[1, 2], [4, 4]],
        index=regions.index,
        columns=pd.MultiIndex.from_tuples([("offset", "value"), ("spread", "value")], names=["algorithm", "parameter"]),
    )
    assert_frame_equal(iterator.results_.values, expected)


def test_named_and_additional_aggregations_leave_other_fields_indexed():
    regions = pd.DataFrame({"start": [0], "end": [1]}, index=pd.Index([7], name="segment"))
    iterator = RegionIterator(
        Summaries, aggregations=[("quality", lambda rows: rows[0].result.quality), ("n_regions", len)]
    )
    for _, result in iterator.iterate(pd.DataFrame({"signal": [1]}), regions):
        result.statistics = pd.Series({"peak": 1})
        result.quality = 42

    assert iterator.results_.quality == 42
    assert iterator.additional_results_ == {"n_regions": 1}
    assert_frame_equal(iterator.results_.statistics, pd.DataFrame({"peak": [1]}, index=regions.index))


@pytest.mark.parametrize("empty", [False, True])
def test_pre_cut_windows_keep_the_full_index_and_omit_unset_fields(empty):
    index = pd.MultiIndex.from_tuples([(8, 1), (2, 0)], names=["recording", "event"])
    if empty:
        index = index[:0]
    windows = ((Region(key, 0, 1), pd.DataFrame({"signal": [i]})) for i, key in enumerate(index))
    iterator = misc.TypedIterator(Summaries)
    for (region, window), result in iterator.iterate(windows):
        if region.id == (2, 0):
            result.statistics = pd.Series({"peak": window.signal.max()})

    expected = pd.DataFrame(index=index) if empty else pd.DataFrame({"peak": [1]}, index=index[1:])
    tables = aggregate_series(Summaries, iterator.raw_results_, index=index)
    assert_frame_equal(tables["statistics"], expected)
    assert_frame_equal(tables["quality"], pd.DataFrame(index=index[:0]))


@pytest.mark.parametrize("empty", [False, True])
def test_named_series_aggregation_preserves_region_ids_and_skips_unset_fields(empty):
    index = pd.Index([2, 1], name="wb_id")[: 0 if empty else 2]
    iterator = misc.TypedIterator(
        Summaries, aggregations=[("statistics", partial(aggregate_series, "statistics", index=index))]
    )
    for (region, _), result in iterator.iterate((Region(key, 0, 1), pd.DataFrame()) for key in index):
        if region.id == 1:
            result.statistics = pd.Series({"peak": 3})
    expected = pd.DataFrame(index=index) if empty else pd.DataFrame({"peak": [3]}, index=index[1:])
    assert_frame_equal(iterator.results_.statistics, expected)


@pytest.mark.parametrize("labels", [[2, 1], [1], [1, 2, 3], [1, 1]])
def test_pre_cut_windows_reject_misaligned_index(labels):
    iterator = misc.TypedIterator(Values)
    list(iterator.iterate((Region(key, 0, 1), pd.DataFrame()) for key in [1, 2]))
    with pytest.raises(ValueError, match="region IDs"):
        aggregate_series(Values, iterator.raw_results_, index=pd.Index(labels))


@pytest.mark.skipif(not hasattr(misc, "collect_iterator_results"), reason="Requires callable tpcp aggregations")
def test_pre_cut_windows_preserve_nullable_integer_index():
    index = pd.Index([7], dtype="Int64", name="segment")
    iterator = misc.TypedIterator(Values, aggregations=partial(aggregate_series, index=index))
    for _, result in iterator.iterate([(Region(7, 0, 1), pd.DataFrame({"signal": [1]}))]):
        result.values = pd.Series({"peak": 1})
    assert_frame_equal(iterator.results_.values, pd.DataFrame({"peak": [1]}, index=index))


@pytest.mark.skipif(not hasattr(misc, "collect_iterator_results"), reason="Requires callable tpcp aggregations")
def test_region_iterator_respects_whole_result_callable():
    def aggregate(data_type, raw_results):
        return {**misc.collect_iterator_results(data_type, raw_results), "count": len(raw_results)}

    iterator = RegionIterator(Values, aggregations=aggregate)
    regions = pd.DataFrame({"start": [0], "end": [1]})
    for _, result in iterator.iterate(pd.DataFrame({"signal": [1]}), regions):
        result.values = 42
    assert iterator.results_.values == [42]
    assert iterator.additional_results_ == {"count": 1}
