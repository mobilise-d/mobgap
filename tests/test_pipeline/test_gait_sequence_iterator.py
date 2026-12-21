from dataclasses import asdict, dataclass, replace
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from tpcp.misc import TypedIteratorResultTuple

from mobgap.pipeline import GsIterator, create_aggregate_df, iter_gs
from mobgap.pipeline._gs_iterator import Region, RegionDataTuple
from mobgap.utils.per_second import create_sec_grid


@dataclass
class _SetupMutatingResults:
    ic_list: Any
    on_init: ClassVar[Any] = None

    def __post_init__(self):
        if self.on_init is not None:
            type(self).on_init()


class TestGsIterationFunc:
    def test_simple(self):
        dummy_data = pd.DataFrame({"data": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]})
        dummy_sections = pd.DataFrame({"start": [0, 5], "end": [5, 10], "gs_id": ["s1", "s2"]}).set_index("gs_id")

        iterator = iter_gs(dummy_data, dummy_sections)

        first = next(iterator)
        assert first[0][:3] == ("s1", 0, 5)
        assert_frame_equal(first[1], pd.DataFrame({"data": [1, 2, 3, 4, 5]}, index=[0, 1, 2, 3, 4]))

        second = next(iterator)
        assert second[0][:3] == ("s2", 5, 10)
        assert_frame_equal(second[1], pd.DataFrame({"data": [6, 7, 8, 9, 10]}, index=[5, 6, 7, 8, 9]))

    @pytest.mark.parametrize(
        "col_name, as_index", [("wb_id", True), ("wb_id", False), ("gs_id", True), ("gs_id", False), ("bla", True)]
    )
    def test_correct_dtype(self, col_name, as_index):
        dummy_data = pd.DataFrame({"data": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]})
        dummy_sections = pd.DataFrame({"start": [0, 5], "end": [5, 10], col_name: ["s1", "s2"]})
        if as_index:
            dummy_sections = dummy_sections.set_index(col_name)

        iterator = iter_gs(dummy_data, dummy_sections)

        first = next(iterator)[0]
        assert isinstance(first, Region)
        assert first.id == "s1"
        assert first.id_origin == col_name

    def test_custom_id_col(self):
        custom_name = "custom_id"
        dummy_data = pd.DataFrame({"data": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]})
        dummy_sections = pd.DataFrame({"start": [0, 5], "end": [5, 10], custom_name: ["s1", "s2"]})

        # Just as dummy, check that this would fail without specifying the custom id column
        with pytest.raises(ValueError):
            list(iter_gs(dummy_data, dummy_sections))

        iterator = iter_gs(dummy_data, dummy_sections, id_col=custom_name)

        first = next(iterator)[0]
        assert first.id == "s1"
        assert first.id_origin == custom_name

    def test_start_value_smaller_0(self):
        dummy_data = pd.DataFrame({"data": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]})
        dummy_sections = pd.DataFrame({"start": [-1, 5], "end": [5, 10], "gs_id": ["s1", "s2"]}).set_index("gs_id")

        with pytest.raises(ValueError):
            list(iter_gs(dummy_data, dummy_sections))

    def test_end_smaller_start(self):
        dummy_data = pd.DataFrame({"data": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]})
        dummy_sections = pd.DataFrame({"start": [0, 5], "end": [5, 4], "gs_id": ["s1", "s2"]}).set_index("gs_id")

        with pytest.raises(ValueError):
            list(iter_gs(dummy_data, dummy_sections))

    def test_end_larger_data(self):
        dummy_data = pd.DataFrame({"data": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]})
        dummy_sections = pd.DataFrame({"start": [0, 5], "end": [5, 11], "gs_id": ["s1", "s2"]}).set_index("gs_id")

        with pytest.raises(ValueError):
            list(iter_gs(dummy_data, dummy_sections))


class TestGsIterator:
    def test_no_agg(self):
        @dataclass
        class DummyResultType:
            n_samples: int
            s_id: str

        dummy_data = pd.DataFrame({"data": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]})
        dummy_sections = pd.DataFrame({"start": [0, 5], "end": [5, 10], "gs_id": ["s1", "s2"]}).set_index("gs_id")

        iterator = GsIterator(DummyResultType, aggregations=[])

        for ((s_id, *_), d), r in iterator.iterate(dummy_data, dummy_sections):
            r.n_samples = len(d)
            r.s_id = s_id

        raw_results = iterator.raw_results_
        assert len(raw_results) == 2
        assert raw_results[0].result.n_samples == 5
        assert raw_results[0].result.s_id == "s1"
        assert raw_results[1].result.n_samples == 5
        assert raw_results[1].result.s_id == "s2"

        assert iterator.results_.n_samples == [5, 5]
        assert iterator.results_.s_id == ["s1", "s2"]

        inputs, input_dfs = zip(*(v.input for v in iterator.raw_results_))
        assert inputs == (("s1", 0, 5, "gs_id"), ("s2", 5, 10, "gs_id"))
        assert_frame_equal(input_dfs[0], pd.DataFrame({"data": [1, 2, 3, 4, 5]}, index=[0, 1, 2, 3, 4]))
        assert_frame_equal(
            input_dfs[1],
            pd.DataFrame({"data": [6, 7, 8, 9, 10]}, index=[5, 6, 7, 8, 9]),
        )

    def test_agg(self):
        @dataclass
        class DummyResultType:
            n_samples: int
            s_id: str

        aggregations = [
            ("n_samples", lambda r: sum(v.result for v in GsIterator.filter_iterator_results(r, "n_samples")))
        ]

        dummy_data = pd.DataFrame({"data": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]})
        dummy_sections = pd.DataFrame({"start": [0, 5], "end": [5, 10], "gs_id": ["s1", "s2"]}).set_index("gs_id")

        iterator = GsIterator(DummyResultType, aggregations=aggregations)

        for (_, d), r in iterator.iterate(dummy_data, dummy_sections):
            r.n_samples = len(d)

        assert iterator.results_.n_samples == 10

    def test_default_agg_offsets(self):
        dummy_sections = pd.DataFrame({"start": [0, 5], "end": [5, 10], "wb_id": ["s1", "s2"]}).set_index("wb_id")
        dummy_data = pd.DataFrame({"data": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]})

        iterator = GsIterator()

        for (s, d), r in iterator.iterate(dummy_data, dummy_sections):
            # We set the values "relative" to the start of the section, but expect the aggregation to make the values
            # relative to the start of the recording.
            r.ic_list = pd.DataFrame({"ic": [0, s.end - s.start]}).rename_axis("step_id")

        assert_frame_equal(
            iterator.results_.ic_list,
            pd.DataFrame(
                {"ic": [0, 5, 5, 10]},
                index=pd.MultiIndex.from_tuples(
                    [("s1", 0), ("s1", 1), ("s2", 0), ("s2", 1)],
                    names=["wb_id", "step_id"],
                ),
            ),
        )

    @pytest.mark.parametrize("id_col", ["wb_id", "gs_id", "custom_id"])
    def test_empty(self, id_col):
        from mobgap.utils.per_second import combine_sec_parameters

        dummy_sections = pd.DataFrame({"start": [], "end": [], id_col: []}).set_index(id_col)
        dummy_data = pd.DataFrame({"data": []})

        iterator = GsIterator()

        for (s, d), r in iterator.iterate(dummy_data, dummy_sections):
            continue

        results = iterator.results_
        for v in asdict(results).values():
            assert v.empty

        assert list(results.cadence_per_sec.index.names) == [id_col, "sec_id"]
        assert list(results.cadence_per_sec.columns) == ["sec_start_samples", "sec_end_samples", "cadence_spm"]
        assert list(results.stride_length_per_sec.columns) == [
            "sec_start_samples",
            "sec_end_samples",
            "stride_length_m",
        ]
        assert list(results.walking_speed_per_sec.columns) == [
            "sec_start_samples",
            "sec_end_samples",
            "walking_speed_mps",
        ]

        combined = combine_sec_parameters(
            results.cadence_per_sec,
            results.stride_length_per_sec,
            results.walking_speed_per_sec,
        )
        assert combined.empty
        assert list(combined.index.names) == [id_col, "sec_id"]
        assert list(combined.columns) == [
            "sec_start_samples",
            "sec_end_samples",
            "cadence_spm",
            "stride_length_m",
            "walking_speed_mps",
        ]

    def test_default_aggregation_preserves_custom_result_types_without_reorientation(self):
        @dataclass
        class SignalResults:
            ic_list: pd.DataFrame
            turn_list: pd.DataFrame
            cadence_per_sec: pd.DataFrame
            stride_length_per_sec: pd.DataFrame
            walking_speed_per_sec: pd.DataFrame

        iterator = GsIterator(SignalResults)
        sections = pd.DataFrame({"start": [2], "end": [6]}, index=pd.Index(["s"], name="gs_id"))
        for _, result in iterator.iterate(pd.DataFrame({"data": range(6)}), sections):
            result.ic_list = pd.DataFrame({"ic": [1]}).rename_axis("step_id")

        expected = pd.DataFrame({"ic": [3]}, index=pd.MultiIndex.from_tuples([("s", 0)], names=["gs_id", "step_id"]))
        assert_frame_equal(iterator.results_.ic_list, expected)

    def test_reorientation_results_ignore_missing_and_subregion_values(self):
        dummy_sections = pd.DataFrame({"start": [0, 6], "end": [6, 12], "wb_id": ["s1", "s2"]}).set_index("wb_id")
        dummy_data = pd.DataFrame({"data": [0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0]})

        iterator = GsIterator()
        for (s, d), r in iterator.iterate(dummy_data, dummy_sections):
            if s.id == "s1":
                r.reorientation_result = "main-s1"

            subregions = pd.DataFrame({"start": [0], "end": [len(d)], "sub_gs_id": ["sub"]}).set_index("sub_gs_id")
            for (_, _), sr in iterator.iterate_subregions(subregions):
                sr.reorientation_result = f"sub-{s.id}"

        assert iterator.results_.reorientation_result == ["main-s1"]


class TestSubregionIteration:
    def test_subregions_iterate(self):
        dummy_sections = pd.DataFrame({"start": [0, 6], "end": [6, 12], "wb_id": ["s1", "s2"]}).set_index("wb_id")
        dummy_data = pd.DataFrame({"data": [0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0]})

        expected_ic_pos = [1, 4, 7, 9]

        iterator = GsIterator()
        for (s, d), r in iterator.iterate(dummy_data, dummy_sections):
            len_data = len(d)
            subregions = pd.DataFrame(
                {"start": [0, len_data // 2], "end": [len_data // 2, len_data], "sub_gs_id": ["1", "2"]}
            ).set_index("sub_gs_id")

            for (_, sd), sr in iterator.iterate_subregions(subregions):
                sr.ic_list = pd.DataFrame({"ic": np.where(sd == 1)[0]}).rename_axis("step_id")

        ic_list_sub_iterate = iterator.results_.ic_list

        assert np.all(ic_list_sub_iterate.to_numpy().flatten() == expected_ic_pos)

        assert list(ic_list_sub_iterate.index.names) == ["wb_id", "sub_gs_id", "step_id"]

    def test_single_subregion(self):
        dummy_sections = pd.DataFrame({"start": [0, 6], "end": [6, 12], "wb_id": ["s1", "s2"]}).set_index("wb_id")
        dummy_data = pd.DataFrame({"data": [0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0]})

        expected_ic_pos = [1, 4, 7, 9]

        # Version 1: Actual iteration
        iterator = GsIterator()
        for (s, d), r in iterator.iterate(dummy_data, dummy_sections):
            len_data = len(d)
            subregions = pd.DataFrame({"start": [1], "end": [len_data - 1], "sub_gs_id": ["1"]}).set_index("sub_gs_id")

            for (_, sd), sr in iterator.iterate_subregions(subregions):
                sr.ic_list = pd.DataFrame({"ic": np.where(sd == 1)[0]}).rename_axis("step_id")

        ic_list_sub_iterate = iterator.results_.ic_list

        # Version 2: with_subregion
        iterator = GsIterator()
        for (s, d), r in iterator.iterate(dummy_data, dummy_sections):
            len_data = len(d)
            subregions = pd.DataFrame({"start": [1], "end": [len_data - 1], "sub_gs_id": ["1"]}).set_index("sub_gs_id")

            (_, sd), sr = iterator.with_subregion(subregions)
            sr.ic_list = pd.DataFrame({"ic": np.where(sd == 1)[0]}).rename_axis("step_id")

        ic_list_with_subregion = iterator.results_.ic_list

        # Version 3: subregion contextmanager
        iterator = GsIterator()
        for (s, d), r in iterator.iterate(dummy_data, dummy_sections):
            len_data = len(d)
            subregions = pd.DataFrame({"start": [1], "end": [len_data - 1], "sub_gs_id": ["1"]}).set_index("sub_gs_id")

            with iterator.subregion(subregions) as ((_, sd), sr):
                sr.ic_list = pd.DataFrame({"ic": np.where(sd == 1)[0]}).rename_axis("step_id")

        ic_list_subregion_cm = iterator.results_.ic_list

        assert_frame_equal(ic_list_sub_iterate, ic_list_with_subregion)
        assert_frame_equal(ic_list_sub_iterate, ic_list_subregion_cm)

        assert np.all(ic_list_sub_iterate.to_numpy().flatten() == expected_ic_pos)

    def test_subregion_only_with_single_allowed(self):
        dummy_sections = pd.DataFrame({"start": [0, 6], "end": [6, 12], "wb_id": ["s1", "s2"]}).set_index("wb_id")
        dummy_data = pd.DataFrame({"data": [0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0]})

        iterator = GsIterator()
        for (s, d), r in iterator.iterate(dummy_data, dummy_sections):
            len_data = len(d)
            subregions = pd.DataFrame(
                {"start": [1, len_data // 2], "end": [len_data // 2, len_data], "sub_gs_id": ["1", "2"]}
            ).set_index("sub_gs_id")

            with pytest.raises(ValueError), iterator.subregion(subregions) as ((_, sd), sr):
                pass

    def test_nested_subregions_and_repeated_siblings(self):
        data = pd.DataFrame({"value": range(100)})
        groups = pd.DataFrame({"start": [10, 60], "end": [50, 100]}).rename_axis("group_id")
        sequences = pd.DataFrame({"start": [3, 20], "end": [18, 35]}).rename_axis("gs_id")
        refined = pd.DataFrame({"start": [2], "end": [12]}).rename_axis("refined_id")
        iterator = GsIterator()
        for (group, signal), _ in iterator.iterate(data, groups):
            for (gs, gs_signal), result in iterator.iterate_subregions(sequences, data=signal * 2):
                start = group.start + gs.start
                assert gs_signal.value.iloc[0] == start * 2
                with iterator.subregion(refined) as ((_, window), child):
                    assert window.value.iloc[0] == (start + 2) * 2
                    child.cadence_per_sec = create_sec_grid(len(window), sampling_rate_hz=10).assign(cadence_spm=90)
                for (_, sibling), sr in iterator.iterate_subregions(refined):
                    assert_frame_equal(sibling, window)
                    sr.ic_list = pd.DataFrame({"ic": [4]}).rename_axis("step_id")
                result.turn_list = pd.DataFrame({"start": [1], "end": [3]})
        assert iterator.results_.ic_list.ic.tolist() == [19, 36, 69, 86]
        assert iterator.results_.ic_list.index.names == ["group_id", "gs_id", "refined_id", "step_id"]
        cadence = iterator.results_.cadence_per_sec
        assert cadence.index.tolist() == [(0, 0, 0, 0), (0, 1, 0, 0), (1, 0, 0, 0), (1, 1, 0, 0)]
        assert cadence.sec_start_samples.tolist() == [15, 32, 65, 82]
        assert cadence.sec_end_samples.tolist() == [25, 42, 75, 92]
        assert iterator.results_.turn_list.start.tolist() == [14, 31, 64, 81]

    def test_sibling_results_cannot_mix_region_identifiers(self):
        data = pd.DataFrame({"value": range(20)})
        regions = pd.DataFrame({"start": [0], "end": [20]}).rename_axis("gs_id")
        iterator = GsIterator()
        for _ in iterator.iterate(data, regions):
            for name in ("turn_id", "stride_id"):
                for _, result in iterator.iterate_subregions(regions.rename_axis(name)):
                    result.ic_list = pd.DataFrame({"ic": [1]})
        with pytest.raises(ValueError, match="ic_list.*region index names"):
            _ = iterator.results_

    def test_nested_contexts_restore_parent_after_exit(self):
        data = pd.DataFrame({"value": range(20)})
        regions = pd.DataFrame({"start": [2], "end": [18]}).rename_axis("gs_id")
        child = pd.DataFrame({"start": [3], "end": [12]}).rename_axis("child_id")
        inner = pd.DataFrame({"start": [1], "end": [4]}).rename_axis("inner_id")
        iterator = GsIterator()
        for _ in iterator.iterate(data, regions):
            with iterator.subregion(child):
                with iterator.subregion(inner) as ((_, signal), _):
                    assert signal.value.tolist() == [6, 7, 8]
            (_, signal), _ = iterator.with_subregion(inner)
            assert signal.value.tolist() == [3, 4, 5]

    def test_nested_iteration_checks_immediate_parent_result(self):
        data = pd.DataFrame({"value": range(20)})
        regions = pd.DataFrame({"start": [0], "end": [20]}).rename_axis("gs_id")
        iterator = GsIterator()
        for _ in iterator.iterate(data, regions):
            for _, parent in iterator.iterate_subregions(regions):
                with pytest.raises(RuntimeError), iterator.subregion(regions):
                    parent.ic_list = pd.DataFrame({"ic": [1]})

    def test_no_subregion_outside_main_region(self):
        iterator = GsIterator()

        with pytest.raises(ValueError):
            list(
                iterator.iterate_subregions(
                    pd.DataFrame({"start": [1], "end": [2], "sub_gs_id": ["1"]}).set_index("sub_gs_id")
                )
            )

    def test_error_when_main_result_used(self):
        dummy_sections = pd.DataFrame({"start": [0, 6], "end": [6, 12], "wb_id": ["s1", "s2"]}).set_index("wb_id")
        dummy_data = pd.DataFrame({"data": [0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0]})
        iterator = GsIterator()
        for (s, d), r in iterator.iterate(dummy_data, dummy_sections):
            len_data = len(d)
            subregions = pd.DataFrame(
                {"start": [0, len_data // 2], "end": [len_data // 2, len_data], "sub_gs_id": ["1", "2"]}
            ).set_index("sub_gs_id")

            with pytest.raises(RuntimeError):
                for (_, sd), sr in iterator.iterate_subregions(subregions):
                    # We use the outer result object here, which should raise an error.
                    r.ic_list = pd.DataFrame({"ic": np.where(sd == 1)[0]}).rename_axis("step_id")

    def test_error_when_main_result_used_contextmanager(self):
        dummy_sections = pd.DataFrame({"start": [0, 6], "end": [6, 12], "wb_id": ["s1", "s2"]}).set_index("wb_id")
        dummy_data = pd.DataFrame({"data": [0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0]})
        iterator = GsIterator()
        for (s, d), r in iterator.iterate(dummy_data, dummy_sections):
            len_data = len(d)
            subregions = pd.DataFrame({"start": [1], "end": [len_data - 1], "sub_gs_id": ["1"]}).set_index("sub_gs_id")

            with pytest.raises(RuntimeError), iterator.subregion(subregions) as ((_, sd), sr):
                # We use the outer result object here, which should raise an error.
                r.ic_list = pd.DataFrame({"ic": np.where(sd == 1)[0]}).rename_axis("step_id")

    @pytest.mark.parametrize("custom_results", [False, True])
    def test_preparation_mutation_rejected_before_context_body(self, custom_results, monkeypatch):
        outer = None

        def mutate_outer():
            if outer is not None:
                outer.ic_list.iloc[0, 0] += 1

        monkeypatch.setattr(_SetupMutatingResults, "on_init", mutate_outer)

        class MutatingIterator(GsIterator):
            def _iterate(self, *args, **kwargs):
                for item in super()._iterate(*args, **kwargs):
                    if kwargs.get("iteration_name") == "__sub_iter__":
                        outer.ic_list.iloc[0, 0] += 1
                    yield item

        iterator = GsIterator(_SetupMutatingResults, []) if custom_results else MutatingIterator()
        data = pd.DataFrame({"data": range(10)})
        regions = pd.DataFrame({"start": [0], "end": [10]}).rename_axis("gs_id")
        subregions = pd.DataFrame({"start": [1], "end": [9]}).rename_axis("r_gs_id")
        for _, outer in iterator.iterate(data, regions):
            outer.ic_list = pd.DataFrame({"ic": [2, 5]})
            entered_body = False
            with pytest.raises(RuntimeError), iterator.subregion(subregions):
                entered_body = True
            assert not entered_body


class TestAggregateDf:
    """Some isolated tests for the create_aggregate_df function."""

    @pytest.mark.parametrize("fix_cols", [[], ["start", "end"], ["start"]])
    @pytest.mark.parametrize("parent_region", [None, Region("0", 5, 10, "gs_id"), Region("1", 10, 10, "wb_id")])
    def test_basic_aggregation(self, fix_cols, parent_region):
        aggregate_df = create_aggregate_df("test", fix_offset_cols=fix_cols)

        example_sequences = pd.DataFrame({"start": [0, 5], "end": [5, 10]}, index=["s1", "s2"]).rename_axis(index="id")
        example_inputs = [
            RegionDataTuple(Region(*s, "gs_id"), pd.DataFrame())
            for s in example_sequences.reset_index().itertuples(index=False)
        ]

        @dataclass
        class DummyResultType:
            test: Any

        context = {} if parent_region is None else {"parent_region": parent_region}
        iter_type = "__main__" if parent_region is None else "__sub_iter__"

        example_results = [
            TypedIteratorResultTuple(
                iter_type, example_inputs[0], DummyResultType(pd.DataFrame({"start": [1, 3], "end": [3, 5]})), context
            ),
            TypedIteratorResultTuple(
                iter_type, example_inputs[1], DummyResultType(pd.DataFrame({"start": [1, 3], "end": [3, 5]})), context
            ),
        ]

        aggregated = aggregate_df(example_results)

        expected_start = [1, 3, 6, 8] if "start" in fix_cols else [1, 3, 1, 3]
        expected_end = [3, 5, 8, 10] if "end" in fix_cols else [3, 5, 3, 5]

        expected_df = pd.DataFrame(
            {"start": expected_start, "end": expected_end},
        )
        index = pd.MultiIndex.from_product((example_sequences.index, [0, 1]), names=["gs_id", None])
        if parent_region:
            expected_df[fix_cols] += parent_region.start
            index = pd.MultiIndex.from_product(
                ([parent_region.id], example_sequences.index, [0, 1]), names=[parent_region.id_origin, "gs_id", None]
            )

        expected_df.index = index

        assert_frame_equal(aggregated, expected_df)

    @pytest.mark.parametrize("dtype", ["int64", "Int64", "float64"])
    def test_aggregation_preserves_source_and_result_isolation(self, dtype):
        source = pd.DataFrame({"start": [1, 3], "end": [2, 4]}, dtype=dtype).rename_axis("step_id")
        original = source.copy(deep=True)

        @dataclass
        class Result:
            test: Any

        records = [
            TypedIteratorResultTuple(
                "__main__", RegionDataTuple(Region("a", 5, 10, "gs_id"), pd.DataFrame()), Result(source), {}
            )
        ]
        aggregated = create_aggregate_df("test", ["start", "end"])(records)
        assert_frame_equal(source, original)
        expected = (original + 5).copy()
        expected.index = pd.MultiIndex.from_product([["a"], original.index], names=["gs_id", "step_id"])
        assert_frame_equal(aggregated, expected)
        source.iloc[0, 0] = 100
        assert_frame_equal(aggregated, expected)
        aggregated.iloc[0, 1] = 200
        assert source.iloc[0, 1] == original.iloc[0, 1]

    @pytest.mark.parametrize("fix_index_offset", [True, False])
    def test_index_offset(self, fix_index_offset):
        example_sequences = pd.DataFrame({"start": [1, 5], "end": [5, 10]}, index=["s1", "s2"]).rename_axis(index="id")
        example_inputs = [
            RegionDataTuple(Region(*s, "gs_id"), pd.DataFrame())
            for s in example_sequences.reset_index().itertuples(index=False)
        ]

        @dataclass
        class DummyResultType:
            test: Any

        example_results = [
            TypedIteratorResultTuple(
                "__main__", example_inputs[0], DummyResultType(pd.DataFrame({"value": [1, 3]}, index=[1, 2])), {}
            ),
            TypedIteratorResultTuple(
                "__main__", example_inputs[1], DummyResultType(pd.DataFrame({"value": [2, 4]}, index=[3, 4])), {}
            ),
        ]

        aggregate_df = create_aggregate_df("test", fix_offset_index=fix_index_offset)
        aggregated = aggregate_df(example_results)

        if fix_index_offset:
            expected_index = [2, 3, 8, 9]
        else:
            expected_index = [1, 2, 3, 4]

        expected_index = pd.MultiIndex.from_tuples(
            zip(*(["s1", "s1", "s2", "s2"], expected_index)), names=["gs_id", None]
        )
        assert_frame_equal(
            aggregated,
            pd.DataFrame(
                {"value": [1, 3, 2, 4]},
                index=expected_index,
            ),
        )

    def test_agg_with_not_set(self):
        example_sequences = pd.DataFrame(
            {"start": [0, 5, 10], "end": [5, 10, 15]}, index=["s1", "s2", "s3"]
        ).rename_axis(index="id")
        example_inputs = [
            RegionDataTuple(Region(*s, "gs_id"), pd.DataFrame())
            for s in example_sequences.reset_index().itertuples(index=False)
        ]

        @dataclass
        class DummyResultType:
            test1: Any
            test2: Any

        base_result = DummyResultType(
            pd.DataFrame({"start": [1, 3], "end": [3, 5]}), pd.DataFrame({"start": [1, 3], "end": [3, 5]})
        )

        example_results = [
            TypedIteratorResultTuple("__main__", example_inputs[0], base_result, {}),
            TypedIteratorResultTuple(
                "__main__", example_inputs[1], replace(base_result, test1=GsIterator.NULL_VALUE), {}
            ),
            TypedIteratorResultTuple(
                "__main__", example_inputs[2], replace(base_result, test2=GsIterator.NULL_VALUE), {}
            ),
        ]

        agg_test1 = create_aggregate_df("test1", fix_offset_cols=[])
        test_1_agg = agg_test1(example_results)

        assert set(test_1_agg.index.get_level_values("gs_id")) == {"s1", "s3"}

        agg_test2 = create_aggregate_df("test2", fix_offset_cols=[])
        test_2_agg = agg_test2(example_results)

        assert set(test_2_agg.index.get_level_values("gs_id")) == {"s1", "s2"}

    @pytest.mark.parametrize("preset_name", ["default_aggregation", "default_aggregation_rel_to_gs"])
    def test_per_sec_presets_offset_bounds_and_preserve_sec_id(self, preset_name):
        data = pd.DataFrame(np.zeros((600, 3)), columns=["acc_is", "acc_ml", "acc_pa"])
        gs_list = pd.DataFrame({"start": [50, 300], "end": [250, 520]}, index=pd.Index([0, 1], name="gs_id"))
        preset = getattr(GsIterator.PredefinedParameters, preset_name)
        iterator = GsIterator(**preset)

        raw_inputs = []
        for (gs, gs_data), _r in iterator.iterate(data, gs_list):
            refine_offset = 10 if gs.id == 0 else 25
            refined_gs = pd.DataFrame(
                {"start": [refine_offset], "end": [len(gs_data)]},
                index=pd.Index([0], name="r_gs_id"),
            )
            with iterator.subregion(refined_gs) as ((_, refined_data), rr):
                grid = create_sec_grid(len(refined_data), sampling_rate_hz=75.0)
                cad = grid.assign(cadence_spm=float(100 + gs.id))
                sl = grid.assign(stride_length_m=float(1.1 + 0.1 * gs.id))
                ws = grid.assign(walking_speed_mps=float(0.9 + 0.1 * gs.id))
                raw_inputs.append((cad.copy(deep=True), cad, sl.copy(deep=True), sl, ws.copy(deep=True), ws))
                rr.cadence_per_sec = cad
                rr.stride_length_per_sec = sl
                rr.walking_speed_per_sec = ws

        # Trigger lazy aggregation first, then verify raw calculator outputs were not mutated in place
        results = iterator.results_
        for orig_cad, cad, orig_sl, sl, orig_ws, ws in raw_inputs:
            assert_frame_equal(cad, orig_cad)
            assert_frame_equal(sl, orig_sl)
            assert_frame_equal(ws, orig_ws)

        for attr_name in ("cadence_per_sec", "stride_length_per_sec", "walking_speed_per_sec"):
            df = getattr(results, attr_name)
            assert list(df.index.names) == ["gs_id", "r_gs_id", "sec_id"]
            assert df.loc[(0, 0)].index.tolist() == [0, 1, 2]
            assert df.loc[(1, 0)].index.tolist() == [0, 1, 2]
            expected_start_0 = 60.0 if preset_name == "default_aggregation" else 0.0
            expected_start_1 = 325.0 if preset_name == "default_aggregation" else 0.0
            assert df.loc[(0, 0, 0), "sec_start_samples"] == expected_start_0
            assert df.loc[(0, 0, 0), "sec_end_samples"] == expected_start_0 + 75.0
            assert df.loc[(1, 0, 0), "sec_start_samples"] == expected_start_1
            assert df.loc[(1, 0, 0), "sec_end_samples"] == expected_start_1 + 75.0

    def test_create_aggregate_df_empty_df_template(self):
        template = pd.DataFrame(
            {"val": pd.Series(dtype="float64")},
            index=pd.Index([], dtype="int64", name="item_id"),
        )
        agg = create_aggregate_df("test", [], empty_df=template)

        empty_no_values = agg([])
        assert empty_no_values.empty
        assert list(empty_no_values.index.names) == ["gs_id", "item_id"]
        assert list(empty_no_values.columns) == ["val"]
        assert empty_no_values["val"].dtype == np.float64

        @dataclass
        class DummyResult:
            test: Any

        unset_values = [
            TypedIteratorResultTuple(
                "__main__",
                RegionDataTuple(Region(0, 0, 10, "wb_id"), pd.DataFrame()),
                DummyResult(GsIterator.NULL_VALUE),
                {},
            )
        ]
        empty_with_wb = agg(unset_values)
        assert empty_with_wb.empty
        assert list(empty_with_wb.index.names) == ["wb_id", "item_id"]
        assert list(empty_with_wb.columns) == ["val"]
        assert empty_with_wb["val"].dtype == np.float64
