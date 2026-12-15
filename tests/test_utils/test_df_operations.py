import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from mobgap.utils.df_operations import create_multi_groupby

# NOTE: The tests for apply_aggregations and apply_transformations can be found in `test_pipeline/test_evaluation`.


class TestMultiGroupby:
    def test_simple_iter(self):
        df = pd.DataFrame(
            {
                "group1": [1, 1, 2, 2, 3, 3],
                "group2": [1, 2, 1, 2, 1, 2],
                "value": [1, 2, 3, 4, 5, 6],
            }
        ).set_index(["group1", "group2"])
        df_2 = df + 10
        df_3 = df + 20

        multi_groupby = create_multi_groupby(df, [df_2, df_3], ["group1", "group2"])
        i = 0
        for group, (df1, df2, df3) in multi_groupby.groups.items():
            assert_frame_equal(df1, df.loc[[group]])
            assert_frame_equal(df1, multi_groupby.get_group(group)[0])
            assert_frame_equal(df2, df_2.loc[[group]])
            assert_frame_equal(df2, multi_groupby.get_group(group)[1])
            assert_frame_equal(df3, df_3.loc[[group]])
            assert_frame_equal(df3, multi_groupby.get_group(group)[2])
            i += 1

        assert i == multi_groupby.ngroups == len(multi_groupby) == len(df.groupby(level=["group1", "group2"]))

        # We test both plausible ways to access the groups
        for group, (df1, df2, df3) in multi_groupby:
            assert_frame_equal(df1, df.loc[[group]])
            assert_frame_equal(df2, df_2.loc[[group]])
            assert_frame_equal(df3, df_3.loc[[group]])

    @pytest.mark.parametrize(
        "groupby",
        [
            "group1",
            ["group1", "group2"],
            ["group1", "group2", "group3"],
            ["group1", "group3"],
            ["group2", "group3"],
            ["group2"],
        ],
    )
    def test_groupby_group_subset(self, groupby):
        all_groups = ["group1", "group2", "group3"]
        df = pd.DataFrame(
            {
                "group1": [1, 1, 1],
                "group2": [1, 1, 2],
                "group3": [1, 2, 3],
                "value": [1, 2, 3],
            }
        ).set_index(all_groups)
        df_2 = df + 10

        if isinstance(groupby, str):
            groupby_as_list = [groupby]
        else:
            groupby_as_list = groupby

        remaining_groups = list(set(all_groups) - set(groupby_as_list))

        multi_groupby = create_multi_groupby(df, df_2, groupby)
        for group, (df1, df2) in multi_groupby.groups.items():
            for df_ in (df1, df2):
                assert set(df_.reset_index(remaining_groups).index.to_list()) == {group}
            assert_frame_equal(df1, df2 - 10)

    def test_iter_with_one_level_groupby(self):
        df = pd.DataFrame(
            {
                "group1": [1, 1, 2, 2, 3, 3],
                "group2": [1, 2, 1, 2, 1, 2],
                "value": [1, 2, 3, 4, 5, 6],
            }
        ).set_index(["group1", "group2"])
        df_2 = pd.DataFrame(
            {
                "group1": [1, 1, 1, 2, 3, 3],
                "group2": [1, 2, 3, 1, 1, 2],
                "value": [11, 12, 13, 14, 15, 16],
            }
        ).set_index(["group1", "group2"])

        multi_groupby = create_multi_groupby(df, df_2, "group1")

        i = 0
        for group, (df1, df2) in multi_groupby.groups.items():
            assert_frame_equal(df1, df.loc[[group]])
            assert_frame_equal(df2, df_2.loc[[group]])
            i += 1

        assert i == multi_groupby.ngroups == len(multi_groupby) == len(df.groupby(level=["group1"]))

        for group, (df1, df2) in multi_groupby:
            assert_frame_equal(df1, df.loc[[group]])
            assert_frame_equal(df2, df_2.loc[[group]])

    def test_iter_with_missing_element_groupby(self):
        df = pd.DataFrame(
            {
                "group1": [1, 1, 3, 3],
                "group2": [1, 2, 1, 2],
                "value": [1, 2, 3, 4],
            }
        ).set_index(["group1", "group2"])
        df_2 = pd.DataFrame(
            {
                "group1": [1, 1, 2, 2],
                "group2": [1, 2, 1, 2],
                "value": [11, 12, 13, 14],
            }
        ).set_index(["group1", "group2"])

        multi_groupby = create_multi_groupby(df, df_2, "group1")
        for group, (df1, df2) in multi_groupby:
            assert_frame_equal(df1, df.loc[[group]])
            # For df_2 some values dont't exist in this case we expect an empty dataframe
            try:
                expected = df_2.loc[[group]]
            except KeyError:
                expected = pd.DataFrame(columns=df_2.columns, index=df_2.index[:0])
            assert_frame_equal(df2, expected)

    def test_apply(self):
        df = pd.DataFrame(
            {
                "group1": [1, 1, 2, 2, 3, 3],
                "group2": [1, 2, 1, 2, 1, 2],
                "value": [1, 2, 3, 4, 5, 6],
            }
        ).set_index(["group1", "group2"])
        df_2 = pd.DataFrame(
            {
                "group1": [1, 1, 1, 2, 3, 3],
                "group2": [1, 2, 3, 1, 1, 2],
                "value": [11, 12, 13, 14, 15, 16],
            }
        ).set_index(["group1", "group2"])

        multi_groupby = create_multi_groupby(df, df_2, ["group1", "group2"])

        def func(df1, df2):
            return (df1 + df2).iloc[0]

        result = multi_groupby.apply(func)
        expected = df + df_2.reindex(df.index)
        assert_frame_equal(result, expected)

    def test_apply_args_kwargs(self):
        df = pd.DataFrame(
            {
                "group1": [1, 1, 2, 2, 3, 3],
                "group2": [1, 2, 1, 2, 1, 2],
                "value": [1, 2, 3, 4, 5, 6],
            }
        ).set_index(["group1", "group2"])
        df_2 = pd.DataFrame(
            {
                "group1": [1, 1, 1, 2, 3, 3],
                "group2": [1, 2, 3, 1, 1, 2],
                "value": [11, 12, 13, 14, 15, 16],
            }
        ).set_index(["group1", "group2"])

        multi_groupby = create_multi_groupby(df, df_2, ["group1", "group2"])

        def func(df1, df2, a, b, c=1):
            return (df1 + df2).iloc[0] + a + b + c

        result = multi_groupby.apply(func, 1, b=2, c=3)
        expected = df + df_2.reindex(df.index) + 1 + 2 + 3
        assert_frame_equal(result, expected)


def test_select_flatten():
    from mobgap.utils.df_operations import flatten_multiindex, select

    cols = pd.MultiIndex.from_tuples(
        [("all", "", "count"), ("all", "speed", "mean"), ("long", "speed", "mean")], names=["bin", "measure", "stat"]
    )
    df = pd.DataFrame([[2, 1, 3]], columns=cols)
    result = df.pipe(select, [cols[1], cols[0], ("absent", "", "count")]).pipe(
        flatten_multiindex, levels=["measure", "stat"], name="outcome"
    )
    assert result.columns.names == ["bin", "outcome"]
    assert result.columns.tolist() == [("all", "count"), ("all", "speed__mean")]
    assert df.pipe(flatten_multiindex).columns.tolist() == ["all__count", "all__speed__mean", "long__speed__mean"]
    assert df.T.pipe(flatten_multiindex, levels=[0, 2], axis=0, sep="-").index[1] == ("all-mean", "speed")
    assert df.columns.equals(cols)


def test_iter_bins_and_materialized_bins():
    from mobgap.utils.df_operations import cut_into_overlapping_bins, iter_bins

    df = pd.DataFrame({"t": [1, 10, 11, 30, None]})
    bins = [("all", None), ("short", (None, 10)), ("middle", (10, 30)), ("long", (10, None)), ("empty", (30, None))]
    groups = dict(iter_bins(df, "t", bins))
    assert {key: group.index.tolist() for key, group in groups.items()} == {
        "all": [0, 1, 2, 3, 4],
        "short": [0, 1],
        "middle": [2, 3],
        "long": [2, 3],
        "empty": [],
    }
    result = df.pipe(cut_into_overlapping_bins, "t", bins)
    assert result["bin"].cat.categories.tolist() == list(groups)
    assert_frame_equal(result, cut_into_overlapping_bins(df, "t", dict(bins)))
    assert_frame_equal(result.drop(columns="bin"), pd.concat(groups.values()))


def test_expected_groups_preserve_observed_and_distinguish_unknown_totals():
    from mobgap.utils.df_operations import apply_aggregations

    data = pd.DataFrame({"day": [1, 2], "x": [None, 0.0]})
    result = apply_aggregations(
        data, [("x", ["count", "size", "sum", "mean"])], groupby="day", expected_groups=pd.Index([2, 3, 3], name="day")
    )
    assert result.index.tolist() == [1, 2, 3]
    assert result["count", "x"].tolist() == [0, 1, 0]
    assert result["size", "x"].tolist() == [1, 1, 0]
    assert pd.isna(result["sum", "x"].loc[1])
    assert result["sum", "x"].loc[[2, 3]].tolist() == [0, 0]
    assert pd.isna(result["mean", "x"].loc[3])


@pytest.mark.parametrize("empty", [False, True])
def test_expected_groups_pass_empty_inputs_to_custom_functions(empty):
    from mobgap.utils.df_operations import CustomOperation, apply_aggregations

    data = pd.DataFrame({"day": [3, 1, 3], "value": [7, 4, 5]})
    if empty:
        data = data.iloc[:0]

    def first_or_missing(values):
        return -1 if values.empty else values.iloc[0]

    result = apply_aggregations(
        data,
        [
            ("value", first_or_missing),
            CustomOperation(None, lambda group: (len(group), group["value"].sum()), [("rows", ""), ("total", "value")]),
        ],
        groupby="day",
        expected_groups=pd.Index([3, 2, 1], name="day"),
    )
    assert result.index.tolist() == [1, 2, 3]
    assert result["first_or_missing", "value"].tolist() == ([-1, -1, -1] if empty else [4, -1, 7])
    assert result["rows", ""].tolist() == ([0, 0, 0] if empty else [1, 0, 2])
    assert result["total", "value"].tolist() == ([0, 0, 0] if empty else [4, 0, 12])


@pytest.mark.parametrize("custom", [True, False])
@pytest.mark.parametrize("absent", [True, False])
def test_aggregation_context_identifies_group_and_function(custom, absent):
    import warnings

    from mobgap.utils.df_operations import CustomOperation, apply_aggregations

    data = pd.DataFrame({"day": [1, 2], "bin": ["short", "long"], "x": [10, 20]}, index=[0, 0])
    expected = pd.MultiIndex.from_tuples([(3, "missing")], names=["day", "bin"])
    calls = []

    def check(values):
        calls.append(len(values))
        if values.empty or (not absent and values.iloc[0] == 20):
            warnings.warn("suspect", RuntimeWarning, stacklevel=1)
            raise LookupError("bad value")
        return 1

    op = CustomOperation("x", check, ("output", "x")) if custom else ("x", ["mean", check])
    with (
        pytest.warns(RuntimeWarning, match="suspect") as caught,
        pytest.raises(LookupError, match="bad value") as error,
    ):
        apply_aggregations(data, [op], groupby=["day", "bin"], expected_groups=expected)
    assert calls == ([1, 1, 0] if absent else [1, 1])
    for context in (str(caught[0].message), " ".join(error.value.__notes__)):
        assert "check" in context and "identifier='x'" in context
        assert ("day=3" if absent else "day=2") in context
        assert ("bin='missing'" if absent else "bin='long'") in context
        if custom:
            assert "output" in context


def test_reduction_key_error_is_not_a_missing_column():
    from mobgap.utils.df_operations import apply_aggregations

    def broken(values):
        raise KeyError("inside function")

    with pytest.raises(KeyError, match="inside function") as error:
        apply_aggregations(pd.DataFrame({"x": [1]}), [("x", ["mean", broken])], missing_columns="ignore")
    assert "broken" in " ".join(error.value.__notes__)


def test_named_reduction_error_identifies_bad_group():
    from mobgap.utils.df_operations import apply_aggregations

    data = pd.DataFrame({"day": ["a", "b"], "x": [1, "bad"]})
    with pytest.raises(TypeError) as error:
        apply_aggregations(data, [("x", ["count", "mean"])], groupby="day")
    notes = " ".join(error.value.__notes__)
    assert "day='b'" in notes and "function='mean'" in notes and "identifier='x'" in notes


@pytest.mark.parametrize("multiple_frames", [True, False])
def test_group_apply_context(multiple_frames):
    from mobgap.utils.df_operations import multilevel_groupby_apply_merge

    data = pd.DataFrame({"day": ["a", "b"], "x": [1, 2]}).set_index("day")

    def compare(group, *others, keys):
        if group["x"].iat[0] == 2:
            raise ValueError(keys)
        return 0

    with pytest.raises(ValueError, match="failed") as caught:
        if multiple_frames:
            create_multi_groupby(data, data, "day").apply(compare, keys="failed")
        else:
            multilevel_groupby_apply_merge(data, [("day", compare)], keys="failed")
    notes = " ".join(caught.value.__notes__)
    assert "day='b'" in notes and "compare" in notes


def test_missing_input_warns_once_for_all_groups():
    from mobgap.utils.df_operations import apply_aggregations

    data = pd.DataFrame({"day": ["a", "b"]})
    with pytest.warns(UserWarning) as caught:
        apply_aggregations(data, [("x", ["count", "mean"])], groupby="day")
    assert len(caught) == 1
    message = str(caught[0].message)
    assert "count" in message and "mean" in message and "day=" not in message


def test_grouped_callable_preserves_pandas_scalar_and_nullable_integer_results():
    from mobgap.utils.df_operations import apply_aggregations

    data = pd.DataFrame({"day": [1, 1, 2], "x": [2, 2, 3], "y": pd.array([2**53 + 1, 2, None], dtype="Int64")})

    def first_or_none(values):
        return None if values.isna().all() else values.iloc[0]

    result = apply_aggregations(data, [("x", pd.Series.mode), ("y", first_or_none)], groupby="day")
    assert result["mode", "x"].tolist() == [2, 3]
    assert result["first_or_none", "y"].dtype == pd.Int64Dtype()
    assert int(result["first_or_none", "y"].iloc[0]) == 2**53 + 1
    assert pd.isna(result["first_or_none", "y"].iloc[1])


@pytest.mark.parametrize("empty", [False, True])
def test_absent_group_extracts_single_quantile(empty):
    from mobgap.utils.df_operations import apply_aggregations

    data = pd.DataFrame({"day": [1], "x": [3.0]})
    if empty:
        data = data.iloc[:0]

    def median(values):
        return values.quantile([0.5])

    out = apply_aggregations(data, [("x", median)], groupby="day", expected_groups=pd.Index([1, 2], name="day"))
    assert pd.api.types.is_numeric_dtype(out["median", "x"])
    assert pd.isna(out["median", "x"].loc[2])
    if not empty:
        assert out["median", "x"].loc[1] == 3


def test_absent_groups_preserve_integer_precision_across_reductions():
    from mobgap.utils.df_operations import CustomOperation, apply_aggregations

    large = 2**53 + 1
    data = pd.DataFrame({"day": [1], "x": [large], "y": pd.array([large], dtype="Int64")})

    def first(values):
        return float("nan") if values.empty else values.iloc[0]

    def pair(values):
        return (None, 0.5) if values.empty else (values.iloc[0], 1.5)

    result = apply_aggregations(
        data,
        [("x", "max"), ("y", first), CustomOperation("x", pair, [("first", "x"), ("fraction", "x")])],
        groupby="day",
        expected_groups=pd.Index([1, 2], name="day"),
    )
    for column in [("max", "x"), ("first", "y"), ("first", "x")]:
        assert int(result[column].loc[1]) == large
        assert pd.isna(result[column].loc[2])
    assert result["fraction", "x"].tolist() == [1.5, 0.5]
