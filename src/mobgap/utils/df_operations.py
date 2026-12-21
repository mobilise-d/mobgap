"""Operations on pandas DataFrames with grouped rows or hierarchical columns."""

import warnings
from collections.abc import Hashable, Iterator, Mapping, Sequence
from functools import wraps
from typing import Any, Callable, Literal, NamedTuple, Union, Unpack

import numpy as np
import pandas as pd
from tpcp.misc import WarningErrorContext, iter_with_warning_error_context, warning_error_context

from mobgap.utils._groupby import group_index, normalize_expected_groups, reindex_expected_groups
from mobgap.utils._thresholds import within_bounds


def _get_group_with_empty_fallback(
    group: pd.core.groupby.DataFrameGroupBy, original_df: pd.DataFrame, name: Any
) -> pd.DataFrame:
    try:
        return group.get_group(name)
    except KeyError:
        # We return a frame that has the same columns as the original, but no rows.
        # We also replicate the index, just without any rows.
        index = original_df.index[:0]
        return pd.DataFrame(columns=original_df.columns, index=index)


def _function_name(func: Union[str, Callable]) -> str:
    return func if isinstance(func, str) else getattr(func, "__name__", type(func).__name__)


def _group_context(keys: Sequence[str], label: Any) -> WarningErrorContext:
    values = (label,) if len(keys) == 1 else label
    return warning_error_context("group", dict(zip(keys, values, strict=True)))


class MultiGroupByPrimaryDfEmptyError(Exception):
    """Error raised, when the primary df is empty."""


class MultiGroupBy:
    """Object representing the grouping result of multiple dataframes.

    This is used as proxy object to replicate an API similar to the normal pandas groupy object, but allowing
    to group multiple dataframes by the same index levels to apply a function to each group across all dataframes.

    See :func:`~create_multi_groupby` for the creation of this object.

    """

    _primary_groupby: pd.core.groupby.DataFrameGroupBy
    _secondary_groupbys: list[pd.core.groupby.DataFrameGroupBy]
    _kwargs: dict[str, Any]

    def __init__(
        self,
        primary_df: pd.DataFrame,
        secondary_dfs: Union[pd.DataFrame, list[pd.DataFrame]],
        groupby: Union[str, list[str]],
        **kwargs: Unpack[dict[str, Any]],
    ) -> None:
        if len(primary_df) == 0:
            raise MultiGroupByPrimaryDfEmptyError(
                "The primary df is empty and no groups could be identified. "
                "This error should be handled explicitly to decide what outputshape is desired in this case."
            )
        groupby_as_list = [groupby] if isinstance(groupby, str) else groupby
        self._kwargs = kwargs

        primary_index_cols = primary_df.index.names
        if not set(groupby_as_list).issubset(primary_index_cols):
            raise ValueError("All `groupby` columns need to be in the index of all dataframes.")

        self.primary_df = primary_df
        self.secondary_dfs = secondary_dfs
        if not isinstance(secondary_dfs, list):
            self.secondary_dfs = [secondary_dfs]
        self.groupby = groupby

    @property
    def primary_groupby(self) -> pd.core.groupby.DataFrameGroupBy:
        """The primary groupby object.

        This is the grouper created from the primary dataframe.
        """
        if not hasattr(self, "_primary_groupby"):
            self._primary_groupby = self.primary_df.groupby(level=self.groupby, **self._kwargs)
        return self._primary_groupby

    @property
    def secondary_groupbys(self) -> list[pd.core.groupby.DataFrameGroupBy]:
        """The secondary groupby objects.

        These are the groupers created from the secondary dataframes.
        """
        if not hasattr(self, "_secondary_groupbys"):
            self._secondary_groupbys = [df.groupby(level=self.groupby, **self._kwargs) for df in self.secondary_dfs]
        return self._secondary_groupbys

    def _get_secondary_vals(self, name: Union[str, tuple[str, ...]]) -> list[pd.DataFrame]:
        return [
            _get_group_with_empty_fallback(g, df, name)
            for g, df in zip(self.secondary_groupbys, self.secondary_dfs, strict=True)
        ]

    def _normalize_group_name(self, name: Union[str, tuple[str, ...]]) -> Union[str, tuple[str, ...]]:
        if isinstance(self.groupby, list) and len(self.groupby) == 1 and isinstance(name, tuple) and len(name) == 1:
            return name[0]
        return name

    def _denormalize_group_name(self, name: Union[str, tuple[str, ...]]) -> Union[str, tuple[str, ...]]:
        if isinstance(self.groupby, list) and len(self.groupby) == 1 and isinstance(name, tuple) and len(name) == 1:
            return name[0]
        return name

    def _get_group_raw_name(self, name: Union[str, tuple[str, ...]]) -> tuple[pd.DataFrame, ...]:
        return self.primary_groupby.get_group(name), *self._get_secondary_vals(name)

    def get_group(self, name: Union[str, tuple[str, ...]]) -> tuple[pd.DataFrame, ...]:
        """Get an individual group by name.

        Returns
        -------
        A tuple containing the groups from each dataframe.
        """
        return self._get_group_raw_name(self._denormalize_group_name(name))

    @property
    def groups(
        self,
    ) -> dict[Union[str, tuple[str, ...]], tuple[pd.DataFrame, ...]]:
        """A dictionary with the group names as keys and the group dataframes as values."""
        return dict(self)

    @property
    def ngroups(self) -> int:
        """The number of groups."""
        return self.primary_groupby.ngroups

    def __len__(self) -> int:
        """Get the number of groups."""
        return len(self.primary_groupby)

    def __iter__(
        self,
    ) -> Iterator[tuple[Union[str, tuple[str, ...]], tuple[pd.DataFrame, ...]]]:
        """Iterate over the groups and return a tuple with the group name and the group dataframes."""
        return ((self._normalize_group_name(name), self._get_group_raw_name(name)) for name, _ in self.primary_groupby)

    def apply(self, func: Callable, *args: Unpack[list[Any]], **kwargs: Unpack[dict[str, Any]]) -> pd.DataFrame:
        """Apply a function that takes the group values from each df as input.

        The function is expected to take n dataframes as input, where n is the number of secondary dataframes + 1.
        The expected signature is:
        ``func(group_df_prim, group_df_sec_0, group_df_sec_1, ..., *args, **kwargs)``

        """

        def _nested_func(group: pd.DataFrame, *iargs: Any, **ikwargs: Unpack[dict[str, Any]]) -> Any:
            keys = [self.groupby] if isinstance(self.groupby, str) else self.groupby
            with _group_context(keys, group.name), warning_error_context("apply", {"function": _function_name(func)}):
                secondary_vals = self._get_secondary_vals(group.name)
                return func(group, *secondary_vals, *iargs, **ikwargs)

        return self.primary_groupby.apply(_nested_func, *args, **kwargs)


def create_multi_groupby(
    primary_df: pd.DataFrame,
    secondary_dfs: Union[pd.DataFrame, list[pd.DataFrame]],
    groupby: Union[Hashable, list[str]],
    **kwargs: Unpack[dict[str, Any]],
) -> MultiGroupBy:
    """Group multiple dataframes by the same index levels to apply a function to each group across all dataframes.

    This function will return an object similar to a :class:`~pandas.core.groupby.DataFrameGroupBy` object, but with
    only the ``apply`` and ``__iter__`` methods implemented.
    This special groupby object applies a groupby to the primary dataframe, but when iterating over the groups, or
    applying a function, it will also provide the groups of the secondary dataframes by using ``loc`` with the group
    name of the primary dataframe.

    This also means that this function is much more limited than the standard groupby object, as it only supports the
    grouping by existing **named** index levels and forces all dataframes to have the same index columns.

    .. warning:: It is important to understand that we only groupy the index of the primary dataframe!
       This means if an index value only exists in one of the secondary dataframes, it will be ignored.
       We do this to be able to "just" use the normal pandas groupby API under the hood.
       We simply group the primary dataframe, get the corresponding groups from the secondary dataframes (if available)
       and inject them into all operations.

    Parameters
    ----------
    primary_df
        The primary dataframe to group by.
        Its index will be used to perform the actual grouping.
    secondary_dfs
        The secondary dataframes to group by.
    groupby
        The names of the index levels to group by.
    kwargs
        All further arguments will be passed to ``.groupby`` of all dataframes.

    Examples
    --------
    >>> df = pd.DataFrame(
    ...     {
    ...         "group1": [1, 1, 2, 3],
    ...         "group2": [1, 2, 1, 1],
    ...         "value": [1, 2, 3, 4],
    ...     }
    ... ).set_index(["group1", "group2"])
    >>> df_2 = pd.DataFrame(
    ...     {
    ...         "group1": [1, 1, 1, 2],
    ...         "group2": [1, 2, 3, 1],
    ...         "value": [11, 12, 13, 14],
    ...     }
    ... ).set_index(["group1", "group2"])
    >>> multi_groupby = create_multi_groupby(df, df_2, ["group1"])
    >>> for group, (df1, df2) in multi_groupby:
    ...     print(group)
    ...     print(df1)
    ...     print(df2)
    1
                   value
    group1 group2
    1      1           1
           2           2
                   value
    group1 group2
    1      1          11
           2          12
           3          13
    2
                   value
    group1 group2
    2      1           3
                   value
    group1 group2
    2      1          14
    3
                   value
    group1 group2
    3      1           4
    Empty DataFrame
    Columns: [value]
    Index: []

    """
    return MultiGroupBy(primary_df, secondary_dfs, groupby, **kwargs)


class CustomOperation(NamedTuple):
    """Metadata for custom aggregations and transformations.

    Parameters
    ----------
    identifier
        The data identifier to select the relevant columns from the DataFrame.
        If `None`, the entire DataFrame is used.
        Otherwise, it needs to be a valid loc indexer for the DataFrame (`df.loc[:, identifier]`).
    function
        A single callable that receives the selected data.
    column_name
        A string or tuple identifying one output column. To produce multiple columns,
        return a tuple of results and supply a list of labels in the same order.

    """

    identifier: Union[Hashable, Sequence, str, None]
    function: Callable
    column_name: Union[str, tuple[str, ...], list[Union[str, tuple[str, ...]]]]

    @property
    def _TAG(self) -> str:  # noqa: N802
        return "CustomOperation"


class MissingDataColumnsError(ValueError):
    """Error raised when the columns specified in the transformations are not found in the DataFrame."""

    def __init__(self, missing_columns: Union[Hashable, Sequence, str]) -> None:
        self.missing_columns = missing_columns
        super().__init__(
            f"The operation requires the following columns: '{missing_columns}'. They are not found in the DataFrame."
        )


def _get_data_from_identifier(
    df: pd.DataFrame, identifier: Union[Hashable, Sequence, str, None], num_levels: Union[int, None] = 1
) -> pd.DataFrame:
    if identifier is None:
        return df
    try:
        data = df.loc[:, identifier]
    except KeyError as e:
        raise MissingDataColumnsError(identifier) from e
    if num_levels:
        data_num_levels = 1 if isinstance(data, pd.Series) else data.columns.nlevels
        if data_num_levels != num_levels:
            raise ValueError(f"Data selected by '{identifier}' must have {num_levels} level(s).")
    return data


def apply_transformations(  # noqa: C901, PLR0912
    df: pd.DataFrame,
    transformations: list[Union[tuple[str, Union[callable, list[callable]]], CustomOperation]],
    *,
    missing_columns: Literal["raise", "ignore", "warn"] = "warn",
) -> pd.DataFrame:
    """Apply a set of transformations to DataFrame.

    Compared to the default pandas ``df.transform`` method, this allows  more flexibility in selecting the data to
    apply the transformations to and in defining the transformations themselves.
    In particular, it allows to apply transformations that require multiple columns as input.

    Parameters
    ----------
    df
        The DataFrame containing the data to transform.
        This can have a single or multi-level column index.
        The identifiers provided for the transformations must be valid loc identifiers for the DataFrame.

    transformations

        A list specifying which transformation functions are to the df.
        They can be provided in two ways:

        1.  As a tuple in the format `(<identifier>, <function>)`,
            where `<identifier>` is a valid loc columns-indexer for the DataFrame, and `<function>` is the function
            (or a list of functions) to apply.
            When the identfier returns a sub-dataframe with multiple columns, then the function will get this entire
            subdataframe to operate on.
            However, we always expect the function to just return a single Series with the same number of rows as the
            dataframe.

        2.  As a named tuple of type :class:`CustomOperation` taking three arguments:
            `identifier`, `function`, and `column_name`.
            `identifier` is a valid loc identifier selecting one or more columns from the dataframe, `function` is the
            (custom) transformation function or list of functions to apply, and `column_name` is the name of the
            resulting column in the output dataframe.
            `column_name` provides the name of the resulting column in the output dataframe.
            This should either be a string or a tuple of strings, matching the "depth" of the `<identifier>` used in
            the normal transformations (if a combination is provided).
            This allows for more complex transformations that require multiple columns as input.
            We also support a special case, where the custom function returns a tuple of results (e.g. two Series).
            In this case, the `column_name` should be a list of strings or tuples of strings, where each string
            corresponds to one of the results returned by the function.
            Note, that your custom function MUST return a tuple in this case (not a list or other iterable).

    missing_columns
        How to handle missing columns specified in the transformations.

        - "raise": Raise a `MissingDataColumnsError`.
        - "ignore": Ignore the missing columns and continue with the remaining transformations.
        - "warn": Issue a warning and continue with the remaining transformations (default).

    Returns
    -------
    transformed_df
        Dataframe with the transformed values.
        The columns of the transformed DataFrame are multi-level and will have the form `(*idetifier, function_name)`

    Notes
    -----
    .. warning::
        When mixing custom operations with built-in aggregations, make sure that the number of levels in the identifiers
        of the normal aggregations and the number of levels in the `column_name` attribute of the custom aggregations
        are identical.
        Otherwise, they can not be combined.


    """
    transformation_results = []
    column_names = []
    for make_transformation_context, transformation in iter_with_warning_error_context(transformations):
        with make_transformation_context("transformation"):
            if getattr(transformation, "_TAG", None) == "CustomOperation":
                identifier = transformation.identifier
                functions = [transformation.function]
                if isinstance(transformation.column_name, list):
                    col_names = transformation.column_name
                else:
                    col_names = [transformation.column_name]
            else:
                identifier, functions = transformation
                col_names = []
                if not isinstance(functions, list):
                    functions = [functions]
                for fct in functions:
                    try:
                        fct_name = fct.__name__
                    except AttributeError as e:
                        raise ValueError(
                            f"Transformation function {fct} for identifier {identifier} does not have a "
                            "`__name__`-Attribute. "
                            "Please use a named function or assign a name."
                        ) from e
                    col_names.append((identifier, fct_name))

            for make_function_context, (fct, col_name) in iter_with_warning_error_context(zip(functions, col_names)):
                function_name = _function_name(fct)
                with make_function_context(
                    "transformation_function",
                    {"identifier": identifier, "function": function_name, "column_name": col_name},
                ):
                    try:
                        data = _get_data_from_identifier(df, identifier, num_levels=None)
                    except MissingDataColumnsError as e:
                        if missing_columns == "raise":
                            raise
                        if missing_columns == "warn":
                            warnings.warn(str(e), stacklevel=1)
                        continue
                    result = fct(data)
                    if isinstance(result, tuple):
                        assert len(result) == len(col_name)
                        transformation_results.extend(result)
                        column_names.extend(col_name)
                    else:
                        transformation_results.append(result)
                        column_names.append(col_name)

    # combine results
    try:
        transformation_results = pd.concat(transformation_results, axis=1)
    except TypeError as e:
        raise ValueError(
            "The transformation results could not be concatenated. "
            "This is likely due to an unexpected return type of a custom function."
            "Please ensure that the return type is a pandas Series for all custom functions."
        ) from e
    if all(not isinstance(c, tuple) for c in column_names):
        # This should be a normal index not mutliindex
        transformation_results.columns = pd.Index(column_names)
        return transformation_results
    column_names = [col_name if isinstance(col_name, tuple) else (col_name,) for col_name in column_names]
    try:
        transformation_results.columns = pd.MultiIndex.from_tuples(column_names)
    except ValueError as e:
        raise ValueError(
            f"The expected number of column names {len(pd.MultiIndex.from_tuples(column_names))} "
            f"does not match with the actual number {transformation_results.shape[1]} of columns "
            "in the transformed DataFrame."
            "This is likely due to an unexpected return shape of a CustomOperation function."
        ) from e
    return transformation_results


def apply_aggregations(
    df: pd.DataFrame,
    aggregations: list[
        Union[
            tuple[Union[str, tuple[str, ...]], Union[Union[callable, str], list[Union[callable, str]]]], CustomOperation
        ]
    ],
    *,
    groupby: Union[str, Sequence[str], None] = None,
    expected_groups: Union[pd.Index, None] = None,
    missing_columns: Literal["raise", "ignore", "warn"] = "warn",
) -> Union[pd.Series, pd.DataFrame]:
    """Aggregate one or more columns of a DataFrame, optionally within groups.

    Use a column and a reduction for single-column summaries. Use a ``CustomOperation`` when a calculation
    needs multiple columns or produces multiple outputs. Warnings and exceptions from callbacks
    include the operation and, when grouped, the group keys. Missing columns are checked once
    for the entire input before grouped calculations.

    Parameters
    ----------
    df
        The DataFrame containing the data to aggregate.
        Aggregations are applied on individual or multiple columns of this DataFrame.
        The identifier provided in the aggregations must be a valid loc identifier for the DataFrame.

    aggregations : list
        A list specifying which aggregation functions are to be applied for which metrics and data origins.
        There are two ways to define aggregations:

        1.  As a tuple in the format `(<identifier>, <aggregation>)`.
            In this case, the operation is performed based on exactly one column from the input df.
            Therefore, <identifier> can either be a string representing the name of the column to evaluate
            (for data with single-level columns),
            or a tuple of strings uniquely identifying the column to evaluate.
            `<aggregation>` is the function or the list of functions to apply.

        2.  As a ``CustomOperation(identifier, function, column_name)``. The identifier
            selects one or more columns. Supply one callable. For multiple outputs,
            return a tuple and pass a list of output labels in the same order.
            A tuple of strings identifies a single MultiIndex column.
    groupby
        Column or index level names to group by. Each operation receives only the rows of its group.
        With ``identifier=None``, a custom operation receives all columns, including any grouping columns.
        Groups follow pandas defaults for sorting and excluding missing group keys.
        With ``None``, aggregate the entire DataFrame. Grouped sums are missing
        when the group has rows but all values are missing.
    expected_groups
        Optional Index or MultiIndex with names matching ``groupby``. Keep observed
        groups and include expected groups without rows. Absent groups get zero
        for count, size, nunique and sum. Other named summaries are missing.
        Callables receive empty inputs for absent groups.
    missing_columns
        How to handle missing columns specified in the aggregations.

        - "raise": Raise a `MissingDataColumnsError`.
        - "ignore": Ignore the missing columns and continue with the remaining aggregations.
        - "warn": Issue a warning and continue with the remaining aggregations (default).

    Returns
    -------
    aggregated_data
        Without grouping, a Series indexed by aggregation name followed by the input column levels.
        With grouping, a DataFrame with one row per group and those same labels as columns.
        Custom operations supply their own output labels via ``column_name``. All output labels must
        have the same number of levels.

    """
    manual_aggregations, agg_aggregations = _collect_manual_and_agg_aggregations(aggregations)
    if groupby is not None:
        return _apply_grouped_aggregations(
            df,
            groupby,
            agg_aggregations,
            manual_aggregations,
            missing_columns=missing_columns,
            expected_groups=expected_groups,
        )
    if expected_groups is not None:
        raise ValueError("expected_groups requires groupby.")

    agg_aggregation_results = []
    for key, functions in agg_aggregations.items():
        if not _available(df, key, functions, missing_columns):
            continue
        for make_context, func in iter_with_warning_error_context(functions):
            with make_context("aggregation", {"identifier": key, "function": _function_name(func)}):
                aggregation_result = df.agg({key: [func]})
                agg_aggregation_results.append(
                    aggregation_result.stack(level=np.arange(df.columns.nlevels).tolist(), future_stack=True)
                )
    agg_aggregation_results = pd.concat(agg_aggregation_results) if agg_aggregation_results else pd.Series()

    manual_aggregation_results = _apply_manual_aggregations(df, manual_aggregations, missing_columns)

    # if only one type of aggregation was applied, return the result directly
    if manual_aggregations and not agg_aggregations:
        return manual_aggregation_results
    if agg_aggregations and not manual_aggregations:
        return agg_aggregation_results

    # otherwise, concatenate the results
    try:
        _check_number_of_index_levels([agg_aggregation_results, manual_aggregation_results])
    except ValueError as e:
        raise ValueError(
            "The aggregation results from automatic and custom aggregation could not be concatenated. "
            "This is likely caused by an inconsistent number index levels in them."
        ) from e
    aggregation_results = pd.concat([agg_aggregation_results, manual_aggregation_results])

    return aggregation_results


def _grouping_keys(df: pd.DataFrame, groupby: Union[str, Sequence[str]]) -> list[str]:
    keys = [groupby] if isinstance(groupby, str) else list(groupby)
    # Otherwise pandas can interpret a list of unknown names as one group label per row.
    for key in keys:
        if key not in df.columns and key not in df.index.names:
            raise KeyError(key)
    return keys


def _available(
    df: pd.DataFrame,
    identifier: Union[Hashable, Sequence, None],
    functions: Sequence[Union[str, Callable]],
    missing_columns: Literal["raise", "ignore", "warn"],
    *,
    column_name: Union[Hashable, Sequence, None] = None,
) -> bool:
    # Missing columns affect every group. Warn only once, including for empty inputs.
    try:
        _get_data_from_identifier(df.iloc[:0], identifier, num_levels=None)
    except MissingDataColumnsError as e:
        if missing_columns == "ignore":
            return False
        context = {"identifier": identifier, "functions": [_function_name(f) for f in functions]}
        if column_name is not None:
            context["column_name"] = column_name
        with warning_error_context("aggregation", context):
            if missing_columns == "raise":
                raise
            warnings.warn(str(e), stacklevel=3)
        return False
    return True


def _apply_grouped_aggregations(
    df: pd.DataFrame,
    groupby: Union[str, Sequence[str]],
    reductions: dict[Union[str, tuple[str, ...]], list[Union[str, Callable]]],
    operations: list[CustomOperation],
    *,
    missing_columns: Literal["raise", "ignore", "warn"],
    expected_groups: Union[pd.Index, None],
) -> pd.DataFrame:
    keys = _grouping_keys(df, groupby)
    if expected_groups is not None:
        expected_groups = normalize_expected_groups(expected_groups, keys)
    grouped = df.groupby(keys, observed=True)

    reductions = {key: funcs for key, funcs in reductions.items() if _available(df, key, funcs, missing_columns)}
    operations = [
        op
        for op in operations
        if _available(df, op.identifier, [op.function], missing_columns, column_name=op.column_name)
    ]
    observed = grouped.size().index
    target = observed
    if expected_groups is not None:
        target = group_index(observed, expected_groups)
    missing = target.difference(observed, sort=False)
    result = _grouped_reductions(grouped, reductions, observed, target, missing)
    if not operations:
        return result

    return _combine_custom_operations(result, grouped, operations, observed, missing)


def _combine_custom_operations(
    result: pd.DataFrame,
    grouped: pd.core.groupby.DataFrameGroupBy,
    operations: list[CustomOperation],
    observed: pd.Index,
    missing: pd.Index,
) -> pd.DataFrame:
    # Build the schema before iterating so empty inputs retain the same columns.
    names = [name for op in operations for name in _custom_output_names(op)]
    levels = {len(name) if isinstance(name, tuple) else 1 for name in names}
    if len(result.columns):
        levels.add(result.columns.nlevels)
    if len(levels) != 1:
        raise ValueError("Please ensure that all aggregation results have the same number of index levels.")

    def values(label: Hashable, group: pd.DataFrame) -> list:
        with _group_context(observed.names, label):
            return [value for _, value in _manual_aggregation_values(group, operations, "raise")]

    rows = [values(label, group) for label, (_, group) in zip(observed, grouped, strict=True)]
    rows.extend(values(label, grouped.obj.iloc[:0]) for label in missing)
    custom_index = observed.append(missing) if len(missing) else observed
    # Infer each output independently before pandas can promote integers with gaps to float.
    columns = {i: _result_values(values) for i, values in enumerate(zip(*rows, strict=True))}
    custom = pd.DataFrame(columns, index=custom_index, columns=range(len(names))).reindex(result.index)
    custom.columns = pd.Index(names)
    if not len(result.columns):
        return custom
    return pd.concat([result, custom], axis=1)


def _result_values(values: Sequence) -> Sequence:
    if pd.api.types.infer_dtype(values, skipna=True) == "integer" and any(pd.isna(v) for v in values):
        return pd.array(values)
    return values


def _reduce_column(grouped: pd.core.groupby.DataFrameGroupBy, key: Hashable, func: Union[Callable, str]) -> pd.Series:
    if func == "sum":
        return grouped[[key]].sum(min_count=1).iloc[:, 0]
    # pandas requires a list or dict selection for MultiIndex columns.
    if isinstance(key, tuple):
        return grouped.agg({key: [func]}).iloc[:, 0]
    return grouped[key].agg(func)


def _named_reduction(
    grouped: pd.core.groupby.DataFrameGroupBy, key: Hashable, func: str, observed: pd.Index
) -> pd.Series:
    # Keep pandas reductions vectorized. Only diagnose individual groups on failure.
    if len(observed) == 1:
        with _group_context(observed.names, observed[0]):
            return _reduce_column(grouped, key, func)
    try:
        return _reduce_column(grouped, key, func)
    except (TypeError, ValueError, ArithmeticError) as error:
        for label, (_, group) in zip(observed, grouped, strict=True):
            with _group_context(observed.names, label):
                try:
                    group[key].groupby(np.zeros(len(group), dtype=int)).agg(func)
                except Exception as diagnostic_error:  # noqa: BLE001 - diagnostics must preserve the original error.
                    if isinstance(diagnostic_error, type(error)):
                        raise error from None
        raise


def _grouped_reductions(
    grouped: pd.core.groupby.DataFrameGroupBy, reductions: dict, observed: pd.Index, target: pd.Index, missing: pd.Index
) -> pd.DataFrame:
    columns = []
    results = []
    for key, functions in reductions.items():
        for make_context, func in iter_with_warning_error_context(functions):
            name = _function_name(func)
            with make_context("aggregation", {"identifier": key, "function": name}):
                if callable(func):
                    result = _callable_reduction(grouped, key, func, observed, missing).reindex(target)
                else:
                    result = _named_reduction(grouped, key, func, observed)
                    if func in {"count", "size", "nunique", "sum"}:
                        result = result.reindex(target, fill_value=0)
                    else:
                        if len(missing) and pd.api.types.is_integer_dtype(result.dtype):
                            result = result.convert_dtypes()
                        result = result.reindex(target)
                columns.append((name, *key) if isinstance(key, tuple) else (name, key))
                results.append(result)
    if not results:
        return pd.DataFrame(index=target)
    frame = pd.concat(results, axis=1)
    frame.columns = pd.MultiIndex.from_tuples(columns, names=[None, *grouped.obj.columns.names])
    return frame


def _callable_reduction(
    grouped: pd.core.groupby.DataFrameGroupBy, key: Hashable, func: Callable, observed: pd.Index, missing: pd.Index
) -> pd.Series:
    # SeriesGroupBy.agg calls a Python reducer once per observed group in result-index order.
    # Series.name identifies the column and the row index can repeat across groups.
    labels = iter(observed)

    def reduce_group(values: pd.Series) -> Any:
        with _group_context(observed.names, next(labels)):
            return func(values)

    # Let pandas extract scalar results and preserve nullable dtypes.
    result = _reduce_column(grouped, key, reduce_group)
    if not len(missing):
        return result

    values = []
    for label in missing:
        with _group_context(observed.names, label):
            value = func(grouped.obj[key].iloc[:0])
            if isinstance(value, (pd.Series, pd.Index, np.ndarray)) and value.size == 1:
                value = value.item()
            values.append(value)
    if (
        len(result)
        and pd.api.types.is_integer_dtype(result.dtype)
        and pd.api.types.infer_dtype(values, skipna=True) == "empty"
    ):
        return result.convert_dtypes().reindex(observed.append(missing))
    extra = pd.Series(_result_values(values), index=missing)
    return pd.concat([result, extra]) if len(result) else extra


def _collect_manual_and_agg_aggregations(
    aggregations: list[
        Union[
            tuple[Union[str, tuple[str, ...]], Union[Union[callable, str], list[Union[callable, str]]]], CustomOperation
        ]
    ],
) -> tuple[list[CustomOperation], dict[Union[str, tuple[str, ...]], list[Union[str, Callable]]]]:
    manual_aggregations = []
    agg_aggregations = {}
    for agg in aggregations:
        if getattr(agg, "_TAG", None) == "CustomOperation":
            manual_aggregations.append(agg)
        else:
            key, aggregation = agg
            if not isinstance(aggregation, list):
                aggregation = [aggregation]
            wrapped_aggregation = []
            for fct in aggregation:
                if isinstance(fct, str):
                    # skip special case string-functions (e.g. "mean")
                    wrapped_aggregation.append(fct)
                else:
                    # wrap function to prevent unexpected behavior of pd.DataFrame.agg
                    # otherwise, data is internally passed to apply element-wise instead of as whole series
                    # for user-defined functions: https://github.com/pandas-dev/pandas/issues/41768
                    wrapped_aggregation.append(_allow_only_series(fct))
            # agg function only accepts strings as identifiers for one-level columns
            if isinstance(key, tuple) and len(key) == 1:
                key = key[0]
            if not isinstance(key, (tuple, str)) or not all(isinstance(k, str) for k in key):
                raise ValueError(
                    f"The key {key} has an invalid type. "
                    "It must either be a valid column name or a tuple of column names."
                )
            agg_aggregations.setdefault(key, []).extend(wrapped_aggregation)
    return manual_aggregations, agg_aggregations


def _allow_only_series(func: callable) -> callable:
    # if data are passed to apply element-wise,
    # throw an error to ensure that they are processed as whole series
    @wraps(func)
    def wrapper(x: pd.Series) -> Any:
        if not isinstance(x, (pd.Series, pd.DataFrame)):
            raise TypeError("Only Series allowed as input.")
        return func(x)

    return wrapper


def _construct_index_from_col_name(col_name: Union[tuple[str, ...], str]) -> pd.Index:
    if isinstance(col_name, tuple):
        return pd.MultiIndex.from_tuples([col_name])
    return pd.Index([col_name])


def _custom_output_names(agg: CustomOperation) -> list[Union[str, tuple[str, ...]]]:
    if not agg.column_name:
        raise ValueError(
            "Custom aggregations always need to specify a column name that includes the metric."
            "E.g. ('icc', 'speed_error') for the ICC of the speed error."
        )
    return agg.column_name if isinstance(agg.column_name, list) else [agg.column_name]


def _manual_aggregation_values(
    df: pd.DataFrame, manual_aggregations: list[CustomOperation], missing_columns: Literal["raise", "ignore", "warn"]
) -> Iterator[tuple[Union[str, tuple[str, ...]], Any]]:
    for make_context, agg in iter_with_warning_error_context(manual_aggregations):
        agg_function = agg.function
        function_name = _function_name(agg_function)
        with make_context(
            "aggregation",
            {"identifier": agg.identifier, "function": function_name, "column_name": agg.column_name},
        ):
            try:
                data = _get_data_from_identifier(df, agg.identifier, num_levels=None)
            except MissingDataColumnsError as e:
                if missing_columns == "raise":
                    raise
                if missing_columns == "warn":
                    warnings.warn(str(e), UserWarning, stacklevel=1)
                continue

            result = agg_function(data)
            names = _custom_output_names(agg)
            values = result if isinstance(agg.column_name, list) and isinstance(result, tuple) else (result,)
            if len(names) != len(values):
                raise ValueError(
                    "The number of column names provided does not match the number of results returned by the function."
                )
            yield from zip(names, values, strict=True)


def _apply_manual_aggregations(
    df: pd.DataFrame, manual_aggregations: list[CustomOperation], missing_columns: Literal["raise", "ignore", "warn"]
) -> pd.Series:
    manual_aggregation_results = [
        pd.Series([value], index=_construct_index_from_col_name(name))
        for name, value in _manual_aggregation_values(df, manual_aggregations, missing_columns)
    ]
    if len(manual_aggregation_results) == 0:
        return pd.Series()
    try:
        _check_number_of_index_levels(manual_aggregation_results)
    except ValueError as e:
        raise ValueError(
            "Error in concatenating manual aggregation results. "
            "Please ensure that the `col_names` attribute has the same number of elements "
            "across all custom aggregations"
        ) from e
    return pd.concat(manual_aggregation_results)


def _check_number_of_index_levels(agg_results: list[Union[pd.Series, pd.DataFrame]]) -> None:
    n_levels = [result.index.nlevels for result in agg_results]
    if len(set(n_levels)) > 1:
        raise ValueError(
            "Number of index levels in results is not consistent. "
            "Please ensure that all aggregation results have the same number of index levels."
        )


def select(df: pd.DataFrame, columns: Sequence[Hashable]) -> pd.DataFrame:
    """Keep matching column labels in input order, ignoring absent labels.

    Pass complete tuples for MultiIndex columns. Use with ``df.pipe(select, columns)``.
    """
    return df.loc[:, df.columns.isin(columns)]


def flatten_multiindex(
    df: pd.DataFrame,
    levels: Union[Sequence[Union[str, int]], None] = None,
    *,
    name: Union[str, None] = None,
    sep: str = "__",
    axis: Literal[0, 1, "index", "columns"] = "columns",
) -> pd.DataFrame:
    """Join selected index levels into one level, omitting empty strings.

    By default, join all column levels. Specify levels by name or position in the
    desired join order. The new level occupies the first selected position and
    takes the supplied ``name``. Other levels keep their order and names.
    Use ``axis="index"`` for row labels. Return a new DataFrame.
    """
    index = df.columns if axis in ("columns", 1) else df.index
    if not isinstance(index, pd.MultiIndex):
        raise TypeError("The selected axis must have a MultiIndex.")
    positions = (
        list(range(index.nlevels))
        if levels is None
        else [range(index.nlevels)[level] if isinstance(level, int) else index.names.index(level) for level in levels]
    )
    if not positions or len(positions) != len(set(positions)):
        raise ValueError("Select at least one level and specify each level only once.")
    joined = pd.Index([sep.join(str(row[i]) for i in positions if str(row[i]) != "") for row in index], name=name)
    if len(positions) == index.nlevels:
        return df.set_axis(joined, axis=axis)
    arrays = [
        joined if i == positions[0] else index.get_level_values(i)
        for i in range(index.nlevels)
        if i == positions[0] or i not in positions
    ]
    return df.set_axis(pd.MultiIndex.from_arrays(arrays), axis=axis)


BinBounds = Union[tuple[Union[float, None], Union[float, None]], None]
Bins = Union[Mapping[str, BinBounds], Sequence[tuple[str, BinBounds]]]


def iter_bins(df: pd.DataFrame, column: str, bins: Bins) -> Iterator[tuple[str, pd.DataFrame]]:
    """Yield each bin name and its rows in declaration order, including empty bins.

    Supply a mapping or a sequence of unique names paired with (lower, upper]
    bounds. Use None for an open boundary. A bare None selects the entire
    frame, including missing values. Bounded intervals exclude missing values.
    Rows can occur in multiple bins. Treat the returned frames as read-only.
    """
    yield from _iter_bins(df, column, bins, tolerate_roundoff=False)


def _iter_bins(
    df: pd.DataFrame, column: str, bins: Bins, *, tolerate_roundoff: bool
) -> Iterator[tuple[str, pd.DataFrame]]:
    intervals = dict(bins)
    if not intervals or len(intervals) != len(bins):
        raise ValueError("Provide at least one bin and use unique names.")
    for label, bounds in intervals.items():
        if bounds is None:
            yield label, df
            continue
        low, high = bounds
        values = df[column]
        if tolerate_roundoff:
            mask = within_bounds(values, low, high, inclusive=(False, True))
        else:
            mask = values.notna() if low is None else values > low
            if high is not None:
                mask &= values <= high
        yield label, df.loc[mask]


def cut_into_overlapping_bins(df: pd.DataFrame, column: str, interval_dict: Bins) -> pd.DataFrame:
    """Combine the groups from :func:`iter_bins` with an ordered categorical ``bin`` column.

    Pass a mapping or ordered pairs of bin names and bounds. Each row appears once
    per matching interval, which is useful for plotting. Use :func:`iter_bins` to
    process the bins separately and avoid materializing overlapping rows together.
    """
    groups = dict(iter_bins(df, column, interval_dict))
    return (
        pd.concat(groups, names=["bin", *df.index.names])
        .reset_index("bin")
        .astype({"bin": pd.CategoricalDtype(list(groups), ordered=True)})
    )


def multilevel_groupby_apply_merge(
    df: pd.DataFrame, groupbys: list[tuple[Union[str, list[str]], Callable]], **apply_kwargs: Any
) -> pd.DataFrame:
    """Apply multiple groupby operations and merge the results.

    This function allows to apply multiple groupby operations to a DataFrame and merge the results into a
    single DataFrame.
    Each pair specifies the grouping columns and the function to apply.
    All groupby results must have the same shape to be able to merge them.

    Parameters
    ----------
    df
        The DataFrame to apply the groupby operations on.
    groupbys
        Ordered pairs of grouping columns and functions.

    Returns
    -------
    pd.DataFrame
        A DataFrame containing the results of the groupby operations.
    """

    def apply_to_group(group: pd.DataFrame, operation: Callable, keys: list[str], /, **kwargs: Any) -> Any:
        with _group_context(keys, group.name), warning_error_context("apply", {"function": _function_name(operation)}):
            return operation(group, **kwargs)

    results = [
        df.groupby(key).apply(
            apply_to_group,
            func,
            [key] if isinstance(key, str) else key,
            include_groups=False,
            **apply_kwargs,
        )
        for key, func in groupbys
    ]
    return pd.concat(results, axis=1) if results else pd.DataFrame()


__all__ = [
    "CustomOperation",
    "MultiGroupBy",
    "MultiGroupByPrimaryDfEmptyError",
    "apply_aggregations",
    "apply_transformations",
    "create_multi_groupby",
    "cut_into_overlapping_bins",
    "flatten_multiindex",
    "iter_bins",
    "multilevel_groupby_apply_merge",
    "normalize_expected_groups",
    "reindex_expected_groups",
    "select",
]
