"""Collect Series results from signal regions into indexed DataFrames."""

from collections.abc import Iterator
from dataclasses import fields
from typing import Any, Generic, TypeVar, Union, overload

import pandas as pd
from tpcp import misc
from tpcp.misc import BaseTypedIterator, TypedIteratorResultTuple

from mobgap.pipeline._gs_iterator import Region, RegionDataTuple, iter_gs

ResultT = TypeVar("ResultT")


def _assemble_series(values: list[pd.Series], index: pd.Index) -> pd.DataFrame:
    positions = [i for i, value in enumerate(values) if value is not BaseTypedIterator.NULL_VALUE]
    result = pd.DataFrame([values[i] for i in positions])
    result.index = index.take(positions)
    return result


@overload
def aggregate_series(
    data_type: type[ResultT],
    raw_results: list[TypedIteratorResultTuple[tuple[Region, pd.DataFrame], ResultT]],
    *,
    index: pd.Index,
) -> dict[str, pd.DataFrame]: ...


@overload
def aggregate_series(
    data_type: str,
    raw_results: list[TypedIteratorResultTuple[tuple[Region, pd.DataFrame], ResultT]],
    *,
    index: pd.Index,
) -> pd.DataFrame: ...


def aggregate_series(
    data_type: Union[type[ResultT], str],
    raw_results: list[TypedIteratorResultTuple[tuple[Region, pd.DataFrame], ResultT]],
    *,
    index: pd.Index,
) -> Union[dict[str, pd.DataFrame], pd.DataFrame]:
    """Assemble Series from pre-cut regions into one indexed DataFrame per result field.

    For a single Series field, use ``partial(aggregate_series, "sdmos", index=regions.index)`` as its
    named aggregation. Other fields can then use different aggregations.

    If all fields contain Series, use ``partial(aggregate_series, index=regions.index)`` as the ``aggregations``
    argument of :class:`~tpcp.misc.TypedIterator` with tpcp versions supporting callable aggregations.
    With older versions, use the default iterator and call
    ``aggregate_series(Results, iterator.raw_results_, index=regions.index)`` after iteration.

    Parameters
    ----------
    data_type
        Name of one Series field or the result dataclass supplied by the iterator.
    raw_results
        Raw iteration results with ``(region, window)`` inputs in source order.
    index
        Unique region identifiers, including all index levels and names for empty inputs.
        The identifiers must match the yielded region IDs in order.

    Returns
    -------
    pandas.DataFrame or dict
        A DataFrame for the named field or a dictionary of DataFrames for the result dataclass.
        Series labels become columns. Each field omits its own unset rows.
    """
    ids = [row.input[0].id for row in raw_results]
    if (
        not index.is_unique
        or len(ids) != len(index)
        or (ids and index.get_indexer(ids).tolist() != list(range(len(ids))))
    ):
        raise ValueError("The region IDs must match the unique index in length and order.")
    if isinstance(data_type, str):
        return _assemble_series([getattr(row.result, data_type) for row in raw_results], index)
    if hasattr(misc, "collect_iterator_results"):
        values = misc.collect_iterator_results(data_type, raw_results)
    else:
        # tpcp through 3.7 supports direct assembly from raw_results_ only.
        values = {field.name: [getattr(row.result, field.name) for row in raw_results] for field in fields(data_type)}
    return {name: _assemble_series(rows, index) for name, rows in values.items()}


class RegionIterator(BaseTypedIterator[RegionDataTuple, ResultT], Generic[ResultT]):
    """Iterate signal regions and assemble each Series result field into a DataFrame.

    Each iteration yields ``((region, window), result)`` using the existing :class:`Region` type. Read additional
    metadata directly from the source table, for example ``regions.loc[region.id, "label"]``. The iterator only
    slices data and assembles results; any signal preparation or coordinate rebasing belongs in the loop body.

    Define a result dataclass with Series fields and pass it as ``data_type``. Assign one Series to each field in
    the loop. After iteration, the same field in ``results_`` contains a DataFrame whose columns are the Series
    labels and whose rows preserve the source region index and order, including all MultiIndex levels. Series names
    are ignored, different Series labels are aligned as columns, and unset results are omitted independently for each
    field. MultiIndex Series labels become MultiIndex columns with the same level names.
    There are no coordinate offsets or statistical reductions. An empty iteration produces empty DataFrames
    with the source index schema and no columns.

    The iterator retains window data and individual results in ``raw_results_``. Reusing it starts a fresh iteration.

    Parameters
    ----------
    data_type
        A caller-defined result dataclass. Every field is assembled from Series into a DataFrame by default.
        As with :class:`~tpcp.misc.BaseTypedIterator`, field types differ between individual and assembled results.
    aggregations
        Optional custom assembly functions, as in :class:`GsIterator`. These override the default for named fields
        and can also assemble other result types. On tpcp versions supporting a single aggregation callable,
        that callable controls all fields.
    """

    def iterate(self, data: pd.DataFrame, region_list: pd.DataFrame) -> Iterator[tuple[RegionDataTuple, ResultT]]:
        """Yield half-open positional windows and empty typed results.

        Parameters
        ----------
        data
            Signal data. Slicing uses sample positions and preserves the original data index.
        region_list
            Table with integer ``start``/``end`` sample positions relative to ``data`` and unique row identifiers.
            Its Index or MultiIndex provides the complete region identity. Rows can overlap or be unsorted.
            Other columns remain in this table and are not copied into ``Region`` or the results.

        Yields
        ------
        region_data
            Existing ``Region`` and the signal slice. ``region.id`` is the original index label or composite tuple.
            For a MultiIndex, ``region.id_origin`` is ``None``; assembled results retain all index-level names.
        result
            An empty instance of ``data_type`` to fill inside the loop.
        """
        self._region_index = region_list.index.copy()
        numbered = region_list[["start", "end"]].reset_index(drop=True).rename_axis("region_position")
        windows = (
            RegionDataTuple(
                Region(self._region_index[region.id], region.start, region.end, region_list.index.name), window
            )
            for region, window in iter_gs(data, numbered, id_col="region_position")
        )
        yield from self._iterate(windows)

    def _agg_result(self, raw_results: list[BaseTypedIterator.IteratorResult]) -> tuple[dict[str, Any], dict[str, Any]]:
        results, additional = super()._agg_result(raw_results)
        if callable(self.aggregations):
            return results, additional

        # tpcp collects fields without a named aggregation into lists.
        custom_fields = dict(self.aggregations)
        for name, values in results.items():
            if name not in custom_fields:
                results[name] = _assemble_series(values, self._region_index)
        return results, additional
