"""Base class for aggregators."""

import contextlib
from typing import Any, Optional, Self, Union, Unpack

import pandas as pd
from tpcp import Algorithm

from mobgap._docutils import make_filldoc

base_aggregator_docfiller = make_filldoc(
    {
        "other_parameters": """
    wb_dmos
        The DMO data per walking bout passed to the ``aggregate`` method.
    expected_groups
        The expected groups to include in ``aggregated_data_``, including groups that have zero walking bouts in
        ``wb_dmos`` (e.g., valid worn days with no detected walking bouts).
        Required whenever ``groupby`` is set; must be ``None`` when ``groupby`` is ``None`` (or empty).
        Can be a :class:`pandas.Index` / :class:`pandas.MultiIndex` whose level names match ``groupby``, or a
        :class:`pandas.DataFrame` whose index levels and/or columns contain all ``groupby`` names.
        When a ``groupby`` key appears in both the columns and index of a DataFrame, the column takes precedence.
        Group keys must not contain missing (``NaN``/``<NA>``) values, and duplicate group entries are deduplicated.
        Only pass groups that completed walking-bout processing and meet your study's validity/eligibility criteria
        (e.g., valid wear-time days derived independently from recording or wear-time metadata); including unprocessed
        or invalid days will introduce zero-walking rows into downstream averages.
    """,
        "aggregated_data_": """
    aggregated_data_
        A dataframe containing the aggregated results.
        The index of the dataframe contains the ``groupby_columns``. Consequently, there is one row which
        aggregation results for each group.
    """,
        "aggregate_short": """
    Aggregate parameters across walking bouts.
    """,
        "aggregate_para": """
    wb_dmos
       The DMO data per walking bout.
       This is a dataframe with one row for every walking bout and one column for every DMO parameter.
       This should further have relevant metadata (i.e. ``participant_id``, ``visit_date``, ``wb_id``) as columns or
       indices.
       The specific requirements depend on the aggregation algorithm.
    expected_groups
        The groups that should appear in ``aggregated_data_``, including groups with zero walking bouts in
        ``wb_dmos``.
        Required whenever ``groupby`` is set; must be ``None`` when ``groupby`` is ``None`` (or empty).
        Accepts a :class:`pandas.Index` / :class:`pandas.MultiIndex` matching ``groupby`` or a
        :class:`pandas.DataFrame` containing all ``groupby`` names in its index and/or columns (columns take
        precedence if a name appears in both).
        Must not contain missing (``NaN``/``<NA>``) group keys.
        Supply only processed, eligible groups (e.g., valid wear-time days).
    """,
        "aggregate_return": """
    Returns
    -------
    self
        The instance of the class with the ``aggregated_data_`` attribute set to the aggregation results.
    """,
    },
    doc_summary="Decorator to fill common parts of the docstring for subclasses of :class:`BaseAggregator`.",
)


@base_aggregator_docfiller
class BaseAggregator(Algorithm):
    """Base class for aggregators.

    This base class should be used for all aggregation algorithms.
    Algorithms should implement the ``aggregate`` method, which will perform all relevant processing steps.
    The method should then return the instance of the class, with the ``aggregated_data_`` attribute set to the
    calculated aggregations.
    Subclasses should require ``expected_groups`` whenever grouping is enabled so processed groups with zero detected
    walking bouts remain present in ``aggregated_data_`` (see ``_normalize_expected_groups`` and
    ``_reindex_expected_groups`` for shared helpers).

    We allow that subclasses specify further parameters for the aggregate methods (hence, this baseclass supports
    ``**kwargs``).
    However, you should only use them, if you really need them and apply active checks, that they are passed correctly.
    In 99%% of the time, you should add a new parameter to the algorithm itself, instead of adding a new parameter to
    the ``aggregate`` method.

    Other Parameters
    ----------------
    %(other_parameters)s

    Attributes
    ----------
    %(aggregated_data_)s

    Notes
    -----
    You can use the :func:`~base_aggregator_docfiller` decorator to fill common parts of the docstring for your
    subclass. See the source of this class for an example.
    """

    _action_methods = ("aggregate",)

    # Other Parameters
    wb_dmos: pd.DataFrame
    expected_groups: Optional[Union[pd.Index, pd.DataFrame]]

    # results
    aggregated_data_: pd.DataFrame

    @base_aggregator_docfiller
    def aggregate(
        self,
        wb_dmos: pd.DataFrame,
        *,
        expected_groups: Optional[Union[pd.Index, pd.DataFrame]] = None,
        **kwargs: Unpack[dict[str, Any]],
    ) -> Self:
        """%(aggregate_short)s.

        Parameters
        ----------
        %(aggregate_para)s

        %(aggregate_return)s
        """
        raise NotImplementedError

    @classmethod
    def _normalize_expected_groups(
        cls,
        expected_groups: Optional[Union[pd.Index, pd.DataFrame]],
        groupby: Optional[list[str]],
    ) -> Optional[pd.Index]:
        if not groupby:
            if expected_groups is not None:
                raise ValueError("`expected_groups` can only be used when `groupby` is set.")
            return None

        if expected_groups is None:
            raise ValueError(
                "`expected_groups` must be provided when `groupby` is set. "
                "Pass a pandas Index, MultiIndex, or DataFrame containing all expected processed groups "
                "(e.g., valid worn days) so groups with zero detected walking bouts are not silently dropped, "
                "or set `groupby=None` to aggregate all walking bouts together."
            )

        if isinstance(expected_groups, pd.Index):
            index = cls._normalize_expected_groups_index(expected_groups, groupby)
        elif isinstance(expected_groups, pd.DataFrame):
            index = cls._normalize_expected_groups_dataframe(expected_groups, groupby)
        else:
            raise TypeError(
                f"`expected_groups` must be a pandas Index, MultiIndex, or DataFrame, "
                f"got {type(expected_groups).__name__}."
            )

        if any(index.get_level_values(i).isna().any() for i in range(index.nlevels)):
            raise ValueError("`expected_groups` must not contain missing (NaN/NA) group keys.")

        return index.unique()

    @staticmethod
    def _normalize_expected_groups_index(expected_groups: pd.Index, groupby: list[str]) -> pd.Index:
        level_names = list(expected_groups.names)
        if any(name is None for name in level_names):
            raise ValueError(
                f"`expected_groups` index levels must all be named and match `groupby` ({groupby}), got {level_names}."
            )
        if len(level_names) != len(groupby) or set(level_names) != set(groupby):
            raise ValueError(f"`expected_groups` index level names {level_names} do not match `groupby` ({groupby}).")
        if len(groupby) == 1:
            return (
                expected_groups.get_level_values(0) if isinstance(expected_groups, pd.MultiIndex) else expected_groups
            )
        return expected_groups.reorder_levels(groupby) if level_names != groupby else expected_groups

    @staticmethod
    def _normalize_expected_groups_dataframe(expected_groups: pd.DataFrame, groupby: list[str]) -> pd.Index:
        available = set(expected_groups.columns) | {n for n in expected_groups.index.names if n is not None}
        missing = [col for col in groupby if col not in available]
        if missing:
            raise ValueError(f"Not all groupby columns {groupby} found in `expected_groups` (missing: {missing}).")

        arrays = []
        for col in groupby:
            if col in expected_groups.columns:
                col_values = expected_groups[col]
                if isinstance(col_values, pd.DataFrame):
                    raise ValueError(f"Column '{col}' appears multiple times in `expected_groups`.")
                arrays.append(col_values)
            else:
                if expected_groups.index.names.count(col) > 1:
                    raise ValueError(f"Index level '{col}' appears multiple times in `expected_groups`.")
                arrays.append(expected_groups.index.get_level_values(col))

        return (
            pd.Index(arrays[0], name=groupby[0])
            if len(groupby) == 1
            else pd.MultiIndex.from_arrays(arrays, names=groupby)
        )

    @staticmethod
    def _align_expected_categorical_levels(observed_index: pd.Index, expected_index: pd.Index) -> pd.Index:
        if observed_index.nlevels == 1:
            if (
                isinstance(observed_index.dtype, pd.CategoricalDtype)
                and not isinstance(expected_index.dtype, pd.CategoricalDtype)
                and expected_index.isin(observed_index.dtype.categories).all()
            ):
                return expected_index.astype(observed_index.dtype)
            return expected_index

        changed = False
        aligned_levels = []
        for i in range(observed_index.nlevels):
            obs_lvl = observed_index.get_level_values(i)
            exp_lvl = expected_index.get_level_values(i)
            if (
                isinstance(obs_lvl.dtype, pd.CategoricalDtype)
                and not isinstance(exp_lvl.dtype, pd.CategoricalDtype)
                and exp_lvl.isin(obs_lvl.dtype.categories).all()
            ):
                exp_lvl = exp_lvl.astype(obs_lvl.dtype)
                changed = True
            aligned_levels.append(exp_lvl)
        if not changed:
            return expected_index
        return pd.MultiIndex.from_arrays(aligned_levels, names=expected_index.names)

    @classmethod
    def _reindex_expected_groups(cls, aggregated_data: pd.DataFrame, expected_index: pd.Index) -> pd.DataFrame:
        if aggregated_data.empty:
            target_index = cls._align_expected_categorical_levels(aggregated_data.index, expected_index)
            with contextlib.suppress(TypeError):
                target_index = target_index.sort_values()
            return aggregated_data.reindex(target_index)
        if expected_index.empty:
            return aggregated_data
        aligned_expected = cls._align_expected_categorical_levels(aggregated_data.index, expected_index)
        target_index = aggregated_data.index.union(aligned_expected)
        return aggregated_data.reindex(target_index)


__all__ = ["BaseAggregator", "base_aggregator_docfiller"]
