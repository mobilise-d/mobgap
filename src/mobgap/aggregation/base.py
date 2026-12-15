"""Base class for aggregators."""

import contextlib
from collections.abc import Sequence
from typing import Any, Optional, Self, Unpack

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
        Must be a :class:`pandas.Index` (for a single ``groupby`` column) or :class:`pandas.MultiIndex` (for multiple
        ``groupby`` columns) whose level names exactly match ``groupby`` in order.
        Group keys must not contain missing (``NaN``/``<NA>``) values, and duplicate entries are deduplicated.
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
        Must be a :class:`pandas.Index` (for a single ``groupby`` column) or :class:`pandas.MultiIndex` (for multiple
        ``groupby`` columns) whose level names exactly match ``groupby`` in order.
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
    expected_groups: Optional[pd.Index]

    # results
    aggregated_data_: pd.DataFrame

    @base_aggregator_docfiller
    def aggregate(
        self,
        wb_dmos: pd.DataFrame,
        *,
        expected_groups: Optional[pd.Index] = None,
        **kwargs: Unpack[dict[str, Any]],
    ) -> Self:
        """%(aggregate_short)s.

        Parameters
        ----------
        %(aggregate_para)s

        %(aggregate_return)s
        """
        raise NotImplementedError

    @staticmethod
    def _normalize_expected_groups(
        expected_groups: Optional[pd.Index],
        groupby: Optional[Sequence[str]],
    ) -> Optional[pd.Index]:
        if not groupby:
            if expected_groups is not None:
                raise ValueError("`expected_groups` can only be used when `groupby` is set.")
            return None

        groupby_list = list(groupby)

        if expected_groups is None:
            raise ValueError(
                "`expected_groups` must be provided when `groupby` is set. "
                "Pass a pandas Index or MultiIndex whose level names match `groupby` "
                "(e.g., valid worn days) so groups with zero detected walking bouts are not silently dropped, "
                "or set `groupby=None` to aggregate all walking bouts together."
            )

        if not isinstance(expected_groups, pd.Index):
            raise TypeError(
                f"`expected_groups` must be a pandas Index or MultiIndex, got {type(expected_groups).__name__}."
            )

        if len(groupby_list) == 1 and isinstance(expected_groups, pd.MultiIndex):
            raise ValueError(
                f"`expected_groups` must be a single-level pandas Index when `groupby` has one column "
                f"({groupby_list}), got a MultiIndex."
            )

        if list(expected_groups.names) != groupby_list:
            raise ValueError(
                f"`expected_groups` index level names {list(expected_groups.names)} must exactly match `groupby` "
                f"({groupby_list})."
            )

        if any(expected_groups.get_level_values(i).isna().any() for i in range(expected_groups.nlevels)):
            raise ValueError("`expected_groups` must not contain missing (NaN/NA) group keys.")

        return expected_groups.unique()

    @staticmethod
    def _align_categorical_level(observed_level: pd.Index, expected_level: pd.Index) -> pd.Index:
        if (
            isinstance(observed_level.dtype, pd.CategoricalDtype)
            and not isinstance(expected_level.dtype, pd.CategoricalDtype)
            and expected_level.isin(observed_level.dtype.categories).all()
        ):
            return expected_level.astype(observed_level.dtype)
        return expected_level

    @classmethod
    def _align_expected_categorical_levels(cls, observed_index: pd.Index, expected_index: pd.Index) -> pd.Index:
        if observed_index.nlevels == 1:
            return cls._align_categorical_level(observed_index, expected_index)

        changed = False
        aligned_levels = []
        for i in range(observed_index.nlevels):
            exp_lvl = expected_index.get_level_values(i)
            aligned_lvl = cls._align_categorical_level(observed_index.get_level_values(i), exp_lvl)
            if aligned_lvl is not exp_lvl:
                changed = True
            aligned_levels.append(aligned_lvl)
        if not changed:
            return expected_index
        return pd.MultiIndex.from_arrays(aligned_levels, names=expected_index.names)

    @classmethod
    def _reindex_expected_groups(cls, aggregated_data: pd.DataFrame, expected_index: pd.Index) -> pd.DataFrame:
        if aggregated_data.index.empty:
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
