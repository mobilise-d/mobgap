from __future__ import annotations

import typing
import warnings
from types import MappingProxyType
from typing import Final, Self

import numpy as np
import pandas as pd
from tpcp import cf
from tpcp.misc import set_defaults

from mobgap.aggregation.base import BaseAggregator, base_aggregator_docfiller


def _custom_quantile_90(x: pd.Series) -> float:
    """Calculate the 90th percentile of the passed data."""
    if x.isna().all():
        return np.nan
    return np.nanpercentile(x, 90)


def _custom_quantile_10(x: pd.Series) -> float:
    """Calculate the 10th percentile of the passed data."""
    if x.isna().all():
        return np.nan
    return np.nanpercentile(x, 10)


@base_aggregator_docfiller
class GenericAggregator(BaseAggregator):
    """Aggregate configurable walking-bout outcome columns across duration groups.

    This aggregator automatically detects all columns in the input DataFrame, except the duration, walking-bout ID,
    and grouping columns. It computes the mean, median, standard deviation, and 10th and 90th percentiles for each
    duration group. To count each bout once, use the four ranges
    ``t <= 10``, ``10 < t <= 30``, ``30 < t <= 60`` and ``t > 60``, where ``t`` is the duration in seconds.
    Their counts add up to the total across all bouts with a known duration. The groups for bouts longer
    than 10 or 30 seconds overlap these ranges.

    The original Mobilise-D studies did not use the ``t <= 10`` and ``30 < t <= 60`` groups.
    These additional groups can give a fuller picture of how outcomes vary with bout duration,
    but have not been validated for deriving clinically relevant outcomes.

    Each contributing WB has equal weight. The default statistics omit NaN and infinite values per measure.
    Custom metrics receive NaN in place of either infinity. SD is sample SD (ddof=1).
    These are distributions of bout summaries, not pooled signal estimates. Duration filters use an exclusive lower
    and inclusive upper bound. Run this aggregator explicitly after calculating secondary outcomes; primary-DMO
    validity masks are not applied automatically. Supply only non-turn WB outcomes. Keep raw turn metadata and
    individual turn outcomes in separate tables rather than passing them to this WB aggregator.

    Depending on available columns in the input data, calculated parameters will be added to a distinct column
    in the aggregated data.

    By default, all walking bouts belong to one recording. When grouping is enabled, supply
    ``expected_groups`` to include processed, eligible groups with zero detected walking bouts.
    The output contains the union of observed and expected groups. Groups with no contributing bouts have
    missing values for the default statistics. For an empty duration group, the pandas aggregations
    ``"count"``, ``"size"`` and ``"nunique"`` return zero. Other named reductions have missing results.
    Custom callables receive an empty Series for each group without bouts. Their return value determines
    the result for that group. A group with bouts but no valid measurements still passes one NaN per bout.

    Output names combine duration group, input column and statistic using the same separators as
    ``MobilisedAggregator``. For example, ``all__rms_acc_is__p90``
    refers to the 90th percentile of root mean square acceleration in the vertical (``is``) direction across all WBs.


    Parameters
    ----------
    groupby
        A list of columns to group the data by. Based on the resulting groups, the aggregations are calculated.
        Possible groupings are e.g. by participant, recording date, or trial.
        The ``cvs_sdmo_data`` preset groups by visit type, participant ID and measurement date.
    duration_filters
        Duration groups. If not provided, uses the default groups.
    metrics
        Definition of metrics to compute for each column. If not provided, uses the defaults provided in
        `PredefinedParameters`.
    unique_wb_id_column
        The name of the column (or index level) containing a unique identifier for every walking bout.
        The id does not have to be unique globally, but only within the groups defined by ``groupby``.
        Aka ``wb_dmos.reset_index().set_index([*groupby, unique_wb_id_column]).index.is_unique`` must be ``True``.

    Other Parameters
    ----------------
    %(other_parameters)s
    wb_dmos_mask
        A boolean DataFrame with the same shape the ``wb_dmos`` indicating the validity of every measure.
        See ``MobilisedAggregator`` for more details.
        This parameter defaults to None, meaning
        that no masking will be performed. However, to align this with the main aggregator and allow flexibility,
        this parameter is defined.

    Attributes
    ----------
    aggregated_data_
        A dataframe containing the aggregated results.
        The index of the dataframe contains the ``groupby_columns``. Consequently, there is one row which
        aggregation results for each group.
    filtered_wb_dmos_
        An updated version of ``wb_dmos`` with implausible entries removed based on ``wb_dmos_mask``.
        ``filtered_wb_dmos_`` will have the groupby columns and the ``unique_wb_id_column`` set as index.
    """

    groupby: typing.Sequence[str] | None
    unique_wb_id_column: str
    wb_dmos_mask: pd.DataFrame
    filtered_wb_dmos_: pd.DataFrame

    # Other Parameters
    wb_dmos: pd.DataFrame

    class PredefinedParameters:
        cvs_sdmo_data: Final = MappingProxyType(
            {
                "groupby": ["visit_type", "participant_id", "measurement_date"],
                "unique_wb_id_column": "wb_id",
                "duration_filters": {
                    "all": (0, np.inf),
                    "wb_0_10": (-np.inf, 10),
                    "wb_10_30": (10, 30),
                    "wb_10": (10, np.inf),
                    "wb_30": (30, np.inf),
                    "wb_30_60": (30, 60),
                    "wb_60": (60, np.inf),
                },
                "metrics": {
                    "mean": "mean",
                    "median": "median",
                    "std": "std",
                    "p10": _custom_quantile_10,
                    "p90": _custom_quantile_90,
                },
            }
        )

        single_recording: Final = MappingProxyType(
            {
                "groupby": None,
                "unique_wb_id_column": "wb_id",
                "duration_filters": cvs_sdmo_data["duration_filters"],
                "metrics": cvs_sdmo_data["metrics"],
            }
        )

    @set_defaults(**{k: cf(v) for k, v in PredefinedParameters.single_recording.items()})
    def __init__(
        self,
        groupby: typing.Sequence[str] | None,
        *,
        duration_filters: dict[str, tuple[float, float]],
        metrics: dict[str, typing.Callable | str],
        unique_wb_id_column: str,
    ) -> None:
        self.groupby = groupby
        self.duration_filters = duration_filters
        self.metrics = metrics
        self.unique_wb_id_column = unique_wb_id_column

    @base_aggregator_docfiller
    def aggregate(
        self,
        wb_dmos: pd.DataFrame,
        *,
        expected_groups: pd.Index | None = None,
        wb_dmos_mask: pd.DataFrame | None = None,
    ) -> Self:
        """%(aggregate_short)s.

        Parameters
        ----------
        %(aggregate_para)s
        wb_dmos_mask
            A boolean DataFrame with the same shape the ``wb_dmos`` indicating the validity of every measure.
            If the DataFrame contains a ``NaN`` value, this is interpreted as ``True``, assuming no checks were applied
            to this value and the corresponding measure is regarded as plausible.

        %(aggregate_return)s
        """
        self.wb_dmos = wb_dmos
        self.expected_groups = expected_groups
        self.wb_dmos_mask = wb_dmos_mask
        groupby = self.groupby if self.groupby is None else list(self.groupby)
        duration_col = "duration_s"

        exclude_cols = {duration_col, self.unique_wb_id_column}
        exclude_cols.update(groupby or [])
        value_cols = [c for c in wb_dmos.columns if c not in exclude_cols]

        expected_index = self._normalize_expected_groups(expected_groups, groupby)
        index_cols = [*(groupby or []), self.unique_wb_id_column]
        available_cols = set(wb_dmos.columns).union(wb_dmos.index.names)
        if wb_dmos.index.empty and not value_cols and not set(index_cols).issubset(available_cols):
            # An empty recording can lack the columns needed to build a WB index.
            self.filtered_wb_dmos_ = wb_dmos.copy()
        else:
            if groupby and not set(groupby).issubset(available_cols):
                raise ValueError(f"Not all groupby columns {groupby} found in the passed dataframe.")

            data_correct_index = self._index_bouts(wb_dmos, index_cols)
            if not data_correct_index.index.is_unique:
                raise ValueError(
                    f"The passed data contains multiple entries for the same groupby columns {groupby}. "
                    "Make sure that the passed data in `unique_wb_id_column` is unique for every groupby "
                    "column combination."
                )

            self.filtered_wb_dmos_ = self._apply_mask(data_correct_index, wb_dmos_mask, index_cols).replace(
                [np.inf, -np.inf], np.nan
            )

        if not value_cols:
            warnings.warn(
                "No valid columns to aggregate found in the passed dataframe.",
                stacklevel=2,
            )
            if expected_index is not None and len(wb_dmos):
                observed = wb_dmos.reset_index().set_index(groupby).index.dropna().unique()
                self.aggregated_data_ = self._reindex_expected_groups(pd.DataFrame(index=observed), expected_index)
            else:
                self.aggregated_data_ = pd.DataFrame(index=expected_index)
            return self

        # select filters and aggregations
        # Resulting column names: f"{group_name}__{col}__{metric_name}" following the convention for the primary DMOs
        filters_and_aggs = self._select_filters_and_aggregations(value_cols)

        # Determine the groups before filtering. A duration filter can exclude all bouts of a recording.
        if expected_index is None:
            result_index = pd.Index(["all_wbs"])
        else:
            observed = data_correct_index.index.droplevel(self.unique_wb_id_column).dropna().unique()
            result_index = self._reindex_expected_groups(pd.DataFrame(index=observed), expected_index).index

        aggregated_results = []
        for query, agg in filters_and_aggs:
            filtered = self.filtered_wb_dmos_.query(query) if query is not None else self.filtered_wb_dmos_
            grouping = groupby or pd.Series("all_wbs", index=filtered.index)
            result = filtered.groupby(grouping, observed=True).agg(**agg)
            # Groupby skips absent groups. Only evaluate these, preserving results for all-NaN groups.
            missing = result_index.difference(result.index, sort=False)
            if len(missing):
                empty = self._aggregate_empty_groups(filtered, agg, missing)
                result = pd.concat([result, empty]) if len(result) else empty
            aggregated_results.append(result.reindex(result_index))
        self.aggregated_data_ = pd.concat(aggregated_results, axis=1)
        return self

    @staticmethod
    def _aggregate_empty_groups(data: pd.DataFrame, aggregations: dict, groups: pd.Index) -> pd.DataFrame:
        empty_results = {}
        for name, (column, func) in aggregations.items():
            if callable(func):
                empty_results[name] = [func(data[column].iloc[:0]) for _ in groups]
            else:
                empty_results[name] = 0 if func in {"count", "size", "nunique"} else np.nan
        return pd.DataFrame(empty_results, index=groups)

    @staticmethod
    def _index_bouts(data: pd.DataFrame, index_cols: list[str]) -> pd.DataFrame:
        keys = [col if col in data.columns else data.index.get_level_values(col) for col in index_cols]
        return data.set_index(keys).sort_index()

    def _apply_mask(self, data: pd.DataFrame, mask: pd.DataFrame | None, index_cols: list[str]) -> pd.DataFrame:
        if mask is None:
            return data.copy()

        indexed_mask = self._index_bouts(mask.fillna(True), index_cols).astype(bool)
        if not data.index.equals(indexed_mask.index):
            raise ValueError(
                "The data mask seems to be missing some data indices. "
                "`wb_dmos_mask` must have exactly the same indices as `wb_dmos` after grouping."
            )
        if not data.columns.equals(indexed_mask.columns):
            raise ValueError("`wb_dmos_mask` must have exactly the same columns as `wb_dmos` after grouping.")

        filtered = data.where(indexed_mask)
        if "duration_s" in data.columns:
            filtered.loc[~indexed_mask["duration_s"], :] = np.nan
        return filtered

    def _select_filters_and_aggregations(self, value_cols: list[str]) -> list[tuple[str, dict]]:
        duration_col = "duration_s"
        duration_filters = self.duration_filters
        if duration_col not in self.wb_dmos.columns and "all" not in self.duration_filters:
            raise ValueError(
                "the data does not contain 'duration_s' column AND no 'all' duration filter (using all walking bouts) "
                "exists. This configuration is ambiguous and cannot be resolved."
            )
        if duration_col not in self.wb_dmos.columns:
            warnings.warn(
                "Filters based on walking bout duration cannot be applied, "
                "because the data does not contain a 'duration_s' column.",
                stacklevel=2,
            )
            duration_filters = {"all": self.duration_filters["all"]}

        filters_and_aggs = []
        for group_name, (low, high) in duration_filters.items():
            if low == 0 and np.isinf(high):
                query = None
            elif np.isneginf(low):
                query = f"{duration_col} <= {high}"
            elif np.isinf(high):
                query = f"{duration_col} > {low}"
            else:
                query = f"{duration_col} > {low} & {duration_col} <= {high}"
            agg_dict = {}
            for col in value_cols:
                for metric_name, func in self.metrics.items():
                    agg_dict[f"{group_name}__{col}__{metric_name}"] = (col, func)
            filters_and_aggs.append((query, agg_dict))
        return filters_and_aggs
