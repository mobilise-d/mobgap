"""Configurable walking-bout summaries."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterator, Sequence
from types import MappingProxyType
from typing import Self

import numpy as np
import pandas as pd
from tpcp import cf
from tpcp.misc import classproperty, set_defaults

from mobgap.aggregation.base import BaseAggregator, base_aggregator_docfiller
from mobgap.utils._groupby import group_index
from mobgap.utils.df_operations import BinBounds, CustomOperation, apply_aggregations, iter_bins

Reduction = str | Callable
Aggregation = tuple[str, Reduction | list[Reduction] | None] | CustomOperation
DurationBin = tuple[str, BinBounds]

_BINS: list[DurationBin] = [
    ("wb_all", None),
    ("wb_0_10", (None, 10)),
    ("wb_10_30", (10, 30)),
    ("wb_10", (10, None)),
    ("wb_30", (30, None)),
    ("wb_30_60", (30, 60)),
    ("wb_60", (60, None)),
]
_CONTINUOUS = ("duration_s", "walking_speed_mps", "stride_length_m", "cadence_spm", "stride_duration_s")
_TOTALS = ("n_raw_initial_contacts", "n_turns", "n_overlapping_turns")


def p10(values: pd.Series) -> float:
    return values.quantile(0.1)


def p90(values: pd.Series) -> float:
    return values.quantile(0.9)


def cv(values: pd.Series) -> float:
    mean = values.mean()
    return values.std() / mean if pd.notna(mean) and mean != 0 else np.nan


def _weighted_turning(data: pd.DataFrame) -> float:
    percentage = data["turning_percentage"].astype(float)
    duration = data["duration_s"].astype(float)
    weights = duration.where(percentage.notna() & (duration > 0))
    total = weights.sum()
    return (percentage * weights).sum() / total if total else np.nan


def get_default_dmo_aggregations(
    columns: Sequence[str] = (*_CONTINUOUS, *_TOTALS, "turning_percentage"),
) -> list[Aggregation]:
    """Build an editable list of primary summaries for the available bout measures.

    Each continuous measure gets a valid count, mean, median, sample standard deviation,
    10th and 90th percentiles and coefficient of variation. Duration also gets a sum in
    seconds and a separate bout count. Contacts and turns get totals. Turning percentages
    are weighted by positive duration, excluding missing percentages from both totals.
    """
    result: list[Aggregation] = []
    if "duration_s" in columns:
        result.append(CustomOperation("duration_s", pd.Series.count, ("count", "")))
    for column in _CONTINUOUS:
        if column in columns:
            stats = ["count", "mean", "median", "std", p10, p90, cv]
            if column == "duration_s":
                stats.append("sum")
            result.append((column, stats))
    result.extend((col, "sum") for col in _TOTALS if col in columns)
    if "turning_percentage" in columns and "duration_s" in columns:
        result.append(
            CustomOperation(
                ["duration_s", "turning_percentage"], _weighted_turning, ("weighted_mean", "turning_percentage")
            )
        )
    return result


def get_default_sdmo_aggregations(columns: Sequence[str]) -> list[Aggregation]:
    """Summarize every supplied secondary measure and count bouts with known duration.

    Supply only secondary outcomes and duration. Each bout has equal weight.
    """
    result: list[Aggregation] = [
        (col, ["count", "mean", "median", "std", p10, p90]) for col in columns if col != "duration_s"
    ]
    if "duration_s" in columns:
        result.extend([("duration_s", "count"), CustomOperation("duration_s", pd.Series.count, ("count", ""))])
    return result


def _preset(factory: Callable, *, multi_day: bool) -> MappingProxyType:
    return MappingProxyType(
        {
            "groupby": ["visit_type", "participant_id", "measurement_date"] if multi_day else None,
            "unique_wb_id_column": "wb_id",
            "duration_bins": _BINS.copy(),
            "aggregations": factory,
        }
    )


def _index_bouts(data: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    return data.set_index(
        [key if key in data.columns else data.index.get_level_values(key) for key in keys]
    ).sort_index()


def _validate_bout_index(data: pd.DataFrame, groupby: list[str]) -> None:
    """Check that the WB ID identifies a single bout within each group."""
    if not data.index.is_unique:
        raise ValueError(
            f"The passed data contains multiple entries for the same groupby columns {groupby}. "
            "Make sure that the passed data in `unique_wb_id_column` is unique for every groupby column combination."
        )


def _filter_bouts(
    data: pd.DataFrame, mask: pd.DataFrame | None, keys: list[str]
) -> tuple[pd.DataFrame, pd.Series | None]:
    if mask is None:
        return data, None
    valid = _index_bouts(mask, keys).fillna(True).astype(bool)
    if not data.index.equals(valid.index):
        raise ValueError("`wb_dmos_mask` must have exactly the same indices as `wb_dmos` after grouping.")
    valid = valid.reindex(columns=data.columns, fill_value=True)
    if "walking_speed_mps" in valid:
        for dependency in ("cadence_spm", "stride_length_m"):
            if dependency in valid:
                valid["walking_speed_mps"] &= valid[dependency]
    filtered = data.where(valid)
    duration_valid = valid.get("duration_s")
    if duration_valid is not None:
        filtered = filtered.where(duration_valid)
    return filtered, duration_valid


def _result_index(data: pd.DataFrame, expected: pd.Index | None) -> pd.Index:
    if expected is None:
        return pd.Index(["all_wbs"])
    observed = data.index.droplevel(-1).dropna().unique()
    return group_index(observed, expected)


def _aggregate_bins(
    data: pd.DataFrame, groups: Sequence[str], bins: list[DurationBin], specs: list[Aggregation], index: pd.Index
) -> Iterator[tuple[str, pd.DataFrame]]:
    # Reduce each bin before combining results to avoid copying the full table for overlapping bins.
    bin_key = "duration_bin"
    while bin_key in data.columns or bin_key in data.index.names:
        bin_key = "_" + bin_key
    for name, subset in iter_bins(data, "duration_s", bins):
        binned = pd.concat({name: subset}, names=[bin_key])
        if groups:
            arrays = [index.get_level_values(i) for i in range(index.nlevels)]
            expected = pd.MultiIndex.from_arrays([*arrays, [name] * len(index)], names=[*groups, bin_key])
        else:
            expected = pd.Index([name], name=bin_key)
        result = apply_aggregations(
            binned, specs, groupby=[*groups, bin_key], expected_groups=expected, missing_columns="ignore"
        )
        if groups:
            result = result.droplevel(bin_key).reindex(index)
        else:
            result.index = index
        yield name, result


def _summary_dtypes(specs: list[Aggregation]) -> dict[tuple[str, str], str]:
    """Normalize known reductions without interpreting arbitrary custom output labels."""
    dtypes = {}
    for spec in specs:
        if isinstance(spec, CustomOperation):
            if spec.function is pd.Series.count and spec.column_name == ("count", ""):
                dtypes[spec.column_name] = "Int64"
            continue
        measure, funcs = spec
        for func in funcs if isinstance(funcs, list) else [funcs]:
            if func in ("count", "size", "nunique") or (func == "sum" and measure in _TOTALS):
                dtypes[func, measure] = "Int64"
            elif func in (p10, p90, cv):
                dtypes[func.__name__, measure] = "float64"
    return dtypes


def _normalize_summary(frame: pd.DataFrame, dtypes: dict) -> pd.DataFrame:
    if not frame.columns.is_unique:
        raise ValueError("Each (aggregation, measure) pair must be unique.")
    if frame.columns.nlevels != 2:
        raise ValueError("Use (aggregation, measure) labels for custom DMO operations.")
    for column, dtype in dtypes.items():
        if column in frame:
            frame[column] = pd.to_numeric(frame[column]).astype(dtype)
    return frame


@base_aggregator_docfiller
class DmoAggregator(BaseAggregator):
    """Summarize each configured walking-bout outcome in each duration bin.

    Choose ``primary_single_recording`` (default), ``primary_multi_day``,
    ``secondary_single_recording`` or ``secondary_multi_day`` from ``PredefinedParameters``.
    The multi-day presets group by visit, participant and measurement date.
    Additional summaries and duration bins are exploratory. Use the selections in
    :mod:`mobgap.aggregation.clinical_dmos` to reproduce a particular outcome set.

    Parameters
    ----------
    groupby
        A name or sequence of column or index level names defining the result rows. None combines all bouts.
    unique_wb_id_column
        Identifier unique within each group.
    duration_bins
        Ordered pairs of name and (exclusive lower, inclusive upper) bounds in seconds.
        None indicates an open bound or, in place of a pair, an unfiltered bin.
        Bins may overlap. Only unfiltered bins are available without duration.
    aggregations
        List accepted by :func:`mobgap.utils.df_operations.apply_aggregations` or a function
        returning such a list given the measure names, including duration and excluding IDs.
        Use None or an empty list as a measure's reduction to skip it. Custom operations
        must specify (aggregation, measure) pairs. Use an empty measure for a group statistic.

    Other Parameters
    ----------------
    %(other_parameters)s
    wb_dmos_mask
        Columns without a mask and missing mask values pass. A rejected duration excludes
        the entire bout. Rejected cadence or stride length excludes walking speed.

    Attributes
    ----------
    filtered_wb_dmos_
        Indexed input after masking and replacing infinities with missing values.
    aggregated_data_
        One row per observed or expected group with column levels ``duration_bin``,
        ``measure`` and ``aggregation``. Empty bins have zero counts and totals and
        missing gait summaries. The group count includes only nonmissing durations.
        Contact and turn totals remain missing if bouts exist but no count is available.
    """

    class PredefinedParameters:
        @classproperty
        def primary_single_recording(cls) -> MappingProxyType:  # noqa: N805
            return _preset(get_default_dmo_aggregations, multi_day=False)

        @classproperty
        def primary_multi_day(cls) -> MappingProxyType:  # noqa: N805
            return _preset(get_default_dmo_aggregations, multi_day=True)

        @classproperty
        def secondary_single_recording(cls) -> MappingProxyType:  # noqa: N805
            return _preset(get_default_sdmo_aggregations, multi_day=False)

        @classproperty
        def secondary_multi_day(cls) -> MappingProxyType:  # noqa: N805
            return _preset(get_default_sdmo_aggregations, multi_day=True)

    @set_defaults(**{k: cf(v) for k, v in PredefinedParameters.primary_single_recording.items()})
    def __init__(
        self,
        groupby: Sequence[str] | None,
        *,
        unique_wb_id_column: str,
        duration_bins: list[DurationBin],
        aggregations: list[Aggregation] | Callable[[list[str]], list[Aggregation]],
    ) -> None:
        self.groupby = groupby
        self.unique_wb_id_column = unique_wb_id_column
        self.duration_bins = duration_bins
        self.aggregations = aggregations

    @base_aggregator_docfiller
    def aggregate(
        self,
        wb_dmos: pd.DataFrame,
        *,
        wb_dmos_mask: pd.DataFrame | None = None,
        expected_groups: pd.Index | None = None,
    ) -> Self:
        """%(aggregate_short)s.

        Parameters
        ----------
        %(aggregate_para)s
        wb_dmos_mask
            Boolean validity mask aligned by group and walking-bout ID.

        %(aggregate_return)s
        """
        self.wb_dmos = wb_dmos
        self.wb_dmos_mask = wb_dmos_mask
        self.expected_groups = expected_groups
        groups = [self.groupby] if isinstance(self.groupby, str) else list(self.groupby or [])
        expected = self._normalize_expected_groups(expected_groups, groups)
        keys = [*groups, self.unique_wb_id_column]
        if not set(groups).issubset(set(wb_dmos.columns).union(wb_dmos.index.names)):
            raise ValueError(f"Not all groupby columns {groups} found in the passed dataframe.")
        data = _index_bouts(wb_dmos, keys)
        _validate_bout_index(data, groups)
        index = _result_index(data, expected)
        filtered, valid = _filter_bouts(data, wb_dmos_mask, keys)
        self.filtered_wb_dmos_ = filtered.replace([np.inf, -np.inf], np.nan)
        # Exclude rejected bouts from row counts and custom operations while retaining the aligned mask result.
        eligible = self.filtered_wb_dmos_ if valid is None else self.filtered_wb_dmos_.loc[valid]
        self.aggregated_data_ = self._summarize(eligible, groups, index)
        return self

    def _summarize(self, data: pd.DataFrame, groups: list[str], index: pd.Index) -> pd.DataFrame:
        specs = self.aggregations(list(data.columns)) if callable(self.aggregations) else self.aggregations
        specs = [op for op in specs if isinstance(op, CustomOperation) or op[1]]
        bins = self.duration_bins
        if "duration_s" not in data and any(bounds is not None for _, bounds in bins):
            bins = [(name, bounds) for name, bounds in bins if bounds is None]
            if not bins:
                raise ValueError("Duration bins require duration_s.")
            warnings.warn("Skipping bounded bins because duration_s is missing.", stacklevel=3)
        # pandas cannot compute grouped standard deviations on object arrays containing pd.NA.
        numeric = [op[0] for op in specs if not isinstance(op, CustomOperation)]
        data = data.copy(deep=False)
        for column in data.columns.intersection(numeric):
            if not pd.api.types.is_object_dtype(data[column]):
                continue
            if pd.api.types.infer_dtype(data[column], skipna=True) in {
                "integer",
                "floating",
                "mixed-integer-float",
                "empty",
            }:
                data[column] = pd.to_numeric(data[column]).astype(float)
        dtypes = _summary_dtypes(specs)
        results = {}
        for name, frame in _aggregate_bins(data, groups, bins, specs, index):
            if frame.shape[1] == 0:
                continue
            results[name] = _normalize_summary(frame, dtypes)
        names = ["duration_bin", "measure", "aggregation"]
        if not results:
            return pd.DataFrame(index=index, columns=pd.MultiIndex.from_tuples([], names=names))
        result = pd.concat(results, axis=1).swaplevel(1, 2, axis=1)
        result.columns.names = names
        return result.rename_axis(index=None) if not groups else result


__all__ = ["DmoAggregator", "get_default_dmo_aggregations", "get_default_sdmo_aggregations"]
