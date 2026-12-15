"""Index alignment shared by grouped DataFrame operations and aggregators."""

import contextlib
from collections.abc import Sequence
from typing import Optional

import pandas as pd


def normalize_expected_groups(
    expected_groups: Optional[pd.Index],
    groupby: Optional[Sequence[str]],
) -> Optional[pd.Index]:
    """Validate expected group labels and return a unique index.

    Pass an Index for a single grouping key or a MultiIndex for several keys.
    Level names must match the grouping keys in order. Missing labels are rejected.
    With grouping disabled, pass None for both arguments.
    """
    if not groupby:
        if expected_groups is not None:
            raise ValueError("`expected_groups` can only be used when `groupby` is set.")
        return None

    groupby_list = [groupby] if isinstance(groupby, str) else list(groupby)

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


def _align_categorical_level(observed_level: pd.Index, expected_level: pd.Index) -> pd.Index:
    if (
        isinstance(observed_level.dtype, pd.CategoricalDtype)
        and not isinstance(expected_level.dtype, pd.CategoricalDtype)
        and expected_level.isin(observed_level.dtype.categories).all()
    ):
        return expected_level.astype(observed_level.dtype)
    return expected_level


def _align_expected_categorical_levels(observed_index: pd.Index, expected_index: pd.Index) -> pd.Index:
    if observed_index.nlevels == 1:
        return _align_categorical_level(observed_index, expected_index)

    changed = False
    aligned_levels = []
    for i in range(observed_index.nlevels):
        exp_lvl = expected_index.get_level_values(i)
        aligned_lvl = _align_categorical_level(observed_index.get_level_values(i), exp_lvl)
        if aligned_lvl is not exp_lvl:
            changed = True
        aligned_levels.append(aligned_lvl)
    if not changed:
        return expected_index
    return pd.MultiIndex.from_arrays(aligned_levels, names=expected_index.names)


def group_index(observed: pd.Index, expected: pd.Index) -> pd.Index:
    """Combine observed and expected labels without coercing empty or categorical keys."""
    if expected.empty:
        return observed
    aligned = _align_expected_categorical_levels(observed, expected)
    if observed.empty:
        with contextlib.suppress(TypeError):
            return aligned.sort_values()
        return aligned
    return observed.union(aligned)


def reindex_expected_groups(aggregated_data: pd.DataFrame, expected_index: pd.Index) -> pd.DataFrame:
    """Keep observed groups and add missing expected groups with null values.

    Use the result of :func:`normalize_expected_groups` as the expected index.
    Fill values such as zero for counts after reindexing.
    """
    return aggregated_data.reindex(group_index(aggregated_data.index, expected_index))
