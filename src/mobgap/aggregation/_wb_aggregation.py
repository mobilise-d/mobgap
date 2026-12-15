"""Operations shared by the walking-bout aggregators."""

from types import MappingProxyType
from typing import Final, Optional

import numpy as np
import pandas as pd

DEFAULT_DURATION_FILTERS: Final = MappingProxyType(
    {
        "all": (0, np.inf),
        "wb_0_10": (-np.inf, 10),
        "wb_10_30": (10, 30),
        "wb_10": (10, np.inf),
        "wb_30": (30, np.inf),
        "wb_30_60": (30, 60),
        "wb_60": (60, np.inf),
    }
)


def duration_query(bounds: tuple[float, float]) -> Optional[str]:
    """Build a lower-exclusive, upper-inclusive filter, keeping the all-bouts group unfiltered."""
    low, high = bounds
    if low == 0 and np.isinf(high):
        return None
    if np.isneginf(low):
        return f"duration_s <= {high}"
    if np.isinf(high):
        return f"duration_s > {low}"
    return f"duration_s > {low} & duration_s <= {high}"


def validate_bout_index(data: pd.DataFrame, groupby: Optional[list[str]]) -> None:
    """Check that the WB ID identifies a single bout within each group."""
    if not data.index.is_unique:
        raise ValueError(
            f"The passed data contains multiple entries for the same groupby columns {groupby}. "
            "Make sure that the passed data in `unique_wb_id_column` is unique for every groupby column combination."
        )


def apply_bout_mask(data: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    """Mask individual measures and exclude the entire bout if its duration is invalid."""
    if not data.index.equals(mask.index):
        raise ValueError(
            "The data mask seems to be missing some data indices. "
            "`wb_dmos_mask` must have exactly the same indices as `wb_dmos` after grouping."
        )
    filtered = data.where(mask)
    if "duration_s" in data.columns and "duration_s" in mask.columns:
        filtered = filtered.where(mask["duration_s"])
    return filtered


def quantile_90(x: pd.Series) -> float:
    """Calculate the 90th percentile, including for groups without valid values."""
    if x.isna().all():
        return np.nan
    return np.nanpercentile(x, 90)
