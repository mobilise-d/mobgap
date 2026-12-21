"""Roundoff handling for derived physical measurements."""

import math
from typing import TypeVar, Union

import numpy as np
import pandas as pd

# Absolute in the measurement's units. A relative tolerance would grow with the cutoff.
THRESHOLD_ATOL = 1e-9

_Values = TypeVar("_Values", pd.Series, pd.DataFrame, np.ndarray)


def at_most(value: float, limit: float) -> bool:
    """Compare scalar measurements without allocating arrays in per-stride checks."""
    value, limit = float(value), float(limit)
    return value <= limit or math.isclose(value, limit, abs_tol=THRESHOLD_ATOL, rel_tol=0)


def within_bounds(
    values: _Values,
    lower: Union[float, np.ndarray, None],
    upper: Union[float, np.ndarray, None],
    inclusive: tuple[bool, bool] = (True, True),
) -> _Values:
    """Treat values within roundoff of a bound as equal, respecting each endpoint's inclusion."""
    # Compare in the same precision as isclose, retaining nullable masks for extension arrays.
    if isinstance(values, np.ndarray):
        data = values = np.asarray(values, dtype=float)
    else:
        if isinstance(values, pd.Series) and values.dtype == object:
            values = values.where(values.notna(), np.nan)
        nullable = isinstance(values, pd.Series) and isinstance(values.dtype, pd.api.extensions.ExtensionDtype)
        values = values.astype("Float64" if nullable else float)
        data = values.to_numpy(dtype=float, na_value=np.nan)

    mask = ~np.isnan(values)
    if lower is not None:
        lower = np.asarray(lower, dtype=float)
        at_lower = np.isclose(data, lower, atol=THRESHOLD_ATOL, rtol=0)
        mask &= (values > lower) | at_lower if inclusive[0] else (values > lower) & ~at_lower
    if upper is not None:
        upper = np.asarray(upper, dtype=float)
        at_upper = np.isclose(data, upper, atol=THRESHOLD_ATOL, rtol=0)
        mask &= (values < upper) | at_upper if inclusive[1] else (values < upper) & ~at_upper
    return mask
