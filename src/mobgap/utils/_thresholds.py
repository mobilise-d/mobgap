"""Roundoff handling for derived physical measurements."""

from typing import TypeVar, Union

import numpy as np
import pandas as pd

# Absolute in the measurement's units. A relative tolerance would grow with the cutoff.
THRESHOLD_ATOL = 1e-9

_PandasData = TypeVar("_PandasData", pd.Series, pd.DataFrame)


def within_bounds(
    values: _PandasData,
    lower: Union[float, np.ndarray],
    upper: Union[float, np.ndarray],
    inclusive: tuple[bool, bool] = (True, True),
) -> _PandasData:
    """Treat values within roundoff of a bound as equal, respecting each endpoint's inclusion."""
    # Compare in the same precision as isclose, retaining nullable masks for extension arrays.
    if isinstance(values, pd.Series) and isinstance(values.dtype, pd.api.extensions.ExtensionDtype):
        values = values.astype("Float64")
    else:
        values = values.astype(float)
    data = values.to_numpy(dtype=float, na_value=np.nan)
    at_lower = np.isclose(data, lower, atol=THRESHOLD_ATOL, rtol=0)
    at_upper = np.isclose(data, upper, atol=THRESHOLD_ATOL, rtol=0)
    above = values > lower
    below = values < upper
    return (above | at_lower if inclusive[0] else above & ~at_lower) & (
        below | at_upper if inclusive[1] else below & ~at_upper
    )
