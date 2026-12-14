"""Numerical jerk calculations shared by smoothness and turn outcomes."""

from typing import Optional

import numpy as np
import pandas as pd


def _integrated_squared_derivative(signal: np.ndarray, sampling_rate_hz: float, derivative_order: int) -> np.ndarray:
    """Integrate the squared n-th time derivative of each column of ``signal``."""
    if len(signal) < 2:
        return np.full(signal.shape[1], np.nan)
    dt = 1 / sampling_rate_hz
    derivative = signal
    for _ in range(derivative_order):
        derivative = np.gradient(derivative, dt, axis=0)
    return np.trapezoid(derivative**2, dx=dt, axis=0)


def _log_dimensionless_jerk(
    data: pd.DataFrame,
    sampling_rate_hz: float,
    derivative_order: int,
    *,
    zero_mean_normalisation: bool,
    vector_columns: list[str],
) -> tuple[dict[str, float], Optional[float]]:
    """Compute LDLJ per column and, for a complete anatomical triad, over the vector."""
    names = list(data.columns)
    include_norm = set(vector_columns).issubset(names)
    if len(data) < 3:
        return dict.fromkeys(names, np.nan), np.nan if include_norm else None

    signal = data.to_numpy(dtype=float)
    duration = (len(signal) - 1) / sampling_rate_hz
    peak_signal = signal - signal.mean(axis=0) if zero_mean_normalisation else signal
    peak = np.max(np.abs(peak_signal), axis=0)
    integral = _integrated_squared_derivative(signal, sampling_rate_hz, derivative_order)
    if include_norm:
        # Differentiate each component before combining them. A rotating vector can have constant magnitude.
        axes = data.columns.get_indexer(vector_columns)
        peak = np.append(peak, np.linalg.norm(peak_signal[:, axes], axis=1).max())
        integral = np.append(integral, integral[axes].sum())

    arg = duration ** (2 * derivative_order - 1) * integral / np.where(peak > 0, peak**2, np.nan)
    valid = np.isfinite(arg) & (arg > 1e-12)
    result = np.full_like(arg, np.nan)
    result[valid] = -np.log(arg[valid])
    return dict(zip(names, result[: len(names)], strict=True)), result[-1] if include_norm else None
