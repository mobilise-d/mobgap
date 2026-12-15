"""Numerical jerk calculations shared by smoothness and turn outcomes."""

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
) -> tuple[dict[str, float], float]:
    """Compute LDLJ per column and over the vector of all supplied columns."""
    names = list(data.columns)
    if len(data) < 3:
        return dict.fromkeys(names, np.nan), np.nan

    signal = data.to_numpy(dtype=float, na_value=np.nan)
    signal = np.where(np.isfinite(signal), signal, np.nan)
    duration = (len(signal) - 1) / sampling_rate_hz
    peak_signal = signal - signal.mean(axis=0) if zero_mean_normalisation else signal
    peak = np.max(np.abs(peak_signal), axis=0)
    integral = _integrated_squared_derivative(signal, sampling_rate_hz, derivative_order)
    # Differentiate each component before combining them. A rotating vector can have constant magnitude.
    peak = np.append(peak, np.linalg.norm(peak_signal, axis=1).max())
    integral = np.append(integral, integral.sum())

    arg = duration ** (2 * derivative_order - 1) * integral / np.where(peak > 0, peak**2, np.nan)
    valid = np.isfinite(arg) & (arg > 1e-12)
    result = np.full_like(arg, np.nan)
    result[valid] = -np.log(arg[valid])
    return dict(zip(names, result[:-1], strict=True)), result[-1]
