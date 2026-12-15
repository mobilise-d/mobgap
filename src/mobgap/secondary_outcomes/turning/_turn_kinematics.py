"""TurnKinematics calculation for one prepared window."""

from typing import Any, Self, Unpack

import numpy as np
import pandas as pd

from mobgap.consts import BF_GYR_COLS
from mobgap.secondary_outcomes.base import BaseSecondaryOutcomeCalculator, base_secondary_outcome_docfiller
from mobgap.secondary_outcomes.smoothness._utils import _log_dimensionless_jerk


@base_secondary_outcome_docfiller
class TurnKinematics(BaseSecondaryOutcomeCalculator):
    """Calculate angular-velocity outcomes for one already-sliced turn window.

    The caller supplies correctly oriented body-frame data containing exactly the turn to analyze. No turn table,
    interval selection, metadata assembly, WB percentage or averaging across turns is performed here.
    ``turn_mean_ang_vel`` is abs(mean(yaw)), while ``turn_peak_ang_vel`` is max(abs(yaw)), both in degrees/s.
    ``turn_smoothness`` is angular LDLJ for yaw over this full window.
    ``turn_smoothness_norm`` uses all available body-frame gyroscope axes. With yaw alone, the two scores coincide.
    Both scores use the peak angular velocity without subtracting the mean, as the mean yaw rate
    reflects the change in heading during the turn.
    Negative values are expected. Smoothness requires at least three samples and is undefined for constant yaw.
    Empty data produces an empty Series.

    .. warning::

        Compare turns of similar duration or account for turn duration in the analysis. Angular LDLJ depends
        on the length of the individual turn, even when it extends beyond a walking bout. Report the duration
        of that turn alongside its score. See :class:`~mobgap.secondary_outcomes.LogDimensionlessJerk`.

    Other Parameters
    ----------------
    %(data_param)s
    %(sampling_rate_param)s

    Attributes
    ----------
    %(signal_based_parameters_)s
    """

    @base_secondary_outcome_docfiller
    def calculate(self, data: pd.DataFrame, sampling_rate_hz: float, **_kwargs: Unpack[dict[str, Any]]) -> Self:
        """%(calculate_short)s.

        Parameters
        ----------
        %(data_param)s
        %(sampling_rate_param)s

        %(calculate_return)s

        Raises
        ------
        ValueError
            If a nonempty turn window lacks the body-frame yaw rate column ``gyr_is``.
        """
        self.data = data
        self.sampling_rate_hz = sampling_rate_hz
        self.signal_based_parameters_ = pd.Series(dtype=float)
        if data.index.empty:
            return self
        if "gyr_is" not in data:
            raise ValueError(
                "TurnKinematics requires the vertical angular velocity column 'gyr_is' in body-frame data."
            )
        columns = [col for col in BF_GYR_COLS if col in data]
        signal = data[columns].to_numpy(dtype=float, na_value=np.nan)
        yaw_index = columns.index("gyr_is")
        yaw = signal[:, yaw_index]
        valid_yaw = np.isfinite(yaw).all()
        scores, norm = _log_dimensionless_jerk(
            signal, sampling_rate_hz, derivative_order=2, zero_mean_normalisation=False
        )
        out = {
            "turn_mean_ang_vel": np.abs(yaw.mean()) if valid_yaw else np.nan,
            "turn_peak_ang_vel": np.max(np.abs(yaw)) if valid_yaw else np.nan,
            "turn_smoothness": scores[yaw_index],
            "turn_smoothness_norm": norm,
        }
        self.signal_based_parameters_ = pd.Series(out, dtype=float)
        return self
