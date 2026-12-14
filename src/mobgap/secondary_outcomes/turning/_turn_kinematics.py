"""TurnKinematics calculation for one prepared window."""

from typing import Any, Self, Unpack

import numpy as np
import pandas as pd

from mobgap._utils_internal.misc import timed_action_method
from mobgap.consts import BF_GYR_COLS
from mobgap.secondary_outcomes.base import BaseSecondaryOutcomeCalculator, base_secondary_outcome_docfiller
from mobgap.secondary_outcomes.smoothness._utils import _log_dimensionless_jerk


@base_secondary_outcome_docfiller
class TurnKinematics(BaseSecondaryOutcomeCalculator):
    """Calculate angular-velocity outcomes for one already-sliced turn window.

    The caller supplies correctly oriented body-frame data containing exactly the turn to analyze. No turn table,
    interval selection, metadata assembly, WB percentage or averaging across turns is performed here.
    ``turn_mean_ang_vel`` is abs(mean(yaw)), while ``turn_peak_ang_vel`` is max(abs(yaw)), both in degrees/s.
    ``turn_smoothness`` is angular LDLJ for yaw over this full window. With all three body-frame gyroscope
    axes present, ``turn_smoothness_norm`` also measures smoothness of the full angular velocity vector.
    Negative values are expected. Smoothness requires at least three samples and is undefined for constant yaw.
    Empty data produces an empty Series.

    .. warning::

        Compare turns of similar duration or account for turn duration in the analysis. Angular LDLJ depends
        on the length of the individual turn, even when it extends beyond a walking bout. Report the duration
        of that turn alongside its score. See :class:`~mobgap.secondary_outcomes.LogDimensionlessJerk`.

    Parameters
    ----------
    zero_mean_normalisation
        Subtract the mean of each gyroscope axis before finding the peak for both smoothness scores
        (default True). During straight walking with little net change in heading, the mean yaw rate
        over several strides can help estimate a constant gyroscope offset.

        During a turn, the mean yaw rate reflects the change in heading. Subtracting it can reduce the peak
        and make the same turn appear less smooth. Set this parameter to ``False`` to keep that rotation
        in the peak. The reported mean and peak yaw velocities are unchanged by this setting.

    Other Parameters
    ----------------
    %(data_param)s
    %(sampling_rate_param)s

    Attributes
    ----------
    %(signal_based_parameters_)s
    %(perf_)s
    """

    def __init__(self, *, zero_mean_normalisation: bool = True) -> None:
        self.zero_mean_normalisation = zero_mean_normalisation

    @timed_action_method
    @base_secondary_outcome_docfiller
    def calculate(self, data: pd.DataFrame, sampling_rate_hz: float, **_kwargs: Unpack[dict[str, Any]]) -> Self:
        """%(calculate_short)s.

        Parameters
        ----------
        %(data_param)s
        %(sampling_rate_param)s

        %(calculate_return)s
        """
        self.data = data
        self.sampling_rate_hz = sampling_rate_hz
        self.signal_based_parameters_ = pd.Series(dtype=float)
        if data.empty:
            return self
        yaw = data["gyr_is"].to_numpy()
        columns = [col for col in BF_GYR_COLS if col in data]
        scores, norm = _log_dimensionless_jerk(
            data[columns],
            sampling_rate_hz,
            derivative_order=2,
            zero_mean_normalisation=self.zero_mean_normalisation,
            vector_columns=BF_GYR_COLS,
        )
        out = {
            "turn_mean_ang_vel": np.abs(yaw.mean()),
            "turn_peak_ang_vel": np.max(np.abs(yaw)),
            "turn_smoothness": scores["gyr_is"],
        }
        if norm is not None:
            out["turn_smoothness_norm"] = norm
        self.signal_based_parameters_ = pd.Series(out, dtype=float)
        return self
