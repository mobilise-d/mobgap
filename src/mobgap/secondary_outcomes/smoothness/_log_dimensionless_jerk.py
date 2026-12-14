"""LogDimensionlessJerk calculation for one prepared window."""

from typing import Any, Optional, Self, Unpack

import pandas as pd

from mobgap._utils_internal.misc import timed_action_method
from mobgap.consts import BF_ACC_COLS, BF_GYR_COLS
from mobgap.secondary_outcomes.base import BaseSecondaryOutcomeCalculator, base_secondary_outcome_docfiller
from mobgap.secondary_outcomes.smoothness._utils import _log_dimensionless_jerk


@base_secondary_outcome_docfiller
class LogDimensionlessJerk(BaseSecondaryOutcomeCalculator):
    r"""Calculate the log dimensionless jerk (LDLJ) of acceleration and angular velocity signals.

    The squared jerk of each signal is integrated, normalised by the signal duration and peak amplitude to remove the
    dependence on amplitude and unit, and log-transformed [1]_. More negative values indicate less smooth signals.
    The derivative that is used depends on the type of signal:

    Acceleration signals (``acc_columns``, LDLJ-A)
        Jerk is the first derivative of acceleration:

        .. math::

            LDLJ\text{-}A = -\ln\left(\frac{T}{a_{peak}^2}\int_0^T \left(\frac{da}{dt}\right)^2 dt\right)

    Gyroscope signals (``gyr_columns``, LDLJ-V)
        The angular velocity takes the role of the velocity, so the (angular) jerk is its second derivative:

        .. math::

            LDLJ\text{-}V = -\ln\left(\frac{T^3}{\omega_{peak}^2}\int_0^T
            \left(\frac{d^2\omega}{dt^2}\right)^2 dt\right)

    Here, :math:`T` is the duration of the signal. By default, :math:`x_{peak} = \max |x - \bar{x}|`.
    With ``zero_mean_normalisation=False``, :math:`x_{peak} = \max |x|`. Only the peak calculation changes.

    Each available selected axis gives one score, e.g. ``jerk_gyr_is``. Selecting all three anatomical axes
    (IS, ML, PA) of a sensor also gives ``jerk_acc_norm`` or ``jerk_gyr_norm`` if all three are present.
    For these scores we sum the squared derivatives of the three components and use the largest Euclidean
    norm across samples as the peak. With centering enabled, we subtract each component's mean first.
    This captures changes in direction even when the magnitude stays constant.
    The result is dimensionless and independent of the unit of the signal (g or m/s², deg/s or rad/s).

    The post-processing example uses the full accepted walking bout, including turns and gaps between retained strides.
    Finite differences operate on the raw body axes without additional filtering or gravity correction.
    Results depend on input bandwidth, orientation and movement boundaries. Constant signals, fewer than three samples
    and nonfinite normalization yield NaN. Values may be negative and are dimensionless natural logarithms.

    .. warning::

        Duration can dominate smoothness differences when comparing bouts of different lengths. Repeating the same
        1 Hz motion for 5, 10 and 20 s changes acceleration LDLJ from approximately -6.20 to -7.59 to -8.97, and angular
        LDLJ from -13.09 to -15.87 to -18.64, despite unchanged per-cycle motion. Report duration alongside LDLJ.
        Compare similar bout lengths or account for duration when comparing groups. Joining adjacent walking
        bouts can change this score even when the movement within each stride stays the same.

    Parameters
    ----------
    acc_columns
        Name of the accelerometer signal columns for which LDLJ-A will be calculated.
    gyr_columns
        Name of the gyroscope signal columns for which LDLJ-V will be calculated.

    zero_mean_normalisation
        Subtract the mean of each selected axis before finding the peak (default True).
        For acceleration, this removes a constant gravity projection. For straight walking over several
        strides with little net change in heading, we expect the mean yaw rate to be close to zero.
        Subtracting the mean can then compensate for a constant gyroscope offset.

        During a turn, the mean yaw rate reflects the change in heading. Subtracting it can reduce the
        peak and make the same turn appear less smooth. To use the peak definitions in [1]_, run separate
        instances with ``True`` for acceleration and ``False`` for angular velocity.

    Other Parameters
    ----------------
    %(data_param)s
    %(sampling_rate_param)s

    Attributes
    ----------
    %(signal_based_parameters_)s
    %(perf_)s

    References
    ----------
    .. [1] A. Melendez-Calderon, C. Shirota, and S. Balasubramanian, "Estimating Movement Smoothness From Inertial
       Measurement Units," Front. Bioeng. Biotechnol., vol. 8, 2021. https://doi.org/10.3389/fbioe.2020.558771

    """

    def __init__(
        self,
        acc_columns: Optional[list[str]] = None,
        gyr_columns: Optional[list[str]] = None,
        *,
        zero_mean_normalisation: bool = True,
    ) -> None:
        self.acc_columns = acc_columns
        self.gyr_columns = gyr_columns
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

        out = {}
        for columns, derivative_order, axes, sensor in (
            (self.acc_columns, 1, BF_ACC_COLS, "acc"),
            (self.gyr_columns, 2, BF_GYR_COLS, "gyr"),
        ):
            available = [column for column in dict.fromkeys(columns or []) if column in data.columns]
            if not available:
                continue
            values, norm = _log_dimensionless_jerk(
                data[available],
                sampling_rate_hz,
                derivative_order,
                zero_mean_normalisation=self.zero_mean_normalisation,
                vector_columns=axes,
            )
            out.update({f"jerk_{column}": value for column, value in values.items()})
            if norm is not None:
                out[f"jerk_{sensor}_norm"] = norm

        if out:
            self.signal_based_parameters_ = pd.Series(out, dtype=float)
        return self
