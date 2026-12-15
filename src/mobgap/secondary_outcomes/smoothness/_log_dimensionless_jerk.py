"""LogDimensionlessJerk calculation for one prepared window."""

from collections.abc import Sequence
from types import MappingProxyType
from typing import Any, Final, Optional, Self, Unpack

import pandas as pd
from tpcp.misc import set_defaults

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

    Here, :math:`T` is the duration of the signal. The acceleration preset uses
    :math:`a_{peak} = \max |a - \bar{a}|` to remove a constant gravity projection from the peak.
    The gyroscope preset uses :math:`\omega_{peak} = \max |\omega|` [1]_. During a turn, the mean yaw
    rate reflects the change in heading. Subtracting it can reduce the peak and make the turn appear less smooth.

    Each available selected axis gives one score, e.g. ``jerk_gyr_is``. For each sensor we also calculate
    ``jerk_acc_norm`` or ``jerk_gyr_norm`` across all selected columns present in the data. With one axis,
    this equals its individual score. Missing columns are skipped. Check that the same axes are available
    when comparing recordings.

    For the vector score we sum the squared derivatives of the components and use the largest Euclidean
    norm across samples as the peak. This captures changes in direction even when the magnitude stays constant.
    The result is dimensionless and independent of the unit of the signal (g or m/s², deg/s or rad/s).

    The post-processing example uses the full accepted walking bout, including turns and gaps between retained strides.
    Finite differences operate on the raw body axes without additional filtering or gravity correction.
    Results depend on input bandwidth, orientation and movement boundaries. Constant signals, fewer than three samples
    and nonfinite normalization yield NaN. Values may be negative and are dimensionless natural logarithms.

    .. warning::

        The definitions in [1]_ were developed for discrete movements. Their validity for rhythmic
        movements such as continuous walking has not been established.

        Duration can dominate smoothness differences when comparing bouts of different lengths. Repeating the same
        1 Hz motion for 5, 10 and 20 s changes acceleration LDLJ from approximately -6.20 to -7.59 to -8.97, and angular
        LDLJ from -13.09 to -15.87 to -18.64, despite unchanged per-cycle motion. Report duration alongside LDLJ.
        Compare similar bout lengths or account for duration when comparing groups. Joining adjacent walking
        bouts can change this score even when the movement within each stride stays the same.

    Parameters
    ----------
    acc_columns
        Columns for LDLJ-A. The default ``acc`` preset selects all three body-frame acceleration axes.
        Set to None to skip acceleration. Select at least one acceleration or gyroscope column.
    gyr_columns
        Columns for LDLJ-V. By default no gyroscope columns are selected. Use ``PredefinedParameters.gyr``
        for gyroscope data alone. Setting only ``gyr_columns`` adds those columns to the default acceleration axes.

    zero_mean_normalisation
        If True (default), subtract each column's mean before finding the peak. This applies to both
        sensors and leaves the derivatives unchanged. Use separate instances to apply different settings
        to acceleration and angular velocity, as in the ``acc`` and ``gyr`` presets.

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

    class PredefinedParameters:
        """Body-frame axes and peak normalisation for LDLJ-A and LDLJ-V. Use one preset per instance."""

        acc: Final = MappingProxyType(
            {"acc_columns": tuple(BF_ACC_COLS), "gyr_columns": None, "zero_mean_normalisation": True}
        )
        gyr: Final = MappingProxyType(
            {"acc_columns": None, "gyr_columns": tuple(BF_GYR_COLS), "zero_mean_normalisation": False}
        )

    @set_defaults(**PredefinedParameters.acc)
    def __init__(
        self,
        acc_columns: Optional[Sequence[str]],
        gyr_columns: Optional[Sequence[str]],
        *,
        zero_mean_normalisation: bool,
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
        if not self.acc_columns and not self.gyr_columns:
            raise ValueError("Select at least one column in acc_columns or gyr_columns.")

        out = {}
        for columns, derivative_order, sensor in (
            (self.acc_columns, 1, "acc"),
            (self.gyr_columns, 2, "gyr"),
        ):
            available = [column for column in dict.fromkeys(columns or []) if column in data.columns]
            if not available:
                continue
            values, norm = _log_dimensionless_jerk(
                data[available],
                sampling_rate_hz,
                derivative_order,
                zero_mean_normalisation=self.zero_mean_normalisation,
            )
            out.update({f"jerk_{column}": value for column, value in values.items()})
            out[f"jerk_{sensor}_norm"] = norm

        if out:
            self.signal_based_parameters_ = pd.Series(out, dtype=float)
        return self
