from typing import Any, Optional, Self, Unpack

import pandas as pd

from mobgap.utils.per_second import SEC_BOUND_COLS, combine_sec_parameters
from mobgap.walking_speed.base import BaseWsCalculator, base_ws_docfiller


@base_ws_docfiller
class WsNaive(BaseWsCalculator):
    r"""Naive walking speed calculation from cadence and stride length.

    This "algorithm" calculates the walking speed from the cadence and stride length, ignoring any other factors.
    The internal equation looks as follows:

    .. math::
        \text{{walking speed}} = \frac{{\text{{stride length}} * \text{{cadence}}}}{60 * 2}

    We assume that the stride length is in meters and the cadence in steps per minute.
    Then we divide by 60 to get steps per second and by 2 to convert from steps per sec to strides per sec.
    Then we multiply by the stride length, getting the walking speed in meters per second.

    **Data Requirements:** This class does not use raw IMU channels directly. It requires cadence and stride-length
    inputs; any accelerometer or gyroscope dependency is inherited from the methods used to calculate them.

    Other Parameters
    ----------------
    %(other_parameters)s

    Attributes
    ----------
    %(walking_speed_per_sec_)s

    """

    @base_ws_docfiller
    def calculate(
        self,
        data: pd.DataFrame,
        *,
        initial_contacts: Optional[pd.DataFrame] = None,
        cadence_per_sec: Optional[pd.DataFrame] = None,
        stride_length_per_sec: Optional[pd.DataFrame] = None,
        sampling_rate_hz: float,
        **_: Unpack[dict[str, Any]],
    ) -> Self:
        """%(calculate_short)s.

        Parameters
        ----------
        %(calculate_para)s
        %(calculate_return)s

        Notes
        -----
        ``cadence_per_sec`` and ``stride_length_per_sec`` must have identical index names, labels, row order, and
        matching ``sec_start_samples`` / ``sec_end_samples`` bounds (verified via
        :func:`~mobgap.utils.per_second.combine_sec_parameters`).
        """
        if cadence_per_sec is None:
            raise ValueError("cadence_per_sec must be provided")
        if stride_length_per_sec is None:
            raise ValueError("stride_length_per_sec must be provided")
        if cadence_per_sec.columns.has_duplicates:
            dupes = cadence_per_sec.columns[cadence_per_sec.columns.duplicated()].unique().tolist()
            raise ValueError(f"`cadence_per_sec` contains duplicate columns: {dupes}.")
        if stride_length_per_sec.columns.has_duplicates:
            dupes = stride_length_per_sec.columns[stride_length_per_sec.columns.duplicated()].unique().tolist()
            raise ValueError(f"`stride_length_per_sec` contains duplicate columns: {dupes}.")
        if "cadence_spm" not in cadence_per_sec.columns:
            raise ValueError("`cadence_per_sec` must contain a 'cadence_spm' column.")
        if "stride_length_m" not in stride_length_per_sec.columns:
            raise ValueError("`stride_length_per_sec` must contain a 'stride_length_m' column.")

        cad_missing_bounds = [col for col in SEC_BOUND_COLS if col not in cadence_per_sec.columns]
        if cad_missing_bounds:
            raise ValueError(f"`cadence_per_sec` is missing required bound columns: {cad_missing_bounds}.")
        sl_missing_bounds = [col for col in SEC_BOUND_COLS if col not in stride_length_per_sec.columns]
        if sl_missing_bounds:
            raise ValueError(f"`stride_length_per_sec` is missing required bound columns: {sl_missing_bounds}.")

        combined = combine_sec_parameters(
            cadence_per_sec[[*SEC_BOUND_COLS, "cadence_spm"]],
            stride_length_per_sec[[*SEC_BOUND_COLS, "stride_length_m"]],
        )

        self.data = data
        self.initial_contacts = initial_contacts
        self.sampling_rate_hz = sampling_rate_hz
        self.cadence_per_sec = cadence_per_sec
        self.stride_length_per_sec = stride_length_per_sec

        self.walking_speed_per_sec_ = combined[list(SEC_BOUND_COLS)].assign(
            walking_speed_mps=combined["stride_length_m"] * combined["cadence_spm"] / (60 * 2)
        )
        return self
