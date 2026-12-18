"""Wear-time detector for recordings with known continuous wear."""

from datetime import time
from math import isfinite
from typing import Any, Self, Unpack

import pandas as pd

from mobgap.weartime.base import BaseWeartimeDetector, _unify_weartime_df, base_weartime_docfiller
from mobgap.weartime.utils._intervals import _validate_waking_hours, _with_local_datetimes


@base_weartime_docfiller
class AssumeAlwaysWornWearTimeDetector(BaseWeartimeDetector):
    """Count every recorded sample as wear time without inspecting the signal.

    Use this for supervised sessions or other recordings where continuous wear is known.
    The detector returns one interval ``[0, len(data))`` for a non-empty recording and no intervals for empty data.
    It cannot identify sensor removal or gaps filled with missing values.

    Parameters
    ----------
    waking_hours
        Local time window for the waking wear-time summary (default 07:00 to 22:00).
        Split recordings by local day before computing this summary. On partial days, only the recorded
        portion of the window contributes. Total wear time always covers the entire recording.

    Other Parameters
    ----------------
    %(other_parameters)s

    Attributes
    ----------
    %(weartime_list_)s
    %(total_weartime_samples_)s
    %(total_weartime_min_)s
    %(total_weartime_during_waking_min_)s
    """

    def __init__(self, *, waking_hours: tuple[time, time] = (time(7), time(22))) -> None:
        self.waking_hours = waking_hours

    @property
    def requires_body_frame(self) -> bool:
        """Does not inspect sensor axes, so both sensor-frame and body-frame data are accepted."""
        return False

    @base_weartime_docfiller
    def detect(self, data: pd.DataFrame, *, sampling_rate_hz: float, **_: Unpack[dict[str, Any]]) -> Self:
        """Mark the entire recording as worn.

        Parameters
        ----------
        %(detect_para)s

        %(detect_return)s
        """
        if not isfinite(sampling_rate_hz) or sampling_rate_hz <= 0:
            raise ValueError("`sampling_rate_hz` must be positive and finite.")
        _validate_waking_hours(self.waking_hours)
        self.data = data
        self.sampling_rate_hz = sampling_rate_hz
        intervals = pd.DataFrame([(0, len(data))] if len(data) else [], columns=["start", "end"])
        self.weartime_list_ = _with_local_datetimes(_unify_weartime_df(intervals), data, sampling_rate_hz)
        return self
