"""Base class for reorientation correction algorithms."""

from typing import Any, Generic, Self, TypeVar, Unpack

import pandas as pd
from tpcp import Algorithm

from mobgap._docutils import make_filldoc

base_reorientation_docfiller = make_filldoc(
    {
        "other_parameters": """
data
    The raw IMU data in the sensor frame passed to the ``detect_correct`` method.
sampling_rate_hz
    The sampling rate of the raw IMU data in Hz.
""",
        "corrected_data_": """
corrected_data_
    The reoriented IMU data in the body frame.
    The dataframe has the same index as the input data and body-frame columns.
""",
        "correction_outputs": """
correction_
    The method-specific correction applied to the sensor data, e.g. a pair of rotations.
    It must not retain the input or corrected signal data. Fallback corrections are included.
correction_applied_
    Whether this run applied a non-nominal orientation correction. False still permits the nominal
    sensor-to-body-frame conversion. This flag does not indicate whether orientation was resolved.
""",
        "detect_correct_short": """
Detect sensor orientation and apply correction to the body frame
""",
        "detect_correct_para": """
data
    The raw IMU data in the sensor frame (``acc_x``, ``acc_y``, ``acc_z``, ``gyr_x``, ``gyr_y``, ``gyr_z``).
sampling_rate_hz
    The sampling rate of the raw IMU data in Hz.
""",
        "detect_correct_return": """
Returns
-------
self
    The instance of the class with the ``corrected_data_`` attribute set to the reoriented data.
""",
    },
    doc_summary="Decorator to fill common parts of the docstring for subclasses of "
    ":class:`BaseReorientationCorrector`.",
)


CorrectionT = TypeVar("CorrectionT")


@base_reorientation_docfiller
class BaseReorientationCorrector(Algorithm, Generic[CorrectionT]):
    """Base class for sensor reorientation correction algorithms.

    This base class should be used for all reorientation correction algorithms.
    Algorithms should implement the ``detect_correct`` method, which detects the sensor
    orientation and applies corrections to align sensor-frame data to the body frame:

    - x → vertical (infero-superior), pointing up
    - y → mediolateral, pointing right
    - z → posterior-anterior, pointing forward

    The method should return the instance with the ``corrected_data_`` attribute set to body-frame data.
    The ``correction_`` and ``correction_applied_`` attributes describe the correction for this run.

    Other Parameters
    ----------------
    %(other_parameters)s

    Attributes
    ----------
    %(corrected_data_)s
    %(correction_outputs)s

    Notes
    -----
    The Mobilise-D pipeline applies one correction to each group of nearby gait sequences, including the
    samples between them. The choice of window matters for two reasons:

    1. Mobilise-D DMOs are calculated within walking bouts, so reorienting non-walking segments is unnecessary.
    2. Reorientation needs a known physical reference when mounting orientation is unknown: an upright posture to
       identify the gravity axis, and predominantly forward walking movement to determine walking direction and detect
       front-back flips.

    :class:`~mobgap.gait_sequences.GsdIonescu` is orientation-independent, and
    :class:`~mobgap.gait_sequences.GsdIluzAdaptiveGravity` estimates the vertical axis on sensor-frame input when the
    PA axis is known. Standard :class:`~mobgap.gait_sequences.GsdIluz` requires already aligned body-frame input and
    cannot run before group reorientation.

    Use the :func:`~mobgap.re_orientation.base.base_reorientation_docfiller` decorator to populate shared parameter
    and attribute sections on subclasses.
    """

    _action_methods = ("detect_correct",)

    # Other Parameters
    data: pd.DataFrame
    sampling_rate_hz: float

    # Results
    corrected_data_: pd.DataFrame
    correction_: CorrectionT
    correction_applied_: bool

    @base_reorientation_docfiller
    def detect_correct(self, data: pd.DataFrame, *, sampling_rate_hz: float, **kwargs: Unpack[dict[str, Any]]) -> Self:
        """%(detect_correct_short)s.

        Parameters
        ----------
        %(detect_correct_para)s

        %(detect_correct_return)s
        """
        raise NotImplementedError


__all__ = ["BaseReorientationCorrector", "base_reorientation_docfiller"]
