"""Reorientation algorithm for lower-back-worn IMU devices.

Corrects sensor-axis orientation to the anatomical frame.
To do so, the sensor frame is rotated so that its axes (x, y, z) align with the anatomical directions:
    x  → vertical (infero-superior), pointing up
    y  → mediolateral, pointing right
    z  → posterior-anterior, pointing forward

Coordinate system: right-handed (IS up, ML right, PA forward).

Two correction modes:
    full - applies all three stages to every walking bout
    trust_gravity - skips PA direction correction when gravity is already pointing
                    up in sensor x (is_up). Potential front/back
                    flips are ignored in this case.
"""

import warnings
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Self, Unpack

import numpy as np
import pandas as pd
from scipy import signal
from scipy.spatial.transform import Rotation
from tpcp import cf

from mobgap.data_transform import FirFilter
from mobgap.data_transform.base import BaseFilter
from mobgap.re_orientation.base import BaseReorientationCorrector, base_reorientation_docfiller
from mobgap.utils.conversions import to_body_frame
from mobgap.utils.rotations import flip_dataset

GravityAxis = Literal["x", "y"]
GravityDirection = Literal["up", "down"]
OrientationFamily = Literal["is_up", "is_down", "ml_up", "ml_down"]
ErrorHandling = Literal["raise", "warn", "ignore"]
UnresolvedReason = Literal["gravity", "pa_direction"]
GravityDetectionResult = tuple[Optional[GravityAxis], Optional[GravityDirection], Optional[OrientationFamily]]
_IDENTITY_ROTATION = Rotation.identity()
_GRAVITY_CORRECTIONS = {
    "is_up": (_IDENTITY_ROTATION, ()),
    "is_down": (Rotation.from_euler("z", 180, degrees=True), ("rotated 180 deg around sensor z-axis",)),
    "ml_up": (Rotation.from_euler("z", -90, degrees=True), ("rotated -90 deg around sensor z-axis",)),
    "ml_down": (Rotation.from_euler("z", 90, degrees=True), ("rotated 90 deg around sensor z-axis",)),
}
_PA_DIRECTION_CORRECTIONS = {
    "correct": (_IDENTITY_ROTATION, ()),
    "reversed": (
        Rotation.from_euler("x", 180, degrees=True),
        ("rotated 180 deg around corrected sensor x-axis",),
    ),
}
_NO_GRAVITY_MESSAGE = (
    "No sensor axis with a clear gravity signal could be identified. No reorientation correction was applied. "
    "The data is returned uncorrected using the default Mobilise-D mounting assumption to transform it into the body "
    "frame."
)
_PA_DIRECTION_UNRESOLVED_MESSAGE = (
    "The direction of the PA axis could not be resolved from the phase estimate. The returned data only has the "
    "direction of gravity corrected. For the front-back flip, the PA axis is assumed to already point in the correct "
    "direction and is returned unmodified."
)


# Results container
@dataclass
class ReorientationResult:
    """Stores detection output, correction rotations, and corrected data.

    ``orientation_resolved`` is ``False`` when either gravity or the PA direction could not be detected. In non-raising
    modes, ``unresolved_reason`` identifies which part failed and ``data_corrected`` contains the documented fallback
    output. ``correction_rotations`` can be replayed with
    :meth:`ReorientationMethodDM.apply_correction`. Replaying a fallback does not
    establish that orientation was resolved.
    """

    where_grav: Optional[GravityAxis]  # which device axis captured gravity
    where_grav_points: Optional[GravityDirection]  # direction of that axis
    family: Optional[OrientationFamily]  # orientation family
    phase: Optional[float]  # x-z phase value used for PA direction correction
    correction_applied: bool  # whether Stage 3 correction was applied
    correction_action: str  # description of correction applied, or 'none'
    orientation_resolved: bool  # whether all required orientation information was resolved
    unresolved_reason: Optional[UnresolvedReason]  # reason why orientation could not be fully resolved
    correction_rotations: tuple[Rotation, Rotation] = field(repr=False)  # gravity, then PA correction rotation
    data_corrected: pd.DataFrame = field(repr=False)  # corrected data


@base_reorientation_docfiller
class ReorientationMethodDM(BaseReorientationCorrector[tuple[Rotation, Rotation]]):
    """Detect and reverse 90-degree and 180-degree mounting rotations on lower-back IMU data.

    .. warning:: This method cannot correct arbitrary small tilt misalignments. It handles only the eight discrete
        90-degree and 180-degree mounting orientations described in Notes.

    **Data Requirements:** Uses sensor-frame accelerometer channels ``acc_x``, ``acc_y``, and ``acc_z`` to detect the
    orientation, and rotates all six sensor-frame IMU columns (``acc_x``, ``acc_y``, ``acc_z``, ``gyr_x``, ``gyr_y``,
    ``gyr_z``) via :func:`~mobgap.utils.rotations.flip_dataset` before converting to body-frame names.

    Parameters
    ----------
    correction_mode : {'full', 'trust_gravity'}
        Default: ``"trust_gravity"``.

        - ``"full"``: runs PA-direction phase correction on every walking bout.
        - ``"trust_gravity"``: skips PA-direction correction when gravity already points up along sensor ``x``
          (``is_up``). This intentionally ignores possible 180-degree front/back flips in ``is_up`` to reduce false
          corrections when most recordings are mounted correctly.

        Read :ref:`Reorientation Method DM <reorientation_method_dm>` for the mode-selection decision tree before
        choosing a mode for a pipeline.
    grav_threshold_ms2
        Minimum absolute mean acceleration in m/s² for sensor ``x`` or ``y`` to be treated as capturing gravity.
    gait_frequency_band_filter
        Bandpass filter applied to ``acc_x`` (IS) and ``acc_z`` (positive or negative PA) after gravity alignment and
        before computing the cross-spectral phase.
    gravity_detection_error_type : {'raise', 'warn', 'ignore'}
        How to handle gait sequences where neither ``acc_x`` nor ``acc_y`` exceeds ``grav_threshold_ms2``.
        When not raising, PA-direction correction is skipped, ``result_.orientation_resolved`` is ``False``,
        ``result_.unresolved_reason`` is ``"gravity"``, and ``corrected_data_`` contains the input renamed to body
        frame without rotation.
    pa_direction_detection_error_type : {'raise', 'warn', 'ignore'}
        How to handle gait sequences where the cross-spectral phase cannot resolve the PA direction (for example,
        bouts too short for filtering or with zero/near-zero phase). When not raising, gravity correction is kept,
        ``result_.orientation_resolved`` is ``False``, ``result_.unresolved_reason`` is ``"pa_direction"``, and no
        front-back flip is applied.

    Other Parameters
    ----------------
    %(other_parameters)s

    Attributes
    ----------
    %(corrected_data_)s
    %(correction_outputs)s
    result_ : ReorientationResult
        Full detection and correction diagnostics including family, phase, correction flags, unresolved detection
        reason, and the gravity/PA correction rotations.

    Examples
    --------
    >>> algo = ReorientationMethodDM(correction_mode="trust_gravity")
    >>> algo = algo.detect_correct(wb_data, sampling_rate_hz=100.0)
    >>> corrected = algo.corrected_data_


    Notes
    -----
    This method is designed to correct the most common orientation errors for lower-back-worn devices.
    It assumes that the sensor is a flat rectangular device mounted with one of its large flat surfaces against the
    body.
    For the rest of this explanation, we refer to the sensor axis that points through the body as the PA axis.
    In a correct mounting orientation, the PA axis (posterior to anterior) is aligned with the sensor z-axis, the
    vertical IS axis is aligned with the sensor x-axis, and the ML axis is aligned with the sensor y-axis.
    See the coordinate system guide for more details.

    The method focuses on correcting mounting errors rather than small misalignments.
    It only corrects 90 deg or 180 deg rotations around the sensor axes, not arbitrary rotations that would require more
    complex corrections.

    With this assumption, there are only eight possible mounting orientations, grouped into two independent error
    types:

    1. Rotations around the PA axis that cause gravity to point in the wrong direction in the sensor frame.
       We correct four potential orientations of this type, which we call "orientation families":

       - ``is_up``: gravity points up in sensor x (correct orientation) -> no correction.
       - ``is_down``: gravity points down in sensor x (180 deg rotation around sensor z).
       - ``ml_up``: gravity points up in sensor y (90 deg rotation around sensor z).
       - ``ml_down``: gravity points down in sensor y (90 deg rotation around sensor z, then 180 deg rotation around
         sensor x).

    2. Independent of the gravity direction, the sensor could be flipped front-to-back around the vertical IS axis,
       which causes the PA axis to point in the wrong direction in the sensor frame.
       We correct this potential error by estimating PA direction from the cross-spectral phase between ``acc_x`` and
       ``acc_z``. If the phase indicates a reversed PA direction, we apply a 180 deg rotation around the corrected
       sensor x-axis.

    .. important::
       Knowing the mounting orientation is always preferable to recovering it from data. If the orientation is known,
       apply a manual rotation before using mobgap and do not add data-driven orientation correction. If orientation
       errors are possible, first decide whether they can occur within a recording or only for a full recording/session.
       Read :ref:`reorientation_method_dm` before choosing a diagnostic workflow or a per-GS/WB correction mode for
       real data.

    To correctly detect and apply these corrections, we make the following assumptions about the data:

    - The sensor axes of your data follow the expected directions under correct mounting (x: IS, y: ML, z: PA).
    - The sensor is mounted with one of its large flat surfaces against the body, not edge-on.
    - For the data segments where the algorithm is applied, the participant is in an upright posture and is walking
      forward the majority of the time (forward walking is needed to resolve the PA direction and detect front-back
      flips).
      Extremely hunched postures, non-walking activities, or extremely pathological gait patterns might cause the
      algorithm to fail.
      However, most other steps of the mobgap pipeline are also likely to fail on such data.

    """

    _action_methods = ("detect_correct",)

    # Parameters
    correction_mode: Literal["full", "trust_gravity"]
    grav_threshold_ms2: float
    gravity_detection_error_type: ErrorHandling
    pa_direction_detection_error_type: ErrorHandling
    gait_frequency_band_filter: BaseFilter

    # Other Parameters
    data: pd.DataFrame
    sampling_rate_hz: float

    # Results
    result_: ReorientationResult

    def __init__(
        self,
        *,
        grav_threshold_ms2: float = 6.37,
        gait_frequency_band_filter: BaseFilter = cf(
            FirFilter(order=100, cutoff_freq_hz=(0.5, 2.5), filter_type="bandpass", zero_phase=True)
        ),
        correction_mode: Literal["full", "trust_gravity"] = "trust_gravity",
        gravity_detection_error_type: ErrorHandling = "warn",
        pa_direction_detection_error_type: ErrorHandling = "warn",
    ) -> None:
        self.correction_mode = correction_mode
        self.grav_threshold_ms2 = grav_threshold_ms2
        self.gravity_detection_error_type = gravity_detection_error_type
        self.pa_direction_detection_error_type = pa_direction_detection_error_type
        self.gait_frequency_band_filter = gait_frequency_band_filter

    @base_reorientation_docfiller
    def detect_correct(self, data: pd.DataFrame, *, sampling_rate_hz: float, **_: Unpack[dict[str, Any]]) -> Self:
        """%(detect_correct_short)s.

        Parameters
        ----------
        %(detect_correct_para)s

        %(detect_correct_return)s
        """
        # Validate correction_mode parameter
        if self.correction_mode not in ("full", "trust_gravity"):
            raise ValueError("correction_mode must be 'full' or 'trust_gravity'")
        _validate_error_handling(self.gravity_detection_error_type, "gravity_detection_error_type")
        _validate_error_handling(self.pa_direction_detection_error_type, "pa_direction_detection_error_type")

        self.data = data
        self.sampling_rate_hz = sampling_rate_hz

        # Stage 1+2: identify gravity axis, direction, and family
        where_grav, where_grav_points, family = _detect_gravity(data, self.grav_threshold_ms2)

        # Cannot correct if gravity not detected - return data unchanged
        if family is None:
            _handle_error(self.gravity_detection_error_type, _NO_GRAVITY_MESSAGE)
            self.result_ = ReorientationResult(
                where_grav=None,
                where_grav_points=None,
                family=None,
                phase=None,
                correction_applied=False,
                correction_action="none",
                orientation_resolved=False,
                unresolved_reason="gravity",
                correction_rotations=(_IDENTITY_ROTATION, _IDENTITY_ROTATION),
                data_corrected=self.apply_correction(data, (_IDENTITY_ROTATION, _IDENTITY_ROTATION)),
            )
            return self

        gravity_rotation, gravity_actions = _GRAVITY_CORRECTIONS[family]

        # trust_gravity: skip ML/PA correction when gravity is already correctly
        # aligned (is_up), as front/back flips are intentionally ignored
        if self.correction_mode == "trust_gravity" and family == "is_up":
            correction_action = " and ".join(gravity_actions) if gravity_actions else "none"
            self.result_ = ReorientationResult(
                where_grav=where_grav,
                where_grav_points=where_grav_points,
                family=family,
                phase=None,
                correction_applied=bool(gravity_actions),
                correction_action=correction_action,
                orientation_resolved=True,
                unresolved_reason=None,
                correction_rotations=(gravity_rotation, _IDENTITY_ROTATION),
                data_corrected=self.apply_correction(data, (gravity_rotation, _IDENTITY_ROTATION)),
            )
            return self

        # Stage 3: compute x-z phase on gravity-corrected data
        corrected = flip_dataset(data, gravity_rotation)
        phase = _cross_spec_x_z_phase_power_weighted(corrected, sampling_rate_hz, self.gait_frequency_band_filter)

        # ML/PA correction based on family and phase sign
        if phase is None:
            _handle_error(self.pa_direction_detection_error_type, _PA_DIRECTION_UNRESOLVED_MESSAGE)

        pa_direction_key = "reversed" if phase is not None and phase < 0 else "correct"
        pa_direction_rotation, pa_direction_actions = _PA_DIRECTION_CORRECTIONS[pa_direction_key]
        correction_actions = (*gravity_actions, *pa_direction_actions)

        correction_action = " and ".join(correction_actions) if correction_actions else "none"

        self.result_ = ReorientationResult(
            where_grav=where_grav,
            where_grav_points=where_grav_points,
            family=family,
            phase=phase,
            correction_applied=bool(correction_actions),
            correction_action=correction_action,
            orientation_resolved=phase is not None,
            unresolved_reason=None if phase is not None else "pa_direction",
            correction_rotations=(gravity_rotation, pa_direction_rotation),
            # Gravity has already been applied for phase estimation. Replay only
            # the remaining step to avoid rotating the full signal twice.
            data_corrected=self.apply_correction(corrected, (_IDENTITY_ROTATION, pa_direction_rotation)),
        )

        return self

    @staticmethod
    def apply_correction(data: pd.DataFrame, correction: tuple[Rotation, Rotation]) -> pd.DataFrame:
        """Replay DM gravity and PA corrections on sensor-frame data.

        Parameters
        ----------
        data
            Sensor-frame IMU data with ``acc_x``, ``acc_y``, ``acc_z``, ``gyr_x``,
            ``gyr_y``, and ``gyr_z`` columns.
        correction
            The ``result_.correction_rotations`` tuple returned by this method.
            Its first rotation aligns gravity; its second corrects the PA direction
            around the gravity-corrected sensor x-axis. Both are single right-angle
            rotations. Use two identity rotations for the nominal mounting.

        Returns
        -------
        pandas.DataFrame
            Body-frame acceleration and gyroscope data with the original index.
            The input is not modified. This operation performs no detection and
            needs no executed algorithm instance.

        Notes
        -----
        Unresolved gravity uses two identity rotations and assumes nominal mounting.
        Unresolved PA direction keeps the gravity correction and assumes the PA
        direction is correct. Replaying either fallback reproduces the returned
        data, but does not establish that orientation was resolved.
        """
        corrected = data
        for rotation in correction:
            if rotation.magnitude() != 0:
                corrected = flip_dataset(corrected, rotation)
        return to_body_frame(corrected)

    @property
    def correction_(self) -> tuple[Rotation, Rotation]:
        """Gravity and PA rotations applied by this run, including fallback rotations."""
        return self.result_.correction_rotations

    @property
    def correction_applied_(self) -> bool:
        """Whether a non-nominal correction was applied, independently of detection success."""
        return self.result_.correction_applied

    @property
    def corrected_data_(self) -> pd.DataFrame:
        """The reoriented IMU data in the anatomical frame."""
        return self.result_.data_corrected


def _validate_error_handling(error_type: str, parameter_name: str) -> None:
    if error_type not in ("raise", "warn", "ignore"):
        raise ValueError(f"{parameter_name} must be one of 'raise', 'warn', or 'ignore'.")


def _handle_error(error_type: ErrorHandling, message: str) -> None:
    if error_type == "raise":
        raise ValueError(message)
    if error_type == "warn":
        warnings.warn(message, UserWarning, stacklevel=2)


# Helper functions for each stage of the algorithm
def _detect_gravity(data: pd.DataFrame, grav_threshold_ms2: float) -> GravityDetectionResult:
    """
    Stage 1: identify which axis captures gravity.

    Stage 2: determine direction (up / down) and orientation family.

    Returns (where_grav, where_grav_points, family).
    family is None if no axis captures gravity.

    Possible families:
        ``is_up``   - gravity in sensor x axis, pointing up   (sensor correctly upright)
        ``is_down`` - gravity in sensor x axis, pointing down (sensor upside down)
        ``ml_up``   - gravity in sensor y axis, pointing up   (sensor rotated 90° sideways)
        ``ml_down`` - gravity in sensor y axis, pointing down (sensor rotated 90° sideways, inverted)
    """
    mean_x = data["acc_x"].mean()
    mean_y = data["acc_y"].mean()

    if abs(mean_x) >= grav_threshold_ms2:
        where_grav = "x"
        where_grav_points = "up" if mean_x > 0 else "down"
        family = "is_up" if where_grav_points == "up" else "is_down"

    elif abs(mean_y) >= grav_threshold_ms2:
        where_grav = "y"
        where_grav_points = "up" if mean_y > 0 else "down"
        family = "ml_up" if where_grav_points == "up" else "ml_down"

    else:
        where_grav = None
        where_grav_points = None
        family = None

    return where_grav, where_grav_points, family


def _cross_spec_x_z_phase_power_weighted(
    data: pd.DataFrame, sampling_rate_hz: float, gait_frequency_band_filter: BaseFilter
) -> Optional[float]:
    """
    Compute power-weighted mean cross-spectral phase between acc_x and acc_z.

    Computed across 0.5-2.5 Hz (gait stride frequency band).

    Signals are bandpass filtered before feature extraction.

    Positive → PA correctly oriented.
    Negative → PA reversed.
    Returns None if the bout is too short for filtering or spectral estimation, no stride-band frequencies are
    available, x-axis power in the stride band is zero, or the estimated phase is zero/near-zero and therefore has no
    usable sign for resolving PA direction.
    """
    # Apply bandpass filter before feature extraction
    try:
        filtered = (
            gait_frequency_band_filter.reset()
            .filter(data[["acc_x", "acc_z"]], sampling_rate_hz=sampling_rate_hz)
            .transformed_data_
        )
    except ValueError as e:
        if "padlen" in str(e):
            return None
        raise e from None

    if len(filtered) < 4:
        return None

    acc_x_filt = filtered["acc_x"].to_numpy()
    acc_z_filt = filtered["acc_z"].to_numpy()

    nperseg = min(256, len(acc_x_filt) // 2)
    f, cxy = signal.csd(acc_x_filt, acc_z_filt, fs=sampling_rate_hz, nperseg=nperseg)
    f, pxx_x = signal.welch(acc_x_filt, fs=sampling_rate_hz, nperseg=nperseg)

    stride_mask = (f >= 0.5) & (f <= 2.5)
    if not np.any(stride_mask):
        return None

    x_power = pxx_x[stride_mask]
    phase = np.angle(cxy[stride_mask])

    if x_power.sum() > 0:
        estimated_phase = float(np.average(phase, weights=x_power))
        if np.isclose(estimated_phase, 0.0):
            return None
        return estimated_phase

    return None
