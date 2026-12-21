"""Input requirements carried by fitted wear-time models."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from mobgap.consts import BF_SENSOR_COLS
from mobgap.utils.dtypes import assert_is_sensor_data, get_frame_definition

if TYPE_CHECKING:
    import pandas as pd


@dataclass(frozen=True)
class WearTimeModelConfig:
    """Immutable model input configuration, completed and saved during training.

    Sampling rate, window duration and channel order must match training. XGBoost additionally requires the
    ordered feature names. CNN models use an empty feature tuple because they operate on raw windows.
    Before fitting, sampling_rate_hz may be None; the trainer fills the actual dataset rate.
    Fitted inference requires a native rate. Inference overlap, thresholds and execution settings belong to
    the detector.

    ``requires_body_frame`` controls whether input data must be in the body frame (``True``, required for
    orientation-dependent models) or may be provided in either the sensor frame or body frame (``False``, for
    SO(3) orientation-invariant models).
    """

    sampling_rate_hz: float | None = None
    window_sec: float = 5.0
    sensor_cols: tuple[str, ...] = tuple(BF_SENSOR_COLS)
    feature_names: tuple[str, ...] = ()
    requires_body_frame: bool = True

    def validate_frame(self, data: pd.DataFrame) -> Literal["sensor", "body"]:
        """Validate that ``data`` matches the coordinate-frame requirement of this model."""
        if self.requires_body_frame:
            assert_is_sensor_data(data, frame="body")
            return "body"
        return get_frame_definition(data, ["sensor", "body"])

    def validate_sampling_rate(self, sampling_rate_hz: float) -> None:
        """Require the model's native sampling rate; data is never resampled implicitly."""
        if self.sampling_rate_hz is None:
            raise ValueError(
                "The wear-time model has no configured native sampling rate. "
                "Fit the model with a trainer or set `model_config.sampling_rate_hz` explicitly."
            )
        if not np.isclose(sampling_rate_hz, self.sampling_rate_hz):
            raise ValueError(
                f"The wear-time model requires {self.sampling_rate_hz} Hz, but received {sampling_rate_hz} Hz. "
                "Resample the input explicitly or use a model trained at this rate."
            )

    def window_parameters(self, overlap: float) -> tuple[int, int]:
        """Return sample counts using the trained rate, including for nearly equal reported rates."""
        if not 0 <= overlap < 1:
            raise ValueError("`overlap` must be in [0, 1).")
        window_samples = round(self.window_sec * self.sampling_rate_hz)
        if window_samples <= 0:
            raise ValueError("The model window must contain at least one sample.")
        return window_samples, window_samples - int(window_samples * overlap)

    def to_dict(self) -> dict[str, Any]:
        """Return the input requirements for JSON artifact export."""
        return asdict(self)

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> WearTimeModelConfig:
        """Restore tuple-valued input requirements from a JSON artifact."""
        return cls(
            sampling_rate_hz=config["sampling_rate_hz"],
            window_sec=config["window_sec"],
            sensor_cols=tuple(config["sensor_cols"]),
            feature_names=tuple(config["feature_names"]),
            requires_body_frame=bool(config.get("requires_body_frame", True)),
        )
