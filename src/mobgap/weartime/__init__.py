"""Wear-time signal detection and shared model input and training interfaces.

All current MobGap detectors that estimate wear from sensor signals require correctly oriented
data whenever the sensor is worn. Automatic reorientation in the gait pipeline only corrects gait
sequences. It leaves the signal used for wear-time detection unchanged.

See :ref:`wear_time_orientation` before estimating wear time if the sensor may have moved or
been reattached in a different orientation.
"""

from mobgap.weartime._assume_always_worn import AssumeAlwaysWornWearTimeDetector
from mobgap.weartime._model_config import WearTimeModelConfig
from mobgap.weartime._wtd_megaritis_signal import WtdMegaritisSignal
from mobgap.weartime.base import TrainingData

__all__ = ["AssumeAlwaysWornWearTimeDetector", "TrainingData", "WearTimeModelConfig", "WtdMegaritisSignal"]
