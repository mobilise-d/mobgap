"""Named calculator prototypes for post-processing walking bouts."""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from mobgap.secondary_outcomes.base import BaseSecondaryOutcomeCalculator
from mobgap.secondary_outcomes.complexity._sample_entropy import SampleEntropy
from mobgap.secondary_outcomes.periodicity._gait_regularity_and_symmetry import GaitRegularityAndSymmetry
from mobgap.secondary_outcomes.periodicity._harmonic_ratio_peak_trough import HarmonicRatioPeakTrough
from mobgap.secondary_outcomes.periodicity._spectral_peak_features import SpectralPeakFeatures
from mobgap.secondary_outcomes.signal_statistics._root_mean_square import RootMeanSquare
from mobgap.secondary_outcomes.signal_statistics._standard_deviation_and_range import StandardDeviationAndRange
from mobgap.secondary_outcomes.smoothness._jerk_rms_ratio import JerkRMSRatio
from mobgap.secondary_outcomes.smoothness._log_dimensionless_jerk import LogDimensionlessJerk
from mobgap.secondary_outcomes.stride._stride_parameter_cv import StrideParameterCV

#: Default WB calculator prototypes, keyed by the algorithm names used in result columns.
#: Use ``calculator.reset().calculate(...)`` for each bout. To change a preset's parameters,
#: use ``calculator.clone().set_params(...)`` and put the configured calculator in your own mapping.
DEFAULT_WB_SDMO_CALCULATORS: Final[Mapping[str, BaseSecondaryOutcomeCalculator]] = MappingProxyType(
    {
        "sample_entropy": SampleEntropy(),
        "harmonic_ratio": HarmonicRatioPeakTrough(),
        "sd_range": StandardDeviationAndRange(),
        "log_dimensionless_jerk_acc": LogDimensionlessJerk(**LogDimensionlessJerk.PredefinedParameters.acc),
        "log_dimensionless_jerk_gyr": LogDimensionlessJerk(**LogDimensionlessJerk.PredefinedParameters.gyr),
        "rms_jerk_ratio": JerkRMSRatio(),
        "freq_amp_width": SpectralPeakFeatures(),
        "regularity_symmetry": GaitRegularityAndSymmetry(),
        "rms": RootMeanSquare(),
        "stride_level": StrideParameterCV(),
    }
)
