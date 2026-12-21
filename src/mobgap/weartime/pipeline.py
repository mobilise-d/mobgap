"""Pipeline for running wear-time detection algorithms on gait datasets."""

from __future__ import annotations

from typing import TYPE_CHECKING, Self

from tpcp import Pipeline, make_action_safe

from mobgap.data.base import BaseGaitDataset
from mobgap.weartime.base import BaseWeartimeDetector, base_weartime_docfiller

if TYPE_CHECKING:
    import pandas as pd


@base_weartime_docfiller
class WtdEmulationPipeline(Pipeline[BaseGaitDataset]):
    """Run a wear-time detection algorithm on a single dataset datapoint.

    Wrap a fitted detector for tpcp validation. For fitting, supply an untrained detector to
    :class:`~mobgap.weartime.xgboost.WtdMegaritisXGBoostTrainer` or
    :class:`~mobgap.weartime.cnn.WtdMegaritisCNNTrainer`.

    For training with hyperparameter optimization, wrap the trainer in
    :class:`~mobgap.weartime.optimization.WearTimeOptunaSearch`. The trainer's
    ``HyperparameterSearchPresets.sustain_weartime`` configures the search for SUSTAIN data.
    In evaluation cross-validation, use this Optuna search as the optimizer so that tuning and fitting
    run within each outer training fold, keeping the outer test data out of hyperparameter selection.

    Parameters
    ----------
    algo
        The wear-time detector that should be run/evaluated.

    Attributes
    ----------
    %(weartime_list_)s
    algo_
        The wear-time detector instance with all results after running the algorithm.
        This can be helpful for debugging or further analysis.

    Notes
    -----
    All emulation pipelines pass available metadata of the dataset to the algorithm.
    This includes the recording metadata (``recording_metadata``) and the participant metadata
    (``participant_metadata``), which are passed as keyword arguments to the ``detect`` method of the algorithm.
    In addition, we pass the group label of the datapoint as ``dp_group`` to the algorithm.
    This is usually not required by algorithms, but it can be helpful for dummy algorithms and cache keys.

    """

    algo: BaseWeartimeDetector

    algo_: BaseWeartimeDetector

    def __init__(self, algo: BaseWeartimeDetector) -> None:
        self.algo = algo

    @property
    def weartime_list_(self) -> pd.DataFrame:  # noqa: D102
        return self.algo_.weartime_list_

    @property
    def total_weartime_samples_(self) -> int:  # noqa: D102
        return self.algo_.total_weartime_samples_

    @property
    def total_weartime_min_(self) -> float:  # noqa: D102
        return self.algo_.total_weartime_min_

    @property
    def total_weartime_during_waking_min_(self) -> float:  # noqa: D102
        return self.algo_.total_weartime_during_waking_min_

    @make_action_safe
    def run(self, datapoint: BaseGaitDataset) -> Self:
        """Run the detector on a single datapoint."""
        single_sensor_imu_data = datapoint.data_ss
        sampling_rate_hz = datapoint.sampling_rate_hz

        kwargs = {
            **datapoint.recording_metadata,
            **datapoint.participant_metadata,
            "dp_group": datapoint.group_label,
            "sampling_rate_hz": sampling_rate_hz,
        }

        self.algo_ = self.algo.reset().detect(single_sensor_imu_data, **kwargs)

        return self


__all__ = ["WtdEmulationPipeline"]
