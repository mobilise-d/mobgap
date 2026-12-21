from __future__ import annotations

import json
import pickle
from collections.abc import Iterator, Sequence  # noqa: TC003 - tpcp resolves algorithm annotations at runtime.
from dataclasses import replace
from datetime import time
from functools import lru_cache
from importlib.resources import files
from types import MappingProxyType
from typing import Any, Self, TypedDict, Unpack

import numpy as np
import pandas as pd
from joblib import Memory, parallel_config
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted
from tpcp import cf, clone, make_action_safe
from tpcp.caching import hybrid_cache
from tpcp.misc import classproperty, set_defaults
from tpcp.parallel import Parallel, delayed
from xgboost import XGBClassifier

from mobgap.consts import BF_SENSOR_COLS, SF_SENSOR_COLS
from mobgap.utils.dtypes import get_frame_definition
from mobgap.weartime._model_config import WearTimeModelConfig
from mobgap.weartime.base import (
    BaseWeartimeDetector,
    _unify_weartime_df,
    base_weartime_docfiller,
)
from mobgap.weartime.utils._intervals import _validate_waking_hours, _with_local_datetimes
from mobgap.weartime.utils.ml_feature_extraction import window_start_end
from mobgap.weartime.utils.windows_to_weartime import (
    _overlapping_window_predictions_to_filtered_wear_intervals,
    remove_isolated_short_periods_from_intervals,
)
from mobgap.weartime.xgboost._features import (
    ORIENTATION_INVARIANT_FEATURE_SET,
    REDUCED_FEATURE_SET,
    _sensor_values,
    extract_features_batched,
    orientation_dependent_features,
)

_SklearnWearTimeClassifier = BaseEstimator


@lru_cache(maxsize=None)  # noqa: UP033 - Use the Python 3.8-compatible spelling.
def _load_pickle_resource(file_name: str) -> Any:
    resource = files("mobgap.weartime.xgboost._models").joinpath(file_name)
    with resource.open("rb") as file:
        return pickle.load(file)


class _FeatureExtractionKwargs(TypedDict):
    sampling_rate_hz: float
    window_samples: int
    step_samples: int
    window_chunk_size: int
    sensor_cols: tuple[str, ...]
    feature_names: tuple[str, ...]
    requires_body_frame: bool


def _validate_sensor_cols(sensor_cols: Sequence[str]) -> None:
    if len(sensor_cols) != len(BF_SENSOR_COLS) or set(sensor_cols) != set(BF_SENSOR_COLS):
        raise ValueError(
            f"XGBoost wear-time extraction requires all six unique body-frame IMU columns {BF_SENSOR_COLS}, "
            f"got {tuple(sensor_cols)}."
        )


def _extract_recording_feature_batches(
    data: pd.DataFrame,
    *,
    sampling_rate_hz: float,
    window_samples: int,
    step_samples: int,
    window_chunk_size: int,
    sensor_cols: tuple[str, ...],
    feature_names: tuple[str, ...],
    requires_body_frame: bool = True,
) -> list[np.ndarray]:
    """Keep the recording in its native dtype and return float32 feature batches for XGBoost."""
    _validate_sensor_cols(sensor_cols)
    window_start_end_ = window_start_end(len(data), window_samples, step_samples)
    if len(window_start_end_) == 0:
        return []
    if requires_body_frame:
        # Named features use anatomical axes, independently of the configured input order.
        sensor_frame = data.loc[:, sorted(sensor_cols, key=BF_SENSOR_COLS.index)]
    else:
        frame = get_frame_definition(data, ["sensor", "body"])
        if frame == "sensor":
            # SO(3)-invariant features depend only on 3D vector geometry, not axis labels.
            sensor_frame = data.loc[:, SF_SENSOR_COLS]
        else:
            sensor_frame = data.loc[:, sorted(sensor_cols, key=BF_SENSOR_COLS.index)]
    sensor_data = _sensor_values(sensor_frame)

    def extract_batch(batch_start_end: np.ndarray) -> np.ndarray:
        return extract_features_batched(
            sensor_data,
            batch_start_end,
            fs=sampling_rate_hz,
            feature_names=feature_names,
        ).to_numpy(dtype=np.float32, copy=False)

    return Parallel()(
        delayed(extract_batch)(window_start_end_[start : start + window_chunk_size])
        for start in range(0, len(window_start_end_), window_chunk_size)
    )


def _recording_feature_batches(
    data: pd.DataFrame, *, memory: Memory, feature_kwargs: _FeatureExtractionKwargs, n_jobs: int = 1
) -> list[np.ndarray]:
    extract = _extract_recording_feature_batches
    if memory.location is not None:
        extract = hybrid_cache(memory, False, fast_inaccurate_hashing=True)(extract)
    # Execution policy stays outside the cached arguments: training and inference
    # share features even when they use different numbers of workers.
    with parallel_config(backend="threading", n_jobs=n_jobs):
        return extract(data, **feature_kwargs)


@base_weartime_docfiller
class WtdMegaritisXGBoost(BaseWeartimeDetector):
    """Detect wear-time intervals from windowed lower-back IMU features using XGBoost.

    The detector extracts time-domain and frequency-domain features from overlapping windows and classifies
    each window with a sklearn-compatible classifier. By default, ``WtdMegaritisXGBoost`` and
    ``PredefinedParameters.sustain_weartime`` use the 74-feature SO(3) orientation-invariant model, which accepts
    both sensor-frame and body-frame IMU data without requiring known mounting alignment. The 79-feature oriented
    variant (90%% cumulative SHAP importance, body frame required) remains available via
    ``PredefinedParameters.sustain_weartime_oriented`` and ``PredefinedParameters.empty_oriented``. Custom models
    can select any subset or mix of the 304 supported features via ``model_config.feature_names``.

    **Data Requirements:** Requires all six ``acc_*`` and ``gyr_*`` IMU channels at the fitted model's native
    sampling rate ``model_config.sampling_rate_hz``. Orientation-invariant configurations
    (``model_config.requires_body_frame=False``) accept either sensor-frame or body-frame data; orientation-dependent
    configurations (``model_config.requires_body_frame=True``) require body-frame data. Passing a different sampling
    rate raises ``ValueError`` (data is never resampled implicitly).

    Parameters
    ----------
    clf
        Sklearn-compatible classifier defining the model type and parameters. Supply it untrained to
        :class:`~mobgap.weartime.xgboost.WtdMegaritisXGBoostTrainer`; detection requires a fitted estimator with
        binary ``predict_proba`` for classes ``[0, 1]``.
    model_config
        Window duration, channel order and feature order owned by this detector. An unknown sampling rate is filled
        when fitting; the completed configuration carries the native rate required for inference.
    overlap
        Fractional overlap of inference windows in ``[0, 1)``. Training overlap is configured on the trainer.
    prediction_threshold
        Probability threshold in ``[0, 1]``; wear probabilities greater than or equal to this value become wear
        predictions.
    window_chunk_size
        Number of feature windows processed in one batch.
    n_jobs_features
        Number of joblib threads over feature batches within a recording.
    memory
        Optional joblib cache for complete recording feature batches. Worker count does not change cache keys.
    waking_hours
        Local waking-hours interval used for the reported waking wear time.

    Other Parameters
    ----------------
    %(other_parameters)s

    Attributes
    ----------
    %(weartime_list_)s
    %(total_weartime_samples_)s
    %(total_weartime_min_)s
    %(total_weartime_during_waking_min_)s
    clf_
        The classifier used for the latest ``detect`` call.
    window_predictions_
        Binary window-level wear predictions.
    window_probabilities_
        Window-level wear probabilities.
    window_start_end_
        ``[start, end)`` sample boundaries for each classified window.

    Notes
    -----
    .. [1] Megaritis, D., Tasca, P., Kirk, C., Bicer, M., Caulfield, B., Rooks, D., Cereatti, A., Vogiatzis, I., &
       Del Din, S. (2026). Wear-Time Detection for Lower-Back Wearable Devices: A Validation Study from Signal
       Processing to Foundation Models. *Sensors*, 26(24), 7965. https://doi.org/10.3390/s26247965
    """

    clf: _SklearnWearTimeClassifier
    model_config: WearTimeModelConfig
    window_predictions_: np.ndarray
    window_probabilities_: np.ndarray
    window_start_end_: np.ndarray

    class PredefinedParameters:
        """Fitted SUSTAIN model artifacts and their native input configuration."""

        @classproperty
        def empty_xgboost(cls) -> MappingProxyType[str, Any]:  # noqa: N805
            """Create a fresh orientation-invariant XGBoost classifier with 74 SO(3)-invariant features.

            Uses unrectified 3D and gravity-frame Welch spectra, pointwise norm/angle statistics,
            gravity-frame dynamics and 3D vector jerk, short-lag 3D autocorrelations, 5-block
            sub-window drift ratios, and 3D covariance/coupling invariants. Accepts both sensor-frame
            and body-frame IMU inputs (``requires_body_frame=False``). Fit with
            :class:`~mobgap.weartime.xgboost.WtdMegaritisXGBoostTrainer` at the intended native sampling rate.
            """
            return MappingProxyType(
                {
                    "clf": XGBClassifier(
                        n_estimators=100,
                        max_depth=5,
                        learning_rate=0.1,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        min_child_weight=3,
                        random_state=42,
                        n_jobs=4,
                    ),
                    "model_config": WearTimeModelConfig(
                        feature_names=ORIENTATION_INVARIANT_FEATURE_SET,
                        requires_body_frame=False,
                    ),
                    "overlap": 0.75,
                    "prediction_threshold": 0.5,
                    "window_chunk_size": 1024,
                    "n_jobs_features": 4,
                    "memory": Memory(None),
                    "waking_hours": (time(7), time(22)),
                }
            )

        @staticmethod
        def _load_packaged_preset(prefix: str) -> MappingProxyType[str, Any]:
            with files("mobgap.weartime.xgboost._models").joinpath(f"{prefix}_model_config.json").open() as file:
                config = WearTimeModelConfig.from_dict(json.load(file))
            return MappingProxyType(
                {"clf": clone(_load_pickle_resource(f"{prefix}_model.pkl")), "model_config": config}
            )

        @classproperty
        def empty_oriented(cls) -> MappingProxyType[str, Any]:  # noqa: N805
            """Create a fresh oriented XGBoost classifier with the 79-feature reduced set (body frame required)."""
            return MappingProxyType(
                {
                    **cls.empty_xgboost,
                    "model_config": WearTimeModelConfig(
                        feature_names=REDUCED_FEATURE_SET,
                        requires_body_frame=True,
                    ),
                }
            )

        @classproperty
        def sustain_weartime(cls) -> MappingProxyType[str, Any]:  # noqa: N805
            """Load the default fitted orientation-invariant SUSTAIN classifier (sensor or body frame)."""
            return cls._load_packaged_preset("xgboost_sustain_weartime_orientation_invariant")

        @classproperty
        def sustain_weartime_oriented(cls) -> MappingProxyType[str, Any]:  # noqa: N805
            """Load the fitted oriented 79-feature SUSTAIN classifier (body frame required)."""
            return cls._load_packaged_preset("xgboost_sustain_weartime")

    @set_defaults(**{k: cf(v) for k, v in PredefinedParameters.empty_xgboost.items()})
    def __init__(
        self,
        *,
        clf: _SklearnWearTimeClassifier,
        model_config: WearTimeModelConfig,
        overlap: float,
        prediction_threshold: float,
        window_chunk_size: int,
        n_jobs_features: int,
        memory: Memory,
        waking_hours: tuple[time, time],
    ) -> None:
        self.clf = clf
        self.model_config = model_config
        self.overlap = overlap
        self.prediction_threshold = prediction_threshold
        self.window_chunk_size = window_chunk_size
        self.n_jobs_features = n_jobs_features
        self.memory = memory
        self.waking_hours = waking_hours

    @property
    def orientation_dependent_features(self) -> tuple[str, ...]:
        """Configured features that depend on sensor mounting orientation."""
        return orientation_dependent_features(self.model_config.feature_names)

    @property
    def is_orientation_invariant(self) -> bool:
        """Whether every feature configured in ``model_config.feature_names`` is SO(3)-invariant."""
        return len(self.orientation_dependent_features) == 0

    @property
    def requires_body_frame(self) -> bool:
        """Whether this configured XGBoost detector requires body-frame input."""
        if not self.model_config.requires_body_frame and not self.is_orientation_invariant:
            raise ValueError(
                "model_config.requires_body_frame=False is only valid for orientation-invariant feature sets, "
                f"but orientation-dependent features are configured: {self.orientation_dependent_features}."
            )
        return self.model_config.requires_body_frame

    @make_action_safe
    @base_weartime_docfiller
    def detect(self, data: pd.DataFrame, *, sampling_rate_hz: float, **_: Unpack[dict[str, Any]]) -> Self:
        """%(detect_short)s using an XGBoost classifier with overlapping feature windows."""
        self.data = data
        self.sampling_rate_hz = sampling_rate_hz
        _validate_waking_hours(self.waking_hours)
        self._validate_input_frame(data)

        clf = self.clf
        check_is_fitted(clf)
        self.model_config.validate_sampling_rate(sampling_rate_hz)
        feature_names = self.model_config.feature_names
        self.clf_ = clf

        window_samples, step_samples = self._window_parameters(sampling_rate_hz)
        self.window_start_end_ = window_start_end(len(data), window_samples, step_samples)

        raw_batches = self._extract_feature_arrays(
            data,
            sampling_rate_hz=sampling_rate_hz,
            window_start_end_=self.window_start_end_,
            feature_names=feature_names,
        )
        use_raw_array = isinstance(clf, XGBClassifier)
        probability_batches: list[np.ndarray] = []
        predict_chunk_limit = 65_536
        pending: list[np.ndarray] = []
        pending_rows = 0
        for batch in raw_batches:
            pending.append(batch)
            pending_rows += len(batch)
            if pending_rows >= predict_chunk_limit:
                combined = pending[0] if len(pending) == 1 else np.concatenate(pending, axis=0)
                clf_input = combined if use_raw_array else pd.DataFrame(combined, columns=feature_names)
                probability_batches.append(clf.predict_proba(clf_input)[:, 1].astype(np.float32, copy=False))
                pending.clear()
                pending_rows = 0
        if pending:
            combined = pending[0] if len(pending) == 1 else np.concatenate(pending, axis=0)
            clf_input = combined if use_raw_array else pd.DataFrame(combined, columns=feature_names)
            probability_batches.append(clf.predict_proba(clf_input)[:, 1].astype(np.float32, copy=False))

        self.window_probabilities_ = (
            np.concatenate(probability_batches).astype(np.float32, copy=False)
            if probability_batches
            else np.empty(0, dtype=np.float32)
        )
        self.window_predictions_ = (self.window_probabilities_ >= self.prediction_threshold).astype(np.int32)

        if len(self.window_predictions_) == 0:
            self.weartime_list_ = _unify_weartime_df(pd.DataFrame(columns=["start", "end"]).rename_axis(index="wt_id"))
            self.weartime_list_ = _with_local_datetimes(self.weartime_list_, data, sampling_rate_hz)
            return self

        weartime_intervals = _overlapping_window_predictions_to_filtered_wear_intervals(
            predictions=self.window_predictions_,
            data_length=len(data),
            window_samples=window_samples,
            step_samples=step_samples,
            sampling_rate_hz=sampling_rate_hz,
            min_confidence_short_bouts=0.90,
            short_bout_threshold_minutes=20,
            min_bout_duration_seconds=15,
        )
        weartime_intervals = remove_isolated_short_periods_from_intervals(
            weartime_intervals,
            data_length=len(data),
            min_period_s=15,
            sampling_rate_hz=sampling_rate_hz,
        )
        self.weartime_list_ = pd.DataFrame(weartime_intervals, columns=["start", "end"]).rename_axis(index="wt_id")
        self.weartime_list_["end"] = self.weartime_list_["end"].clip(upper=len(data))
        self.weartime_list_ = _unify_weartime_df(self.weartime_list_)
        self.weartime_list_ = _with_local_datetimes(self.weartime_list_, data, sampling_rate_hz)

        return self

    def extract_features(self, data: pd.DataFrame, sampling_rate_hz: float) -> pd.DataFrame:
        """Extract features without running the classifier, including from an untrained input configuration."""
        self._validate_input_frame(data)
        window_samples, step_samples = self._window_parameters(sampling_rate_hz)
        window_start_end_ = window_start_end(len(data), window_samples, step_samples)
        feature_names = self.model_config.feature_names
        feature_batches = list(
            self._iter_feature_batches(
                data,
                sampling_rate_hz=sampling_rate_hz,
                window_start_end_=window_start_end_,
                feature_names=feature_names,
            )
        )
        return (
            pd.concat(feature_batches, axis=0, ignore_index=True)
            if feature_batches
            else pd.DataFrame(columns=feature_names)
        )

    def _window_parameters(self, sampling_rate_hz: float) -> tuple[int, int]:
        config = self.model_config
        if config.sampling_rate_hz is None:
            config = replace(config, sampling_rate_hz=sampling_rate_hz)
        config.validate_sampling_rate(sampling_rate_hz)
        return config.window_parameters(self.overlap)

    def _extract_feature_arrays(
        self,
        data: pd.DataFrame,
        *,
        sampling_rate_hz: float,
        window_start_end_: np.ndarray,
        feature_names: Sequence[str],
    ) -> list[np.ndarray]:
        _validate_sensor_cols(self.model_config.sensor_cols)
        if len(window_start_end_) == 0:
            return []
        if self.window_chunk_size <= 0:
            raise ValueError("`window_chunk_size` must be a positive integer.")

        window_samples, step_samples = self._window_parameters(sampling_rate_hz)
        feature_kwargs: _FeatureExtractionKwargs = {
            "sampling_rate_hz": self.model_config.sampling_rate_hz
            if self.model_config.sampling_rate_hz is not None
            else sampling_rate_hz,
            "window_samples": window_samples,
            "step_samples": step_samples,
            "window_chunk_size": self.window_chunk_size,
            "sensor_cols": self.model_config.sensor_cols,
            "feature_names": tuple(feature_names),
            "requires_body_frame": self.requires_body_frame,
        }
        return _recording_feature_batches(
            data, memory=self.memory, feature_kwargs=feature_kwargs, n_jobs=self.n_jobs_features
        )

    def _iter_feature_batches(
        self,
        data: pd.DataFrame,
        *,
        sampling_rate_hz: float,
        window_start_end_: np.ndarray,
        feature_names: Sequence[str],
    ) -> Iterator[pd.DataFrame]:
        for feature_values in self._extract_feature_arrays(
            data,
            sampling_rate_hz=sampling_rate_hz,
            window_start_end_=window_start_end_,
            feature_names=feature_names,
        ):
            yield pd.DataFrame(feature_values, columns=feature_names)
