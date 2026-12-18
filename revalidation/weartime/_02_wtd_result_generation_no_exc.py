"""
.. _wtd_val_gen_no_exc:

Revalidation of the wear-time detection algorithms
==================================================

This script runs a participant-LOSO revalidation on the SUSTAIN human
recordings (keeping only days with at least eight hours of data) together with
a fixed, seeded train/test split of the simulated non-wear recordings that is
reused across every human fold. All days from a given simulated recording stay
in the same half.

We run six detector setups:

- ``WtdMegaritisSignal__default`` evaluates the shipped defaults without tuning
  using ``DummyOptimize``.
- ``WtdMegaritisSignal__threshold_optimized`` retunes its decision thresholds
  inside each outer training fold using ``OptunaSearch``.
- ``WtdMegaritisXGBoost__optimized_and_retrained`` uses the SUSTAIN Optuna
  preset to tune hyperparameters on human-only inner validation and refit on
  each outer training fold.
- ``WtdMegaritisXGBoost__orientation_invariant_optimized_and_retrained`` uses
  the 74-feature SO(3)-invariant XGBoost preset and its expanded Optuna search
  space on the same outer and inner folds.
- ``WtdMegaritisCNN__retrained`` and ``WtdMegaritisCNNLSTM__retrained`` train
  freshly initialized weights on each outer training fold via ``Optimize``,
  reusing the fixed hyperparameters selected on the full SUSTAIN dataset in
  ``scripts/retrain_weartime_models/train.py``.

.. warning::
    Do not use these numbers as final benchmark or deployment performance
    estimates. Because the detectors were developed on the same SUSTAIN cohort
    evaluated here, every setup suffers from some form of
    development-evaluation data leak (overhyping, double-dipping, or leaks
    across a multistep pipeline):

    - ``WtdMegaritisCNN__retrained`` and ``WtdMegaritisCNNLSTM__retrained``
      suffer from a hyperparameter train-test leak (overhyping). Running a full
      nested hyperparameter search inside LOSO is not computationally feasible
      here, so each fold only retrains the weights from scratch while reusing
      the fixed hyperparameters (``learning_rate``, ``dropout_rate``,
      ``training_batch_size``, ``epochs``, ``gradient_clipnorm``) tuned on the
      full SUSTAIN dataset. That is not how a clean, unbiased evaluation should
      be done; it is a pragmatic compromise to get rough ballpark numbers given
      our compute and data limits. During training, performance was
      surprisingly insensitive to these hyperparameters, so even
      pessimistically we still expect unbiased accuracy on this dataset to land
      somewhere around 90%.
    - ``WtdMegaritisSignal__default`` is a direct case of double-dipping
      (overhyping): its shipped defaults, along with its three features and
      heuristic design, were originally optimized on SUSTAIN.
    - ``WtdMegaritisSignal__threshold_optimized``,
      ``WtdMegaritisXGBoost__optimized_and_retrained``, and
      ``WtdMegaritisXGBoost__orientation_invariant_optimized_and_retrained``
      still have a multistep-pipeline (feature-selection) leak. Even though Signal's
      thresholds and XGBoost's hyperparameters and trees are tuned inside each
      outer fold, the underlying feature sets (Signal's three features and
      heuristic rules, XGBoost's fixed 79-feature SHAP list, and the 74-feature
      rotation-invariant subset) were developed and selected on the full SUSTAIN
      cohort.

    These results are still useful as a ballpark estimate and a rough relative
    comparison of which approach is likely to work best. That said, all of the
    detectors perform well here, and wear-time detection depends heavily on the
    specifics of a study, including how the sensor is attached, the sensor
    hardware, the target population, sleep and sedentary behavior, and motion
    artifacts during non-wear. In practice, rechecking the algorithms on an
    independent dataset that matches your actual use case is what really
    matters.

.. note::
    Well-annotated wear-time datasets are hard to come by. If you have an
    annotated wear-time dataset and would like to help us run proper
    independent evaluations, please get in touch!

Per-day and per-fold metrics and raw interval matches are saved locally. The
analysis summarizes labeled-sample confusion counts with day, participant and
fold weighting, and averages daily errors for duration summaries. Participant
010's uncertain ground truth is excluded from scoring; the detector still
receives its full signal.
Undefined daily metrics are NaN.

.. warning::
    Read :ref:`revalidation` before changing this script. These results are
    unpublished; keep the ``_no_exc`` suffix until they are intended for the
    public validation-result release.

"""

# %%
# Configure the detectors and the daily dataset
# ---------------------------------------------
from dataclasses import replace
from pathlib import Path

import optuna
import tpcp
from joblib import Memory
from mobgap import PROJECT_ROOT
from mobgap.data import SustainWearTimeDataset
from mobgap.utils.evaluation import EvaluationCV, save_evaluation_results
from mobgap.utils.misc import get_env_var
from mobgap.weartime import WtdMegaritisSignal
from mobgap.weartime.cnn import WtdMegaritisCNN, WtdMegaritisCNNTrainer
from mobgap.weartime.evaluation import wtd_score
from mobgap.weartime.optimization import WearTimeOptunaSearch
from mobgap.weartime.pipeline import WtdEmulationPipeline
from mobgap.weartime.xgboost import (
    WtdMegaritisXGBoost,
    WtdMegaritisXGBoostTrainer,
)
from sklearn.model_selection import LeaveOneGroupOut
from tpcp.optimize import DummyOptimize, Optimize
from tpcp.optimize.optuna import OptunaSearch
from tpcp.validate import (
    CombinedSplitter,
    DatasetSplitter,
    NoSplit,
    SubsetSplitter,
)

# Disable tpcp runtime safety checks for full revalidation runs (see :ref:`runtime_safety_checks`).
tpcp.set_config(runtime_safety_checks=False)

cache_dir = Path(
    get_env_var("MOBGAP_CACHE_DIR_PATH", PROJECT_ROOT / ".cache")
).expanduser()
results_base_path = (
    Path(get_env_var("MOBGAP_VALIDATION_DATA_PATH"))
    / "results/weartime_loso_no_exc_min8h"
)
condition_name = "sustain_weartime"
n_jobs = int(get_env_var("MOBGAP_N_JOBS", 1))
SEED = 42


def _signal_study_params(seed: int) -> dict:
    return {
        "direction": "maximize",
        "sampler": optuna.samplers.TPESampler(seed=seed),
    }


def _create_signal_search_space(trial: optuna.Trial) -> None:
    trial.suggest_float("algo__gyr_centroid_thresh_hz", 10.0, 25.0)
    trial.suggest_float("algo__acc_pa_std_thresh_ms2", 0.05, 0.50)
    trial.suggest_float("algo__macro_nonwear_thresh", 0.20, 0.70)


def _untrained_sustain_cnn(preset_name: str) -> WtdMegaritisCNN:
    # Keep the packaged model's architecture and tuned dropout_rate, but strip
    # its fitted weights so every outer LOSO fold trains from scratch.
    detector = WtdMegaritisCNN(
        **getattr(WtdMegaritisCNN.PredefinedParameters, preset_name)
    )
    return detector.set_params(
        model__model=None,
        model__model_config=replace(
            detector.model.model_config, sampling_rate_hz=None
        ),
    )


dataset_sustain_weartime = SustainWearTimeDataset(
    Path(get_env_var("MOBGAP_SUSTAIN_WEARTIME_DATASET_PATH")).expanduser(),
    tz="Europe/London",
    additional_sensors_enabled=(),
    memory=Memory(cache_dir),
    assume_correctly_aligned_to_body_frame=True,
)
# See the module warning above for the data-leakage caveats of each setup:
# the CNN variants skip nested hyperparameter search and only retrain weights
# per fold, while the Signal and XGBoost setups still rely on features (or
# default thresholds) originally developed on SUSTAIN.
optimizers = {
    "WtdMegaritisSignal__default": DummyOptimize(
        WtdEmulationPipeline(
            WtdMegaritisSignal(memory=Memory(cache_dir, verbose=0))
        ),
        ignore_potential_user_error_warning=True,
    ),
    "WtdMegaritisSignal__threshold_optimized": OptunaSearch(
        WtdEmulationPipeline(
            WtdMegaritisSignal(memory=Memory(cache_dir, verbose=0))
        ),
        get_study_params=_signal_study_params,
        create_search_space=_create_signal_search_space,
        scoring=wtd_score,
        score_name="combined__accuracy",
        n_trials=50,
        random_seed=SEED,
    ),
    "WtdMegaritisXGBoost__optimized_and_retrained": WearTimeOptunaSearch(
        WtdMegaritisXGBoostTrainer(
            algo=WtdMegaritisXGBoost(
                **{
                    **WtdMegaritisXGBoost.PredefinedParameters.empty_oriented,
                    "memory": Memory(cache_dir, compress=3, verbose=0),
                }
            ),
        ),
        **WtdMegaritisXGBoostTrainer.HyperparameterSearchPresets.sustain_weartime_oriented,
    ),
    "WtdMegaritisXGBoost__orientation_invariant_optimized_and_retrained": WearTimeOptunaSearch(
        WtdMegaritisXGBoostTrainer(
            algo=WtdMegaritisXGBoost(
                **{
                    **WtdMegaritisXGBoost.PredefinedParameters.empty_xgboost,
                    "memory": Memory(cache_dir, compress=3, verbose=0),
                }
            ),
        ),
        **WtdMegaritisXGBoostTrainer.HyperparameterSearchPresets.sustain_weartime,
    ),
    "WtdMegaritisCNN__retrained": Optimize(
        WtdMegaritisCNNTrainer(
            algo=_untrained_sustain_cnn("sustain_weartime_cnn"),
            **WtdMegaritisCNNTrainer.PredefinedParameters.sustain_weartime_cnn,
        )
    ),
    "WtdMegaritisCNNLSTM__retrained": Optimize(
        WtdMegaritisCNNTrainer(
            algo=_untrained_sustain_cnn("sustain_weartime_cnn_lstm"),
            **WtdMegaritisCNNTrainer.PredefinedParameters.sustain_weartime_cnn_lstm,
        )
    ),
}

# %%
# Hold out every day of one human participant per fold
# ----------------------------------------------------
# The dataset contains human recordings and simulated non-wear recordings.
# Human recordings are the main evaluation population. Participant LOSO holds
# out all days from one person to estimate performance on unseen participants.
#
# Simulated non-wear recordings contain movement patterns that differ from
# everyday human recordings, so their evaluation results are analyzed separately.
# They can still provide useful non-wear examples when training the models.
#
# We combine participant LOSO with a fixed split of simulated source recordings.
# Every human fold receives the same simulated training recordings, while the
# remaining simulated recordings are added to every fold's test set. All days
# from a simulated recording stay together in either training or testing.
#
# Each test set therefore contains an unseen human participant and the same
# held-out simulated recordings. The analysis separates these populations again
# before calculating their metrics. This gives us both sets of predictions in
# one evaluation run without managing intermediate trained models separately.
splitter = CombinedSplitter(
    parts=[
        (
            "human",
            SubsetSplitter(
                lambda days: days.get_subset(recording_type="human_movement"),
                DatasetSplitter(LeaveOneGroupOut(), groupby="participant_id"),
            ),
        ),
        (
            "simulated_non_wear",
            SubsetSplitter(
                lambda days: days.get_subset(
                    recording_type="simulated_movements"
                ),
                # This is a fixed split of the simulated non-wear recordings.
                # The same split is used for each fold of the human recordings.
                NoSplit(
                    None,
                    train=lambda days: days.get_subset(
                        recording_id=days.index["recording_id"]
                        .drop_duplicates()
                        .sort_values()
                        .sample(frac=1, random_state=SEED)
                        .iloc[: days.index["recording_id"].nunique() // 2]
                        .tolist()
                    ),
                    test=lambda days: days.get_subset(
                        recording_id=days.index["recording_id"]
                        .drop_duplicates()
                        .sort_values()
                        .sample(frac=1, random_state=SEED)
                        .iloc[days.index["recording_id"].nunique() // 2 :]
                        .tolist()
                    ),
                ),
            ),
        ),
    ]
)

# %%
# Evaluate held-out days and save the standard result tables
# ----------------------------------------------------------
results_sustain_weartime = {
    name: EvaluationCV(
        dataset_sustain_weartime,
        scoring=wtd_score,
        cv_iterator=splitter,
        cv_params={"n_jobs": n_jobs, "return_train_score": False},
    ).run(optimizer)
    for name, optimizer in optimizers.items()
}

for name, result in results_sustain_weartime.items():
    save_evaluation_results(
        name,
        result,
        condition=condition_name,
        base_path=results_base_path,
        raw_results=[
            "matches",
            "detected",
            "detected_scored",
            "reference",
            "reference_scored",
            "reference_waking",
        ],
        include_non_stable_results=True,
    )
