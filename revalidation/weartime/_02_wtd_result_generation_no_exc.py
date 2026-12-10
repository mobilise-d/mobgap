"""
.. _wtd_val_gen_no_exc:

Revalidation of the wear-time detection algorithms
==================================================

This script evaluates ``WtdMegaritisSignal__default`` (default parameters),
``WtdMegaritisSignal__threshold_optimized`` (per-fold Optuna threshold tuning),
``WtdMegaritisXGBoost__optimized_and_retrained``,
``WtdMegaritisCNN__retrained`` and ``WtdMegaritisCNNLSTM__retrained`` on
SUSTAIN human recordings with participant LOSO. Each held-out participant
contributes daily datapoints with at least eight hours of recorded data.
Simulated non-wear source recordings use a fixed, seeded train/test split,
repeated in every human fold. All evaluated days from one simulated recording
remain in the same half.

``WtdMegaritisSignal__default`` evaluates the shipped fixed defaults with
``DummyOptimize``. ``WtdMegaritisSignal__threshold_optimized`` tunes its
decision thresholds per outer training fold with ``OptunaSearch``.
``WtdMegaritisXGBoost__optimized_and_retrained`` uses the SUSTAIN Optuna preset
to tune hyperparameters on human-only inner validation and refit each outer
training fold. ``WtdMegaritisCNN__retrained`` and
``WtdMegaritisCNNLSTM__retrained`` re-fit freshly initialized weights on each
outer training fold using ``Optimize`` with the fixed hyperparameters
previously selected on the full SUSTAIN dataset in
``scripts/retrain_weartime_models/train.py``.

.. warning::
    **Biased evaluation — development-evaluation data leaks (overhyping /
    double-dipping):** These results are biased and should not be used to define
    final benchmark or deployment performance metrics.

    - **Neural networks (``WtdMegaritisCNN__retrained`` and
      ``WtdMegaritisCNNLSTM__retrained``) — hyperparameter train-test leak
      (overhyping):** Nested hyperparameter optimization inside LOSO is
      computationally infeasible here. Instead, each outer fold re-trains
      weights from scratch using the fixed hyperparameters (``learning_rate``,
      ``dropout_rate``, ``training_batch_size``, ``epochs``,
      ``gradient_clipnorm``) previously tuned on the full SUSTAIN cohort. This
      violates development-evaluation independence and is not how a clean
      unbiased evaluation should be performed; it is an explicit compromise due
      to compute and dataset limitations to provide ballpark numbers. Based on
      the hyperparameter searches during training, sensitivity to these
      hyperparameters was surprisingly low, so we pessimistically assume an
      unbiased performance in the neighborhood of 90% accuracy on this specific
      dataset.
    - **``WtdMegaritisSignal__default`` — double-dipping / overhyping:**
      Evaluated with its shipped fixed defaults without per-fold re-tuning; the
      default parameters (along with its three features and heuristic structure)
      were originally optimized on the SUSTAIN wear-time dataset.
    - **``WtdMegaritisSignal__threshold_optimized`` and
      ``WtdMegaritisXGBoost__optimized_and_retrained`` — multistep-pipeline /
      feature-selection leak:** Although Signal's decision thresholds and
      XGBoost's hyperparameters and trees are tuned inside each outer LOSO fold,
      their underlying feature sets (Signal's three features and heuristic
      structure; XGBoost's frozen 79-feature SHAP list) were originally
      developed and selected on the entire SUSTAIN dataset.
    - **Independent revalidation strictly required:** In general, wear-time
      datasets and algorithm performance can depend heavily on how exactly the
      sensor is attached, as well as sensor hardware, target population, sleep
      and sedentary behavior, and non-wear movement artifacts. Independent
      revalidation on a custom dataset matching your use case is therefore
      strictly required before relying on any detector.

.. note::
    Properly annotated wear-time datasets are rare. To strengthen these
    wear-time algorithms, we would highly appreciate it if anyone with existing
    annotated wear-time datasets contacts us so that we can perform proper
    independent dataset evaluations.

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
    trial.suggest_float("algo__gyr_ml_centroid_thresh_hz", 10.0, 25.0)
    trial.suggest_float("algo__gyr_is_centroid_thresh_hz", 10.0, 25.0)
    trial.suggest_float("algo__acc_pa_std_thresh_ms2", 0.05, 0.50)
    trial.suggest_float("algo__macro_nonwear_thresh", 0.20, 0.70)


def _untrained_sustain_cnn(preset_name: str) -> WtdMegaritisCNN:
    # Reuse the architecture and tuned dropout_rate from the packaged model
    # without carrying fitted weights into outer LOSO training folds.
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
)
# WtdMegaritisSignal__default evaluates the shipped default parameters, which
# were originally optimized on the SUSTAIN wear-time dataset (double-dipping /
# overhyping). WtdMegaritisSignal__threshold_optimized and
# WtdMegaritisXGBoost__optimized_and_retrained tune parameters per outer fold,
# but their feature sets were originally developed/selected on the full SUSTAIN
# cohort. WtdMegaritisCNN__retrained and WtdMegaritisCNNLSTM__retrained
# intentionally skip nested hyperparameter tuning and reuse the full-SUSTAIN
# hyperparameters from train.py (hyperparameter train-test leak / overhyping).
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
                memory=Memory(cache_dir, compress=3, verbose=0),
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
# ---------------------------------------------------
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
# ---------------------------------------------------------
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
