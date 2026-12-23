"""
.. _wtd_misorientation_val_gen_no_exc:

Wear-time orientation-dependency check under simulated mounting flips
=====================================================================

Generate the in-sample orientation-dependency results for all five packaged
wear-time detectors across eight simulated lower-back mounting flips.

.. note::
    This is the code to create the results. To inspect the resulting plots and
    tables, see
    :ref:`Wear-time detector orientation dependency under simulated mounting flips <wtd_misorientation_val_results_no_exc>`.

.. warning::
    **In-sample orientation stress test only — do NOT interpret these numbers
    as benchmark or generalization performance.**

    This script runs the **packaged pretrained wear-time models** directly on a
    small four-day sample of SUSTAIN human recordings that **were used during
    model training**. Absolute accuracy, F1, specificity, and wear-time errors
    here are strictly in-sample and optimistic by design.

    The sole purpose of this validation is to demonstrate the **orientation
    dependency (performance variance across simulated mounting flips)** of all
    existing wear-time detectors and model families. For participant-LOSO
    revalidation estimates, see
    :ref:`Performance of the wear-time detection algorithms on the SUSTAIN dataset <wtd_val_results_no_exc>`.

This script selects four representative SUSTAIN human days (from four distinct
participants, each containing both wear and non-wear intervals) and wraps them
in ``MisorientedDataset`` using the exact
same eight rough lower-back mounting rotations
(``REORIENTATION_ROTATIONS``) used in the
GSD and full-pipeline misorientation validations.

Results are written to a separate ``weartime_misorientation`` result folder.

.. warning::
    Read :ref:`revalidation` before changing this script. These results are
    unpublished; keep the ``_no_exc`` suffix until they are intended for the
    public validation-result release.

"""

# %%
# Configure all packaged wear-time detectors
# ------------------------------------------
from pathlib import Path

import pandas as pd
import tpcp
from joblib import Memory
from mobgap import PROJECT_ROOT
from mobgap.data import SustainWearTimeDataset
from mobgap.re_orientation.evaluation import MisorientedDataset
from mobgap.utils.evaluation import Evaluation, save_evaluation_results
from mobgap.utils.misc import get_env_var
from mobgap.weartime import WtdMegaritisSignal
from mobgap.weartime.cnn import WtdMegaritisCNN
from mobgap.weartime.evaluation import wtd_score
from mobgap.weartime.pipeline import WtdEmulationPipeline
from mobgap.weartime.xgboost import WtdMegaritisXGBoost

# Disable tpcp runtime safety checks for revalidation runs (see :ref:`runtime_safety_checks`).
tpcp.set_config(runtime_safety_checks=False)

cache_dir = Path(
    get_env_var("MOBGAP_CACHE_DIR_PATH", PROJECT_ROOT / ".cache")
).expanduser()
results_base_path = (
    Path(get_env_var("MOBGAP_VALIDATION_DATA_PATH"))
    / "results/weartime_misorientation"
)
condition_name = "sustain_weartime"
n_jobs = int(get_env_var("MOBGAP_N_JOBS", 1))
N_SAMPLE_PARTICIPANTS = 4
MIN_CLASS_DURATION_S = 30 * 60

pipelines = {
    "WtdMegaritisSignal__default": (
        WtdEmulationPipeline(WtdMegaritisSignal()),
        n_jobs,
    ),
    "WtdMegaritisXGBoost__sustain_weartime": (
        WtdEmulationPipeline(
            WtdMegaritisXGBoost(
                **WtdMegaritisXGBoost.PredefinedParameters.sustain_weartime_oriented
            )
        ),
        n_jobs,
    ),
    "WtdMegaritisXGBoost__sustain_weartime_orientation_invariant": (
        WtdEmulationPipeline(
            WtdMegaritisXGBoost(
                **WtdMegaritisXGBoost.PredefinedParameters.sustain_weartime
            )
        ),
        n_jobs,
    ),
    "WtdMegaritisCNN__sustain_weartime": (
        WtdEmulationPipeline(
            WtdMegaritisCNN(
                **WtdMegaritisCNN.PredefinedParameters.sustain_weartime_cnn
            )
        ),
        1,
    ),
    "WtdMegaritisCNNLSTM__sustain_weartime": (
        WtdEmulationPipeline(
            WtdMegaritisCNN(
                **WtdMegaritisCNN.PredefinedParameters.sustain_weartime_cnn_lstm
            )
        ),
        1,
    ),
}


# %%
# Select four representative human days and expand across eight flips
# -------------------------------------------------------------------
# We pick the first human day from four distinct participants that contains at
# least 30 minutes of labeled wear, at least 30 minutes of known non-wear, and
# no uncertain reference regions. Ensuring both classes are present on every
# sampled day prevents trivial all-wear or all-nonwear predictions from masking
# orientation sensitivity.
def _select_sample_human_days(
    dataset: SustainWearTimeDataset,
    *,
    n_participants: int = N_SAMPLE_PARTICIPANTS,
    min_class_duration_s: float = MIN_CLASS_DURATION_S,
) -> SustainWearTimeDataset:
    human = dataset.get_subset(recording_type="human_movement")
    ordered_index = human.index.sort_values(
        ["participant_id", "recording_day", "recording"]
    ).reset_index(drop=True)
    selected_rows: list[pd.Series] = []
    seen_participants: set[str] = set()

    for _, row in ordered_index.iterrows():
        participant_id = str(row["participant_id"])
        if participant_id in seen_participants:
            continue
        day = human.get_subset(index=pd.DataFrame([row]))
        ref = day.reference_weartime_
        if (ref["label"] == "uncertain").any():
            continue
        wear_s = float(ref.loc[ref["label"] == "wear", "duration_s"].sum())
        nonwear_s = float(day.reference_nonwear_["duration_s"].sum())
        if wear_s >= min_class_duration_s and nonwear_s >= min_class_duration_s:
            selected_rows.append(row)
            seen_participants.add(participant_id)
            if len(selected_rows) == n_participants:
                break

    if len(selected_rows) < n_participants:
        raise ValueError(
            f"Found only {len(selected_rows)} human days with both wear and "
            f"non-wear (>= {min_class_duration_s} s); expected "
            f"{n_participants}."
        )
    return human.get_subset(
        index=pd.DataFrame(selected_rows).reset_index(drop=True)
    )


base_dataset = SustainWearTimeDataset(
    Path(get_env_var("MOBGAP_SUSTAIN_WEARTIME_DATASET_PATH")).expanduser(),
    tz="Europe/London",
    additional_sensors_enabled=(),
    memory=Memory(cache_dir),
)
sample_human_days = _select_sample_human_days(base_dataset)
# Stress-test detectors under unrecognized mounting errors by relabeling rotated
# data as body frame; orientation-invariant detectors accept both frames.
misoriented_dataset = MisorientedDataset(
    wrapped_dataset=sample_human_days,
    assume_single_sensor_aligned_to_body_frame=True,
)

# %%
# Evaluate every detector across all eight orientations and save results
# ----------------------------------------------------------------------
for name, (pipeline, scorer_n_jobs) in pipelines.items():
    scoring = wtd_score.clone().set_params(n_jobs=scorer_n_jobs)
    result = Evaluation(misoriented_dataset, scoring=scoring).run(pipeline)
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
