"""
.. _pipeline_val_misorientation_gen:

Full-pipeline validation under simulated mounting errors (GsdIonescu + reorientation)
=====================================================================================

.. note::
    This is the code to create the results. To inspect the resulting plots and
    tables, see
    :ref:`Full-pipeline performance under simulated mounting errors (GsdIonescu + reorientation) <pipeline_val_misorientation_results>`.

This script runs the Mobilise-D full pipeline on the free-living TVS dataset
while simulating each supported rough lower-back sensor mounting orientation.
The underlying TVS dataset is loaded normally and then wrapped with
``MisorientedDataset``. This keeps the original data-loading cache reusable and
applies the simulated full-recording rotation only when a datapoint is accessed.

The comparison contains two variants:

* the default :class:`~mobgap.pipeline.MobilisedPipelineUniversal` without
  reorientation and with the usual cohort-specific GSD choices,
* a full-mode reorientation variant where both cohort-specific sub-pipelines
  use :class:`~mobgap.gait_sequences.GsdIonescu` and
  :class:`~mobgap.re_orientation.ReorientationMethodDM` once per gait sequence group.

The default regular-walking GSD, :class:`~mobgap.gait_sequences.GsdIluz`, is
therefore present in the default pipeline only. It is not evaluated with
reorientation enabled because ``GsdIluz`` requires body-frame input, while
reorientation requires the GSD step to work on the unknown sensor frame
before correction.

Only the free-living condition is evaluated because this is the intended use
case for unknown mounting orientations.

.. warning::
    Before you modify and re-run this script, read through our guide on
    :ref:`revalidation`.
    In case you are planning to update official results, contact one of the
    core maintainers. They can assist with the process.

"""

# %%
# Setting up the pipelines
# ------------------------
# The default pipeline keeps the usual cohort-specific GSDs. The full-mode
# reorientation variant explicitly uses ``GsdIonescu`` in both sub-pipelines
# because ``GsdIluz`` is orientation-dependent and cannot be used when
# reorientation happens after GSD.
#
# We intentionally use ``correction_mode="full"`` here, even though
# ``trust_gravity`` is the default mode of ``ReorientationMethodDM``. This
# validation creates one result for every simulated orientation class per
# recording. That equal-prevalence stress test makes the front-back flip class
# that ``trust_gravity`` intentionally ignores much more common than in a
# low-error study. For the prevalence trade-off where ``trust_gravity`` can
# outperform ``full``, see
# :ref:`Performance of the reorientation algorithm on simulated TVS misorientations <reorientation_val_results>`.
from pathlib import Path

import tpcp
from joblib import Memory
from mobgap import PROJECT_ROOT
from mobgap.data import TVSFreeLivingDataset
from mobgap.gait_sequences import GsdIonescu
from mobgap.pipeline import (
    MobilisedPipelineHealthy,
    MobilisedPipelineImpaired,
    MobilisedPipelineUniversal,
)
from mobgap.pipeline.base import BaseMobilisedPipeline
from mobgap.pipeline.evaluation import pipeline_score
from mobgap.re_orientation import ReorientationMethodDM
from mobgap.re_orientation.evaluation import MisorientedDataset
from mobgap.utils.evaluation import Evaluation, save_evaluation_results
from mobgap.utils.misc import get_env_var

# Disable tpcp runtime safety checks for full revalidation runs (see :ref:`runtime_safety_checks`).
tpcp.set_config(runtime_safety_checks=False)

pipelines = {
    "Official_MobiliseD_Pipeline": MobilisedPipelineUniversal(),
    (
        "Official_MobiliseD_Pipeline__gsd_ionescu_reorientation"
    ): MobilisedPipelineUniversal(
        pipelines=[
            (
                "healthy",
                MobilisedPipelineHealthy(
                    gait_sequence_detection=GsdIonescu(),
                    per_gs_reorientation=ReorientationMethodDM(
                        correction_mode="full"
                    ),
                ),
            ),
            (
                "impaired",
                MobilisedPipelineImpaired(
                    gait_sequence_detection=GsdIonescu(),
                    per_gs_reorientation=ReorientationMethodDM(
                        correction_mode="full"
                    ),
                ),
            ),
        ]
    ),
}

# %%
# Setting up the dataset
# ----------------------
# ``MisorientedDataset`` expands each TVS datapoint by an additional
# ``orientation`` index column. It returns sensor-frame TVS data with the
# simulated mounting error applied, so the full pipeline still receives data in
# the same frame it expects from the underlying TVS dataset.
cache_dir = Path(get_env_var("MOBGAP_CACHE_DIR_PATH", PROJECT_ROOT / ".cache"))

datasets_free_living = MisorientedDataset(
    wrapped_dataset=TVSFreeLivingDataset(
        get_env_var("MOBGAP_TVS_DATASET_PATH"),
        reference_system="INDIP",
        memory=Memory(cache_dir),
        missing_reference_error_type="skip",
    ),
)
datasets_free_living_assumed_body_frame = (
    datasets_free_living.clone().set_params(
        assume_single_sensor_aligned_to_body_frame=True
    )
)

# %%
# Running the evaluation
# ----------------------
# We run the pipeline variants one after another and use datapoint-level
# multiprocessing through ``tpcp.validate``. Results are written after each
# variant finishes so completed results remain available if a later run is
# interrupted.
n_jobs = int(get_env_var("MOBGAP_N_JOBS", 3))
results_base_path = (
    Path(get_env_var("MOBGAP_VALIDATION_DATA_PATH"))
    / "results/full_pipeline_misorientation"
)


def run_evaluation(
    name: str,
    pipeline: BaseMobilisedPipeline,
    ds: MisorientedDataset,
) -> tuple[str, Evaluation[BaseMobilisedPipeline]]:
    scoring = pipeline_score.clone().set_params(n_jobs=n_jobs, verbose=10)
    eval_pipe = Evaluation(
        ds,
        scoring=scoring,
    ).run(pipeline)
    return name, eval_pipe


# %%
# Free-Living
# ~~~~~~~~~~~
for name, pipeline in pipelines.items():
    ds = (
        datasets_free_living_assumed_body_frame
        if name == "Official_MobiliseD_Pipeline"
        else datasets_free_living
    )
    _, result = run_evaluation(name, pipeline, ds)
    save_evaluation_results(
        name,
        result,
        condition="free_living",
        base_path=results_base_path,
        raw_results=["matched_errors"],
    )
