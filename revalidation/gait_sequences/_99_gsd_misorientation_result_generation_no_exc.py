"""
.. _gsd_misorientation_val_gen:

Revalidation of gait sequence detection under simulated mounting errors
=======================================================================

.. note:: This is the code to create the results! If you are interested in
    viewing the results, please check the
    :ref:`results report <gsd_misorientation_val_results>`.

This script reproduces gait sequence detection validation results on the
free-living TVS dataset while simulating every supported rough lower-back sensor
mounting orientation.

The TVS dataset does not provide recordings with known sensor mounting errors.
We therefore load each recording normally, convert the lower-back IMU signal to
body frame, apply the same rough rotations that are used in the reorientation
validation, and expose the rotated signals with body-frame column names to
simulate an undetected mounting error.

The standard GSD validation script remains unchanged. This page writes its
results to a separate ``gsd_misorientation`` result folder.

.. warning::
    Before you modify and re-run this script, read through our guide on
    :ref:`revalidation`.
    In case you are planning to update official results, contact one of the
    core maintainers. They can assist with the process.

"""

# %%
# Setting up the algorithms
# -------------------------
# We only include executable Python algorithms here. The original MATLAB
# comparison algorithms used by the standard GSD validation are precomputed for
# the original TVS recordings and can therefore not be rerun on simulated
# mounting orientations.
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import tpcp
from joblib import Memory
from mobgap import PROJECT_ROOT
from mobgap.data import TVSFreeLivingDataset
from mobgap.gait_sequences import GsdIluz, GsdIluzAdaptiveGravity, GsdIonescu
from mobgap.gait_sequences.evaluation import gsd_score
from mobgap.gait_sequences.pipeline import GsdEmulationPipeline
from mobgap.re_orientation.evaluation import MisorientedDataset
from mobgap.utils.evaluation import Evaluation, save_evaluation_results
from mobgap.utils.misc import get_env_var
from tpcp.parallel import Parallel

from revalidation._utils import create_evaluation_tasks

# Disable tpcp runtime safety checks for full revalidation runs (see :ref:`runtime_safety_checks`).
tpcp.set_config(runtime_safety_checks=False)

pipelines = {
    "GsdIluz": GsdEmulationPipeline(GsdIluz()),
    "GsdIluzAdaptiveGravity_mean": GsdEmulationPipeline(
        GsdIluzAdaptiveGravity(
            expected_pa_axis="pa", pa_peak_aggregation="mean"
        ),
    ),
    "GsdIluzAdaptiveGravity_max": GsdEmulationPipeline(
        GsdIluzAdaptiveGravity(
            expected_pa_axis="pa", pa_peak_aggregation="max"
        ),
    ),
    "GsdIluz_orig_peak": GsdEmulationPipeline(
        GsdIluz(**GsdIluz.PredefinedParameters.original),
    ),
    "GsdIonescu": GsdEmulationPipeline(GsdIonescu()),
    # We don't run the adaptive algorithm here, as it is very slow and not used
    # as any of the default algorithms anyway.
    # "GsdAdaptiveIonescu": GsdEmulationPipeline(
    #     GsdAdaptiveIonescu(),
    # ),
}

# %%
# Setting up the dataset
# ----------------------
# ``MisorientedDataset`` expands each TVS datapoint by an additional
# ``orientation`` index column and applies the simulated mounting rotation.
# Passing ``assume_single_sensor_aligned_to_body_frame=True`` exposes the rotated
# data with body-frame column names so body-frame GSD algorithms can be
# stress-tested under unrecognized mounting errors.
cache_dir = Path(get_env_var("MOBGAP_CACHE_DIR_PATH", PROJECT_ROOT / ".cache"))

datasets_free_living = MisorientedDataset(
    wrapped_dataset=TVSFreeLivingDataset(
        get_env_var("MOBGAP_TVS_DATASET_PATH"),
        reference_system="INDIP",
        memory=Memory(cache_dir),
        missing_reference_error_type="skip",
    ),
    assume_single_sensor_aligned_to_body_frame=True,
)
# %%
# Running the evaluation
# ----------------------
# Each algorithm is evaluated on the orientation-expanded dataset. The
# per-recording/per-trial ``single_results.csv`` files are the primary output of
# this validation because their index includes the simulated orientation.
n_jobs = int(get_env_var("MOBGAP_N_JOBS", 3))
results_base_path = (
    Path(get_env_var("MOBGAP_VALIDATION_DATA_PATH"))
    / "results/gsd_misorientation"
)


def run_evaluation(
    name: str,
    pipeline: GsdEmulationPipeline,
    ds: MisorientedDataset,
) -> tuple[str, Evaluation[GsdEmulationPipeline]]:
    eval_pipe = Evaluation(ds, scoring=gsd_score).run(pipeline)
    return name, eval_pipe


def eval_debug_plot(
    results: dict[str, Evaluation[GsdEmulationPipeline]],
) -> None:
    results_df = (
        pd.concat({k: v.get_single_results_as_df() for k, v in results.items()})
        .reset_index()
        .rename(columns={"level_0": "algo_name"})
    )

    fig, ax = plt.subplots(figsize=(14, 6), constrained_layout=True)
    sns.boxplot(
        data=results_df,
        x="algo_name",
        y="f1_score",
        hue="orientation",
        showmeans=True,
        ax=ax,
    )
    ax.set_xlabel("Algorithm")
    ax.set_ylabel("F1 score")
    ax.tick_params(axis="x", rotation=20)
    plt.show()


# %%
# Free-Living
# ~~~~~~~~~~~
with Parallel(n_jobs=n_jobs) as parallel:
    results_free_living: dict[str, Evaluation[GsdEmulationPipeline]] = dict(
        parallel(
            create_evaluation_tasks(
                run_evaluation,
                pipelines,
                datasets_free_living,
                condition="free_living_misoriented",
            )
        )
    )

# %%
# We create a quick plot for debugging.
eval_debug_plot(results_free_living)

# %%
# Then we save the results to disk.
for k, v in results_free_living.items():
    save_evaluation_results(
        k,
        v,
        condition="free_living",
        base_path=results_base_path,
        raw_results=["detected"],
    )
