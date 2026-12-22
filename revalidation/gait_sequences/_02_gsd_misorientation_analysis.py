"""
.. _gsd_misorientation_val_results:

GSD performance under simulated mounting errors
===============================================

Mounting a lower-back sensor sideways or upside down changes how the sensor
axes line up with the body. We'll compare how well each gait sequence detector
handles eight simulated orientations on the same free-living recordings.
We use the results from the
:ref:`simulated mounting error validation <gsd_misorientation_val_gen>`.

The plot shows the per-recording F1 score for each algorithm and orientation,
and the table reports the total number of detected gait sequences. Each
simulated orientation converts the TVS recording to body frame and applies one
of the rough mounting rotations used by the reorientation validation.

.. note::
    The standard GSD validation remains the reference for performance under the
    default Mobilise-D mounting assumption. This page isolates orientation
    robustness and therefore only compares Python algorithms that can be rerun
    on the simulated recordings.

"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from mobgap.data.validation_results import ValidationResultLoader
from mobgap.plotting import move_legend_outside
from mobgap.re_orientation.pipeline import REORIENTATION_LABELS
from mobgap.utils.misc import get_env_var

# %%
# Algorithms
# ----------
# :class:`~mobgap.gait_sequences.GsdIluzAdaptiveGravity` estimates the vertical
# direction from the accelerometer and gyroscope. All eight rotations preserve
# the posterior-anterior (PA) axis up to a sign change. We compare the mean and
# maximum of the positive and negative PA peak counts, as in the standard GSD
# validation. Reversing the PA axis leaves both peak-count measures unchanged.
algorithms = {
    "GsdIonescu": ("GsdIonescu", "MobGap"),
    "GsdIluz": ("GsdIluz", "MobGap"),
    "GsdIluzAdaptiveGravity_mean": (
        "GsdIluzAdaptiveGravity",
        "MobGap (PA peaks mean)",
    ),
    "GsdIluzAdaptiveGravity_max": (
        "GsdIluzAdaptiveGravity",
        "MobGap (PA peaks max)",
    ),
    "GsdIluz_orig_peak": ("GsdIluz", "MobGap (original peak)"),
}

# %%
# Loading Results
# ---------------
# The result files add ``orientation`` to the usual TVS index. The standard
# validation loader keeps unknown CSV columns as data columns, so we can still
# use it for local and remote loading.
local_data_path = (
    Path(get_env_var("MOBGAP_VALIDATION_DATA_PATH")) / "results"
    if int(get_env_var("MOBGAP_VALIDATION_USE_LOCAL_DATA", 0))
    else None
)
__RESULT_VERSION = "gsd-adaptive-gravity-misorientation"
loader = ValidationResultLoader(
    "gsd_misorientation",
    result_path=local_data_path,
    version=__RESULT_VERSION,
)

orientation_order = list(REORIENTATION_LABELS)
algorithm_order = [
    f"{algo} ({version})" for algo, version in algorithms.values()
]


def load_free_living_results() -> pd.DataFrame:
    results = []
    for folder_name, (algo, version) in algorithms.items():
        result = (
            loader.load_single_results(folder_name, "free_living")
            .reset_index()
            .assign(
                algo=algo,
                version=version,
                algo_with_version=f"{algo} ({version})",
            )
        )
        results.append(result)
    return pd.concat(results, ignore_index=True)


free_living_results = load_free_living_results()

# %%
# Plot Helpers
# ------------
sns.set_context("talk")


def plot_f1_by_orientation(data: pd.DataFrame, *, title: str) -> None:
    fig, ax = plt.subplots(figsize=(18, 7), constrained_layout=True)
    sns.boxplot(
        data=data,
        x="algo_with_version",
        y="f1_score",
        hue="orientation",
        order=algorithm_order,
        hue_order=orientation_order,
        showmeans=True,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Algorithm")
    ax.set_ylabel("F1 score")
    ax.set_ylim(-0.02, 1.02)
    ax.tick_params(axis="x", rotation=20)
    ax.grid(True, axis="y", alpha=0.3)
    move_legend_outside(fig, ax, ncol=4)
    plt.show()


def detected_gs_count_table(data: pd.DataFrame) -> pd.DataFrame:
    return (
        data.pivot_table(
            index="algo_with_version",
            columns="orientation",
            values="detected_num_gs",
            aggfunc="sum",
            sort=False,
        )
        .reindex(index=algorithm_order, columns=orientation_order)
        .rename_axis(index="Algorithm", columns="Orientation")
        .astype("Int64")
    )


# %%
# Free-Living Comparison
# ----------------------
# Every datapoint below is one free-living recording under one simulated
# orientation.
plot_f1_by_orientation(
    free_living_results,
    title="Free-living GSD F1 score by simulated orientation",
)

# %%
# Detected GS Counts
# ------------------
detected_gs_count_table(free_living_results)

# %%
# Conclusion
# ----------
# ``GsdIonescu`` uses the accelerometer norm and produces identical F1 scores
# and detected-sequence counts across all eight orientations.
#
# For both ``GsdIluzAdaptiveGravity`` settings, rotating the sensor around the
# PA axis leaves F1 scores and sequence counts unchanged. Flipping the PA axis
# causes small differences in some recordings. These simulations do not test
# mountings where the selected axis no longer aligns with the body's PA axis.
#
# ``GsdIluz`` depends directly on the expected vertical axis: whenever gravity
# lies on another axis, F1 collapses and almost no gait sequences are detected.
# Flipping the sensor front-to-back (``pa_flipped__rot_pa_0``) causes only a
# small drop in ``GsdIluz`` performance, but ``GsdIluz`` should still not be
# used when sensor orientation can deviate from the default Mobilise-D mounting.

# sphinx_gallery_multi_image = "single"
