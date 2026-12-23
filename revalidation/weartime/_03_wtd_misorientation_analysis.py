"""
.. _wtd_misorientation_val_results_no_exc:

Wear-time detector orientation dependency under simulated mounting flips
========================================================================

Compare how all five packaged wear-time detectors respond to eight simulated
lower-back mounting flips on four SUSTAIN human days.

.. warning::
    **Do NOT use the numbers on this page as benchmark or deployment
    performance estimates.**

    Every detector evaluated here uses its **packaged pretrained model** (or
    shipped defaults) and is run directly on a small four-day sample of
    **SUSTAIN human recordings that were used during model training**. Because
    these recordings are in-sample, the absolute accuracy, F1, specificity, and
    wear-time error values are optimistic by design.

    This validation page exists solely to **demonstrate the orientation
    dependency (performance variance across simulated lower-back mounting
    flips)** of all existing wear-time detectors and model families. For
    participant-LOSO performance estimates, see
    :ref:`Performance of the wear-time detection algorithms on the SUSTAIN dataset <wtd_val_results_no_exc>`.

We compare all five packaged wear-time detectors on the same four SUSTAIN human
days rotated into all eight rough lower-back mounting orientations from
``REORIENTATION_ROTATIONS`` (the exact same
flips used in the :ref:`GSD <gsd_misorientation_val_results>` and
:ref:`full-pipeline <pipeline_val_misorientation_results>` misorientation
evaluations):

- ``WtdMegaritisSignal`` (default)
- ``WtdMegaritisXGBoost`` (oriented, 79-feature reduced set)
- ``WtdMegaritisXGBoost`` (orientation-invariant, 74 SO(3)-invariant features)
- ``WtdMegaritisCNN`` (packaged SUSTAIN CNN)
- ``WtdMegaritisCNNLSTM`` (packaged SUSTAIN CNN-LSTM)

.. note::
    See
    :ref:`Wear-time orientation-dependency check under simulated mounting flips <wtd_misorientation_val_gen_no_exc>`
    for how these results are generated.

"""

# %%
# Compared algorithms
# -------------------
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from mobgap.data.validation_results import ValidationResultLoader
from mobgap.plotting import move_legend_outside
from mobgap.re_orientation.pipeline import REORIENTATION_LABELS
from mobgap.utils.misc import get_env_var

algorithms = {
    "WtdMegaritisSignal__default": "WtdMegaritisSignal (default)",
    "WtdMegaritisXGBoost__sustain_weartime": "WtdMegaritisXGBoost (oriented)",
    "WtdMegaritisXGBoost__sustain_weartime_orientation_invariant": (
        "WtdMegaritisXGBoost (orientation-invariant)"
    ),
    "WtdMegaritisCNN__sustain_weartime": "WtdMegaritisCNN (packaged)",
    "WtdMegaritisCNNLSTM__sustain_weartime": "WtdMegaritisCNNLSTM (packaged)",
}
algorithm_order = list(algorithms.values())
orientation_order = list(REORIENTATION_LABELS)

# %%
# Loading results
# ---------------
# The result files add ``orientation`` to the SUSTAIN index. Set
# ``MOBGAP_VALIDATION_USE_LOCAL_DATA=1`` and ``MOBGAP_VALIDATION_DATA_PATH``
# to load from a local ``mobgap_validation`` checkout.
local_data_path = (
    Path(get_env_var("MOBGAP_VALIDATION_DATA_PATH")) / "results"
    if int(get_env_var("MOBGAP_VALIDATION_USE_LOCAL_DATA", 0))
    else None
)
__RESULT_VERSION = "main"
loader = ValidationResultLoader(
    "weartime_misorientation",
    result_path=local_data_path,
    version=__RESULT_VERSION,
)
condition_name = "sustain_weartime"

results = pd.concat(
    {
        label: loader.load_single_results(folder_name, condition_name)
        .reset_index()
        .assign(algorithm=label)
        for folder_name, label in algorithms.items()
    },
    ignore_index=True,
)
results["abs_weartime_error_min"] = results["weartime_error_min"].abs()
results["orientation"] = pd.Categorical(
    results["orientation"], categories=orientation_order, ordered=True
)
results["algorithm"] = pd.Categorical(
    results["algorithm"], categories=algorithm_order, ordered=True
)

# %%
# Orientation-variance summary
# ----------------------------
# For each algorithm and simulated orientation, we pool sample counts across
# the four sampled days and then summarize spread across the eight orientations
# (min, max, range, std, and maximum absolute deviation from ``identity``).
# An orientation-invariant detector has zero range, zero standard deviation,
# and zero deviation from ``identity`` across every metric.
pooled_by_orientation = (
    results.groupby(["algorithm", "orientation"], observed=False)
    .agg(
        tp_samples=("tp_samples", "sum"),
        fp_samples=("fp_samples", "sum"),
        fn_samples=("fn_samples", "sum"),
        tn_samples=("tn_samples", "sum"),
        mean_abs_weartime_error_min=("abs_weartime_error_min", "mean"),
        mean_detected_weartime_min=("detected_weartime_min", "mean"),
    )
    .reset_index()
)
total_samples = (
    pooled_by_orientation["tp_samples"]
    + pooled_by_orientation["fp_samples"]
    + pooled_by_orientation["fn_samples"]
    + pooled_by_orientation["tn_samples"]
)
pooled_by_orientation["accuracy"] = (
    pooled_by_orientation["tp_samples"] + pooled_by_orientation["tn_samples"]
) / total_samples
pooled_by_orientation["recall"] = pooled_by_orientation["tp_samples"] / (
    pooled_by_orientation["tp_samples"] + pooled_by_orientation["fn_samples"]
)
pooled_by_orientation["specificity"] = pooled_by_orientation["tn_samples"] / (
    pooled_by_orientation["tn_samples"] + pooled_by_orientation["fp_samples"]
)
pooled_by_orientation["f1_score"] = (
    2.0
    * pooled_by_orientation["tp_samples"]
    / (
        2.0 * pooled_by_orientation["tp_samples"]
        + pooled_by_orientation["fp_samples"]
        + pooled_by_orientation["fn_samples"]
    )
)


def _orientation_variance_table(metric: str) -> pd.DataFrame:
    rows = []
    for algo in algorithm_order:
        sub = pooled_by_orientation.loc[
            pooled_by_orientation["algorithm"] == algo
        ].set_index("orientation")[metric]
        ident = float(sub.loc["identity"])
        rows.append(
            {
                "Algorithm": algo,
                "Identity": ident,
                "Min": float(sub.min()),
                "Max": float(sub.max()),
                "Range (max - min)": float(sub.max() - sub.min()),
                "Std across flips": float(sub.std(ddof=0)),
                "Max |delta vs. identity|": float(np.max(np.abs(sub - ident))),
            }
        )
    return pd.DataFrame(rows).set_index("Algorithm")


# %%
# Variance in pooled accuracy across the eight flips
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
_orientation_variance_table("accuracy").style.format("{:.4f}")

# %%
# Variance in pooled F1 score across the eight flips
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
_orientation_variance_table("f1_score").style.format("{:.4f}")

# %%
# Variance in pooled specificity across the eight flips
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
_orientation_variance_table("specificity").style.format("{:.4f}")

# %%
# Variance in mean absolute daily wear-time error [min] across the eight flips
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
_orientation_variance_table("mean_abs_weartime_error_min").style.format(
    "{:.2f}"
)

# %%
# Classification performance by simulated orientation
# ---------------------------------------------------
# Each boxplot summarizes the sampled days in one simulated mounting orientation
# (with green triangles marking the mean). Vertical spread across colors within
# an algorithm shows sensitivity to how the sensor is flipped or rotated.
sns.set_context("talk")

fig, axes = plt.subplots(
    3, 1, figsize=(16, 15), sharex=True, constrained_layout=True
)
for ax, col, ylabel, title in (
    (
        axes[0],
        "accuracy",
        "Accuracy",
        "Daily accuracy across eight simulated mounting orientations (in-sample)",
    ),
    (
        axes[1],
        "f1_score",
        "F1 score",
        "Daily F1 score across eight simulated mounting orientations (in-sample)",
    ),
    (
        axes[2],
        "specificity",
        "Specificity",
        "Daily specificity across eight simulated mounting orientations (in-sample)",
    ),
):
    sns.boxplot(
        data=results,
        x="algorithm",
        y=col,
        hue="orientation",
        order=algorithm_order,
        hue_order=orientation_order,
        showmeans=True,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel(ylabel)
    y_min = max(-0.02, float(np.floor(results[col].min() * 20) / 20) - 0.02)
    ax.set_ylim(y_min, 1.015)
    ax.grid(True, axis="y", alpha=0.3)

axes[-1].set_xlabel("Algorithm")
axes[-1].tick_params(axis="x", rotation=18)
move_legend_outside(fig, axes[0], ncol=4)
plt.show()

# %%
# Daily wear-time error by simulated orientation
# ----------------------------------------------
fig_err, ax_err = plt.subplots(figsize=(16, 7.5), constrained_layout=True)
sns.boxplot(
    data=results,
    x="algorithm",
    y="abs_weartime_error_min",
    hue="orientation",
    order=algorithm_order,
    hue_order=orientation_order,
    showmeans=True,
    ax=ax_err,
)
ax_err.set_title(
    "Absolute daily wear-time error across eight simulated orientations (in-sample)"
)
ax_err.set_xlabel("Algorithm")
ax_err.set_ylabel("Absolute wear-time\nerror [min]")
ax_err.tick_params(axis="x", rotation=18)
ax_err.grid(True, axis="y", alpha=0.3)
move_legend_outside(fig_err, ax_err, ncol=4)
plt.show()


# %%
# Per-orientation pivot tables
# ----------------------------
def _orientation_pivot(metric: str) -> pd.DataFrame:
    return (
        pooled_by_orientation.pivot(
            index="algorithm", columns="orientation", values=metric
        )
        .reindex(index=algorithm_order, columns=orientation_order)
        .rename_axis(index="Algorithm", columns="Orientation")
    )


# %%
# Pooled accuracy by orientation
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
_orientation_pivot("accuracy").style.format("{:.4f}")

# %%
# Pooled F1 score by orientation
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
_orientation_pivot("f1_score").style.format("{:.4f}")

# %%
# Mean detected wear time [min] by orientation
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
_orientation_pivot("mean_detected_weartime_min").style.format("{:.1f}")

# sphinx_gallery_multi_image = "single"
