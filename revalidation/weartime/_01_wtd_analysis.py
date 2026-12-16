"""
.. _wtd_val_results_no_exc:

Performance of the wear-time detection algorithms on the SUSTAIN dataset
========================================================================

This script analyses the unpublished participant-LOSO results on the SUSTAIN
human recordings together with a fixed held-out half of the simulated non-wear
recordings (keeping only days with at least eight hours of data).

We compare six detector setups:

- ``WtdMegaritisSignal`` (default) runs the shipped defaults without any
  per-fold tuning.
- ``WtdMegaritisSignal`` (threshold-optimized) retunes its decision thresholds
  inside each outer training fold using ``OptunaSearch``.
- ``WtdMegaritisXGBoost`` (optimized and retrained) tunes its hyperparameters
  and fits its trees inside each outer training fold using the 79 oriented
  features.
- ``WtdMegaritisXGBoost`` (orientation-invariant, optimized and retrained) tunes
  its hyperparameters and fits its trees inside each outer training fold using
  the 74 SO(3)-invariant features.
- ``WtdMegaritisCNN`` and ``WtdMegaritisCNNLSTM`` (retrained) train fresh
  weights on each outer training fold, but keep the fixed hyperparameters
  selected on the full SUSTAIN dataset in
  ``scripts/retrain_weartime_models/train.py``.

.. warning::
    Do not use these numbers as final benchmark or deployment performance
    estimates. Because the detectors were developed on the same SUSTAIN cohort
    evaluated here, every setup suffers from some form of
    development-evaluation data leak (overhyping, double-dipping, or leaks
    across a multistep pipeline):

    - ``WtdMegaritisCNN`` and ``WtdMegaritisCNNLSTM`` suffer from a
      hyperparameter train-test leak (overhyping). Running a full nested
      hyperparameter search inside LOSO is not computationally feasible here,
      so each fold only retrains the network weights from scratch while reusing
      the hyperparameters already tuned on the full SUSTAIN dataset. That is
      not how a clean, unbiased evaluation should be done; it is a pragmatic
      compromise to get rough ballpark numbers given our compute and data
      limits. During training, performance was surprisingly insensitive to
      these hyperparameters, so even pessimistically we still expect unbiased
      accuracy on this dataset to land somewhere around 90%.
    - ``WtdMegaritisSignal`` (default) is a direct case of double-dipping
      (overhyping): its shipped defaults, along with its three features and
      heuristic design, were originally optimized on SUSTAIN.
    - ``WtdMegaritisSignal`` (threshold-optimized) and both
      ``WtdMegaritisXGBoost`` setups still have a multistep-pipeline
      (feature-selection) leak. Even though Signal's thresholds and XGBoost's
      hyperparameters and trees are tuned inside each outer fold, the underlying
      feature sets (Signal's three features and heuristic rules, XGBoost's fixed
      79-feature SHAP list, and the 74-feature rotation-invariant subset) were
      developed and selected on the full SUSTAIN cohort.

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

Classification summaries compare equal weights for days, participants and folds.
Within each participant, rates use either pooled labeled-sample confusion counts
or the mean of daily rates. Duration summaries give each non-missing daily error
equal weight. All means include symmetric 95% Student's t confidence intervals
using their averaging units. Intervals require at least two non-missing units
and are not clipped. The day-based intervals treat days as independent and do
not account for repeated days within a participant. Day counts and medians
remain point estimates.

.. note::
    See :ref:`Revalidation of the wear-time detection algorithms <wtd_val_gen_no_exc>`
    for how these results are generated. Only current result files containing
    both human and simulated non-wear populations are supported.

"""

# %%
# Compared algorithms
# -------------------
# Map the result folder names from the generation script to display labels.
algorithms = {
    "WtdMegaritisSignal__default": ("WtdMegaritisSignal", "default"),
    "WtdMegaritisSignal__threshold_optimized": (
        "WtdMegaritisSignal",
        "threshold-optimized",
    ),
    "WtdMegaritisXGBoost__optimized_and_retrained": (
        "WtdMegaritisXGBoost",
        "optimized and retrained",
    ),
    "WtdMegaritisXGBoost__orientation_invariant_optimized_and_retrained": (
        "WtdMegaritisXGBoost",
        "orientation-invariant, optimized and retrained",
    ),
    "WtdMegaritisCNN__retrained": ("WtdMegaritisCNN", "retrained"),
    "WtdMegaritisCNNLSTM__retrained": ("WtdMegaritisCNNLSTM", "retrained"),
}

# %%
# Loading results
# ---------------
# By default, the results are downloaded from the validation result repository
# and cached locally. To load from a local checkout instead, set
# ``MOBGAP_VALIDATION_USE_LOCAL_DATA=1`` and point
# ``MOBGAP_VALIDATION_DATA_PATH`` to your local ``mobgap_validation`` folder.
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from mobgap.data.validation_results import ValidationResultLoader
from mobgap.pipeline.evaluation import ErrorTransformFuncs as E
from mobgap.utils.df_operations import CustomOperation, apply_transformations
from mobgap.utils.misc import get_env_var
from mobgap.weartime.evaluation import (
    calculate_wtd_classification_summary,
    calculate_wtd_simulated_non_wear_summary,
)
from scipy.stats import t

local_data_path = (
    Path(get_env_var("MOBGAP_VALIDATION_DATA_PATH")) / "results"
    if int(get_env_var("MOBGAP_VALIDATION_USE_LOCAL_DATA", 0))
    else None
)
__RESULT_VERSION = "feat/rotation-invariant-weartime"
loader = ValidationResultLoader(
    "weartime_loso_no_exc_min8h",
    result_path=local_data_path,
    version=__RESULT_VERSION,
)
condition_name = "sustain_weartime"

results = pd.concat(
    {
        display_name: loader.load_single_results(result_name, condition_name)
        for result_name, display_name in algorithms.items()
    },
    names=["algo", "version"],
).reset_index()
human_movement_results = results[
    results["recording_type"] == "human_movement"
].copy()
simulated_non_wear_results = results[
    results["recording_type"] == "simulated_movements"
].copy()

# Use the same error functions as the cadence/stride-length evaluations.
# Relative errors are percentages here; zero reference duration makes them
# undefined.
for prefix in ("", "waking_"):
    reference_col = f"{prefix}reference_weartime_min"
    detected_col = f"{prefix}detected_weartime_min"
    transforms = [
        CustomOperation(
            identifier=None,
            function=partial(
                func,
                reference_col_name=reference_col,
                detected_col_name=detected_col,
                **kwargs,
            ),
            column_name=name,
        )
        for func, name, kwargs in (
            (E.error, f"{prefix}weartime_error_min", {}),
            (E.abs_error, f"abs_{prefix}weartime_error_min", {}),
            (
                E.rel_error,
                f"rel_{prefix}weartime_error_pct",
                {"zero_division_hint": np.nan},
            ),
            (
                E.abs_rel_error,
                f"abs_rel_{prefix}weartime_error_pct",
                {"zero_division_hint": np.nan},
            ),
        )
    ]
    errors = apply_transformations(human_movement_results, transforms)
    for column in errors.filter(like="_pct").columns:
        errors[column] *= 100
    human_movement_results[errors.columns] = errors

human_movement_results["algo_with_version"] = (
    human_movement_results["algo"]
    + " ("
    + human_movement_results["version"]
    + ")"
)

# Compare day, participant and fold weights using the daily confusion counts.
classification_overall = pd.DataFrame(
    {
        group: calculate_wtd_classification_summary(days)
        for group, days in human_movement_results.groupby(["algo", "version"])
    }
).T.rename_axis(index=["algo", "version"])
classification_by_participant = pd.DataFrame(
    {
        group: calculate_wtd_classification_summary(days)
        for group, days in human_movement_results.groupby(
            ["participant_id", "algo", "version"]
        )
    }
).T.rename_axis(index=["participant_id", "algo", "version"])

# %%
# Overview
# --------
# The core classification metrics are calculated from interval overlaps on the
# sample level. The duration metrics are
# reported in minutes. Waking-hours duration metrics use the same waking-hours
# configuration as the algorithm.
human_movement_summary_aggs = {
    "n_days": ("weartime_error_min", "size"),
    "reference_weartime_min_mean": ("reference_weartime_min", "mean"),
    "detected_weartime_min_mean": ("detected_weartime_min", "mean"),
    "weartime_error_min_mean": ("weartime_error_min", "mean"),
    "rel_weartime_error_pct_mean": ("rel_weartime_error_pct", "mean"),
    "abs_rel_weartime_error_pct_mean": ("abs_rel_weartime_error_pct", "mean"),
    "rel_waking_weartime_error_pct_mean": (
        "rel_waking_weartime_error_pct",
        "mean",
    ),
    "abs_rel_waking_weartime_error_pct_mean": (
        "abs_rel_waking_weartime_error_pct",
        "mean",
    ),
    "weartime_error_min_median": ("weartime_error_min", "median"),
    "abs_weartime_error_min_mean": ("abs_weartime_error_min", "mean"),
    "waking_reference_weartime_min_mean": (
        "waking_reference_weartime_min",
        "mean",
    ),
    "waking_detected_weartime_min_mean": (
        "waking_detected_weartime_min",
        "mean",
    ),
    "waking_weartime_error_min_mean": ("waking_weartime_error_min", "mean"),
    "abs_waking_weartime_error_min_mean": (
        "abs_waking_weartime_error_min",
        "mean",
    ),
}

human_movement_summary_overall = (
    human_movement_results.groupby(["algo", "version"])
    .agg(**human_movement_summary_aggs)
    .join(classification_overall)
)

# %%
# Human movement: per participant
# -------------------------------
# For the human-movement recordings we inspect the full set of overlap and
# duration metrics. The dataset is evaluated
# per day. Duration summaries average days; classification summaries compare
# pooled participant counts with average daily rates.
human_movement_summary_by_participant = (
    human_movement_results.groupby(["participant_id", "algo", "version"])
    .agg(**human_movement_summary_aggs)
    .join(classification_by_participant)
)

# Keep displayed fold summaries restricted to human recordings as well.
classification_by_fold = pd.DataFrame(
    {
        group: calculate_wtd_classification_summary(days)
        for group, days in human_movement_results.groupby(
            ["fold", "algo", "version"]
        )
    }
).T.rename_axis(index=["fold", "algo", "version"])
human_movement_summary_by_fold = (
    human_movement_results.groupby(["fold", "algo", "version"])
    .agg(**human_movement_summary_aggs)
    .join(classification_by_fold)
)

# Daily t intervals apply to duration means; counts and medians stay unchanged.
for group_columns, summary in (
    (["algo", "version"], human_movement_summary_overall),
    (["fold", "algo", "version"], human_movement_summary_by_fold),
    (
        ["participant_id", "algo", "version"],
        human_movement_summary_by_participant,
    ),
):
    grouped_days = human_movement_results.groupby(group_columns)
    for name, (column, aggregation) in human_movement_summary_aggs.items():
        if aggregation != "mean":
            continue
        units = grouped_days[column]
        half_width = units.sem() * t.ppf(0.975, units.count() - 1)
        summary[f"{name}__ci95_lower"] = summary[name] - half_width
        summary[f"{name}__ci95_upper"] = summary[name] + half_width

# %%
# Overall summary with confidence intervals
# -----------------------------------------
human_movement_summary_overall

# %%
# Participant summaries with confidence intervals
# -----------------------------------------------
human_movement_summary_by_participant

# %%
# Human movement: per fold
# ------------------------
human_movement_summary_by_fold

# %%
# Human movement plots
# --------------------
# Compare the daily error and F1 distributions across detectors below. Closer
# clustering near 0 minutes in the top two panels and near 1.0 in the F1 panel
# indicates tighter wear-time tracking; in the bottom-right scatter plot, points
# along the dashed identity line (``y = x``) match the reference daily wear
# duration closely.
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

algo_order = [f"{algo} ({ver})" for algo, ver in algorithms.values()]
algo_palette = dict(
    zip(algo_order, sns.color_palette("colorblind", n_colors=len(algo_order)))
)
mean_marker_props = {
    "marker": "D",
    "markerfacecolor": "white",
    "markeredgecolor": "#222222",
    "markeredgewidth": 1.2,
    "markersize": 5.5,
}


def _plot_horizontal_distribution(
    ax: plt.Axes,
    data: pd.DataFrame,
    metric_col: str,
    xlabel: str,
    title: str,
    *,
    show_ylabels: bool = True,
) -> None:
    sns.boxplot(
        data=data,
        y="algo_with_version",
        x=metric_col,
        order=algo_order,
        hue="algo_with_version",
        hue_order=algo_order,
        palette=algo_palette,
        legend=False,
        width=0.55,
        showfliers=False,
        showmeans=True,
        meanprops=mean_marker_props,
        boxprops={"alpha": 0.78},
        ax=ax,
    )
    sns.stripplot(
        data=data,
        y="algo_with_version",
        x=metric_col,
        order=algo_order,
        hue="algo_with_version",
        hue_order=algo_order,
        palette=algo_palette,
        legend=False,
        size=3.5,
        alpha=0.45,
        jitter=0.22,
        edgecolor="white",
        linewidth=0.3,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("")
    if not show_ylabels:
        ax.tick_params(axis="y", labelleft=False)
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    sns.despine(ax=ax)


fig_human, axes = plt.subplots(
    2, 2, figsize=(13.5, 9.0), constrained_layout=True
)

error_ticks = [0, 5, 10, 25, 50, 100, 250]
for ax, col, title, xlabel, show_y in (
    (
        axes[0, 0],
        "abs_weartime_error_min",
        "Absolute overall wear-time error",
        "Absolute wear-time error [min] (symlog scale)",
        True,
    ),
    (
        axes[0, 1],
        "abs_waking_weartime_error_min",
        "Absolute waking-hours wear-time error",
        "Absolute waking wear-time error [min] (symlog scale)",
        False,
    ),
):
    _plot_horizontal_distribution(
        ax, human_movement_results, col, xlabel, title, show_ylabels=show_y
    )
    ax.set_xscale("symlog", linthresh=10, linscale=1.0)
    ax.set_xticks(error_ticks)
    ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.set_xlim(-0.5, 320)

_plot_horizontal_distribution(
    axes[1, 0],
    human_movement_results,
    "f1_score",
    "Daily F1 score",
    "Daily F1 score",
    show_ylabels=True,
)
axes[1, 0].set_xlim(0.75, 1.008)

max_wt = (
    max(
        human_movement_results["reference_weartime_min"].max(),
        human_movement_results["detected_weartime_min"].max(),
    )
    * 1.04
)
axes[1, 1].plot(
    [0, max_wt],
    [0, max_wt],
    linestyle="--",
    color="#666666",
    linewidth=1.1,
    label="Identity (y = x)",
    zorder=1,
)
sns.scatterplot(
    data=human_movement_results,
    x="reference_weartime_min",
    y="detected_weartime_min",
    hue="algo_with_version",
    hue_order=algo_order,
    palette=algo_palette,
    alpha=0.55,
    s=28,
    edgecolor="white",
    linewidth=0.35,
    ax=axes[1, 1],
    zorder=2,
)
axes[1, 1].set_title("Detected vs. reference daily wear-time")
axes[1, 1].set_xlabel("Reference wear-time [min]")
axes[1, 1].set_ylabel("Detected wear-time [min]")
axes[1, 1].set_xlim(0, max_wt)
axes[1, 1].set_ylim(0, max_wt)
axes[1, 1].grid(alpha=0.3, linestyle="--")
axes[1, 1].legend(
    title="", loc="lower right", frameon=True, framealpha=0.9, fontsize=8.5
)
sns.despine(ax=axes[1, 1])

fig_human.suptitle(
    "Human movement performance per day (white diamonds = means, dots = days)",
    fontsize=12.5,
)
fig_human.show()


# %%
# Simulated non-wear: independent source recordings
# -------------------------------------------------
# Pool sample counts within each recording/fold; false wear is the mean minutes
# per evaluated day, without normalization to 24 hours. Average fold models for
# each recording before averaging recordings and calculating the 95% t interval.
# Repeated predictions across folds do not add independent CI observations.
simulated_non_wear_summary_overall = pd.DataFrame(
    {
        group: calculate_wtd_simulated_non_wear_summary(days)
        for group, days in simulated_non_wear_results.groupby(
            ["algo", "version"]
        )
    }
).T.rename_axis(index=["algo", "version"])

recording_fold_groups = simulated_non_wear_results.groupby(
    ["algo", "version", "fold", "recording_id"]
)
recording_fold_counts = recording_fold_groups[
    ["tp_samples", "fp_samples", "fn_samples", "tn_samples"]
].sum()
simulated_non_wear_recording_fold_results = pd.DataFrame(
    {
        "combined__specificity": recording_fold_counts["tn_samples"]
        / (
            recording_fold_counts["tn_samples"]
            + recording_fold_counts["fp_samples"]
        ),
        "combined__accuracy": (
            recording_fold_counts["tp_samples"]
            + recording_fold_counts["tn_samples"]
        )
        / recording_fold_counts.sum(axis=1),
        "day_mean__false_wear_min": recording_fold_groups[
            "detected_weartime_min"
        ].mean(),
    }
)
simulated_non_wear_recording_results = (
    simulated_non_wear_recording_fold_results.groupby(
        level=["algo", "version", "recording_id"]
    ).mean()
)
simulated_non_wear_summary_by_fold = (
    simulated_non_wear_recording_fold_results.groupby(
        level=["algo", "version", "fold"]
    ).mean()
)
# This descriptive SD measures model variation, not independent recording error.
# It is zero for the fixed signal detector's repeated predictions.
simulated_non_wear_model_sd = simulated_non_wear_recording_fold_results.groupby(
    level=["algo", "version", "recording_id"]
).std()

# %%
# Simulated non-wear summary with recording-level confidence intervals
# --------------------------------------------------------------------
simulated_non_wear_summary_overall

# %%
# Simulated non-wear: per recording, averaged across fold models
# --------------------------------------------------------------
simulated_non_wear_recording_results

# %%
# Simulated non-wear plots
# ------------------------
# For simulated non-wear recordings, ideal detectors sit near ``1.0``
# specificity on the left and near ``0 min/day`` false wear on the right,
# ignoring motion artifacts while the sensor is not worn.
sim_plot_df = simulated_non_wear_recording_results.reset_index().assign(
    algo_with_version=lambda df: df["algo"] + " (" + df["version"] + ")"
)

fig_sim, sim_axes = plt.subplots(
    1, 2, figsize=(13.5, 4.4), constrained_layout=True
)

_plot_horizontal_distribution(
    sim_axes[0],
    sim_plot_df,
    "combined__specificity",
    "Recording specificity",
    "Simulated non-wear specificity",
    show_ylabels=True,
)
sim_axes[0].set_xlim(
    min(0.85, sim_plot_df["combined__specificity"].min() - 0.01), 1.005
)

_plot_horizontal_distribution(
    sim_axes[1],
    sim_plot_df,
    "day_mean__false_wear_min",
    "Mean false wear per day [min] (symlog scale)",
    "Simulated non-wear false wear duration",
    show_ylabels=False,
)
sim_axes[1].set_xscale("symlog", linthresh=2, linscale=1.0)
sim_axes[1].set_xticks([0, 1, 2, 5, 15, 50, 150])
sim_axes[1].xaxis.set_major_formatter(mticker.ScalarFormatter())
sim_axes[1].set_xlim(
    -0.15, max(160, sim_plot_df["day_mean__false_wear_min"].max() * 1.15)
)

fig_sim.suptitle(
    "Simulated non-wear performance per recording (white diamonds = means, dots = recordings)",
    fontsize=12.5,
)
fig_sim.show()

# %%
# Simulated non-wear: per fold
# ----------------------------
simulated_non_wear_summary_by_fold

# %%
# Simulated non-wear: variation across fold models
# ------------------------------------------------
simulated_non_wear_model_sd

# The raw fold CSV retains the scorer's mixed-population aggregates for its
# existing low-level contract. Use the separate population tables above for
# performance comparisons; there is no combined human/non-wear primary score.
