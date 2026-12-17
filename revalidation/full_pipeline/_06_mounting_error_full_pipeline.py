"""
.. _pipeline_val_mounting_error_results:

Full-pipeline performance under simulated mounting errors (GsdIluzAdaptiveGravity + reorientation)
==================================================================================================

.. note:: The archived Iluz pipeline results shown here used a detector that merged gaps of up to
   3.5 seconds before initial contact detection. They do not validate the current pipeline, which
   shares preprocessing across nearby sequences and detects contacts separately.

Here we pair :class:`~mobgap.gait_sequences.GsdIluzAdaptiveGravity` with
automatic reorientation. We compare the resulting mobility
estimates across eight simulated lower-back sensor orientations using the
free-living recordings from
:ref:`Full-pipeline validation under simulated mounting errors (GsdIluzAdaptiveGravity + reorientation) <pipeline_val_mounting_error_gen>`.

The main plots show signed combined DMO errors. Each box summarizes all
recording-level errors in the selected cohort group for one pipeline variant
and one simulated orientation.

.. note:: The combined analysis compares the recording-level aggregate DMO
    output against the INDIP reference. This is the most relevant view for
    real-world performance, where downstream users consume aggregates over full
    recordings.

The default regular-walking pipeline is evaluated only without reorientation:
its :class:`~mobgap.gait_sequences.GsdIluz` detector requires body-frame input,
whereas reorientation runs after gait sequence detection on sensor-frame
data.

"""

# %%
# Compared pipelines
# ------------------
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from mobgap.data.validation_results import ValidationResultLoader
from mobgap.plotting import (
    calc_min_max_with_margin,
    make_square,
    move_legend_outside,
)
from mobgap.re_orientation.pipeline import REORIENTATION_LABELS
from mobgap.utils.misc import get_env_var

algorithms = {
    "Official_MobiliseD_Pipeline": "Default",
    "Official_MobiliseD_Pipeline__reorientation_gsd_iluz_adaptive": (
        "Adaptive GSD + Reorientation"
    ),
}
algorithm_order = list(algorithms.values())
orientation_order = list(REORIENTATION_LABELS)

regular_walking_cohorts = ["HA", "COPD", "CHF"]
impaired_walking_cohorts = ["MS", "PD", "PFF"]

dmos = {
    "walking_speed_mps": ("Walking speed", "m/s"),
    "stride_length_m": ("Stride length", "m"),
    "cadence_spm": ("Cadence", "steps/min"),
}

# %%
# Loading the free-living results
# -------------------------------
# The loader keeps the extra ``orientation`` column as data.
local_data_path = (
    Path(get_env_var("MOBGAP_VALIDATION_DATA_PATH")) / "results"
    if int(get_env_var("MOBGAP_VALIDATION_USE_LOCAL_DATA", 0))
    else None
)
loader = ValidationResultLoader(
    "full_pipeline_mounting_error",
    result_path=local_data_path,
    version="main",
)


def load_mounting_error_results() -> pd.DataFrame:
    results = []
    for folder_name, algorithm_label in algorithms.items():
        data = (
            loader.load_single_results(folder_name, "free_living")
            .reset_index()
            .assign(algorithm=algorithm_label)
        )
        results.append(data)
    return pd.concat(results, ignore_index=True)


def combined_error_long(
    data: pd.DataFrame,
    *,
    value_suffix: str,
) -> pd.DataFrame:
    results = []
    id_vars = [
        "algorithm",
        "orientation",
        "cohort",
        "participant_id",
        "time_measure",
        "recording",
        "recording_name",
        "recording_name_pretty",
    ]
    for dmo, (dmo_label, unit) in dmos.items():
        column = f"combined__{dmo}__{value_suffix}"
        results.append(
            data[[*id_vars, column]]
            .rename(columns={column: "error"})
            .assign(dmo=dmo_label, unit=unit)
        )
    return pd.concat(results, ignore_index=True)


free_living_results = load_mounting_error_results()
combined_errors = combined_error_long(free_living_results, value_suffix="error")
combined_abs_errors = combined_error_long(
    free_living_results, value_suffix="abs_error"
)

# %%
# Plot helpers
# ------------
sns.set_context("talk")


def plot_combined_error_boxplots(
    data: pd.DataFrame,
    *,
    title: str,
    ylabel_prefix: str,
) -> None:
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(20, 7),
        sharex=True,
        constrained_layout=True,
    )
    for ax, (dmo_label, unit) in zip(axes, dmos.values()):
        plot_data = data[data["dmo"] == dmo_label]
        sns.boxplot(
            data=plot_data,
            x="algorithm",
            y="error",
            hue="orientation",
            order=algorithm_order,
            hue_order=orientation_order,
            showmeans=True,
            ax=ax,
        )
        ax.axhline(0, color="0.4", linewidth=1, linestyle=":", zorder=-50)
        ax.set_title(dmo_label)
        ax.set_xlabel("")
        ax.set_ylabel(f"{ylabel_prefix} [{unit}]")
        ax.tick_params(axis="x", rotation=20)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(title="Orientation")

    fig.suptitle(title)
    move_legend_outside(fig, axes[-1], ncol=4)
    plt.show()


def matched_wb_count_table(data: pd.DataFrame) -> pd.DataFrame:
    matched_wb_counts = data.assign(
        n_matched_wbs=data["matched__n_matched_wbs"].fillna(0).astype(int)
    )
    table = (
        matched_wb_counts.pivot_table(
            index="algorithm",
            columns="orientation",
            values="n_matched_wbs",
            aggfunc="sum",
            sort=False,
        )
        .reindex(index=algorithm_order, columns=orientation_order)
        .fillna(0)
        .astype(int)
    )
    return table.rename_axis(index="Algorithm", columns="Orientation")


def plot_matched_wb_counts(data: pd.DataFrame, *, title: str) -> None:
    plot_data = (
        data.assign(
            n_matched_wbs=data["matched__n_matched_wbs"].fillna(0).astype(int)
        )
        .groupby(["algorithm", "orientation"], sort=False)["n_matched_wbs"]
        .sum()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(16, 7), constrained_layout=True)
    sns.barplot(
        data=plot_data,
        x="orientation",
        y="n_matched_wbs",
        hue="algorithm",
        order=orientation_order,
        hue_order=algorithm_order,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Orientation")
    ax.set_ylabel("# matched WBs")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(True, axis="y", alpha=0.3)
    move_legend_outside(fig, ax, ncol=2)
    plt.show()


def identity_walking_speed_error_comparison(data: pd.DataFrame) -> pd.DataFrame:
    id_vars = [
        "cohort",
        "participant_id",
        "time_measure",
        "recording",
        "recording_name",
        "recording_name_pretty",
    ]
    error_col = "combined__walking_speed_mps__error"
    identity_data = data[data["orientation"] == "identity"]
    default_errors = (
        identity_data[identity_data["algorithm"] == "Default"][
            [*id_vars, error_col]
        ]
        .rename(columns={error_col: "default_error"})
        .copy()
    )
    adaptive_errors = (
        identity_data[
            identity_data["algorithm"] == "Adaptive GSD + Reorientation"
        ][[*id_vars, error_col]]
        .rename(columns={error_col: "adaptive_error"})
        .copy()
    )
    return default_errors.merge(adaptive_errors, on=id_vars, how="inner")


def plot_identity_walking_speed_error_correlation(data: pd.DataFrame) -> None:
    comparison = identity_walking_speed_error_comparison(data)
    cohort_groups = [
        ("Regular-walking cohorts", regular_walking_cohorts),
        ("Impaired-walking cohorts", impaired_walking_cohorts),
    ]
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 7),
        constrained_layout=True,
    )
    legend_handles = {}
    for ax, (title, cohorts) in zip(axes, cohort_groups):
        plot_data = comparison[comparison["cohort"].isin(cohorts)].dropna(
            subset=["default_error", "adaptive_error"]
        )
        sns.scatterplot(
            data=plot_data,
            x="default_error",
            y="adaptive_error",
            hue="cohort",
            hue_order=cohorts,
            ax=ax,
            s=80,
        )
        min_max = calc_min_max_with_margin(
            plot_data["default_error"], plot_data["adaptive_error"]
        )
        make_square(ax, min_max)
        ax.set_title(title)
        ax.set_xlabel("Default identity WS error [m/s]")
        ax.set_ylabel("Adaptive GSD + reorientation identity WS error [m/s]")
        ax.grid(True, alpha=0.3)
        handles, labels = ax.get_legend_handles_labels()
        legend_handles.update(dict(zip(labels, handles)))
        ax.get_legend().remove()

    fig.suptitle("Identity-orientation combined walking-speed errors")
    fig.legend(
        legend_handles.values(),
        legend_handles.keys(),
        loc="outside lower center",
        ncol=3,
        frameon=False,
        borderpad=1.5,
    )
    plt.show()


# %%
# Matched walking bout counts
# ---------------------------
# These tables show the total number of matched walking bouts per pipeline
# variant and simulated orientation, summed over all free-living recordings
# in each cohort group. The plots below show the same counts.

matched_wb_counts_regular = matched_wb_count_table(
    free_living_results[
        free_living_results["cohort"].isin(regular_walking_cohorts)
    ]
)
matched_wb_counts_regular  # noqa: B018

# %%
matched_wb_counts_impaired = matched_wb_count_table(
    free_living_results[
        free_living_results["cohort"].isin(impaired_walking_cohorts)
    ]
)
matched_wb_counts_impaired  # noqa: B018

# %%
plot_matched_wb_counts(
    free_living_results[
        free_living_results["cohort"].isin(regular_walking_cohorts)
    ],
    title="Matched WBs in regular-walking cohorts",
)

# %%
plot_matched_wb_counts(
    free_living_results[
        free_living_results["cohort"].isin(impaired_walking_cohorts)
    ],
    title="Matched WBs in impaired-walking cohorts",
)


# %%
# Identity-orientation walking-speed error correlation
# ----------------------------------------------------
# Compare recording-level walking-speed error between the default pipeline and
# the adaptive-GSD reorientation variant when the sensor is already mounted in
# the reference orientation. Points close to the diagonal mean enabling
# orientation robustness leaves correctly mounted recordings almost unchanged.

plot_identity_walking_speed_error_correlation(free_living_results)


# %%
# All cohorts
# -----------
# This view pools combined errors across all free-living cohorts for each
# pipeline variant and simulated orientation.

plot_combined_error_boxplots(
    combined_errors,
    title="Combined DMO errors across all cohorts",
    ylabel_prefix="Combined error",
)

# %%
# Regular-walking cohorts
# -----------------------
# These are the cohorts where the default Mobilise-D pipeline uses
# :class:`~mobgap.gait_sequences.GsdIluz`.

plot_combined_error_boxplots(
    combined_errors[combined_errors["cohort"].isin(regular_walking_cohorts)],
    title="Combined DMO errors in regular-walking cohorts",
    ylabel_prefix="Combined error",
)

# %%
# Impaired-walking cohorts
# ------------------------
# These are the cohorts where the default Mobilise-D pipeline uses
# :class:`~mobgap.gait_sequences.GsdIonescu`.

plot_combined_error_boxplots(
    combined_errors[combined_errors["cohort"].isin(impaired_walking_cohorts)],
    title="Combined DMO errors in impaired-walking cohorts",
    ylabel_prefix="Combined error",
)

# %%
# Absolute combined errors
# ------------------------
# These plots mirror the signed-error views above, but show absolute combined
# DMO errors.

plot_combined_error_boxplots(
    combined_abs_errors,
    title="Combined absolute DMO errors across all cohorts",
    ylabel_prefix="Combined absolute error",
)

# %%
plot_combined_error_boxplots(
    combined_abs_errors[
        combined_abs_errors["cohort"].isin(regular_walking_cohorts)
    ],
    title="Combined absolute DMO errors in regular-walking cohorts",
    ylabel_prefix="Combined absolute error",
)

# %%
plot_combined_error_boxplots(
    combined_abs_errors[
        combined_abs_errors["cohort"].isin(impaired_walking_cohorts)
    ],
    title="Combined absolute DMO errors in impaired-walking cohorts",
    ylabel_prefix="Combined absolute error",
)
