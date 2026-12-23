"""
.. _wtd_val_results_no_exc:

Performance of the wear-time detection algorithms on the SUSTAIN dataset
========================================================================

How closely do the detectors estimate daily wear time, and can they tell
wear from non-wear when the sensor moves? We compare six setups on SUSTAIN.
The human recordings cover 54 days from 14 participants. We also evaluate
six held-out recordings in which the sensor moved while nobody wore it.
We include only days with at least eight hours of data.

On these recordings, both XGBoost variants and the two neural networks have
smaller mean absolute daily errors than either Signal setup. Tuning Signal's
thresholds reduces its average overestimate, but large errors in opposite
directions can cancel out. For example, Signal comes within five minutes of
the reference on 13–14 of 54 days, compared with 42 days for each neural
network and 44 for both XGBoost setups.

.. warning::
    Treat these results as an exploratory comparison. Each participant was
    held out in turn, but all six detectors were developed on SUSTAIN.
    Signal's default thresholds and rules, the XGBoost feature sets and the
    neural networks' hyperparameters were selected using the full cohort.
    This overlap can make performance look better than it would on new data.
    Check performance on independent recordings that match the intended
    population, sensor placement and non-wear conditions.

.. note::
    Well-annotated wear-time datasets are hard to come by. If you have an
    annotated wear-time dataset and would like to help us run proper
    independent evaluations, please get in touch!

See :ref:`wtd_val_gen_no_exc` for the evaluation protocol and result generation.
"""

# %%
# Compared detectors
# ------------------
# **Signal** uses the defaults of ``WtdMegaritisSignal``. **Signal (tuned)**
# optimizes its thresholds on each training fold. **XGBoost** and **XGBoost
# (invariant)** tune and retrain ``WtdMegaritisXGBoost`` on that fold using
# the 79-feature oriented set and the 74-feature SO(3) orientation-invariant
# set, respectively. **CNN** and **CNN-LSTM** retrain the weights of
# ``WtdMegaritisCNN`` and ``WtdMegaritisCNNLSTM`` with fixed hyperparameters.
algorithms = {
    "Signal": "WtdMegaritisSignal__default",
    "Signal (tuned)": "WtdMegaritisSignal__threshold_optimized",
    "XGBoost": "WtdMegaritisXGBoost__optimized_and_retrained",
    "XGBoost (invariant)": (
        "WtdMegaritisXGBoost__orientation_invariant_optimized_and_retrained"
    ),
    "CNN": "WtdMegaritisCNN__retrained",
    "CNN-LSTM": "WtdMegaritisCNNLSTM__retrained",
}

# %%
# Loading results
# ---------------
# Results are downloaded and cached by default. To use a local checkout, set
# ``MOBGAP_VALIDATION_USE_LOCAL_DATA=1`` and point
# ``MOBGAP_VALIDATION_DATA_PATH`` to your local ``mobgap_validation`` folder.
from collections.abc import Callable
from pathlib import Path

import pandas as pd
from mobgap.data.validation_results import ValidationResultLoader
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
__RESULT_VERSION = "main"
loader = ValidationResultLoader(
    "weartime_loso_no_exc_min8h",
    result_path=local_data_path,
    version=__RESULT_VERSION,
)
condition_name = "sustain_weartime"

results = pd.concat(
    {
        display_name: loader.load_single_results(result_name, condition_name)
        for display_name, result_name in algorithms.items()
    },
    names=["Detector"],
).reset_index()
human = results.loc[results["recording_type"] == "human_movement"].copy()
simulated = results.loc[results["recording_type"] == "simulated_movements"]

# %%
# Daily wear time
# ---------------
# Bias is detected minus reference wear time. A positive value means the
# detector overestimates wear. Mean absolute error (MAE) counts both over-
# and underestimates as errors. We also report MAE during waking hours
# (07:00 to 22:00). All three columns are in minutes per evaluated day.
#
# Brackets in each table give 95% Student's t confidence intervals for
# the means. The symmetric intervals can extend beyond the possible range
# of a metric. Here each day carries equal weight. These intervals treat
# repeated days from the same participant as independent, so they may
# understate uncertainty.
human["error"] = (
    human["detected_weartime_min"] - human["reference_weartime_min"]
)
human["absolute_error"] = human["error"].abs()
human["waking_absolute_error"] = (
    human["waking_detected_weartime_min"]
    - human["waking_reference_weartime_min"]
).abs()

by_detector = human.groupby("Detector", sort=False)
errors = by_detector[["error", "absolute_error", "waking_absolute_error"]]
means = errors.mean()
half_width = errors.sem() * t.ppf(0.975, errors.count() - 1)


def with_ci(mean: pd.Series, lower: pd.Series, upper: pd.Series) -> list[str]:
    return [
        f"{value:.1f} [{low:.1f}, {high:.1f}]"
        for value, low, high in zip(mean, lower, upper)
    ]


duration = pd.DataFrame(index=means.index)
for metric, label in (
    ("error", "Bias (min)"),
    ("absolute_error", "MAE (min)"),
    ("waking_absolute_error", "Waking MAE (min)"),
):
    duration[label] = with_ci(
        means[metric],
        means[metric] - half_width[metric],
        means[metric] + half_width[metric],
    )
duration

# %%
# How often is the estimate close to the reference?
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Pick a tolerance on the horizontal axis and read up to each curve.
# Higher curves mean more days within that tolerance. The scale expands
# the first ten minutes and is logarithmic thereafter. This keeps small
# errors visible alongside the occasional errors of more than three hours.
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
sns.ecdfplot(
    data=human,
    x="absolute_error",
    hue="Detector",
    hue_order=list(algorithms),
    palette="colorblind",
    stat="percent",
    linewidth=2,
    ax=ax,
)
ax.set_xscale("symlog", linthresh=10)
ax.set_xticks([0, 5, 10, 20, 30, 60, 120, 240])
ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
ax.set_xlim(left=0)
ax.set_ylim(0, 102)
ax.yaxis.set_major_formatter(mticker.PercentFormatter())
ax.set(
    xlabel="Absolute daily wear-time error (minutes)",
    ylabel="Days within tolerance",
)
ax.grid(alpha=0.25)
sns.move_legend(ax, "lower right", title=None)
sns.despine()
fig.show()


# %%
# Wear and non-wear on human recordings
# -------------------------------------
# An accurate daily total can hide mistakes about *when* the sensor was
# worn. Recall measures the fraction of wear samples detected. Specificity
# measures the fraction of non-wear samples correctly rejected. F1 combines
# wear precision and recall. We pool labeled samples within each participant,
# then give each participant equal weight in the means and intervals.
def comparison_table(
    data: pd.DataFrame,
    summarize: Callable[[pd.DataFrame], pd.Series],
    columns: dict[str, tuple[str, int]],
) -> pd.DataFrame:
    summary = pd.DataFrame(
        {
            name: summarize(days)
            for name, days in data.groupby("Detector", sort=False)
        }
    ).T.rename_axis("Detector")
    table = pd.DataFrame(index=summary.index)
    for label, (metric, scale) in columns.items():
        table[label] = with_ci(
            summary[metric] * scale,
            summary[metric + "__ci95_lower"] * scale,
            summary[metric + "__ci95_upper"] * scale,
        )
    return table


participant = "single_mean__participant__combined__"
comparison_table(
    human,
    calculate_wtd_classification_summary,
    {
        "Recall (%)": (participant + "recall", 100),
        "Specificity (%)": (participant + "specificity", 100),
        "F1 (%)": (participant + "f1_score", 100),
    },
)


# %%
# Daily F1 scores
# ~~~~~~~~~~~~~~~
# Each dot represents one of the 54 days for a detector. The boxes show
# the middle 50% of daily scores and the line marks the median. Unlike the
# participant averages above, this view gives more weight to participants
# with more recorded days.
def plot_f1(scores: pd.DataFrame, label: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5.5), layout="constrained")
    sns.boxplot(
        data=scores,
        x="Detector",
        y="f1_score",
        order=list(algorithms),
        hue="Detector",
        hue_order=list(algorithms),
        palette="colorblind",
        legend=False,
        width=0.55,
        showfliers=False,
        ax=ax,
    )
    ax.set_ylim(human["f1_score"].min() - 0.02, 1.01)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.05))
    sns.stripplot(
        data=scores,
        x="Detector",
        y="f1_score",
        order=list(algorithms),
        color="#222222",
        alpha=0.65,
        jitter=0.18,
        size=3,
        ax=ax,
    )
    ax.set_xticks(range(len(algorithms)))
    ax.set_xticklabels([name.replace(" (", "\n(") for name in algorithms])
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    ax.set(xlabel="", ylabel=label)
    ax.grid(axis="y", alpha=0.25)
    sns.despine()
    fig.show()


plot_f1(human, "Daily F1 score")

# %%
# Participant F1 scores
# ~~~~~~~~~~~~~~~~~~~~~
# Each dot now represents one of the 14 participants. We pool the sample
# counts across each person's days before computing F1, as in the table
# above. Both plots use the same scale so you can compare the spread.
counts = human.groupby(["Detector", "participant_id"])[
    ["tp_samples", "fp_samples", "fn_samples"]
].sum()
twice_tp = 2 * counts["tp_samples"]
participant_f1 = twice_tp / (
    twice_tp + counts["fp_samples"] + counts["fn_samples"]
)
plot_f1(participant_f1.rename("f1_score").reset_index(), "Participant F1 score")

# %%
# Simulated non-wear with movement
# --------------------------------
# Every minute classified as wear in these recordings is a false positive.
# Signal's tuned thresholds reduce false wear here even though they do
# little to reduce daily MAE on human recordings.
#
# We average false wear over the evaluated days of each recording without
# extrapolating to 24 hours. Specificity uses all labeled samples in that
# recording. We average repeated predictions from the fold models before
# calculating means and intervals across the six independent recordings.
recording = "single_mean__recording__fold_mean__"
comparison_table(
    simulated,
    calculate_wtd_simulated_non_wear_summary,
    {
        "False wear (min/day)": (recording + "day_mean__false_wear_min", 1),
        "Specificity (%)": (recording + "combined__specificity", 100),
    },
)
