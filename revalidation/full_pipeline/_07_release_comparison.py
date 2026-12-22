"""
.. _pipeline_release_comparison:

Walking outcomes across MobGap releases
=======================================

Do different versions of the Mobilise-D pipeline produce the same estimates
for the same free-living recordings of the Mobilise-D Technical Validation
Study (TVS)? We compare releases with
tagged `validation results
<https://github.com/mobilise-d/mobgap_validation/tags>`_ and a snapshot
of the development pipeline (``main``).

Each recording contributes one value per outcome. For stride
length and walking speed we use the median of the walking-bout averages in each
recording, calculated separately for the pipeline and reference. We estimate
stride duration from the corresponding median cadence in steps per minute. Two
steps make one stride, so a cadence of 100 steps per minute gives 1.2 seconds
per stride.

The archived full-pipeline results only contain individual boundaries for
matched walking bouts. Since these exclude unmatched bouts, we cannot compare
total walking time across releases.
"""

# %%
# Available releases
# ------------------
# Each run queries both repositories with Git. We compare every MobGap release
# with a matching validation tag, followed by the latest validation main.
# The commit shown for main identifies the snapshot used throughout this run.

import subprocess
from itertools import pairwise

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from mobgap.data.validation_results import ValidationResultLoader
from packaging.version import Version


def remote_refs(repository: str) -> dict[str, str]:
    output = subprocess.check_output(
        [
            "git",
            "ls-remote",
            "--refs",
            f"https://github.com/mobilise-d/{repository}.git",
            "refs/tags/v*",
            "refs/heads/main",
        ],
        text=True,
        timeout=30,
    )
    return {
        ref.split("/", 2)[2]: sha
        for sha, ref in map(str.split, output.splitlines())
    }


releases = remote_refs("mobgap")
validation = remote_refs("mobgap_validation")
tags = sorted(releases.keys() - {"main"}, key=Version)
versions = {tag: tag for tag in tags if tag in validation}
versions["main"] = validation["main"]

availability = pd.DataFrame(
    {
        "Validation tag or commit": [
            versions.get(tag, "No matching tag") for tag in tags
        ]
        + [versions["main"][:12]]
    },
    index=pd.Index([*tags, "main"], name="MobGap version"),
)
availability  # noqa: B018

# %%
# Load the stored results
# -----------------------
# We load the :ref:`full pipeline results <pipeline_val_results>` by version
# so the comparison is independent of any local validation checkout.


def load_outcomes(version: str) -> pd.DataFrame:
    loader = ValidationResultLoader("full_pipeline", version=version)
    algorithm = "Official_MobiliseD_Pipeline"
    pipeline = loader.load_single_results(algorithm, "free_living")
    outcomes = {}
    for source in ["reference", "detected"]:
        cadence = pipeline[f"combined__cadence_spm__{source}"]
        outcomes[source] = pd.DataFrame(
            {
                "Stride length (m)": pipeline[
                    f"combined__stride_length_m__{source}"
                ],
                "Stride duration (s)": 120 / cadence.where(cadence > 0),
                "Walking speed (m/s)": pipeline[
                    f"combined__walking_speed_mps__{source}"
                ],
            }
        )
    return pd.concat(outcomes, axis=1)


# %%
# Match recordings by their TVS identifiers. Check that each version uses
# the same reference for the error plots. The version comparisons use all
# paired estimates, even when the reference is missing.

results = {label: load_outcomes(ref) for label, ref in versions.items()}
reference = next(iter(results.values()))["reference"].sort_index()
for result in results.values():
    pd.testing.assert_frame_equal(reference, result["reference"].sort_index())

estimates = {version: result["detected"] for version, result in results.items()}
values = pd.concat(estimates, axis=1)
comparisons = {
    outcome: values.xs(outcome, axis=1, level=1) for outcome in reference
}

# %%
# Did the estimates change?
# -------------------------
# Compare consecutive versions before rounding. The first number in **Changed**
# counts absolute differences greater than 1e-12 in the outcome's units.
# The number in parentheses counts nonzero differences up to and including
# 1e-12, which we treat as floating-point noise. For example, 0 (5)
# means only five estimates differed, all within that tolerance.
# We count newly missing or available estimates separately, including
# recordings without a reference.

rows = []
for previous, current in pairwise(versions):
    for outcome in reference:
        before, after = estimates[previous][outcome].align(
            estimates[current][outcome]
        )
        difference = (after - before).abs().dropna()
        changed = difference.gt(1e-12).sum()
        within_tolerance = difference.ne(0).sum() - changed
        rows.append(
            {
                "Versions": f"{previous} → {current}",
                "Outcome": outcome,
                "Compared": len(difference),
                "Changed": f"{changed} ({within_tolerance})",
                "Availability changed": (before.isna() != after.isna()).sum(),
                "Largest absolute change": difference.max(),
            }
        )

changes = pd.DataFrame(rows).set_index(["Versions", "Outcome"])
changes  # noqa: B018

# %%
# Correlations between versions
# -----------------------------
# Read the diagonal for the distribution of each version's estimates. Below
# the diagonal, each point compares two estimates for the same recording.
# The dashed line marks identical values. Above the diagonal, Pearson's r
# and the mean absolute difference between versions summarise each pair.
# Even a perfect correlation can hide a systematic shift in the estimates.

colors = sns.color_palette("colorblind", n_colors=len(versions))


def pair_plot(outcome: str) -> None:
    data = comparisons[outcome]
    grid = sns.PairGrid(data, height=2.1, diag_sharey=False)
    grid.map_lower(sns.scatterplot, color="#286c83", s=18, alpha=0.7)
    limits = (data.min().min(), data.max().max())
    for i, version in enumerate(data):
        for j, other in enumerate(data):
            ax = grid.axes[i, j]
            if i > j:
                ax.plot(limits, limits, "--", color="0.3", linewidth=1)
            elif i < j:
                x, y = data[version], data[other]
                ax.set_axis_off()
                ax.text(
                    0.5,
                    0.58,
                    f"r = {x.corr(y):.5f}",
                    transform=ax.transAxes,
                    ha="center",
                    fontsize=13,
                )
                ax.text(
                    0.5,
                    0.4,
                    f"Mean |Δ| = {(x - y).abs().mean():.4f}",
                    transform=ax.transAxes,
                    ha="center",
                    color="0.35",
                )

    palette = dict(zip(data, colors))

    def distribution(x: pd.Series, **_kwargs: object) -> None:
        color = palette[x.name]
        sns.histplot(
            x=x,
            bins=14,
            binrange=limits,
            kde=True,
            color=color,
            alpha=0.45,
            edgecolor="white",
            linewidth=0.6,
        )
        plt.title(x.name, color=color, fontweight="bold")

    grid.map_diag(distribution)
    grid.axes[0, 0].set_yticks([])
    grid.figure.suptitle(outcome, fontsize=15)
    grid.figure.subplots_adjust(top=0.90, hspace=0.25)
    plt.show()


# %%
# Stride length
# ^^^^^^^^^^^^^

pair_plot("Stride length (m)")

# %%
# Stride duration
# ^^^^^^^^^^^^^^^

pair_plot("Stride duration (s)")

# %%
# Walking speed
# ^^^^^^^^^^^^^

pair_plot("Walking speed (m/s)")

# %%
# Absolute errors against the reference
# -------------------------------------
# Each box summarises the absolute errors across recordings. The diamond
# marks the mean absolute error (MAE) and the horizontal line marks the median.
# Lower values indicate closer agreement with the reference. Each panel uses
# recordings with a reference and estimates from every version.

fig, axes = plt.subplots(
    1, 3, figsize=(max(12, 2.5 * len(versions)), 4), layout="constrained"
)
for ax, (outcome, data) in zip(axes, comparisons.items()):
    errors = data.sub(reference[outcome], axis="index").abs().dropna()
    boxes = ax.boxplot(
        errors.to_numpy(),
        patch_artist=True,
        showmeans=True,
        meanprops={"marker": "D", "mfc": "white", "mec": "black"},
        medianprops={"color": "black"},
        flierprops={"markersize": 4},
    )
    for box, color in zip(boxes["boxes"], colors):
        box.set_facecolor(color)
        box.set_alpha(0.75)
    ax.set_xticks(
        range(1, len(errors.columns) + 1), errors.columns, rotation=30
    )
    ax.set_title(f"{outcome} · n = {len(errors)}", fontsize=11)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.25)
fig.supylabel("Absolute error")
fig.legend(
    [boxes["means"][0]], ["Mean absolute error"], loc="outside upper center"
)
plt.show()
