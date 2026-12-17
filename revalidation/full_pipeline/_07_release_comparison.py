"""
.. _pipeline_release_comparison:

Walking outcomes across MobGap releases
=======================================

How closely does each version of the Mobilise-D pipeline reproduce the reference
measurements in the free-living recordings of the Mobilise-D Technical
Validation Study (TVS)? We compare the same recordings across all releases with
tagged `validation results
<https://github.com/mobilise-d/mobgap_validation/tags>`_ and a snapshot
of the development branch (``main``).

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
# Load the stored results
# -----------------------
# We load the :ref:`full pipeline results <pipeline_val_results>` by version
# so the comparison is independent of any local validation checkout.

from itertools import pairwise

import matplotlib.pyplot as plt
import pandas as pd
from mobgap.data.validation_results import ValidationResultLoader

# Pin the current main commit for reproducibility. Replace this snapshot with
# the v2.0.0 tag once the validation results are released.
versions = {tag: tag for tag in ["v0.11.0", "v1.0.0", "v1.2.0"]}
versions["main"] = "7d19e4e6b273c6c3eeec72e0b6af547a86bf90c8"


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
# Match recordings by their TVS identifiers. We check that the reference is the
# same across versions so we can show it once in the box plots. For each outcome
# we exclude recordings with a missing reference or estimate in any version from
# both figures.

results = {label: load_outcomes(ref) for label, ref in versions.items()}
reference = next(iter(results.values()))["reference"].sort_index()
for result in results.values():
    pd.testing.assert_frame_equal(reference, result["reference"].sort_index())

estimates = {version: result["detected"] for version, result in results.items()}
values = pd.concat({"Reference": reference, **estimates}, axis=1)
comparisons = {
    outcome: values.xs(outcome, axis=1, level=1).dropna()
    for outcome in reference
}

# %%
# Did the estimates change?
# -------------------------
# Compare consecutive versions before rounding. A zero count means every
# available estimate was identical for that outcome. We count newly missing or
# available estimates separately, including recordings without a reference.
# Even differences at floating-point precision count as changes. The additional
# threshold of 1e-12 helps distinguish these from larger differences.

rows = []
for previous, current in pairwise(versions):
    for outcome in reference:
        before, after = estimates[previous][outcome].align(
            estimates[current][outcome]
        )
        difference = (after - before).abs().dropna()
        rows.append(
            {
                "Versions": f"{previous} → {current}",
                "Outcome": outcome,
                "Compared": len(difference),
                "Changed": difference.ne(0).sum(),
                "Above 1e-12": difference.gt(1e-12).sum(),
                "Availability changed": (before.isna() != after.isna()).sum(),
                "Largest absolute change": difference.max(),
            }
        )

changes = pd.DataFrame(rows).set_index(["Versions", "Outcome"])
changes  # noqa: B018

# %%
# Agreement with the reference
# ----------------------------
# Each point represents a recording. The dashed line marks perfect agreement.
# Pearson's correlation coefficient (r) describes how closely the estimates
# follow a linear relationship with the reference. A systematic offset can still
# give a high correlation, so we also report the mean absolute error (MAE) in
# the units of each row.

colors = ["#3973ac", "#008675", "#96549c", "#c35b16"]
fig, axes = plt.subplots(
    len(comparisons), len(versions), figsize=(12, 9), layout="constrained"
)
for row, (outcome, data) in zip(axes, comparisons.items()):
    x = data["Reference"]
    low, high = data.min().min(), data.max().max()
    for ax, version, color in zip(row, versions, colors):
        y = data[version]
        ax.plot([low, high], [low, high], "--", color="0.5", linewidth=1)
        ax.scatter(x, y, color=color, alpha=0.65, s=14)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(
            f"{version} · r = {x.corr(y):.3f}\nMAE={(y - x).abs().mean():.3f}",
            fontsize=10,
        )
    row[0].set_ylabel(f"{outcome}\n(n = {len(data)})")
fig.supxlabel("Reference")
fig.supylabel("Pipeline estimate")
plt.show()

# %%
# Distributions across recordings
# --------------------------------
# The boxes show the middle half of the recordings and the horizontal lines mark
# the medians. Compare the spread and location of each version with the grey
# reference box. Similar distributions can hide differences for individual
# recordings, visible above.

fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
for ax, (outcome, data) in zip(axes.flat, comparisons.items()):
    boxes = ax.boxplot(
        data.to_numpy(), patch_artist=True, medianprops={"color": "black"}
    )
    for box, color in zip(boxes["boxes"], ["#aaaaaa", *colors]):
        box.set_facecolor(color)
        box.set_alpha(0.75)
    ax.set_xticks(range(1, len(data.columns) + 1), data.columns, rotation=25)
    ax.set_title(outcome)
    ax.grid(axis="y", alpha=0.25)
plt.show()
