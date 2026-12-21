r"""
.. _reorientation_method_dm:

Reorientation Method DM
=======================

If a lower-back sensor is mounted upside down or rotated sideways during a
free-living recording, gait algorithms read the wrong anatomical axes.
:class:`~mobgap.re_orientation.ReorientationMethodDM` detects and reverses
90-degree and 180-degree mounting rotations from walking acceleration alone.

It assumes a flat rectangular sensor rests against the lower back and that, when
mounted correctly, sensor ``x`` points along IS, ``y`` along ML, and ``z`` along
PA. It does not correct arbitrary small tilt errors.

Below, we first walk through when automatic reorientation helps and when it can
hurt. Then we flip a correctly mounted lab walking bout upside down by 180
degrees around ``z`` and check whether ``ReorientationMethodDM`` recovers the
original upright body-frame signal.
"""

from __future__ import annotations

# %%
# Import useful modules and packages
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from mobgap.data import LabExampleDataset
from mobgap.re_orientation import ReorientationMethodDM
from mobgap.utils.rotations import flip_dataset
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    from matplotlib.axes import Axes

# %%
# Loading example data
# --------------------
# .. note ::
#    If you want to see how lab datasets and reference parameters are structured,
#    see :ref:`Loading example data <data_loading_example>`.
#
# We load the lab dataset with INDIP reference walking bouts so we can extract
# one known-good walking bout later in the example.

example_data = LabExampleDataset(
    reference_system="INDIP", reference_para_level="wb"
)

# %%
# Scope and assumptions
# ---------------------
# The algorithm groups possible gravity-alignment errors into four orientation
# families:
#
# - ``is_up``: gravity points up in sensor x (correct orientation).
# - ``is_down``: gravity points down in sensor x (180 deg rotation around
#   sensor z).
# - ``ml_up``: gravity points up in sensor y (90 deg rotation around sensor z).
# - ``ml_down``: gravity points down in sensor y (90 deg rotation around sensor
#   z, then 180 deg rotation around sensor x).
#
# Independently of the gravity direction, the sensor can also be flipped
# front-to-back around the vertical IS axis. The algorithm estimates this PA
# direction from the cross-spectral phase between ``acc_x`` and ``acc_z`` after
# gravity alignment.
#
# These assumptions are only valid for mostly upright walking bouts. Strongly
# hunched postures, non-walking activities, or very pathological gait patterns
# can make the reorientation fail.

# %%
# Choosing a correction mode
# --------------------------
# The best reorientation strategy is a good mounting protocol. Knowing the
# sensor orientation is always better than trying to recover it from the data.
# If the orientation is known, create and apply the required manual rotation
# before using mobgap and never add data-driven orientation correction on top.
#
# If orientation errors are still possible, decide at which temporal scale they
# can occur. If errors can only affect an entire recording or session, try to
# recover the orientation from protocol information first. For example,
# operators can take photos of the mounted sensor or record structured mounting
# notes. If this recovers the orientation, create a manual rotation matrix and
# apply it to the complete recording before using mobgap.
#
# If a recording-level orientation error cannot be recovered from protocol
# information, use the reorientation method as a diagnostic tool. Apply it in
# ``full`` mode to all detected gait sequences, or run the full pipeline with
# reorientation enabled. Look for repeated estimates of the same misorientation
# and inspect the raw data manually. In the pipeline, count each gait sequence
# group once. Every sequence in a group reports the same correction.
# Based on that combined evidence, decide whether to rotate the full recording
# with a custom orientation matrix.
#
# If orientation errors can occur within a recording, for example because the
# participant can remove and reapply the sensor, choose a window over which
# the mounting stays fixed. The standalone algorithm estimates one correction
# for the supplied window. The pipeline uses a whole gait sequence group,
# including the gaps between sequences. If the sensor may be remounted
# during a short gap, reduce ``gs_group_max_gap_s`` to separate those sequences.
# Check that each walking bout you want to extract still fits in one group.
#
# Choose a correction mode for each window.
#
# - ``trust_gravity`` first corrects the gravity alignment. If gravity already
#   points up along sensor x (``is_up``), it trusts that the mounting
#   orientation is correct and skips the PA-direction correction. This
#   intentionally ignores the possible front-to-back flip within the ``is_up``
#   family.
# - ``full`` checks the PA direction in every window. This can
#   correct the front-to-back flip within ``is_up``, but it also gives the
#   PA-direction classifier more opportunities to introduce false corrections
#   when most walking bouts were already mounted correctly.
#
# The choice depends on how common each mounting error is. If you simulate all
# supported orientations with equal prevalence, ``full`` can look better because
# every error class is equally likely. In realistic free-living use, however,
# the identity orientation is often much more common than any single mounting
# error. Ignoring the ``is_up`` front-back flip reduces the risk of falsely
# rotating a correctly mounted sensor.
# In the TVS analysis of individual reference bouts, the break-even point between
# ``full`` and ``trust_gravity`` is around 33% total misorientation prevalence,
# or around 7.5% prevalence for the specific ``is_up`` front-back flip that
# ``trust_gravity`` intentionally ignores. These estimates have not been
# verified for groups of gait sequences.
#
# The decision tree below summarizes those three choices: known mounting,
# recording-level errors, and mid-recording orientation changes.


def _add_decision_box(
    ax: Axes,
    center: tuple[float, float],
    size: tuple[float, float],
    text: str,
    *,
    facecolor: str = "#f7f7f7",
    edgecolor: str = "#4b5563",
) -> None:
    x, y = center
    width, height = size
    box = FancyBboxPatch(
        (x - width / 2, y - height / 2),
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.4,
        transform=ax.transAxes,
    )
    ax.add_patch(box)
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=9,
        linespacing=1.25,
        transform=ax.transAxes,
    )


def _add_decision_arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    label: str | None = None,
    label_xy: tuple[float, float] | None = None,
) -> None:
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        xycoords=ax.transAxes,
        textcoords=ax.transAxes,
        arrowprops={"arrowstyle": "->", "color": "#374151", "linewidth": 1.4},
    )
    if label and label_xy is not None:
        ax.text(
            *label_xy,
            label,
            ha="center",
            va="center",
            fontsize=8,
            color="#374151",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
            transform=ax.transAxes,
        )


fig, ax = plt.subplots(figsize=(13.5, 8.0))
ax.set_axis_off()

_add_decision_box(
    ax,
    (0.5, 0.92),
    (0.42, 0.1),
    "Can you ensure and know\nproper mounting orientation?",
    facecolor="#e0f2fe",
)
_add_decision_box(
    ax,
    (0.22, 0.75),
    (0.34, 0.15),
    (
        "Known orientation\n"
        "Apply a manual rotation before mobgap.\n"
        "Never add data-driven\n"
        "orientation correction."
    ),
    facecolor="#dcfce7",
)
_add_decision_box(
    ax,
    (0.72, 0.75),
    (0.34, 0.13),
    ("Unknown or potentially wrong\nAt what temporal scale\ncan errors occur?"),
    facecolor="#fef3c7",
)
_add_decision_box(
    ax,
    (0.43, 0.53),
    (0.31, 0.13),
    (
        "Only whole recording/session\n"
        "Try to recover orientation\n"
        "from protocol information."
    ),
)
_add_decision_box(
    ax,
    (0.22, 0.29),
    (0.27, 0.16),
    (
        "Recovered\n"
        "Use photos / notes / logs\n"
        "to create a manual rotation\n"
        "for the full recording."
    ),
    facecolor="#dcfce7",
)
_add_decision_box(
    ax,
    (0.48, 0.29),
    (0.25, 0.18),
    (
        "Not recoverable\n"
        "Diagnostic use:\n"
        "count each group once,\n"
        "inspect repeated same errors\n"
        "and raw data, then decide."
    ),
    facecolor="#fef9c3",
)
_add_decision_box(
    ax,
    (0.79, 0.53),
    (0.27, 0.13),
    ("Within recording possible\nUse groups with fixed\nsensor mounting."),
    facecolor="#fee2e2",
)
_add_decision_box(
    ax,
    (0.72, 0.25),
    (0.21, 0.18),
    (
        "Low error prevalence\n"
        "or is_up PA flips unlikely\n"
        "Use trust_gravity\n"
        "to reduce false corrections."
    ),
    facecolor="#fef9c3",
)
_add_decision_box(
    ax,
    (0.9, 0.25),
    (0.15, 0.18),
    ("PA flips possible\nor high error\nprevalence\nUse full."),
    facecolor="#fee2e2",
)

_add_decision_arrow(ax, (0.42, 0.87), (0.29, 0.81), "yes", (0.35, 0.84))
_add_decision_arrow(
    ax, (0.58, 0.87), (0.66, 0.81), "no / uncertain", (0.62, 0.84)
)
_add_decision_arrow(
    ax,
    (0.63, 0.69),
    (0.45, 0.59),
    "recording-level only",
    (0.5, 0.65),
)
_add_decision_arrow(
    ax,
    (0.8, 0.69),
    (0.79, 0.59),
    "can change mid-recording",
    (0.82, 0.65),
)
_add_decision_arrow(ax, (0.36, 0.47), (0.25, 0.37), "yes", (0.29, 0.42))
_add_decision_arrow(ax, (0.48, 0.47), (0.49, 0.38), "no", (0.5, 0.42))
_add_decision_arrow(ax, (0.76, 0.47), (0.72, 0.34), "lower risk", (0.7, 0.4))
_add_decision_arrow(ax, (0.83, 0.47), (0.9, 0.34), "higher risk", (0.9, 0.4))

fig.tight_layout()
fig.show()

# %%
# Performance on a single lab trial
# ---------------------------------
# Below we apply the algorithm to a lab trial, where we extract a single
# walking bout.
#
# The reorientation algorithm expects sensor-frame input and returns body-frame
# output.

single_test = example_data.get_subset(
    cohort="HA", participant_id="001", test="Test11", trial="Trial1"
)

reference_wbs = single_test.reference_parameters_.wb_list
sampling_rate_hz = single_test.sampling_rate_hz

# Including only 1 WB as the example
start = reference_wbs.iloc[2]["start"]
end = reference_wbs.iloc[2]["end"]

imu_data = single_test.data.get("LowerBack")
imu_data = imu_data.reset_index(drop=True)

first_wb = imu_data.loc[start:end].copy()

# %%
# Introducing artificial misorientation
# -------------------------------------
# To demonstrate the algorithm, we artificially introduce a misorientation.
# Below we rotate the sensor frame by 180 degrees around the sensor z-axis
# (``is_down``).

first_wb = flip_dataset(first_wb, Rotation.from_euler("z", 180, degrees=True))

print(first_wb)

# %%
# Visualising the misoriented walking bout
# ----------------------------------------
# Plot the rotated bout before correction. Look at ``acc_x``: because the sensor
# is now upside down, gravity pulls ``acc_x`` near ``-9.81 m/s²`` instead of
# ``+9.81 m/s²``.

fig, ax = plt.subplots()

ax.plot(first_wb["acc_x"].to_numpy(), label="acc_x")
ax.plot(first_wb["acc_y"].to_numpy(), label="acc_y")
ax.plot(first_wb["acc_z"].to_numpy(), label="acc_z")

ax.legend()
fig.show()

# %%
# Applying the reorientation algorithm
# ------------------------------------
# Now run ``ReorientationMethodDM`` in ``trust_gravity`` mode on the upside-down
# bout. Watch the printed result fields: we expect ``family="is_down"``,
# ``correction_applied=True``, and a 180-degree rotation restoring the upright
# axes. For real recordings, pick ``trust_gravity`` or ``full`` using the
# decision tree above.

reoriented = ReorientationMethodDM(
    correction_mode="trust_gravity"
).detect_correct(first_wb, sampling_rate_hz=sampling_rate_hz)

print(f"\nDetected orientation family: {reoriented.result_.family}")
print(f"Correction applied: {reoriented.result_.correction_applied}")
print(f"Correction action: {reoriented.result_.correction_action}")

corrected = reoriented.corrected_data_

# %%
# Visualising the corrected walking bout
# --------------------------------------
# Read the corrected signal from ``corrected_data_``. Notice two changes in the
# plot below: ``acc_is`` is back near ``+9.81 m/s²``, and the columns have been
# renamed from sensor-frame axes (``acc_x``/``y``/``z``) to body-frame axes
# (``acc_is``/``ml``/``pa``).

fig, ax = plt.subplots()

ax.plot(corrected["acc_is"].to_numpy(), label="acc_is")
ax.plot(corrected["acc_ml"].to_numpy(), label="acc_ml")
ax.plot(corrected["acc_pa"].to_numpy(), label="acc_pa")

ax.legend()
fig.show()
