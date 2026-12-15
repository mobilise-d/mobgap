r"""
.. _example_weartime_detection:

Wear-Time Detection
===================

In real-world mobility studies, participants do not wear the sensor around the
clock. Before aggregating daily gait metrics, we need to know *when* the sensor
was actually worn and *how long* it was worn each day.

MobGap includes three wear-time detection approaches that all implement the same
:class:`~mobgap.weartime.base.BaseWeartimeDetector` interface, so you can swap
them freely inside :class:`~mobgap.weartime.pipeline.WtdEmulationPipeline`:

- :class:`~mobgap.weartime.WtdMegaritisSignal`: a signal-processing detector
  that works out of the box with no extra ML dependencies.
- :class:`~mobgap.weartime.xgboost.WtdMegaritisXGBoost`: an XGBoost classifier
  (install with ``uv add 'mobgap[weartime]'``) shipped with a pretrained model.
- :class:`~mobgap.weartime.cnn.WtdMegaritisCNN`: 1D CNN and CNN-LSTM models
  (install with ``uv add 'mobgap[weartime-nn]'`` on Python 3.11 or 3.12)
  shipped with pretrained weights.

Below, we run the four signal and ML configurations on the same recording and compare
their outputs side by side. To see how daily wear time fits into the full
Mobilise-D gait pipeline and weekly aggregation, see
:ref:`Combining wear-time detection with the full Mobilise-D pipeline <example_weartime_and_pipeline>`.

.. note::
    The pretrained models and default thresholds were developed on the SUSTAIN
    lower-back AX6 dataset. If you use different hardware, another sensor
    location, or a very different population, validate them on your own data
    and consider retraining (linked at the bottom of this example).
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tpcp
from mobgap.data import GaitDatasetFromData, LabExampleDataset
from mobgap.weartime import WtdMegaritisSignal
from mobgap.weartime.cnn import WtdMegaritisCNN
from mobgap.weartime.pipeline import WtdEmulationPipeline
from mobgap.weartime.xgboost import WtdMegaritisXGBoost

# %%
# .. _wear_time_orientation:
#
# Check sensor orientation before estimating wear time
# ----------------------------------------------------
# The signal-based, XGBoost, CNN and CNN-LSTM detectors all use specific
# body axes. You can only rely on their estimates when the sensor data
# are correctly oriented whenever the sensor is worn, including while
# sitting or sleeping. A detached sensor can move freely. Check how it
# was mounted again after each removal.
#
# Automatic reorientation in the gait pipeline corrects individual gait
# sequences. The wear-time detector still receives the original signal,
# even if you run it after the gait pipeline.
#
# If you suspect a mounting error, run :ref:`reorientation_method_dm`
# separately on detected gait sequences with ``correction_mode="full"``
# to check for front-to-back flips even when the sensor is upright.
# Inspect the results alongside the raw signals. If you can establish
# the rotation, manually correct the entire affected interval before
# running both pipelines. Otherwise, use independent wear-time measurements.
# The :ref:`AX6 example <ax6_wear_orientation>` walks through these steps.
#
# When the mounting protocol guarantees continuous wear
# -----------------------------------------------------
# Suppose you start recording after attaching the sensor and stop before
# removing it, and the mounting ensures it stays on throughout. You can
# explicitly select :class:`~mobgap.weartime.AssumeAlwaysWornWearTimeDetector`
# in the :ref:`multi-day example <example_weartime_and_pipeline>`:
#
# .. code-block:: python
#
#    from mobgap.weartime import AssumeAlwaysWornWearTimeDetector
#
#    wtd_detector = AssumeAlwaysWornWearTimeDetector()
#
# This detector counts every recorded sample as worn. It cannot detect removal.
# Split the recording by local day and keep the timezone-aware timestamps.
# Like the other detectors, it counts only the overlap with 07:00–22:00 local
# time toward waking wear time by default. You can therefore use the same gait
# pipeline and daily filters even if recording starts or ends partway through
# a day. For example, recording from 09:00 to 21:00 provides 12 waking hours
# and meets the multi-day example's daily minimum.
#
# The recording below contains a known non-wear gap, so we use detectors
# that estimate wear from the signal.

# %%
# Prepare a demo recording with a non-wear gap
# --------------------------------------------
# Our bundled lab trials are only a few minutes long and were worn the entire
# time, which makes it hard to see a wear-time detector in action. To create a
# more realistic test case that still runs in a few seconds, we repeat a single
# worn lab trial into two ~53-minute worn blocks and drop a 45-minute
# stationary block (resting gravity plus tiny sensor noise) in between.
#
# Keeping each block at least 45 minutes long gives both the coarse 60-minute
# macro window in ``WtdMegaritisSignal`` and the 5-second ML models room to
# resolve the transition. We wrap the result in ``GaitDatasetFromData`` so we
# can pass it straight into ``WtdEmulationPipeline``.
lab_trial = LabExampleDataset(
    reference_system="INDIP", reference_para_level="wb"
).get_subset(cohort="MS", participant_id="001", test="Test11", trial="Trial1")
sampling_rate_hz = lab_trial.sampling_rate_hz
worn_trial = lab_trial.data_ss.reset_index(drop=True)

rng = np.random.default_rng(42)
worn_block = pd.concat([worn_trial] * 14, ignore_index=True)  # ~53 min
nonwear_samples = int(45 * 60 * sampling_rate_hz)  # 45 min
rest_acc = worn_trial[["acc_x", "acc_y", "acc_z"]].median()
nonwear_block = pd.DataFrame(
    {
        "acc_x": rest_acc["acc_x"] + rng.normal(0, 0.005, nonwear_samples),
        "acc_y": rest_acc["acc_y"] + rng.normal(0, 0.005, nonwear_samples),
        "acc_z": rest_acc["acc_z"] + rng.normal(0, 0.005, nonwear_samples),
        "gyr_x": rng.normal(0, 0.01, nonwear_samples),
        "gyr_y": rng.normal(0, 0.01, nonwear_samples),
        "gyr_z": rng.normal(0, 0.01, nonwear_samples),
    }
)

combined = pd.concat([worn_block, nonwear_block, worn_block], ignore_index=True)
combined.index = pd.date_range(
    "2020-10-30 12:00:00", periods=len(combined), freq="10ms", tz="UTC"
)
nonwear_start_min = len(worn_block) / (sampling_rate_hz * 60)
nonwear_end_min = (len(worn_block) + nonwear_samples) / (sampling_rate_hz * 60)

recording = GaitDatasetFromData(
    {"demo_recording": {"LowerBack": combined}},
    sampling_rate_hz,
    _participant_metadata={"demo_recording": lab_trial.participant_metadata},
    _recording_metadata={"demo_recording": lab_trial.recording_metadata},
)[0]

# %%
# Load the pretrained detectors
# -----------------------------
# The ML detectors ship their pretrained SUSTAIN models via
# ``PredefinedParameters``. You load them just like any other MobGap algorithm
# preset, and you can swap any of them into ``WtdEmulationPipeline`` without
# touching the rest of your code.
detectors = {
    "Signal": WtdMegaritisSignal(),
    "XGBoost": WtdMegaritisXGBoost(
        **WtdMegaritisXGBoost.PredefinedParameters.sustain_weartime
    ),
    "CNN": WtdMegaritisCNN(
        **WtdMegaritisCNN.PredefinedParameters.sustain_weartime_cnn
    ),
    "CNN-LSTM": WtdMegaritisCNN(
        **WtdMegaritisCNN.PredefinedParameters.sustain_weartime_cnn_lstm
    ),
}

# %%
# Run all detectors with the same pipeline
# ----------------------------------------
# ``WtdEmulationPipeline`` converts sensor-frame data to the body frame and
# passes the sampling rate and timestamps to the detector. In the summary table
# below, check two things: the two ~53-minute worn blocks should yield around
# 106 minutes of total wear across 2 intervals, and notice the runtime gap
# between the signal, XGBoost, and neural detectors.
#
# .. tip::
#     When running ML wear-time detectors (XGBoost, CNN, CNN-LSTM) across many
#     recordings, disable ``tpcp`` runtime safety checks via
#     ``tpcp.set_config(runtime_safety_checks=False)`` after an initial smoke
#     test to avoid deep-copying and hashing the pretrained models on every
#     recording. See :ref:`Performance and Runtime Safety Checks <runtime_safety_checks>`
#     for details.
with tpcp.config_context(runtime_safety_checks=False):
    results = {
        name: WtdEmulationPipeline(detector).run(recording)
        for name, detector in detectors.items()
    }

summary = pd.DataFrame(
    {
        name: {
            "total_weartime_min": pipe.total_weartime_min_,
            "n_intervals": len(pipe.weartime_list_),
            "runtime_s": pipe.algo_.perf_["runtime_s"],
        }
        for name, pipe in results.items()
    }
).T
summary

# %%
# Inspecting the detected wear intervals
# --------------------------------------
# Every detector produces the same output format: ``weartime_list_`` gives the
# detected wear bouts as half-open ``[start, end)`` sample indices (plus local
# timestamps when the input has a timezone-aware index), alongside scalar
# totals in ``total_weartime_min_`` and ``total_weartime_during_waking_min_``.
results["XGBoost"].weartime_list_

# %%
# Compare the detectors visually
# ------------------------------
# Plot vertical acceleration (``acc_is``) with each detector's orange wear
# spans and the dashed black boundaries of the synthetic 45-minute non-wear gap.
#
# Look closely at the dashed vertical lines in each panel: ``WtdMegaritisSignal``
# steps a 60-minute macro window every 15 minutes, so its shaded boundaries stop
# on a coarse grid, while XGBoost, CNN, and CNN-LSTM classify 5-second windows
# and hug the transition lines tightly.
acc_is = results["Signal"].algo_.data["acc_is"].to_numpy()
step = 20  # Downsample only for faster plotting.
time_min = np.arange(0, len(acc_is), step) / (sampling_rate_hz * 60)

fig, axes = plt.subplots(
    len(results), 1, figsize=(12, 2.2 * len(results)), sharex=True, sharey=True
)
for ax, (name, pipe) in zip(axes, results.items()):
    ax.plot(time_min, acc_is[::step], label="acc_is", alpha=0.7, linewidth=0.7)
    ax.axvline(
        nonwear_start_min,
        color="black",
        linestyle="--",
        linewidth=1,
        label="injected non-wear bounds",
    )
    ax.axvline(nonwear_end_min, color="black", linestyle="--", linewidth=1)
    for i, (start, end) in enumerate(
        pipe.weartime_list_[["start", "end"]].itertuples(index=False)
    ):
        ax.axvspan(
            start / (sampling_rate_hz * 60),
            end / (sampling_rate_hz * 60),
            alpha=0.25,
            color="tab:orange",
            label="detected wear" if i == 0 else None,
        )
    ax.set_title(f"{name} ({pipe.total_weartime_min_:.2f} min detected)")
    ax.set_ylabel("Acc (m/s²)")
    ax.legend(loc="upper right", ncol=3, fontsize="small")

axes[-1].set_xlabel("Time (min)")
plt.tight_layout()
plt.show()

# %%
# Training your own models
# ------------------------
# If you need to train XGBoost, CNN, or CNN-LSTM on your own labeled dataset,
# use :class:`~mobgap.weartime.xgboost.WtdMegaritisXGBoostTrainer`,
# :class:`~mobgap.weartime.cnn.WtdMegaritisCNNTrainer`, and
# :class:`~mobgap.weartime.optimization.WearTimeOptunaSearch`.
#
# See the `training script on GitHub
# <https://github.com/mobilise-d/mobgap/blob/main/scripts/retrain_weartime_models/train.py>`_
# and its accompanying `setup README
# <https://github.com/mobilise-d/mobgap/blob/main/scripts/retrain_weartime_models/README.md>`_
# for a complete workflow covering hyperparameter search, refitting, and model
# export.
