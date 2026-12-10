r"""
.. _example_weartime_detection:

Wear-time detection with signal and ML detectors
================================================

MobGap provides three wear-time detector families that share the same
:class:`~mobgap.weartime.base.BaseWeartimeDetector` interface and can be used
interchangeably with :class:`~mobgap.weartime.pipeline.WtdEmulationPipeline`:

- :class:`~mobgap.weartime.WtdMegaritisSignal`: signal-based detector (no extra
  ML dependencies required).
- :class:`~mobgap.weartime.xgboost.WtdMegaritisXGBoost`: XGBoost detector
  (requires the ``weartime`` extra) with a packaged pretrained SUSTAIN model.
- :class:`~mobgap.weartime.cnn.WtdMegaritisCNN`: 1D CNN and CNN-LSTM detectors
  (requires the ``weartime-nn`` extra on Python 3.11 or 3.12) with packaged
  pretrained SUSTAIN models.

This example builds a ~2.5-hour demonstration recording by repeating a worn lab
trial around an injected 45-minute synthetic stationary non-wear segment, runs
all packaged detectors through the same pipeline, and compares their detected
wear intervals side by side. The packaged models and default parameters were
tuned on the SUSTAIN lower-back AX6 dataset and may need retraining or
adjustment for other sensor placements, hardware, or populations.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mobgap.data import GaitDatasetFromData, LabExampleDataset
from mobgap.weartime import WtdMegaritisSignal
from mobgap.weartime.cnn import WtdMegaritisCNN
from mobgap.weartime.pipeline import WtdEmulationPipeline
from mobgap.weartime.xgboost import WtdMegaritisXGBoost

# %%
# Build a demonstration recording with a synthetic non-wear gap
# -------------------------------------------------------------
# The bundled lab trials are short and worn throughout. To make wear vs.
# non-wear behavior visible for both macro-window (60 min) and 5-second ML
# detectors, we repeat one lab trial into two ~53-minute worn segments separated
# by a 45-minute stationary non-wear segment (constant resting gravity plus
# realistic sensor noise) and wrap it in ``GaitDatasetFromData``.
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
# Configure all wear-time detectors
# ---------------------------------
# Pretrained XGBoost, CNN, and CNN-LSTM models are exposed through each
# detector's ``PredefinedParameters``. Because all detectors share the same
# interface, they can be swapped in ``WtdEmulationPipeline`` without changing
# downstream code.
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
# Run all detectors through the same pipeline
# -------------------------------------------
# ``WtdEmulationPipeline`` converts the sensor data to the body frame and
# passes the sampling rate and timestamps to whichever detector is supplied.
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
# Each executed pipeline exposes ``weartime_list_`` with half-open
# ``[start, end)`` sample indices relative to the recording start, as well as
# ``total_weartime_min_`` and ``total_weartime_during_waking_min_``.
results["XGBoost"].weartime_list_

# %%
# Compare detected wear intervals
# -------------------------------
# All four detectors separate the two worn periods from the injected 45-minute
# stationary gap (dashed lines). Notice how ``WtdMegaritisSignal`` resolves
# boundaries on its 60-minute / 15-minute macro-window grid, whereas the ML
# detectors track the 5-second transitions closely.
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
# Training your own wear-time models
# ----------------------------------
# If you need to retrain the XGBoost, CNN, or CNN-LSTM detectors on your own
# labeled dataset, use
# :class:`~mobgap.weartime.xgboost.WtdMegaritisXGBoostTrainer`,
# :class:`~mobgap.weartime.cnn.WtdMegaritisCNNTrainer`, and
# :class:`~mobgap.weartime.optimization.WearTimeOptunaSearch`.
#
# For a complete end-to-end training and hyperparameter-optimization workflow
# (including model export), see the `wear-time model training script on GitHub
# <https://github.com/mobilise-d/mobgap/blob/main/scripts/retrain_weartime_models/train.py>`_.
