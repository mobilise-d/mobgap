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

This example runs all packaged wear-time detectors on the same recording from
the bundled lab dataset and plots their detected wear intervals side by side.
The short lab trial demonstrates the API; real daily wear-time estimates require
day-long recordings. The packaged models and default parameters were tuned on
the SUSTAIN lower-back AX6 dataset and may need retraining or adjustment for
other sensor placements, hardware, or populations.
"""

import matplotlib.pyplot as plt
import pandas as pd
from mobgap.data import LabExampleDataset
from mobgap.weartime import WtdMegaritisSignal
from mobgap.weartime.cnn import WtdMegaritisCNN
from mobgap.weartime.pipeline import WtdEmulationPipeline
from mobgap.weartime.xgboost import WtdMegaritisXGBoost

# %%
# Load a single recording
# -----------------------
# Load one trial from the bundled lab dataset. ``WtdEmulationPipeline`` reads
# its sensor data, converts it to the body frame, and passes the sampling rate
# and timestamps to whichever detector is supplied.
recording = LabExampleDataset(
    reference_system="INDIP", reference_para_level="wb"
).get_subset(cohort="MS", participant_id="001", test="Test11", trial="Trial1")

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
# Plot the body-frame vertical acceleration alongside the detected wear
# intervals from each algorithm. This lab trial was worn throughout, so all
# detectors should mark the full recording as wear.
acc_is = results["Signal"].algo_.data["acc_is"].to_numpy()

fig, axes = plt.subplots(
    len(results), 1, figsize=(12, 2.2 * len(results)), sharex=True, sharey=True
)
for ax, (name, pipe) in zip(axes, results.items()):
    ax.plot(acc_is, label="acc_is", alpha=0.7)
    for i, (start, end) in enumerate(
        pipe.weartime_list_[["start", "end"]].itertuples(index=False)
    ):
        ax.axvspan(
            start,
            end,
            alpha=0.25,
            color="tab:orange",
            label="detected wear" if i == 0 else None,
        )
    ax.set_title(f"{name} ({pipe.total_weartime_min_:.2f} min)")
    ax.set_ylabel("Acc (m/s²)")
    ax.legend(loc="upper right")

axes[-1].set_xlabel("Sample")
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
