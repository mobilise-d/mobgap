"""
.. _timing_mobilised_pipeline:

Timing a Mobilise-D pipeline
============================

We'll measure how long it takes to process one recording and then look
inside the pipeline. Gait sequence detection runs once on the recording.
Initial contact detection runs separately on each gait sequence, so we
can compare its runtime across sequences.

Time the complete run
---------------------
We'll use a long walking test from the bundled lab dataset. The first run
can include loading data and compiling numerical functions. We'll run it
once before measuring to see what a repeat run costs. If you're interested
in the first run, leave out the warm-up.
"""

from mobgap.data import LabExampleDataset
from mobgap.pipeline import MobilisedPipelineHealthy
from tpcp.misc import measure_time

recording = LabExampleDataset().get_subset(cohort="HA", test="Test11")[0]
pipeline = MobilisedPipelineHealthy()
_ = pipeline.reset().safe_run(recording)

# %%
# Read the elapsed seconds after leaving the block. The timer includes
# everything inside it, so we prepare a fresh pipeline before starting it.
gait = pipeline.reset()
with measure_time() as elapsed:
    gait.safe_run(recording)

elapsed["runtime_s"]

# %%
# Time individual algorithms
# --------------------------
# Pass the classes whose actions you want to measure to
# ``tpcp.time_action_methods``. This also captures calls on the fresh
# detector instances the pipeline creates for each sequence.
import pandas as pd
from mobgap.gait_sequences import GsdIluz
from mobgap.initial_contacts import IcdIonescu
from tpcp import time_action_methods

with time_action_methods(
    MobilisedPipelineHealthy, GsdIluz, IcdIonescu
) as calls:
    measured = pipeline.reset().safe_run(recording)

timings = pd.DataFrame(calls)
timings[["class_name", "method_name", "runtime_s", "context"]]

# %%
# Find the slowest initial contact detection
# ------------------------------------------
# Each row records a completed call. The context identifies the gait
# sequence and its start and end samples. Compare the slowest call with
# the corresponding interval in the gait sequence table.
contacts = timings.loc[timings["class_name"] == "IcdIonescu"]
slowest = contacts.loc[contacts["runtime_s"].idxmax()]
print(slowest["context"])
print(f"Initial contact detection took {slowest['runtime_s']:.4f} s")

# %%
measured.gs_list_[["start", "end"]]

# %%
# Compare the number of calls and time spent in each method
# ---------------------------------------------------------
# Look for one ``GsdIluz.detect`` call and one ``IcdIonescu.detect`` call
# per gait sequence. The sum for the latter covers all sequences.
summary = timings.groupby(["class_name", "method_name"])["runtime_s"].agg(
    ["count", "sum", "mean"]
)
summary

# %%
# The rows overlap. The pipeline's ``safe_run`` includes ``run``, which in
# turn includes both detectors. Adding all rows would count the same time
# more than once. Use the first timer for the total and this breakdown
# to decide which step to investigate.
#
# The gallery disables :ref:`runtime_safety_checks`. A fresh tpcp session
# enables them by default. Keep this setting the same when comparing
# runs. For an example that times several days, see
# :ref:`sphx_glr_auto_examples_pipeline__06_multi_day_ax6_no_exc.py`.
