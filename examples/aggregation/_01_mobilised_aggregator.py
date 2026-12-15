"""

.. _mobilised_aggregator_example:

Mobilised Aggregator
====================

This example shows how to use the :class:`.MobilisedAggregator` class to aggregate DMOs over multiple walking bouts.
"""

# %%
# Loading some example data
# -------------------------
# .. note :: This data is randomly generated and not physiologically meaningful. However, it has the same structure as
#    any other typical input dataset for the :class:`.MobilisedAggregator`.
#
# The input data for the aggregator is a :class:`pandas.DataFrame` with one row for every walking bout.
# The columns contain the DMO parameters estimated for each walking bout, such as duration, stride length, etc.

import pandas as pd
from mobgap import PROJECT_ROOT
from mobgap.aggregation import MobilisedAggregator

DATA_PATH = PROJECT_ROOT / "example_data/original_results/mobilised_aggregator"

data = (
    pd.read_csv(DATA_PATH / "aggregation_test_input.csv", index_col=0)
    .set_index(["visit_type", "participant_id", "measurement_date", "wb_id"])
    .rename(columns={"n_steps": "n_raw_initial_contacts"})
)
data.head()

# %%
# Furthermore, the aggregator allows to provide a data mask, which is a boolean :class:`pandas.DataFrame` with the same
# dimensions as the input data.
# The data mask indicates which DMOs of the input data should be used for the aggregation (marked as True) and which
# should be ignored (marked as False).
#
# For this example, we create this mask by applying the "standard" thresholds from Mobilise-D to the data.
# To learn more about this see the example :ref:`threshold_check example <threshold_check_example>`.
#
# .. note :: It is only possible to use the ``apply_thresholds`` function here, as all the example data is from the same
#    participant.
#    As some thresholds are cohort or height specific, you would have to apply the thresholds for each participant data
#    separately.
from mobgap.aggregation import apply_thresholds, get_mobilised_dmo_thresholds

thresholds = get_mobilised_dmo_thresholds()
# Note: The height is "artificially" set to 1.75m, as the example data does not contain this information.
data_mask = apply_thresholds(
    data,
    thresholds,
    cohort="HA",
    height_m=1.75,
    measurement_condition="free_living",
)

# %%
# Performing the aggregation
# --------------------------
# The :class:`.MobilisedAggregator` is now used to aggregate the input data over several walking bouts, e.g., over all
# walking bouts from one participant, or over all walking bouts per participant and day, week, or other criteria.
# The data is grouped using additional columns in the input data, which are not used for the aggregation itself.
# In this example, the data is grouped by visit (``visit_type``), participant (``participant_id``), and day
# (``measurement_date``).
#
# When aggregating across multiple recordings or days with ``groupby`` set, ``expected_groups`` must be provided with
# all processed, eligible groups (for example, valid worn days derived from your wear-time or recording metadata).
# This guarantees that processed days with zero detected walking bouts are preserved in the aggregated output instead
# of disappearing silently.
expected_groups = pd.MultiIndex.from_tuples(
    [("T1", 12345, "2023-01-01")],
    names=["visit_type", "participant_id", "measurement_date"],
)
agg = MobilisedAggregator(
    **dict(
        MobilisedAggregator.PredefinedParameters.cvs_dmo_data,
        use_original_names=False,
    )
)
agg.aggregate(data, wb_dmos_mask=data_mask, expected_groups=expected_groups)

# %%
# The resulting :class:`pandas.DataFrame` containing the aggregated data contains one row for every group.
# In this case, there is only one participant and day, so the resulting dataframe contains only one row.
agg_data = agg.aggregated_data_
agg_data

# %%
# Handling days without walking bouts
# -----------------------------------
# Suppose the same participant also had a second valid worn day (``2023-01-02``) that completed walking-bout detection
# with zero detected walking bouts.
# Because that day has no rows in ``data``, passing only the days present in ``data`` would drop it completely and bias
# downstream weekly averages upward.
#
# Passing a :class:`pandas.MultiIndex` (or :class:`pandas.Index` for a single ``groupby`` column) containing all
# processed, valid days via ``expected_groups`` retains that day with ``0`` for all walking-bout counts, step/turn
# sums, and total walking duration, while leaving gait-quality metrics as ``NaN``.
# If your metadata starts as a :class:`pandas.DataFrame`, convert the grouping columns with
# ``pd.MultiIndex.from_frame(...)`` (or pass ``df.index`` if already indexed by ``groupby``).
# Only include groups that actually completed processing and meet your study's eligibility criteria (e.g., wear-time
# requirements) so unprocessed or invalid days are not turned into zero-walking rows.
expected_days = pd.MultiIndex.from_tuples(
    [("T1", 12345, "2023-01-01"), ("T1", 12345, "2023-01-02")],
    names=["visit_type", "participant_id", "measurement_date"],
)
agg_with_zero_wb_day = agg.reset().aggregate(
    data, wb_dmos_mask=data_mask, expected_groups=expected_days
)
agg_with_zero_wb_day.aggregated_data_

# %%
# Comparing duration groups
# -------------------------
# The aggregator reports different measures depending on WB duration.
# For example, we count even very short bouts when describing how much
# someone walks. For walking speed, the `Mobilise-D technical validation
# <https://doi.org/10.1038/s41598-024-51766-5>`__ found smaller estimation
# errors for longer bouts.
#
# If you want to compare your results with the `original Mobilise-D analysis
# <https://doi.org/10.1007/s41999-025-01391-w>`__, use the following groups.
#
# - All WBs (``wb_all``)
# - WBs longer than 10 and up to 30 seconds (``wb_10_30``)
# - WBs longer than 10 seconds (``wb_10``)
# - WBs longer than 30 seconds (``wb_30``)
# - WBs longer than 60 seconds (``wb_60``)
#
# These groups overlap. If we want a complete breakdown of how many bouts
# fall into each duration range, we need two more groups. For completeness,
# mobgap also reports WBs up to 10 seconds (``wb_0_10``) and WBs longer
# than 30 and up to 60 seconds (``wb_30_60``). These additional groups
# have not been validated for deriving clinically relevant outcomes.
#
# Let's select four groups so that each WB contributes to exactly one count.
counts = agg_data[
    ["wb_0_10__count", "wb_10_30__count", "wb_30_60__count", "wb_60__count"]
]
counts.T

# %%
# The counts add up to the total number of WBs. Including the groups for
# WBs longer than 10 or 30 seconds as well would count some bouts twice.
counts.sum(axis=1) == agg_data["wb_all__count"]

# %%
# Comparison with the R aggregation script
# ----------------------------------------
# To compare our results with the original Mobilise-D R script, we first
# leave out the two additional duration groups. We keep the full daily
# results in ``agg_data`` for our own analyses.
extra_groups = ("wb_0_10__", "wb_30_60__")
daily_for_comparison = agg_data.loc[
    :, ~agg_data.columns.str.startswith(extra_groups)
]

# %%
# For the weekly summary, we average the daily values for each participant.
# Our example only covers one day, so we can see the effect of rounding
# directly. We round counts to whole numbers and other measures to three
# decimal places.
weekly_agg = (
    daily_for_comparison.groupby("participant_id")
    .mean(numeric_only=True)
    .reset_index()
)
count_columns = weekly_agg.columns.str.endswith(("__count", "__sum"))
weekly_agg.loc[:, count_columns] = weekly_agg.loc[:, count_columns].round()
weekly_agg = weekly_agg.round(3)
weekly_agg

# %%
# We've kept the mobgap units here. The R reference file shipped with this
# example reports mean stride lengths in centimeters and total walking time
# in hours. If you compare the values directly, make sure you also apply
# the same validity mask on both sides. Quantiles can differ slightly
# between Python and R.
