"""

.. _mobilised_aggregator_example:

DMO Aggregation
===============

This example shows how to use the :class:`.DmoAggregator` class to aggregate DMOs over multiple walking bouts.
"""

# %%
# Loading some example data
# -------------------------
# .. note :: This data is randomly generated and not physiologically meaningful. However, it has the same structure as
#    any other typical input dataset for the :class:`.DmoAggregator`.
#
# The input data for the aggregator is a :class:`pandas.DataFrame` with one row for every walking bout.
# The columns contain the DMO parameters estimated for each walking bout, such as duration, stride length, etc.

import pandas as pd
from mobgap import PROJECT_ROOT
from mobgap.aggregation import DmoAggregator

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
# Inspect the default summaries and duration bins
# -----------------------------------------------
# By default, :class:`.DmoAggregator` treats the input as a single recording.
# Here we want a row for each visit, participant and day, so we pass those
# index levels as ``groupby``.
from inspect import getsource
from pprint import pprint

agg = DmoAggregator(
    groupby=["visit_type", "participant_id", "measurement_date"]
)

# %%
# The default ``aggregations`` function builds a list of summaries from the
# available columns. For example, we have turn counts but no turning
# percentages in this dataset. Let's inspect the function and its output.
print(getsource(agg.aggregations))
pprint(agg.aggregations(data.columns))

# %%
# The aggregator calculates each summary for every duration bin. The lower
# bound is exclusive and the upper bound is inclusive. A missing bound
# leaves that end open. The ``wb_all`` bin includes every eligible bout.
pprint(agg.duration_bins)

# %%
# Aggregate walking bouts by day
# ------------------------------
# Pass the processed days from the recording metadata as ``expected_groups``.
# This keeps days with zero detected walking bouts in the output.
expected_groups = pd.MultiIndex.from_tuples(
    [("T1", 12345, "2023-01-01")],
    names=["visit_type", "participant_id", "measurement_date"],
)
agg.aggregate(data, wb_dmos_mask=data_mask, expected_groups=expected_groups)

# %%
# The result has one row for our single day. Each column identifies
# a duration bin, a measure and an aggregation.
agg_data = agg.aggregated_data_
agg_data

# %%
# Select Mobilise-D outcomes
# --------------------------
# Even with the defaults, the aggregator computes many more summaries than
# the original Mobilise-D analysis used. Technical validation and clinical
# relevance have not been established for every combination of measure,
# summary and duration bin. Choose outcomes appropriate for your population
# and research question.
#
# :data:`~mobgap.clinical_dmos.DMO_OUTCOME_SETS` provides one named selection.
# ``mobilised_clinical_validation_study`` selects the 26 outcomes in the Mobilise-D
# Clinical Validation Study (CVS) reference table. Apply the selection to
# the three-level columns before flattening them.
from mobgap.clinical_dmos import select_dmo_outcomes

original = agg_data.pipe(
    select_dmo_outcomes, "mobilised_clinical_validation_study"
)
original.T

# %%
# To match the short column names in the original Mobilise-D TVS and CVS
# results, convert the complete original selection. This also converts
# total walking time from seconds to minutes. If an input measure is
# missing, selection keeps the available outcomes, but conversion requires
# all 26 columns.
from mobgap.clinical_dmos import to_legacy_mobilised_format

daily_for_comparison = original.pipe(to_legacy_mobilised_format)
daily_for_comparison.T

# %%
# Average daily outcomes by week
# ---------------------------------
# For the weekly summary, we average the daily values for each participant.
# Our example only covers one day, so we can see the effect of rounding
# directly. We round counts to whole numbers and other measures to three
# decimal places.
weekly_agg = (
    daily_for_comparison.groupby("participant_id")
    .mean(numeric_only=True)
    .reset_index()
)
count_columns = weekly_agg.columns.str.endswith("_sum") & (
    weekly_agg.columns != "walkdur_all_sum"
)
weekly_agg.loc[:, count_columns] = weekly_agg.loc[:, count_columns].round()
weekly_agg = weekly_agg.round(3)
weekly_agg

# %%
# The bundled R reference reports daily results without the validity
# mask used here. To reproduce it, aggregate the original bouts without
# passing the mask and compare the daily values before weekly averaging.
# Convert stride lengths from metres to centimetres, express walking time
# in the same units and round to three decimal places. Quantiles can
# differ slightly between Python and R.

# %%
# Handling days without walking bouts
# -----------------------------------
# Suppose the same participant also had a second valid worn day (``2023-01-02``) that completed walking-bout detection
# with zero detected walking bouts.
# Because that day has no rows in ``data``, passing only the days present in ``data`` would drop it completely and bias
# downstream weekly averages upward.
#
# Passing a :class:`pandas.MultiIndex` (or :class:`pandas.Index` for a single ``groupby`` column) containing all
# processed, valid days via ``expected_groups`` keeps that day in the output. Check the ``2023-01-02`` row below:
# walking-bout counts, step/turn sums, and total walking duration are ``0``, while gait-quality metrics stay ``NaN``.
# If your metadata starts as a :class:`pandas.DataFrame`, convert the grouping columns with
# ``pd.MultiIndex.from_frame(...)`` (or pass ``df.index`` if already indexed by ``groupby``).
# Only include groups that completed processing and meet your eligibility criteria (such as wear-time requirements)
# so unprocessed or invalid days are not turned into zero-walking rows.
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
# We can calculate the same summary for every bin. The duration groups
# in the original Mobilise-D analysis overlap.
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
counts = agg_data.xs(("", "count"), level=["measure", "aggregation"], axis=1)
ranges = counts[["wb_0_10", "wb_10_30", "wb_30_60", "wb_60"]]
ranges.sum(axis=1) == counts["wb_all"]


# %%
# Extend the default summaries and duration bins
# ----------------------------------------------
# Suppose we want the interquartile range of walking speed, including for
# bouts longer than 10 and up to 60 seconds. We can extend both lists and
# keep the original aggregator unchanged. The function name becomes the
# aggregation label.
def iqr(values):
    return values.quantile(0.75) - values.quantile(0.25)


custom_agg = agg.clone().set_params(
    aggregations=[*agg.aggregations(data.columns), ("walking_speed_mps", iqr)],
    duration_bins=[*agg.duration_bins, ("wb_10_60", (10, 60))],
)
custom_data = custom_agg.aggregate(
    data, wb_dmos_mask=data_mask, expected_groups=expected_groups
).aggregated_data_
custom_data.xs(
    ("walking_speed_mps", "iqr"), level=["measure", "aggregation"], axis=1
)

# %%
# The new summary is available for every bin, and the new bin includes all
# the default summaries. For operations that use multiple input columns or
# return multiple values, see the :class:`~mobgap.utils.df_operations.CustomOperation`
# examples in the :ref:`walking-bout evaluation tutorial <gsd_evaluation_parameter>`.
