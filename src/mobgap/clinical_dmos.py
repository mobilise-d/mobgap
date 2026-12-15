"""Named selections of walking-bout outcomes.

The Mobilise-D Clinical Validation Study (CVS) selection follows the 26 outcome
columns in the bundled Mobilise-D R
reference table (``example_data/original_results/mobilised_aggregator/aggregation_test_reference.csv``).
As in `Table 2 of the mobgap paper <https://doi.org/10.3390/s26134294>`__,
it includes total turns and the number of bouts longer than 10 and up to 30 seconds.
These two counts are absent from the 24 outcomes in
`Table 3 of the aggregation recommendations <https://doi.org/10.1038/s41746-026-03222-z>`__.
The CVS export example drops that bout count (``wb_1030_sum``) before producing both daily and weekly tables.
Inclusion in the study does not establish clinical validity for every population or use.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from mobgap.utils.df_operations import select

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

Outcome = tuple[str, str, str]

_CVS_LEGACY_NAMES = {
    ("wb_all", "", "count"): "wb_all_sum",
    ("wb_all", "duration_s", "sum"): "walkdur_all_sum",
    ("wb_all", "n_raw_initial_contacts", "sum"): "wbsteps_all_sum",
    ("wb_all", "n_turns", "sum"): "turns_all_sum",
    ("wb_all", "duration_s", "median"): "wbdur_all_avg",
    ("wb_all", "duration_s", "p90"): "wbdur_all_p90",
    ("wb_all", "duration_s", "cv"): "wbdur_all_var",
    ("wb_all", "cadence_spm", "mean"): "cadence_all_avg",
    ("wb_all", "stride_duration_s", "mean"): "strdur_all_avg",
    ("wb_all", "cadence_spm", "cv"): "cadence_all_var",
    ("wb_all", "stride_duration_s", "cv"): "strdur_all_var",
    ("wb_10_30", "", "count"): "wb_1030_sum",
    ("wb_10_30", "walking_speed_mps", "mean"): "ws_1030_avg",
    ("wb_10_30", "stride_length_m", "mean"): "strlen_1030_avg",
    ("wb_10", "", "count"): "wb_10_sum",
    ("wb_10", "walking_speed_mps", "p90"): "ws_10_p90",
    ("wb_30", "", "count"): "wb_30_sum",
    ("wb_30", "walking_speed_mps", "mean"): "ws_30_avg",
    ("wb_30", "stride_length_m", "mean"): "strlen_30_avg",
    ("wb_30", "cadence_spm", "mean"): "cadence_30_avg",
    ("wb_30", "stride_duration_s", "mean"): "strdur_30_avg",
    ("wb_30", "walking_speed_mps", "p90"): "ws_30_p90",
    ("wb_30", "cadence_spm", "p90"): "cadence_30_p90",
    ("wb_30", "walking_speed_mps", "cv"): "ws_30_var",
    ("wb_30", "stride_length_m", "cv"): "strlen_30_var",
    ("wb_60", "", "count"): "wb_60_sum",
}

DMO_OUTCOME_SETS: Final = MappingProxyType({"mobilised_clinical_validation_study": tuple(_CVS_LEGACY_NAMES)})


def select_dmo_outcomes(df: pd.DataFrame, outcomes: str | Sequence[Outcome]) -> pd.DataFrame:
    """Select available outcomes in input order by set name or explicit column tuples.

    Use ``"mobilised_clinical_validation_study"`` for the 26 outcomes in the Mobilise-D
    Clinical Validation Study reference table. Pass explicit column tuples for a custom selection.
    Supply the three-level columns from DmoAggregator before flattening.
    Missing measures are skipped so partial recordings retain their available outcomes.
    """
    if df.columns.nlevels != 3:
        raise ValueError("Expected three column levels (duration_bin, measure, aggregation).")
    return select(df, DMO_OUTCOME_SETS[outcomes] if isinstance(outcomes, str) else outcomes)


def to_legacy_mobilised_format(df: pd.DataFrame) -> pd.DataFrame:
    """Convert exactly the original outcome set to the short MobilisedAggregator names.

    Select ``mobilised_clinical_validation_study`` first. All outcomes must occur exactly once.
    Total walking duration is converted to minutes. Stride length stays in metres,
    coefficients of variation are ratios and values remain unrounded, as in mobgap.
    """
    if not df.columns.is_unique or set(df.columns) != set(_CVS_LEGACY_NAMES):
        raise ValueError("Expected exactly the mobilised_clinical_validation_study outcomes, each once.")
    result = df.loc[:, list(_CVS_LEGACY_NAMES)].set_axis(list(_CVS_LEGACY_NAMES.values()), axis=1)
    result["walkdur_all_sum"] = result["walkdur_all_sum"] / 60
    return result


__all__ = ["DMO_OUTCOME_SETS", "select_dmo_outcomes", "to_legacy_mobilised_format"]
