import typing
import warnings
from types import MappingProxyType
from typing import Final, Self, Unpack

import numpy as np
import pandas as pd
from tpcp import cf
from tpcp.misc import iter_with_warning_error_context, set_defaults

from mobgap.aggregation.base import BaseAggregator, base_aggregator_docfiller


def _custom_quantile(x: pd.Series) -> float:
    """Calculate the 90th percentile of the passed data."""
    if x.isna().all():
        return np.nan
    return np.nanpercentile(x, 90)

def _custom_quantile_10(x: pd.Series) -> float:
    """Calculate the 10th percentile of the passed data (required for the SDMOs)."""
    if x.isna().all():
        return np.nan
    return np.nanpercentile(x, 10)


def _coefficient_of_variation(x: pd.Series) -> float:
    """Calculate variation of the passed data."""
    return x.std() / x.mean()


class SDMOAggregator(BaseAggregator):
    """Implementation of the aggregations used for the signal-based digital mobility outcomes.

    This aggregator automatically detects all columns in the input DataFrame (except `duration_s` and `groupby` columns)
    and computes a predefined set of statistics (mean, 90th/10th percentile, coefficient of variation) for each of the
    default filter groups (all WBs and WBs 10‑30s, >10s, >30s, >60s).

    Depending on available columns in the input data, calculated parameters will be added to a distinct column
    in the aggregated data.

    If no ``duration_filters`` is provided, only the "all"-parameters without duration filter will be calculated.

    Similar to the ``MobilisedAggregator``, the aggregation parameters are calculated for every unique group of the
    ``groupby``. Per default, one set of aggregation results is calculated per participant and recording date.
    This can however be adapted by passing a different list of ``groupby``.

    Here, due to the large number of SDMOs, original names are not provided as in the primary DMOs in
    ``MobilisedAggregator``, but, the same naming convention is followed. For example, ``all__RMS_acc_is__p90``
    refers to the 90th percentile of root mean square acceleration (RMS_acc) in the  vertical (``is``) in all WBs.


    Parameters
    ----------
    groupby
        A list of columns to group the data by. Based on the resulting groups, the aggregations are calculated.
        Possible groupings are e.g. by participant, recording date, or trial.
        To generate daily aggregations (the default), the ``groupby`` should contain the columns "subject_code"
        and "visit_date".
    duration_filters
        Duration groups. If not provided, uses the default groups.
    metrics
        Definition of metrics to compute for each column. If not provided, uses the defaults provided in
        `PredefinedParameters`.
    unique_wb_id_column
        The name of the column (or index level) containing a unique identifier for every walking bout.
        The id does not have to be unique globally, but only within the groups defined by ``groupby``.
        Aka ``wb_sdmos.reset_index().set_index([*groupby, unique_wb_id_column]).index.is_unique`` must be ``True``.

    Other Parameters
    ----------------
    %(other_parameters)s
    wb_sdmos_mask
        A boolean DataFrame with the same shape the ``wb_sdmos`` indicating the validity of every measure.
        See ``MobilisedAggregator`` for more details.
        For the signal-based DMOs, it is unlikely that this parameter will be set, so it defaults to None, meaning
        that no masking will be performed. However, to align this with the main aggregator and allow flexibility,
        this parameter is defined.

    Attributes
    ----------
    %(aggregated_data_)s
    filtered_wb_sdmos_
        An updated version of ``wb_sdmos`` with the implausible entries removed based on ``wb_sdmos_mask``.
        ``filtered_wb_sdmos_`` will have the groupby columns and the ``unique_wb_id_column`` set as index.
    """
    groupby: typing.Optional[typing.Sequence[str]]
    wb_sdmos_mask: pd.DataFrame
    filtered_wb_sdmos_: pd.DataFrame

    class PredefinedParameters:
        cvs_dmo_data: Final = MappingProxyType(
            {
                "groupby": ["visit_type", "participant_id", "measurement_date"],
                "unique_wb_id_column": "wb_id",
                "duration_filters": {
                    "all": (0, np.inf),
                    "wb_10_30": (10, 30),
                    "wb_10": (10, np.inf),
                    "wb_30": (30, np.inf),
                    "wb_60": (60, np.inf),
                },
                "metrics": {
                    "avg": "mean",
                    "median": "median",
                    "var": _coefficient_of_variation,
                    "p10": _custom_quantile_10,
                    "p90": _custom_quantile,
                }
            }
        )

        single_recording: Final = MappingProxyType(
            {
                "groupby": None,
                "unique_wb_id_column": "wb_id",
                "duration_filters": {
                    "wb_all": (0, np.inf),
                    "wb_10_30": (10, 30),
                    "wb_10": (10, np.inf),
                    "wb_30": (30, np.inf),
                    "wb_60": (60, np.inf),
                },
                "metrics": {
                    "avg": "mean",
                    "median": "median",
                    "var": _coefficient_of_variation,
                    "p10": _custom_quantile_10,
                    "p90": _custom_quantile,
                }
            }
        )

    @set_defaults(**{k: cf(v) for k, v in PredefinedParameters.single_recording.items()})
    def __init__(
        self,
        groupby: typing.Optional[typing.Sequence[str]],
        *,
        duration_filters: typing.Optional[dict[str, tuple[float, float]]],
        metrics: typing.Optional[dict[str, typing.Callable]],
        unique_wb_id_column: str,
    ) -> None:
        self.groupby = groupby
        self.duration_filters = duration_filters
        self.metrics = metrics
        self.unique_wb_id_column = unique_wb_id_column

    @base_aggregator_docfiller
    def aggregate(
        self,
        wb_sdmos: pd.DataFrame,
        *,
        wb_sdmos_mask: typing.Union[pd.DataFrame, None] = None,
        **_: Unpack[dict[str, typing.Any]],
    ) -> Self:
        """%(aggregate_short)s.

        Parameters
        ----------
        %(aggregate_para)s
        wb_sdmos_mask
            A boolean DataFrame with the same shape the ``wb_sdmos`` indicating the validity of every measure.
            If the DataFrame contains a ``NaN`` value, this is interpreted as ``True``, assuming no checks were applied
            to this value and the corresponding measure is regarded as plausible.

        %(aggregate_return)s
        """
        self.wb_sdmos = wb_sdmos
        self.wb_sdmos_mask = wb_sdmos_mask
        groupby = self.groupby if self.groupby is None else list(self.groupby)
        duration_col = "duration_s"

        # select columns to aggregate, except duration_col and groupby
        exclude_cols = {duration_col}
        if groupby:
            # filter any groupby col in the index
            exclude_cols.update([c for c in groupby if c in wb_sdmos.columns])
        value_cols = [c for c in wb_sdmos.columns if c not in exclude_cols]

        if not value_cols:
            warnings.warn(
                f"No valid columns to aggregate found after excluding {exclude_cols}.",
                stacklevel=2,
            )
            self.aggregated_data_ = pd.DataFrame()
            return self

        if groupby and not all(col in wb_sdmos.reset_index().columns for col in groupby):
            raise ValueError(f"Not all groupby columns {groupby} found in the passed dataframe.")

        data_correct_index = (
            wb_sdmos.reset_index()
            .set_index([*(groupby or []), self.unique_wb_id_column])
            .sort_index()
        )

        if not data_correct_index.index.is_unique:
            raise ValueError(
                f"The passed data contains multiple entries for the same groupby columns {groupby}. "
                "Make sure that the passed data in `unique_wb_id_column` is unique for every groupby "
                "column combination."
            )

        if wb_sdmos_mask is not None:
            wb_sdmos_mask = (
                wb_sdmos_mask.fillna(True)
                .reset_index()
                .set_index([*(groupby or []), self.unique_wb_id_column])
                .sort_index()
                .astype(bool)
            )
            if not data_correct_index.index.equals(wb_sdmos_mask.index):
                raise ValueError(
                    "The data mask seems to be missing some data indices. "
                    "`wb_sdmos_mask` must have exactly the same indices as `wb_sdmos` after grouping."
                )

            # We remove all individual elements from the data that are flagged as implausible in the data mask.
            self.filtered_wb_sdmos_ = data_correct_index.where(wb_sdmos_mask)
            # implausible bout duration
            if duration_col in data_correct_index.columns and duration_col in wb_sdmos_mask.columns:
                # If the duration is implausible, we need to remove the whole walking bout
                self.filtered_wb_sdmos_ = self.filtered_wb_sdmos_.where(wb_sdmos_mask[duration_col])
            # for the other columns (SDMOs)
            cols_to_check = wb_sdmos_mask.columns.intersection(value_cols)
            combined_mask = wb_sdmos_mask[cols_to_check].all(axis=1)
            self.filtered_wb_sdmos_ = self.filtered_wb_sdmos_.loc[combined_mask]
        else:
            self.filtered_wb_sdmos_ = data_correct_index.copy()

        # select filters and aggregations
        # Resulting column names: f"{group_name}__{col}__{metric_name}" following the convention for the primary DMOs
        filters_and_aggs = []
        for group_name, (low, high) in self.duration_filters.items():
            if low == 0 and np.isinf(high):
                query = None
            elif np.isinf(high):
                query = f"{duration_col} >= {low}"
            else:
                query = f"{duration_col} >= {low} & {duration_col} < {high}"
            agg_dict = {}
            for col in value_cols:
                for metric_name, func in self.metrics.items():
                    agg_dict[f"{group_name}__{col}__{metric_name}"] = (col, func)
            filters_and_aggs.append((query, agg_dict))

        # apply aggregations
        aggregated_results = []
        for query, agg in filters_and_aggs:
            internal_filtered = self.filtered_wb_sdmos_
            if query is not None:
                internal_filtered = internal_filtered.query(query)
            if groupby:
                grouped = internal_filtered.groupby(groupby)
            else:
                # "all_wbs" index is assigned to match the aggregated data of the MobilisedAggregator
                grouped = internal_filtered.groupby(pd.Series("all_wbs", index=internal_filtered.index))
            aggregated_results.append(grouped.agg(**agg))
        self.aggregated_data_ = pd.concat(aggregated_results, axis=1)
        return self


@base_aggregator_docfiller
class MobilisedAggregator(BaseAggregator):
    """Aggregate digital mobility outcomes by walking bout duration.

    If a duration group contains no bouts, its count is zero and its gait measures are missing.

    The following list gives the short and descriptive names for each measure.

    - All walking bout [parameters with "all"], available parameters:

      - Duration of all walking bouts in h ["walkdur_all_sum"/"total_walking_duration_h]
      - Number of raw initial contacts in all walking bouts ["wbsteps_all_sum"/"wb_all__n_raw_initial_contacts__sum"]
      - Total number of turns across walking bouts [``turns_all_sum``/``wb_all__n_turns__sum``].
        The aggregator sums the supplied ``n_turns`` values. The Mobilise-D pipelines count a turn only when
        a final walking bout fully contains it (``wb_start <= turn_start`` and ``turn_end <= wb_end``).
        Only the first bout that fully contains the turn receives the count.
      - Sum of ``n_overlapping_turns`` [``overlapping_turns_all_sum``/``wb_all__n_overlapping_turns__sum``].
        Each bout counts all detected turns that overlap it for a positive duration, including fully contained
        turns. A turn spanning two bouts contributes twice. Touching only at an endpoint does not count.
      - Percentage of total walking time spent turning [``turning_all_pct``/``wb_all__turning_percentage``].
        The aggregator converts each bout's ``turning_percentage`` back to seconds using ``duration_s``.
        It adds up the seconds spent turning across all eligible bouts, divides by their total walking time
        in seconds and multiplies by 100. For example, 5 seconds of turning in a 10-second bout and 9 seconds
        in a 90-second bout give 14 seconds of turning in 100 seconds of walking (14%%).
        The pipelines count only the part of each turn inside the bout and count overlapping time once per bout.
        Bouts with missing or masked percentages or nonpositive durations are excluded from both totals.
        Without eligible walking time the result is missing.
        If bouts overlap, shared seconds contribute once per bout to walking time and, where applicable,
        to turning time. The overlapping-turn sum and overall turning percentage are mobgap extensions
        in both naming modes.
      - Number of walking bouts ["wb_all_sum"/"wb_all__count"]
      - Median duration of walking bouts in s ["wbdur_all_avg"/"wb_all__duration_s__avg"]
      - 90th percentile of duration of walking bouts in s ["wbdur_all_max"/"wb_all__duration_s__max"
      - Coefficient of variation in walking bout duration in s ["wbdur_all_var"/"wb_all__duration_s__var"]
      - Average cadence of walking bouts in steps/min ["cadence_all_avg"/"wb_all__cadence_spm__avg"]
      - Average stride duration of walking bouts in s ["strdur_all_avg"/"wb_all__stride_duration_s__avg"]
      - Coefficient of variation in cadence of walking bouts in steps/min ["cadence_all_var"/"wb_all__cadence_spm__var"]
      - Coefficient of variation in stride duration of walking bouts in s
        ["strdur_all_var"/"wb_all__stride_duration_s__var"]

    - Walking bouts up to and including 10 seconds (additional group):

      - Number of walking bouts [``wb_010_sum``/``wb_0_10__count``]
      - Mean walking speed in m/s [``ws_010_avg``/``wb_0_10__walking_speed_mps__avg``]
      - Mean stride length in m [``strlen_010_avg``/``wb_0_10__stride_length_m__avg``]

    - Walking bouts with duration longer than 10 and up to 30 seconds [parameters with "1030"], available parameters:

      - Number of walking bouts ["wb_1030_sum"/"wb_10_30__count"]
      - Average stride speed of walking bouts in m/s ["ws_1030_avg"/"wb_10_30__walking_speed_mps__avg"]
      - Average stride length of walking bouts in cm ["strlen_1030_avg"/"wb_10_30__stride_length_m__avg"]

    - Walking bouts with duration longer than 10 seconds [parameters with "10"], available parameters:

      - Number of walking bouts ["wb_10_sum"/"wb_10__count"]
      - 90th percentile of stride speed of walking bouts in m/s ["ws_10_max"/"wb_10__walking_speed_mps__max"]

    - Walking bouts with duration longer than 30 seconds [parameters with "30"], available parameters:

      - Number of walking bouts ["wb_30_sum"/"wb_30__count"]
      - Average stride speed of walking bouts in m/s ["ws_30_avg"/"wb_30__walking_speed_mps__avg"]
      - Average stride length of walking bouts in cm ["strlen_30_avg"/"wb_30__stride_length_m__avg"]
      - Average cadence of walking bouts in steps/min ["cadence_30_avg"/"wb_30__cadence_spm__avg"]
      - Average stride duration of walking bouts in s ["strdur_30_avg"/"wb_30__stride_duration_s__avg"]
      - 90th percentile of stride speed of walking bouts in m/s ["ws_30_max"/"wb_30__walking_speed_mps__max"]
      - 90th percentile of cadence of walking bouts in steeps/min ["cadence_30_max"/"wb_30__cadence_spm__max"]
      - Coefficient of variation in stride speed of walking bouts in m/s ["ws_30_var"/"wb_30__walking_speed_mps__var"]
      - Coefficient of variation in stride length of walking bouts in cm ["strlen_30_var"/"wb_30__stride_length_m__var"]

    - Walking bouts longer than 30 and up to 60 seconds (additional group):

      - Number of walking bouts [``wb_3060_sum``/``wb_30_60__count``]
      - Mean walking speed in m/s [``ws_3060_avg``/``wb_30_60__walking_speed_mps__avg``]
      - Mean stride length in m [``strlen_3060_avg``/``wb_30_60__stride_length_m__avg``]

    - Walking bouts with duration longer than 60 seconds [parameters with "60"], available parameters:

      - Number of walking bouts ["wb_60_sum"/"wb_60__count"]

    Every of the above-mentioned parameters will be added to a distinct column in the aggregated data.
    Which of the parameters are calculated depends on the columns available in the input data. All parameters are
    calculated when all the following columns are available:

    - ``duration_s``
    - ``n_raw_initial_contacts``
    - ``n_turns``
    - ``n_overlapping_turns``
    - ``turning_percentage`` (requires ``duration_s``)
    - ``walking_speed_mps``
    - ``stride_length_m``
    - ``cadence_spm``
    - ``stride_duration_s``

    Otherwise, only parameters for which the corresponding DMO data is provided are added to the aggregation results.
    For example, if the input data does not contain a "stride_length" column, the "strlen_1030_avg", "strlen_30_avg",
    "strlen_30_var" parameters are not calculated. Furthermore, if no "duration" is provided, only the "all"-parameters
    without duration filter will be calculated.

    The aggregation parameters are calculated for every unique group of the ``groupby``. Per default,
    one set of aggregation results is calculated per participant and recording date. This can however be adapted by
    passing a different list of ``groupby``.

    Parameters
    ----------
    groupby
        A list of columns to group the data by. Based on the resulting groups, the aggregations are calculated.
        Possible groupings are e.g. by participant, recording date, or trial.
        To generate daily aggregations (the default), the ``groupby`` should contain the columns "subject_code"
        and "visit_date".
        If groupby is set to ``None``, the data is aggregated without grouping (i.e. all WBs are aggregated together).
        This is useful, when aggregation is run on a single recording.
    unique_wb_id_column
        The name of the column (or index level) containing a unique identifier for every walking bout.
        The id does not have to be unique globally, but only within the groups defined by ``groupby``.
        Aka ``wb_dmos.reset_index().set_index([*groupby, unique_wb_id_column]).index.is_unique`` must be ``True``.
    use_original_names
        If ``True``, use the original Mobilise-D names for shared measures and the short names
        ``overlapping_turns_all_sum`` and ``turning_all_pct`` for turn measures. Additional duration groups use the
        short codes ``010`` and ``3060``.
        The default uses descriptive names.

    Other Parameters
    ----------------
    %(other_parameters)s
    wb_dmos_mask
        A boolean DataFrame with the same shape the ``wb_dmos`` indicating the validity of every measure.
        Like the data, the ``wb_dmos_mask`` must have the ``groupby`` and the ``unique_wb_id_column`` as either as index
        or column available.
        After setting all of them as index, the index must be identical to the data.
        Every column of the data mask corresponds to a column of ``wb_dmos`` and has the same name.
        If an entry is ``False``, the corresponding measure is implausible and should be ignored for the aggregations.

        To exclude implausible data points from the input data, a ``wb_dmos_mask`` can be passed to the ``aggregate``
        method.
        The columns in ``wb_dmos_mask`` are regarded if there exists a column in the input data with the same name.
        Note that depending on which DMO measure is flagged as implausible, different elimination steps are applied:

        - "duration_s": The whole walking bout is not considered for the aggregation.
        - "n_turns": The corresponding "n_turns" is not regarded.
        - "walking_speed_mps": The corresponding "walking_speed_mps" is not regarded.
        - "stride_length_m": The corresponding "stride_length_m" AND the corresponding "walking_speed_mps" are not
          regarded.
        - "cadence_spm": The corresponding "cadence_spm" AND the corresponding "walking_speed_mps" are not regarded.
        - "stride_duration_s": The corresponding "stride_duration_s" is not regarded.

    Attributes
    ----------
    %(aggregated_data_)s
    filtered_wb_dmos_
        An updated version of ``wb_dmos`` with the implausible entries removed based on ``wb_dmos_mask``.
        ``filtered_wb_dmos_`` will have the groupby columns and the ``unique_wb_id_column`` set as index.

    Notes
    -----
    To count each bout once, use the four ranges
    ``t <= 10``, ``10 < t <= 30``, ``30 < t <= 60`` and ``t > 60``, where ``t`` is the duration in seconds.
    Their counts add up to the total across all bouts with a known duration. The groups for bouts longer
    than 10 or 30 seconds overlap these ranges.

    The original Mobilise-D studies did not use the ``t <= 10`` and ``30 < t <= 60`` groups.
    These additional groups can give a fuller picture of how outcomes vary with bout duration,
    but have not been validated for deriving clinically relevant outcomes.

    For measures shared with the original Mobilise-D R script, ``use_original_names=True`` gives analogous
    outputs with three exceptions.
    Values are not rounded to 3 decimal places, stride length values are not converted to cm, and variance values are
    expressed as ratios instead of percentages.
    This is done for consistency within mobgap, but if you want to directly reproduce the original Mobilise-D results,
    you can round the values and convert stride length to cm manually.

    However, there can be small differences in the second/third decimal place range in the results. This is due to
    different outputs of the quantile function in Python and R.

    When ``groupby`` is set, ``expected_groups`` is required and ``aggregated_data_`` includes the union of all
    observed groups in ``wb_dmos`` and all groups in ``expected_groups`` (including when ``wb_dmos`` has zero rows).
    Groups with zero walking bouts receive ``0`` for all present count and sum parameters (``wb_all_sum``,
    ``wb_010_sum``, ``wb_1030_sum``, ``wb_3060_sum``, ``wb_10_sum``, ``wb_30_sum``, ``wb_60_sum``,
    ``wbsteps_all_sum``, ``turns_all_sum``,
    ``overlapping_turns_all_sum``, and ``walkdur_all_sum``, or their names when ``use_original_names=False``).
    This matches a group whose walking bouts were all excluded via ``wb_dmos_mask["duration_s"] = False``.
    All gait-quality summary metrics remain missing (``NaN`` or ``<NA>`` depending on the input float dtype).
    Build ``expected_groups`` independently of ``wb_dmos`` from your list of processed, eligible groups (for example,
    valid wear-time days) so unprocessed or ineligible days are not turned into zero-walking rows.
    """

    ALTERNATIVE_NAMES: typing.ClassVar[dict[str, str]] = {
        "wb_all_sum": "wb_all__count",
        # TODO: I don't like that the name here is different. We should unify that.
        "walkdur_all_sum": "total_walking_duration_min",
        "wbdur_all_avg": "wb_all__duration_s__avg",
        "wbdur_all_p90": "wb_all__duration_s__p90",
        "wbdur_all_var": "wb_all__duration_s__var",
        "cadence_all_avg": "wb_all__cadence_spm__avg",
        "strdur_all_avg": "wb_all__stride_duration_s__avg",
        "cadence_all_var": "wb_all__cadence_spm__var",
        "strdur_all_var": "wb_all__stride_duration_s__var",
        "wb_1030_sum": "wb_10_30__count",
        "ws_1030_avg": "wb_10_30__walking_speed_mps__avg",
        "strlen_1030_avg": "wb_10_30__stride_length_m__avg",
        "wb_10_sum": "wb_10__count",
        "ws_10_p90": "wb_10__walking_speed_mps__p90",
        "wb_30_sum": "wb_30__count",
        "ws_30_avg": "wb_30__walking_speed_mps__avg",
        "strlen_30_avg": "wb_30__stride_length_m__avg",
        "cadence_30_avg": "wb_30__cadence_spm__avg",
        "strdur_30_avg": "wb_30__stride_duration_s__avg",
        "ws_30_p90": "wb_30__walking_speed_mps__p90",
        "cadence_30_p90": "wb_30__cadence_spm__p90",
        "ws_30_var": "wb_30__walking_speed_mps__var",
        "strlen_30_var": "wb_30__stride_length_m__var",
        "wb_010_sum": "wb_0_10__count",
        "ws_010_avg": "wb_0_10__walking_speed_mps__avg",
        "strlen_010_avg": "wb_0_10__stride_length_m__avg",
        "wb_3060_sum": "wb_30_60__count",
        "ws_3060_avg": "wb_30_60__walking_speed_mps__avg",
        "strlen_3060_avg": "wb_30_60__stride_length_m__avg",
        "wb_60_sum": "wb_60__count",
        "wbsteps_all_sum": "wb_all__n_raw_initial_contacts__sum",
        "turns_all_sum": "wb_all__n_turns__sum",
        "overlapping_turns_all_sum": "wb_all__n_overlapping_turns__sum",
        "turning_all_pct": "wb_all__turning_percentage",
    }

    INPUT_COLUMNS: typing.ClassVar[list[str]] = [
        "duration_s",
        "stride_duration_s",
        "n_raw_initial_contacts",
        "n_turns",
        "n_overlapping_turns",
        "turning_percentage",
        "walking_speed_mps",
        "stride_length_m",
        "cadence_spm",
    ]

    _ALL_WB_AGGS: typing.ClassVar[dict[str, tuple[str, typing.Union[str, typing.Callable]]]] = {
        "wb_all_sum": ("duration_s", "count"),
        "walkdur_all_sum": ("duration_s", "sum"),
        "wbsteps_all_sum": ("n_raw_initial_contacts", "sum"),
        "turns_all_sum": ("n_turns", "sum"),
        "overlapping_turns_all_sum": ("n_overlapping_turns", "sum"),
        "wbdur_all_avg": ("duration_s", "median"),
        "wbdur_all_p90": ("duration_s", _custom_quantile),
        "wbdur_all_var": ("duration_s", _coefficient_of_variation),
        "cadence_all_avg": ("cadence_spm", "mean"),
        "strdur_all_avg": ("stride_duration_s", "mean"),
        "cadence_all_var": ("cadence_spm", _coefficient_of_variation),
        "strdur_all_var": ("stride_duration_s", _coefficient_of_variation),
    }

    _UP_TO_TEN_WB_AGGS: typing.ClassVar = {
        "wb_010_sum": ("duration_s", "count"),
        "ws_010_avg": ("walking_speed_mps", "mean"),
        "strlen_010_avg": ("stride_length_m", "mean"),
    }

    _TEN_THIRTY_WB_AGGS: typing.ClassVar = {
        "wb_1030_sum": ("duration_s", "count"),
        "ws_1030_avg": ("walking_speed_mps", "mean"),
        "strlen_1030_avg": ("stride_length_m", "mean"),
    }

    _THIRTY_SIXTY_WB_AGGS: typing.ClassVar = {
        "wb_3060_sum": ("duration_s", "count"),
        "ws_3060_avg": ("walking_speed_mps", "mean"),
        "strlen_3060_avg": ("stride_length_m", "mean"),
    }

    _TEN_WB_AGGS: typing.ClassVar = {
        "wb_10_sum": ("duration_s", "count"),
        "ws_10_p90": ("walking_speed_mps", _custom_quantile),
    }

    _THIRTY_WB_AGGS: typing.ClassVar = {
        "wb_30_sum": ("duration_s", "count"),
        "ws_30_avg": ("walking_speed_mps", "mean"),
        "strlen_30_avg": ("stride_length_m", "mean"),
        "cadence_30_avg": ("cadence_spm", "mean"),
        "strdur_30_avg": ("stride_duration_s", "mean"),
        "ws_30_p90": ("walking_speed_mps", _custom_quantile),
        "cadence_30_p90": ("cadence_spm", _custom_quantile),
        "ws_30_var": ("walking_speed_mps", _coefficient_of_variation),
        "strlen_30_var": ("stride_length_m", _coefficient_of_variation),
    }

    _SIXTY_WB_AGGS: typing.ClassVar = {"wb_60_sum": ("duration_s", "count")}

    _FILTERS_AND_AGGS: typing.ClassVar = [
        (None, _ALL_WB_AGGS),
        ("duration_s > 10 & duration_s <= 30", _TEN_THIRTY_WB_AGGS),
        ("duration_s > 10", _TEN_WB_AGGS),
        ("duration_s > 30", _THIRTY_WB_AGGS),
        ("duration_s > 60", _SIXTY_WB_AGGS),
        ("duration_s <= 10", _UP_TO_TEN_WB_AGGS),
        ("duration_s > 30 & duration_s <= 60", _THIRTY_SIXTY_WB_AGGS),
    ]

    _UNIT_CONVERSIONS: typing.ClassVar = {
        "walkdur_all_sum": 1 / 60,
    }

    _COUNT_COLUMNS: typing.ClassVar = [
        "wb_10_sum",
        "wb_010_sum",
        "wb_1030_sum",
        "wb_3060_sum",
        "wb_30_sum",
        "wb_60_sum",
        "wb_all_sum",
        "wbsteps_all_sum",
        "turns_all_sum",
        "overlapping_turns_all_sum",
    ]

    _FLOAT_SUM_COLUMNS: typing.ClassVar = [
        "walkdur_all_sum",
    ]

    groupby: typing.Optional[typing.Sequence[str]]
    unique_wb_id_column: str

    wb_dmos_mask: typing.Optional[pd.DataFrame]

    filtered_wb_dmos_: pd.DataFrame

    class PredefinedParameters:
        cvs_dmo_data: Final = MappingProxyType(
            {
                "groupby": ["visit_type", "participant_id", "measurement_date"],
                "unique_wb_id_column": "wb_id",
                "use_original_names": True,
            }
        )

        single_recording: Final = MappingProxyType(
            {
                "groupby": None,
                "unique_wb_id_column": "wb_id",
                "use_original_names": False,
            }
        )

    @set_defaults(**{k: cf(v) for k, v in PredefinedParameters.single_recording.items()})
    def __init__(
        self,
        groupby: typing.Optional[typing.Sequence[str]],
        *,
        unique_wb_id_column: str,
        use_original_names: bool,
    ) -> None:
        self.groupby = groupby
        self.unique_wb_id_column = unique_wb_id_column
        self.use_original_names = use_original_names

    @base_aggregator_docfiller
    def aggregate(  # noqa: C901
        self,
        wb_dmos: pd.DataFrame,
        *,
        wb_dmos_mask: typing.Optional[pd.DataFrame] = None,
        expected_groups: typing.Optional[pd.Index] = None,
        **_: Unpack[dict[str, typing.Any]],
    ) -> Self:
        """%(aggregate_short)s.

        Parameters
        ----------
        %(aggregate_para)s
        wb_dmos_mask
            A boolean DataFrame with the same shape the ``wb_dmos`` indicating the validity of every measure.
            If the DataFrame contains a ``NaN`` value, this is interpreted as ``True``, assuming no checks were applied
            to this value and the corresponding measure is regarded as plausible.

        %(aggregate_return)s
        """
        self.wb_dmos = wb_dmos
        self.wb_dmos_mask = wb_dmos_mask
        self.expected_groups = expected_groups
        groupby = self.groupby if self.groupby is None else list(self.groupby)

        if not any(col in self.wb_dmos.columns for col in self.INPUT_COLUMNS):
            raise ValueError(f"None of the valid input columns {self.INPUT_COLUMNS} found in the passed dataframe.")

        if groupby and not all(col in self.wb_dmos.reset_index().columns for col in groupby):
            raise ValueError(f"Not all groupby columns {self.groupby} found in the passed dataframe.")

        expected_index = self._normalize_expected_groups(expected_groups, groupby)

        data_correct_index = wb_dmos.reset_index().set_index([*(groupby or []), self.unique_wb_id_column]).sort_index()

        if not data_correct_index.index.is_unique:
            raise ValueError(
                f"The passed data contains multiple entries for the same groupby columns {groupby}. "
                "Make sure that the passed data in `unique_wb_id_column` is unique for every groupby column "
                "combination."
            )

        if wb_dmos_mask is not None:
            wb_dmos_mask = (
                wb_dmos_mask.where(wb_dmos_mask.notna(), True)
                .infer_objects()
                .reset_index()
                .set_index([*(groupby or []), self.unique_wb_id_column])
                .sort_index()
            )

            if not data_correct_index.index.equals(wb_dmos_mask.index):
                raise ValueError(
                    "The data mask seems to be missing some data indices. "
                    "`wb_dmos_mask` must have exactly the same indices as `wb_dmos` after grouping."
                )

            wb_dmos_mask = wb_dmos_mask.reindex(data_correct_index.index)
            # In case the wb_dmos_mask has columns that are not boolean, we set them to True implicitly
            # Note, in columns with "Falsy" values (e.g. empty string) this might introduce some False values, but
            # this shouldn't matter, as the potential additional columns will not be used in the aggregation anyway.
            wb_dmos_mask = wb_dmos_mask.astype(bool)

            # We remove all individual elements from the data that are flagged as implausible in the data mask.
            self.filtered_wb_dmos_ = data_correct_index.where(wb_dmos_mask)
            # And then we need to consider some special cases:
            if "duration_s" in data_correct_index.columns and "duration_s" in wb_dmos_mask.columns:
                # If the duration is implausible, we need to remove the whole walking bout
                self.filtered_wb_dmos_ = self.filtered_wb_dmos_.where(wb_dmos_mask["duration_s"])
            if "walking_speed_mps" in data_correct_index.columns:
                walking_speed_filter = pd.Series(True, index=data_correct_index.index)
                # Walking speed is also implausible, if stride length or cadence are implausible
                if "stride_length_m" in wb_dmos_mask.columns:
                    walking_speed_filter &= wb_dmos_mask["stride_length_m"]
                if "cadence_spm" in wb_dmos_mask.columns:
                    walking_speed_filter &= wb_dmos_mask["cadence_spm"]
                self.filtered_wb_dmos_.loc[:, "walking_speed_mps"] = self.filtered_wb_dmos_.loc[
                    :, "walking_speed_mps"
                ].where(walking_speed_filter)
        else:
            self.filtered_wb_dmos_ = data_correct_index.copy()

        available_filters_and_aggs = self._select_aggregations(data_correct_index.columns)
        self.aggregated_data_ = self._apply_aggregations(self.filtered_wb_dmos_, groupby, available_filters_and_aggs)
        if expected_index is not None:
            self.aggregated_data_ = self._reindex_expected_groups(self.aggregated_data_, expected_index)
        self.aggregated_data_ = self._fillna_count_columns(self.aggregated_data_)
        self.aggregated_data_ = self._convert_units(self.aggregated_data_)

        if self.use_original_names is False:
            self.aggregated_data_ = self.aggregated_data_.rename(columns=self.ALTERNATIVE_NAMES, errors="ignore")

        return self

    def _select_aggregations(
        self, data_columns: list[str]
    ) -> list[tuple[str, dict[str, tuple[str, typing.Union[str, typing.Callable]]]]]:
        """Build list of filters and aggregations to apply.

        Available aggregations are selected based on the columns available in
        the input data.
        """
        available_filters_and_aggs = []
        for make_context, (filt, aggs) in iter_with_warning_error_context(self._FILTERS_AND_AGGS):
            with make_context("dmo_aggregation_filter", {"filter": filt}):
                if all([filt is not None, "duration_s" not in data_columns]):
                    warnings.warn(
                        f"Filter '{filt}' for walking bout length cannot be applied, "
                        "because the data does not contain a 'duration_s' column.",
                        stacklevel=2,
                    )
                    continue

                # check if the property to aggregate is contained in data columns
                available_aggs = {key: value for key, value in aggs.items() if value[0] in data_columns}
                if available_aggs:
                    available_filters_and_aggs.append((filt, available_aggs))
        if not available_filters_and_aggs:
            measures = ", ".join(col for col in self.INPUT_COLUMNS if col in data_columns)
            raise ValueError(f"Aggregating {measures} requires duration_s.")
        return available_filters_and_aggs

    @staticmethod
    def _apply_aggregations(
        filtered_data: pd.DataFrame,
        groupby: typing.Optional[list[str]],
        available_filters_and_aggs: list[tuple[str, dict[str, tuple[str, typing.Union[str, typing.Callable]]]]],
    ) -> pd.DataFrame:
        """Apply filters and aggregations to the data."""
        aggregated_results = []
        for make_context, (filt, agg) in iter_with_warning_error_context(available_filters_and_aggs):
            with make_context("dmo_aggregation_filter", {"filter": filt}):
                internal_filtered = filtered_data if filt is None else filtered_data.query(filt)
                groups = groupby or pd.Series("all_wbs", index=internal_filtered.index)
                result = internal_filtered.groupby(groups).agg(**agg)
                if filt is None and {"turning_percentage", "duration_s"}.issubset(internal_filtered):
                    percentage = internal_filtered["turning_percentage"].astype(float)
                    duration = internal_filtered["duration_s"].astype(float)
                    weights = duration.where(percentage.notna() & (duration > 0))
                    weighted_sum = (percentage * weights).groupby(groups).sum()
                    total_duration = weights.groupby(groups).sum(min_count=1)
                    result["turning_all_pct"] = weighted_sum / total_duration
                aggregated_results.append(result)
        return pd.concat(aggregated_results, axis=1)

    def _fillna_count_columns(self, data: pd.DataFrame) -> pd.DataFrame:
        """Replace "NaN" values with 0 for count and sum parameters and normalize output dtypes.

        All count parameters are ``NaN`` when no walking bouts of the respective duration are available in a group,
        and float sum parameters (such as ``walkdur_all_sum``) are ``NaN`` for zero-walking-bout groups added via
        ``expected_groups``. We replace them with 0 and ensure consistent numeric dtypes even when ``wb_dmos`` is
        empty.
        """
        count_columns = [col for col in self._COUNT_COLUMNS if col in data.columns]
        float_sum_columns = [col for col in self._FLOAT_SUM_COLUMNS if col in data.columns]
        metric_columns = [col for col in data.columns if col not in count_columns and col not in float_sum_columns]

        for col in count_columns:
            data[col] = pd.to_numeric(data[col]).fillna(0).astype("Int64")
        for col in float_sum_columns:
            if not pd.api.types.is_float_dtype(data[col]):
                data[col] = pd.to_numeric(data[col]).fillna(0.0).astype("float64")
            else:
                data[col] = data[col].fillna(0.0)
        for col in metric_columns:
            if not pd.api.types.is_float_dtype(data[col]):
                data[col] = data[col].astype("float64")
        return data

    def _convert_units(self, data: pd.DataFrame) -> pd.DataFrame:
        """Convert the units of the aggregated data to the desired output units."""
        for col, factor in self._UNIT_CONVERSIONS.items():
            if col in data.columns:
                data.loc[:, col] *= factor
        return data
