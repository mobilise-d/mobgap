"""Helper functions to perform interpolation and resampling tasks."""

import numpy as np
import pandas as pd
from pandas.core.dtypes.common import is_float_dtype
from scipy.interpolate import interp1d

from mobgap.data_transform import HampelFilter
from mobgap.data_transform.base import BaseFilter
from mobgap.utils.conversions import as_samples
from mobgap.utils.intervals import interval_mean


def robust_step_para_to_sec(
    ics_in_sec: np.ndarray,
    step_para: np.ndarray,
    sec_centers: np.ndarray,
    max_interpolation_gap_s: float,
    smoothing_filter: BaseFilter = HampelFilter(2, 3.0),
) -> np.ndarray:
    """Interpolate a per-step parameter to a per-second parameter.

    This will first smooth the per-step parameter and then interpolate it to a per-second parameter.
    The per-second parameters are then "gap-filled" by linear interpolation.
    The final per-second parameter is then smoothed again.

    Parameters
    ----------
    ics_in_sec
        The initial contacts in seconds marking the start of each step
    step_para
        The per-step parameter.
        Must have the same length as ``ics``.
        For the interpolation, we assume that the position the "step_para" is measured at is the start of the step.
    sec_centers
        The center of each second expected in the final output.
        That should be provided in samples
    max_interpolation_gap_s
        The maximum gap in seconds that is interpolated.
        If the gap is larger than this value, the second is filled with NaNs.
        We don't fill "gaps" at the start and end of the recording, as we assume that gait sequences are cut anyway
        to start and end with a valid initial contact.
    smoothing_filter
        The filter used to smooth the per-step parameter.
        The filter is applied twice, once to the raw step time and a second time on the interpolated step time values
        per second.
        We recommend to use a Hampel filter for this.

    Returns
    -------
    The per-second parameter.

    See Also
    --------
    interval_mean
        The method used to interpolate the per-step parameter to a per-second parameter.

    """
    if len(ics_in_sec) != len(step_para):
        raise ValueError("The number of initial contacts and step parameters must be equal.")

    if len(ics_in_sec) == 0:
        return np.full(len(sec_centers), np.nan)

    # 1. Smoothing
    step_time_smooth = smoothing_filter.reset().filter(step_para).transformed_data_
    # Average step time per second
    sec_start_ends = np.vstack([sec_centers - 0.5, sec_centers + 0.5]).T
    step_time_per_sec = interval_mean(ics_in_sec, step_time_smooth, sec_start_ends)
    # 2. Smoothing
    step_time_per_sec_smooth = pd.Series(smoothing_filter.reset().filter(step_time_per_sec).transformed_data_)
    # Interpolate missing values (only inside the recording and only if the gap is smaller than the specified maximum)
    # This is not directly supported by Pandas (as the pandas ``limit`` parameter will interpolate the edges of larger
    # gaps, but can not skip larger gaps) entirely.
    # Instead, we need to segment the regions ourselves and use this as mask for the interpolation.
    missing = step_time_per_sec_smooth.isna().to_numpy()
    boundaries = np.flatnonzero(np.r_[True, missing[1:] != missing[:-1], True])
    run_lengths = np.diff(boundaries)
    # Only missing runs receive a length; long runs of valid values must stay unmasked.
    n_nan_mask = np.where(missing, np.repeat(run_lengths, run_lengths), np.nan)
    step_time_per_sec_smooth = (
        pd.Series(step_time_per_sec_smooth)
        .interpolate(method="linear", limit_area="inside")
        .mask(n_nan_mask > max_interpolation_gap_s)
    )
    return step_time_per_sec_smooth.to_numpy()


def _sec_edges(sec_index: np.ndarray, sampling_rate_hz: float) -> np.ndarray:
    """Get the start of the first second and the end of every second in samples from the ``sec_center_samples`` index.

    ``as_samples`` rounds the centers. If half a second is not a whole number of samples, the rounding error differs
    from second to second, and half a second after a center is not the end of its second.
    Integer centers are then placed on a grid of whole seconds, which starts at the first second of each run of seconds.
    A new run, e.g. of the next gait sequence in the same table, starts where two centers are not a whole number of
    seconds apart.
    """
    half_sec = as_samples(0.5, sampling_rate_hz)
    if half_sec == 0.5 * sampling_rate_hz or not np.issubdtype(sec_index.dtype, np.integer):
        ends = sec_index + sampling_rate_hz * 0.5
        return np.concatenate([[ends[0] - sampling_rate_hz], ends])
    steps = np.diff(sec_index)
    # Within a run, the rounding errors of two centers differ by at most one sample.
    is_run_start = np.concatenate([[True], np.abs(steps - np.round(steps / sampling_rate_hz) * sampling_rate_hz) > 1])
    first_center = sec_index[np.maximum.accumulate(np.where(is_run_start, np.arange(len(sec_index)), 0))]
    sec_number = np.round((sec_index - first_center) / sampling_rate_hz)
    # Rounding to 6 decimals removes float noise, so that edges which are whole samples stay exact.
    ends = first_center - half_sec + np.round((sec_number + 1) * sampling_rate_hz, 6)
    return np.concatenate([[sec_index[0] - half_sec], ends])


def naive_sec_paras_to_regions(
    region_list: pd.DataFrame, sec_paras: pd.DataFrame, *, sampling_rate_hz: float
) -> pd.DataFrame:
    """Map per-second parameters to regions.

    This will map the per-second parameters to the regions specified in the region list.
    Each per-second value is treated as constant within its second. A region overlapping a NaN second receives NaN
    for that parameter. Valid regions after a missing second are unaffected.

    Parameters
    ----------
    region_list
        The list of regions.
        The dataframe must have a "start" and "end" column specifying the start and end indices of the regions.
        The values are specified as samples after the start of the recording (i.e. the start of the ``data``).
    sec_paras
        The per-second parameter.
        Must have the same length as the number of seconds in the recording.
        The index have a level called ``sec_center_samples`` that contains the center of the second in samples for each
        row.
        Integer centers are read as rounded by ``as_samples``, float centers as exact.
        The first second of each gait sequence must be present.
    sampling_rate_hz
        The sampling rate of the recording in Hz.
        This is required to calculate the maximum extrapolation range.

    Returns
    -------
    region_list_with_paras
        The region list with all columns from ``sec_paras`` interpolated to seconds added to it.

    """
    if region_list.empty:
        return region_list.reindex(columns=[*region_list.columns, *sec_paras.columns])

    if sec_paras.empty:
        # If no second parameters are available, we return NaNs for all regions
        return pd.concat([region_list, pd.DataFrame(index=region_list.index, columns=sec_paras.columns)], axis=1)

    if non_float_dtypes := [k for k, v in sec_paras.dtypes.items() if not is_float_dtype(v)]:
        raise ValueError(
            f"The following columns of sec_paras are not of float dytpe: {non_float_dtypes}. "
            "Cast to float dtype before interpolation."
        )
    region_start_end = region_list[["start", "end"]].to_numpy().T
    sec_index = sec_paras.index.get_level_values("sec_center_samples").to_numpy()
    sec_values = sec_paras.to_numpy()
    # We use an interpolation trick here.
    # By integrating (cumsum) the values and then using linear interpolation, we can get the average
    # value per region, even if the region is not exactly aligned with the second.
    # We will basically linear interpolate between the second values.
    # For this we need to shift the second values, so that they mark the end and not the start of the second.
    # The problem is, that the approach does not work when we have only a single second or regions that start in the
    # second before the first value.
    # Hence, we pad the left edge with the start of the first second.
    sec_index = _sec_edges(sec_index, sampling_rate_hz)
    sec_values = np.pad(sec_values, ((1, 0), (0, 0)), mode="edge")
    valid_values = ~np.isnan(sec_values)
    interval_widths = np.diff(sec_index, prepend=sec_index[0] - sampling_rate_hz)
    inter_vals = interp1d(
        sec_index,
        np.cumsum(np.where(valid_values, sec_values, 0) * interval_widths[:, None], axis=0),
        axis=0,
    )(region_start_end)
    missing_duration_per_interval = np.diff(sec_index)[:, None] * ~valid_values[1:]
    cumulative_missing_duration = np.vstack(
        [np.zeros(sec_values.shape[1]), np.cumsum(missing_duration_per_interval, axis=0)]
    )
    missing_duration = interp1d(
        sec_index,
        cumulative_missing_duration,
        axis=0,
    )(region_start_end)
    # This gives us the values for all start and end values. The shape is (2, n_regions, n_columns)
    # We can now calculate the mean per region by subtracting the values at the start from the values at the end and
    # dividing by the duration of the region.
    region_duration = np.diff(region_start_end, axis=0)[0][:, None]
    mean_per_region = np.diff(inter_vals, axis=0)[0] / region_duration
    mean_per_region[~np.isclose(np.diff(missing_duration, axis=0)[0], 0, rtol=0, atol=1e-8)] = np.nan

    mean_per_region = pd.DataFrame(mean_per_region, columns=sec_paras.columns, index=region_list.index).astype(
        sec_paras.dtypes
    )
    return pd.concat([region_list, mean_per_region], axis=1)
