import warnings
from typing import Final, Literal, Union

import numpy as np
import pandas as pd
from scipy.stats import f as f_dist

from mobgap.utils.df_operations import CustomOperation, _get_data_from_identifier


def _handle_zero_division(
    divisor: Union[pd.Series, pd.DataFrame],
    zero_division_hint: Union[Literal["warn", "raise"], float],
    caller_fct_name: str,
) -> None:
    if (divisor == 0).any():
        if zero_division_hint not in ["warn", "raise", np.nan]:
            raise ValueError('"zero_division" must be set to "warn", "raise" or `np.nan`!')
        if zero_division_hint == "raise":
            raise ZeroDivisionError(f"Zero division occurred in {caller_fct_name} because divisor contains zeroes.")
        if zero_division_hint == "warn":
            warnings.warn(
                f"Zero division occurred in {caller_fct_name} because divisor contains zeroes. "
                "Affected error metrics are set to NaN.",
                UserWarning,
                stacklevel=2,
            )


def error(df: pd.DataFrame, reference_col_name: str = "reference", detected_col_name: str = "detected") -> pd.Series:
    """
    Calculate the error between the detected and reference values.

    Parameters
    ----------
    df
        The DataFrame containing the reference and detected values.
    reference_col_name
        The identifier of the column containing the reference values.
    detected_col_name
        The identifier of the column containing the detected values.

    Returns
    -------
    error
        The error between the detected and reference values in the form `detected` - `reference`
    """
    ref, det = _get_data_from_identifier(df, reference_col_name), _get_data_from_identifier(df, detected_col_name)
    return det - ref


def rel_error(
    df: pd.DataFrame,
    reference_col_name: str = "reference",
    detected_col_name: str = "detected",
    zero_division_hint: Union[Literal["warn", "raise"], float] = "warn",
) -> pd.Series:
    """
    Calculate the relative error between the detected and reference values.

    Parameters
    ----------
    df
        The DataFrame containing the reference and detected values.
    reference_col_name
        The identifier of the column containing the reference values.
    detected_col_name
        The identifier of the column containing the detected values.
    zero_division_hint
        How to handle zero division errors. Can be one of "warn" (warning is given, respective values are set to NaN),
        "raise" (error is raised), or "np.nan" (respective values are silently set to NaN).

    Returns
    -------
    rel_error
        The relative error between the detected and reference values
        in the form (`detected` - `reference`) / `reference`.
    """
    ref, det = (
        _get_data_from_identifier(df, reference_col_name),
        _get_data_from_identifier(df, detected_col_name),
    )
    # inform about zero division if it occurs
    _handle_zero_division(ref, zero_division_hint, "rel_error")
    result = (det - ref) / ref
    return result.replace([np.inf, -np.inf], np.nan).infer_objects()


def abs_error(
    df: pd.DataFrame, reference_col_name: str = "reference", detected_col_name: str = "detected"
) -> pd.Series:
    """
    Calculate the absolute error between the detected and reference values.

    Parameters
    ----------
    df
        The DataFrame containing the reference and detected values.
    reference_col_name
        The identifier of the column containing the reference values.
    detected_col_name
        The identifier of the column containing the detected values.

    Returns
    -------
    abs_error
        The absolute error between the detected and reference values in the form `abs(detected - reference)`.
    """
    ref, det = _get_data_from_identifier(df, reference_col_name), _get_data_from_identifier(df, detected_col_name)
    return abs(det - ref)


def abs_rel_error(
    df: pd.DataFrame,
    reference_col_name: str = "reference",
    detected_col_name: str = "detected",
    zero_division_hint: Union[Literal["warn", "raise"], float] = "warn",
) -> pd.Series:
    """
    Calculate the absolute relative error between the detected and reference values.

    Parameters
    ----------
    df
        The DataFrame containing the reference and detected values.
    reference_col_name
        The identifier of the column containing the reference values.
    detected_col_name
        The identifier of the column containing the detected values.
    zero_division_hint
        How to handle zero division errors. Can be one of "warn" (warning is given, respective values are set to NaN),
        "raise" (error is raised), or "np.nan" (respective values are silently set to NaN).

    Returns
    -------
    abs_rel_error
        The absolute relative error between the detected and reference values
        in the form `abs((detected - reference) / reference)`.
    """
    ref, det = (
        _get_data_from_identifier(df, reference_col_name),
        _get_data_from_identifier(df, detected_col_name),
    )
    # inform about zero division if it occurs
    _handle_zero_division(ref, zero_division_hint, "abs_rel_error")
    result = abs((det - ref) / ref)
    return result.replace([np.inf, -np.inf], np.nan).infer_objects()


class ErrorTransformFuncs:
    """Typical row by row error functions.

    All functions expect a dataframe `df` as input that contains a column called ``reference`` and a column called
    ``detected`` (per default).
    The name of the columns can be changed using the ``reference_col_name`` and ``detected_col_name`` parameters.

    The functions return a series with the same index as the input dataframe.

    Attributes
    ----------
    error
        Simple error defined as `detected - reference`.
    rel_error
        Relative error defined as `(detected - reference) / reference`.
        Supports additional ``zero_division_hint`` parameter to control what happens in case `reference` is 0
    abs_error
        Absolute error defined as `abs(detected - reference)`.
    abs_rel_error
        Absolute relative error defined as `abs((detected - reference) / reference)`.
        Supports additional ``zero_division_hint`` parameter to control what happens in case `reference` is 0

    """

    error: Final = error
    rel_error: Final = rel_error
    abs_error: Final = abs_error
    abs_rel_error: Final = abs_rel_error


def get_default_error_transformations() -> list[tuple[str, list[callable]]]:
    """
    Get all default error metrics used in Mobilise-D.

    This list can directly be passed to ~func:`~mobgap.utils.df_operations.apply_transformations` as the
    `transformations` parameter to calculate the desired metrics.
    """
    metrics = [
        "cadence_spm",
        "duration_s",
        "n_steps",
        "n_strides",
        "n_turns",
        "stride_duration_s",
        "stride_length_m",
        "walking_speed_mps",
    ]
    default_errors = [error, rel_error, abs_error, abs_rel_error]
    error_metrics = [*((m, default_errors) for m in metrics)]
    return error_metrics


_VALID_ICC_TYPES: Final[tuple[str, ...]] = (
    "ICC(1,1)",
    "ICC(A,1)",
    "ICC(C,1)",
    "ICC(1,k)",
    "ICC(A,k)",
    "ICC(C,k)",
)


def _prepare_icc_array(arr: np.ndarray, nan_policy: Literal["raise", "omit"]) -> np.ndarray:
    """Validate and clean a 2-column rating matrix matching stack() + pingouin NaN rules."""
    # Rows where both ratings are NaN are dropped unconditionally (matching historical stack());
    # rows with a single NaN either raise or are omitted listwise per nan_policy.
    both_nan = np.isnan(arr).all(axis=1)
    if both_nan.any():
        arr = arr[~both_nan]
    any_nan = np.isnan(arr).any(axis=1)
    if any_nan.any():
        if nan_policy == "omit":
            arr = arr[~any_nan]
        else:
            raise ValueError(
                "Either missing values are present in data or "
                "data are unbalanced. Please remove them "
                "manually or use nan_policy='omit'."
            )
    if arr.size < 5:
        raise ValueError("Data must have at least 5 non-missing values.")
    return arr


def _icc_from_mean_squares(
    icc_type: str,
    n: int,
    k: int,
    *,
    msb: np.float64,
    msj: np.float64,
    mse: np.float64,
    msw: np.float64,
) -> tuple[np.float64, tuple[np.float64, np.float64]]:
    """Compute the requested McGraw & Wong (1996) ICC estimate and 95% confidence interval."""
    df1 = n - 1
    df1kd = n * (k - 1)
    df2kd = (n - 1) * (k - 1)
    alpha = 0.05

    if icc_type in ("ICC(1,1)", "ICC(1,k)"):
        f1k = msb / msw
        f1l = f1k / np.float64(f_dist.ppf(1 - alpha / 2, df1, df1kd))
        f1u = f1k * np.float64(f_dist.ppf(1 - alpha / 2, df1kd, df1))
        if icc_type == "ICC(1,1)":
            return (msb - msw) / (msb + (k - 1) * msw), ((f1l - 1) / (f1l + (k - 1)), (f1u - 1) / (f1u + (k - 1)))
        return (msb - msw) / msb, (1 - 1 / f1l, 1 - 1 / f1u)

    if icc_type in ("ICC(A,1)", "ICC(A,k)"):
        icc2 = (msb - mse) / (msb + (k - 1) * mse + k * (msj - mse) / n)
        fj = msj / mse
        vn = df2kd * (k * icc2 * fj + n * (1 + (k - 1) * icc2) - k * icc2) ** 2
        vd = df1 * k**2 * icc2**2 * fj**2 + (n * (1 + (k - 1) * icc2) - k * icc2) ** 2
        v = vn / vd
        f2u = np.float64(f_dist.ppf(1 - alpha / 2, n - 1, v))
        f2l = np.float64(f_dist.ppf(1 - alpha / 2, v, n - 1))
        l2 = n * (msb - f2u * mse) / (f2u * (k * msj + (k * n - k - n) * mse) + n * msb)
        u2 = n * (f2l * msb - mse) / (k * msj + (k * n - k - n) * mse + n * f2l * msb)
        if icc_type == "ICC(A,1)":
            return icc2, (l2, u2)
        return (msb - mse) / (msb + (msj - mse) / n), (
            l2 * k / (1 + l2 * (k - 1)),
            u2 * k / (1 + u2 * (k - 1)),
        )

    f3k = msb / mse
    f3l = f3k / np.float64(f_dist.ppf(1 - alpha / 2, df1, df2kd))
    f3u = f3k * np.float64(f_dist.ppf(1 - alpha / 2, df2kd, df1))
    if icc_type == "ICC(C,1)":
        return (msb - mse) / (msb + (k - 1) * mse), ((f3l - 1) / (f3l + (k - 1)), (f3u - 1) / (f3u + (k - 1)))
    return (msb - mse) / msb, (1 - 1 / f3l, 1 - 1 / f3u)


def icc(
    df: pd.DataFrame,
    reference_col_name: str = "reference",
    detected_col_name: str = "detected",
    *,
    icc_type: str = "ICC(A,1)",
    nan_policy: Literal["raise", "omit"] = "raise",
) -> tuple[float, tuple[float, float]]:
    """
    Calculate the intraclass correlation coefficient (ICC) for the detected and reference values.

    Parameters
    ----------
    df
        The DataFrame containing the reference and detected values.
    reference_col_name
        The identifier of the column containing the reference values.
    detected_col_name
        The identifier of the column containing the detected values.
    icc_type
        The type of the ICC. Can be one of "ICC(1,1)", "ICC(A,1)", "ICC(C,1)", "ICC(1,k)",
        "ICC(A,k)", or "ICC(C,k)" following McGraw & Wong (1996) / Liljequist et al. (2019).
        Default is "ICC(A,1)", often also referred to as ICC(2,1).
    nan_policy
        How to handle NaN values. Can be one of "raise" (error is raised), or "omit" (NaN values are ignored).
        Default is "raise".

    Notes
    -----
    Note, that in case of ICC(A,1), the confidence interval is reported as [np.nan, np.nan] if the ICC is 1 or 0 (aka
    perfect agreement or disagreement) as the confidence interval is not defined in this case.
    Other implementations might return [1, 1] in this case.

    Returns
    -------
    icc, ci95
        A tuple containing the intraclass correlation coefficient (ICC) as first item
        and the lower and upper bound of its 95% confidence interval (CI95%) as second item.

    """
    if nan_policy not in ("omit", "raise"):
        raise ValueError("`nan_policy` must be 'omit' or 'raise'.")
    if icc_type not in _VALID_ICC_TYPES:
        raise KeyError(icc_type)

    df = _get_data_from_identifier(df, [reference_col_name, detected_col_name], num_levels=1)
    arr = _prepare_icc_array(df.to_numpy(dtype=float, na_value=np.nan), nan_policy)
    n, k = arr.shape

    # Closed-form balanced two-way ANOVA mean squares for k=2 raters (McGraw & Wong, 1996),
    # matching pingouin.intraclass_corr without the multi-pivot/ANOVA DataFrame overhead.
    diff = arr[:, 0] - arr[:, 1]
    total = arr[:, 0] + arr[:, 1]
    ss_b = np.float64(0.5) * np.sum((total - np.mean(total, dtype=np.float64)) ** 2, dtype=np.float64)
    ss_j = np.float64(0.5 * n) * (np.mean(diff, dtype=np.float64) ** 2)
    ss_e = np.float64(0.5) * np.sum((diff - np.mean(diff, dtype=np.float64)) ** 2, dtype=np.float64)

    with np.errstate(divide="ignore", invalid="ignore"):
        msb = ss_b / np.float64(n - 1)
        msj = ss_j / np.float64(k - 1)
        mse = ss_e / np.float64((n - 1) * (k - 1))
        msw = (ss_j + ss_e) / np.float64(n * (k - 1))
        icc_val, ci_raw = _icc_from_mean_squares(icc_type, n, k, msb=msb, msj=msj, mse=mse, msw=msw)

    ci95 = np.round(np.asarray(ci_raw, dtype=float), 2)
    return float(icc_val), (float(ci95[0]), float(ci95[1]))


def quantiles(series: pd.Series, lower: float = 0.05, upper: float = 0.95) -> tuple[float, float]:
    """Calculate the quantiles of a measure.

    Parameters
    ----------
    series
        The Series containing the data column of interest.
    lower
        The lower quantile to calculate.
    upper
        The upper quantile to calculate.

    Returns
    -------
    quantiles
        The lower and upper quantiles as a tuple.
    """
    return tuple(series.quantile([lower, upper]).to_list())


def loa(series: pd.Series, agreement: float = 1.96) -> tuple[float, float]:
    """Calculate the limits of agreement of a measure.

    Parameters
    ----------
    series
        The Series containing the data column of interest.
    agreement
        The agreement level for the limits of agreement.

    Returns
    -------
    loa
        The lower and upper limits of agreement as a tuple.
    """
    mean = series.mean()
    std = series.std()
    return float(mean - std * agreement), float(mean + std * agreement)


def conf_intervals(series: pd.Series, z_score: float = 1.96) -> tuple[float, float]:
    """Calculate the confidence intervals of a measure.

    Parameters
    ----------
    series
        The Series containing the data column of interest.
    z_score
        The agreement level for the limits of agreement.

    Returns
    -------
    conf_intervals
        The lower and upper confidence intervals as a tuple.
    """
    mean = series.mean()
    std = series.std()
    se = std / np.sqrt(series.count())
    return float(mean - se * z_score), float(mean + se * z_score)


def n_datapoints(df: pd.DataFrame) -> int:
    return len(df)


class CustomErrorAggregations:
    """Custom aggregation functions that might be useful in addition to the once provided by pandas (e.g. mean/std).

    The functions are designed to work in combination with the :func:`~mobgap.utils.df_operations.apply_aggregations`.


    Attributes
    ----------
    icc
        Calculate the intraclass correlation coefficient (ICC) for the detected and reference values.
        This requires a dataframe with multiple columns as input.
        Returns two values: the ICC and the CI95% values as tuple.
    quantiles
        Calculate the quantiles of a measure (95% by default).
        This requires a series as input.
        Returns a tuple with the lower and upper quantiles.
    loa
        Calculate the limits of agreement of a measure.
        This requires a series as input.
        Returns a tuple with the lower and upper limits of agreement.
    conf_intervals
        Calculate the confidence intervals of a measure.
        This requires a series as input.
        Returns a tuple with the lower and upper confidence intervals.
        Calculates the 95% confidence intervals (z-score 1.96) by default.
    n_datapoints
        Calculate the number of datapoints in a dataframe.

    """

    icc = icc
    quantiles = quantiles
    loa = loa
    conf_intervals = conf_intervals
    n_datapoints = n_datapoints


def get_default_error_aggregations() -> list[
    Union[tuple[tuple[str, ...], Union[list[Union[callable, str]], callable, str]], CustomOperation]
]:
    """Return a list containing all important error aggregations utilized in Mobilise-D.

    This list can directly be passed to ~func:`~mobgap.utils.df_operations.apply_aggregations` as the `aggregations`
    parameter to calculate the desired metrics.
    """
    metrics = [
        "cadence_spm",
        "duration_s",
        "n_steps",
        "n_strides",
        "n_turns",
        "stride_duration_s",
        "stride_length_m",
        "walking_speed_mps",
    ]

    default_agg = [
        *(
            ((m, o), ["mean", quantiles])
            for m in metrics
            for o in ["detected", "reference", "abs_error", "abs_rel_error"]
        ),
        *(((m, o), ["mean", loa]) for m in metrics for o in ["error", "rel_error"]),
        *[CustomOperation(identifier=m, function=icc, column_name=("icc", m, "all")) for m in metrics],
        CustomOperation(identifier=None, function=n_datapoints, column_name=("n_datapoints", "all", "all")),
    ]

    return default_agg
