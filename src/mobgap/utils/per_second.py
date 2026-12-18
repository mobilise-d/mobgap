"""Helpers for per-second gait parameter tables and sample-coordinate bounds."""

from collections.abc import Sequence
from typing import Union, overload

import numpy as np
import pandas as pd

SEC_ID_INDEX_NAME = "sec_id"
SEC_START_COL = "sec_start_samples"
SEC_END_COL = "sec_end_samples"
SEC_BOUND_COLS: tuple[str, str] = (SEC_START_COL, SEC_END_COL)


def _validate_finite_number(
    value: float, name: str, *, strictly_positive: bool = False, non_negative: bool = False
) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"`{name}` must be a finite number, got {type(value).__name__}.")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"`{name}` must be finite, got {value!r}.")
    if strictly_positive and result <= 0:
        raise ValueError(f"`{name}` must be strictly positive, got {value!r}.")
    if non_negative and result < 0:
        raise ValueError(f"`{name}` must be non-negative, got {value!r}.")
    return result


def create_sec_grid(n_samples: int, *, sampling_rate_hz: float) -> pd.DataFrame:
    """Create the canonical per-second sample-bound table for a sequence of ``n_samples`` samples.

    The returned DataFrame is indexed by zero-based integer ``sec_id`` and contains exact floating-point
    half-open sample boundaries ``[sec_start_samples, sec_end_samples)`` covering the full sequence.
    When ``n_samples`` is not an exact multiple of ``sampling_rate_hz``, the final nominal second is retained
    in full so that ``sec_end_samples.iloc[-1] >= n_samples``.

    Parameters
    ----------
    n_samples
        Length of the signal or gait sequence in samples. Must be a non-negative integer.
    sampling_rate_hz
        Sampling rate of the signal in Hz. Must be finite and strictly positive.

    Returns
    -------
    pd.DataFrame
        DataFrame indexed by ``sec_id`` (``int64``) with ``float64`` columns ``sec_start_samples`` and
        ``sec_end_samples``. Adjacent rows share exact edge values from a single edge vector.

    """
    if isinstance(n_samples, (bool, np.bool_)) or not isinstance(n_samples, (int, np.integer)):
        raise TypeError(f"`n_samples` must be a non-negative integer, got {type(n_samples).__name__}.")
    n_samples_int = int(n_samples)
    if n_samples_int < 0:
        raise ValueError(f"`n_samples` must be a non-negative integer, got {n_samples!r}.")
    rate = _validate_finite_number(sampling_rate_hz, "sampling_rate_hz", strictly_positive=True)

    if n_samples_int == 0:
        n_seconds = 0
    else:
        duration_s = n_samples_int / rate
        nearest = round(duration_s)
        # Snap division overshoot/undershoot on exact integer multiples (e.g. 969 / 32.3 == 30.000000000000004).
        if nearest > 0 and np.isclose(duration_s, nearest, rtol=1e-12, atol=0.0):
            n_seconds = int(nearest)
        else:
            n_seconds = int(np.ceil(duration_s))

    edges = np.arange(n_seconds + 1, dtype=np.float64) * rate
    nearest_edges = np.rint(edges)
    # Snap edges that are mathematically integral sample positions (e.g. 30 * 32.3 == 968.9999999999999).
    edges = np.where(np.isclose(edges, nearest_edges, rtol=1e-12, atol=0.0), nearest_edges, edges)
    return pd.DataFrame(
        {
            SEC_START_COL: edges[:-1],
            SEC_END_COL: edges[1:],
        },
        index=pd.Index(np.arange(n_seconds, dtype=np.int64), name=SEC_ID_INDEX_NAME),
    )


def _to_non_negative_int_sec_ids(sec_id: Union[pd.Index, pd.Series, np.ndarray, Sequence[int]]) -> np.ndarray:
    if isinstance(sec_id, (pd.Index, pd.Series)):
        if not pd.api.types.is_integer_dtype(sec_id.dtype) or sec_id.isna().any():
            raise ValueError(f"`sec_id` must contain non-null integer ordinals, got dtype {sec_id.dtype}.")
        raw_arr = sec_id.to_numpy(dtype=np.int64)
    elif not isinstance(sec_id, np.ndarray) and len(sec_id) == 0:
        return np.empty(0, dtype=np.int64)
    else:
        raw_arr = np.asarray(sec_id)
        if raw_arr.dtype == np.bool_ or not np.issubdtype(raw_arr.dtype, np.integer):
            raise ValueError(f"`sec_id` must contain integer ordinals, got dtype {raw_arr.dtype}.")

    if np.any(raw_arr < 0):
        raise ValueError("`sec_id` must contain non-negative integer ordinals.")
    return raw_arr


@overload
def sec_id_to_center_samples(
    sec_id: Union[int, np.integer],
    *,
    sampling_rate_hz: float,
    offset_samples: float = 0.0,
) -> float: ...


@overload
def sec_id_to_center_samples(
    sec_id: pd.Series,
    *,
    sampling_rate_hz: float,
    offset_samples: float = 0.0,
) -> pd.Series: ...


@overload
def sec_id_to_center_samples(
    sec_id: pd.Index,
    *,
    sampling_rate_hz: float,
    offset_samples: float = 0.0,
) -> pd.Index: ...


@overload
def sec_id_to_center_samples(
    sec_id: Union[np.ndarray, Sequence[int]],
    *,
    sampling_rate_hz: float,
    offset_samples: float = 0.0,
) -> np.ndarray: ...


def sec_id_to_center_samples(
    sec_id,
    *,
    sampling_rate_hz: float,
    offset_samples: float = 0.0,
):
    """Calculate exact floating-point second center positions in samples from zero-based ``sec_id`` values.

    Computes ``offset_samples + (sec_id + 0.5) * sampling_rate_hz`` in ``float64``.

    .. note::
        ``sec_id`` values are zero-based ordinals relative to the start of a single gait sequence or walking bout.
        For aggregated multi-sequence tables whose rows come from different offsets, compute global centers directly
        from the stored bounds via ``df["sec_start_samples"] + (df["sec_end_samples"] - df["sec_start_samples"]) / 2``
        instead of passing a single ``offset_samples``.

    Parameters
    ----------
    sec_id
        Zero-based second ordinal(s) as an integer scalar, sequence, NumPy array, :class:`pandas.Index`, or
        :class:`pandas.Series`. Passing a :class:`pandas.MultiIndex` is rejected because aggregated sequences can
        have distinct offsets.
    sampling_rate_hz
        Sampling rate of the signal in Hz. Must be finite and strictly positive.
    offset_samples
        Optional sample offset of the sequence start relative to the recording start. Defaults to ``0.0``.

    Returns
    -------
    float or np.ndarray or pd.Index or pd.Series
        Exact ``float64`` center positions in samples: integer scalars return ``float``, ordinary sequences and
        NumPy arrays return ``np.ndarray``, and :class:`pandas.Index` / :class:`pandas.Series` inputs retain their
        respective container types.

    """
    rate = _validate_finite_number(sampling_rate_hz, "sampling_rate_hz", strictly_positive=True)
    offset = _validate_finite_number(offset_samples, "offset_samples")

    if isinstance(sec_id, pd.MultiIndex):
        raise TypeError(
            "Cannot compute centers directly from a MultiIndex because different sequences can have distinct offsets. "
            "Use `df['sec_start_samples'] + (df['sec_end_samples'] - df['sec_start_samples']) / 2` on the per-second "
            "DataFrame, or pass a single sequence's `sec_id` values with its `offset_samples`."
        )

    if isinstance(sec_id, (bool, np.bool_)):
        raise TypeError("`sec_id` must be non-negative integer ordinal(s), not bool.")

    if isinstance(sec_id, (int, np.integer)):
        if int(sec_id) < 0:
            raise ValueError(f"`sec_id` must contain non-negative integer ordinals, got {sec_id}.")
        return float(offset + (int(sec_id) + 0.5) * rate)

    raw_arr = _to_non_negative_int_sec_ids(sec_id)
    centers = offset + (raw_arr.astype(np.float64) + 0.5) * rate

    if isinstance(sec_id, pd.Series):
        return pd.Series(centers, index=sec_id.index, name="sec_center_samples", dtype=np.float64)
    if isinstance(sec_id, pd.Index):
        return pd.Index(centers, name="sec_center_samples", dtype=np.float64)
    return centers


def _validate_sec_id_level(index: pd.Index, *, require_sec_id: bool) -> None:
    sec_id_count = index.names.count(SEC_ID_INDEX_NAME)
    if sec_id_count == 0:
        if require_sec_id:
            raise ValueError(
                f"Per-second DataFrame index must contain a '{SEC_ID_INDEX_NAME}' level, got {list(index.names)}."
            )
        return
    if sec_id_count > 1:
        raise ValueError(f"Per-second DataFrame index must not contain duplicate '{SEC_ID_INDEX_NAME}' levels.")

    sec_id_level = index.get_level_values(SEC_ID_INDEX_NAME)
    if not pd.api.types.is_integer_dtype(sec_id_level.dtype) or sec_id_level.isna().any():
        raise ValueError(
            f"Per-second DataFrame '{SEC_ID_INDEX_NAME}' index level must contain non-null integer ordinals, "
            f"got dtype {sec_id_level.dtype}."
        )
    if len(sec_id_level) > 0 and (sec_id_level < 0).any():
        raise ValueError(
            f"Per-second DataFrame '{SEC_ID_INDEX_NAME}' index level must contain non-negative integer ordinals."
        )


def validate_sec_bounds(
    df: pd.DataFrame,
    *,
    require_sec_id: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate per-second table schema and return ``(sec_start_samples, sec_end_samples)`` as ``float64`` arrays.

    Checks that ``df`` is a DataFrame without duplicate column names, has a unique index, contains
    ``sec_start_samples`` and ``sec_end_samples``, and has finite bounds with
    ``sec_end_samples > sec_start_samples`` for every row. When a ``sec_id`` index level is present (or required),
    it must contain non-null, non-negative integer ordinals.

    Parameters
    ----------
    df
        Per-second parameter DataFrame to validate.
    require_sec_id
        If True (default), require that ``df.index.names`` contains a ``sec_id`` level name with non-negative
        integer ordinals (without requiring ordinals to be contiguous).

    Returns
    -------
    sec_start_samples
        1D ``float64`` array of inclusive interval starts in samples.
    sec_end_samples
        1D ``float64`` array of exclusive interval ends in samples.

    Raises
    ------
    TypeError
        If ``df`` is not a :class:`pandas.DataFrame`.
    ValueError
        If ``df`` has duplicate columns, a non-unique index, missing bound columns, a missing or invalid ``sec_id``
        index level, non-numeric or non-finite bounds, or any row with ``sec_end_samples <= sec_start_samples``.

    Notes
    -----
    This validates row-level schema and bound validity only. Single-sequence ordering, contiguity, and outer-group
    checks required for region mapping are performed by
    :func:`~mobgap.utils.interpolation.naive_sec_paras_to_regions`.

    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")
    if df.columns.has_duplicates:
        dupes = df.columns[df.columns.duplicated()].unique().tolist()
        raise ValueError(f"Per-second DataFrame contains duplicate columns: {dupes}.")
    missing_cols = [col for col in SEC_BOUND_COLS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Per-second DataFrame is missing required bound columns: {missing_cols}. "
            f"Expected columns {list(SEC_BOUND_COLS)}."
        )
    _validate_sec_id_level(df.index, require_sec_id=require_sec_id)
    if not df.index.is_unique:
        raise ValueError("Per-second DataFrame index must be unique.")

    try:
        starts = df[SEC_START_COL].to_numpy(dtype=np.float64, na_value=np.nan)
        ends = df[SEC_END_COL].to_numpy(dtype=np.float64, na_value=np.nan)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Columns {list(SEC_BOUND_COLS)} must contain finite numeric sample coordinates.") from exc

    if len(starts) > 0:
        if not (np.all(np.isfinite(starts)) and np.all(np.isfinite(ends))):
            raise ValueError(f"Columns {list(SEC_BOUND_COLS)} must contain only finite values.")
        if not np.all(ends > starts):
            raise ValueError(f"All rows must satisfy `{SEC_END_COL} > {SEC_START_COL}`.")

    return starts, ends


def _check_aligned_with_ref(
    frame: pd.DataFrame,
    starts: np.ndarray,
    ends: np.ndarray,
    *,
    ref_index: pd.Index,
    ref_starts: np.ndarray,
    ref_ends: np.ndarray,
    atol: float,
) -> None:
    if list(frame.index.names) != list(ref_index.names):
        raise ValueError(
            f"All per-second DataFrames must have identical index names: "
            f"{list(frame.index.names)} != {list(ref_index.names)}."
        )
    if not frame.index.equals(ref_index):
        raise ValueError("All per-second DataFrames must have identical index labels and row order.")
    if not (np.allclose(starts, ref_starts, rtol=0.0, atol=atol) and np.allclose(ends, ref_ends, rtol=0.0, atol=atol)):
        raise ValueError(f"Per-second sample bounds ({SEC_START_COL}, {SEC_END_COL}) do not match across inputs.")


def combine_sec_parameters(*frames: pd.DataFrame, atol: float = 1e-9) -> pd.DataFrame:
    """Combine multiple per-second parameter DataFrames after verifying identical indices and sample bounds.

    All input DataFrames must share the exact same index names, labels, and row order, contain matching
    ``sec_start_samples`` and ``sec_end_samples`` bounds (within ``atol``), and define disjoint parameter columns.
    The returned DataFrame contains one copy of ``sec_start_samples`` and ``sec_end_samples`` followed by all
    parameter columns in input order.

    Parameters
    ----------
    *frames
        One or more per-second parameter DataFrames conforming to the ``sec_id`` + ``sec_start_samples`` /
        ``sec_end_samples`` schema.
    atol
        Absolute tolerance in samples used to compare ``sec_start_samples`` and ``sec_end_samples`` across frames.
        Defaults to ``1e-9``.

    Returns
    -------
    pd.DataFrame
        Combined per-second DataFrame with ``sec_start_samples``, ``sec_end_samples``, and all parameter columns.

    """
    if not frames:
        raise ValueError("At least one per-second DataFrame must be provided.")
    tol = _validate_finite_number(atol, "atol", non_negative=True)

    ref = frames[0]
    ref_starts, ref_ends = validate_sec_bounds(ref)

    seen_param_cols: set[str] = set()
    param_blocks: list[pd.DataFrame] = []

    ref_param_cols = [col for col in ref.columns if col not in SEC_BOUND_COLS]
    seen_param_cols.update(ref_param_cols)
    if ref_param_cols:
        param_blocks.append(ref[ref_param_cols])

    for frame in frames[1:]:
        starts, ends = validate_sec_bounds(frame)
        _check_aligned_with_ref(
            frame,
            starts,
            ends,
            ref_index=ref.index,
            ref_starts=ref_starts,
            ref_ends=ref_ends,
            atol=tol,
        )

        param_cols = [col for col in frame.columns if col not in SEC_BOUND_COLS]
        overlapping = seen_param_cols.intersection(param_cols)
        if overlapping:
            raise ValueError(f"Duplicate parameter columns across per-second DataFrames: {sorted(overlapping)}.")
        seen_param_cols.update(param_cols)
        if param_cols:
            param_blocks.append(frame[param_cols])

    bounds_df = pd.DataFrame({SEC_START_COL: ref_starts, SEC_END_COL: ref_ends}, index=ref.index)
    if not param_blocks:
        return bounds_df
    return pd.concat([bounds_df, *param_blocks], axis=1)


def _empty_sec_df(
    value_columns: Sequence[str],
    *,
    index_names: Sequence[str] = (SEC_ID_INDEX_NAME,),
) -> pd.DataFrame:
    """Create a typed empty per-second DataFrame with ``sec_start_samples``, ``sec_end_samples``, and value columns."""
    cols = {
        SEC_START_COL: pd.Series(dtype=np.float64),
        SEC_END_COL: pd.Series(dtype=np.float64),
        **{col: pd.Series(dtype=np.float64) for col in value_columns},
    }
    if len(index_names) == 1:
        index: pd.Index = pd.Index([], dtype=np.int64, name=index_names[0])
    else:
        index = pd.MultiIndex.from_arrays(
            [pd.Index([], dtype=np.int64) for _ in index_names],
            names=list(index_names),
        )
    return pd.DataFrame(cols, index=index)


__all__ = [
    "SEC_BOUND_COLS",
    "SEC_END_COL",
    "SEC_ID_INDEX_NAME",
    "SEC_START_COL",
    "combine_sec_parameters",
    "create_sec_grid",
    "sec_id_to_center_samples",
    "validate_sec_bounds",
]
