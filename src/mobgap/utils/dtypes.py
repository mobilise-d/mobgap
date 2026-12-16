"""Helper to validate and convert common data types used in mobgap."""

from collections.abc import Mapping, Sequence
from typing import Any, Callable, Final, Literal, Optional, TypeAlias, TypeVar, Union

import numpy as np
import pandas as pd

from mobgap.consts import (
    BF_ACC_COLS,
    BF_GYR_COLS,
    BGF_ACC_COLS,
    BGF_GYR_COLS,
    COLS_PER_FRAME,
    GF_ACC_COLS,
    GF_GYR_COLS,
    SF_ACC_COLS,
    SF_GYR_COLS,
)

_SENSOR_GROUPS_PER_FRAME: Final[dict[str, tuple[list[str], ...]]] = {
    "sensor": (SF_ACC_COLS, SF_GYR_COLS),
    "body": (BF_ACC_COLS, BF_GYR_COLS),
    "global": (GF_ACC_COLS, GF_GYR_COLS),
    "global_body": (BGF_ACC_COLS, BGF_GYR_COLS),
}

# : Type alias for dataframe-like objects.
DfLike: TypeAlias = Union[pd.Series, pd.DataFrame, np.ndarray]
# : The type variable for dataframe-like objects.
DfLikeT = TypeVar("DfLikeT", bound=DfLike)


def is_dflike(data: Any) -> bool:
    """Check if the passed data is dataframe-like.

    This includes pandas dataframes and series, as well as numpy arrays.

    Parameters
    ----------
    data
        The data to check.

    Returns
    -------
    bool
        Whether the passed data is dataframe-like.

    """
    return isinstance(data, (pd.Series, pd.DataFrame, np.ndarray))


def dflike_as_2d_array(
    data: DfLikeT,
) -> tuple[np.ndarray, Optional[pd.Index], Callable[[np.ndarray, Optional[pd.Index]], DfLikeT]]:
    """Convert the passed data to a 2d numpy array and return a function to convert it back to the original datatype.

    We expect that each row in the data represents one timepoint and each column represents one sensor axis.
    The returned data is reshaped in a way that the first dimension represents the timepoints and the second dimension
    represents the sensor axes.

    This supports the following conversions:

    - ``pd.Series`` with length ``n``-> ``np.ndarray`` with shape ``(n, 1)``
    - ``pd.DataFrame`` with shape ``(m_cols, n_rows)`` -> ``np.ndarray`` with shape ``(n_rows, m_cols)``
    - ``np.ndarray`` with shape ``(n)`` -> ``np.ndarray`` with shape ``(n, 1)``
    - ``np.ndarray`` with shape ``(m, n)`` -> ``np.ndarray`` with shape ``(m, n)``

    Arrays with 0 or more than 2 dimensions are not supported.
    Conversion of ``pd.DataFrame`` and ``pd.Series`` objects will attempt to not copy the data and will preserve the
    index.

    The returned numpy array and index can be passed into the returned function to convert the data back to the original
    datatype.
    We return the index as well, to allow for potential manipulation of the index during the conversion.
    For example, when you want to resample the data, you can pass the index to the resampling function and then pass
    the resampled data and the resampled index to the returned function to convert the resampled data back to the same
    datatype as the original data.

    Parameters
    ----------
    data
        The data to convert.
        Must be dataframe-like (i.e. a dataframe, series, or numpy array).

    Returns
    -------
    np.ndarray
        The data as a 2d numpy array.
    Optional[pd.Index]
        The index of the passed data.
        This is only returned if the passed data is a ``pd.Series`` or ``pd.DataFrame``.
        Otherwise, ``None`` is returned.
    Callable[[np.ndarray, Optional[pd.Index]], DfLike]
        A function to convert the data back to the original datatype.
        This can be used to convert the results of a data transformation performed on the converted array back to the
        original datatype.
        Note, that these functions will attempt to not copy the data when converting back to a pandas object.

    """
    if not is_dflike(data):
        raise TypeError("The passed data is not dataframe-like (i.e. a dataframe, series, or numpy array).")

    if isinstance(data, np.ndarray):
        if data.ndim > 2 or data.ndim == 0:
            raise ValueError("The passed data must have 1 or 2 dimensions.")
        if data.ndim == 1:
            return data.reshape(-1, 1), None, lambda x, _: x.reshape(-1)
        return data, None, lambda x, _: x

    if isinstance(data, pd.Series):
        return (
            data.to_numpy(copy=False).reshape(-1, 1),
            data.index,
            lambda x, i: pd.Series(x.reshape(data.shape), index=i, copy=False, name=data.name),
        )

    return (
        data.to_numpy(copy=False),
        data.index,
        lambda x, i: pd.DataFrame(x, columns=data.columns, index=i, copy=False),
    )


def _missing_columns_message(frame: str, missing_cols: Sequence[str]) -> str:
    return (
        f"The passed data is no valid imu data in the {frame} frame, as it is missing the following columns "
        f"required by this algorithm: {missing_cols}."
    )


def _infer_single_matching_frame(
    data_cols: set[str],
    potential_frames: Sequence[Literal["sensor", "body", "global", "global_body"]],
) -> Optional[Literal["sensor", "body", "global", "global_body"]]:
    known_columns = set().union(*(COLS_PER_FRAME[frame] for frame in potential_frames))
    present_known = data_cols & known_columns
    if not present_known:
        return None
    matching_frames = [frame for frame in potential_frames if present_known <= set(COLS_PER_FRAME[frame])]
    return matching_frames[0] if len(matching_frames) == 1 else None


def assert_is_sensor_data(
    data: pd.DataFrame,
    frame: Literal["sensor", "body", "global", "global_body"],
    *,
    required_columns: Optional[Sequence[str]] = None,
) -> None:
    """Check if the passed dataframe contains sensor frame data.

    By default, all acceleration and gyroscope columns of the frame are required.

    Parameters
    ----------
    data
        The dataframe to check.
    frame
        The frame to check for.
        Must be one of "sensor", "body", "global", or "global_body".
        Depending on the frame the dataframe must contain the corresponding columns.
    required_columns
        Explicit column names required in ``data``. If ``None``, all acceleration and gyroscope columns of ``frame``
        are required.

    Raises
    ------
    AssertionError
        If ``data`` is not a DataFrame or is missing any required columns.
    ValueError
        If ``frame`` is not a recognized frame name.

    """
    if not isinstance(data, pd.DataFrame):
        raise AssertionError("The passed data is no valid imu data, as it is not a pandas dataframe.")  # noqa: TRY004
    try:
        frame_cols = COLS_PER_FRAME[frame]
    except KeyError as e:
        raise ValueError(f"Unknown frame {frame}. Must be one of {list(COLS_PER_FRAME.keys())}.") from e
    missing_cols = sorted(set(frame_cols if required_columns is None else required_columns) - set(data.columns))
    if missing_cols:
        raise AssertionError(_missing_columns_message(frame, missing_cols))


def get_frame_definition(
    data: pd.DataFrame,
    potential_frames: list[Literal["sensor", "body", "global", "global_body"]],
    *,
    required_columns: Optional[Mapping[str, Sequence[str]]] = None,
) -> Literal["sensor", "body", "global", "global_body"]:
    """Identify which coordinate frame matches the columns of ``data``.

    Returns the first frame in ``potential_frames`` whose required columns are all present in ``data``, or raises
    ``AssertionError`` if none match. By default, a frame matches only when all of its acceleration and gyroscope
    columns are present. Pass ``required_columns`` as a mapping from each frame name in ``potential_frames`` to a
    smaller sequence of required column names to accept partial IMU datasets.
    """
    if not isinstance(data, pd.DataFrame):
        raise AssertionError("The passed data is no valid imu data, as it is not a pandas dataframe.")  # noqa: TRY004
    missing_per_frame: dict[str, list[str]] = {}
    for frame in potential_frames:
        frame_required = None if required_columns is None else required_columns[frame]
        try:
            assert_is_sensor_data(data, frame, required_columns=frame_required)
        except AssertionError:
            expected = COLS_PER_FRAME[frame] if frame_required is None else frame_required
            missing_per_frame[frame] = sorted(set(expected) - set(data.columns))
            continue
        return frame

    inferred_frame = _infer_single_matching_frame(set(data.columns), potential_frames)
    if inferred_frame is not None:
        raise AssertionError(_missing_columns_message(inferred_frame, missing_per_frame[inferred_frame]))

    raise AssertionError(
        f"The passed data is no valid imu data, as it does not match any of the potential frames: {potential_frames}. "
        f"Missing columns required by this algorithm per frame: {missing_per_frame}."
    )


def _get_frame_and_complete_sensor_groups(
    data: pd.DataFrame,
    potential_frames: list[Literal["sensor", "body", "global", "global_body"]],
) -> tuple[Literal["sensor", "body", "global", "global_body"], tuple[list[str], ...]]:
    """Identify the frame and return all present complete 3-axis sensor column groups.

    At least one complete 3-axis sensor group (e.g. accelerometer or gyroscope) must be present, and any sensor with
    at least one axis present must include all three of its axes.
    """
    if not isinstance(data, pd.DataFrame):
        raise AssertionError("The passed data is no valid imu data, as it is not a pandas dataframe.")  # noqa: TRY004

    for frame in potential_frames:
        if frame not in COLS_PER_FRAME:
            raise ValueError(f"Unknown frame {frame}. Must be one of {list(COLS_PER_FRAME.keys())}.")

    data_cols = set(data.columns)
    all_present_frames = [frame for frame, cols in COLS_PER_FRAME.items() if data_cols & set(cols)]
    if len(all_present_frames) > 1:
        raise AssertionError(
            f"The passed data contains columns from multiple coordinate frames ({all_present_frames}), "
            "which is ambiguous. Pass columns from a single coordinate frame."
        )

    if len(all_present_frames) == 1 and all_present_frames[0] in potential_frames:
        frame = all_present_frames[0]
        present_groups = [group for group in _SENSOR_GROUPS_PER_FRAME[frame] if data_cols & set(group)]
        missing_cols = sorted(col for group in present_groups for col in group if col not in data_cols)
        if missing_cols:
            raise AssertionError(_missing_columns_message(frame, missing_cols))
        return frame, tuple(present_groups)

    if len(potential_frames) == 1:
        frame = potential_frames[0]
        raise AssertionError(_missing_columns_message(frame, sorted(set(COLS_PER_FRAME[frame]) - data_cols)))

    missing_per_frame = {frame: sorted(set(COLS_PER_FRAME[frame]) - data_cols) for frame in potential_frames}
    raise AssertionError(
        f"The passed data is no valid imu data, as it does not match any of the potential frames: {potential_frames}. "
        f"Missing columns required by this algorithm per frame: {missing_per_frame}."
    )


__all__ = [
    "DfLike",
    "DfLikeT",
    "assert_is_sensor_data",
    "dflike_as_2d_array",
    "get_frame_definition",
    "is_dflike",
]
