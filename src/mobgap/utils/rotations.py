"""Utility functions to handle rotations."""

from typing import Optional

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from mobgap._gaitmap.utils.rotations import rotate_dataset_series
from mobgap.utils.dtypes import _get_frame_and_complete_sensor_groups


def flip_dataset(dataset: pd.DataFrame, rotation: Optional[Rotation]) -> pd.DataFrame:
    """Apply a right-angle rotation to every sample of a single-sensor dataset.

    The rotation swaps and changes the signs of axes, so the original sample values
    are preserved exactly. Both sensor and body frame data are supported.

    Parameters
    ----------
    dataset
        Dataframe with at least one complete 3-axis sensor group (acceleration and/or gyroscope)
        in the sensor or body frame. Partial axis sets for a present sensor are rejected.
    rotation
        A single SciPy rotation whose matrix contains only 0, 1, and -1 (within
        floating-point tolerance). Use ``None`` to return a copy without rotation.

    Returns
    -------
    pd.DataFrame
        A copy with the rotation applied to all present sensor groups.
        The index, column order, and any other columns are preserved.

    Raises
    ------
    ValueError
        If ``rotation`` contains multiple rotations or is not a 90-degree-step rotation.
    AssertionError
        If ``dataset`` does not contain at least one complete 3-axis sensor group of a single frame (sensor or body),
        contains an incomplete axis set for a sensor, or mixes columns from multiple frames.

    """
    result = dataset.copy()
    if rotation is None:
        return result
    if not rotation.single:
        raise ValueError("Only a single rotation is allowed.")

    matrix = rotation.as_matrix()
    if not np.allclose(matrix, np.round(matrix), atol=1e-8):
        raise ValueError("Only rotations in 90-degree steps around the axes are allowed.")
    matrix = np.round(matrix).astype(int)

    _, column_groups = _get_frame_and_complete_sensor_groups(dataset, ["sensor", "body"])
    for columns in column_groups:
        for output_axis, row in enumerate(matrix):
            source_axis = np.flatnonzero(row)[0]
            result[columns[output_axis]] = dataset[columns[source_axis]] * row[source_axis]
    return result


__all__ = ["flip_dataset", "rotate_dataset_series"]
