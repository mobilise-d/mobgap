import pandas as pd
import pytest
from pandas._testing import assert_frame_equal
from scipy.spatial.transform import Rotation

from mobgap.utils.rotations import flip_dataset, rotate_dataset_series


def test_flip_dataset_supports_sensor_frame_data():
    data = pd.DataFrame(
        {
            "acc_x": [1.0, 2.0],
            "acc_y": [3.0, 4.0],
            "acc_z": [5.0, 6.0],
            "gyr_x": [7.0, 8.0],
            "gyr_y": [9.0, 10.0],
            "gyr_z": [11.0, 12.0],
        }
    )

    result = flip_dataset(data, Rotation.from_euler("z", 90, degrees=True))

    expected = pd.DataFrame(
        {
            "acc_x": [-3.0, -4.0],
            "acc_y": [1.0, 2.0],
            "acc_z": [5.0, 6.0],
            "gyr_x": [-9.0, -10.0],
            "gyr_y": [7.0, 8.0],
            "gyr_z": [11.0, 12.0],
        }
    )
    assert_frame_equal(result, expected)


def test_flip_dataset_rejects_data_with_multiple_complete_frames():
    data = pd.DataFrame(
        {
            "acc_x": [1.0, 2.0],
            "acc_y": [3.0, 4.0],
            "acc_z": [5.0, 6.0],
            "gyr_x": [7.0, 8.0],
            "gyr_y": [9.0, 10.0],
            "gyr_z": [11.0, 12.0],
            "acc_is": [13.0, 14.0],
            "acc_ml": [15.0, 16.0],
            "acc_pa": [17.0, 18.0],
            "gyr_is": [19.0, 20.0],
            "gyr_ml": [21.0, 22.0],
            "gyr_pa": [23.0, 24.0],
        }
    )

    with pytest.raises(AssertionError, match=r"multiple coordinate frames"):
        flip_dataset(data, Rotation.from_euler("z", 90, degrees=True))


def test_flip_dataset_still_supports_body_frame_data():
    data = pd.DataFrame(
        {
            "acc_is": [1.0, 2.0],
            "acc_ml": [3.0, 4.0],
            "acc_pa": [5.0, 6.0],
            "gyr_is": [7.0, 8.0],
            "gyr_ml": [9.0, 10.0],
            "gyr_pa": [11.0, 12.0],
        }
    )

    result = flip_dataset(data, Rotation.from_euler("z", 90, degrees=True))

    expected = pd.DataFrame(
        {
            "acc_is": [-3.0, -4.0],
            "acc_ml": [1.0, 2.0],
            "acc_pa": [5.0, 6.0],
            "gyr_is": [-9.0, -10.0],
            "gyr_ml": [7.0, 8.0],
            "gyr_pa": [11.0, 12.0],
        }
    )
    assert_frame_equal(result, expected)


def test_flip_dataset_applies_one_rotation_to_all_samples_without_changing_input():
    data = pd.DataFrame(
        {
            "acc_x": [1.0, 2.0],
            "acc_y": [3.0, 4.0],
            "acc_z": [5.0, 6.0],
            "gyr_x": [7.0, 8.0],
            "gyr_y": [9.0, 10.0],
            "gyr_z": [11.0, 12.0],
            "sample_label": ["first", "second"],
        },
        index=pd.Index([10, 20], name="sample"),
    )
    original = data.copy(deep=True)

    result = flip_dataset(data, Rotation.from_euler("x", 180, degrees=True))

    expected = data.copy()
    expected[["acc_y", "acc_z", "gyr_y", "gyr_z"]] *= -1
    assert_frame_equal(result, expected)
    assert_frame_equal(data, original)


def test_flip_dataset_none_returns_independent_copy():
    data = pd.DataFrame({col: [1.0] for col in ("acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z")})

    result = flip_dataset(data, None)

    assert_frame_equal(result, data)
    assert result is not data


@pytest.mark.parametrize("rotation", [Rotation.from_euler("z", 45, degrees=True), Rotation.identity(2)])
def test_flip_dataset_rejects_rotations_that_cannot_be_applied_as_axis_flips(rotation):
    data = pd.DataFrame({col: [1.0] for col in ("acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z")})

    with pytest.raises(ValueError, match="Only"):
        flip_dataset(data, rotation)


@pytest.mark.parametrize(
    "columns",
    [
        ("acc_x", "acc_y", "acc_z"),
        ("gyr_x", "gyr_y", "gyr_z"),
        ("acc_is", "acc_ml", "acc_pa"),
        ("gyr_is", "gyr_ml", "gyr_pa"),
    ],
)
def test_flip_dataset_supports_single_sensor_subset(columns):
    data = pd.DataFrame({columns[0]: [1.0, 2.0], columns[1]: [3.0, 4.0], columns[2]: [5.0, 6.0], "extra": ["a", "b"]})

    result = flip_dataset(data, Rotation.from_euler("z", 90, degrees=True))

    expected = pd.DataFrame(
        {columns[0]: [-3.0, -4.0], columns[1]: [1.0, 2.0], columns[2]: [5.0, 6.0], "extra": ["a", "b"]}
    )
    assert_frame_equal(result, expected)


@pytest.mark.parametrize(
    ("columns", "match"),
    [
        (("acc_x", "acc_y"), r"missing the following columns required by this algorithm: \['acc_z'\]"),
        (
            ("acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y"),
            r"missing the following columns required by this algorithm: \['gyr_z'\]",
        ),
        (("acc_x", "acc_y", "acc_z", "gyr_is", "gyr_ml", "gyr_pa"), r"multiple coordinate frames"),
        (("acc_x", "acc_y", "acc_z", "acc_gx", "acc_gy", "acc_gz"), r"multiple coordinate frames"),
        (("extra",), r"does not match any of the potential frames"),
    ],
)
def test_flip_dataset_rejects_incomplete_or_mixed_sensor_columns(columns, match):
    data = pd.DataFrame({col: [1.0] for col in columns})

    with pytest.raises(AssertionError, match=match):
        flip_dataset(data, Rotation.from_euler("z", 90, degrees=True))


@pytest.mark.parametrize("columns", [("acc_x", "acc_y", "acc_z"), ("gyr_x", "gyr_y", "gyr_z")])
def test_rotate_dataset_series_supports_single_sensor_subset(columns):
    data = pd.DataFrame({columns[0]: [1.0, 2.0], columns[1]: [3.0, 4.0], columns[2]: [5.0, 6.0], "extra": ["a", "b"]})
    rotations = Rotation.from_euler("z", [[90], [90]], degrees=True)

    result = rotate_dataset_series(data, rotations)

    expected = pd.DataFrame(
        {columns[0]: [-3.0, -4.0], columns[1]: [1.0, 2.0], columns[2]: [5.0, 6.0], "extra": ["a", "b"]}
    )
    assert_frame_equal(result, expected)


def test_rotate_dataset_series_rejects_incomplete_sensor_columns():
    data = pd.DataFrame({"acc_x": [1.0], "acc_y": [2.0], "acc_z": [3.0], "gyr_x": [4.0]})
    rotations = Rotation.from_euler("z", [[90]], degrees=True)

    with pytest.raises(
        AssertionError,
        match=r"in the sensor frame, as it is missing the following columns required by this algorithm: \['gyr_y', 'gyr_z'\]",
    ):
        rotate_dataset_series(data, rotations)


def test_rotate_dataset_series_rejects_mixed_frames():
    data = pd.DataFrame(
        {"acc_x": [1.0], "acc_y": [2.0], "acc_z": [3.0], "acc_is": [4.0], "acc_ml": [5.0], "acc_pa": [6.0]}
    )
    rotations = Rotation.from_euler("z", [[90]], degrees=True)

    with pytest.raises(AssertionError, match=r"multiple coordinate frames"):
        rotate_dataset_series(data, rotations)
