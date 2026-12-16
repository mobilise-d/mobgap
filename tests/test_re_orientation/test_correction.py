import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from scipy.spatial.transform import Rotation

from mobgap.consts import SF_SENSOR_COLS
from mobgap.re_orientation import ReorientationMethodDM
from mobgap.utils.conversions import to_body_frame


@pytest.mark.parametrize("gravity_angle", [0, 90, -90, 180])
@pytest.mark.parametrize("pa_angle", [0, 180])
@pytest.mark.parametrize("mode", ["full", "trust_gravity"])
def test_dm_corrects_all_mounting_families(gravity_angle, pa_angle, mode):
    from mobgap.utils.rotations import flip_dataset

    time = np.arange(1000) / 100
    nominal = pd.DataFrame(
        {
            "acc_x": 9.81 + np.sin(2 * np.pi * 1.2 * time),
            "acc_y": np.zeros(1000),
            "acc_z": np.cos(2 * np.pi * 1.2 * time),
            "gyr_x": np.ones(1000),
            "gyr_y": np.ones(1000) * 2,
            "gyr_z": np.ones(1000) * 3,
        },
        index=pd.Index(np.arange(1000) + 100, name="sample"),
    )
    raw = flip_dataset(nominal, Rotation.from_euler("x", -pa_angle, degrees=True))
    raw = flip_dataset(raw, Rotation.from_euler("z", -gravity_angle, degrees=True))
    original = raw.copy(deep=True)
    algo = ReorientationMethodDM(correction_mode=mode).detect_correct(raw, sampling_rate_hz=100)
    assert_frame_equal(raw, original)
    assert algo.correction_ == algo.result_.correction_rotations
    assert algo.correction_applied_ == algo.result_.correction_applied
    if mode == "trust_gravity" and gravity_angle == 0:
        assert_frame_equal(algo.corrected_data_, to_body_frame(raw))
    else:
        assert_frame_equal(algo.corrected_data_, to_body_frame(nominal))


@pytest.mark.parametrize("gravity", [0.0, -9.8])
def test_dm_unresolved_fallback(gravity):
    data = pd.DataFrame([[gravity, 0, 0, 1, 2, 3]] * 10, columns=SF_SENSOR_COLS)
    algo = ReorientationMethodDM(
        correction_mode="full", gravity_detection_error_type="ignore", pa_direction_detection_error_type="ignore"
    ).detect_correct(data, sampling_rate_hz=100)
    assert algo.result_.orientation_resolved is False
    assert algo.result_.unresolved_reason == ("gravity" if gravity == 0 else "pa_direction")
    expected = to_body_frame(data)
    if gravity != 0:
        expected[["acc_is", "acc_ml", "gyr_is", "gyr_ml"]] *= -1
    assert_frame_equal(algo.corrected_data_, expected)


def test_dm_corrects_acc_only_data():
    from mobgap.utils.rotations import flip_dataset

    time = np.arange(1000) / 100
    nominal = pd.DataFrame(
        {
            "acc_x": 9.81 + np.sin(2 * np.pi * 1.2 * time),
            "acc_y": np.zeros(1000),
            "acc_z": np.cos(2 * np.pi * 1.2 * time),
        }
    )
    raw = flip_dataset(nominal, Rotation.from_euler("x", 180, degrees=True))
    raw = flip_dataset(raw, Rotation.from_euler("z", -90, degrees=True))

    algo = ReorientationMethodDM(correction_mode="full").detect_correct(raw, sampling_rate_hz=100)

    assert_frame_equal(algo.corrected_data_, to_body_frame(nominal))
