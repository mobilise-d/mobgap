# ruff: noqa: D205
"""
Load and split a raw CWA recording
==================================

If you record with an Axivity AX6 sensor, you do not need to convert ``.cwa``
files to CSV before loading them into mobgap. :class:`~mobgap.data.AX6Dataset`
reads CWA files directly through the Rust reader ``cwa_reader_rs`` (install with
``pip install 'mobgap[ax6]'``) and loads only the time window you request.

Pass the dataset the timezone of the computer that synchronized the sensor
clock so mobgap can determine the device's fixed UTC offset. Timestamps are
returned in that timezone by default; pass ``output_timezone="utc"`` for UTC.
To define which time windows become dataset rows, pass either a DataFrame with
``start_time`` and ``end_time`` columns or a splitter function that builds that
table from recording metadata. The built-in splitters cover fixed intervals,
local days, UTC days, and hours.

Below, we split a small Open Movement example recording into 5-minute blocks and
then into two custom 20-second test windows to verify that each subset loads
only its requested slice. See the example file's
`source and license notes <https://github.com/mobilise-d/mobgap/blob/main/example_data/data/ax6/README.md>`_.
"""

# %%
from functools import partial

import pandas as pd
from mobgap.data import (
    AX6Dataset,
    get_example_cwa_data_path,
    split_at_frequency,
)

common_options = {
    "path": get_example_cwa_data_path(),
    "tz": "Europe/London",  # Use the configuration computer's timezone for your files.
    "participant_metadata": {
        "height_m": 1.7,
        "sensor_height_m": 1.0,
        "cohort": "HA",
    },
    "recording_metadata": {"measurement_condition": "free_living"},
}

# %%
# Split the recording into fixed 5-minute windows aligned to UTC boundaries.
# Wrapping the module-level splitter with ``partial`` keeps it serializable for
# ``tpcp`` and ``joblib``, so worker processes can clone the dataset.
by_five_minutes = AX6Dataset(
    **common_options,
    splitter=partial(split_at_frequency, frequency="5min", label="five_minute"),
)

# %%
# Select the first window and read its sensor-frame IMU data. Check the index
# timestamps (localized to ``Europe/London``) and the sensor-frame column names
# (``acc_x``/``y``/``z`` and ``gyr_x``/``y``/``z``). Only this slice is read
# from disk.
first_window = by_five_minutes.get_subset(recording="five_minute_1")
first_window.data_ss.head()

# %%
# If you already know the exact intervals of your tests, pass a DataFrame with
# ``start_time`` and ``end_time`` columns instead of a splitter function. Here
# we define two 20-second test windows starting at recording onset and 2 minutes
# later.
start = by_five_minutes.index.iloc[0].start_time
test_list = pd.DataFrame(
    {
        "test": ["walk_1", "walk_2"],
        "start_time": [start, start + pd.Timedelta(minutes=2)],
        "end_time": [
            start + pd.Timedelta(seconds=20),
            start + pd.Timedelta(minutes=2, seconds=20),
        ],
    }
)
by_test = AX6Dataset(**common_options, splitter=test_list)

# %%
# Inspect ``walk_2``: its first timestamp starts 2 minutes after ``start``,
# matching the second row of ``test_list``. To inspect all available windows on
# either dataset, read ``dataset.index``.
by_test.get_subset(test="walk_2").data_ss.head()
