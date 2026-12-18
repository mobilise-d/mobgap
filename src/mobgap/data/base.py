"""Base classes for all fundamental dataset types."""

from typing import Literal, NamedTuple, Optional, TypedDict, Union

import pandas as pd
from tpcp import Dataset

from mobgap._docutils import make_filldoc
from mobgap.consts import BF_SENSOR_COLS, SF_SENSOR_COLS
from mobgap.utils.dtypes import _get_frame_and_complete_sensor_groups

IMU_DATA_DTYPE = dict[str, pd.DataFrame]

base_gait_dataset_docfiller_dict = {
    "general_dataset_args": """
    assume_correctly_aligned_to_body_frame
        Whether the single-sensor recording exposed via ``data_ss`` is assumed to be mounted in the expected
        Mobilise-D lower-back orientation so its sensor axes align with the anatomical body axes
        (``x -> is``, ``y -> ml``, ``z -> pa``).

        - If ``True``, ``data_ss`` returns the single-sensor IMU channels in the **body frame**
          (``acc_is``, ``acc_ml``, ``acc_pa``, ``gyr_is``, ``gyr_ml``, ``gyr_pa``), enabling algorithms and
          pipelines that require body-frame input without silent relabeling.
        - If ``False``, ``data_ss`` keeps the IMU channels in the **sensor frame**
          (``acc_x``, ``acc_y``, ``acc_z``, ``gyr_x``, ``gyr_y``, ``gyr_z``). Use this whenever mounting
          orientation is unknown, unverified, or may change during a recording so that orientation-dependent
          algorithms fail loudly unless reorientation or orientation-invariant alternatives are used.

        The multi-sensor ``data`` dictionary always remains in the raw sensor frame.
    groupby_cols
        Columns to group the data by. See :class:`~tpcp.Dataset` for details.
    subset_index
        The selected subset of the index. See :class:`~tpcp.Dataset` for details.
    """,
    "dataset_memory_args": """
    memory
        A joblib memory object to cache the results of the data loading.
        This is highly recommended, if you have many large data files.
        Otherwise, the initial index creation can take a long time.
    """,
    "common_dataset_data_attrs": """
    data
        The raw IMU data of all available sensors.
        This is a dictionary with the sensor name as key and the data as value.
    data_ss
        The IMU data of the "single sensor".
        Compared to ``data``, this is only the data of a single sensor and is the primary input to MobGap pipelines.
        Which sensor is considered the "single sensor" might be different for each dataset.
        Most datasets use a configuration of ``single_sensor_name=...`` or ``single_sensor_position=...`` to allow
        the user to select the sensor.
        When ``assume_correctly_aligned_to_body_frame=True``, the IMU axes are returned in the body frame
        (``acc_is``, ``acc_ml``, ``acc_pa``, ...); when ``False``, they remain in the sensor frame
        (``acc_x``, ``acc_y``, ``acc_z``, ...).
    sampling_rate_hz
        The sampling rate of the IMU data in Hz.
    participant_metadata
        General participant metadata. Contains at least the keys listed in
        :class:`~mobgap.data.base.ParticipantMetadata`.
    recording_metadata
        General recording metadata. Contains at least the keys listed in :class:`~mobgap.data.base.RecordingMetadata`.
    """,
    "common_dataset_reference_attrs": """
    reference_parameters_
        Parsed reference parameters.
        This contains the reference parameters in a format that can be used as input and output to many of the mobgap
        algorithms.
        See :func:`~mobgap.data.base.ReferenceData` for details.
        Note that these reference parameters are expected to be relative to the start of the recording and all timing
        parameters (like the start and end of a walking bout) are expected to be in samples.
    reference_parameters_relative_to_wb_
        Same as ``reference_parameters_``, but all timing parameters are relative to the start of the walking bout.
        This is useful for algorithms that only act in the context of a walking bout.
    reference_sampling_rate_hz_
        The sampling rate of the reference data in Hz.
    """,
    "dataset_classvars": """
    UNITS
        (ClassVar) Units of the IMU data
    """,
    "dataset_see_also": """
    :class:`~tpcp.Dataset`
        For details about the ``groupby_cols`` and ``subset_index`` parameters.
    """,
}
base_gait_dataset_docfiller = make_filldoc(
    base_gait_dataset_docfiller_dict,
    doc_summary="Decorator to fill common parts of the docstring for subclasses of :class:`BaseGaitDataset`.",
)


@base_gait_dataset_docfiller
class ReferenceData(NamedTuple):
    """Parsed reference parameters.

    All start/end values are provided in samples since the start of the recording.

    Note, that all detailed results are optional, as some datasets might not provide all of them.

    Attributes
    ----------
    wb_list
        A dataframe with the start and end of each walking bout in samples.
    ic_list
        A dataframe with the initial contacts in samples and the corresponding left/right label.
    turn_parameters
        A dataframe with the start, end, angle and other parameters of each turn.
    stride_parameters
        A dataframe with the start, end, duration and other parameters of each stride.

    """

    wb_list: pd.DataFrame
    ic_list: Optional[pd.DataFrame]
    turn_parameters: Optional[pd.DataFrame]
    stride_parameters: Optional[pd.DataFrame]


class ParticipantMetadata(TypedDict):
    """The required minimal set of meta-data for the algorithms.

    If your dataset has additional metadata, you can subclass this for the type-checking.

    Attributes
    ----------
    height_m
        The height of the participant in meters.
    sensor_height_m
        The height of the lower back sensor in meters.
    cohort
        The cohort of the participant.
        If the Mobilise-D data thresholds are used, this should be one of the following:
        - "HA": Healthy Adult
        - "MS": Multiple Sclerosis
        - "PD": Parkinson's Disease
        - "COPD": Chronic Obstructive Pulmonary Disease
        - "CHF": Chronic Heart Failure
        - "PFF": Primary Frailty Fracture

        Otherwise, it can be any string.
    """

    height_m: float
    sensor_height_m: float
    cohort: Union[Literal["HA", "MS", "PD", "COPD", "CHF", "PFF"], str, None]


class RecordingMetadata(TypedDict):
    """The required minimal set of recording meta-data for the algorithms.

    Attributes
    ----------
    measurement_condition
        The measurement condition of the recording.
        If Mobilise-D DMO thresholds are used, this should be one of the following:
        - "laboratory": The recording was done in a laboratory setting.
        - "free_living": The recording was done in a free-living setting.
    """

    measurement_condition: Literal["laboratory", "free_living"]


@base_gait_dataset_docfiller
class BaseGaitDataset(Dataset):
    """Basic subclass for all normal gait datasets.

    This can be used as minimal interface for pipelines consuming gait data.

    Parameters
    ----------
    %(general_dataset_args)s

    Attributes
    ----------
    %(common_dataset_data_attrs)s
    %(dataset_classvars)s

    See Also
    --------
    %(dataset_see_also)s

    """

    class UNITS:
        """Representation of units IMU units in gait datasets.

        Parameters
        ----------
        acc
            acceleration unit, default = ms^-2
        gyr
            gyroscope unit, default = deg/s
        mag
            magnetometer unit, default = uT

        """

        acc: str = "ms^-2"
        gyr: str = "deg/s"
        mag: str = "uT"

    assume_correctly_aligned_to_body_frame: bool

    sampling_rate_hz: float
    data: IMU_DATA_DTYPE
    data_ss: pd.DataFrame
    participant_metadata: ParticipantMetadata
    recording_metadata: RecordingMetadata

    def __init__(
        self,
        *,
        assume_correctly_aligned_to_body_frame: bool = False,
        groupby_cols: Optional[Union[list[str], str]] = None,
        subset_index: Optional[pd.DataFrame] = None,
    ) -> None:
        self.assume_correctly_aligned_to_body_frame = assume_correctly_aligned_to_body_frame
        super().__init__(groupby_cols=groupby_cols, subset_index=subset_index)

    def _apply_frame_convention(self, data: pd.DataFrame) -> pd.DataFrame:
        """Convert single-sensor data to body frame when ``assume_correctly_aligned_to_body_frame`` is True."""
        if not self.assume_correctly_aligned_to_body_frame:
            return data
        frame, _ = _get_frame_and_complete_sensor_groups(data, ["sensor", "body"])
        if frame == "body":
            return data
        return data.rename(columns=dict(zip(SF_SENSOR_COLS, BF_SENSOR_COLS, strict=True)))


@base_gait_dataset_docfiller
class BaseGaitDatasetWithReference(BaseGaitDataset):
    """Base class for all gait datasets that have reference parameters.

    Parameters
    ----------
    %(general_dataset_args)s

    Attributes
    ----------
    %(common_dataset_data_attrs)s
    %(common_dataset_reference_attrs)s
    %(dataset_classvars)s

    See Also
    --------
    %(dataset_see_also)s
    """

    reference_sampling_rate_hz_: float

    reference_parameters_: ReferenceData
    reference_parameters_relative_to_wb_: ReferenceData


__all__ = [
    "IMU_DATA_DTYPE",
    "BaseGaitDataset",
    "BaseGaitDatasetWithReference",
    "ParticipantMetadata",
    "RecordingMetadata",
    "ReferenceData",
    "base_gait_dataset_docfiller",
    "base_gait_dataset_docfiller_dict",
]
