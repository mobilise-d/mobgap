"""Base typing interface for Mobilised Pipelines."""

from typing import Generic, Optional, TypeVar

import pandas as pd
from tpcp import Pipeline

from mobgap._docutils import make_filldoc
from mobgap.data.base import BaseGaitDataset

mobilised_pipeline_docfiller = make_filldoc(
    {
        "run_short": "Run the pipeline on the provided data.",
        "run_para": """
    datapoint
        The data to run the pipeline on.
        This needs to be a valid datapoint (i.e. a dataset with just a single row).
        The Dataset should be a child class of :class:`~mobgap.data.base.BaseGaitDataset` or implement all the same
        parameters and methods.
    """,
        "run_return": """
    Returns
    -------
    self
        The pipeline object itself with all the results stored in the attributes.
    """,
        "per_gs_reorientation": """
    gs_group_max_gap_s
        Maximum gap in seconds between successive gait sequences in the same group (default 10).
        The pipeline rounds the threshold to the nearest sample and includes gaps equal to the threshold.
        Each group spans the first start through the last exclusive end, including intervening samples.
        Grouping leaves detector boundaries, IDs and walking bout assembly rules unchanged.
        If custom rules allow longer breaks, choose a threshold larger than the walking bout ``max_break_s``
        so that a single preprocessed signal can cover the entire bout.
    per_gs_reorientation
        Optional reorientation algorithm applied once to each gait sequence group. This assumes the sensor
        mounting stays fixed across gaps within the group.
        If provided, ``datapoint.data_ss`` must be in the sensor frame (for generic built-in loaders,
        ``assume_single_sensor_aligned_to_body_frame=False``). The algorithm receives sensor-frame data and
        returns body-frame data via ``corrected_data_``. Each original gait sequence uses its own slice
        of this signal and records the group's correction in ``gs_list_``.
        Set to None to disable (default). In that case, ``datapoint.data_ss`` must already be in the body frame
        (e.g. fixed-study Mobilise-D datasets, or ``assume_single_sensor_aligned_to_body_frame=True`` on generic
        built-in loaders), and passing sensor-frame data raises a ``ValueError``.

        .. warning:: Use this only if you have no other way to fix the orientation from prior mounting knowledge.
                     Because this correction runs after gait sequence detection, all algorithms before it must either
                     be orientation-independent or explicitly support the sensor frame.
    """,
        "core_parameters": """
    gait_sequence_detection
        A valid instance of a gait sequence detection algorithm.
        This will get the entire raw data as input.
        The core output is available via the ``gs_list_`` attribute.
    initial_contact_detection
        A valid instance of an initial contact detection algorithm.
        This will run on each gait sequence individually.
        The concatenated raw ICs are available via the ``raw_ic_list_`` attribute.
    laterality_classification
        A valid instance of a laterality classification algorithm.
        This will run on each gait sequence individually, getting the predicted ICs from the IC detection algorithm as
        input.
        The concatenated raw ICs with L/R label are available via the ``raw_ic_list_`` attribute.
    cadence_calculation
        A valid instance of a cadence calculation algorithm.
        This will run on each "refined" gait sequence individually.
        This means the provided gait sequence will start and end at the first and last detected IC.
        The detected ICs (with L/R label) and all :class:`~mobgap.data.base.ParticipantMetadata` parameters are provided
        as keyword arguments.
        The concatenated raw cadence per second values are available via the ``raw_per_sec_parameters_`` attribute.
    stride_length_calculation
        A valid instance of a stride length calculation algorithm.
        This will run on each "refined" gait sequence individually.
        This means the provided gait sequence will start and end at the first and last detected IC.
        The detected ICs (with L/R label) and all :class:`~mobgap.data.base.ParticipantMetadata` parameters are provided
        as keyword arguments.
        The concatenated raw stride length per second values are available via the ``raw_per_sec_parameters_``
        attribute.
    walking_speed_calculation
        A valid instance of a walking speed calculation algorithm.
        This will run on each "refined" gait sequence individually.
        This means the provided gait sequence will start and end at the first and last detected IC.
        The detected ICs (with L/R label), cadence per second, stride length per second values and all
        :class:`~mobgap.data.base.ParticipantMetadata` parameters are provided as keyword arguments.
        The concatenated raw walking speed per second values are available via the ``raw_per_sec_parameters_``
        attribute.

        .. note :: If either cadence or stride length is not provided, ``None`` will be passed to the algorithm.
                   Depending on the algorithm, this might raise an error, as the information is required.
    """,
        "turn_detection": """
    turn_detection
        A valid instance of a turn detection algorithm.
        This will run on each gait sequence individually.
        The concatenated raw turn detections are available via the ``raw_turn_list_`` attribute.
    """,
        "wba_parameters": """
    stride_selection
        A valid instance of a stride selection algorithm.
        This will be called with all interpolated stride parameters (``raw_per_stride_parameters_``) across all gait
        sequences.
    wba
        A valid instance of a walking bout assembly algorithm.
        The pipeline passes the filtered strides, raw initial contacts and ``raw_turn_list`` to ``assemble``.
        The turn list contains recording-relative detections or is ``None`` when turn detection is disabled.
        The final list of strides that are part of a valid WB are available via the ``per_stride_parameters_``
        attribute.
        The aggregated parameters for each WB are available via the ``per_wb_parameters_`` attribute.
    """,
        "aggregation_parameters": """
    dmo_thresholds
        A DataFrame with the thresholds for the individual DMOs.
        To learn more about the required structure and the filtering process, please refer to the documentation of the
        :func:`~mobgap.aggregation.get_mobilised_dmo_thresholds` and :func:`~mobgap.aggregation.apply_thresholds`.
    dmo_aggregation
        A valid instance of a DMO aggregation algorithm.
        This will be called with the aggregated parameters for each WB and the mask of the DMOs.
        The final aggregated parameters are available via the ``aggregated_parameters_`` attribute.
    """,
        "additional_parameters": """
    retain_intermediate_results
        Whether to keep executed algorithm instances and the input dataset after a run. Defaults to True.
        Set to False to release these references while keeping all output tables.
        This reduces retained memory, not the peak memory needed during processing.
    recommended_cohorts
        A tuple of recommended cohorts for this pipeline.
        If a datapoint is provided with a cohort that is not part of this tuple, a warning will be raised.
        This can also be used in combination with the :class:`MobilisedMetaPipeline` to conditionally run a specific
        pipeline based on the cohort of the participant.
    """,
        "other_parameters": """
    datapoint
        The dataset instance passed to the run method. For pipelines supporting ``retain_intermediate_results``,
        this is available after running only when that parameter is True.
    """,
        "primary_results": """
    per_stride_parameters_
        Strides belonging to a valid WB, indexed by ``(wb_id, s_id)``. Each ``original_gs_id`` contains
        the ``(gs_group_id, gs_id)`` tuple that identifies its row in ``gs_list_``.
        Cadence, stride length and speed are mapped from per-second estimates. Stride duration comes from
        same-foot initial-contact boundaries and remains sensitive to contact errors after stride selection.
        Check out the pipeline examples to learn more about this.
    per_wb_parameters_
        Aggregated parameters for each WB.
        This contains "meta parameters" like the number of strides, duration of the WB and the average over all strides
        of cadence, stride length and walking speed (if calculated).
        With turn detection enabled, :meth:`~mobgap.wba.WbAssembly.assemble` summarizes detected turns for each WB.
        See the :ref:`turn detection validation note <mobilised_turn_validation>`.
    per_wb_parameter_mask_
        A "valid" mask calculated using the :func:`~mobgap.aggregation.apply_thresholds` function.
        It indicates for each WB which DMOs are valid.
        NaN indicates that the value has not been checked
    aggregated_parameters_
        The default aggregator returns a single row with column levels ``duration_bin``, ``measure`` and
        ``aggregation``. An empty recording has zero counts and totals and missing gait-quality summaries.
        :class:`~mobgap.aggregation.DmoAggregator` includes turn measures when available.
        Aggregation uses the per WB parameters and the DMO mask.
        Invalid parameters are (depending on the implementation in the provided Aggregation algorithm) excluded.
        This output can either be a dataframe with a single row (all WBs were aggregated to a single value, default),
        or a dataframe with multiple rows, if the aggregation algorithm uses a different aggregation approach.
    """,
        "intermediate_results": """
    gs_group_list_
        Recording-relative ``start`` and exclusive ``end`` sample positions for each group, indexed by
        ``gs_group_id`` in chronological order starting at zero. Available even when retention is disabled.
    gs_list_
        The original gait sequences and their recording-relative bounds, indexed by ``(gs_group_id, gs_id)``.
        When reorientation is enabled, ``orientation`` stores the method-specific correction and
        ``correction_applied`` indicates whether a non-nominal correction was applied.
        Both columns remain available when intermediate retention is disabled. A recorded correction can also
        be a fallback if the sensor orientation could not be resolved. The detector's own output is unchanged.
    raw_ic_list_
        Contacts indexed by ``(gs_group_id, gs_id, step_id)``.
        This is a DataFrame with the detected ICs and the corresponding L/R label.
    raw_turn_list_
        Turns indexed by ``(gs_group_id, gs_id, turn_id)``.
        This is a DataFrame with the detected turns (start, end, angle, ...).
    raw_per_sec_parameters_
        A combined dataframe with all calculated per-second parameters.
        The index is ``(gs_group_id, gs_id, r_gs_id, sec_id)``, and ``sec_start_samples`` and ``sec_end_samples`` store
        the exact floating-point sample boundaries of each second relative to the start of the recording.
    raw_per_stride_parameters_
        Stride parameters, bounds and laterality indexed by ``(gs_group_id, gs_id, s_id)`` before selection.
    """,
        "debug_results": """
    gait_sequence_detection_
        The instance of the gait sequence detection algorithm that was run with all of its results.
    gs_iterator_
        The instance of the GS iterator that was run with all of its results.
        Its aggregated tables include the group ID, original sequence ID and, for per-second parameters,
        refined sequence ID. Group reorientation diagnostics are stored once per group.
        These raw results (inputs and outputs per GS) can be used to test run individual algorithms exactly like they
        were run within the pipeline.
    preprocessed_data_per_gs_group_
        Body-frame signals keyed by ``gs_group_id``, available when ``retain_intermediate_results=True``.
        Each signal includes the gaps between member sequences and any reorientation applied to the group.
        Treat these frames as read-only. Use ``iter_preprocessed_gs_groups(intersections=per_wb_parameters_)``
        to extract walking bout signals.
    stride_selection_
        The instance of the stride selection algorithm that was run with all of its results.
    wba_
        The instance of the WBA algorithm that was run with all of its results.
    dmo_aggregation_
        The executed DMO aggregation algorithm, or None when aggregation is disabled for the current run.
    """,
        "step_by_step": """
    The Mobilise-D pipeline consists of the following steps:

    1. Gait sequences are detected using the provided gait sequence detection algorithm.
       Nearby sequences are grouped for signal preprocessing, including optional reorientation.
    2. Within each original gait sequence, initial contacts are detected using the provided IC detection algorithm.
       A "refined" version of the gait sequence is created, starting and ending at the first and last detected IC.
    3. Cadence, stride length and walking speed are calculated for each "refined" gait sequence.
       The output of these algorithms is provided per second.
    4. Using the L/R label for each IC calculated by the laterality classification algorithm, strides are defined.
    5. The per-second parameters are mapped to per-stride parameters using overlap-weighted averaging.
    6. The stride selection algorithm is used to filter out strides that don't fulfill certain criteria.
    7. The WBA algorithm is used to assemble the strides into walking bouts.
       This is done independent of the original gait sequences.
    8. Aggregated parameters for each WB are calculated.
    9. If DMO thresholds are provided, these WB-level parameters are filtered based on physiological valid thresholds.
    10. The DMO aggregation algorithm is used to aggregate the WB-level parameters to either a set of values
        per-recording or any other granularity (i.e. one value per hour), depending on the aggregation algorithm.

    For a step-by-step example of how these steps are executed, check out :ref:`mobilised_pipeline_step_by_step`.
    """,
    },
)

BaseGaitDatasetT = TypeVar("BaseGaitDatasetT", bound=BaseGaitDataset)


class BaseMobilisedPipeline(Pipeline[BaseGaitDatasetT], Generic[BaseGaitDatasetT]):
    """Base typing interface for Mobilised Pipelines.

    This only defines the main attributes and methods, we expect the pipeline to have.
    For the actual implementation of the pipeline, see :class:`~mobgab.pipeline.GenericMobilisedPipeline`.


    Attributes
    ----------
    %(primary_results)s

    See Also
    --------
    mobgap.pipeline.GenericMobilisedPipeline : The generic pipeline without predefined algorithms.
    mobgap.pipeline.MobilisedPipelineHealthy : A predefined pipeline for healthy/mildly impaired walking.
    mobgap.pipeline.MobilisedPipelineImpaired : A predefined pipeline for impaired walking.

    """

    per_stride_parameters_: pd.DataFrame
    per_wb_parameters_: pd.DataFrame
    per_wb_parameter_mask_: Optional[pd.DataFrame]
    aggregated_parameters_: Optional[pd.DataFrame]

    def get_recommended_cohorts(self) -> Optional[tuple[str, ...]]:
        """Get the recommended cohorts for this pipeline.

        Returns
        -------
        recommended_cohorts
            The recommended cohorts for this pipeline or None
        """
        raise NotImplementedError


__all__ = ["BaseGaitDatasetT", "BaseMobilisedPipeline", "mobilised_pipeline_docfiller"]
