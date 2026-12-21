import warnings
from collections.abc import Hashable, Iterator
from itertools import combinations
from types import MappingProxyType
from typing import Any, Final, Generic, Optional, Self

import pandas as pd
from tpcp import cf
from tpcp.misc import iter_with_warning_error_context, set_defaults

from mobgap.aggregation import DmoAggregator, apply_thresholds, get_mobilised_dmo_thresholds
from mobgap.aggregation.base import BaseAggregator
from mobgap.cadence import CadFromIcDetector
from mobgap.cadence.base import BaseCadCalculator
from mobgap.gait_sequences import GsdIluz, GsdIonescu
from mobgap.gait_sequences.base import BaseGsDetector
from mobgap.initial_contacts import IcdIonescu, refine_gs
from mobgap.initial_contacts.base import BaseIcDetector
from mobgap.laterality import LrcUllrich, strides_list_from_ic_lr_list
from mobgap.laterality.base import BaseLRClassifier, _unify_ic_lr_list_df
from mobgap.pipeline._gs_iterator import FullPipelinePerGsResult, GsIterator, Region, RegionDataTuple
from mobgap.pipeline.base import BaseGaitDatasetT, BaseMobilisedPipeline, mobilised_pipeline_docfiller
from mobgap.re_orientation import ReorientationMethodDM  # noqa: F401
from mobgap.re_orientation.base import BaseReorientationCorrector
from mobgap.stride_length import SlZijlstra
from mobgap.stride_length.base import BaseSlCalculator
from mobgap.turning import TdElGohary
from mobgap.turning.base import BaseTurnDetector
from mobgap.utils.df_operations import MultiGroupByPrimaryDfEmptyError, create_multi_groupby
from mobgap.utils.dtypes import _get_frame_and_complete_sensor_groups
from mobgap.utils.interpolation import naive_sec_paras_to_regions
from mobgap.utils.intervals import _group_gait_sequences, map_intervals_to_regions
from mobgap.utils.per_second import _empty_sec_df, combine_sec_parameters
from mobgap.walking_speed import WsNaive
from mobgap.walking_speed.base import BaseWsCalculator
from mobgap.wba import StrideSelection, WbAssembly


@mobilised_pipeline_docfiller
class GenericMobilisedPipeline(BaseMobilisedPipeline[BaseGaitDatasetT], Generic[BaseGaitDatasetT]):
    """Pipeline structure of the Mobilise-D pipeline without any default algorithms.

    .. warning:: While this class implements the basic structure of the Mobilise-D pipeline, we only consider it "The
             Mobilise-D pipeline" if it is used with the predefined parameters/algorithms for the cohorts these
             parameters are evaluated for.

    This pipeline class can either be used with a custom set of algorithms instances or the "official" predefined
    parameters for healthy or impaired walking (see Examples).
    However, when using the predefined parameters it is recommended to use the separate classes instead
    (:class:`MobilisedPipelineHealthy` and :class:`MobilisedPipelineImpaired`).

    For detailed steps on how this pipeline works, check the Notes section and the dedicated examples.


    Parameters
    ----------
    %(per_gs_reorientation)s
    %(core_parameters)s
    %(turn_detection)s
    %(wba_parameters)s
    %(aggregation_parameters)s
    %(additional_parameters)s

    Other Parameters
    ----------------
    %(other_parameters)s

    Attributes
    ----------
    %(primary_results)s
    %(intermediate_results)s
    %(debug_results)s

    Notes
    -----
    %(step_by_step)s

    .. _mobilised-pipeline-result-indexes:

    .. rubric:: Pipeline result indexes

    The raw tables follow the :ref:`MultiIndex conventions <multi-index-dataframes>`.
    Per-second estimates include the refined gait sequence ID (``r_gs_id``).
    The table shows the standard algorithms. For custom turn detectors, the inner index of
    ``raw_turn_list_`` follows the detector's turn list.

    .. list-table::
       :header-rows: 1

       * - Pipeline result
         - Index levels, outermost first
       * - ``gs_group_list_``
         - ``gs_group_id``
       * - ``gs_list_``
         - ``gs_group_id``, ``gs_id``
       * - ``raw_ic_list_``
         - ``gs_group_id``, ``gs_id``, ``step_id``
       * - ``raw_turn_list_``
         - ``gs_group_id``, ``gs_id``, ``turn_id``
       * - ``raw_per_sec_parameters_``
         - ``gs_group_id``, ``gs_id``, ``r_gs_id``, ``sec_id``
       * - ``raw_per_stride_parameters_``
         - ``gs_group_id``, ``gs_id``, ``s_id``
       * - ``per_stride_parameters_``
         - ``wb_id``, ``s_id``

    A walking bout can contain strides from several gait sequences. Each assembled stride keeps its
    ``(gs_group_id, gs_id)`` pair in ``original_gs_id``. For a row from ``per_stride_parameters_``,
    use ``pipeline.gs_list_.loc[stride.original_gs_id]`` to retrieve the sequence that produced it.

    See Also
    --------
    mobgap.pipeline.MobilisedPipelineHealthy : A predefined pipeline for healthy/mildly impaired walking.
    mobgap.pipeline.MobilisedPipelineImpaired : A predefined pipeline for impaired walking.

    """

    gait_sequence_detection: BaseGsDetector
    per_gs_reorientation: Optional[BaseReorientationCorrector]
    initial_contact_detection: BaseIcDetector
    laterality_classification: BaseLRClassifier
    cadence_calculation: Optional[BaseCadCalculator]
    stride_length_calculation: Optional[BaseSlCalculator]
    walking_speed_calculation: Optional[BaseWsCalculator]
    turn_detection: Optional[BaseTurnDetector]
    stride_selection: StrideSelection
    wba: WbAssembly
    dmo_thresholds: Optional[pd.DataFrame]
    dmo_aggregation: BaseAggregator

    gs_group_max_gap_s: float
    retain_intermediate_results: bool

    datapoint: BaseGaitDatasetT

    # Algos with results
    gait_sequence_detection_: BaseGsDetector
    gs_iterator_: GsIterator[FullPipelinePerGsResult]
    preprocessed_data_per_gs_group_: dict[Hashable, pd.DataFrame]
    stride_selection_: StrideSelection
    wba_: WbAssembly
    dmo_aggregation_: Optional[BaseAggregator]

    # Intermediate results
    gs_group_list_: pd.DataFrame
    gs_list_: pd.DataFrame
    raw_ic_list_: pd.DataFrame
    raw_turn_list_: pd.DataFrame
    raw_per_sec_parameters_: pd.DataFrame
    raw_per_stride_parameters_: pd.DataFrame

    _all_action_kwargs: dict[str, Any]

    class PredefinedParameters:
        regular_walking: Final = MappingProxyType(
            {
                "gait_sequence_detection": GsdIluz(),
                "per_gs_reorientation": None,
                "initial_contact_detection": IcdIonescu(),
                "laterality_classification": LrcUllrich(**LrcUllrich.PredefinedParameters.msproject_all),
                "cadence_calculation": CadFromIcDetector(
                    **dict(CadFromIcDetector.PredefinedParameters.regular_walking, silence_ic_warning=True)
                ),
                "stride_length_calculation": SlZijlstra(),
                "walking_speed_calculation": WsNaive(),
                "turn_detection": TdElGohary(),
                "stride_selection": StrideSelection(),
                "wba": WbAssembly(),
                "dmo_thresholds": get_mobilised_dmo_thresholds(),
                "dmo_aggregation": DmoAggregator(),
                "recommended_cohorts": ("HA", "COPD", "CHF"),
            }
        )

        impaired_walking: Final = MappingProxyType(
            {
                "gait_sequence_detection": GsdIonescu(),
                "per_gs_reorientation": None,
                "initial_contact_detection": IcdIonescu(),
                "laterality_classification": LrcUllrich(**LrcUllrich.PredefinedParameters.msproject_all),
                "cadence_calculation": CadFromIcDetector(
                    **dict(CadFromIcDetector.PredefinedParameters.impaired_walking, silence_ic_warning=True)
                ),
                "stride_length_calculation": SlZijlstra(),
                "walking_speed_calculation": WsNaive(),
                "turn_detection": TdElGohary(),
                "stride_selection": StrideSelection(),
                "wba": WbAssembly(),
                "dmo_thresholds": get_mobilised_dmo_thresholds(),
                "dmo_aggregation": DmoAggregator(),
                "recommended_cohorts": ("PD", "MS", "PFF"),
            }
        )

    def __init__(
        self,
        *,
        gait_sequence_detection: BaseGsDetector,
        per_gs_reorientation: Optional[BaseReorientationCorrector],
        initial_contact_detection: BaseIcDetector,
        laterality_classification: BaseLRClassifier,
        cadence_calculation: Optional[BaseCadCalculator],
        stride_length_calculation: Optional[BaseSlCalculator],
        walking_speed_calculation: Optional[BaseWsCalculator],
        turn_detection: Optional[BaseTurnDetector],
        stride_selection: StrideSelection,
        wba: WbAssembly,
        dmo_thresholds: Optional[pd.DataFrame],
        dmo_aggregation: Optional[BaseAggregator],
        recommended_cohorts: Optional[tuple[str, ...]] = None,
        gs_group_max_gap_s: float = 10.0,
        retain_intermediate_results: bool = True,
    ) -> None:
        self.gait_sequence_detection = gait_sequence_detection
        self.per_gs_reorientation = per_gs_reorientation
        self.initial_contact_detection = initial_contact_detection
        self.laterality_classification = laterality_classification
        self.cadence_calculation = cadence_calculation
        self.stride_length_calculation = stride_length_calculation
        self.walking_speed_calculation = walking_speed_calculation
        self.turn_detection = turn_detection
        self.stride_selection = stride_selection
        self.wba = wba
        self.dmo_thresholds = dmo_thresholds
        self.dmo_aggregation = dmo_aggregation
        self.recommended_cohorts = recommended_cohorts
        self.gs_group_max_gap_s = gs_group_max_gap_s
        self.retain_intermediate_results = retain_intermediate_results

    def get_recommended_cohorts(self) -> Optional[tuple[str, ...]]:
        """Get the recommended cohorts for this pipeline.

        Returns
        -------
        recommended_cohorts
            The recommended cohorts for this pipeline or None
        """
        return self.recommended_cohorts

    @mobilised_pipeline_docfiller
    def run(self, datapoint: BaseGaitDatasetT) -> Self:
        """%(run_short)s.

        Parameters
        ----------
        %(run_para)s

        %(run_return)s
        """
        if not self.retain_intermediate_results:
            # A previous run may have retained its intermediates before the parameter was changed.
            self._clear_intermediate_results()
        try:
            return self._run(datapoint)
        finally:
            if not self.retain_intermediate_results:
                self._clear_intermediate_results()

    def _clear_intermediate_results(self) -> None:
        for name in (
            "datapoint",
            "gait_sequence_detection_",
            "gs_iterator_",
            "preprocessed_data_per_gs_group_",
            "stride_selection_",
            "wba_",
            "dmo_aggregation_",
            "_all_action_kwargs",
        ):
            self.__dict__.pop(name, None)

    def _validate_input_frame(self, imu_data: pd.DataFrame) -> pd.DataFrame:
        frame, _ = _get_frame_and_complete_sensor_groups(imu_data, ["sensor", "body"])
        if self.per_gs_reorientation is None and frame == "sensor":
            raise ValueError(
                f"{type(self).__name__} without `per_gs_reorientation` expects body-frame `data_ss` "
                "(e.g. `acc_is`, `acc_ml`, `acc_pa`), but received sensor-frame data (`acc_x`, `acc_y`, `acc_z`). "
                "If your sensor is mounted in the expected Mobilise-D lower-back orientation, return body-frame "
                "columns from your dataset (for generic built-in loaders, pass "
                "`assume_single_sensor_aligned_to_body_frame=True`). "
                "If mounting orientation is unknown, configure `per_gs_reorientation` (and an orientation-compatible "
                "`gait_sequence_detection` algorithm such as `GsdIluzAdaptiveGravity`)."
            )
        if self.per_gs_reorientation is not None and frame == "body":
            raise ValueError(
                f"{type(self).__name__} with `per_gs_reorientation` expects sensor-frame `data_ss` "
                "(`acc_x`, `acc_y`, `acc_z`), but received body-frame data (`acc_is`, `acc_ml`, `acc_pa`). "
                "Return sensor-frame columns from your dataset (for generic built-in loaders, pass "
                "`assume_single_sensor_aligned_to_body_frame=False`) when using automatic reorientation, or disable "
                "`per_gs_reorientation` if the sensor is already aligned."
            )
        return imu_data

    def _run(self, datapoint: BaseGaitDatasetT) -> Self:
        try:
            participant_metadata = datapoint.participant_metadata
        except AttributeError as e:
            raise ValueError(
                "The provided dataset does not provide any participant metadata. "
                "For the default algorithms, metadata is required for the ``stride_length_calculation`` "
                "and ``dmo_thresholds`` step. "
                "If you want to use this pipeline without metadata, please provide custom algorithms and"
                "at least implement the ``participant_metadata`` attribute on your dataset, even if it"
                "just returns an empty dictionary."
            ) from e

        participant_cohort = participant_metadata.get("cohort")

        recommended_cohorts = self.get_recommended_cohorts()

        if recommended_cohorts and participant_cohort not in recommended_cohorts:
            warnings.warn(
                f"The provided datapoint has data of a participant with the cohort {participant_cohort} is not part of "
                "the recommended "
                f"cohorts for this pipeline {type(self).__name__}.\n"
                f"Recommended cohorts are {recommended_cohorts}",
                stacklevel=1,
            )

        self.datapoint = datapoint

        self._all_action_kwargs = {
            **participant_metadata,
            **datapoint.recording_metadata,
            "dp_group": datapoint.group_label,
            "sampling_rate_hz": datapoint.sampling_rate_hz,
        }

        imu_data = self._validate_input_frame(datapoint.data_ss)
        sampling_rate_hz = datapoint.sampling_rate_hz

        self.gait_sequence_detection_ = self.gait_sequence_detection.reset().detect(imu_data, **self._all_action_kwargs)
        self.gs_iterator_ = self._run_per_gs(self.gait_sequence_detection_.gs_list_, imu_data, self._all_action_kwargs)

        self._collect_gs_results(sampling_rate_hz)

        raw_per_stride_parameters = self.raw_per_stride_parameters_.copy(deep=False)
        stride_index = raw_per_stride_parameters.index
        raw_per_stride_parameters.insert(0, "original_gs_id", stride_index.droplevel("s_id").to_flat_index())
        # Preserve assembled stride IDs, since detector GS IDs already identify sequences recording-wide.
        raw_per_stride_parameters.index = pd.Index([f"{gs_id}_{s_id}" for _, gs_id, s_id in stride_index], name="s_id")

        self.stride_selection_ = self.stride_selection.reset().filter(
            raw_per_stride_parameters, sampling_rate_hz=sampling_rate_hz
        )
        self.wba_ = self.wba.reset().assemble(
            self.stride_selection_.filtered_stride_list_,
            raw_initial_contacts=self.raw_ic_list_,
            raw_turn_list=self.raw_turn_list_ if self.turn_detection is not None else None,
            sampling_rate_hz=sampling_rate_hz,
        )

        self.per_stride_parameters_ = self.wba_.annotated_stride_list_
        self.per_wb_parameters_ = self._aggregate_per_wb(self.per_stride_parameters_, self.wba_.wb_meta_parameters_)
        if self.dmo_thresholds is None:
            self.per_wb_parameter_mask_ = None
        else:
            if participant_cohort is None:
                raise ValueError(
                    "The cohort of the participant is not provided. "
                    "Please provide the cohort in the participant metadata or set the dmo_thresholds to None."
                )
            assert participant_cohort is not None
            self.per_wb_parameter_mask_ = apply_thresholds(
                self.per_wb_parameters_,
                self.dmo_thresholds,
                cohort=participant_cohort,
                height_m=datapoint.participant_metadata["height_m"],
                measurement_condition=datapoint.recording_metadata["measurement_condition"],
            )

        self.dmo_aggregation_ = None
        self.aggregated_parameters_ = None
        if self.dmo_aggregation is not None:
            self.dmo_aggregation_ = self.dmo_aggregation.reset().aggregate(
                self.per_wb_parameters_, wb_dmos_mask=self.per_wb_parameter_mask_
            )
            self.aggregated_parameters_ = self.dmo_aggregation_.aggregated_data_

        del self._all_action_kwargs
        return self

    def _collect_gs_results(self, sampling_rate_hz: float) -> None:
        results = self.gs_iterator_.results_

        if self.per_gs_reorientation is not None:
            corrections = results.reorientation
            if corrections.empty:
                corrections = pd.DataFrame(index=self.gs_list_.index, columns=["orientation", "correction_applied"])
            else:
                corrections = corrections.droplevel(-1)
            self.gs_list_ = self.gs_list_.assign(
                orientation=corrections["orientation"].astype(object),
                correction_applied=corrections["correction_applied"].astype(bool),
            )

        self.raw_per_sec_parameters_ = self._combine_per_sec_results(results)

        # Empty iterations cannot infer the group and sequence levels. Keep the retained results aligned.
        if results.ic_list.empty:
            index_names = ["gs_group_id", "gs_id", "step_id"]
            results.ic_list = _unify_ic_lr_list_df(
                pd.DataFrame(columns=["ic", "lr_label", *index_names]).set_index(index_names)
            )
        self.raw_ic_list_ = results.ic_list
        if results.turn_list.columns.empty:
            results.turn_list = pd.DataFrame(
                index=pd.MultiIndex.from_tuples([], names=["gs_group_id", "gs_id", "turn_id"])
            )
        self.raw_turn_list_ = results.turn_list
        self.raw_per_stride_parameters_ = self._sec_to_stride(
            self.raw_per_sec_parameters_, self.raw_ic_list_, sampling_rate_hz
        )

    def iter_preprocessed_gs_groups(self, *, intersections: Optional[pd.DataFrame] = None) -> Iterator[RegionDataTuple]:
        """Yield body-frame gait sequence groups or slices of their preprocessed signals.

        Parameters
        ----------
        intersections
            Yield one window per group, including gaps. Pass a table such as ``per_wb_parameters_``
            or ``raw_turn_list_`` to yield one window per row in table order. Empty tables yield no windows,
            even if they have no columns. For nonempty tables, the index must be unique and
            ``start`` and ``end`` must be integer sample positions in the recording, with ``end`` exclusive.
            An interval may span several gait sequences but must fit entirely inside one group.
            All intersections are checked before the first window is yielded.

        Yields
        ------
        region_data
            A region with the original identifier and recording-relative bounds, and its body-frame signal.
            The signal retains its original index. Use positional indexing for window-relative samples.
            Treat the returned frames as read-only because they share data with the pipeline.

        Raises
        ------
        RuntimeError
            If the pipeline has not run with ``retain_intermediate_results=True``.
        ValueError
            If any requested interval is invalid or does not have exactly one containing group.
        """
        if not hasattr(self, "preprocessed_data_per_gs_group_"):
            raise RuntimeError("Run the pipeline with retain_intermediate_results=True before iterating group signals.")

        groups = self.gs_group_list_
        signals = self.preprocessed_data_per_gs_group_
        if intersections is None:
            for group_id, start, end in groups.itertuples(name=None):
                yield RegionDataTuple(Region(group_id, start, end, groups.index.name), signals[group_id])
            return
        if intersections.index.empty:
            return

        bounds = intersections[["start", "end"]]
        parents = self._get_containing_group_ids(bounds, groups)
        starts = groups["start"].to_dict()
        for (key, start, end), group_id in zip(bounds.itertuples(name=None), parents, strict=True):
            offset = starts[group_id]
            data = signals[group_id].iloc[start - offset : end - offset]
            yield RegionDataTuple(Region(key, start, end, bounds.index.name), data)

    @staticmethod
    def _get_containing_group_ids(bounds: pd.DataFrame, groups: pd.DataFrame) -> pd.Series:
        if not bounds.index.is_unique:
            raise ValueError("The intersections index must be unique.")
        if bounds.isna().any().any() or not all(pd.api.types.is_integer_dtype(dtype) for dtype in bounds.dtypes):
            raise ValueError("Intersection bounds must be integer sample positions without missing values.")
        if (bounds["end"] < bounds["start"]).any():
            raise ValueError("Intersection end must be greater than or equal to start.")

        parents = map_intervals_to_regions(bounds, groups)
        if parents.isna().any():
            position = parents.isna().argmax()
            key = bounds.index[position]
            start, end = bounds.iloc[position]
            overlaps = groups.index[(groups.start < end) & (groups.end > start)]
            raise ValueError(
                f"Intersection {key!r} [{start}, {end}) is not fully contained in a single gait sequence group. "
                f"Overlapping GS group IDs: {overlaps.tolist()}. If a walking bout spans groups, rerun the pipeline "
                "with gs_group_max_gap_s larger than max_break_s in walking bout assembly."
            )
        return parents

    def _iter_preprocessed_sequences(
        self, gs_iterator: GsIterator, gait_sequences: pd.DataFrame, imu_data: pd.DataFrame, sampling_rate_hz: float
    ) -> Iterator[tuple[Region, Region, pd.DataFrame, FullPipelinePerGsResult]]:
        sequences = gait_sequences.sort_values("start", kind="stable")
        if "gs_id" in sequences.columns:
            sequences = sequences.set_index("gs_id")
        else:
            id_level = "gs_id" if isinstance(sequences.index, pd.MultiIndex) else 0
            sequences = sequences.set_axis(sequences.index.get_level_values(id_level).rename("gs_id"))
        self.gs_group_list_ = _group_gait_sequences(sequences, self.gs_group_max_gap_s, sampling_rate_hz)
        group_ids = map_intervals_to_regions(sequences, self.gs_group_list_).astype("int64")
        self.gs_list_ = sequences.assign(gs_group_id=group_ids).set_index("gs_group_id", append=True).swaplevel()
        # Only pass coordinates so detector metadata such as wb_id cannot override the gs_id index.
        members = self.gs_list_[["start", "end"]].groupby(level="gs_group_id")
        if self.retain_intermediate_results:
            self.preprocessed_data_per_gs_group_ = {}

        for (group, group_data), group_result in gs_iterator.iterate(imu_data, self.gs_group_list_):
            signal = group_data
            reorient = None
            if self.per_gs_reorientation is not None:
                with gs_iterator.warning_error_context("gait_sequence_group", {"gs_group_id": group.id}):
                    reorient = self.per_gs_reorientation.reset().detect_correct(
                        signal, sampling_rate_hz=sampling_rate_hz
                    )
                    signal = reorient.corrected_data_
            if self.retain_intermediate_results:
                self.preprocessed_data_per_gs_group_[group.id] = signal

            relative = members.get_group(group.id).droplevel("gs_group_id").copy()
            relative[["start", "end"]] -= group.start
            for (gs, gs_data), result in gs_iterator.iterate_subregions(relative, data=signal):
                if reorient is not None:
                    result.reorientation = pd.DataFrame(
                        {
                            "orientation": pd.Series([reorient.correction_], dtype=object),
                            "correction_applied": [reorient.correction_applied_],
                        }
                    )
                yield group, gs, gs_data, result
            if reorient is not None:
                group_result.reorientation_result = getattr(reorient, "result_", None)

    def _run_per_gs(
        self,
        gait_sequences: pd.DataFrame,
        imu_data: pd.DataFrame,
        action_kwargs: dict[str, Any],
    ) -> GsIterator:
        gs_iterator = GsIterator[FullPipelinePerGsResult]()
        for group, gs, gs_data, r in self._iter_preprocessed_sequences(
            gs_iterator, gait_sequences, imu_data, action_kwargs["sampling_rate_hz"]
        ):
            start = group.start + gs.start
            with gs_iterator.warning_error_context(
                "gait_sequence", {"gs_group_id": group.id, "gs_id": gs.id, "start": start, "end": group.start + gs.end}
            ):
                icd = self.initial_contact_detection.reset().detect(gs_data, **action_kwargs)
                lrc = self.laterality_classification.reset().predict(gs_data, icd.ic_list_, **action_kwargs)
                r.ic_list = lrc.ic_lr_list_
                if self.turn_detection:
                    turn = self.turn_detection.reset().detect(gs_data, **action_kwargs)
                    r.turn_list = turn.turn_list_

                if len(r.ic_list) < 2:
                    # We need at least two initial contacts to calculate the per-second parameters, so we skip the rest
                    # of the loop if there are less than 2 initial contacts. This also fixes #227.
                    continue
                refined_gs, refined_ic_list = refine_gs(r.ic_list)

                with (
                    gs_iterator.subregion(refined_gs) as ((refined_region, refined_gs_data), rr),
                    gs_iterator.warning_error_context(
                        "refined_gait_sequence",
                        {
                            "r_gs_id": refined_region.id,
                            "start": start + refined_region.start,
                            "end": start + refined_region.end,
                        },
                    ),
                ):
                    cad_r = None
                    if self.cadence_calculation:
                        cad = self.cadence_calculation.reset().calculate(
                            refined_gs_data,
                            initial_contacts=refined_ic_list,
                            **action_kwargs,
                        )
                        cad_r = cad.cadence_per_sec_
                        rr.cadence_per_sec = cad_r
                    sl_r = None
                    if self.stride_length_calculation:
                        sl = self.stride_length_calculation.reset().calculate(
                            refined_gs_data, initial_contacts=refined_ic_list, **action_kwargs
                        )
                        sl_r = sl.stride_length_per_sec_
                        rr.stride_length_per_sec = sl.stride_length_per_sec_
                    if self.walking_speed_calculation:
                        ws = self.walking_speed_calculation.reset().calculate(
                            refined_gs_data,
                            initial_contacts=refined_ic_list,
                            cadence_per_sec=cad_r,
                            stride_length_per_sec=sl_r,
                            **action_kwargs,
                        )
                        rr.walking_speed_per_sec = ws.walking_speed_per_sec_

        return gs_iterator

    def _combine_per_sec_results(self, results: FullPipelinePerGsResult) -> pd.DataFrame:
        index_names = ("gs_group_id", "gs_id", "r_gs_id", "sec_id")
        per_sec_frames = []
        for attr_name, metric_col, calculator in [
            ("cadence_per_sec", "cadence_spm", self.cadence_calculation),
            ("stride_length_per_sec", "stride_length_m", self.stride_length_calculation),
            ("walking_speed_per_sec", "walking_speed_mps", self.walking_speed_calculation),
        ]:
            frame = getattr(results, attr_name)
            if frame.empty:
                frame = _empty_sec_df([metric_col], index_names=index_names)
                setattr(results, attr_name, frame)
            if calculator is not None:
                per_sec_frames.append(frame)
        if not per_sec_frames:
            return _empty_sec_df([], index_names=index_names)
        return combine_sec_parameters(*per_sec_frames)

    def _sec_to_stride(
        self, sec_level_paras: pd.DataFrame, lr_ic_list: pd.DataFrame, sampling_rate_hz: float
    ) -> pd.DataFrame:
        if lr_ic_list.empty:
            # We still call the function to get the correct index
            # We need to do that in a separate step, as the groupby is not working with an empty dataframe
            stride_list = strides_list_from_ic_lr_list(lr_ic_list)

        else:
            stride_list = lr_ic_list.groupby(["gs_id", "gs_group_id"], group_keys=False).apply(
                strides_list_from_ic_lr_list
            )
        stride_list = stride_list.assign(stride_duration_s=lambda df_: (df_.end - df_.start) / sampling_rate_hz)

        try:
            stride_list = create_multi_groupby(
                stride_list,
                sec_level_paras,
                ["gs_id", "gs_group_id"],
                group_keys=False,
            ).apply(naive_sec_paras_to_regions)
        except MultiGroupByPrimaryDfEmptyError:
            # If the stride_list is empty, we cannot create a multi-groupby
            # We still return an empty dataframe with the correct metric columns
            stride_list = naive_sec_paras_to_regions(stride_list, sec_level_paras)
        return stride_list

    def _aggregate_per_wb(self, per_stride_parameters: pd.DataFrame, wb_meta_parameters: pd.DataFrame) -> pd.DataFrame:
        # TODO: Make a class constant
        params_to_aggregate = [
            "stride_duration_s",
            "cadence_spm",
            "stride_length_m",
            "walking_speed_mps",
        ]
        return pd.concat(
            [
                wb_meta_parameters,
                per_stride_parameters.reindex(columns=params_to_aggregate)
                .groupby(["wb_id"])
                # TODO: Add "avg_" prefix to the columns
                .mean(),
            ],
            axis=1,
        )


@mobilised_pipeline_docfiller
class MobilisedPipelineHealthy(GenericMobilisedPipeline[BaseGaitDatasetT], Generic[BaseGaitDatasetT]):
    """Official Mobilise-D pipeline for healthy and mildly impaired gait (aka P1 pipeline).

    .. note:: When using this pipeline with its default parameters with healthy participants or participants with COPD
              or congestive heart failure, the use of the name "the Mobilise-D pipeline" is recommended.

    Based on the benchmarking performed in [1]_, the algorithms selected for this pipeline are the optimal choice for
    healthy and mildly impaired gait or more specifically for the cohorts "HA", "COPD", "CHF" within the Mobilise-D
    validation study.
    Performance metrics for the original implementation of this pipeline can be found in [2]_.
    This pipeline is referred to as the "P1" pipeline in the context of this and other publications.

    For detailed steps on how this pipeline works, check the Notes section and the dedicated examples.

    Parameters
    ----------
    %(per_gs_reorientation)s
    %(core_parameters)s
    %(turn_detection)s
    %(wba_parameters)s
    %(aggregation_parameters)s
    %(additional_parameters)s

    Other Parameters
    ----------------
    %(other_parameters)s

    Attributes
    ----------
    %(primary_results)s
    %(intermediate_results)s
    %(debug_results)s

    Notes
    -----
    %(step_by_step)s

    When sensor mounting may be misoriented and ``per_gs_reorientation`` is enabled, replace the default
    :class:`~mobgap.gait_sequences.GsdIluz` with :class:`~mobgap.gait_sequences.GsdIluzAdaptiveGravity` for gait
    sequence detection. The default detector requires aligned body-frame data, while the adaptive detector runs on
    sensor-frame data before the pipeline reorients each group.

    With ``ReorientationMethodDM``, the sensor's z axis must align with the anatomical PA axis.
    Set ``expected_pa_axis="z"`` and ``pa_peak_aggregation="max"`` on the detector to handle either sign.
    Use ``ReorientationMethodDM(correction_mode="full")`` to correct a reversed PA direction.
    For other axis layouts, align the axes first or use a compatible corrector. Changing
    ``expected_pa_axis`` configures only the detector.

    .. [1] Micó-Amigo, M., Bonci, T., Paraschiv-Ionescu, A. et al. Assessing real-world gait with digital technology?
           Validation, insights and recommendations from the Mobilise-D consortium. J NeuroEngineering Rehabil 20, 78
           (2023). https://doi.org/10.1186/s12984-023-01198-5
    .. [2] Kirk, C., Küderle, A., Micó-Amigo, M.E. et al. Mobilise-D insights to estimate real-world walking speed in
           multiple conditions with a wearable device. Sci Rep 14, 1754 (2024).
           https://doi.org/10.1038/s41598-024-51766-5

    See Also
    --------
    mobgap.pipeline.BaseMobilisedPipeline : A version of the pipeline without any default algorithms or parameters.
    mobgap.pipeline.MobilisedPipelineImpaired : A predefined pipeline for impaired walking.

    """

    @set_defaults(**{k: cf(v) for k, v in GenericMobilisedPipeline.PredefinedParameters.regular_walking.items()})
    def __init__(
        self,
        *,
        gait_sequence_detection: BaseGsDetector,
        per_gs_reorientation: Optional[BaseReorientationCorrector],
        initial_contact_detection: BaseIcDetector,
        laterality_classification: BaseLRClassifier,
        cadence_calculation: Optional[BaseCadCalculator],
        stride_length_calculation: Optional[BaseSlCalculator],
        walking_speed_calculation: Optional[BaseWsCalculator],
        turn_detection: Optional[BaseTurnDetector],
        stride_selection: StrideSelection,
        wba: WbAssembly,
        dmo_thresholds: Optional[pd.DataFrame],
        dmo_aggregation: BaseAggregator,
        recommended_cohorts: Optional[tuple[str, ...]],
        gs_group_max_gap_s: float = 10.0,
        retain_intermediate_results: bool = True,
    ) -> None:
        super().__init__(
            gait_sequence_detection=gait_sequence_detection,
            per_gs_reorientation=per_gs_reorientation,
            initial_contact_detection=initial_contact_detection,
            laterality_classification=laterality_classification,
            cadence_calculation=cadence_calculation,
            stride_length_calculation=stride_length_calculation,
            walking_speed_calculation=walking_speed_calculation,
            turn_detection=turn_detection,
            stride_selection=stride_selection,
            wba=wba,
            dmo_thresholds=dmo_thresholds,
            dmo_aggregation=dmo_aggregation,
            recommended_cohorts=recommended_cohorts,
            gs_group_max_gap_s=gs_group_max_gap_s,
            retain_intermediate_results=retain_intermediate_results,
        )


@mobilised_pipeline_docfiller
class MobilisedPipelineImpaired(GenericMobilisedPipeline[BaseGaitDatasetT], Generic[BaseGaitDatasetT]):
    """Official Mobilise-D pipeline for impaired gait (aka P2 pipeline).

    .. note:: When using this pipeline with its default parameters with participants with MS, PD, PFF, the use of the
              name "the Mobilise-D pipeline" is recommended.

    Based on the benchmarking performed in [1]_, the algorithms selected for this pipeline are the optimal choice for
    healthy and mildly impaired gait or more specifically for the cohorts "PD", "MS", "PFF" within the Mobilise-D
    validation study.
    Performance metrics for the original implementation of this pipeline can be found in [2]_.
    This pipeline is referred to as the "P1" pipeline in the context of this and other publications.

    For detailed steps on how this pipeline works, check the Notes section and the dedicated examples.

    Parameters
    ----------
    %(per_gs_reorientation)s
    %(core_parameters)s
    %(turn_detection)s
    %(wba_parameters)s
    %(aggregation_parameters)s
    %(additional_parameters)s

    Other Parameters
    ----------------
    %(other_parameters)s

    Attributes
    ----------
    %(primary_results)s
    %(intermediate_results)s
    %(debug_results)s

    Notes
    -----
    %(step_by_step)s

    .. [1] Micó-Amigo, M., Bonci, T., Paraschiv-Ionescu, A. et al. Assessing real-world gait with digital technology?
           Validation, insights and recommendations from the Mobilise-D consortium. J NeuroEngineering Rehabil 20, 78
           (2023). https://doi.org/10.1186/s12984-023-01198-5
    .. [2] Kirk, C., Küderle, A., Micó-Amigo, M.E. et al. Mobilise-D insights to estimate real-world walking speed in
           multiple conditions with a wearable device. Sci Rep 14, 1754 (2024).
           https://doi.org/10.1038/s41598-024-51766-5

    See Also
    --------
    mobgap.pipeline.BaseMobilisedPipeline : A version of the pipeline without any default algorithms or parameters.
    mobgap.pipeline.MobilisedPipelineImpaired : A predefined pipeline for impaired walking.

    """

    @set_defaults(**{k: cf(v) for k, v in GenericMobilisedPipeline.PredefinedParameters.impaired_walking.items()})
    def __init__(
        self,
        *,
        gait_sequence_detection: BaseGsDetector,
        per_gs_reorientation: Optional[BaseReorientationCorrector],
        initial_contact_detection: BaseIcDetector,
        laterality_classification: BaseLRClassifier,
        cadence_calculation: Optional[BaseCadCalculator],
        stride_length_calculation: Optional[BaseSlCalculator],
        walking_speed_calculation: Optional[BaseWsCalculator],
        turn_detection: Optional[BaseTurnDetector],
        stride_selection: StrideSelection,
        wba: WbAssembly,
        dmo_thresholds: Optional[pd.DataFrame],
        dmo_aggregation: BaseAggregator,
        recommended_cohorts: Optional[tuple[str, ...]],
        gs_group_max_gap_s: float = 10.0,
        retain_intermediate_results: bool = True,
    ) -> None:
        super().__init__(
            gait_sequence_detection=gait_sequence_detection,
            per_gs_reorientation=per_gs_reorientation,
            initial_contact_detection=initial_contact_detection,
            laterality_classification=laterality_classification,
            cadence_calculation=cadence_calculation,
            stride_length_calculation=stride_length_calculation,
            walking_speed_calculation=walking_speed_calculation,
            turn_detection=turn_detection,
            stride_selection=stride_selection,
            wba=wba,
            dmo_thresholds=dmo_thresholds,
            dmo_aggregation=dmo_aggregation,
            recommended_cohorts=recommended_cohorts,
            gs_group_max_gap_s=gs_group_max_gap_s,
            retain_intermediate_results=retain_intermediate_results,
        )


@mobilised_pipeline_docfiller
class MobilisedPipelineUniversal(BaseMobilisedPipeline[BaseGaitDatasetT], Generic[BaseGaitDatasetT]):
    """Metapipeline that can use a specific pipeline depending on the cohort of the participant.

    This uses the ``recommended_cohorts`` parameter of the pipelines to determine which pipeline to use.
    You can provide any list of pipelines with their names to this class.
    However, there must be no overlap in the recommended cohorts of the pipelines.

    The pipeline that is used (and all its results) can be accessed via the ``pipeline_`` attribute.

    Parameters
    ----------
    pipelines
        A list of tuples with the name of the pipeline and the pipeline instance.
        The pipeline that has the cohort in its recommended cohorts will be used.
        If multiple pipelines are recommended for the same cohort an ValueError will be raised.
        If no pipeline is found, a ValueError will be raised.
        By default, the :class:`MobilisedPipelineHealthy` and :class:`MobilisedPipelineImpaired` are used.

    Attributes
    ----------
    %(primary_results)s
    %(intermediate_results)s
    pipeline_
        The pipeline that was used for the provided data with all its results.
    pipeline_name_
        The name of the pipeline that was used.


    Other Parameters
    ----------------
    %(other_parameters)s

    """

    _composite_params = ("pipelines",)

    pipelines: list[tuple[str, BaseMobilisedPipeline[BaseGaitDatasetT]]]

    datapoint: BaseGaitDatasetT

    pipeline_: BaseMobilisedPipeline[BaseGaitDatasetT]
    pipeline_name_: str

    def __init__(
        self,
        pipelines: list[tuple[str, BaseMobilisedPipeline[BaseGaitDatasetT]]] = cf(
            [("healthy", MobilisedPipelineHealthy()), ("impaired", MobilisedPipelineImpaired())]
        ),
    ) -> None:
        self.pipelines = pipelines

    def get_recommended_cohorts(self) -> Optional[tuple[str, ...]]:
        """Get the recommended cohorts for this pipeline.

        Returns
        -------
        recommended_cohorts
            The recommended cohorts for this pipeline or None
        """
        all_cohorts = set()
        for _, pipeline in self.pipelines:
            recommended_cohorts = pipeline.get_recommended_cohorts()
            if recommended_cohorts:
                all_cohorts.update(recommended_cohorts)
        if not all_cohorts:
            return None
        return tuple(all_cohorts)

    def iter_preprocessed_gs_groups(self, *, intersections: Optional[pd.DataFrame] = None) -> Iterator[RegionDataTuple]:
        """Iterate preprocessed GS groups or contained intervals from the selected pipeline."""
        if not hasattr(self, "pipeline_"):
            raise RuntimeError("Run the pipeline before iterating group signals.")
        return self.pipeline_.iter_preprocessed_gs_groups(intersections=intersections)

    @property
    def per_stride_parameters_(self) -> pd.DataFrame:
        return self.pipeline_.per_stride_parameters_

    @property
    def per_wb_parameters_(self) -> pd.DataFrame:
        return self.pipeline_.per_wb_parameters_

    @property
    def per_wb_parameter_mask_(self) -> Optional[pd.DataFrame]:
        return self.pipeline_.per_wb_parameter_mask_

    @property
    def aggregated_parameters_(self) -> Optional[pd.DataFrame]:
        return self.pipeline_.aggregated_parameters_

    @property
    def gs_group_list_(self) -> pd.DataFrame:
        return self.pipeline_.gs_group_list_

    @property
    def gs_list_(self) -> pd.DataFrame:
        return self.pipeline_.gs_list_

    @property
    def raw_ic_list_(self) -> pd.DataFrame:
        return self.pipeline_.raw_ic_list_

    @property
    def raw_turn_list_(self) -> pd.DataFrame:
        return self.pipeline_.raw_turn_list_

    @property
    def raw_per_sec_parameters_(self) -> pd.DataFrame:
        return self.pipeline_.raw_per_sec_parameters_

    @property
    def raw_per_stride_parameters_(self) -> pd.DataFrame:
        return self.pipeline_.raw_per_stride_parameters_

    @mobilised_pipeline_docfiller
    def run(self, datapoint: BaseGaitDatasetT) -> Self:
        """%(run_short)s.

        Parameters
        ----------
        %(run_para)s

        %(run_return)s
        """
        self.datapoint = datapoint
        # Check if there is overlap in the recommended cohorts
        # We want to find the first pair that has overlaps
        for p1, p2 in combinations(self.pipelines, 2):
            if p1[1].get_recommended_cohorts() and p2[1].get_recommended_cohorts():
                union = set(p1[1].get_recommended_cohorts()) & set(p2[1].get_recommended_cohorts())
                if union:
                    raise ValueError(
                        f"The provided pipelines with the names {p1[0]} and {p2[0]} have an overlap in the "
                        f"recommended cohorts: {union}"
                    )

        cohort = datapoint.participant_metadata["cohort"]
        for make_context, (name, pipeline) in iter_with_warning_error_context(self.pipelines):
            with make_context("pipeline", {"name": name, "cohort": cohort}):
                if pipeline.get_recommended_cohorts() and cohort in pipeline.get_recommended_cohorts():
                    self.pipeline_ = pipeline.reset().run(datapoint)
                    self.pipeline_name_ = name
                    return self
        raise ValueError(
            f"Could not determine the correct pipeline for the cohort {cohort}. "
            "Check the ``get_recommended_cohorts`` attribute of the pipelines."
        )
