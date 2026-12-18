"""Helpful pipelines to evaluate reorientation algorithms."""

from collections.abc import Hashable
from math import isfinite
from typing import Self

import pandas as pd
from scipy.spatial.transform import Rotation
from tpcp import OptimizableParameter, Pipeline
from tpcp.misc import iter_with_warning_error_context

from mobgap.data.base import BaseGaitDatasetWithReference
from mobgap.pipeline import iter_gs
from mobgap.re_orientation.base import BaseReorientationCorrector
from mobgap.utils.conversions import as_samples
from mobgap.utils.intervals import merge_intervals
from mobgap.utils.rotations import flip_dataset

# Labels describe simulated mounting states: identity, rotations around PA, and PA-flipped variants.
REORIENTATION_ROTATIONS = {
    "identity": Rotation.identity(),
    "pa_normal__rot_pa_pos90": Rotation.from_euler("z", 90, degrees=True),
    "pa_normal__rot_pa_180": Rotation.from_euler("z", 180, degrees=True),
    "pa_normal__rot_pa_neg90": Rotation.from_euler("z", -90, degrees=True),
    "pa_flipped__rot_pa_0": Rotation.from_euler("x", 180, degrees=True),
    "pa_flipped__rot_pa_pos90": Rotation.from_euler("xz", [180, 90], degrees=True),
    "pa_flipped__rot_pa_180": Rotation.from_euler("y", 180, degrees=True),
    "pa_flipped__rot_pa_neg90": Rotation.from_euler("xz", [180, -90], degrees=True),
}
REORIENTATION_LABELS = tuple(REORIENTATION_ROTATIONS.keys())
UNKNOWN_ORIENTATION_LABEL = "unknown"


def _orientation_class_from_result(algo: BaseReorientationCorrector) -> str:
    """Map a reorientation algorithm response to one of the simulated orientation classes."""
    if not hasattr(algo, "result_"):
        raise ValueError(
            "ReorientationEmulationPipeline requires algorithms to expose a `result_` "
            "attribute with at least `family` and `phase`."
        )

    result = algo.result_
    family = result.family
    phase = result.phase

    # phase is None when trust_gravity intentionally skips Stage 3 for
    # resolved is_up results, or when the bout is too short to compute phase.
    # The latter is unresolved and must stay unknown, even if no correction was
    # applied.
    if family is None:
        return UNKNOWN_ORIENTATION_LABEL
    if phase is None:
        if family == "is_up" and result.orientation_resolved and result.correction_action == "none":
            return "identity"
        return UNKNOWN_ORIENTATION_LABEL

    family_map = {
        "is_up": ("pa_flipped__rot_pa_0", "identity", phase < 0),
        "is_down": ("pa_normal__rot_pa_180", "pa_flipped__rot_pa_180", phase > 0),
        "ml_up": ("pa_normal__rot_pa_pos90", "pa_flipped__rot_pa_pos90", phase > 0),
        "ml_down": ("pa_flipped__rot_pa_neg90", "pa_normal__rot_pa_neg90", phase < 0),
    }

    if family not in family_map:
        return UNKNOWN_ORIENTATION_LABEL

    label_if_true, label_if_false, condition = family_map[family]
    return label_if_true if condition else label_if_false


class ReorientationEmulationPipeline(Pipeline[BaseGaitDatasetWithReference]):
    """Run a reorientation algorithm on simulated sensor misorientations.

    The pipeline groups reference walking bouts using the same gap rule as the
    Mobilise-D pipeline. For each group, including the intervening samples,
    it creates one copy for each supported rough mounting orientation using
    :func:`mobgap.utils.rotations.flip_dataset`, runs the wrapped algorithm, and
    stores the detected orientation class.

    Parameters
    ----------
    algo
        The reorientation algorithm to be run in the pipeline.

    gs_group_max_gap_s
        Maximum gap in seconds between reference intervals in a group, inclusive.

    Attributes
    ----------
    gs_group_list_
        Start and end sample of each group, indexed by ``gs_group_id``.
    predictions_
        Dataframe with one row per group and simulated orientation. The
        dataframe is indexed by ``gs_group_id`` and has the columns ``label`` and
        ``prediction``.
    predictions_per_gs_group_
        A dict containing one ``label``/``prediction`` dataframe per group.
    per_gs_group_algo_
        A dict of the reorientation algorithm instances run on each group and
        simulated orientation. The key is ``(gs_group_id, label)``.

    Other Parameters
    ----------------
    datapoint
        The datapoint that was passed to the run method.
    """

    algo: OptimizableParameter[BaseReorientationCorrector]

    gs_group_max_gap_s: float
    gs_group_list_: pd.DataFrame
    predictions_: pd.DataFrame
    predictions_per_gs_group_: dict[Hashable, pd.DataFrame]
    per_gs_group_algo_: dict[tuple[Hashable, str], BaseReorientationCorrector]

    def __init__(self, algo: BaseReorientationCorrector, *, gs_group_max_gap_s: float = 10.0) -> None:
        self.algo = algo
        self.gs_group_max_gap_s = gs_group_max_gap_s

    def run(self, datapoint: BaseGaitDatasetWithReference) -> Self:
        """Run the pipeline on a single datapoint."""
        self.datapoint = datapoint

        if not isfinite(self.gs_group_max_gap_s) or self.gs_group_max_gap_s < 0:
            raise ValueError("gs_group_max_gap_s must be finite and non-negative.")
        bounds = datapoint.reference_parameters_.wb_list[["start", "end"]].to_numpy(dtype="int64")
        max_gap = as_samples(self.gs_group_max_gap_s, datapoint.sampling_rate_hz)
        self.gs_group_list_ = pd.DataFrame(
            merge_intervals(bounds, gap_size=max_gap), columns=["start", "end"]
        ).rename_axis("gs_group_id")
        self.per_gs_group_algo_ = {}
        self.predictions_per_gs_group_ = {}
        predictions = []

        for make_group_context, (group, group_data) in iter_with_warning_error_context(
            iter_gs(datapoint.data_ss, self.gs_group_list_)
        ):
            with make_group_context("gs_group", {"gs_group_id": group.id, "start": group.start, "end": group.end}):
                group_predictions = []
                for make_orientation_context, (label, rotation) in iter_with_warning_error_context(
                    REORIENTATION_ROTATIONS.items()
                ):
                    with make_orientation_context("orientation", {"label": label}):
                        rotated_data = flip_dataset(group_data, rotation)
                        algo = self.algo.clone().detect_correct(
                            rotated_data, sampling_rate_hz=datapoint.sampling_rate_hz
                        )
                        self.per_gs_group_algo_[(group.id, label)] = algo
                        group_predictions.append(
                            {
                                "gs_group_id": group.id,
                                "label": label,
                                "prediction": _orientation_class_from_result(algo),
                            }
                        )
                self.predictions_per_gs_group_[group.id] = pd.DataFrame(group_predictions)[["label", "prediction"]]
                predictions.extend(group_predictions)

        self.predictions_ = pd.DataFrame(predictions, columns=["gs_group_id", "label", "prediction"]).set_index(
            "gs_group_id"
        )
        return self


__all__ = [
    "REORIENTATION_LABELS",
    "REORIENTATION_ROTATIONS",
    "ReorientationEmulationPipeline",
]
