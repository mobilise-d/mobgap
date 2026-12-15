# We only run some simple tests. For the rest the example regression tests should be sufficient.
import json

import pytest
from tpcp.caching import global_ram_cache, remove_ram_cache
from tpcp.optimize import DummyOptimize
from tpcp.testing import TestAlgorithmMixin

from mobgap.data import LabExampleDataset
from mobgap.gait_sequences import GsdIluz
from mobgap.gait_sequences.pipeline import GsdEmulationPipeline
from mobgap.utils.evaluation import Evaluation, EvaluationCV, save_evaluation_results

short_example_data = LabExampleDataset().get_subset(test="Test5", trial="Trial1")


def dummy_scoring(x, y):
    return {"bla": 0}


class TestMetaEvaluationCV(TestAlgorithmMixin):
    __test__ = True

    ALGORITHM_CLASS = EvaluationCV
    ONLY_DEFAULT_PARAMS = False

    @pytest.fixture
    def after_action_instance(self):
        return self.ALGORITHM_CLASS(short_example_data, cv_iterator=2, scoring=dummy_scoring).run(
            DummyOptimize(GsdEmulationPipeline(GsdIluz()), ignore_potential_user_error_warning=True)
        )


class TestMetaEvaluation(TestAlgorithmMixin):
    __test__ = True

    ALGORITHM_CLASS = Evaluation
    ONLY_DEFAULT_PARAMS = False

    @pytest.fixture
    def after_action_instance(self):
        return self.ALGORITHM_CLASS(short_example_data, scoring=dummy_scoring).run(GsdEmulationPipeline(GsdIluz()))


@pytest.fixture(params=[Evaluation, EvaluationCV])
def evaluation_class(request):
    cls = request.param
    global_ram_cache(restore_in_parallel_process=False)(cls)
    try:
        yield cls
    finally:
        remove_ram_cache(cls)


def test_cached_evaluation_timing_export(tmp_path, evaluation_class):
    pipeline = GsdEmulationPipeline(GsdIluz())
    if evaluation_class is EvaluationCV:
        evaluation = evaluation_class(short_example_data, scoring=dummy_scoring, cv_iterator=2).run(
            DummyOptimize(pipeline, ignore_potential_user_error_warning=True)
        )
    else:
        evaluation = evaluation_class(short_example_data, scoring=dummy_scoring).run(pipeline)

    path = tmp_path / "laboratory" / "iluz" / "timings.json"
    save_evaluation_results("iluz", evaluation, condition="laboratory", base_path=tmp_path)
    assert not path.exists()
    save_evaluation_results(
        "iluz", evaluation, condition="laboratory", base_path=tmp_path, include_non_stable_results=True
    )
    timing = json.loads(path.read_text())
    assert timing.keys() == {
        "runtime_s",
        "start_datetime",
        "end_datetime",
        "start_datetime_utc_timestamp",
        "end_datetime_utc_timestamp",
    }
    assert timing["runtime_s"] >= 0
    assert not hasattr(evaluation, "perf_")
