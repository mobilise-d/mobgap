"""Public wear-time dependency boundaries in fresh Python processes."""

from __future__ import annotations

import subprocess
import sys

import pytest

_CORE_AND_MISSING_EXTRAS_SCRIPT = """\
from mobgap.weartime import TrainingData, WearTimeModelConfig, WtdMegaritisSignal
from mobgap.weartime.evaluation import wtd_score
from mobgap.weartime.pipeline import WtdEmulationPipeline

WtdMegaritisSignal()

for module, missing, extra in (
    ("mobgap.weartime.cnn", "tensorflow", "weartime-nn"),
    ("mobgap.weartime.xgboost", "xgboost", "weartime"),
    ("mobgap.weartime.optimization", "optuna", "weartime"),
):
    try:
        __import__(module)
    except ModuleNotFoundError as exc:
        assert exc.name == missing, f"Expected missing {missing}, got {exc.name}"
        assert f"uv add 'mobgap[{extra}]'" in str(exc), str(exc)
    else:
        raise AssertionError(f"{module} must require {missing}")
"""


@pytest.mark.parametrize(
    ("required", "blocked", "code"),
    [
        (
            (),
            ("tensorflow", "keras", "xgboost", "optuna"),
            _CORE_AND_MISSING_EXTRAS_SCRIPT,
        ),
        (
            ("optuna",),
            ("tensorflow", "keras", "xgboost"),
            "from mobgap.weartime.optimization import WearTimeOptunaSearch",
        ),
        (
            ("xgboost", "optuna"),
            ("tensorflow", "keras"),
            (
                "from mobgap.weartime.xgboost import WtdMegaritisXGBoost, WtdMegaritisXGBoostTrainer\n"
                "from mobgap.weartime.optimization import WearTimeOptunaSearch\n"
                "trainer = WtdMegaritisXGBoostTrainer(WtdMegaritisXGBoost())\n"
                "WearTimeOptunaSearch(trainer, "
                "**WtdMegaritisXGBoostTrainer.HyperparameterSearchPresets.sustain_weartime).clone().create_objective()"
            ),
        ),
        (
            ("tensorflow", "keras"),
            ("xgboost", "optuna"),
            "from mobgap.weartime.cnn import WtdMegaritisCNNTrainer\nWtdMegaritisCNNTrainer()",
        ),
        (
            ("tensorflow", "optuna"),
            ("xgboost",),
            (
                "from mobgap.weartime.cnn import WtdMegaritisCNNTrainer\n"
                "from mobgap.weartime.optimization import WearTimeOptunaSearch\n"
                "trainer = WtdMegaritisCNNTrainer(**WtdMegaritisCNNTrainer.PredefinedParameters.empty_cnn)\n"
                "WearTimeOptunaSearch(trainer, "
                "**WtdMegaritisCNNTrainer.HyperparameterSearchPresets.sustain_weartime).clone().create_objective()"
            ),
        ),
    ],
    ids=["core", "optimizer", "xgboost-only", "cnn-only", "cnn-search"],
)
def test_public_imports_require_only_their_dependencies(
    required: tuple[str, ...], blocked: tuple[str, ...], code: str
) -> None:
    """Unrelated optional dependencies do not prevent imports, and missing extras report install hints."""
    for dependency in required:
        pytest.importorskip(dependency)
    setup = f"""import importlib.abc, sys
blocked = {blocked!r}
class MissingDependency(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in blocked:
            raise ModuleNotFoundError(fullname, name=fullname.split(".")[0])
sys.meta_path.insert(0, MissingDependency())
"""
    result = subprocess.run(
        [sys.executable, "-c", setup + code], capture_output=True, text=True, timeout=60, check=False
    )
    assert result.returncode == 0, result.stderr
