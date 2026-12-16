"""Root pytest configuration for optional-dependency doctest collection."""

from importlib.util import find_spec

collect_ignore: list[str] = []

if find_spec("optuna") is None or find_spec("xgboost") is None:
    collect_ignore.append("src/mobgap/weartime/optimization.py")

if find_spec("xgboost") is None:
    collect_ignore.append("src/mobgap/weartime/xgboost")

if find_spec("tensorflow") is None or find_spec("keras") is None:
    collect_ignore.append("src/mobgap/weartime/cnn")
