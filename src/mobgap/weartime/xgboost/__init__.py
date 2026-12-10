"""XGBoost wear-time algorithms, requiring XGBoost at import time."""

from mobgap.weartime._dependencies import require_dependencies

with require_dependencies("weartime", "xgboost"):
    from mobgap.weartime.xgboost._detector import WtdMegaritisXGBoost
    from mobgap.weartime.xgboost._trainer import WtdMegaritisXGBoostTrainer

__all__ = ["WtdMegaritisXGBoost", "WtdMegaritisXGBoostTrainer"]
