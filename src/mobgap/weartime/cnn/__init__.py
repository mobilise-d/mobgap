"""CNN and CNN-LSTM wear-time algorithms, requiring TensorFlow/Keras at import time."""

from mobgap.weartime._dependencies import require_dependencies

with require_dependencies("weartime-nn", "tensorflow", "keras"):
    from mobgap.weartime.cnn._detector import WtdMegaritisCNN
    from mobgap.weartime.cnn._model import (
        KerasWeartimeModel,
        MegaritisCnnLstmWeartimeModel,
        MegaritisCnnWeartimeModel,
        load_keras_weartime_model,
    )
    from mobgap.weartime.cnn._trainer import WtdMegaritisCNNTrainer

__all__ = [
    "KerasWeartimeModel",
    "MegaritisCnnLstmWeartimeModel",
    "MegaritisCnnWeartimeModel",
    "WtdMegaritisCNN",
    "WtdMegaritisCNNTrainer",
    "load_keras_weartime_model",
]
