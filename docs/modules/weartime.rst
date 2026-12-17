Wear-time detection
===================

.. automodule:: mobgap.weartime
    :no-members:
    :no-inherited-members:

References
----------

.. [1] Megaritis, D., Tasca, P., Kirk, C., Bicer, M., Caulfield, B., Rooks, D., Cereatti, A., Vogiatzis, I., &
   Del Din, S. (2026). Wear-Time Detection for Lower-Back Wearable Devices: A Validation Study from Signal
   Processing to Foundation Models. *Sensors*, 26(24), 7965. https://doi.org/10.3390/s26247965

Algorithms
++++++++++
.. currentmodule:: mobgap.weartime

.. autosummary::
   :toctree: generated/weartime
   :template: class_without_presets.rst

    AssumeAlwaysWornWearTimeDetector
    WtdMegaritisSignal
    xgboost.WtdMegaritisXGBoost
    xgboost.WtdMegaritisXGBoostTrainer
    WearTimeModelConfig
    cnn.WtdMegaritisCNN
    cnn.WtdMegaritisCNNTrainer
    cnn.KerasWeartimeModel
    cnn.MegaritisCnnWeartimeModel
    cnn.MegaritisCnnLstmWeartimeModel

Base classes
++++++++++++
.. currentmodule:: mobgap.weartime.base

.. autosummary::
   :toctree: generated/weartime
   :template: class.rst

    BaseWeartimeDetector

Pipelines
+++++++++
.. currentmodule:: mobgap.weartime.pipeline

.. autosummary::
   :toctree: generated/weartime
   :template: class.rst

    WtdEmulationPipeline

Evaluation
++++++++++
.. currentmodule:: mobgap.weartime.evaluation

.. autosummary::
   :toctree: generated/weartime

    wtd_score

.. autosummary::
   :toctree: generated/weartime
   :template: func.rst

    wtd_per_datapoint_score
    wtd_final_agg
    calculate_wtd_classification_summary
    calculate_wtd_simulated_non_wear_summary

Interval utilities
++++++++++++++++++
.. currentmodule:: mobgap.weartime.utils

.. autosummary::
   :toctree: generated/weartime
   :template: func.rst

    clip_intervals_to_waking_hours

Optimization
++++++++++++
.. currentmodule:: mobgap.weartime.optimization

.. autosummary::
   :toctree: generated/weartime
   :template: class.rst

    WearTimeOptunaSearch