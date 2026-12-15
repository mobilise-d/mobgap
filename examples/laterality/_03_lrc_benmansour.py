"""
BenMansour L/R Classifier
=========================

:class:`~mobgap.laterality.LrcBenMansour` uses just the mediolateral acceleration
to tell left and right foot contacts apart. It assigns each initial contact to
a foot based on the sign of the derivative of ``acc_ml``. Its output should be
comparable to the machine-learning classifier
:class:`~mobgap.laterality.LrcUllrich`, and because it uses accelerometer data
only, it lets you run more parts of the full analysis pipeline when no
gyroscope is available.

We'll use the initial contacts recorded by INDIP during a simulated daily-living
trial from the MS cohort. This lets us compare each predicted ``lr_label``
directly with the reference label for the same contact.
"""

from mobgap.data import LabExampleDataset

# %%
# Loading example data
# --------------------
# .. note ::
#    If you want to see how lab datasets and reference parameters are structured,
#    see :ref:`Loading example data <data_loading_example>`.
#
# We load one simulated daily-living trial (``Test11``, ``Trial1``) from an MS
# participant together with its INDIP reference walking bouts and initial
# contacts. Because we know this sensor was aligned with the sensor-frame
# convention, we convert it to body-frame axes with
# :func:`~mobgap.utils.conversions.to_body_frame`.
from mobgap.utils.conversions import to_body_frame

example_data = LabExampleDataset(
    reference_system="INDIP", reference_para_level="wb"
)
single_test = example_data.get_subset(
    cohort="MS", participant_id="001", test="Test11", trial="Trial1"
)

imu_data = to_body_frame(single_test.data_ss)
reference_wbs = single_test.reference_parameters_.wb_list

sampling_rate_hz = single_test.sampling_rate_hz
ref_ics = single_test.reference_parameters_.ic_list
ref_ics_rel_to_gs = single_test.reference_parameters_relative_to_wb_.ic_list

reference_wbs
# %%
# Applying the algorithm using reference ICs
# ------------------------------------------
# To isolate left/right classification from initial-contact detection errors, we
# pass the reference initial contacts from the INDIP system (with their
# ``lr_label`` column dropped) into ``LrcBenMansour``. In a real workflow, pass
# the output of an initial-contact detector instead.
#
# We iterate over the reference walking bouts with
# :class:`~mobgap.pipeline.GsIterator` and write each bout's predictions to the
# ``ic_list`` result slot, which holds the initial-contact table with the added
# ``lr_label`` column.
from mobgap.laterality import LrcBenMansour
from mobgap.pipeline import GsIterator

iterator = GsIterator()
algo = LrcBenMansour()

for (gs, data), result in iterator.iterate(imu_data, reference_wbs):
    result.ic_list = algo.predict(
        data,
        ic_list=ref_ics_rel_to_gs.loc[gs.id].drop("lr_label", axis=1),
        sampling_rate_hz=sampling_rate_hz,
    ).ic_lr_list_

detected_ics = iterator.results_.ic_list
detected_ics.assign(ref_lr_label=ref_ics.lr_label)

# %%
# Compare ``lr_label`` with ``ref_lr_label`` in the table above to see where the
# predicted foot matches the INDIP reference and where individual steps flip.
# To score laterality predictions across multiple recordings with accuracy and
# confusion matrices, see :ref:`LRC Evaluation <lrc_evaluation>`.
