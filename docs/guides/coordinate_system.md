# Coordinate System

For any IMU based application it is important that the Coordinate system (definition and orientation) is clearly 
defined.
Otherwise, algorithms might use the wrong axis or defined calculations might not work at all (believe us, it happened to
us too, ... more than once).
Therefore, before using any algorithm in mobgap, make sure that the coordinate system of your data matches our 
expectations.

In general, we differentiate between 4 different coordinate systems:

1. The IMU sensor frame, defined by the sensor axes (x, y, z) when the sensor is mounted in its expected physical orientation relative to the body.
2. The body frame, defined by the axis IS (inferior-superior), ML (medial-lateral), PA (posterior-anterior) and moves
   with the body/sensor.
3. The "normal" global frame, defined by the axis gx, gy, gz that is defined globally* and does not move with the sensor.
   (* the initial orientation is defined by the first sample of the data)
4. The body-aligned global frame, defined by the axis GIS, GML, GPA and that is fixed like the global frame but
   expressed in terms of body axis in the initial position.

**All** of these coordinate systems follow the [right-hand rule](https://en.wikipedia.org/wiki/Right-hand_rule) and the direction of rotation defined by the 
positive direction of the angular velocity follows the right-hand "thumb" rule around the respective positive direction 
of the acceleration.

Below, we will go through the coordinate systems in the order in which you likely will encounter them when working with
mobgap.

## Figures for Quick Reference

```{figure} ./images/coordinate_systems.svg
:name: coordinate_system

Overview over all 4 coordinate systems. Details below.
```

```{figure} ./images/coordinate_transformations.svg
:name: coordinate_system_transform

Available transformation functions between the different coordinate systems.
To transform between sensor-fixed and global frames, you always need the orientation information.
This is usually provided by the orientation estimation algorithms.
The orientation estimation algorithms in mobgap support both sensor frame or body frame data as input.
You can then either use the `orientation_object_` output and provide it to `transform_to_global_frame` or use the 
`rotated_data_` output that is already transformed to the global frame.
In both cases, input data in the sensor frame will lead to output in the normal global frame and input data in the body 
frame will lead to output in the body-aligned global frame.
More details below.
```

## Body Frame

The body frame is defined by the axis IS (inferior-superior), ML (medial-lateral), PA (posterior-anterior) and is
simply a renaming of the sensor axes.
The figure above shows the expected direction of the body frame axis.
The naming of the axis/conversion of the sensor frame is as follows:
    - x -> IS (inferior-superior)
    - y -> ML (medial-lateral)
    - z -> PA (posterior-anterior)

In code, this transformation can be done by the {py:func}`~mobgap.utils.to_body_frame` function.
This will return a dataframe with renamed axis and the same index as the input data.

**Note:** This assumes your raw data already uses mobgap's x, y, z axis naming convention. 
Different IMU devices may use different axis labels or column orders, so you will need to 
pre-process such data to match mobgap's expected format before calling `to_body_frame()`.

Most algorithms in mobgap expect the data to be in the body frame, so that they can easily work on the "upwards" or
"forward" axis, and raise an error if passed sensor-frame data.
Algorithms that do not depend on fixed anatomical mounting (such as orientation estimation, norm-based gait sequence
or initial-contact detectors, and orientation-invariant wear-time detectors) accept both the sensor frame and the body
frame, converting internally when needed.
Conversely, reorientation algorithms such as {py:class}`~mobgap.re_orientation.ReorientationMethodDM` require
sensor-frame input and raise an error if given body-frame data, because reorientation should never run on data already
assumed to be aligned.

## Choosing the Frame at Data Loading Time

Given how important it is to understand the orientation of your data, mobgap 2.0 moved the coordinate-frame decision
into the data loader and out of the pipeline. The `data_ss` property of a dataset loader can now return either
**body-frame** columns (`acc_is`, `acc_ml`, `acc_pa`, ...) when you know the sensor is correctly aligned based on the
measurement setup, or **sensor-frame** columns (`acc_x`, `acc_y`, `acc_z`, ...) when the mounting orientation is
uncertain.

The Mobilise-D pipelines and most algorithms raise an error if data in the wrong coordinate frame is passed to them.
In particular, you cannot run a pipeline configured for body-frame data (without automatic reorientation) on a dataset
that does not provide body-frame `data_ss`; likewise, a pipeline with automatic reorientation enabled raises an error
if given data that is already labeled in the body frame. This ensures conscious, explicit handling of sensor
orientation throughout your workflow.

Base dataset classes ({py:class}`~mobgap.data.base.BaseGaitDataset`,
{py:class}`~mobgap.data.BaseGenericMobilisedDataset`, {py:class}`~mobgap.data.BaseAX6Dataset`,
{py:class}`~mobgap.data.BaseTVSDataset`) do not impose an alignment parameter on subclasses—each concrete dataset
decides which frame `data_ss` returns, while `data` (the multi-sensor dictionary) always stays in the raw sensor frame:

- Return **body-frame** `data_ss` when you **know** the lower-back sensor was mounted in the expected Mobilise-D
  orientation (`x -> is`, `y -> ml`, `z -> pa`).
- Return **sensor-frame** `data_ss` when mounting orientation is **unknown, unverified, or may change** during a
  recording, so body-frame-only pipelines and algorithms fail loudly instead of silently producing wrong outputs.

Built-in concrete datasets handle this according to how much is known about the underlying recording protocol:

- **Fixed-study datasets** ({py:class}`~mobgap.data.LabExampleDataset`, {py:class}`~mobgap.data.TVSLabDataset`,
  {py:class}`~mobgap.data.TVSFreeLivingDataset`, {py:class}`~mobgap.data.MsProjectDataset`,
  {py:class}`~mobgap.data.SustainWearTimeDataset`) represent studies with a known aligned lower-back mounting protocol
  and always return body-frame `data_ss` (no alignment flag).
- **Generic loaders and evaluation wrappers** expose `assume_single_sensor_aligned_to_body_frame`, which applies only
  to the selected single sensor exposed via `data_ss` while `data` always preserves raw sensor-frame columns:
  {py:class}`~mobgap.data.GenericMobilisedDataset` defaults to `True`, while {py:class}`~mobgap.data.AX6Dataset`,
  {py:class}`~mobgap.data.GaitDatasetFromData`, and {py:class}`~mobgap.re_orientation.evaluation.MisorientedDataset`
  default to `False`.

Pipelines never silently call {py:func}`~mobgap.utils.conversions.to_body_frame`. A standard
{py:class}`~mobgap.pipeline.MobilisedPipelineHealthy` / {py:class}`~mobgap.pipeline.MobilisedPipelineImpaired` without
`per_gs_reorientation` requires body-frame `data_ss`; enabling `per_gs_reorientation` requires sensor-frame `data_ss`.

### Recipe: overriding the frame in a custom loader or test

If you use a dataset loader that returns a fixed frame—or if you need to force a specific frame for testing—subclass
the dataset and override `data_ss`:

```{code-block} python
import pandas as pd
from mobgap.data import AX6Dataset
from mobgap.utils.conversions import to_body_frame, to_sensor_frame


class AlignedAX6Dataset(AX6Dataset):
    @property
    def data_ss(self) -> pd.DataFrame:
        return to_body_frame(super().data_ss)
```

Use {py:func}`~mobgap.utils.conversions.to_sensor_frame` in the same pattern when forcing a body-frame dataset back into
the sensor frame.

## Sensor Frame

The sensor frame defines the expected physical orientation where the sensor axes (x, y, z) align with the anatomical
body axes (IS, ML, PA).
We expect these axis directions to follow the directions of the MM+ sensor of McRoberts (when worn correctly), which is 
the primary sensor used in the mobilise-d project.
In this correct orientation, the sensor (when attached correctly) has:

- the x-axis pointing upwards (IS direction)
- the y-axis pointing to the right (ML direction)
- the z-axis pointing forward (PA direction)

### When sensor mounting is known and controlled

To use all functions and algorithms in mobgap, you need to make sure that your data follows the same conventions.
This means, you likely need to define a rotation matrix that transforms your data into the expected coordinate system.
This transformation is usually derived based on the known mounting orientation of your sensor.
Have a look at the sections 3 and 4 in this 
[guide in gaitmap](https://gaitmap.readthedocs.io/en/latest/source/user_guide/prepare_data.html#converting-into-the-correct-units) 
for more information on how to do this.

### When sensor mounting is unknown or may change during a recording

Knowing your sensor mounting orientation is always preferable because fixed rotations give predictable results.
Enable automatic reorientation only when mounting is genuinely unknown or can change during unsupervised free-living
recordings. Running reorientation on already aligned data can occasionally select the wrong orientation and degrade
downstream gait outcomes.

When mounting is unknown, {py:class}`~mobgap.re_orientation.ReorientationMethodDM` detects and corrects 90-degree and
180-degree mounting rotations during walking from accelerometer patterns in three stages:

1. Identify which device axis captures gravity (vertical acceleration).
2. Determine whether gravity points up or down and rotate the data so gravity aligns with the expected vertical axis.
3. Use cross-spectral phase analysis between the vertical and posterior-anterior axes to resolve the mediolateral and
   posterior-anterior directions.

The algorithm handles the eight discrete orientations shown below. It assumes one flat surface of the lower-back sensor
rests against the body and that the sensor’s `z` axis aligns with PA (even if its sign is reversed). It does not
correct arbitrary small tilt errors. For a worked walkthrough, see {ref}`Reorientation Method DM <reorientation_method_dm>`.

<p align="center">
  <img src="../_static/images/orientation_families.svg" alt="Sensor orientation families" width="500" style="background-color: white; padding: 20px;">
</p>

**Figure.** The eight device orientations handled for a lower-back IMU: belt-worn (`is_up`, `is_down`) and
patch-attached (all four families). Family `is_up` A (top-left) is the reference orientation (IS up, ML right, PA
forward). Labels beside each panel show the rotation from the reference frame: `rot(x)` rotates around x/IS, `rot(y)`
around y/ML, and `rot(z)` around z/PA. Composite labels (such as `180° rot(x) + 90° rot(z)`) apply sequentially. Within
each family (`is_up`, `is_down`, `ml_up`, `ml_down`), the two orientations differ only in ML and PA sign, which
cross-spectral phase analysis separates. The green circle shows PA direction: dot (•) points backward, cross (×) points
forward.

Inside {py:class}`~mobgap.pipeline.MobilisedPipelineHealthy`, automatic reorientation is off by default.
When enabled, it applies one correction to each group of gait sequences. The pipeline assumes that the sensor
mounting stays fixed across gaps of up to `gs_group_max_gap_s` (10 seconds by default).
Load the dataset in the sensor frame (`assume_single_sensor_aligned_to_body_frame=False` on generic loaders such as
{py:class}`~mobgap.data.AX6Dataset`, {py:class}`~mobgap.data.GenericMobilisedDataset`, or
{py:class}`~mobgap.data.GaitDatasetFromData`), and for a lower-back sensor whose `z` axis lies along PA, pair
`per_gs_reorientation=ReorientationMethodDM(correction_mode="full")` with
`gait_sequence_detection=GsdIluzAdaptiveGravity(expected_pa_axis="z", pa_peak_aggregation="max")` instead of the
standard {py:class}`~mobgap.gait_sequences.GsdIluz`. {py:class}`~mobgap.gait_sequences.GsdIluzAdaptiveGravity` accepts
sensor-frame input and estimates the vertical axis before reorientation.

## Global coordinate system

In addition to the body frame, we also define a global coordinate system.
This coordinate system is fixed in space and does not move with the sensor or the body.

To transform data from the body frame to the global frame, you usually need to apply an orientation estimation 
algorithm.
These are usually sensor fusion algorithm that combine the data from the accelerometer and gyroscope 
(and potentially magnetometer or other additional modalities) to estimate the orientation of the sensor in a fixed
global coordinate system.
In mobgap, we provide an implementation of the {py:class}`~mobgap.orientation_estimation.Madgwick` algorithm for this 
purpose, but other algorithms can be used as well.

The global frame definition follows the commonly used axis definitions used in many sensor fusion algorithms:

- gz -> upwards (i.e. gravity aligned)
- gy -> left (i.e. extracted from the sensor orientation at t=0, note that this is the **negative** direction of the 
  sensor y-axis/ML axis)
- gx -> forward (i.e. the direction of movement extracted from the sensor orientation at t=0)

By following the most common definitions here, we hope to make it easier to use other sensor fusion algorithms with
mobgap.
However, as the axis definitions in the global frame are not directly defined by the axis in the sensor frame at t=0,
some care should be taken when using other sensor fusion algorithms.

The initial sensor orientation in the global coordinate system should be set to the neutral orientation of the 
sensor frame:

```{code-block} python
import numpy as np

# Initial orientation of the sensor in the global coordinate system
R = np.array([[0, 0, 1],
              [0, -1, 0],
              [1, 0, 0]])
```

The quaternion values of this rotation matrix are `[\sqrt{2}/2, 0, \sqrt{2}/2, 0]` (in a (x, y, z, w) convention).
This value as scipy rotation object is available `mobgap` package as `mobgap.consts.INITIAL_MOBILISED_ORIENTATION` and
should be used as the initial orientation for any sensor fusion algorithm.

When working with IMU data projected into the global frame, you should always be aware that the axis definitions are
different from the sensor frame.
However, that makes it quite inconvenient to work with the data.
In particular for algorithm like {py:class}`~mobgap.turning.TdElgohary` that can either be used in a sensor-fixed or
global frame, and needs the axis pointing "upwards" in both cases.

Therefore, we introduce the body-aligned global frame.

## Body-aligned global frame

The body-aligned global frame is defined by the axis GIS (global inferior-superior), GML (global medial-lateral),
GPA (global posterior-anterior) and is fixed in space like the global frame.
However, the axis are defined in terms of the body frame axis.
This allows to easily pick, for example, the axis that points "upwards" without remembering the global frame convention.

To transform between the global and body-aligned global frame, you can use the {py:func}`~mobgap.utils.to_body_frame` 
function.

Further, to make the common usecase of transferring body-frame data to the body-aligned global frame easier, the 
orientation estimation algorithms like the {py:class}`~mobgap.orientation_estimation.Madgwick` algorithm allow to use
body-frame data (i.e., `acc_ic`, `acc_pa`, ...) as input and return the data (`self.rotated_data_`) in the body-aligned 
global frame, when body-frame input is detected.
Under the hood, this uses {py:func}`~mobgap.utils.conversions.transform_to_global_frame` that takes the orientation 
estimation from sensor to normal global frame as input and correctly applies it to either sensor frame or body frame 
data (see graphic above for more details).
