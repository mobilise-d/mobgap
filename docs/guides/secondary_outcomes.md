# Secondary mobility outcomes

Secondary digital mobility outcomes (SDMOs) describe aspects of walking that a single value for speed,
cadence or stride length can miss. Two people can walk at the same speed yet differ in how regularly their
steps repeat, how much their trunk moves from side to side, or how smoothly they turn.

```{warning}
**Research preview.** Secondary outcomes generally have less validation evidence than primary mobility outcomes.
Including a measure in mobgap does not establish that it has the same clinical validity as a primary outcome.
Before using any secondary measure directly as a clinical outcome, validate that specific measure for the
intended population, sensor placement, recording protocol and clinical use.
```

If you have a recording and want to calculate these outcomes, start with
{ref}`the full pipeline example <sphx_glr_auto_examples_secondary_outcomes__02_secondary_outcomes_after_pipeline.py>`.
If you already know the stride and turn boundaries, you can try
{ref}`the individual calculators on one bout <sphx_glr_auto_examples_secondary_outcomes__01_secondary_outcome_calculators.py>`.

## Choosing a measure

First decide what you want to compare. Suppose someone takes three turns during one walking bout (WB).
We get one smoothness score for the whole bout from the vertical gyroscope signal and three more
for the individual turns. The whole-bout score includes the walking between turns. Averaging the three
turn scores would answer a different question.

| Research question | Measures | What to look for |
| --- | --- | --- |
| How much does the trunk move? | Root mean square (RMS), standard deviation and range | Movement magnitude along each body axis and the contribution of each axis to the total. |
| How variable are the strides? | Stride coefficient of variation (CV) | Variation relative to the mean of the retained strides. |
| How consistently does the pattern repeat? | Step and stride regularity, symmetry and harmonic ratios | Similarity across successive steps and strides, or the balance of harmonic components within strides. |
| How concentrated is the walking rhythm? | Spectral peak frequency, height and width | The dominant rhythm and the spread of signal power around it. |
| How predictable is the signal? | Sample entropy | How often similar short patterns stay similar when extended by one sample. |
| How smooth is the movement? | Log dimensionless jerk (LDLJ) | Changes in acceleration or angular velocity over a bout or a turn. |
| In which direction does acceleration change most? | RMS jerk ratios | Horizontal jerk relative to vertical jerk. |
| How does the person turn? | Mean and peak angular velocity, turn smoothness | Rotation about the vertical axis during each turn. |

## Surprising results and deliberate conventions

### Longer bouts can look less smooth

**Repeating the same movement can lower the smoothness score.** For example, doubling the number
of identical walking cycles lowers acceleration log dimensionless jerk (LDLJ) by about 1.39
and angular LDLJ by about 2.77. Both measures include an explicit duration factor and an integral
that grows with each repetition. Negative scores are expected. More negative scores indicate less
smooth movement under this definition.

For a WB, the calculation covers the whole interval, including turns and gaps between retained strides.
Report duration alongside LDLJ. When groups differ in bout length, compare similar durations or account for
duration in the analysis. Even a change in how a detector joins walking sequences can change the distribution
of bout lengths and therefore the apparent smoothness. For turn smoothness, the relevant duration is the
length of the individual turn.

The two RMS jerk ratios behave differently. The common duration factor cancels between axes. Adding turns
or other movements can still change a ratio by changing the mix of movements in the window.

### The mean yaw rate can be part of the movement

If we walk straight ahead for several strides and end up facing the same direction, we expect the
mean yaw rate to be close to zero. Subtracting the mean before finding the peak can then help
remove a constant gyroscope offset. This is the default for LDLJ in mobgap.

During a turn, the mean yaw rate reflects the change in heading. Subtracting it can reduce the peak
used to normalise jerk and make the same turn appear less smooth. To keep this part of the movement,
use `zero_mean_normalisation=False` for angular velocity. For acceleration, subtracting the mean
removes a constant gravity projection. This combination follows the peak definitions in
[Melendez-Calderon et al. (2021)](https://doi.org/10.3389/fbioe.2020.558771).

For turns, the yaw score describes rotation about the vertical axis. The three-axis score also
includes movement about the other two axes. Report which signal and peak definition you used.

### The same stride sequence can give different variability estimates

Stride duration comes from successive initial contacts of the same foot. Missing one contact can turn two
one-second strides into a single two-second stride. The resulting increase in CV can reflect a detection
error. Inspect contact quality before interpreting unusually high variability.

In the primary pipeline, stride length, cadence and speed come from per-second estimates mapped onto strides.
Interpolation can smooth out real stride-to-stride variation. A low CV for those measures can therefore
reflect how the estimates were produced.

### Two ways to calculate the harmonic ratio

Two estimators can give different harmonic ratios even when applied to the same signal and strides.
The default peak/trough method averages normalized spectral coefficients across strides before
forming a ratio. The [Fourier method](https://doi.org/10.1016/j.jbiomech.2012.12.008) calculates
a ratio for each stride and averages those ratios. These operations give different weights to
individual strides. Report which method you used. Short strides can also leave too few samples
for the Fourier method.

### Other conventions to check before comparing values

- **Regularity and symmetry.** Peaks in the signal's autocovariance estimate the step and stride periods.
  In short or irregular bouts, a different rhythm may produce the selected peaks. The normalized estimates
  can exceed one. The side-to-side step measure reports the magnitude of a negative trough.
  `symmetry_k_is` is a fraction, so 0.1 means 10%. Near-zero denominators can make ratios unstable.
  The two smoothing variants can select different peaks.
- **Spectral amplitude.** Peak height describes how strongly power is concentrated around a frequency
  after standardization. Its unit is 1/Hz. A higher peak does not imply larger physical accelerations.
  Even a pure tone has a nonzero width when observed through a finite window.
- **RMS.** Acceleration RMS removes the mean, while gyroscope RMS includes the mean. A constant offset
  therefore affects the two measures differently. Axis-specific results also depend on sensor orientation.
- **Turn velocity.** The magnitude of the mean yaw velocity can be small when the person reverses direction.
  The peak uses the largest absolute velocity and can remain high in that same turn.

### Short windows change which observations contribute

Sample entropy depends on the time between samples. At the default internal rate of 50 Hz it requires
more than four seconds of data. Passing that minimum does not guarantee a reliable estimate. Keep the
sampling convention consistent and check how many bouts contributed a value. A missing value and a
measured value of zero have different meanings.

### Interpreting turn counts

The pipeline looks for turns within detected gait sequences, before it assembles walking bouts.
Turn counts therefore include turns that fall partly or entirely outside the final bouts, but
exclude any turns outside the detected gait sequences.

## Comparing recordings

In the default bout summary, each contributing bout has equal weight. A five-second bout and a one-minute bout
each contribute one observation. Missing values are excluded separately for each measure, so two summaries
for the same day may describe different sets of bouts. Report contributing counts and bout durations,
especially when comparing groups with different walking patterns.

For turn outcomes, decide whether you want to describe a typical turn or a typical participant.
If you pool all turns, a participant with 20 detected turns contributes ten times as many observations
as one with two. Summarizing turns within each participant first lets you give both participants
equal weight in a group comparison.

When comparing published or historical results, check the exact estimator, units and preprocessing.
The original MATLAB calculations and the Python calculators differ in several conventions, including
acceleration detrending, entropy sampling and the definition of jerk ratios. Primary-outcome validity
thresholds do not establish quality criteria for these secondary measures.
