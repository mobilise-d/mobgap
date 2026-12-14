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

For a complete analysis, follow {ref}`sphx_glr_auto_examples_secondary_outcomes__02_secondary_outcomes_after_pipeline.py`.
For a worked example of each measure on a single signal window, see
{ref}`sphx_glr_auto_examples_secondary_outcomes__01_secondary_outcome_calculators.py`.

## What does each outcome describe?

Most measures describe one accepted walking bout (WB). Turn measures describe one detected turn.
The distinction matters when comparing participants who take different numbers of turns or walk for
different lengths of time.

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

**Repeating exactly the same movement can lower the smoothness score.** The acceleration and gyroscope
LDLJ measures use the entire bout, including turns and gaps between retained strides. They include an
explicit duration factor as well as an integral that grows with each repetition. Doubling the number of
identical cycles lowers acceleration LDLJ by about 1.39 and angular LDLJ by about 2.77. Negative scores are
expected. More negative scores indicate less smooth movement under this definition.

Report duration alongside LDLJ. When groups differ in bout length, compare similar durations or account for
duration in the analysis. Even a change in how a detector joins walking sequences can change the distribution
of bout lengths and therefore the apparent smoothness. For turn smoothness, the relevant duration is the
length of the individual turn.

The two RMS jerk ratios behave differently. The common duration factor cancels between axes. Adding turns
or other movements can still change a ratio by changing the mix of movements in the window.

### The same stride sequence can give different variability estimates

Stride duration comes from successive initial contacts of the same foot. Missing one contact can turn two
one-second strides into a single two-second stride. The resulting increase in CV can reflect a detection
error. Inspect contact quality before interpreting unusually high variability.

In the primary pipeline, stride length, cadence and speed come from per-second estimates mapped onto strides.
Interpolation can smooth out real stride-to-stride variation. A low CV for those measures can therefore
reflect how the estimates were produced.

### Similar names can describe different quantities

- **Harmonic ratios.** The default peak/trough method averages normalized spectral coefficients before
  forming a ratio. The [Fourier method](https://doi.org/10.1016/j.jbiomech.2012.12.008) calculates a ratio
  for each stride and averages those ratios. The results can differ substantially even on identical strides.
  Report which method you used. Short strides can also leave too few samples for the Fourier method.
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

Turn detection runs within gait sequences before walking bouts are accepted. A detected turn can cross
a bout boundary or fall outside all accepted bouts. Turns outside detected gait sequences are never
searched for. A count of these turns therefore describes the detected walking context only.

## Comparing recordings

Each contributing bout has equal weight in a bout summary. A five-second bout and a one-minute bout
each contribute one observation. Missing values are excluded separately for each measure, so two summaries
for the same day may describe different sets of bouts. Report contributing counts and bout durations,
especially when comparing groups with different walking patterns. Turn outcomes remain separate.

When comparing published or historical results, check the exact estimator, units and preprocessing.
The original MATLAB calculations and the Python calculators differ in several conventions, including
acceleration detrending, entropy sampling and the definition of jerk ratios. Primary-outcome validity
thresholds do not establish quality criteria for these secondary measures.

(recommended-sdmos-per-cohort)=
## Historical SDMO selections by cohort

The original documentation describes a SUSTAIN evaluation of 53 Mobilise-D signal-based parameters.
The lists below preserve its historical selections. The repository does not include the criteria or validation
analysis behind these lists. Buekers et al. [1] address recording time for primary DMOs.

### MS
- `wb_10__amplitude_is__p90`
- `wb_30__amplitude_is__std`
- `wb_30__freq_pa__p10`
- `wb_30__freq_is__p10`
- `all__harmonic_ratio_acc_pa__median`
- `wb_10__harmonic_ratio_acc_pa__p10`
- `wb_30__harmonic_ratio_acc_is__std`
- `wb_30__jerk_acc_is__p10`
- `wb_10__rms_ratio_acc_is__p90`
- `wb_30__range_acc_pa__p10`
- `wb_30__step_regularity_is__p10`
- `wb_30__step_regularity_is__median`
- `wb_60__step_regularity_is__p90`
- `wb_10__stride_regularity_is__p90`
- `wb_30__stride_regularity_is__std`
- `wb_10__symmetry_k_is__p90`

### PD
- `wb_30__amplitude_is__std`
- `wb_60__amplitude_is__std`
- `wb_10__jerk_acc_is__std`
- `wb_30__rms_total_acc__std`
- `wb_30__range_acc_pa__p90`
- `wb_30__range_acc_pa__median`
- `wb_60__range_acc_pa__std`
- `wb_30__range_acc_ml__p90`
- `wb_30__range_acc_ml__median`

### PFF
- `wb_30__amplitude_is__std`
- `wb_60__amplitude_is__std`
- `wb_30__freq_pa__p10`
- `wb_30__jerk_acc_is__p10`
- `wb_30__jerk_acc_is__median`
- `wb_60__jerk_acc_is__p10`
- `wb_30_60__angular_acceleration_gyr_is__p90`
- `wb_30_60__range_acc_pa__std`
- `wb_60__range_acc_pa__std`
- `wb_30_60__range_acc_ml__std`
- `wb_30__range_acc_ml__p90`
- `wb_30__range_acc_ml__median`
- `wb_60__range_acc_ml__p10`
- `wb_30__sd_gyr_ml__std`
- `wb_30__stride_regularity_is__std`

### COPD
- `wb_30__amplitude_is__std`
- `all__cv_stride_length_m__p10`
- `wb_30__rms_total_acc__p10`
- `wb_30__rms_total_acc__std`
- `wb_30__range_acc_pa__p10`
- `wb_30__range_acc_pa__p90`
- `wb_30__range_acc_pa__median`
- `wb_30__range_acc_ml__p90`
- `wb_30__stride_regularity_is__std`


## References

[1] Buekers, J., et al. Digital assessment of real-world walking in people with impaired mobility: How many hours and days are needed? *Int J Behav Nutr Phys Act*, 2025. 22(1)
