# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/) (+ the Migration Guide),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- `f1_score` and `precision_recall_f1_score` with `zero_division=1` now return an F1 score of 0 instead of 1 when
  there are no true positives, but there are false positives or false negatives. `f1_score` now passes
  `zero_division` on to the precision and recall it is computed from.

## [2.0.0a1] - 2026-12-22

First alpha for MobGap 2.0. Changes are relative to 1.2.0.

### Breaking changes

- Coordinate-frame selection is now explicit at the dataset boundary instead of silent sensor-to-body relabeling inside
  pipelines:
  - Dataset loaders decide whether `data_ss` returns body-frame columns (`acc_is`, `acc_ml`, `acc_pa`, `gyr_is`,
    `gyr_ml`, `gyr_pa`) when sensor mounting is verified, or sensor-frame columns (`acc_x`, `acc_y`, `acc_z`, ...)
    when mounting orientation is unknown or unverified. Multi-sensor `data` remains in the raw sensor frame.
  - Base dataset classes (`BaseGaitDataset`, `BaseGaitDatasetWithReference`, `BaseGenericMobilisedDataset`,
    `BaseAX6Dataset`, `BaseTVSDataset`) do not define an alignment parameter.
  - Fixed-study loaders (`LabExampleDataset`, `TVSLabDataset`, `TVSFreeLivingDataset`, `MsProjectDataset`) always
    return body-frame `data_ss` without an alignment parameter, while `data` remains in the raw sensor frame.
  - Generic/wrapper loaders expose `assume_single_sensor_aligned_to_body_frame` for `data_ss`:
    `GenericMobilisedDataset` defaults to `True`, while `AX6Dataset`, `GaitDatasetFromData`, and `MisorientedDataset`
    default to `False`.
  - Removed silent `to_body_frame` conversions and `convert_to_body_frame` parameters from `GenericMobilisedPipeline`,
    `GsdEmulationPipeline`, `IcdEmulationPipeline`, `CadEmulationPipeline`, `SlEmulationPipeline`, and
    `LrcEmulationPipeline`.
  - `GenericMobilisedPipeline` now raises a `ValueError` if `per_gs_reorientation=None` receives sensor-frame
    `data_ss`, or if `per_gs_reorientation` is enabled on body-frame `data_ss`.
  - `ReorientationMethodDM.detect_correct` now requires sensor-frame input and raises if passed body-frame data.

- Treat measurements within 1e-9 of a threshold in the measurement's units as equal to that threshold.
  This applies to stride lengths, turn angles, physiological DMO limits, Iluz gait sequence durations,
  stride and turn durations, walking bout breaks and duration bins. For example, a 15 cm stride at the
  default exclusive minimum is excluded and a 45° turn at the inclusive minimum is retained.
  Use the previous release to reproduce earlier decisions for borderline values. (https://github.com/mobilise-d/mobgap/pull/318)

- Per-second gait parameter tables (`cadence_per_sec_`, `stride_length_per_sec_`, `step_length_per_sec_`,
  `walking_speed_per_sec_`, `raw_per_sec_parameters_`, and `GsIterator` per-second results) are now indexed by
  zero-based integer `sec_id` instead of rounded `sec_center_samples`, and include exact floating-point half-open
  sample-bound columns `sec_start_samples` and `sec_end_samples` before the metric columns.
  `naive_sec_paras_to_regions(region_list, sec_paras)` no longer accepts `sampling_rate_hz` and maps directly from
  `sec_start_samples` and `sec_end_samples`, rejecting non-contiguous intervals or ungrouped multi-sequence tables.
  - **Custom calculators:** build outputs with `mobgap.utils.per_second.create_sec_grid(len(data), sampling_rate_hz=fs)`
    instead of `as_samples(..., fs)` indices.
  - **Combining per-second tables and `WsNaive`:** use `mobgap.utils.per_second.combine_sec_parameters(...)` instead of
    `pd.concat(..., axis=1)` to validate alignment and avoid duplicating bound columns. `WsNaive.calculate` now
    requires `cadence_per_sec` and `stride_length_per_sec` to have identical index names, labels, row order, and
    matching `sec_start_samples` / `sec_end_samples` bounds rather than relying on implicit pandas label alignment.
  - **Aggregating and selecting metric columns:** select metric columns explicitly by name (e.g.,
    `df.groupby("wb_id")[["cadence_spm"]].mean()` instead of `df.groupby("wb_id").mean()`, `.iloc[:, 0]`, or
    `.squeeze()`) so `sec_start_samples` and `sec_end_samples` are not averaged or selected as metrics. Because the
    final partial second retains its nominal 1-second width, do not use the floating-point bounds for direct integer
    slicing.
  - **Second centers and persisted results:** compute exact float centers with
    `mobgap.utils.per_second.sec_id_to_center_samples(sec_id, sampling_rate_hz=fs, offset_samples=...)` for a single
    sequence, or `df["sec_start_samples"] + (df["sec_end_samples"] - df["sec_start_samples"]) / 2` for any single- or
    multi-sequence table. Previously saved `sec_center_samples` tables cannot be migrated just by renaming the index to
    `sec_id`; regenerate them or reconstruct bounds from the original sampling rate and sequence offsets.
  - **Callers of `naive_sec_paras_to_regions` and `robust_step_para_to_sec`:** remove the `sampling_rate_hz` keyword
    argument from `naive_sec_paras_to_regions` and pass per-second tables containing `sec_start_samples` and
    `sec_end_samples` plus finite (or `NaN`, non-infinite) float parameter columns grouped per sequence.
    `robust_step_para_to_sec` now takes `(ics, step_para, sec_start_ends, ...)` in matching coordinates (typically
    integer sample indices and `sec_grid[["sec_start_samples", "sec_end_samples"]].to_numpy()`) instead of
    `(ics_in_sec, step_para, sec_centers, ...)`, eliminating floating-point boundary mismatches at fractional sampling
    rates.
  (https://github.com/mobilise-d/mobgap/issues/306, https://github.com/mobilise-d/mobgap/pull/310)
- **Mobilise-D pipeline result indexes now include gait sequence groups.** `gs_list_` uses
  `(gs_group_id, gs_id)`. `raw_ic_list_`, `raw_turn_list_`, `raw_per_stride_parameters_` and the corresponding
  `gs_iterator_.results_` tables gain a leading `gs_group_id`. `raw_per_sec_parameters_` also keeps `r_gs_id`
  before `sec_id`. The iterator's raw results now include group, sequence and refined sequence
  entries. Use `iteration_context.get("parent_regions", ())` to identify their ancestors.
  For standard detector outputs, use `table.droplevel("gs_group_id")` to remove the group level.
  For `raw_per_sec_parameters_`, `table.droplevel(["gs_group_id", "r_gs_id"])` leaves `(gs_id, sec_id)`.
  To obtain sample coordinates, follow **Second centers and persisted results** above.
  For a custom detector's original index, access `pipeline.gait_sequence_detection_.gs_list_` with
  intermediate retention enabled.
  In `per_stride_parameters_`, `original_gs_id` is now a `(gs_group_id, gs_id)` tuple. Look up a stride's
  sequence with `pipeline.gs_list_.loc[stride.original_gs_id]` or use `stride.original_gs_id[1]` to recover
  the detector ID. The assembled `(wb_id, s_id)` index is unchanged.
  (https://github.com/mobilise-d/mobgap/pull/312)

- Detectors and pipelines no longer expose `perf_`. `Evaluation` and `EvaluationCV` retain it.
  Use tpcp’s native timing tools to measure performance. `tpcp.misc.measure_time` times a block of code,
  and `tpcp.time_action_methods` records individual action calls.
  The gait sequence, initial contact and wear-time scorers report `runtime_s` for the entire
  `pipeline.safe_run(datapoint)` call, including data preparation and enabled safety checks.
  See [Timing a Mobilise-D pipeline](https://mobgap.readthedocs.io/en/latest/auto_examples/pipeline/_07_timing_mobilised_pipeline.html).
  (https://github.com/mobilise-d/mobgap/pull/299)

- Replace `MobilisedAggregator` with `DmoAggregator`. The Mobilise-D pipelines return three column levels
  (`duration_bin`, `measure`, `aggregation`) and report the configured summaries for every duration bin.
  Choose `primary_outcomes` (default) or `sensor_based_outcomes` from `DmoAggregator.PredefinedParameters`.
  Both assume a single recording. For separate recordings or days, specify the grouping columns and supply
  the processed groups, e.g. `DmoAggregator(groupby="day").aggregate(bouts, expected_groups=days)`.
  Walking time is in seconds. Use
  `df.pipe(select_dmo_outcomes, "mobilised_clinical_validation_study").pipe(to_legacy_mobilised_format)`
  for the complete original outcome set with short names and walking time in minutes.
  Use `df.pipe(flatten_multiindex)` for flat descriptive labels with explicit statistic names.
  An empty recording returns one row with zero counts and totals and missing gait-quality summaries.
  (https://github.com/mobilise-d/mobgap/pull/301)

### Added

- Compare TVS free-living stride length, cadence-derived stride duration and walking speed across MobGap releases
  in the full-pipeline validation gallery. (https://github.com/mobilise-d/mobgap/pull/311)

- Use `groupby` in `mobgap.utils.df_operations.apply_aggregations` to calculate summaries and custom operations
  for each group of rows defined by columns or index levels. Pass `expected_groups` to retain empty groups.
  Warnings and exceptions from callbacks identify the operation and group. Custom aggregators can use
  `normalize_expected_groups` and `reindex_expected_groups` to retain groups without observations.
  Use `iter_bins` for overlapping intervals,
  `select` for column selection and `flatten_multiindex` to combine named levels.
  (https://github.com/mobilise-d/mobgap/pull/301)

- Use `DmoAggregator` to summarize primary or sensor-based outcomes for a single recording or multiple days.
  Use `select_dmo_outcomes` in `mobgap.clinical_dmos` to select the 26 outcomes from the Mobilise-D
  Clinical Validation Study reference table.
  Convert the complete original selection to short column names and walking time in minutes with
  `to_legacy_mobilised_format`.
  (https://github.com/mobilise-d/mobgap/pull/301)

- Add `mobgap.secondary_outcomes` to calculate signal-based measures for individual walking bouts and turns.
  Combine the calculators with your own post-processing and use `DmoAggregator` to summarize bout measures
  by recording and bout duration. `SampleEntropy` treats durations within 1e-9 seconds of its exclusive
  minimum as equal. `HarmonicRatioPeakTrough` includes frequencies within 1e-9 Hz of each window edge.
  (https://github.com/mobilise-d/mobgap/pull/277, https://github.com/mobilise-d/mobgap/pull/318)

- Nest `GsIterator.iterate_subregions()` and `subregion()` at multiple levels. DataFrame aggregation
  keeps each ancestor ID and adds all parent offsets to recording-relative sample positions.
  (https://github.com/mobilise-d/mobgap/pull/312)

- Add `RegionIterator` and `aggregate_series` to collect per-region results in tables that preserve region IDs.
  (https://github.com/mobilise-d/mobgap/pull/277)

- With reorientation enabled, `gs_list_` records the group's `orientation` and `correction_applied` for each sequence.
  (https://github.com/mobilise-d/mobgap/pull/277)
  (https://github.com/mobilise-d/mobgap/pull/312)

- `DmoAggregator` reports additional summaries for bouts up to 10 seconds
  and bouts longer than 30 and up to 60 seconds. Together with the existing 10–30 and over-60-second groups,
  these exploratory groups cover each bout once. (https://github.com/mobilise-d/mobgap/pull/298)

- With turn detection enabled, the Mobilise-D pipelines report fully contained turns (`n_turns`), turns with
  positive overlap (`n_overlapping_turns`), and the percentage of each walking bout spent turning
  (`turning_percentage`). The aggregator sums both counts and reports the percentage of total walking time
  spent turning across all eligible bouts (`("wb_all", "turning_percentage", "weighted_mean")`).
  (https://github.com/mobilise-d/mobgap/issues/275, https://github.com/mobilise-d/mobgap/pull/296)

- Add `participant_metadata_override` to `GenericMobilisedDataset` for an alternate `infoForAlgo.mat` path or
  normalized metadata shared across all rows. Pass `test_level_names=None` (now the default) to infer index level
  names from the first file's recording hierarchy.

- Use `iter_preprocessed_gs_groups()` to reuse the pipeline's body-frame signals, including any reorientation.
  The pipeline groups gait sequences separated by at most `gs_group_max_gap_s` (default 10 seconds) and
  applies any reorientation once per group. `gs_group_list_` includes the intervening samples. Initial contact
  detection and gait parameter estimation keep the original sequence boundaries.
  Pass `intersections` to extract bouts or turns that fit within one group.
  Retention is enabled by default. To save memory, set `retain_intermediate_results=False` to release the
  dataset reference and intermediate results after the run while keeping the output tables.
  (https://github.com/mobilise-d/mobgap/pull/268, https://github.com/mobilise-d/mobgap/pull/277)
  (https://github.com/mobilise-d/mobgap/pull/312)

- Add an example and TVS evaluation for a potential acceleration-only full pipeline. This configuration remains
  experimental and has not been properly validated; the TVS evaluation uses full IMU recordings.
  (https://github.com/mobilise-d/mobgap/pull/256)
- Add `mobgap.utils.rotations.flip_dataset` to apply one 90-degree-step rotation to all samples of a single-sensor
  dataset in the sensor or body frame. (https://github.com/mobilise-d/mobgap/issues/214)
- Add `GsdIluzAdaptiveGravity` for gait sequence detection when lower-back sensor mounting may be misoriented. It
  estimates the vertical acceleration from accelerometer and gyroscope data and supports sign-independent PA peak
  counting with `pa_peak_aggregation="max"`. Use it in place of `GsdIluz` when enabling automatic
  reorientation in the healthy pipeline. With `ReorientationMethodDM`, sensor `z` must align with PA.
  (https://github.com/mobilise-d/mobgap/issues/238, https://github.com/mobilise-d/mobgap/pull/251)
  (https://github.com/mobilise-d/mobgap/pull/312)
- Add wear-time detection (`mobgap.weartime`) as a new algorithm category, including `BaseWeartimeDetector` (with
  `requires_body_frame` coordinate-frame enforcement), `AssumeAlwaysWornWearTimeDetector` for recordings with known
  continuous wear, the signal-based `WtdMegaritisSignal` detector, machine-learning detectors, trainers, and Optuna
  hyperparameter search (`WearTimeOptunaSearch`) for XGBoost (`mobgap.weartime.xgboost`: `WtdMegaritisXGBoost`,
  `WtdMegaritisXGBoostTrainer`) and CNN / CNN-LSTM (`mobgap.weartime.cnn`: `WtdMegaritisCNN`,
  `WtdMegaritisCNNTrainer`) with packaged pretrained SUSTAIN models, `WtdEmulationPipeline`,
  `SustainWearTimeDataset`, wear-time scoring and evaluation helpers (`wtd_score`), and orientation-dependency
  validation across simulated lower-back mounting flips.
  Compared to the Megaritis et al. (2026) publication that the algorithms originate from, MobGap includes two
  orientation-independent adaptations: `WtdMegaritisXGBoost` defaults to a 74-feature SO(3) orientation-invariant
  model (`PredefinedParameters.sustain_weartime` / `empty_xgboost`, `requires_body_frame=False`, alongside the
  publication's 79-feature body-frame variant under `sustain_weartime_oriented` / `empty_oriented` and
  `is_orientation_invariant` / `orientation_dependent_features` inspection), and `WtdMegaritisSignal` uses a single
  shared gyroscope spectral-centroid threshold (`gyr_centroid_thresh_hz`) so it is invariant across flat lower-back
  mounting flips.
  Optional dependencies are split into the `weartime` (XGBoost, Optuna, AX6 reader) and `weartime-nn` (TensorFlow,
  Keras; Python 3.11–3.12) extras.
  (https://github.com/mobilise-d/mobgap/pull/253, https://github.com/mobilise-d/mobgap/pull/259,
  https://github.com/mobilise-d/mobgap/pull/273, https://github.com/mobilise-d/mobgap/pull/284,
  https://github.com/mobilise-d/mobgap/pull/305)
- Direct loading and splitting of raw AX6 files using our custom loader library
  (https://github.com/mobilise-d/cwa_reader_rs). Load AX6 files fully or by interval (for example, per day or test
  segment) without processing the full file. This is orders of magnitude faster than converting and resampling files
  with the previous Mobilise-D tools and runs directly inside mobgap without external conversion steps.
  (https://github.com/mobilise-d/mobgap/pull/253)

### Changed

- Fix failing docstring examples across `src/mobgap` (including `categorize_intervals`,
  `categorize_intervals_per_sample`, `get_matching_intervals`, `extract_tp_matches`, `find_zero_crossings`,
  `categorize_ic_list`, `get_matching_ics`, `start_end_array_to_bool_array`, `groupfind`, `MadgwickAHRS`,
  `GsIterator.with_subregion`, `GsIterator.subregion`, `ReorientationMethodDM`, `SlZijlstra.PredefinedParameters`,
  and `EvaluationCV.run`), document `sec_centers` of `robust_step_para_to_sec` in seconds, and run doctests during
  CI test jobs (`poe test`, `poe test_ci`, `poe test_ci_no_coverage`, and `poe doctest`).
  (https://github.com/mobilise-d/mobgap/pull/308)

- **Breaking for custom walking-bout assemblers:** The Mobilise-D pipelines always pass `raw_turn_list` to
  `assemble`, including `None` when turn detection is disabled. Add the keyword-only argument
  `raw_turn_list=None` to overrides and forward it to `super().assemble` to include turn measures in
  `wb_meta_parameters_`. (https://github.com/mobilise-d/mobgap/pull/296)

- Require `tpcp>=3.9.0`, switch inference-only nested algorithm/pipeline calls to `BaseTpcpObject.reset()` (keeping
  `.clone()` where parameters are modified), disable `tpcp` runtime safety checks in Sphinx-Gallery builds,
  revalidation scripts, and large-scale workflow examples, and document recommended `runtime_safety_checks` usage in
  the Evaluation Guide and Q&A. (https://github.com/mobilise-d/mobgap/pull/290, https://github.com/mobilise-d/mobgap/pull/299)
- **Breaking:** `BaseAggregator.aggregate` and `DmoAggregator.aggregate` now define a keyword-only
  `expected_groups` parameter (a `pandas.Index` for a single `groupby` column or `pandas.MultiIndex` for multiple
  `groupby` columns, with level names matching `groupby` in order) and require it whenever `groupby` is set
  (`groupby=None` continues to work with `expected_groups=None`).
  Processed groups with zero detected walking bouts (including when `wb_dmos` has zero rows) now remain present in
  `aggregated_data_` with `0` for count and sum columns and `NaN`/`<NA>` for gait-quality metrics. Existing callers
  using `groupby` must pass `expected_groups`
  containing all processed, eligible groups (for example, `daily_weartime.index` or
  `pd.MultiIndex.from_frame(metadata[groupby])`); to reproduce the previous observed-groups-only behavior, pass
  `expected_groups=wb_dmos.index.droplevel(unique_wb_id_column)` (or `wb_dmos.reset_index().set_index(groupby).index`).
- Remove the `intervaltree` runtime dependency by replacing its remaining interval overlap and intersection
  operations in `categorize_intervals_per_sample`, `categorize_intervals`, `GsdIonescu`, and
  `GsdAdaptiveIonescu` (`find_intersections`) with vectorized NumPy implementations. These interval helpers now
  require integer `start`/`end` sample indices and raise `TypeError` for non-integer bounds.
  (https://github.com/mobilise-d/mobgap/pull/286)

- Consolidate interval utilities in `mobgap.utils.intervals`.
  Existing imports continue to work. (https://github.com/mobilise-d/mobgap/pull/277)

- Reduce repeated work and temporary allocations in EPFL filtering, Ionescu and ILUZ gait detection,
  walking-bout raw-contact counting, Madgwick orientation estimation, and DMO threshold checks.
  Threshold checks retain the existing path for empty inputs and alternative numeric dtypes.
  (https://github.com/mobilise-d/mobgap/pull/273)
- **Breaking:** The default Hampel smoothing in `CadFromIc`, `CadFromIcDetector`, and `SlZijlstra` now preserves
  deviations of up to 0.075 s in step time and 0.05 m in step length (0.10 m in reported stride length), respectively.
  Positive deviation floors include an absolute tolerance of 1e-9 in the input units.
  This can change cadence and stride-length results. To reproduce the previous behavior, pass
  `step_time_smoothing=HampelFilter(2, 3.0)` or `step_length_smoothing=HampelFilter(2, 3.0)` to the corresponding
  algorithm. Direct uses of `HampelFilter` retain the old default. (https://github.com/mobilise-d/mobgap/issues/101, https://github.com/mobilise-d/mobgap/pull/318)
- **Breaking:** mobgap now requires Python 3.11 or newer. Users on Python 3.9 or 3.10 must upgrade Python before
  installing this release.
- **Breaking:** mobgap now requires pandas 3.0 or newer. Users with pandas 2.x pinned must upgrade pandas before
  installing this release.
- Remove the `pingouin` and `statsmodels` runtime dependencies by replacing `mobgap.pipeline.evaluation.icc`,
  `mobgap.utils.tables.pairwise_tests` (`StatsFunctions.pairwise_tests`), and Benjamini-Hochberg FDR correction in the
  TVS comparison scripts with direct NumPy and SciPy implementations. Replacing the DataFrame-based ANOVA path in
  `icc` with closed-form NumPy mean squares also speeds up ICC calculation and revalidation runs.
  (https://github.com/mobilise-d/mobgap/pull/288)
- **Breaking:** `mobgap.pipeline.evaluation.icc` now uses McGraw & Wong ICC type labels directly (`ICC(1,1)`,
  `ICC(A,1)`, `ICC(C,1)`, `ICC(1,k)`, `ICC(A,k)`, and `ICC(C,k)` instead of `icc1`, `icc2`, `icc3`, `icc1k`, `icc2k`,
  and `icc3k`; the default is now `ICC(A,1)`, representing the same ICC(2,1) calculation as the previous `icc2`
  default). Numerical outputs match the previous `pingouin.intraclass_corr` implementation (including 2-decimal
  `CI95` rounding) within floating-point precision, while invalid `nan_policy` values and inputs with fewer than 5
  non-missing values now raise `ValueError` instead of `AssertionError`.
  (https://github.com/mobilise-d/mobgap/pull/288)
- Upgrade the documentation stack (Sphinx 9, `sphinx-gallery` 0.22, `pydata-sphinx-theme` 0.25, `myst-parser` 5),
  update `intersphinx` cross-link mappings, fix Sphinx/NumPyDoc build warnings, add HTTP download timeouts for
  validation-result downloads, and streamline Read the Docs builds (native `uv` install, single-threaded BLAS/OpenMP,
  and disabling `memory-profiler`-based `show_memory` forks) to eliminate Read the Docs build timeouts.
  (https://github.com/mobilise-d/mobgap/pull/288)
- Algorithms now specify and validate only the sensor channels they need. Algorithms that do not use gyroscope or
  accelerometer data can now run when those channels are absent, including on acceleration-only data. Sensor and body
  frame conversion, data rotation utilities (`flip_dataset`, `rotate_dataset_series`, `transform_to_global_frame`),
  and `ReorientationMethodDM` also support partial IMU inputs (requiring complete 3-axis sets for each present sensor
  in rotation utilities). (https://github.com/mobilise-d/mobgap/issues/172,
  https://github.com/mobilise-d/mobgap/issues/46, https://github.com/mobilise-d/mobgap/pull/304)
- Warnings and exceptions during tpcp validation and optimization can now include structured fold, parameter
  and datapoint context. Bounded hybrid caches now evict before loading a replacement by default.
  A failed load does not restore the old entry.
  Direct tpcp users should also consult its [3.0 migration notes](https://github.com/mad-lab-fau/tpcp/releases/tag/v3.0.0).
- **Breaking:** `MisorientedDataset` now follows tpcp's dataset-wrapper convention: pass the source dataset as
  `wrapped_dataset` instead of `base_dataset`, and access it through the `wrapped_dataset` attribute.
- Warnings and exceptions raised inside mobgap's iterative processing now identify the active pipeline, gait sequence,
  walking bout, refined region, orientation, transformer, rule, aggregation, transformation callback, revalidation
  task, or input file as applicable.

### Fixed

- Include zero-bout groups in walking-bout counts and totals. Grouped sums stay missing when there are
  bouts but every measurement is missing. Duration-only tables support counts and walking time.
  (https://github.com/mobilise-d/mobgap/pull/301)

- Clear the previous aggregator and its results when rerunning a pipeline with aggregation disabled.
  (https://github.com/mobilise-d/mobgap/pull/277)

- Fix `Resample` to return an independent, unchanged copy when the input and target sampling rates are equal,
  as documented. Previously, a missing early return still ran FFT resampling, introducing floating-point roundoff,
  converting integer data to floats, rebuilding the index, and spreading NaNs across the signal. Equal-rate calls
  now preserve the original values, dtype, and index, including when `attempt_index_resample=False`.
  To reproduce the previous FFT round trip, call `scipy.signal.resample` directly.
  (https://github.com/mobilise-d/mobgap/pull/273)
- Construct sliding-window views at their requested hop to avoid an oversized intermediate view on 32-bit NumPy,
  preserving values and read-only view behavior. (https://github.com/mobilise-d/mobgap/pull/268)
- Release the previous AX6 in-memory cache entry before loading a replacement, reducing peak memory for sequential
  day processing while retaining repeated-window and disk-cache reuse. This uses tpcp 3.2's default early eviction;
  no local cache workaround is needed. (https://github.com/mobilise-d/mobgap/pull/268)

- Wear-time waking-hours totals now count only intervals within the configured window, including for short recordings
  without timestamps. The fallback to total wear-time has been removed; sample zero is assumed to be midnight.

- Per-second gait parameter mapping to regions now uses exact floating-point sample boundaries
  (`sec_start_samples`, `sec_end_samples`), fixing boundary shifts, value/NaN leakage, and out-of-bounds
  `ValueError` crashes at odd and fractional sampling rates (such as 12.5, 25, 51.2, and 75 Hz).
  Nominal second boundaries at 100 Hz (and other even-integer rates) are unchanged, and existing 100 Hz regression
  snapshots retain identical metric values.
  (https://github.com/mobilise-d/mobgap/issues/306, https://github.com/mobilise-d/mobgap/pull/264,
  https://github.com/mobilise-d/mobgap/pull/310)
- Missing per-second cadence or stride-length values no longer erase estimates for later, nonoverlapping strides.
  Strides that overlap a missing interval remain NaN. (https://github.com/mobilise-d/mobgap/issues/203,
  https://github.com/mobilise-d/mobgap/pull/261)
- `MisorientedDataset` now preserves the wrapped dataset's grouping and appends its orientation column instead of
  resetting iteration to every source-index row. Callers that intentionally need the previous row-level grouping can
  pass all source-index columns plus the orientation column explicitly via `groupby_cols`.

## [1.2.0] - 2026-04-01

### Added

- A new LR classification algorithm called `LrcMansour` based on the sign of the `acc_ml` signal.
  It outperforms the other algorithms for the isolated free-living evaluation on the TVS dataset. 
  Mixed results for Lab.
  While the LR results are better in isolation, the impact on the main outcomes (stride length, ...) in a full pipeline
  run are non-relevant.
  (https://github.com/mobilise-d/mobgap/pull/230) Thanks you @alkvi
- All algorithms now have a small note explaining which data axis they need.

## [1.1.0] - 2026-02-21

### Changed

- Added compatibility support for Python 3.14 and pandas 3.0.

### Fixed

- Fixed an edge case in `refine_gs` where gait sequences with zero detected initial contacts could raise an error.
  (https://github.com/mobilise-d/mobgap/issues/227)
- Updated the Mobilise-D pipeline per-GS loop to skip GSs with fewer than two initial contacts, avoiding crashes while
  still producing consistent empty outputs when no valid GSs remain.
  (https://github.com/mobilise-d/mobgap/issues/227)

### Added

- Added proxy values for all intermediary pipeline outputs the to `MobilisedPipelineUniversal` class.
  This allows for easier access to the intermediary results of underlying pipeline.

## [1.0.0] - 2025-07-11

This marks the official first stable release of the `mobgap` package.
This means that all core algorithms are stable and have been validated against the old Matlab implementations.
To learn more about this release, check out our short blogpost on the release:
https://mobgap.readthedocs.io/en/latest/blog/20250708_1_0.html

### Changed

- When loading reference data using the Mobilise-D Matlab format, the handling of duplicated ICs and LR labels has been
  updated.
  Namely, we moved the processing of duplicated ICs to a WB level. This means duplicated ICs across WB are not removed
  or deduplicated anymore.
  Further, we actually drop duplicated ICs also from the IC array.
  We decided that this is the best behavior given how this data is usually used.
  The reason for that is, that they are cases where, due to the way the INDIP processes the data, WBs exist where one
  WB ends with the same IC the next WB starts, basically creating WBs without break between them.
  While we generally consider this a bug in the INDIP processing, it is something that is out of scope to fix in 
  existing data.
  Hence, we are excepting this as a plausible case and don't fix it.
- Fixed multiple edgecases where unexpected errors were thrown when data sequences were too short or empty.
  Algorithms now correctly return empty results instead of throwing an error.
- Introduced a calculation of raw number of initial contacts per WB into the WBA. This parameter is now calculated by
  default in all pipelines and also aggregated by the MobiliseDAggregator.
- The aggregated parameters of MobiliseDAggregator are renamed based on new Mobilise-D internal consensus:
  - `walkdur_all_sum` is now provided in minutes instead of hours. The alternative name is changed to 
    `total_walking_duration_min`
  - `*_max` are all renamed to `*_p90` to reflect that they are the 90th percentile of the values and not really the 
    maximum.
  - `steps_all_sum` is renamed to `wbsteps_all_sum` to reflect that it is not the sum of all steps, but only considers
    initial contacts within valid WBs. The new preferred alternative name is renamed to 
    `wb_all__n_raw_initial_contacts__sum` to signal even further that we are counting raw ICs and not really steps.
  

## [0.11.0] - 2025-06-16

This is the last release before 1.0.
Most things are stable now and the algorithms published in this release have been validated against there old 
implementations.
Results of this validation can be in the docs under the new "Revalidation" section.
Raw results for the revalidation can be found in the companion 
[revalidation repository](https://github.com/mobilise-d/mobgap_validation).

Beyond that this release contains the last expected set of changes to the main pipelines.
With the 1.0 release, we will expect the outputs of the main pipelines to be stable (unless actual bugs are found).
Potential improvements to algorithms will always require manual opt-in.

### SCIENTIFIC CHANGES

- The default ICC calculation was changed from ICC1,1 to ICC2,1
  (https://github.com/mobilise-d/mobgap/pull/176)
- The GsdIluz algorithm was reworked. This fixes some discrepancies with the original implementation and should improve
  the results in many cases.
  We now also provide a version of the original peak detection algorithm that was used in the matlab implementation.
  This can be used by setting `GsdIluz(**GsdIluz.PredefinedParameters.original).
  (https://github.com/mobilise-d/mobgap/pull/182, https://github.com/mobilise-d/mobgap/pull/187)
- The models behind the Left-Right detection algorithm by Ullrich et al. have been retrained and made reproducible.
  This results in some changes in the results (mostly improvements) and some changes in the output, even for the old
  models, as parts of the pre-processing was adapted to better reflect the original implementation.
  (https://github.com/mobilise-d/mobgap/pull/186)

### Added
- We added first scripts for the revalidation.
  This includes a script to extract the old results and put them into files the new evaluation pipeline can read.
  Further, we have a first sceleton for what the gsd-revalidation could look like.
  (https://github.com/mobilise-d/mobgap/pull/182)
- All pipelines now pass much more metadata to the algorithms action methods.
  This should make it easier to implement algorithms that need more context.
  At the moment this is only used in the `DummyAlgorithm` to load existing results based on the participant and test.
  For this to work across all algorithms, we had to change some logic in the `LrcUllrich` algorithm to selectively 
  parse the kwargs that it needs.
  (https://github.com/mobilise-d/mobgap/pull/182)
- When using Custom Aggregations, it is now easier to pass arguments to the underlying aggregation functions.
  This is a breaking change, as we require you to now pass the desired name of the output column as part of the 
  `column_name`. 
  `CustomOperation(... func=A.icc, column_name="my_column")` -> `CustomOperation(... func=A.icc, column_name=("icc", "my_column"))`
  This removes the requirement that `func` needs to be a proper function object with a `__name__` attribute.
  Hence, you can now use lambdas and partials without issue.
  (https://github.com/mobilise-d/mobgap/pull/176)
- It is now possible to split custom aggregations into multiple columns.
  For example, `A.icc` returned two values, the ICC and the confidence intervals.
  Before, both values where put into the same column.
  Now you can specify two column names in Custom Aggregation to split the values.
  `CustomOperation(... func=A.icc, column_name=[("icc", "my_column"), ("icc_ci", "my_ci_column")])`
  (https://github.com/mobilise-d/mobgap/pull/176)
- Confidence intervals where added as a aggregation function.
  (https://github.com/mobilise-d/mobgap/pull/176)
- Helper for styling and formatting tables. They are primarily used within the revalidation docs.
  But feel free to copy them for your own use.
  (https://github.com/mobilise-d/mobgap/pull/192 , https://github.com/mobilise-d/mobgap/pull/199)
- Plotting helper for validation plots (https://github.com/mobilise-d/mobgap/pull/204)
- The MSDataset now has a dedicated dataset class that can be used to work with it. The dataset will be published on 
  Zenodo in the future. (https://github.com/mobilise-d/mobgap/pull/186)

### Fixed

- Obscure bug when loading the TVS dataset causing a `IntCastingNaNError`, when the `participant_information.xlsx` file
  was opened and resaved using Microsoft Excel. For more infos see (https://github.com/mobilise-d/mobgap/issues/197)
- When calculating the total wear time during waking hours, waking hours were not considered correctly and were affected
  by the daylight saving state at the time the script was run! This is now fixed, by not using actual dates for the
  comparison, but just seconds from midnight.
- `apply_transformation` now returns a normal index instead of MultiIndex, when all expected output col names are 
  strings (https://github.com/mobilise-d/mobgap/pull/199)

### Removed

- In anticipation of the tpcp>2.0 update, we removed the `score` methods from all pipelines.
  You now need to provide the scorer directly to the MetaPipelines/Optimizers.
  (https://github.com/mobilise-d/mobgap/pull/182)


## [0.10.0] - 2024-10-22

### Added
- Added a simple way to add performance (as in "time algo needs to run") tracking to algorithms
- Performance values are now reported by the GSD algorithms and the full pipelines via the `perf_` attribute.
- The TVS datasets now have two new columns `{test/recording}_name` and `{test/recording}_name_pretty` that have easier
  to read names for the tests and recordings.

### Changed
- Swapped out the peak detection per window in GSD Iluz to a custom vectorized one that can be jit compiled.
  This provides a 2-3x speedup for large inputs.
- Critical path in GSD-Ionesco is now jit compiled.

### For Developers

- We now support adding a `.env` file to the root of the project to set environment variables and have them loaded
  automatically when running the tests or examples for the TVS dataset.
  When test depend on env vars, use the `mobgap.misc.get_env_var` function to access them.

## [0.9.0] - 2024-10-21

### Changed
- The `calculate_matched_gsd_performance_metrics` function now always return the error metrics that depend on TN 
  samples, not just when TN samples exist.
  This way the output structure is consistent, and we can avoid bugs in scorer functions, where some datapoints might
  unexpectedly return a different set of error metrics.
- The official script to aggregate DMOs, now correctly converts stride length values to cm and variance values to cm^2.
  Note, that the internal function within mobgap, does not do this conversion automatically, as we use different units
  in mobgap internally. If you need to match the official script, you have to do this conversion manually.
  see `examples/aggregation/_99_cvs_agg_pipeline_no_exc.py`.

### Fixed
- The zero division hint for error functions did not properly replace the value with NaN, when the result of the 
  operation was -inf instead of inf.


## [0.8.0] - 2024-09-13 

### Scientific Changes

- **BREAKING**: Using "high precision" standard value of gravity everywhere (9.80665 m/s^2). 
  Before we were using 9.81 m/s^2 during the loading of MobiliseD matlab files and when calculating the stride length 
  validity threshold.
  This should have a small impact on the results of most algorithms, hence, we marked it as a breaking change.

### Added

- The `apply_aggregations` and `apply_transformation` functions now have an option (on by default) to ignore 
  transformations that expect columns that don't exist.
  This should allow the use of the default aggregations and transformations in more situations.

### Changed

- The matlab loader now accepts infoForAlgo files that are missing some of the optional fields.


## [0.7.0] - 2024-09-13

### Scientific Changes

- **CRITICAL**: The default thresholds for both variants of the GSDIonescu algorithms were not correctly adapted to the
  input data being in m/s2 instead of g.
  With the old threshold far to many gait sequences were detected.
  This fix should have a substantial positive impact on the performance of the Impaired pipeline.

### Fixed
- `as_samples` now correctly preserves the index of a dataframe.

## [0.6.0] - 2024-07-26

### Added

- Evaluation Examples for CAD and Stride Length (https://github.com/mobilise-d/mobgap/pull/174)

### Changed

- The reference data parser now allows missing information. In case either no turns, no ICs or no strides are available,
  the respective attribute of the reference data is set to None. Before this threw an error.

## [0.5.1] - 2024-07-24

- Correctly specified minimal pandas version as >=2.2.0

## [0.5.0] - 2024-07-16

### Changed

- **IMPORTANT**:All algorithms now require the input to be in the body frame.
  This ensures that the correct axis is used in all cases.
  (https://github.com/mobilise-d/mobgap/pull/170, https://github.com/mobilise-d/mobgap/pull/171)
- The Coordinate Sytem guide was reworked to cover all different coordinate systems and hopefully prevent common 
   mistakes.
  (https://github.com/mobilise-d/mobgap/pull/170)
- `BaseMobilisedPipeline` is renamed to `GenericMobilisedPipeline`. `BaseMobilisedPipeline` is now the "actual" 
  baseclass for Mobilise-D pipelines, without any implementation.
- `MobilisedMetaPipeline` has been renamed to `MobilisedPipelineUniversal`.
  This should make the naming more consistent (compare `MobilisedPipelineHealthy`, `MobilisedPipelineImpaired`).
- `MobilisedPipelineUniversal` now has proxy attributes for all the primary results expected in `BaseMobilisedPipeline` and
  can be used as a drop-in replacement for `GenericMobilisedPipeline`.
- Gaitmap has been removed as a dependency.
  All used functions are now vendored.
  This should reduce the number of dependency mobgap pulls in.
  (https://github.com/mobilise-d/mobgap/pull/166)
- Significant performance improvements for GsdAdaptiveIonescu.
  (https://github.com/mobilise-d/mobgap/pull/167). Thanks @tbonewmy !

### Fixed

- **IMPORTANT**: The TD Elgohary algorithm was using the wrong axis for the calculation of the angle.
  This was fixed and the results should now be correct.
  (https://github.com/mobilise-d/mobgap/pull/170)
- The turning and stride length algorithm both had an option to be used with prior orientation estimation.
  However, this did not work due to a coordinate system mismatch.
  The Madgwick algorithm has been modified to allow returning data in the correct coordinate system.
  (https://github.com/mobilise-d/mobgap/pull/170)
- In case no index-col-names are passed to the `DatasetFromData` class and the data index is just a string and not a 
  tuple, a generic column (`level_0`) is correctly created. (https://github.com/mobilise-d/mobgap/issues/164)
- The coordinate system was not documented correctly. y and z axis were flipped in the description.

### Added

- The Madgwick algorithm is now available in the `mobgap` package.
  The implementation is copied from gaitmap.
  Note, that its implementation differs slightly from the original Madgwick implementation and it supports the concept
  of body frame data, that only exists in mobgap.
  (https://github.com/mobilise-d/mobgap/pull/166, https://github.com/mobilise-d/mobgap/pull/170)
- A bunch new helper tools to perform coordinate transforms.
  (https://github.com/mobilise-d/mobgap/pull/170)
- Added various array and rotation helpers that were originally imported from gaitmap.
  (https://github.com/mobilise-d/mobgap/pull/166)
- Added explicit evaluation challenges for the Gait Sequence Detection algorithms.
  (https://github.com/mobilise-d/mobgap/pull/169)

## [0.4.0] - 2024-06-17

### Added

- Example on how to create custom datasets (https://github.com/mobilise-d/mobgap/pull/155, https://github.com/mobilise-d/mobgap/pull/145)
- Pipelines to run the P1 and P2 Mobilise-D pipelines (https://github.com/mobilise-d/mobgap/pull/145)
- A "naive" walking speed calculation method that just multiplies the cadence with the step length.
  (https://github.com/mobilise-d/mobgap/pull/148)
- The Zjilstra Stride/Step length algorithm (https://github.com/mobilise-d/mobgap/pull/142)
- A new GSD algorithm called ``GsdIonescu`` (https://github.com/mobilise-d/mobgap/pull/143)
- A new GSD algorithm called ``GsdAdaptiveIonescu`` (https://github.com/mobilise-d/mobgap/pull/53)
- The ElGohary Turing Detection algorithm (https://github.com/mobilise-d/mobgap/pull/131)
- The ``iter_gs`` method now has a new argument ``id_col_name`` to specify the column of the gs_list that should be 
  used to infer the id of the returned regions.
  Even without the argument, the method will try to infer the id column.
  This allows the use with other region lists besides gs/wb lists.
  (https://github.com/mobilise-d/mobgap/pull/135)
- The ``GsIterator`` now has a way to iterate sub-regions using ``iter_subregions``, the ``subregion`` context manager
  and the ``with_subregion`` method.
  This allows for nested iteration over regions and is the basis of our support for "refined GaitSequence".
  (https://github.com/mobilise-d/mobgap/pull/135)
- A ``refine_gs`` method that returns a new gait sequence that starts from the first IC and ends at the last IC.
  This can be used with the new subregion iteration to iterate over the subregions of a gait sequence.
  (https://github.com/mobilise-d/mobgap/pull/135)
- The MobiliseDAggregator can now take `None` as grouping parameter, which results in all WBs being aggregated together.
  (https://github.com/mobilise-d/mobgap/pull/141)
- The Multi-Df groupby now has a way to pass parameters to the underlying `.groupby` call.
  (https://github.com/mobilise-d/mobgap/pull/141)
- A method to generate a stride list from initial contacts (`strides_list_from_ic_lr_list`).
  (https://github.com/mobilise-d/mobgap/pull/141)
- A method to interpolate per-sec values to regions (usually strides) (`naive_sec_paras_to_regions`).
  (https://github.com/mobilise-d/mobgap/pull/141)
- All the loader functions for the matlab format now have the option to skip a test, if either data or reference data 
  is not available (https://github.com/mobilise-d/mobgap/pull/125)
- Matlab-loader dataclasses now have the option to use a pre-computed index instead of deriving the test list by 
  loading the Matlab file itself.
  This should help reducing the initial index creation time for large datasets.
  (https://github.com/mobilise-d/mobgap/pull/125)
- A loader for the Mobilise-D TVS dataset, which will be published end on June.
  (https://github.com/mobilise-d/mobgap/pull/125)
- General methods to calculate and aggregate error metrics for final WB-level parameters.
  (https://github.com/mobilise-d/mobgap/pull/126)


### Changed

- Renamed algorithm folders to easier to understand names(gsd -> gait_sequences, icd -> initial_contacts, lrc -> laterality)
  (https://github.com/mobilise-d/mobgap/pull/156)
- Many algorithms are now more robust to short data and correctly return empty results if the data is too short instead
  of erroring out.
  (https://github.com/mobilise-d/mobgap/pull/145)
- The Gait Sequence iterator does not allow for dynamic attribute access anymore.
  Only the use of the ``results_`` object is allowed.
  (https://github.com/mobilise-d/mobgap/pull/135)
- Aggregations for Typed iterators/Gait Sequence iterators only take a single argument now.
  This is a list of return type tuples that contain ALL results (before the agg funcs only got the values for one of 
  the result attributes) and the input, but also additional context information that can be extended by the iterator 
  object.
  (https://github.com/mobilise-d/mobgap/pull/135)
- Reference WB ids now start at 0 again instead of 1.
- Reference parameters like turns and initial contacts that exist per WB are now numbered per WB.
- The MobilseDAggregator now uses new more expressive names by default.
  (https://github.com/mobilise-d/mobgap/pull/141)
- The expected Cadence output now has a new column name `cadence_spm` instead of `cad_spm`.
  (https://github.com/mobilise-d/mobgap/pull/141)
- The result attribute for Cadence in all Cadence algorithms and the GSIteration is now called 
  `cadence_per_sec` instead of `cad_per_sec`.
  (https://github.com/mobilise-d/mobgap/pull/141)
- The Mobilise-D datasets `metadata` attribute is renamed to `recording_metadata` and is now a dictionary instead of a 
  named tuple.
  It also contains more information about the recording.
  (https://github.com/mobilise-d/mobgap/pull/141)
- All file/directory based versions of the Mobilise-D datasets now require a `measurement_condition` argument.
  (https://github.com/mobilise-d/mobgap/pull/141)
- All datasets now have a `participant_metadata` attribute that contains information about the participant.
  (https://github.com/mobilise-d/mobgap/pull/141)
- The Cadence method does now include "incomplete" seconds.
  This means the "partial" last second of a recording is now included in the output.
  This ensures that all strides are covered by the output.
  (https://github.com/mobilise-d/mobgap/pull/141)
- The MobiliseDAggregator does not round the output anymore and further does not convert stride length values to "cm"
  anymore.
  If this is desired, the user has to do this manually.
  (https://github.com/mobilise-d/mobgap/pull/145)

### Fixed

- The check that we assume a gs to start and end with an IC was not correctly performed for the end IC and a warning
  was raised incorrectly. This is now fixed.
  (https://github.com/mobilise-d/mobgap/pull/135)
- The ``GsIterator`` does not throw an error anymore, if the GS list was empty.
  (https://github.com/mobilise-d/mobgap/pull/135)
- The reference parameters for turns loaded from Matlab files now have the correct units.
- GSDIonescu was incorrectly handling the end sample of the GS. This could lead to GS that end outside the data.
  (https://github.com/mobilise-d/mobgap/pull/145)

### Removed

- When data is loaded, the error/warning that none of the sensors where available is removed 
  (https://github.com/mobilise-d/mobgap/pull/125)


## [0.3.0] - 2024-04-23

### Added

- All dataset class have a new property called `data_ss` referring to the single sensor that should be used in the
  algorithms.
  This was added to move all data related config (i.e. which sensor to use in a pipeline) to the dataset class, making
  it easier to implement dataset agnostic pipelines (https://github.com/mobilise-d/mobgap/pull/119)
- A evaluation pipeline for GSD (https://github.com/mobilise-d/mobgap/pull/124)
- ML based LR classification (https://github.com/mobilise-d/mobgap/pull/106)
- A evaluation/optimization pipeline for LRC (https://github.com/mobilise-d/mobgap/pull/106)

### Changed

- The loaded reference data now has stricter dtypes (https://github.com/mobilise-d/mobgap/pull/119)
- Renamed LRD (left-right-detection) to LRC (left-right-classification) (https://github.com/mobilise-d/mobgap/pull/106)
- For GSD and IC evaluation metrics it is now possible to configure what happens in case of 0-division 
  (https://github.com/mobilise-d/mobgap/pull/127)

### Fixed

- Loading the reference data from a trial without identified WBs will not raise an error anymore, but will correctly
  return an empty DataFrame (https://github.com/mobilise-d/mobgap/pull/119)
- We use operating system independent pandas dtypes everywhere (https://github.com/mobilise-d/mobgap/pull/118)
- Fixed issue with multi-groupby, that grouping by just a subset of the index cols resulted in cryptic error messages
  (https://github.com/mobilise-d/mobgap/pull/132)


### Development

- RTD previews are now build for PRs.

## [0.2.0] - 2024-03-22

### Added 

- Example Data fetching via Pooch (https://github.com/mobilise-d/mobgap/pull/113)

## [0.1.0] - 2024-03-22 

Initial Release
