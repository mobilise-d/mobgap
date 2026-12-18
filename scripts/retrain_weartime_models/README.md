# Wear-time revalidation and retraining

Use this guide to run wear-time revalidation on the SUSTAIN dataset or to retrain the packaged XGBoost (oriented and
orientation-invariant), CNN, and CNN-LSTM wear-time models.

Run these commands from the repository root with Python 3.11 or 3.12.
The `weartime` extra installs Optuna, XGBoost, and the AX6 reader.
The `weartime-nn` extra installs TensorFlow and Keras for the CNN models.

```bash
uv sync --extra weartime --extra weartime-nn
```

## Local setup

Create a repository-local `.env` file with paths for this machine:

| Variable | What to provide |
| --- | --- |
| `MOBGAP_SUSTAIN_WEARTIME_DATASET_PATH` | Local SUSTAIN wear-time dataset directory. |
| `MOBGAP_CACHE_DIR_PATH` | Writable disk cache, preferably shared across worktrees. |
| `MOBGAP_VALIDATION_DATA_PATH` | Local checkout of the companion evaluation-results repository, for revalidation. |
| `MOBGAP_N_JOBS` | Parallel trial count for retraining and CPU worker count for evaluation, appropriate for the available CPU and memory. |

The raw dataset is not included in this repository. When using a worktree, copy
the main checkout's `.env` and adjust its paths. For a code branch, use a matching
branch and worktree in the companion results repository.

Review the selected algorithms and resource settings in the scripts before
starting. Change configuration in the scripts; there are no command-line options.
Full runs can take a long time. CNN runs should use a machine with a GPU.
Set `CUDA_VISIBLE_DEVICES` in the launch environment to select GPUs, or use the
devices assigned by the scheduler. Set it before starting Python. Retraining
runs independent CNN trials across the visible GPUs, capped by the configured
worker count, and refits the selected model on the first GPU. Without visible
GPUs, CNN tuning uses the configured worker count on CPU. Parallel searches
use temporary Optuna storage under the cache directory and remove it afterward,
including on failure. Keep that directory on local disk.

## Revalidation

Generate results, then run their analysis (set `MOBGAP_VALIDATION_USE_LOCAL_DATA=1` to read newly generated local
results from `MOBGAP_VALIDATION_DATA_PATH` instead of fetching remote companion files):

```bash
uv run python revalidation/weartime/_02_wtd_result_generation_no_exc.py
MOBGAP_VALIDATION_USE_LOCAL_DATA=1 uv run python revalidation/weartime/_01_wtd_analysis.py
```

To run the orientation-dependency check across the eight simulated lower-back mounting flips on a four-day human sample:

```bash
uv run python revalidation/weartime/_04_wtd_misorientation_result_generation_no_exc.py
MOBGAP_VALIDATION_USE_LOCAL_DATA=1 uv run python revalidation/weartime/_03_wtd_misorientation_analysis.py
```

To run selected algorithms, temporarily comment out the other entries in the
generation script and align the analysis selection with the available outputs.
Restore those edits afterward. Reuse the existing hyperparameter-search presets.

The generation script writes results to the companion results checkout configured in `.env`.
Check `results_base_path` in the scripts for the exact destination. Keep the raw result
files together so the analysis script can find them. Review the analysis output before deciding
whether to retain and publish the companion results.

## Retraining production models

Review the algorithm selection and paths in `train.py`, then run:

```bash
uv run python scripts/retrain_weartime_models/train.py
```

The script writes trained models and their associated configuration and search
artifacts directly into the package's model directories:

| Algorithm | Destination |
| --- | --- |
| XGBoost (oriented and orientation-invariant) | `src/mobgap/weartime/xgboost/_models/` |
| CNN and CNN-LSTM | `src/mobgap/weartime/cnn/_models/` |

The script overwrites existing files with matching names. Back up any production
artifacts you need to retain before retraining. Keep the exported files and
filenames together; the packaged model loaders expect them. Retraining does not
produce revalidation results. Run revalidation separately when you need updated metrics.
