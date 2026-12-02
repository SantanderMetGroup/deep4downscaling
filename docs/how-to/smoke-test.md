# Run the smoke test

The smoke test checks that `deep4production` still runs, and still gives the same results,
after a change to the library. It runs the real console commands (`d4p-create`,
`d4p-inspect`, `d4p-train`, `d4p-downscale`) for every model on a few years of the
CORDEX-ML-Bench Alps data, draws some maps, and compares two runs artefact by artefact.

It lives outside the repository, in the sibling folder `d4p-smoke-test`:

| File | Purpose |
| --- | --- |
| `run_smoke.sh` | Runs the pipeline and stores everything under `outputs/<tag>/` |
| `run_stage.py` | Runs one `d4p-<stage>` command with fixed random seeds and deterministic PyTorch settings |
| `plot_maps.py` | Daily maps, time-mean maps and bias, and the loss curve of each run |
| `compare_runs.py` | Compares two output folders |
| `check_fixes.py` | Tier 3 checks of library fixes that have no baseline reference |
| `check_datasets.py` | `datasets` tier: checks of the Zarr stores of `d4p-create` on synthetic data |
| `check_training.py` | `training` tier: checks of the training fixes (exact resume, tracker folders, output paths, removed models) on synthetic data |
| `benchmark_zarr.py` | Read speed of the `data` array with zarr-python 2 and zarr-python 3 (not part of the normal checks) |
| `model_fingerprints.py`, `run_fingerprints.sh` | Forward pass of every model on fixed inputs, compared between two code versions |
| `recipes/data/` | Dataset recipes: training years 1961-1964 and test predictors for 1981 |
| `recipes/<model>/` | `train.yaml` and `inference.yaml` of each model, in a small configuration |
| `tier1_models.txt` | Tier 1: `deepesd_mse`, `deepesd_bg`, `deepesd_mse_maps` (DeepESD with MSE, Bernoulli-Gamma, and tracker maps) |
| `tier2_models.txt` | Tier 2: `abad_unet`, `song_unet_det_asym`, `cpmgem`, `resdiff` |
| `tier3_models.txt` | Tier 3: `deepesd_gaussian`, `deepesd_bg_std` (DeepESD with Gaussian NLL, and Bernoulli-Gamma on std-normalized `pr`) |

`__OUT__` and `__DATA__` in the recipes are replaced by the output folder and the data
folder when the test runs.

## 1. Run the reference

On a compute node, inside the environment where `deep4production` is installed, run the
test on the code *before* the change:

```bash
cd d4p-smoke-test
D4P_SMOKE_CODE=path/to/frozen/deep4production bash run_smoke.sh baseline
```

```bash
bash run_smoke.sh <tag> [cpu|gpu] [datasets|training|tier1|tier2|tier3|all]
```

| Argument | Default | Meaning |
| --- | --- | --- |
| `tag` | required | Name of the output folder (`outputs/<tag>/`) |
| device | `cpu` | `cpu` hides the GPUs and is the reference for exact comparisons; tier 2 models are meant to run with `gpu` |
| tiers | `tier1` | `tier1` (DeepESD models), `tier2` (the other models), `tier3` (runs and checks with no baseline reference), `datasets` (dataset checks on synthetic data), `training` (training checks on synthetic data) or `all` (the five) |

| Environment variable | Default | Meaning |
| --- | --- | --- |
| `D4P_SMOKE_CODE` | `../deep4production` | Checkout of `deep4production` to test (put on `PYTHONPATH`) |
| `D4P_SMOKE_PYTHON` | the project's conda environment | Python interpreter |
| `D4P_SMOKE_DATA` | path on the cluster | Folder with the CORDEX-ML-Bench Alps data |
| `D4P_SMOKE_KEEP_DATA` | `0` | `1` reuses the Zarr stores already in `outputs/<tag>/data` |

Dataset creation is the slowest part (about half an hour on a parallel file system); the
trainings take a few minutes. To add tier 2 to an existing output folder without rebuilding
the datasets:

```bash
D4P_SMOKE_KEEP_DATA=1 bash run_smoke.sh baseline gpu tier2
```

## 2. Run the new code

```bash
bash run_smoke.sh refactored            # D4P_SMOKE_CODE defaults to ../deep4production
```

Use the same device and tiers as the reference.

## 3. Compare

Run `compare_runs.py`:

```bash
python compare_runs.py outputs/baseline outputs/refactored [tolerance]
```

It compares the Zarr datasets in `data/`, the stage status (a stage that passed in the
reference must pass in the new run) and, for every run, the checkpoints, the tracker CSV
files and the NetCDF files of `outputs/predictions/` and `outputs/xai/`. It prints one line
per artefact with the maximum absolute difference and `PASS` or `FAIL`, and exits with
status 1 if any check fails. When every member of a reference prediction file is a copy of
its member 0, only member 0 is compared.

The tolerance (default 0) applies to the model artefacts only. The datasets are always
compared exactly (`[exact]` in the report), allowing only for the differences between the
previous store layout and the current one: the float64 statistics and coordinates of the
new stores are compared after casting them to the baseline's float32, and missing units
`"N/A"` match `"NaN"`. The full list is in the `README.md` of `d4p-smoke-test`.

Stores rebuilt by the current code hold float64 statistics, while a baseline built by older
code holds float32 ones. The normalization constants then differ in the 8th significant
digit, so the model artefacts are not bit-identical to that baseline. To isolate the effect
of a code change, run the new code on the baseline stores and compare with tolerance 0 (on
CPU; GPU runs usually need a small tolerance):

```bash
mkdir -p outputs/refactored && cp -r outputs/baseline/data outputs/refactored/
D4P_SMOKE_KEEP_DATA=1 bash run_smoke.sh refactored
python compare_runs.py outputs/baseline outputs/refactored 0
```

## 4. Checks without a baseline (tier 3)

Fixes that change results on purpose cannot be compared with the reference. Tier 3 checks
them on the new code only:

```bash
D4P_SMOKE_KEEP_DATA=1 bash run_smoke.sh refactored cpu tier3
```

It trains and downscales `deepesd_gaussian` and `deepesd_bg_std` (distributional heads with
a predictand normalizer: the downscaler samples in normalized space and denormalizes the
sample). Both are downscaled with `ensemble_size: 2`, so each member is an independent
sample. Their training recipes monitor `residual_gap` in `training_params.metrics`, scored
on the expected value of the predicted distribution, and a tracker `rmse` every 2 epochs.

Then it runs `check_fixes.py`. The script prints one `PASS` or `FAIL` line per check and
exits with status 1 if any fails. Its log is `outputs/<tag>/logs/check_fixes.log`.

| Check | What it checks |
| --- | --- |
| `postprocessors_shapes` | Output layout of the Bernoulli-Gamma and Gaussian postprocessors; a wrong layout raises `ValueError` |
| `expected_value` | `expected_value`: Gaussian mean slice, Bernoulli-Gamma `p * (shape * scale + threshold)` as `(B, 1, G)`, other losses unchanged, `ValueError` for a wrong layout |
| `threshold_none` | `from_bergamma_to_pred` without threshold equals `threshold=0.0` with the same seed |
| `rng_argument` | The `rng` argument of both postprocessors is reproducible and does not consume NumPy's global state; `rng=None` uses the global state |
| `imputer_nearest` | `Imputers.nearest_spatial` uses the closest valid gridpoints |
| `explainer_rejects_lags` | The explainer rejects lagged predictors |
| `forcing_sample_map` | The downscaler maps the forcing dates on the forcing stores |
| `long_history_resume` | `save_model` stores the full loss history and `best_val_loss`; a resumed 100-loss history is padded with NaN, and the best loss is restored |
| `ensemble_members_differ` | The 2 members of the tier 3 predictions differ, and are finite (non-negative for `pr`) |
| `member0_matches_single` | Member 0 of a 2-member `deepesd_bg_std` run equals the single member of a 1-member run |
| `best_without_patience` | The best checkpoint is written without `patience_early_stopping` |
| `skip_when_trained` | An already trained model is skipped with `overwrite: false` |
| `resume_continues` | A resumed run continues at the next epoch |
| `tracker_rows_after_resume` | After a resume, and after a rerun with `overwrite: true`, the tracker `metric_*.csv` files have one row per diagnostic epoch, without duplicates |

The checks that train or downscale write their runs to `outputs/<tag>/checks/runs/` and their
logs to `outputs/<tag>/logs/check_<name>.log`.

## 5. Dataset checks (`datasets` tier)

The `datasets` tier runs `check_datasets.py`, which builds small stores with `d4p-create`'s
`DatasetWriter` from synthetic NetCDF files and checks them against values computed with
NumPy. It needs no real data and takes well under a minute on a CPU:

```bash
bash run_smoke.sh refactored cpu datasets
```

It prints one `PASS` or `FAIL` line per check and exits with status 1 if any fails; its log
is `outputs/<tag>/logs/check_datasets.log`. The full list of checks is in the `README.md`
of `d4p-smoke-test`.

## 6. Training checks (`training` tier)

`check_training.py` checks the training fixes: exact resume (several variants, compared
with an uninterrupted run tensor by tensor), resuming from old checkpoints, the gradient
scaler state, absolute output paths, `NLLBerGammaLoss` with one sample per batch, the
tracker `epoch_XXXX/` folders and the removed models (including the rejected `graph` key).
It builds small synthetic data in code, so it needs no real data, and takes a few minutes
on a CPU:

```bash
bash run_smoke.sh refactored cpu training
```

or directly, with `PYTHONPATH` pointing to the `deep4production` checkout to test:

```bash
PYTHONPATH=path/to/deep4production python check_training.py <output_folder> [check ...]
```

It prints one `PASS` or `FAIL` line per check and exits with status 1 if any fails. Each
check works in `<output_folder>/check_training/<check>/`. The full list of checks is in the
`README.md` of `d4p-smoke-test`.

## 7. Zarr read-speed benchmark

`benchmark_zarr.py` compares how fast zarr-python 2 and zarr-python 3 write and read the
`data` array of a store. It is not part of the normal checks; how to run it is in the
`README.md` of `d4p-smoke-test`.

## 8. Model fingerprints

`model_fingerprints.py` builds every model, loads the best checkpoint of the baseline run,
and stores one forward pass on fixed inputs (evaluation and training mode). Comparing the
fingerprints of the original code and of the working copy shows whether a change to a
`torch.nn.Module` altered parameter names, values or outputs:

```bash
bash run_fingerprints.sh baseline      # D4P_SMOKE_BASELINE, the frozen original code
bash run_fingerprints.sh refactored    # D4P_SMOKE_CODE, the working copy
bash run_fingerprints.sh compare       # report in logs/fingerprints_compare.txt
```

## Outputs

```
outputs/<tag>/
  status.txt         PASS/FAIL of every stage
  logs/              one log per stage
  recipes/           the recipes actually used
  data/              Zarr datasets
  runs/<model>/outputs/{models,predictions,tracker,logs}
  checks/runs/       runs of the tier 3 training and downscaling checks
  check_datasets/<check>/  synthetic NetCDF files and stores of check_datasets.py
  figures/           <model>_<var>_days.png, <model>_<var>_mean.png, <model>_loss.png
  fingerprints/      <model>.npz written by model_fingerprints.py
```

When a stage fails, `run_smoke.sh` prints the last lines of its log; the full log is in
`outputs/<tag>/logs/<stage>_<model>.log`.

## When to run it

- Before opening a pull request that touches `core/`, `deep/` or `utils/`: tier 1 on CPU at
  least, and tier 2 on GPU for changes to the models, trainers or downscalers.
- After a change to dataset creation or Zarr I/O (`core/datasets/`, `utils/zarr.py`): the
  `datasets` tier.
- After a change to training, checkpoints or the tracker (`core/trainers/`,
  `deep/utils.py`, `utils/tracker.py`): the `training` tier.
- After a refactor that should not change results: run the new code on the baseline stores
  and compare with tolerance 0 on CPU (see [Compare](#3-compare)).

## Related

- [Contributing](../contributing.md)
- [Workflow](../user-guide/workflow.md)
