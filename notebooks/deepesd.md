# DeepESD on the CORDEX-ML-Bench Alps domain

This tutorial walks through the complete `deep4downscaling` workflow with DeepESD, a convolutional neural network for statistical downscaling, on the Alps domain of the CORDEX-ML-Bench benchmark. You build AI-ready Zarr datasets from the benchmark NetCDF files, train DeepESD to emulate daily maximum temperature (`tasmax`) with a mean squared error loss, downscale a test year and plot the results. A final section shows the Bernoulli-gamma variant for daily precipitation (`pr`).

## What you will learn

- How a `deep4downscaling` project and its run directories are organised.
- How to convert NetCDF files into Zarr datasets with `d4d-create` and check them with `d4d-inspect`.
- How to write a training recipe (data, data loader, model, loss, training and tracker blocks) and run `d4d-train`.
- How to write an inference recipe and run `d4d-downscale`.
- How to read the predictions and plot them against the reference simulation.
- How to switch to a distributional (Bernoulli-gamma) loss for precipitation.

## Requirements

- **Installation.** `deep4downscaling` installed as described in the [installation guide](https://deep4downscaling.readthedocs.io/en/latest/getting-started/installation/). The package installs and is imported as `deep4downscaling` and requires Python 3.12 or later. For the plotting step you also need `matplotlib`, `pandas` and `xarray`.
- **Data.** The CORDEX-ML-Bench Alps domain (about 4 GB, see [Data](#data)).
- **Hardware.** DeepESD is small: one GPU trains it in minutes, and a CPU is sufficient for short runs. The trainer uses CUDA when it is available and the CPU otherwise.

## Data

CORDEX-ML-Bench is a community benchmark of the Coordinated Regional Climate Downscaling Experiment (CORDEX) for machine-learning downscaling. It defines standard training and test experiments, with data from regional climate models (RCMs) driven by global climate models (GCMs), for both the perfect-prognosis and the emulation approaches. See the [benchmark repository](https://github.com/WCRP-CORDEX/ml-benchmark) for the full description.

This tutorial uses the Alps domain in the emulation (pseudo-reality) setting:

| Role | Source | Grid | Variables |
| --- | --- | --- | --- |
| Predictors | CNRM-CM5 driven CNRM-ALADIN63 RCM, upscaled (UPSRCM) | 2 degrees, 16 x 16 | `z`, `t`, `q`, `u`, `v` at 850, 700 and 500 hPa (15 variables) |
| Predictands | CNRM-CM5 driven CNRM-ALADIN63 RCM | 0.11 degrees, 128 x 128 | `tasmax` (K), `pr` (daily totals in mm; the file has no `units` attribute) |
| Static field (optional) | Same RCM | 0.11 degrees, 128 x 128 | `orog` (orography) |

All data are daily. The tutorial uses these periods:

- Training: 1961 to 1979, except 1967 and 1975.
- Validation: 1967 and 1975.
- Test: 1981, from the historical test period (1981 to 2000).

Download and extract the domain from Zenodo:

```bash
wget -O ALPS_domain.zip "https://zenodo.org/records/15797226/files/ALPS_domain.zip?download=1"
unzip ALPS_domain.zip -d path/to/data
```

The files used in this tutorial are:

```text
path/to/data/ALPS_domain/
├── train/ESD_pseudo_reality/
│   ├── predictors/CNRM-CM5_1961-1980.nc          # predictors, training period
│   ├── predictors/Static_fields.nc               # orog (optional forcing)
│   └── target/pr_tasmax_CNRM-CM5_1961-1980.nc    # predictands, training period
└── test/historical/
    ├── predictors/perfect/CNRM-CM5_1981-2000.nc  # predictors, test period
    └── target/pr_tasmax_CNRM-CM5_1981-2000.nc    # reference for the plots
```

### Project layout

Every command in this tutorial runs from a project directory, so relative paths in the recipes resolve against it. Each trained model lives in its own run directory, `<output_dir>/<run_ID>`, which holds its recipes; everything the run generates goes to its `outputs/` subdirectory, created by `d4d-train`:

```text
project/                          # working directory, output_dir: .
├── datasets/                     # d4d-create recipes and Zarr stores
└── deepesd_mse/                  # run directory (run_ID: deepesd_mse)
    ├── train.yaml
    ├── inference.yaml
    └── outputs/
        ├── models/               # checkpoints (.pt, metadata embedded)
        ├── aux_files/            # caches (residuals, Gamma parameters)
        ├── predictions/          # d4d-downscale output (NetCDF)
        ├── tracker/              # training monitor (CSV and figures)
        ├── xai/                  # d4d-explain output (NetCDF)
        └── logs/train.log        # training log
```

To try another configuration, create a sibling run directory with its own `run_ID`.

## 1. Create the datasets

`d4d-create` reads one or more NetCDF files, selects the requested variables and dates, counts missing values, computes per-variable statistics (mean, standard deviation, minimum, maximum) and writes everything to a Zarr store. The statistics are used later to normalize the data.

Create three recipes in `datasets/`.

`datasets/predictors_1961-1980.yaml`:

```yaml
date_init: 1961-01-01 12:00:00
date_end: 1980-12-31 12:00:00
freq: 1D

data:
  paths: [path/to/data/ALPS_domain/train/ESD_pseudo_reality/predictors/CNRM-CM5_1961-1980.nc]
  vars: [u_850, u_700, u_500, v_850, v_700, v_500, t_850, t_700, t_500,
         q_850, q_700, q_500, z_850, z_700, z_500]

output_path: ./datasets/predictors_1961-1980.zarr
overwrite: true
```

`datasets/predictands_1961-1980.yaml`:

```yaml
date_init: 1961-01-01 12:00:00
date_end: 1980-12-31 12:00:00
freq: 1D

data:
  paths: [path/to/data/ALPS_domain/train/ESD_pseudo_reality/target/pr_tasmax_CNRM-CM5_1961-1980.nc]
  vars: [pr, tasmax]

output_path: ./datasets/predictands_1961-1980.zarr
overwrite: true
```

`datasets/predictors_1981-2000.yaml`:

```yaml
date_init: 1981-01-01 12:00:00
date_end: 2000-12-31 12:00:00
freq: 1D

data:
  paths: [path/to/data/ALPS_domain/test/historical/predictors/perfect/CNRM-CM5_1981-2000.nc]
  vars: [u_850, u_700, u_500, v_850, v_700, v_500, t_850, t_700, t_500,
         q_850, q_700, q_500, z_850, z_700, z_500]

output_path: ./datasets/predictors_1981-2000.zarr
overwrite: true
```

Important keys:

- `date_init`, `date_end`, `freq`: the requested dates. Use `freq: 1D`; the rest of the library supports daily data only.
- `data.paths`: one or more NetCDF files (glob patterns with `*` are accepted). Variables stored in different files can be combined in one store.
- `data.vars`: the variables to store, in channel order. Keep the same order in every predictor store.
- `output_path`, `overwrite`: where the store is written. If a non-empty store already exists and `overwrite` is false, `d4d-create` keeps it and does nothing.
- An optional `data.imputer` block fills missing values at creation time; see `recipes/create_datasets/template.yaml`. Values and units are stored as they are in the source files.

Run:

```bash
d4d-create datasets/predictors_1961-1980.yaml
d4d-create datasets/predictands_1961-1980.yaml
d4d-create datasets/predictors_1981-2000.yaml
```

**Expected output.** The log reports how many of the requested dates were found in the source files (a warning is issued if some are missing), a warning that `pr` has no `units` attribute, and a final line saying the dataset was created. Three Zarr stores appear in `datasets/`.

## 2. Inspect the datasets

`d4d-inspect` prints the metadata and statistics of a store. Use it to check the variables, the period, the grid and the value ranges, and to read the dimensions you need in the training recipe.

```bash
d4d-inspect datasets/predictors_1961-1980.zarr
d4d-inspect datasets/predictands_1961-1980.zarr
d4d-inspect datasets/predictors_1981-2000.zarr
```

**Expected output** for the predictors (values are illustrative and separator lines are shortened):

```text
--------------------------------------------------------------------------------
General information
--------------------------------------------------------------------------------
Date Init (first sample in store):       1961-01-01
Date End  (last  sample in store):       1980-12-31
Date Init (requested at creation):       1961-01-01 12:00:00
Date End  (requested at creation):       1980-12-31 12:00:00
Number of samples available: 7305/7305

Latitude  range: 32.0000 → 62.0000 degrees
Longitude range: -4.0000 → 26.0000 degrees
Regular grid: True

Dimension names : ['time', 'variable', 'gridpoint']
Shape           : [7305, 15, 256]

--------------------------------------------------------------------------------
Variables summary
--------------------------------------------------------------------------------
Variable  |       Mean |        Std |        Min |        Max | Constant |  Fixed NaN pts |  Dyn NaN samples |      Units
--------------------------------------------------------------------------------
u_850     |     2.7706 |     6.5255 |   -33.2977 |    33.0456 |       no |              0 |                0 |      m s-1
...
z_500     |  5558.7144 |   174.3853 |  4884.4546 |  5988.5537 |       no |              0 |                0 |          m
--------------------------------------------------------------------------------
```

Check that:

- The predictor stores report 15 variables and 256 gridpoints (16 x 16), and the predictand store reports `pr` and `tasmax` on 16384 gridpoints (128 x 128).
- `Regular grid` is `True`; this is required to reshape the data into 2D images (`transform_to_2D: true`).
- The number of available samples equals the number requested.
- The minimum and maximum are plausible (for example, `tasmax` in kelvin and `pr` non-negative), and the NaN columns are zero. If they are not, add an `imputer` block when you create the store.

The `Shape` line is `[time, variables, gridpoints]`. The model shapes in the training recipe are `[channels, height, width]`, where `channels` is the number of variables and `height x width` equals the number of gridpoints: `[15, 16, 16]` for the predictors and `[1, 128, 128]` for a single predictand.

## 3. Train

`d4d-train` reads a training recipe, builds the training and validation datasets, the model and the loss, and runs the training loop with early stopping and checkpointing.

Create `deepesd_mse/train.yaml`:

```yaml
# --- General ---
run_ID: deepesd_mse
output_dir: .
overwrite: true

# --- Training data ---
data:
  load_in_memory: true
  training_period: [1961, 1962, 1963, 1964, 1965, 1966, 1968, 1969, 1970,
                    1971, 1972, 1973, 1974, 1976, 1977, 1978, 1979]
  validation_period: [1967, 1975]

  predictors:
    paths:
      - ./datasets/predictors_1961-1980.zarr
    variables:            # empty: all variables of the store
    normalizer:
      path_reference: ./datasets/predictors_1961-1980.zarr
      default: mean_std
    transform_to_2D: true

  predictands:
    paths:
      - ./datasets/predictands_1961-1980.zarr
    variables: [tasmax]
    normalizer:
      path_reference: ./datasets/predictands_1961-1980.zarr
      default: mean_std

# --- Data loader ---
dataloader:
  batch_size: 64
  shuffle: true
  num_workers: 0

# --- Model, loss and training ---
model_info:
  saving_params:
    model_save_name: DEEPESD_MSE
  loss_params:
    name: MseLoss
    module: deep4downscaling.deep.loss
    kwargs:
      ignore_nans: true
  model_params:
    name: DeepESD
    module: deep4downscaling.deep.models.cnn.deepesd
    kwargs:
      x_shape: [15, 16, 16]     # [channels, height, width] of the predictors
      y_shape: [1, 128, 128]    # [channels, height, width] of the predictands
      filters: [50, 25, 10]
      kernel_size: 3
  training_params:
    num_epochs: 1000
    patience_early_stopping: 30
    optimizer_params:
      lr: 0.0001

# --- Monitoring ---
tracker:
  compute_diagnostics_every_n_epochs: 10
  metrics:
    default:
      - [Mean, bias]
      - rmse
  maps:
    num_dates: 3
    seed: 42
    diff: true
    cmap: RdYlBu_r
```

Important keys:

- `run_ID`, `output_dir`: both are required. The run directory is `output_dir/run_ID`, here `./deepesd_mse`.
- `data.training_period`, `data.validation_period`: years to use. Samples are the dates present in both the predictor and the predictand stores.
- `predictors.paths`, `predictands.paths`: lists of stores concatenated along time. If two stores contain the same date, the first one wins.
- `normalizer`: statistics are read from `path_reference`; `default` applies to every variable, and per-variable entries override it (for example `q_850: std`). Available methods are `none`, `mean_std`, `std`, `max` and `minmax_neg1_1`. Use `mean_std` for temperature and `std` for precipitation when you train with a regression loss.
- `transform_to_2D`: reshapes the gridpoints of the predictors into `[height, width]` images, as required by convolutional models. Predictands do not take this key.
- `model_params.kwargs`: passed to the model constructor. DeepESD has three convolutional layers (`filters`) followed by a fully connected layer that maps the feature maps to every predictand gridpoint.
- `loss_params`: the loss class and its keyword arguments. `ignore_nans` excludes missing predictand values from the loss.
- `patience_early_stopping`: stops training after this many epochs without improvement of the validation loss. The best checkpoint, `DEEPESD_MSE_best.pt`, is written every time the validation loss improves, with or without this key.
- `saving_params`: besides `model_save_name`, it accepts `save_every_n_epochs`, `save_every_n_steps` (periodic checkpoints `<name>_epoch<N>.pt` and `<name>_step<N>.pt`) and `resume_checkpoint` (a file in `outputs/models/` to continue from).
- `tracker`: optional training monitor, described in [Monitoring the training](#monitoring-the-training).

Optional blocks not used here: `hardware` for multi-GPU training (see the [multi-GPU tutorial](deepesd_multi_gpu.md)), `dataloader.prefetch_factor`, `data.zarr_cache_mb` (an LRU cache for `load_in_memory: false`), and `training_params` keys such as `scheduler_params`, `grad_clip`, `ema_decay`, `amp` and `compile`.

Run:

```bash
d4d-train deepesd_mse/train.yaml
```

**Expected output.** The log lists the loss and model that were built, the number of training and validation samples, the number of model parameters and the training device. Then one line per epoch reports the epoch number, the optimizer step, the duration, the learning rate, and the training and validation losses; the line ends with `model saved (best)` when the validation loss improves. Training stops when early stopping triggers or after `num_epochs`. The same log is written to `deepesd_mse/outputs/logs/train.log`; set `D4D_LOG_LEVEL=DEBUG` for more detail.

Files under `deepesd_mse/outputs/`:

- `models/DEEPESD_MSE_best.pt`: the best checkpoint, with the model configuration, normalization statistics, variable names and coordinates embedded as metadata.
- `models/modelPlaceholder_monitor.pt`: a working copy used by the tracker to predict the validation period.
- `tracker/`: loss history, metrics and maps (see [Monitoring the training](#monitoring-the-training)).
- `logs/train.log`: the training log.

![Training and validation loss](images/deepesd_mse_loss.png)
*Training and validation loss of DeepESD (MSE) per epoch, read from `tracker/losses.csv`.*

### Adding orography as a forcing

DeepESD can also take high-resolution static fields. Forcings are read from the predictand stores, so add `Static_fields.nc` to `data.paths` and `orog` to `data.vars` in `datasets/predictands_1961-1980.yaml`, then:

```yaml
# In the data block of train.yaml
  forcings:
    variables: [orog]
    normalizer:
      path_reference: ./datasets/predictands_1961-1980.zarr
      orog: max

# In model_params.kwargs
      f_shape: [1, 128, 128]
```

At inference, add a `forcing_data` block (`paths` to a store that contains `orog`, and `years`) to the inference recipe.

## 4. Downscale

`d4d-downscale` loads a checkpoint, reads the predictors, applies the normalization stored in the checkpoint, runs the model and writes the predictions in physical units.

Create `deepesd_mse/inference.yaml`:

```yaml
run_ID: deepesd_mse
output_dir: .

input_data:
  paths:
    - ./datasets/predictors_1981-2000.zarr
  years: [1981]
  load_in_memory: true

ensemble_size: 1
model_file: DEEPESD_MSE_best.pt

saving_info:
  file: 1981.nc

inference_params:
  batch_size: 16
  amp_dtype:
  compile: false
```

Important keys:

- `run_ID`, `output_dir`: must match the training recipe, so the checkpoint is found in `outputs/models/`.
- `input_data.paths`, `input_data.years`: the predictor stores and the years to downscale. The stores must contain the same variables as the training predictors.
- `model_file`: checkpoint file name in `outputs/models/`.
- `ensemble_size`: number of members of the output. A deterministic model predicts once and the field is repeated across members, so keep 1. A Bernoulli-Gamma model (see below) draws one independent sample per member.
- `saving_info.file`: output file in `outputs/predictions/`. Optional keys: `template` (a NetCDF file whose grid, coordinates and missing-value mask are used for the output), `formatting`, and `prefix` with `split` to write one file per variable and multi-year chunk following CORDEX conventions (see `recipes/DEEPESD_MSE/inference_cordex.yaml`).
- `inference_params`: arguments of the downscaling loop. `batch_size` is the number of dates per forward pass, `amp_dtype` enables mixed precision on CUDA (`bfloat16` or `float16`), and `compile` wraps the model with `torch.compile`.
- Optional post-processing: `physical_bounds` clamps variables in physical units (for example `pr: [0, null]`). The predictions are in the units of the training predictands.

Run:

```bash
d4d-downscale deepesd_mse/inference.yaml
```

**Expected output.** The log reports the loaded checkpoint, the output path, the number of dates to downscale (365 for 1981), one line per batch, a note that no template was given (the grid is then rebuilt from the coordinates of the checkpoint) and the file written. The predictions are in `deepesd_mse/outputs/predictions/1981.nc`.

The file has dimensions `member`, `time` and the two dimensions of the predictand grid, with `lat` and `lon` coordinates. Gridpoints without target data in training are NaN. The time stamps are those of the predictor store (12:00 for this benchmark).

```python
import xarray as xr

pred = xr.open_dataset("deepesd_mse/outputs/predictions/1981.nc")
print(pred["tasmax"].dims)   # ('member', 'time') and the two dimensions of the grid
```

## 5. Plot the results

The script below compares a prediction file with the reference simulation. It draws the target, the prediction and their difference for four days, the time-mean maps with the bias, and the loss curve. Save it as `plot_run.py` in the project directory; the other tutorials reuse it.

```python
"""Plot target, prediction and difference maps of a deep4downscaling run."""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

DAY_INDICES = [0, 90, 181, 272]
CMAPS = {"pr": "YlGnBu", "tasmax": "RdYlBu_r"}


def panel(ax, field, title, cmap, vmin, vmax):
    image = ax.pcolormesh(field, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.figure.colorbar(image, ax=ax, shrink=0.8)


def main(run_dir, pred_file, target_file, var, name):
    pred = xr.open_dataset(pred_file)
    target = xr.open_dataset(target_file).sel(time=pred.time)
    target_maps = target[var].values                                   # (time, y, x)
    pred_maps = pred[var].isel(member=0).values.reshape(target_maps.shape)
    dates = pd.to_datetime(pred.time.values)
    cmap = CMAPS.get(var, "viridis")

    days = [i for i in DAY_INDICES if i < len(dates)]
    fig, axes = plt.subplots(3, len(days), figsize=(3.6 * len(days), 9.5), squeeze=False)
    for col, day in enumerate(days):
        lo, hi = np.nanmin(target_maps[day]), np.nanmax(target_maps[day])
        diff = pred_maps[day] - target_maps[day]
        dmax = np.nanmax(np.abs(diff))
        label = f"{dates[day]:%Y-%m-%d}"
        panel(axes[0, col], target_maps[day], f"Target\n{label}", cmap, lo, hi)
        panel(axes[1, col], pred_maps[day], f"Prediction\n{label}", cmap, lo, hi)
        panel(axes[2, col], diff, f"Prediction - target\n{label}", "RdBu_r", -dmax, dmax)
    fig.suptitle(f"{name}: {var}")
    fig.tight_layout()
    fig.savefig(f"{name}_{var}_days.png", dpi=120)

    target_mean = np.nanmean(target_maps, axis=0)
    pred_mean = np.nanmean(pred_maps, axis=0)
    bias = pred_mean - target_mean
    lo, hi = np.nanmin(target_mean), np.nanmax(target_mean)
    bmax = np.nanmax(np.abs(bias))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    panel(axes[0], target_mean, "Target mean", cmap, lo, hi)
    panel(axes[1], pred_mean, "Prediction mean", cmap, lo, hi)
    panel(axes[2], bias, "Bias", "RdBu_r", -bmax, bmax)
    fig.suptitle(f"{name}: {var} (time mean)")
    fig.tight_layout()
    fig.savefig(f"{name}_{var}_mean.png", dpi=120)

    losses = pd.read_csv(f"{run_dir}/outputs/tracker/losses.csv")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(losses["epoch"], losses["train_loss"], marker="o", label="train")
    ax.plot(losses["epoch"], losses["val_loss"], marker="o", label="validation")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{name}_loss.png", dpi=120)


if __name__ == "__main__":
    main(*sys.argv[1:6])
```

Run it with the run directory, the prediction file, the reference file, the variable and a name for the figures:

```bash
python plot_run.py deepesd_mse deepesd_mse/outputs/predictions/1981.nc \
    path/to/data/ALPS_domain/test/historical/target/pr_tasmax_CNRM-CM5_1981-2000.nc \
    tasmax deepesd_mse
```

The script selects the reference dates with the time stamps of the predictions, which match because both files stamp daily values at 12:00. It writes `deepesd_mse_tasmax_days.png`, `deepesd_mse_tasmax_mean.png` and `deepesd_mse_loss.png`.

![Daily maps of tasmax](images/deepesd_mse_tasmax_days.png)
*Target, DeepESD (MSE) prediction and difference of daily maximum temperature for four days of 1981.*

![Time-mean maps of tasmax](images/deepesd_mse_tasmax_mean.png)
*Time mean of the target and the prediction over 1981, and the bias of the prediction.*

For a quick look at a single date on a map projection, `deep4downscaling.viz.spatial.plot_date_from_1D_spatial_field` plots fields with dimensions `(time, point)` and `lat`/`lon` coordinates, with an optional difference panel (`data[1] - data[0]`):

```python
import xarray as xr
from deep4downscaling.viz.spatial import plot_date_from_1D_spatial_field

target = xr.open_dataset(
    "path/to/data/ALPS_domain/test/historical/target/pr_tasmax_CNRM-CM5_1981-2000.nc"
).stack(point=("y", "x"))
pred = xr.open_dataset("deepesd_mse/outputs/predictions/1981.nc").isel(member=0)
pred = pred.stack(point=pred["tasmax"].dims[1:])   # (time, grid) -> (time, point)

fig = plot_date_from_1D_spatial_field(
    data=[target["tasmax"], pred["tasmax"]],
    set_extent=None,
    date="1981-07-01T12:00:00",
    cmap="RdYlBu_r",
    titles=["Target (RCM)", "Prediction (DeepESD)"],
    cbar_label="tasmax (K)",
    diff=True,
)
fig.savefig("deepesd_mse_tasmax_19810701.png", dpi=120)
```

`date` is matched exactly against the time coordinate, so include the 12:00 time stamp (or pass `time_index` instead).

## Bernoulli-gamma variant for precipitation

Daily precipitation is zero-inflated and skewed, so a mean squared error loss is a poor fit. DeepESD can instead predict, at every gridpoint, the probability of rain and the shape and scale of a gamma distribution of the amount, trained with the negative log-likelihood of a Bernoulli-gamma distribution (`NLLBerGammaLoss`). The differences from the MSE recipe are:

```yaml
run_ID: deepesd_bg
# ...
  predictands:
    paths:
      - ./datasets/predictands_1961-1980.zarr
    variables: [pr]
    normalizer:               # empty: the loss is defined on raw precipitation
# ...
model_info:
  saving_params:
    model_save_name: DEEPESD_BERGAMMA
  loss_params:
    name: NLLBerGammaLoss
    module: deep4downscaling.deep.loss
    kwargs:
      threshold: 0.999
      ignore_nans: true
  model_params:
    name: DeepESD
    module: deep4downscaling.deep.models.cnn.deepesd
    kwargs:
      x_shape: [15, 16, 16]
      y_shape: [1, 128, 128]
      filters: [50, 25, 10]
      kernel_size: 3
      loss_function_name: NLLBerGammaLoss   # selects the three-parameter output head
```

`loss_function_name` must match the loss: it builds three output layers (probability, log-shape and log-scale), and DeepESD accepts only one predictand with this head. In the inference recipe, set `model_file: DEEPESD_BERGAMMA_best.pt`. The downscaler reads the loss from the checkpoint and turns the three parameters into one stochastic precipitation sample per date (Bernoulli occurrence times a gamma amount, shifted by `threshold`). It runs the model once per date and, with `ensemble_size` larger than 1, draws one independent sample per member from the same parameters. Seed NumPy's global random state (`np.random.seed`) before downscaling to get reproducible members. Plot the result with `python plot_run.py deepesd_bg deepesd_bg/outputs/predictions/1981.nc <target file> pr deepesd_bg`.

## Monitoring the training

The `tracker` block of the training recipe enables the built-in, file-based monitor. It runs on the main process only and writes to `<output_dir>/<run_ID>/outputs/tracker/`. MLflow is not supported; a recipe with an `Mlflow` block is rejected by `d4d-train`.

```yaml
tracker:
  compute_diagnostics_every_n_epochs: 10
  metrics:
    default:                          # applied to every predictand
      - [Mean, bias]                  # [index, diagnostic]: bias of the time mean
      - rmse                          # diagnostic only
      - {diagnostic: bias, index: Mean, abs: true}   # mean absolute bias
    # tasmax:                         # extra entries for one variable
    #   - [P98, bias]
  maps:
    num_dates: 3
    seed: 42
    diff: true
    cmap: RdYlBu_r
```

- `losses.csv` (columns `epoch`, `train_loss`, `val_loss`) is rewritten at the end of every epoch whenever a `tracker` block is present.
- `metrics` and `maps` are computed every `compute_diagnostics_every_n_epochs` epochs, starting at that epoch. To compute them, the trainer downscales the whole validation period, so a small value slows down training. Without `compute_diagnostics_every_n_epochs`, only `losses.csv` is written.
- Metric entries name functions of `deep4downscaling.utils.diagnostics`, called per gridpoint: a diagnostic name (`rmse`), an `[index, diagnostic]` pair (`[Mean, bias]`), or a dict that also accepts `abs`, `space: model` (compute on the normalized fields), `group` and `name`.
- `maps` draws the target and the prediction (and their difference when `diff` is true) for `num_dates` validation dates chosen with `seed`; the same dates are used at every diagnostic epoch.

Files written:

```text
outputs/tracker/
├── losses.csv
├── metric_Mean_bias_tasmax.csv      # epoch, min, mean, max over gridpoints
├── metric_rmse_tasmax.csv
└── epoch_0010/                      # one folder per diagnostic epoch
    ├── loss_curve.png
    ├── evolution_Mean_bias_tasmax.png
    ├── evolution_rmse_tasmax.png
    └── map_tasmax_<YYYY-MM-DD>.png
```

Only the minimum, mean and maximum over gridpoints are stored for each metric and epoch, so the folder stays small. The predictions for the diagnostics are made with the base downscaler by default; models with their own downscaler need the `func_module` and `func_name` keys of the tracker block (see the [training tracker guide](https://deep4downscaling.readthedocs.io/en/latest/user-guide/tracker/) and the [CPMGEM](cpmgem.md) and [ResDiff](resdiff.md) tutorials).

## Troubleshooting

- **Shape errors when the model is built or run.** `x_shape` and `y_shape` are `[channels, height, width]`. The number of channels is the number of selected variables, and `height x width` must equal the number of gridpoints reported by `d4d-inspect` (256 = 16 x 16 and 16384 = 128 x 128 here). DeepESD raises a `ValueError` if `x_shape` does not have three elements.
- **`Temporal frequency different from daily not implemented.`** The store was created with a frequency other than `1D`. Recreate it with `freq: 1D`.
- **The store did not change after editing a `d4d-create` recipe.** With `overwrite: false`, an existing non-empty store is kept. Set `overwrite: true`.
- **No `_best.pt` checkpoint.** The best checkpoint is written only when a `validation_period` is given. Without validation data you must set `save_every_n_epochs` or `save_every_n_steps`, otherwise training stops with a `ValueError`.
- **Training starts from scratch again, or is skipped.** With `overwrite: true` (as in this recipe), `d4d-train` trains from scratch. With `overwrite: false`, it does nothing if `outputs/models/` already holds a checkpoint of `model_save_name` (`_best.pt`, `_epoch<N>.pt` or `_step<N>.pt`) and logs the files found. To continue a run, set `saving_params.resume_checkpoint` to a checkpoint in `outputs/models/`; `overwrite` is then not needed.
- **`There are no common dates between the predictor (X) and predictand (Y) datasets`.** The training or validation years are not covered by both stores. Check the paths and the periods reported by `d4d-inspect`.
- **`No dates to downscale`.** None of `input_data.years` is in the predictor stores.
- **`Both 'output_dir' and 'run_ID' are required in the recipe`.** Every training, inference and explanation recipe needs both keys.
- **`The 'Mlflow' block is no longer supported`.** Replace the `Mlflow` block with a `tracker` block.
- **`KeyError` on a date when plotting.** The predictions keep the time stamps of the predictor store (12:00 here). Select dates with the full time stamp, by index, or after flooring the time coordinate to the day.

## Next steps

- [DeepESD with anemoi-datasets](deepesd_anemoi.md): build the Zarr stores with `anemoi-datasets` instead of `d4d-create`.
- [DeepESD on multiple GPUs](deepesd_multi_gpu.md): train the same recipe with DistributedDataParallel under SLURM.
- [DeepESD explainability](deepesd_explainability.md): compute gradient attributions of the trained model with `d4d-explain`.
- [CPMGEM](cpmgem.md): score-based diffusion for precipitation.
- [ResDiff](resdiff.md): regression plus residual diffusion.
- Documentation: <https://deep4downscaling.readthedocs.io/en/latest/>. Ready-to-copy recipes for every model are in the `recipes/` folder of the repository.

## References

- Baño-Medina, J., Manzanas, R., Cimadevilla, E., Fernández, J., González-Abad, J., Cofiño, A. S., and Gutiérrez, J. M. (2022). Downscaling multi-model climate projection ensembles with deep learning (DeepESD): contribution to CORDEX EUR-44. *Geoscientific Model Development*, 15, 6747-6758. <https://doi.org/10.5194/gmd-15-6747-2022>
- CORDEX-ML-Bench repository: <https://github.com/WCRP-CORDEX/ml-benchmark>
- CORDEX-ML-Bench data on Zenodo: <https://zenodo.org/records/17957264>
