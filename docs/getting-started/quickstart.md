# Quickstart

This page runs the smallest end-to-end workflow: a deterministic DeepESD model trained with the MSE loss to downscale daily maximum temperature (`tasmax`). It uses four short recipes and the console commands, without writing any Python. The complete recipes are in `recipes/create_datasets/` and `recipes/DEEPESD/` (`train_mse.yaml` and `inference.yaml`) of the repository.

| Step | Command | Recipe |
| --- | --- | --- |
| 1. Create the predictor store | `d4d-create create_x.yaml` | `create_x.yaml` |
| 2. Create the predictand store | `d4d-create create_y.yaml` | `create_y.yaml` |
| 3. Inspect the stores | `d4d-inspect path/to/your/x.zarr` | none |
| 4. Train | `d4d-train train.yaml` | `train.yaml` |
| 5. Downscale | `d4d-downscale inference.yaml` | `inference.yaml` |

You need two sets of daily NetCDF files over the same period: low-resolution predictors (e.g. reanalysis or GCM fields) and high-resolution predictands (e.g. observations or a regional model). See [Data conventions](data-conventions.md) for their requirements.

## 1. Create the predictor store

`create_x.yaml`:

```yaml
date_init: 1961-01-01 12:00:00   # must match the time stamps of the NetCDF files
date_end: 1980-12-31 12:00:00
freq: 1D                         # only daily data is supported

data:
  paths: [path/to/your/predictors/*.nc]   # files or glob patterns
  vars: [z500, t850, q700]                # channel order of the store
  imputer:                                # optional: fill NaNs that vary in time
    default:
      name: nearest_spatial
      num_nearest_neighbours: 4
      aggr_function: mean

output_path: path/to/your/x.zarr
overwrite: false                 # an existing, non-empty store is kept
```

```bash
d4d-create create_x.yaml
```

## 2. Create the predictand store

`create_y.yaml`:

```yaml
date_init: 1961-01-01 12:00:00
date_end: 1980-12-31 12:00:00
freq: 1D

data:
  paths: [path/to/your/predictands/tasmax_*.nc]
  vars: [tasmax]

output_path: path/to/your/y.zarr
overwrite: false
```

Values and units are stored as they are in the NetCDF files, and the predictions are in the same units. To use other units (e.g. degrees Celsius instead of kelvin), convert the files before `d4d-create` (see [Units](data-conventions.md#units)).

```bash
d4d-create create_y.yaml
```

## 3. Inspect the stores

```bash
d4d-inspect path/to/your/x.zarr
d4d-inspect path/to/your/y.zarr
```

The report lists the period, the number of samples found, the grid, the shape `[T, C, G]` and, per variable, the statistics, NaN counts and units. Use it to check the number of channels `C` of each store. For a regular grid, `G = H * W`, where `H` and `W` are the sizes of the two spatial dimensions of the source NetCDF; the model needs `(C, H, W)`.

## 4. Train

Copy the recipe into a run directory named after `run_ID`, e.g. `path/to/your/project/DEEPESD_MSE/train_mse.yaml`.

```yaml
run_ID: DEEPESD_MSE
output_dir: path/to/your/project   # run directory = output_dir/run_ID

data:
  load_in_memory: true
  training_period: [1961, 1962, 1963, 1964, 1965, 1966, 1967, 1968, 1969, 1970, 1971, 1972, 1973, 1974, 1975]
  validation_period: [1976, 1977, 1978]
  predictors:
    paths: [path/to/your/x.zarr]
    variables:                      # empty: all variables of the store
    normalizer:
      path_reference: path/to/your/x.zarr
      default: mean_std
    transform_to_2D: true           # serve (C, H, W) fields to the CNN
  predictands:
    paths: [path/to/your/y.zarr]
    variables: [tasmax]
    normalizer:
      path_reference: path/to/your/y.zarr
      default: mean_std             # use std for precipitation

dataloader:
  batch_size: 64
  shuffle: true
  num_workers: 0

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
      x_shape: [3, 16, 16]          # (C, H, W) of the predictors
      y_shape: [1, 128, 128]        # (C, H, W) of the predictands
      filters: [50, 25, 10]
      kernel_size: 3
  training_params:
    num_epochs: 1000
    patience_early_stopping: 30     # stop after 30 epochs without improvement
    optimizer_params:
      lr: 0.0001

tracker:                            # optional, file-based monitoring
  compute_diagnostics_every_n_epochs: 10
  metrics:
    default:
      - rmse
      - [Mean, bias]
  maps:
    num_dates: 3
    seed: 42
```

```bash
cd path/to/your/project/DEEPESD_MSE
d4d-train train_mse.yaml
```

Without a `d4d_trainer` block the base trainer `deep4downscaling.core.trainers.trainer.Trainer` is used. The run writes:

| Path under `<output_dir>/<run_ID>/outputs/` | Content |
| --- | --- |
| `models/DEEPESD_MSE_best.pt` | Checkpoint of the epoch with the lowest validation loss, with its metadata |
| `tracker/` | Loss history (`losses.csv`), metric CSVs and per-epoch figures |
| `logs/train_<YYYYmmdd-HHMMSS>.log` | Training log, one file per run |

!!! note
    The best checkpoint is written whenever the validation loss improves, so it needs a `validation_period`; `patience_early_stopping` only decides when training stops. Without validation data, set `save_every_n_epochs` or `save_every_n_steps` in `saving_params`.

## 5. Downscale

`inference.yaml`, in the same run directory:

```yaml
run_ID: DEEPESD_MSE
output_dir: path/to/your/project   # same run directory as training

input_data:
  paths: [path/to/your/x.zarr]
  years: [1979, 1980]
  load_in_memory: true

ensemble_size: 1
model_file: DEEPESD_MSE_best.pt    # read from outputs/models/

saving_info:
  file: tasmax_1979-1980.nc        # written to outputs/predictions/
  # template: path/to/your/template.nc   # optional: output grid and NaN mask
```

```bash
d4d-downscale inference.yaml
```

Without a `d4d_downscaler` block the base `deep4downscaling.core.downscalers.downscaler.Downscaler` is used. It normalizes the inputs with the statistics stored in the checkpoint, runs the model, undoes the normalization and writes `outputs/predictions/tasmax_1979-1980.nc`. Without `template`, the output has the dimensions `time` and `point`, with the coordinates taken from the checkpoint metadata.

## Next steps

- [Workflow](../user-guide/workflow.md): the full pipeline and the role of each recipe block
- [Models](../user-guide/models.md): choose between DeepESD, U-Nets and diffusion models
- [Training tracker](../user-guide/tracker.md): metrics and maps written during training
- [Explainability](../user-guide/explainability.md): attribution maps with `d4d-explain`
- [Tutorials](../tutorials/index.md): complete notebook examples
