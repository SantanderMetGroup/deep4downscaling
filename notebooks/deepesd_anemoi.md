# DeepESD with anemoi-datasets

This tutorial repeats the [DeepESD tutorial](deepesd.md) on the CORDEX-ML-Bench Alps domain, but builds the AI-ready Zarr stores with `anemoi-datasets create` instead of `d4d-create`. `deep4downscaling` reads anemoi stores through a read-only adapter, so training, downscaling and inspection work unchanged; the only addition to the recipes is an optional `format: anemoi` key.

## What you will learn

- When to build the datasets with `anemoi-datasets` instead of `d4d-create`.
- How to write anemoi recipes for the benchmark predictors and predictands.
- How `deep4downscaling` maps an anemoi store onto its own layout, and how to check it with `d4d-inspect`.
- How to point the training and inference recipes at anemoi stores with the `format` key.

## Requirements

- **Installation.** `deep4downscaling` installed as described in the [installation guide](https://deep4downscaling.readthedocs.io/en/latest/getting-started/installation/), plus [anemoi-datasets](https://github.com/ecmwf/anemoi-datasets) in the same environment. Install it with the optional extra: `pip install ".[anemoi]"` from the repository root.
- **Data.** The CORDEX-ML-Bench Alps domain, downloaded as in the [DeepESD tutorial](deepesd.md#data).
- **Hardware.** As for DeepESD: one GPU, or a CPU for short runs.

## Data

The data, periods and project layout are those of the [DeepESD tutorial](deepesd.md#data): 15 predictors from the upscaled CNRM-ALADIN63 RCM on a 2-degree 16 x 16 grid, daily maximum temperature from the same RCM on a 0.11-degree 128 x 128 grid, training on 1961-1979 except 1967 and 1975, validation on 1967 and 1975, and test on 1981. The files used here are:

```text
path/to/data/ALPS_domain/
├── train/ESD_pseudo_reality/predictors/CNRM-CM5_1961-1980.nc
├── train/ESD_pseudo_reality/target/pr_tasmax_CNRM-CM5_1961-1980.nc
├── test/historical/predictors/perfect/CNRM-CM5_1981-2000.nc
└── test/historical/target/pr_tasmax_CNRM-CM5_1981-2000.nc
```

### When to use anemoi-datasets

[anemoi-datasets](https://anemoi.readthedocs.io/projects/datasets/) is ECMWF's library for building AI-ready datasets for weather and climate applications. Consider it when:

- Your team already produces anemoi stores for other workflows, for example for anemoi-training.
- You need data sources that `d4d-create` does not read (`d4d-create` reads NetCDF files only).

Use `d4d-create` when you work with local NetCDF files, when you need static fields such as orography, or when you prefer a single tool. You can mix both formats in one recipe.

### How deep4downscaling reads an anemoi store

An anemoi store keeps the data in a `data` array of shape `(time, variable, ensemble, gridpoint)`, the dates in `dates`, the coordinates in `latitudes` and `longitudes`, and the statistics in `mean`, `stdev`, `minimum` and `maximum`. The adapter `deep4downscaling.utils.zarr.AnemoiZarrStore` exposes it with the `deep4downscaling` layout:

- It selects ensemble member 0, so the data become `(time, variable, gridpoint)`.
- It renames `stdev`, `minimum` and `maximum` to `std`, `min` and `max`.
- It converts the anemoi frequency (`24h`, `1d`) to `1D`.
- It sets the grid height and width from the anemoi `field_shape` attribute when it has two elements; otherwise the grid is reported as not regular.
- It lists the dates in the store's `missing_dates` attribute; those dates are skipped in training and inference.

The format is detected automatically. You can force it with `format: d4d` or `format: anemoi` in the `predictors`, `predictands`, `forcings`, `input_data` and `forcing_data` blocks, and with `d4d-inspect --format`.

## 1. Create the datasets

Write one anemoi recipe per store. The benchmark files carry CF attributes on their coordinates, which anemoi-datasets uses to identify time, latitude and longitude.

`datasets/predictors_1961-1980_anemoi.yaml`:

```yaml
description: CORDEX-ML-Bench Alps predictors (upscaled CNRM-ALADIN63), 15 variables, 16x16, daily
name: predictors_1961-1980

dates:
  start: 1961-01-01T12:00:00
  end: 1980-12-31T12:00:00
  frequency: 24h

input:
  netcdf:
    path: path/to/data/ALPS_domain/train/ESD_pseudo_reality/predictors/CNRM-CM5_1961-1980.nc

statistics:
  start: 1961-01-01
  end: 1980-12-31
```

`datasets/predictands_1961-1980_anemoi.yaml`:

```yaml
description: CORDEX-ML-Bench Alps predictands (CNRM-ALADIN63), pr and tasmax, 128x128, daily
name: predictands_1961-1980

dates:
  start: 1961-01-01T12:00:00
  end: 1980-12-31T12:00:00
  frequency: 24h

input:
  netcdf:
    path: path/to/data/ALPS_domain/train/ESD_pseudo_reality/target/pr_tasmax_CNRM-CM5_1961-1980.nc

statistics:
  start: 1961-01-01
  end: 1980-12-31
```

`datasets/predictors_1981-2000_anemoi.yaml` is the predictor recipe with `dates` from `1981-01-01T12:00:00` to `2000-12-31T12:00:00` and the test file `test/historical/predictors/perfect/CNRM-CM5_1981-2000.nc`.

Important keys:

- `dates`: the time axis of the store. Use a daily frequency (`24h`); `deep4downscaling` supports daily data only.
- `input`: the data sources; here a single NetCDF file.
- `statistics`: the period over which the statistics used for normalization are computed. Restrict it to the training years if you want normalization statistics free of validation and test data.

Run:

```bash
anemoi-datasets create datasets/predictors_1961-1980_anemoi.yaml datasets/predictors_1961-1980.zarr --overwrite
anemoi-datasets create datasets/predictands_1961-1980_anemoi.yaml datasets/predictands_1961-1980.zarr --overwrite
anemoi-datasets create datasets/predictors_1981-2000_anemoi.yaml datasets/predictors_1981-2000.zarr --overwrite
```

**Expected output.** Three anemoi Zarr stores in `datasets/`. Refer to the anemoi-datasets documentation for its log messages and options.

The orography (`orog`) is a time-independent field in a separate file. If you want it as a forcing, create a store that contains the predictands and `orog` with `d4d-create` (see the [DeepESD tutorial](deepesd.md#adding-orography-as-a-forcing)) and use it as the predictand store with `format: d4d`; forcings are read from the predictand stores.

## 2. Inspect the datasets

`d4d-inspect` reads anemoi stores through the same adapter:

```bash
d4d-inspect datasets/predictors_1961-1980.zarr
d4d-inspect datasets/predictands_1961-1980.zarr --format anemoi
```

**Expected output.** The same report as for a `d4d-create` store (see the [DeepESD tutorial](deepesd.md#2-inspect-the-datasets)): first and last dates, number of samples, coordinate ranges, `Regular grid`, the shape `[time, variables, gridpoints]` and one row of statistics per variable. Two differences are specific to anemoi stores:

- If the store lists missing dates (for example 29 February for a source on a calendar without leap days, which anemoi fills with NaN), the report adds a line `Missing dates (present but all-NaN, skipped when sampling): <count> — <first dates>`.
- The NaN columns show `n/a`, because anemoi does not store a per-variable NaN inventory; a line above the table gives the store's `allow_nans` attribute. Add `--scan-nans` to count the NaNs from the data. If the predictors have NaNs, add [`fill_nan`](https://deep4downscaling.readthedocs.io/en/latest/user-guide/training/#missing-values-in-the-inputs) to their `normalizer` block in step 3.
- The units are taken from the anemoi variable metadata (`NaN` when missing).

Check that the predictors report 15 variables on 256 gridpoints, the predictands `pr` and `tasmax` on 16384 gridpoints, and that `Regular grid` is `True` for both. A regular grid is required by `transform_to_2D: true`.

## 3. Train

The training recipe is the one of the [DeepESD tutorial](deepesd.md#3-train) with `format: anemoi` in the `predictors` and `predictands` blocks. `deepesd_anemoi/train.yaml`:

```yaml
run_ID: deepesd_anemoi
output_dir: .
overwrite: true

data:
  load_in_memory: true
  training_period: [1961, 1962, 1963, 1964, 1965, 1966, 1968, 1969, 1970,
                    1971, 1972, 1973, 1974, 1976, 1977, 1978, 1979]
  validation_period: [1967, 1975]

  predictors:
    paths:
      - ./datasets/predictors_1961-1980.zarr
    format: anemoi
    variables:
    normalizer:
      path_reference: ./datasets/predictors_1961-1980.zarr
      default: mean_std
    transform_to_2D: true

  predictands:
    paths:
      - ./datasets/predictands_1961-1980.zarr
    format: anemoi
    variables: [tasmax]
    normalizer:
      path_reference: ./datasets/predictands_1961-1980.zarr
      default: mean_std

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
      x_shape: [15, 16, 16]
      y_shape: [1, 128, 128]
      filters: [50, 25, 10]
      kernel_size: 3
  training_params:
    num_epochs: 1000
    patience_early_stopping: 30
    optimizer_params:
      lr: 0.0001

tracker:
  compute_diagnostics_every_n_epochs: 10
  metrics:
    default:
      - [Mean, bias]
      - rmse
```

Important keys:

- `format`: `anemoi`, `d4d` or `auto` (the default, which detects the format from the store attributes). Set it per block; blocks with different formats can be combined.
- `normalizer.path_reference`: the statistics are read from this store through the same adapter, so it can be an anemoi store.
- Every other key is explained in the [DeepESD tutorial](deepesd.md#3-train).

Run:

```bash
d4d-train deepesd_anemoi/train.yaml
```

**Expected output.** The same log as in the DeepESD tutorial. The files `models/DEEPESD_MSE_best.pt`, `tracker/` and `logs/train.log` appear under `deepesd_anemoi/outputs/`.

## 4. Downscale

Add `format: anemoi` to the `input_data` block. `deepesd_anemoi/inference.yaml`:

```yaml
run_ID: deepesd_anemoi
output_dir: .

input_data:
  paths:
    - ./datasets/predictors_1981-2000.zarr
  format: anemoi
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

Run:

```bash
d4d-downscale deepesd_anemoi/inference.yaml
```

**Expected output.** `deepesd_anemoi/outputs/predictions/1981.nc`, with dimensions `member`, `time` and the two dimensions of the predictand grid and `lat`/`lon` coordinates, as in the DeepESD tutorial. The output time stamps are those of the predictor store.

## 5. Plot the results

Use the `plot_run.py` script of the [DeepESD tutorial](deepesd.md#5-plot-the-results):

```bash
python plot_run.py deepesd_anemoi deepesd_anemoi/outputs/predictions/1981.nc \
    path/to/data/ALPS_domain/test/historical/target/pr_tasmax_CNRM-CM5_1981-2000.nc \
    tasmax deepesd_anemoi
```

The script selects the reference dates with the time stamps of the predictions. If your anemoi store stamps the daily values at a different hour than the reference file, floor both time coordinates to the day before selecting.

The figures are equivalent to those of the DeepESD tutorial.

## Monitoring the training

The `tracker` block works as described in the [DeepESD tutorial](deepesd.md#monitoring-the-training). It writes `losses.csv` every epoch and, every `compute_diagnostics_every_n_epochs` epochs, the metric CSV files and an `epoch_XXXX/` folder with the loss curve and the metric figures, all under `deepesd_anemoi/outputs/tracker/`. MLflow is not supported.

## Troubleshooting

- **`transform_to_2D` fails or `Regular grid: False`.** The adapter sets the grid height and width only when the anemoi store has a two-element `field_shape` attribute. Without it the grid cannot be reshaped into images; check the store with `d4d-inspect` and rebuild it so that it records the grid shape.
- **Shapes do not match.** `x_shape` and `y_shape` are `[channels, height, width]`; the channels are the selected variables and `height x width` must equal the gridpoints reported by `d4d-inspect`.
- **`Temporal frequency different from daily not implemented.`** The store frequency is not daily. Use `frequency: 24h` in the anemoi recipe.
- **Fewer samples than expected.** Dates in the store's `missing_dates` are skipped. `d4d-inspect` lists them.
- **Wrong format detected.** Set `format` explicitly in the recipe blocks, and `--format` in `d4d-inspect`.
- **No `_best.pt` checkpoint.** The best checkpoint requires a `validation_period`.
- For other errors, see the troubleshooting section of the [DeepESD tutorial](deepesd.md#troubleshooting).

## Next steps

- [DeepESD](deepesd.md): the main tutorial, with `d4d-create` and the Bernoulli-gamma variant.
- [DeepESD explainability](deepesd_explainability.md).
- [CPMGEM](cpmgem.md) and [ResDiff](resdiff.md): other model families on the same data.
- Documentation: <https://deep4downscaling.readthedocs.io/en/latest/>, in particular the data conventions page for the store layout.

## References

- anemoi-datasets: <https://github.com/ecmwf/anemoi-datasets> and <https://anemoi.readthedocs.io/projects/datasets/>
- Baño-Medina, J., et al. (2022). Downscaling multi-model climate projection ensembles with deep learning (DeepESD): contribution to CORDEX EUR-44. *Geoscientific Model Development*, 15, 6747-6758. <https://doi.org/10.5194/gmd-15-6747-2022>
- CORDEX-ML-Bench repository: <https://github.com/WCRP-CORDEX/ml-benchmark>
- CORDEX-ML-Bench data on Zenodo: <https://zenodo.org/records/17957264>
