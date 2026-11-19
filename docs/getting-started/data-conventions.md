# Data conventions

`deep4production` works in two stages: `d4p-create` converts NetCDF files into Zarr stores, and every other command (`d4p-train`, `d4p-downscale`, `d4p-explain`) reads only Zarr stores. This page documents what the NetCDF input must look like, the layout of the stores and the layout of a run directory.

## Input NetCDF files

| Requirement | Details |
| --- | --- |
| Format | NetCDF readable by `xarray.open_dataset`. `paths` accepts file names and glob patterns (`*`); missing files are skipped with a warning. |
| Time dimension | Time-dependent variables have a `time` dimension. Variables without `time` (e.g. orography) are written as constant fields, repeated at every date. `noleap` calendars are converted to the standard calendar. |
| Spatial dimensions | One of: `y`, `x` (projected regular grid); `lat`, `lon` (regular latitude-longitude grid); or a single `point` dimension (stations or unstructured grids). The grid is read from the first file and must be the same in all files. |
| Coordinates | `lat` and `lon` coordinates are required: 1D for `lat`/`lon` grids, defined on `(y, x)` for projected grids, and along `point` for unstructured data. |
| Frequency | Daily only. Set `freq: 1D` in the recipe: training and inference only accept stores whose `frequency` attribute is `1D`. |
| Dates | `date_init`, `date_end` and `freq` build the requested dates with `pandas.date_range`. Only requested dates present in the files are written, so the time of day must match the time stamps of the files (e.g. `12:00:00` for daily means stamped at noon). The number of samples found is logged and stored. |
| Variables | `vars` lists the variables to write, in channel order. Names are matched against the data variables of each file. |
| Units | Read from the `units` attribute (`N/A` with a warning if missing). Optional conversions (`unit_conversion`, e.g. `kelvin_to_celsius`, `flux_to_mm_day`) are applied before the statistics are computed. |

## d4p Zarr store

`d4p-create` writes a Zarr v2 store (`format_version: 2`). Regular grids are flattened into a single gridpoint dimension `G = H * W`, with `H` and `W` stored as attributes.

### Arrays

| Array | Shape | Type | Content |
| --- | --- | --- | --- |
| `data` | `(T, C, G)`, chunks `(1, C, G)` | float32 | Values, one channel per variable, NaN where missing |
| `dates` | `(T,)` | datetime64[s] | Dates of the samples |
| `latitudes`, `longitudes` | `(G,)` | float32 | Coordinates of each gridpoint |
| `mean`, `std`, `min`, `max` | `(C,)` | float32 | Per-channel NaN-aware statistics over the whole store |

Arrays are compressed with Blosc (zstd).

### Attributes

| Attribute | Content |
| --- | --- |
| `format_version` | `2` |
| `variables` | `{name: channel index}` |
| `units` | `{name: units}`, after unit conversion |
| `frequency` | Value of `freq` (e.g. `1D`) |
| `shape`, `name_dims` | `[T, C, G]` and `["time", "variable", "gridpoint"]` |
| `is_regular`, `H`, `W` | Whether the grid is regular; `H` and `W` only for regular grids |
| `variables_metadata` | Per variable: `computed_forcing` and `constant_in_time` |
| `constant_fields` | Variables constant in time |
| `idx_fixed_nan` | Per variable: gridpoints that are NaN at every date (e.g. sea points) |
| `idx_dynamic_nan` | Per variable: `[time, gridpoint]` pairs of other NaNs; empty after imputation |
| `date_init_yaml`, `date_end_yaml`, `num_samples_yaml` | Requested period and its number of dates |
| `num_samples` | Number of dates actually written |

### Imputation

With an `imputer` block, the dynamic NaNs are filled after writing and before the statistics. Each variable uses its own entry or the `default` one:

| Imputer | Arguments | Behaviour |
| --- | --- | --- |
| `nearest_spatial` | `num_nearest_neighbours`, `aggr_function` (NumPy function name, default `mean`) | Aggregates the `num_nearest_neighbours` nearest non-NaN gridpoints (great-circle distance); `ValueError` if there is none |
| `constant` | `value` | Fills with a constant (e.g. `0` for precipitation) |

### Computed forcings

These names in `vars` are not read from NetCDF: they are computed from the coordinates and dates.

| Variable | Constant in time | Content |
| --- | --- | --- |
| `sin_lat`, `cos_lat` | yes | Sine and cosine of the latitude (degrees, converted to radians) |
| `sin_lon`, `cos_lon` | yes | Sine and cosine of the longitude (degrees, converted to radians) |
| `sin_julian_day`, `cos_julian_day` | no | Sine and cosine of the day of the year |
| `toa_solar_radiation` | no | Top-of-atmosphere solar radiation |

## anemoi-datasets stores

Stores created with [anemoi-datasets](https://anemoi.readthedocs.io/projects/datasets/) can be used wherever a d4p store is expected. They are opened read-only through an adapter (`deep4production.utils.zarr.AnemoiZarrStore`) that exposes the same arrays and attributes. The format is detected automatically; it can be forced with `format: d4p` or `format: anemoi` in the `predictors`, `predictands`, `input_data` and `forcing_data` blocks, and with `d4p-inspect --format`. Dates listed in the store's `missing_dates` are skipped during training and inference.

## Run directory

Training, inference and explanation share one run directory, `id_dir = <output_dir>/<run_ID>`. Both keys are required in every `train.yaml`, `inference.yaml` and `explain.yaml`. The recipes usually live in the run directory itself, and everything a run generates goes under `outputs/`:

```
<output_dir>/
  <run_ID>/
    train.yaml  inference.yaml  explain.yaml
    outputs/
      models/        # checkpoints: <model_save_name>_best.pt, _epoch<n>.pt, _step<n>.pt
      aux_files/     # caches: graphs (edge_index.pt), residuals, Gamma parameters, ...
      predictions/   # NetCDF written by d4p-downscale
      tracker/       # CSV files and figures of the training tracker
      xai/           # attribution maps written by d4p-explain
      logs/          # train.log
```

| Recipe key | Resolved under |
| --- | --- |
| `model_file` (inference, explanation) | `outputs/models/` |
| `saving_info.file` (inference) | `outputs/predictions/` |
| `saving_info.file` (explanation) | `outputs/xai/` |

To try a variant, create a sibling directory with its own `run_ID`.

## Checklist before training

1. Predictor and predictand stores cover the training and validation years
2. `d4p-inspect` reports the expected number of samples and no unexpected NaNs
3. The store frequency is `1D`
4. `x_shape` and `y_shape` in the model recipe match `(C, H, W)` of the stores
5. Normalizer `path_reference` points to a store with the same variables
