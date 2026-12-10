# Data conventions

`deep4downscaling` works in two stages: `d4d-create` converts NetCDF files into Zarr stores, and every other command (`d4d-train`, `d4d-downscale`, `d4d-explain`) reads only Zarr stores. This page is the reference of what the NetCDF input must look like, what a store contains and the layout of a run directory. How to build and check a store is in [Datasets](../user-guide/datasets.md).

## Input NetCDF files

| Requirement | Details |
| --- | --- |
| Format | NetCDF readable by `xarray.open_dataset`. `data.paths` accepts file names and glob patterns (`*`); missing files and patterns without matches are skipped with a warning. |
| Time dimension | Time-dependent variables have a `time` dimension. A variable without `time` is a [constant field](#constant-fields). A time axis in the `cftime` no-leap calendar is converted to the standard calendar before its dates are matched. |
| Spatial dimensions | One of: `y`, `x` (projected regular grid); `lat`, `lon` (regular latitude-longitude grid); or a single `point` dimension (stations or unstructured grids). |
| Coordinates | `lat` and `lon` coordinates are required: 1D for `lat`/`lon` grids, defined on `(y, x)` for projected grids, and along `point` for unstructured data. |
| Grid | The grid of the store is read from the first file. Every variable must have the same number of gridpoints, otherwise `d4d-create` raises `ValueError`. Only the number of gridpoints is checked, not the coordinates. |
| Frequency | Daily only. Set `freq: 1D` in the recipe: training and inference only accept stores whose `frequency` attribute is `1D`. |
| Dates | `date_init`, `date_end` and `freq` build the requested dates with `pandas.date_range`. Only requested dates present in the files are written, so the time of day must match the time stamps of the files (e.g. `12:00:00` for daily means stamped at noon). The number of samples found is logged and stored. |
| Variables | `data.vars` lists the variables to write, in channel order. Names are matched against the data variables of each file. A variable can be split over several files (e.g. one file per year), and a file can hold several variables. |
| Units | The `units` attribute of each variable is copied as it is; values are not converted. See [Units](#units). |

## d4d Zarr store

`d4d-create` writes a store in Zarr format 2 with zarr-python 2, with store layout version 3 (`format_version: 3`). Regular grids are flattened into a single gridpoint dimension `G = H * W`, with `H` and `W` stored as attributes. `T` is the number of dates written and `C` the number of variables (channels).

### Arrays

| Array | Shape | Dimension names | dtype | Content |
| --- | --- | --- | --- | --- |
| `data` | `(T, C, G)` | `time`, `variable`, `gridpoint` | float32 | Values, one channel per variable, NaN where missing |
| `dates` | `(T,)` | `time` | datetime64[s] | Dates of the samples |
| `latitudes`, `longitudes` | `(G,)` | `gridpoint` | float64 | Coordinates of each gridpoint |
| `mean`, `std`, `min`, `max` | `(C,)` | `variable` | float64 | Per-channel [statistics](#statistics) |

`data` is chunked by date (one `(1, C, G)` chunk per date); the other arrays are a single chunk. Every array is compressed with Blosc (zstd, level 5). The dimension names of each array are stored in its `_ARRAY_DIMENSIONS` attribute, where xarray reads them.

### Attributes

| Attribute | Content |
| --- | --- |
| `format_version` | Layout version of the store, `3` (`2` in stores written by earlier versions, see [Zarr format and older stores](#zarr-format-and-older-stores)). It is not the Zarr format, which is always 2 |
| `variables` | `{name: channel index}`, in the order of `data.vars` |
| `units` | `{name: units}`, the `units` attribute of each source variable; `"NaN"` when it is missing or empty |
| `frequency` | Value of `freq` (e.g. `1D`) |
| `shape`, `name_dims` | `[T, C, G]` and `["time", "variable", "gridpoint"]` |
| `is_regular`, `H`, `W` | Whether the grid is regular; `H` and `W` only for regular grids |
| `variables_metadata` | Per variable: `{"constant_in_time": true or false}` |
| `constant_fields` | Sorted names of the variables constant in time |
| `idx_fixed_nan` | Per variable: gridpoints that are NaN at every date (e.g. sea points) |
| `idx_dynamic_nan` | Per variable: `[time, gridpoint]` pairs of the other NaNs; empty after imputation |
| `date_init_yaml`, `date_end_yaml`, `num_samples_yaml` | Requested period and its number of dates |
| `num_samples` | Number of dates actually written |

### Statistics

The statistics arrays are `mean`, `std`, `min` and `max`; their names are defined once in `deep4downscaling.utils.zarr.STATISTICS`. Each holds one value per channel, in the order of `variables`. They are computed over every date and gridpoint of the channel, ignoring NaNs, after imputation. `std` is Bessel-corrected (divided by `n - 1`; the ResDiff residual cache stores the population standard deviation, divided by `n`). `min` and `max` are the float32 extremes of `data`, stored as float64. The normalizers of training and inference take their constants from these arrays.

Read the statistics of one variable with `read_statistics`, which works for every store `open_zarr_store` opens:

```python
from deep4downscaling.utils.zarr import open_zarr_store, read_statistics

store = open_zarr_store("path/to/store.zarr")
stats = read_statistics(store, "tasmax")   # {"mean": ..., "std": ..., "min": ..., "max": ...}
```

The values are Python floats. The other arrays are read directly, e.g. `store["data"][0]` (the `(C, G)` values of the first date) or `store["dates"][:]`.

### Units

The library never converts units. `d4d-create` copies the values and the `units` attribute of each source variable as they are (the attribute is taken from the first file that holds the variable), and the predictions of `d4d-downscale` are in the units of the predictand store the model was trained on.

To work in other units, convert the source NetCDF before `d4d-create`, for example with CDO or xarray:

```python
import xarray as xr

ds = xr.open_dataset("path/to/tasmax.nc")
ds["tasmax"] = ds["tasmax"] - 273.15
ds["tasmax"].attrs["units"] = "degC"
ds.to_netcdf("path/to/tasmax_degC.nc")
```

A variable without a `units` attribute, or with an empty one, is stored with units `"NaN"` (`deep4downscaling.utils.zarr.MISSING_UNITS`), and `d4d-create` logs one warning for it. `d4d-inspect` shows `NaN` for such a variable.

### Constant fields

A variable without a `time` dimension (e.g. orography or a land-sea mask) is a constant field. It is repeated at every date of the store, `variables_metadata[name]["constant_in_time"]` is `true` and it is listed in `constant_fields`. It can be in its own file or share one with other variables, at any position of `data.paths`. Like any channel of a predictand store, it can be used as a forcing (see [Training](../user-guide/training.md#predictor-predictand-and-forcing-blocks)).

A constant field must:

- have no `time` dimension. A `time` dimension of length 1 raises `ValueError` (when the store has more than one date). Remove it first with xarray: `ds = ds.squeeze("time", drop=True)`;
- have the same number of gridpoints as the store grid, otherwise `d4d-create` raises `ValueError`.

### NaNs

`d4d-create` sorts the NaNs of `data` into two groups:

- **Fixed NaNs**: gridpoints that are NaN at every date (e.g. sea points of a land-only variable). They are listed in `idx_fixed_nan` and stay NaN.
- **Dynamic NaNs**: every other NaN, listed as `[time, gridpoint]` pairs in `idx_dynamic_nan`. With an `imputer` block in the recipe (see [Imputers](../user-guide/datasets.md#imputers)) they are filled after writing and before the statistics are computed, and `idx_dynamic_nan` is then empty.

### Zarr format and older stores

Stores are written in Zarr format 2 by zarr-python 2 (`zarr<=2.18.7`); zarr-python 3 is not supported. `format_version` is the layout version of the d4d store, not the Zarr format. `open_zarr_store` (used by every command) reads:

| Store | How it is recognised | Differences |
| --- | --- | --- |
| d4d, layout version 3 | `format_version: 3` | None |
| d4d, layout version 2 (written by earlier versions of the library) | `format_version: 2` | Statistics and coordinates in float32; units `"N/A"` when missing (shown as `NaN` by `d4d-inspect`) |
| anemoi-datasets | No `format_version`; anemoi attributes or arrays (e.g. `name_to_index`, `stdev`) | See [anemoi-datasets stores](#anemoi-datasets-stores) |

All of them are Zarr format 2. Existing stores do not need to be rebuilt.

To write a compatible store from your own code, use the helpers of `deep4downscaling.utils.zarr` that `d4d-create` uses. `create_data_array(group, shape)` creates the empty float32 `data` array of shape `(T, C, G)`, with the chunks, compression and dimension names above; fill it by date. `write_array(group, name, values, dimension_name)` writes each 1D array (`dates`, `latitudes`, `longitudes` and the statistics), keeping the dtype of `values`, with `dimension_name` `"time"`, `"gridpoint"` or `"variable"`. Then set the [attributes](#attributes), with `format_version` set to `FORMAT_VERSION`.

## anemoi-datasets stores

Stores created with [anemoi-datasets](https://anemoi.readthedocs.io/projects/datasets/) can be used wherever a d4d store is expected. They are opened read-only through an adapter (`deep4downscaling.utils.zarr.AnemoiZarrStore`) that exposes the same arrays and attributes (`std`, `min` and `max` are the anemoi `stdev`, `minimum` and `maximum`; units come from `variables_metadata`, `"NaN"` when missing). The format is detected automatically; it can be forced with `format: d4d` or `format: anemoi` in the `predictors`, `predictands`, `input_data` and `forcing_data` blocks, and with `d4d-inspect --format`. Dates listed in the store's `missing_dates` are skipped during training and inference.

anemoi stores have no NaN inventory (`idx_fixed_nan`, `idx_dynamic_nan`), and the adapter does not invent one: `d4d-inspect` shows `n/a` in its NaN columns and the store's `allow_nans` attribute, and `d4d-inspect --scan-nans` counts the NaNs from the data. A store built with `allow_nans: true` can hold NaNs; in the predictors they need a [`fill_nan`](../user-guide/training.md#missing-values-in-the-inputs). Without the inventory, the gridpoints of an anemoi **predictand** store that never have data are not known to the training, so predictions are only masked there when inference is given a `template`.

## Run directory

Training, inference and explanation share one run directory, `id_dir = <output_dir>/<run_ID>`. Both keys are required in every `train.yaml`, `inference.yaml` and `explain.yaml`. The recipes usually live in the run directory itself, and everything a run generates goes under `outputs/`:

```
<output_dir>/
  <run_ID>/
    train.yaml  inference.yaml  explain.yaml
    outputs/
      models/        # checkpoints: <model_save_name>_best.pt, _epoch<n>.pt, _step<n>.pt
      aux_files/     # caches: residuals, Gamma parameters, ...
      predictions/   # NetCDF written by d4d-downscale
      tracker/       # CSV files and figures of the training tracker
      xai/           # attribution maps written by d4d-explain
      logs/          # train.log
```

| Recipe key | Resolved under |
| --- | --- |
| `model_file` (inference, explanation) | `outputs/models/` |
| `saving_info.file`, `saving_info.prefix` (inference) | `outputs/predictions/` |
| `saving_info.file` (explanation) | `outputs/xai/` |

A relative `saving_info.file` or `saving_info.prefix` may contain folders and is resolved
under the folder above; an absolute path is used as it is.

To try a variant, create a sibling directory with its own `run_ID`.

## Checklist before training

1. Predictor and predictand stores cover the training and validation years
2. `d4d-inspect` reports the expected number of samples and no unexpected NaNs
3. The store frequency is `1D`
4. `x_shape` and `y_shape` in the model recipe match `(C, H, W)` of the stores
5. Normalizer `path_reference` points to a store with the same variables
