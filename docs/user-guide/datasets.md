# Datasets

Training and inference read data from d4d Zarr stores, not from NetCDF directly. A store is
built once with `d4d-create` and checked with `d4d-inspect`. Predictors and predictands go to
separate stores; forcings (e.g. orography) are read from the predictand stores.

What the source files must look like and what a store contains (arrays, dtypes, attributes,
statistics, units) is described in [Data conventions](../getting-started/data-conventions.md).

## `d4d-create`

```bash
d4d-create recipe.yaml
```

The command builds a `deep4downscaling.core.datasets.dataset.DatasetWriter` from the recipe
and writes the store with its `to_disk` method. A template is in
`recipes/create_datasets/template.yaml`.

```yaml
date_init: 1961-01-01 12:00:00
date_end: 1980-12-31 12:00:00
freq: 1D

data:
  paths: [path/to/predictands_*.nc, path/to/orog.nc]   # files or glob patterns (with *)
  vars: [pr, tasmax, orog]                             # channel order of the store
  imputer:
    default:
      name: nearest_spatial
      num_nearest_neighbours: 4
      aggr_function: mean
    pr:
      name: constant
      value: 0

output_path: path/to/output.zarr
overwrite: true
```

### Recipe keys

| Key | Required | Default | Meaning |
| --- | --- | --- | --- |
| `date_init` | yes | | First date of the period, parsed with `pandas.to_datetime` |
| `date_end` | yes | | Last date of the period |
| `freq` | yes | | Frequency of the requested dates (`pandas.date_range`). Use `1D`: it is stored as the `frequency` attribute and training and inference only accept `1D` |
| `data.paths` | yes | | NetCDF files or glob patterns. Missing files and patterns without matches are skipped with a warning. The first file sets the grid of the store |
| `data.vars` | yes | | Variables to write, in channel order |
| `data.imputer` | no | none | Per-variable imputer, `{default: {...}, var: {...}}`, each entry `{name: <imputer>, **kwargs}` |
| `output_path` | no | `"./"` (the current directory) | Path of the Zarr store. Always set it |
| `overwrite` | no | `false` | Rebuild the store if it already exists. `true` deletes everything under `output_path` before the new store is written |

`data` accepts only `paths`, `vars` and `imputer`; any other key raises `ValueError`. The
store is built when `output_path` does not exist or is an empty folder, or when
`overwrite: true`. Otherwise the command logs that the store exists and does nothing.

### What the command does

1. **Selects the dates.** Builds the requested dates from `date_init`, `date_end` and `freq`
   and keeps those present in the source files. The number found is logged, as a warning
   when some requested dates are missing.
2. **Reads the grid** from the first source file (see
   [Input NetCDF files](../getting-started/data-conventions.md#input-netcdf-files)).
3. **Checks the recipe and the variables** before anything is written (see [Errors](#errors)).
4. **Writes the variables**: time-dependent variables at the requested dates they hold,
   [constant fields](../getting-started/data-conventions.md#constant-fields) at every date.
   A time axis in the `cftime` no-leap calendar is converted to the standard calendar
   before its dates are matched. Values and units are copied as they are (see
   [Units](../getting-started/data-conventions.md#units)).
5. **Handles the [NaNs](../getting-started/data-conventions.md#nans)**: records them, and
   fills the dynamic ones when an `imputer` is configured.
6. **Computes the [statistics](../getting-started/data-conventions.md#statistics)** of each
   channel, after imputation. The normalizers of training and inference use them.

The result is a store in Zarr format 2, described in
[Data conventions](../getting-started/data-conventions.md#d4d-zarr-store).

### Imputers

Imputers are methods of `deep4downscaling.utils.imputers.Imputers`. Each one returns the
value of one NaN gridpoint at one date.

| Name | Arguments | Value assigned |
| --- | --- | --- |
| `constant` | `value` | `value` |
| `nearest_spatial` | `num_nearest_neighbours`, `aggr_function` (default `mean`) | NumPy function `aggr_function` (`mean`, `median`, ...) of the `num_nearest_neighbours` nearest non-NaN gridpoints, by great-circle distance. Raises `ValueError` if there is none |

When an `imputer` block is present, every variable in `data.vars` takes its own entry or the
`default` entry, so always give a `default`.

### Errors

All errors are `ValueError`. Every one but the imputer error is raised before the store is
written, so an existing store at `output_path` is left as it is.

| Error | Cause | What to do |
| --- | --- | --- |
| `Unknown keys [...] in data; allowed keys are ['vars', 'paths', 'imputer'].` | `data` has another key, for example a `unit_conversion` block of an older recipe | Remove the key. To change units, convert the source files first (see [Units](../getting-started/data-conventions.md#units)) |
| `No source file found for data.paths [...].` | No file of `data.paths` exists and no pattern matches a file | Check `data.paths` and the warnings in the log |
| `None of the ... requested dates (...) is in the source files.` | No date of the period is in any source file | Check `date_init`, `date_end` and the time of day of the source dates |
| `Variables [...] of data.vars are not in any source file.` | A name of `data.vars` is misspelled, or the file that holds it was not found (missing files only give a warning) | Check `data.vars`, `data.paths` and the warnings in the log |
| `Variable '...' in ... has ... gridpoints, but the store grid (from ...) has ....` | The variable is on another grid than the first source file | Interpolate the file to the store grid, or write the variable to another store |
| `Variable '...' in ... has a time dimension of length 1; remove it to use the variable as a constant field.` | A static field (for example orography) is stored with a `time` dimension of length 1, and the store has more than one date | Remove the dimension, e.g. with xarray `ds.squeeze("time", drop=True)` (see [Constant fields](../getting-started/data-conventions.md#constant-fields)) |
| `No values can be written for variables [...]: none of their source files has a date in the requested period (...).` | No date of the files holding the variable is requested: wrong period or time of day | Check `date_init`, `date_end` and their time of day |
| `Cannot impute gridpoint ... with 'nearest_spatial': ...` | A dynamic NaN has no non-NaN gridpoint to take values from. Raised while the store is written | Use the `constant` imputer for that variable |

## `d4d-inspect`

```bash
d4d-inspect path/to/store.zarr [--format auto|d4d|anemoi] [--scan-nans]
```

Prints a report with two sections. `--format` forces the store format; by default it is
detected. `--scan-nans` counts the NaNs by reading the whole `data` array (one date at a
time, skipping the missing dates) instead of using the NaN inventory of the store; it takes
as long as reading the store.

**General information**: first and last date in the store, first and last date requested
at creation, number of samples found out of those requested, latitude and longitude
ranges, grid regularity, dimension names, shape and, if any, the constant fields. Dates that
an anemoi store declares missing are listed. A line states where the NaN columns come from
when it is not the inventory of `d4d-create`: read from the data with `--scan-nans`, or not
recorded in the store (anemoi stores), together with the store's `allow_nans` attribute.

**Variables summary**: one row per variable, in channel order:

| Column | Content |
| --- | --- |
| `Variable` | Variable name |
| `Mean`, `Std`, `Min`, `Max` | [Statistics](../getting-started/data-conventions.md#statistics) of the channel, with 4 decimals |
| `Constant` | `yes` for a constant field, `no` otherwise |
| `Fixed NaN pts` | Number of gridpoints that are NaN at every date; `n/a` when the store has no NaN inventory and `--scan-nans` is not given |
| `Dyn NaN samples` | Number of other NaN values (`[time, gridpoint]` pairs); 0 after imputation; `n/a` as above |
| `Units` | Units of the variable; `NaN` when they are missing or empty |

The shape `[T, C, G]` and the attributes `H` and `W` give the `x_shape` / `y_shape` and
channel numbers of the model recipes.

## anemoi-datasets stores

Every place that opens a store also accepts read-only anemoi-datasets stores (see
[anemoi-datasets stores](../getting-started/data-conventions.md#anemoi-datasets-stores)).
They have no NaN inventory: run `d4d-inspect --scan-nans` on them, and give the inputs a
[`fill_nan`](training.md#missing-values-in-the-inputs) when the predictors have NaNs.

## Limits

- **Daily data only.** Training and inference build the dates from whole years and only
  support the frequency `1D` (`deep4downscaling.utils.temporal`). Other frequencies raise
  `ValueError("Temporal frequency different from daily not implemented.")`.
- **One grid per store.** The grid is read from the first source file.
- **Same variable order across stores.** When a block lists several stores, the channel
  indices are taken from the first one.

## Related

- [Data conventions](../getting-started/data-conventions.md)
- [Workflow](workflow.md)
- [Datasets API](../api/core/datasets.md)
- [Utilities API](../api/utils.md)
