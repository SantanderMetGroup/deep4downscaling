# Datasets

Training and inference read data from d4p Zarr stores, not from NetCDF directly. A store is
built once with `d4p-create` and checked with `d4p-inspect`. Predictors and predictands go to
separate stores; forcings (orography, analytical fields) are read from the predictand
stores.

## `d4p-create`

```bash
d4p-create recipe.yaml
```

The command builds a `deep4production.core.datasets.dataset.DatasetWriter` from the recipe
and writes the store with its `to_disk` method. A template is in
`recipes/create_datasets/template.yaml`.

```yaml
date_init: 1961-01-01 12:00:00
date_end: 1980-12-31 12:00:00
freq: 1D

data:
  paths: [path/to/predictors_1961-1980.nc]   # files or glob patterns (with *)
  vars: [pr, tasmax, orog, sin_julian_day]   # channel order of the store
  unit_conversion:
    pr:
      name: flux_to_mm_day
    tasmax:
      name: kelvin_to_celsius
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
| `data.paths` | yes | | NetCDF files or glob patterns. Missing files and patterns without matches are skipped with a warning |
| `data.vars` | yes | | Variables to write, in channel order. NetCDF variables and computed forcings can be mixed |
| `data.unit_conversion` | no | none | Per-variable conversion, `{var: {name: <conversion>, **kwargs}}` |
| `data.imputer` | no | none | Per-variable imputer, `{default: {...}, var: {...}}`, each entry `{name: <imputer>, **kwargs}` |
| `output_path` | no | `"./"` | Path of the Zarr store |
| `overwrite` | no | `false` | Rebuild the store if it already exists |

The store is built when `output_path` does not exist or is an empty folder, or when
`overwrite: true`. Otherwise the command logs that the store exists and does nothing.

### What the command does

1. **Selects the dates.** Builds the requested dates from `date_init`, `date_end` and `freq`
   and keeps those present in the source files. The number of samples found is logged (as a
   warning when some requested dates are missing). `cftime` no-leap calendars are converted
   to the standard calendar.
2. **Reads the grid** from the first source file. Spatial dimensions are `(y, x)`,
   `(lat, lon)` or a single `point` dimension for unstructured grids. Regular grids are
   flattened to one gridpoint dimension `G = H * W`; `H` and `W` are stored as attributes.
   All files must share this grid.
3. **Writes the variables.** Time-dependent variables are written for the dates they hold.
   Variables without a time dimension (for example orography) are repeated at every time
   step and listed as constant fields. Unit conversions are applied before writing, and the
   new units are recorded in the `units` attribute.
4. **Computes the forcings** listed in `data.vars` (see below).
5. **Handles NaNs.** Gridpoints that are NaN at every time step (for example a land-sea mask)
   are *fixed* NaNs and are only recorded. The other NaNs are *dynamic* NaNs; they are
   imputed when an `imputer` is configured, and recorded otherwise.
6. **Computes statistics.** Per-channel NaN-aware mean, standard deviation
   (Bessel-corrected), minimum and maximum, after unit conversion and imputation. The
   normalizers of training and inference use these values.

### Computed forcings

These names in `data.vars` are not read from NetCDF; they are computed from the grid and the
dates.

| Name | Content | Constant in time |
| --- | --- | --- |
| `sin_lat`, `cos_lat` | Sine and cosine of the latitude (degrees, converted to radians) | yes |
| `sin_lon`, `cos_lon` | Sine and cosine of the longitude (degrees, converted to radians) | yes |
| `sin_julian_day`, `cos_julian_day` | Sine and cosine of the day of the year | no |
| `toa_solar_radiation` | Top-of-atmosphere solar radiation | no |

### Imputers

Imputers are methods of `deep4production.utils.imputers.Imputers`. Each one returns the
value of one NaN gridpoint at one time step.

| Name | Arguments | Value assigned |
| --- | --- | --- |
| `constant` | `value` | `value` |
| `nearest_spatial` | `num_nearest_neighbours`, `aggr_function` (default `mean`) | NumPy function `aggr_function` (`mean`, `median`, ...) of the `num_nearest_neighbours` nearest non-NaN gridpoints, by great-circle distance. Raises `ValueError` if there is none |

When an `imputer` block is present, every variable in `data.vars` takes its own entry or the
`default` entry, so always give a `default`.

### Unit conversions

Unit conversions are methods of `deep4production.utils.units.UnitConverter`. The same names
are used by `unit_conversion` in the [inference recipe](inference.md#post-processing).

| Name | Arguments | Conversion | Units written |
| --- | --- | --- | --- |
| `kelvin_to_celsius` | | `x - 273.15` | `degC` |
| `celsius_to_kelvin` | | `x + 273.15` | `K` |
| `flux_to_mm_day` | | `x * 86400` (kg m-2 s-1 to mm/day, assuming 1 kg m-2 = 1 mm) | `mm/day` |
| `mm_day_to_flux` | | `x / 86400` | `kg m-2 s-1` |
| `pa_to_hpa` | | `x / 100` | `hPa` |
| `hpa_to_pa` | | `x * 100` | `Pa` |
| `m_to_mm` | | `x * 1000` | `mm` |
| `affine` | `scale` (1.0), `offset` (0.0), `units` (`"N/A"`) | `x * scale + offset` | `units` |

### Store layout

| Array | Shape | Type |
| --- | --- | --- |
| `data` | `(T, C, G)`, chunks `(1, C, G)` | float32 |
| `dates` | `(T,)` | datetime64[s] |
| `latitudes`, `longitudes` | `(G,)` | float32 |
| `mean`, `std`, `min`, `max` | `(C,)` | float32 |

Group attributes: `format_version` (2), `variables` (`{name: channel index}`), `units`,
`frequency`, `shape`, `is_regular`, `H` and `W` (regular grids), `constant_fields`,
`variables_metadata`, `idx_fixed_nan`, `idx_dynamic_nan`, `date_init_yaml`,
`date_end_yaml`, `num_samples`, `num_samples_yaml` and `name_dims`.

## `d4p-inspect`

```bash
d4p-inspect path/to/store.zarr [--format auto|d4p|anemoi]
```

Prints a report with two sections:

- **General information**: first and last date in the store and requested at creation,
  number of samples found, latitude and longitude ranges, grid regularity, dimension names,
  shape and constant fields. Dates that an anemoi store declares missing are listed.
- **Variables summary**: one row per channel with mean, std, min, max, whether it is
  constant in time or computed, the number of fixed-NaN gridpoints and dynamic-NaN samples,
  and the units.

The shape `[T, C, G]` and the attributes `H` and `W` give the `x_shape` / `y_shape` and
channel numbers of the model recipes. `--format` forces the store format; by default it is
detected.

## anemoi-datasets stores

Every place that opens a store (training blocks, `input_data`, `forcing_data`,
`d4p-inspect`) also accepts read-only anemoi-datasets stores. The optional `format` key of a
block (`d4p`, `anemoi` or `auto`, default `auto`) selects the reader. Dates that the store
declares in `missing_dates` are dropped from training and inference.

## Limits

- **Daily data only.** Training and inference build the dates from whole years and only
  support the frequency `1D` (`deep4production.utils.temporal`). Other frequencies raise
  `ValueError("Temporal frequency different from daily not implemented.")`.
- **One grid per store.** The grid is read from the first source file.
- **Same variable order across stores.** When a block lists several stores, the channel
  indices are taken from the first one.

## Related

- [Workflow](workflow.md)
- [Datasets API](../api/core/datasets.md)
- [Utilities API](../api/utils.md)
