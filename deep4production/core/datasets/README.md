# Datasets

This folder contains the conversion of NetCDF climate data into the d4p Zarr v2
store read by the rest of the library (`d4p-create` command, `cli/create.py`).

## Contents

- `dataset.py`: the `DatasetWriter` class. It selects the requested variables and dates
  from one or more NetCDF files, applies optional unit conversions, adds the
  analytical forcings (`sin_lat`, `cos_lat`, `sin_lon`, `cos_lon`,
  `sin_julian_day`, `cos_julian_day`, `toa_solar_radiation`), counts and
  optionally imputes NaNs, and writes the data, coordinates, per-channel
  statistics and metadata with `to_disk`.

## Store layout

| Array | Shape | Type |
|---|---|---|
| `data` | (T, C, G), chunks (1, C, G) | float32 |
| `dates` | (T,) | datetime64[s] |
| `latitudes`, `longitudes` | (G,) | float32 |
| `mean`, `std`, `min`, `max` | (C,) | float32 |

Regular grids are flattened into a single gridpoint dimension `G = H * W`; `H`
and `W` are stored as group attributes.
