# Datasets

This folder contains the conversion of NetCDF climate data into the d4d Zarr
store (Zarr format 2, layout version 3) read by the rest of the library (`d4d-create` command,
`cli/create.py`).

## Contents

- `dataset.py`: the `DatasetWriter` class. It selects the requested variables and dates
  from one or more NetCDF files, counts and optionally imputes NaNs, and writes the
  data, coordinates, per-channel statistics and metadata with `to_disk`. Values and
  units are copied without conversion. Every variable of `vars` must be in a source
  file, receive at least one value and be on the grid of the first source file;
  variables without a time dimension are repeated at every date (constant fields).

## Store layout

| Array | Shape | Type |
|---|---|---|
| `data` | (T, C, G), chunks (1, C, G) | float32 |
| `dates` | (T,) | datetime64[s] |
| `latitudes`, `longitudes` | (G,) | float64 |
| `mean`, `std`, `min`, `max` | (C,) | float64 |

Regular grids are flattened into a single gridpoint dimension `G = H * W`; `H`
and `W` are stored as group attributes. The array helpers and the statistic names
are shared with the readers in `deep4downscaling/utils/zarr.py`. The full
description of a store is in the documentation (`docs/getting-started/data-conventions.md`).
