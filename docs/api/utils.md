# utils

Helper modules shared by the datasets, trainers, downscalers and commands. Several hold functions or methods that recipes reference by name (diagnostics, operators, imputers, unit conversions, formatting), so those names are part of the recipe format.

| Module | Content |
| --- | --- |
| `zarr` | Zarr I/O for d4p stores and read-only anemoi-datasets stores |
| `temporal` | Dates requested in recipes, date-to-sample mapping, lagged pairs, CORDEX time chunks |
| `trans` | Transformations of xarray objects |
| `forcings` | Analytical forcings computed at store creation |
| `imputers` | NaN imputers for `d4p-create` |
| `units` | Unit conversions for `d4p-create` and `d4p-downscale` |
| `operators` | Invertible element-wise operators applied before normalization |
| `preprocess` | Per-sample reading and operator pipeline shared by datasets and downscalers |
| `formatting` | Output formatting of predictions |
| `diagnostics` | Evaluation indices and scores used by the tracker |
| `metrics` | Streaming metrics computed during training |
| `monitors` | Interface between the trainer and the tracker |
| `tracker` | File-based training tracker |
| `distributed` | DistributedDataParallel helpers |
| `paths` | Layout of a run directory |
| `log` | Logging configuration for entry points |
| `general` | Dynamic imports, YAML reading, grid helpers |

::: deep4production.utils.zarr

::: deep4production.utils.temporal

::: deep4production.utils.trans

::: deep4production.utils.forcings

::: deep4production.utils.imputers

::: deep4production.utils.units

::: deep4production.utils.operators

::: deep4production.utils.preprocess

::: deep4production.utils.formatting

::: deep4production.utils.diagnostics

::: deep4production.utils.metrics

::: deep4production.utils.monitors

::: deep4production.utils.tracker

::: deep4production.utils.distributed

::: deep4production.utils.paths

::: deep4production.utils.log

::: deep4production.utils.general
