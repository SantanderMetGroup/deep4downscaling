# utils

Helper modules shared by the datasets, trainers, downscalers and commands. Several hold functions or methods that recipes reference by name (diagnostics, operators, imputers, formatting), so those names are part of the recipe format.

| Module | Content |
| --- | --- |
| `zarr` | Zarr I/O for d4d stores and read-only anemoi-datasets stores; store format (statistic names, missing units, layout version) |
| `temporal` | Dates requested in recipes, date-to-sample mapping, lagged pairs, CORDEX time chunks |
| `trans` | Transformations of xarray objects |
| `imputers` | NaN imputers for `d4d-create` |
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
| `general` | Dynamic imports, YAML reading, removed recipe keys, grid helpers |

::: deep4downscaling.utils.zarr

::: deep4downscaling.utils.temporal

::: deep4downscaling.utils.trans

::: deep4downscaling.utils.imputers

::: deep4downscaling.utils.operators

::: deep4downscaling.utils.preprocess

::: deep4downscaling.utils.formatting

::: deep4downscaling.utils.diagnostics

::: deep4downscaling.utils.metrics

::: deep4downscaling.utils.monitors

::: deep4downscaling.utils.tracker

::: deep4downscaling.utils.distributed

::: deep4downscaling.utils.paths

::: deep4downscaling.utils.log

::: deep4downscaling.utils.general
