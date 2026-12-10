# cli

The console commands are registered in `pyproject.toml` and each one calls the `main` function of a module in `deep4downscaling.cli`. All commands except `d4d-inspect` take the path of a YAML recipe as their only argument.

| Command | Entry point | Usage | Writes |
| --- | --- | --- | --- |
| `d4d-create` | `deep4downscaling.cli.create:main` | `d4d-create recipe.yaml` | Zarr store at `output_path` |
| `d4d-inspect` | `deep4downscaling.cli.inspect:main` | `d4d-inspect store.zarr [--format {auto,d4d,anemoi}] [--scan-nans]` | Report on standard output |
| `d4d-train` | `deep4downscaling.cli.train:main` | `d4d-train train.yaml` | `<output_dir>/<run_ID>/outputs/{models,aux_files,tracker,logs}` |
| `d4d-downscale` | `deep4downscaling.cli.downscale:main` | `d4d-downscale inference.yaml` | `<output_dir>/<run_ID>/outputs/predictions/` |
| `d4d-explain` | `deep4downscaling.cli.explain:main` | `d4d-explain explain.yaml` | `<output_dir>/<run_ID>/outputs/xai/` |

## Recipe keys

| Command | Required | Optional |
| --- | --- | --- |
| `d4d-create` | `date_init`, `date_end`, `freq`, `data` | `output_path` (default `./`), `overwrite` (default false) |
| `d4d-train` | `run_ID`, `output_dir`, `data`, `dataloader`, `model_info` | `overwrite`, `d4d_trainer`, `d4d_pydataset`, `tracker` |
| `d4d-downscale` | `run_ID`, `output_dir`, `input_data`, `ensemble_size`, `model_file`, `saving_info` | `d4d_downscaler`, `inference_params`, `forcing_data`, `physical_bounds`, `normalizer_x`, `normalizer_y`, `normalizer_f` |
| `d4d-explain` | `run_ID`, `output_dir`, `input_data`, `model_file`, `saving_info` | `d4d_explainer`, `explain_params`, `ensemble_size` (default 1), `forcing_data` |

`d4d_trainer`, `d4d_pydataset`, `d4d_downscaler` and `d4d_explainer` select a class by `module` and `name`, with optional `kwargs`. Without them the base classes `Trainer`, `PyDataset`, `Downscaler` and `Explainer` are used. A training recipe with an `Mlflow` block is rejected; use the `tracker` block. A recipe with a non-empty `graph` key (graph models were removed) or `unit_conversion` key (units are not converted) is rejected with `ValueError` by `d4d-train`, `d4d-downscale` and `d4d-explain` (`deep4downscaling.utils.general.check_removed_keys`); an empty `graph:` or `unit_conversion:` line is accepted.

## Logging

Every command except `d4d-inspect` configures logging with `deep4downscaling.utils.log.setup_logging`. The level is read from the `D4D_LOG_LEVEL` environment variable (default `INFO`):

```bash
D4D_LOG_LEVEL=DEBUG d4d-train train.yaml
```

## Modules

::: deep4downscaling.cli.create

::: deep4downscaling.cli.inspect

::: deep4downscaling.cli.train

::: deep4downscaling.cli.downscale

::: deep4downscaling.cli.explain
