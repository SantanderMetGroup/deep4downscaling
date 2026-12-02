# cli

The console commands are registered in `pyproject.toml` and each one calls the `main` function of a module in `deep4production.cli`. All commands except `d4p-inspect` take the path of a YAML recipe as their only argument.

| Command | Entry point | Usage | Writes |
| --- | --- | --- | --- |
| `d4p-create` | `deep4production.cli.create:main` | `d4p-create recipe.yaml` | Zarr store at `output_path` |
| `d4p-inspect` | `deep4production.cli.inspect:main` | `d4p-inspect store.zarr [--format {auto,d4p,anemoi}]` | Report on standard output |
| `d4p-train` | `deep4production.cli.train:main` | `d4p-train train.yaml` | `<output_dir>/<run_ID>/outputs/{models,aux_files,tracker,logs}` |
| `d4p-downscale` | `deep4production.cli.downscale:main` | `d4p-downscale inference.yaml` | `<output_dir>/<run_ID>/outputs/predictions/` |
| `d4p-explain` | `deep4production.cli.explain:main` | `d4p-explain explain.yaml` | `<output_dir>/<run_ID>/outputs/xai/` |

## Recipe keys

| Command | Required | Optional |
| --- | --- | --- |
| `d4p-create` | `date_init`, `date_end`, `freq`, `data` | `output_path` (default `./`), `overwrite` (default false) |
| `d4p-train` | `run_ID`, `output_dir`, `data`, `dataloader`, `model_info` | `overwrite`, `d4p_trainer`, `d4p_pydataset`, `tracker`, `hardware` |
| `d4p-downscale` | `run_ID`, `output_dir`, `input_data`, `ensemble_size`, `model_file`, `saving_info` | `d4p_downscaler`, `inference_params`, `forcing_data`, `physical_bounds`, `normalizer_x`, `normalizer_y`, `normalizer_f` |
| `d4p-explain` | `run_ID`, `output_dir`, `input_data`, `model_file`, `saving_info` | `d4p_explainer`, `explain_params`, `ensemble_size` (default 1), `forcing_data` |

`d4p_trainer`, `d4p_pydataset`, `d4p_downscaler` and `d4p_explainer` select a class by `module` and `name`, with optional `kwargs`. Without them the base classes `Trainer`, `PyDataset`, `Downscaler` and `Explainer` are used. A training recipe with an `Mlflow` block is rejected; use the `tracker` block. A recipe with a non-empty `graph` key (graph models were removed) or `unit_conversion` key (units are not converted) is rejected with `ValueError` by `d4p-train`, `d4p-downscale` and `d4p-explain` (`deep4production.utils.general.check_removed_keys`); an empty `graph:` or `unit_conversion:` line is accepted.

## Logging

Every command except `d4p-inspect` configures logging with `deep4production.utils.log.setup_logging`. The level is read from the `D4P_LOG_LEVEL` environment variable (default `INFO`):

```bash
D4P_LOG_LEVEL=DEBUG d4p-train train.yaml
```

## Modules

::: deep4production.cli.create

::: deep4production.cli.inspect

::: deep4production.cli.train

::: deep4production.cli.downscale

::: deep4production.cli.explain
