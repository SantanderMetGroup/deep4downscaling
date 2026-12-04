# Command-line interface

This folder contains the console scripts of `deep4downscaling`, registered in `pyproject.toml`. Each one is a `main()` function; all except `d4d-inspect` take the path of a YAML recipe as their only argument. The log level is set with the environment variable `D4D_LOG_LEVEL` (default `INFO`).

## Contents

- `create.py` (`d4d-create recipe.yaml`): builds a d4d dataset (Zarr store) from the recipe keys `date_init`, `date_end`, `freq` and `data`, and writes it to `output_path`. An existing store is kept unless `overwrite: true`.
- `inspect.py` (`d4d-inspect store.zarr [--format auto|d4d|anemoi]`): prints the metadata and statistics of a d4d or anemoi-datasets Zarr store.
- `train.py` (`d4d-train recipe.yaml`): trains a model in the run directory `output_dir/run_ID`, optionally on several GPUs/nodes and with the training tracker. Checkpoints go to `outputs/models/` (`<model_save_name>_best.pt`, `_epoch<N>.pt`, `_step<N>.pt`). If a checkpoint of the model already exists, training is skipped unless `overwrite: true` is set or `model_info.saving_params.resume_checkpoint` is given (resume).
- `downscale.py` (`d4d-downscale recipe.yaml`): downscales new input data with a trained model of the run directory `output_dir/run_ID` and writes the predictions under `outputs/predictions/` (or to the absolute path given in `saving_info`).
- `explain.py` (`d4d-explain recipe.yaml`): computes gradient-based input attribution maps of a trained model of the run directory `output_dir/run_ID` and writes them to `outputs/xai/` (or to the absolute path given in `saving_info.file`).

`d4d-train`, `d4d-downscale` and `d4d-explain` reject a recipe in which a removed top-level key (`graph`, `unit_conversion` or one of the `d4p_*` keys of deep4production, now `d4d_*`) has a non-empty value: they raise `ValueError` right after reading the recipe (`deep4downscaling.utils.general.check_removed_keys`). An absent or empty key is accepted.

The layout of a run directory is defined in `deep4downscaling/utils/paths.py`.
