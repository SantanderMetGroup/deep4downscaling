# Utilities

This folder contains the helper modules shared by the datasets, trainers, downscalers and command-line tools of `deep4production`. Several of them hold functions that recipes reference by name (resolved with `deep4production.utils.general.get_func_from_string`), so their function and method names are part of the recipe format.

## Contents

- `diagnostics.py`: evaluation diagnostics on xarray DataArrays in physical units. Indices (`Mean`, `P01`, `P02`, `P98`, `P99`, `median`, `R01`, `R20`, `Rx1day`, `SDII`, `P98Wet`, `lag1autocorr`), scores comparing a target and a prediction (`rmse`, `bias`, `biasAbs`, `relbias`, `relbiasAbs`) and power spectral densities (`power_spectral_density`, `radially_averaged_power_spectral_density`). Used by the training tracker and the PSD plots.
- `metrics.py`: training-time streaming metrics computed in the normalized model space every epoch (`StreamingMetric`, `ResidualGap`), configured in `training_params.metrics`, and the helpers `build_metrics`, `summarize` and `check_constraints` used by the trainer.
- `monitors.py`: training monitors, the interface between the trainer and the tracker (`Monitor`, `TrackerMonitor`, `build_monitor`). The trainer calls `on_training_start(epoch_init)` once before the first epoch; `TrackerMonitor` then removes the metric rows and the `epoch_XXXX` folders of the epochs that will be trained again and, after a resume, keeps the diagnostics on the same epochs as an uninterrupted run.
- `tracker.py`: d4p-tracker, the file-based training tracker. Writes loss and metric CSVs and per-epoch figures under `<id_dir>/outputs/tracker/` (`tracker_write_losses`, `tracker_epoch_logs`). `losses.csv` is rewritten every epoch; the `metric_<name>_<var>.csv` files are appended on diagnostic epochs, and `tracker_truncate_metrics` removes their rows with `epoch >= epoch_init` at the start of a run (a run from scratch keeps only the headers); `tracker_remove_epoch_dirs` removes the `epoch_XXXX` folders with `XXXX >= epoch_init`.
- `trans.py`: transformations of xarray objects: standardization, valid-data masks, conversion to numpy (`xarray_to_numpy`) and from predictions back to xarray (`from_pred_to_xarray`), alignment, scaling delta correction and other cleaning helpers.
- `formatting.py`: output formatting applied to the predictions before saving them (`cordex_ml`, CORDEX ML-Benchmark global attributes), selected with `saving_info.formatting.name` in the inference recipes.
- `operators.py`: invertible element-wise operators applied before normalization (`log1p`, `cubic`, `sqrt`), selected by name in the recipes.
- `preprocess.py`: per-sample preprocessing shared by the PyTorch datasets and the downscalers: resolution of the per-channel operators (`build_operator_pipeline`) and reading of one sample with operators and optional reshape to 2D (`read_sample`).
- `imputers.py`: imputers that fill missing gridpoint values (`Imputers`), selected by name in the dataset recipes.
- `temporal.py`: date handling: dates requested in the recipes, mapping of dates to store positions, lagged input pairs and CORDEX temporal chunking of output files.
- `zarr.py`: Zarr I/O for the native d4p store and read-only anemoi-datasets stores (`open_zarr_store`, `zarr_inspect`, `read_statistics`), and the parts of the store format shared by the writers and readers: statistic names (`STATISTICS`), units of a variable without units (`MISSING_UNITS`), layout version (`FORMAT_VERSION`) and the array helpers `create_data_array` and `write_array`.
- `distributed.py`: SLURM-aware DistributedDataParallel helpers (initialization, rank queries, all-reduce, model unwrapping).
- `paths.py`: canonical layout of a run directory (`outputs/models`, `aux_files`, `predictions`, `tracker`, `xai`).
- `general.py`: general helpers: `get_func_from_string`, YAML reading, `check_removed_keys` (rejection of removed recipe keys), grid regularity detection and coordinate conversions.
- `log.py`: logging configuration (`setup_logging`), called only by the command-line entry points. Library modules use `logging.getLogger(__name__)`.
