# Migration guide

This page lists what changed in the clean-up of `deep4production` and how to update existing recipes and code.

| Change | Action needed |
| --- | --- |
| Classes and model modules renamed | Update `module:` / `name:` values in recipes and imports in code |
| MLflow removed | Replace the `Mlflow:` block with a `tracker:` block |
| Licence changed from GPL-3.0 to MIT | None |
| Checkpoints | None: checkpoints written before the rename still load |
| Unit conversion removed | Remove `data.unit_conversion` from dataset recipes and `unit_conversion` from inference recipes; convert the source files instead (see [Unit conversion](#unit-conversion)) |
| Store layout version 3 (float64 statistics and coordinates, `NaN` units), still Zarr format 2 | None: existing stores still load |
| Training, inference, dataset and dependency behaviour | See [Behaviour changes](#behaviour-changes); the computed variables (`sin_lat`, ...) were removed from `d4p-create` |

## Renamed names

Recipe **keys** do not change (`run_ID`, `output_dir`, `d4p_trainer`, `d4p_pydataset`, `d4p_downscaler`, `d4p_explainer`, `model_info`, ...). Only the `module:` and `name:` **values** below change.

| What | Old | New |
| --- | --- | --- |
| Dataset writer class | `core.datasets.dataset` : `dataset` | same module : `DatasetWriter` |
| Training dataset class | `core.pydatasets.pydataset` : `pydataset` | same module : `PyDataset` |
| ResDiff training dataset | `core.pydatasets.pydataset_resdiff` : `pydataset_custom` | same module : `ResDiffPyDataset` |
| Base trainer | `core.trainers.trainer` : `trainer` | same module : `Trainer` |
| DeepESD trainer | `core.trainers.trainer_deepesd` : `trainer_custom` | same module : `DeepESDTrainer` |
| SongUNet trainer | `core.trainers.trainer_song_unet_det` : `trainer_custom` | same module : `SongUNetDetTrainer` |
| GNN4CD trainer | `core.trainers.trainer_gnn4cd` : `trainer_custom` | same module : `GNN4CDTrainer` |
| CPMGEM trainer | `core.trainers.trainer_cpmgem` : `trainer_custom` | same module : `CPMGEMTrainer` |
| ResDiff trainer | `core.trainers.trainer_resdiff` : `trainer_custom` | same module : `ResDiffTrainer` |
| Base downscaler | `core.downscalers.downscaler` : `downscaler` | same module : `Downscaler` |
| SongUNet downscaler | `core.downscalers.downscaler_song_unet_det` : `downscaler_custom` | same module : `SongUNetDetDownscaler` |
| GNN4CD downscaler | `core.downscalers.downscaler_gnn4cd` : `downscaler_custom` | same module : `GNN4CDDownscaler` |
| CPMGEM downscaler | `core.downscalers.downscaler_cpmgem` : `downscaler_custom` | same module : `CPMGEMDownscaler` |
| ResDiff downscaler | `core.downscalers.downscaler_resdiff` : `downscaler_custom` | same module : `ResDiffDownscaler` |
| DeepESD model | `deep.models.cnn.DeepESD` : `DeepESD` | `deep.models.cnn.deepesd` : `DeepESD` |
| U-Net model | `deep.models.unet.abad_unet` : `abad_unet` | `deep.models.unet.unet` : `UNet` |
| GNN4CD model and graph | `deep.models.gnn.GNN4CD` : `GNN4CD`, `build_graph` | `deep.models.gnn.gnn4cd` : `GNN4CD`, `build_graph` |
| Imputers class | `utils.imputers` : `d4dimputers` | same module : `Imputers` |
| Downscaler method | `graphPredict` | `graph_predict` |

All module paths start with `deep4production.`.

### Unchanged

| Kind | Names |
| --- | --- |
| Explainers | `Explainer`, `ExplainerSongUNetDet` |
| Models | `SMHICNN` (`cnn.smhi_cnn`), `SongUNet` (`unet.song_unet`), `build_edm_model`, `EDMPrecond` (`diffusion.edm_precond`) |
| Losses | Every class in `deep4production.deep.loss` |
| Diagnostics and indices | `rmse`, `bias`, `relbias`, `Mean`, `P98`, `R01`, `SDII`, ... |
| Operators | `log1p`, `cubic`, `sqrt` |
| Imputers | `nearest_spatial`, `constant` |
| Normalizer methods | `none`, `mean_std`, `std`, `max`, `minmax_neg1_1` |
| Console commands | `d4p-create`, `d4p-inspect`, `d4p-train`, `d4p-downscale`, `d4p-explain` |

## Updating recipes

Search your recipes for the old values and replace them. Recipes that use the default classes (no `d4p_trainer`, `d4p_pydataset` or `d4p_downscaler` block) only need the model change.

### Trainer

Before:

```yaml
d4p_trainer:
  name: trainer_custom
  module: deep4production.core.trainers.trainer_song_unet_det
```

After:

```yaml
d4p_trainer:
  name: SongUNetDetTrainer
  module: deep4production.core.trainers.trainer_song_unet_det
```

The same applies to `d4p_downscaler` (e.g. `downscaler_custom` to `SongUNetDetDownscaler`) and `d4p_pydataset` (`pydataset_custom` to `ResDiffPyDataset`).

### Model

Before:

```yaml
model_info:
  model_params:
    name: DeepESD
    module: deep4production.deep.models.cnn.DeepESD
    kwargs:
      x_shape: [15, 16, 16]
      y_shape: [1, 128, 128]
```

After:

```yaml
model_info:
  model_params:
    name: DeepESD
    module: deep4production.deep.models.cnn.deepesd
    kwargs:
      x_shape: [15, 16, 16]
      y_shape: [1, 128, 128]
```

For GNN4CD, change `deep4production.deep.models.gnn.GNN4CD` to `deep4production.deep.models.gnn.gnn4cd` in both the `graph` block and `model_params`. For the U-Net, change `module: deep4production.deep.models.unet.abad_unet`, `name: abad_unet` to `module: deep4production.deep.models.unet.unet`, `name: UNet`.

### Code

```python
# Before
from deep4production.core.trainers.trainer import trainer
from deep4production.deep.models.cnn.DeepESD import DeepESD

# After
from deep4production.core.trainers.trainer import Trainer
from deep4production.deep.models.cnn.deepesd import DeepESD
```

Subclasses of a downscaler that override `graphPredict` must rename the method to `graph_predict`.

### Unit conversion

The library no longer converts units. Remove the `unit_conversion` block from the `data` block of dataset recipes (it now raises `ValueError`) and from inference recipes (it is no longer read).

Before:

```yaml
data:
  paths: [path/to/tasmax_*.nc]
  vars: [tasmax]
  unit_conversion:
    tasmax:
      name: kelvin_to_celsius
```

After:

```yaml
data:
  paths: [path/to/tasmax_degC_*.nc]   # files already converted to the wanted units
  vars: [tasmax]
```

Convert the source files before `d4p-create` (for example with CDO or xarray, see [Units](getting-started/data-conventions.md#units)). The predictions of `d4p-downscale` are in the units of the predictand store the model was trained on; convert them afterwards if you need other units.

## MLflow removal

MLflow is no longer a dependency and the `Mlflow:` block is no longer supported: `d4p-train` stops with an error if a recipe contains it. Training is monitored with the file-based tracker, configured with the `tracker:` block. It writes plain CSV files and figures to `<output_dir>/<run_ID>/outputs/tracker/`, so no server, user name or password is needed.

Before:

```yaml
Mlflow:
  tracking_uri: https://your-mlflow-server
  experiment: my_experiment
  run: DEEPESD_MSE
  # ... diagnostics to log
```

After (from `recipes/DEEPESD_MSE/train.yaml`):

```yaml
tracker:
  compute_diagnostics_every_n_epochs: 10
  metrics:
    default:
      - [Mean, bias]
      - {diagnostic: bias, index: Mean, abs: true}
      - [Mean, relbias]
      - rmse
      - {diagnostic: bias, index: Mean, abs: true, space: model, group: true}
  maps:
    num_dates: 3
    seed: 42
    diff: true
    cmap: YlGnBu
```

| Key | Meaning |
| --- | --- |
| `compute_diagnostics_every_n_epochs` | How often the metrics and maps are computed; the loss curve is refreshed every epoch |
| `metrics` | Diagnostics from `deep4production.utils.diagnostics`, under `default` (all predictands) or a variable name |
| `maps` | Ground truth vs prediction maps for a few fixed validation dates |

Omit the block to train without monitoring. See [Training tracker](user-guide/tracker.md) for all options.

## Licence

The library is now distributed under the **MIT** licence (previously GPL-3.0). See the [LICENSE](https://github.com/SantanderMetGroup/deep4production/blob/devel/LICENSE) file.

## Existing checkpoints

Checkpoints written before the rename still load: the old module paths stored in them are mapped to the new ones when the checkpoint is read. Existing `inference.yaml` and `explain.yaml` recipes keep working after updating their `d4p_downscaler` values; `model_file` does not change.

## Behaviour changes

| What changed | Who is affected | What to do |
| --- | --- | --- |
| **Best checkpoint.** With a `validation_period`, `<model_save_name>_best.pt` is written whenever the validation loss improves (among the epochs that meet the metric constraints), also without `patience_early_stopping`. The patience only decides when training stops | Runs that relied on having no `_best.pt` without a patience | None. To train for a fixed number of epochs, remove `patience_early_stopping` (setting it to `num_epochs` is no longer needed) |
| **Resume.** Checkpoints are written at the end of an epoch, and a run resumed with `saving_params.resume_checkpoint` continues at the epoch after the saved one (it used to train that epoch again). A checkpoint that already reached `num_epochs` trains nothing, and the log says so | Runs resumed from a checkpoint | None. `num_epochs` is still the total number of epochs |
| **Training is skipped when a checkpoint exists.** With `overwrite: false` and no `resume_checkpoint`, `d4p-train` does nothing if `outputs/models/` holds `<model_save_name>_best.pt`, `_epoch<N>.pt` or `_step<N>.pt`, and logs the files found. It used to check only `<model_save_name>.pt`. With `resume_checkpoint` set, training resumes without `overwrite: true` | Recipes with `overwrite: false` (or no `overwrite`) that are run again in the same run directory | Set `overwrite: true` to train from scratch, or `resume_checkpoint` to continue |
| **`ReduceLROnPlateau`.** Schedulers of this type are supported: they are stepped once per epoch with the validation loss, or with the training loss without validation data | Recipes that want a metric-driven scheduler | None |
| **Bernoulli-Gamma and Gaussian sampling.** For models trained with `NLLBerGammaLoss` or `NLLGaussianLoss`, the downscaler samples in normalized space and then applies the inverse predictand normalizer to the sample. `from_bergamma_to_pred` returns `(B, 1, ...)`; `from_gaussian_to_pred` reads `(B, C, 2, ...)` and returns `(B, C, ...)`. Inference with `batch_size > 1` works for these models | Predictions of these models with a predictand normalizer; code that calls the two functions | Downscale again to get the corrected predictions. Adapt code to the new shapes. For ensemble members, see the next row |
| **Ensemble members of distributional models.** For models trained with `NLLBerGammaLoss` or `NLLGaussianLoss`, `ensemble_size > 1` gives one independent sample per member (one sample used to be copied to every member). Member 0 is drawn from NumPy's global random state; members 1 to M-1 from their own generators, seeded from the global state without drawing from it, so a run with a fixed seed is reproducible. `from_bergamma_to_pred` and `from_gaussian_to_pred` take an optional `rng`. Deterministic models still repeat one prediction in every member | Inference of these models with `ensemble_size > 1` | None. Prediction files differ from older ones in members 1 to M-1; member 0 is drawn as before |
| **Bernoulli-Gamma `threshold`.** The `threshold` of `NLLBerGammaLoss` is optional at inference: a model trained without it is downscaled without shifting the amount. With a predictand normalizer the threshold is compared with the normalized target, so it is in normalized units, and it is added in normalized space at inference; `d4p-train` and the downscaler log one INFO line in that case | Models trained with `NLLBerGammaLoss`, in particular without `threshold` or with a normalized predictand | Check that the `threshold` of recipes with a normalized predictand is given in normalized units |
| **Tracker metric files.** At the start of training, the rows with `epoch` greater than or equal to the first epoch to train are removed from `metric_*.csv`. A run from scratch into an existing run directory starts from files with only the header; a resumed run keeps the rows up to the checkpoint epoch (epochs no longer appear twice) and computes the diagnostics on the same epochs as an uninterrupted run. The `epoch_XXXX/` folders of a previous run are not removed | Runs with a `tracker` block that are resumed or run again in the same run directory | None. Copy the `metric_*.csv` files first if you need the rows of a previous run |
| **Tracker metrics that compare with the target.** Metrics such as `rmse`, `bias` and `relbias` are now computed when the target and the prediction hold the same days with a different time of day (for example targets stamped at 00:00 and predictions at 12:00): the prediction takes the time stamps of the target before the comparison. These metrics used to be all NaN in that case and their `metric_<name>_<var>.csv` file was not written | Runs with a `tracker` block that lists one of these metrics | None. Expect the `metric_<name>_<var>.csv` files that were missing |
| **Loss history in checkpoints.** `train_losses` and `valid_losses` hold the loss of every epoch (they held the last 100), and a new `best_val_loss` entry is stored with validation data. Resuming an older checkpoint with a shorter history restores the missing early epochs as NaN, with a warning | Code that reads these lists from checkpoints; long runs resumed from older checkpoints | None. Expect larger lists, indexed by epoch |
| **Training-time metrics of distributional models.** For `NLLGaussianLoss` and `NLLBerGammaLoss`, `training_params.metrics` (and `Trainer.predict_batch`) score the expected value of the predicted distribution, in the normalized model space: the Gaussian mean, and `p * (shape * scale + threshold)` for the Bernoulli-Gamma (`deep4production.deep.postprocessors.expected_value`) | Runs of these models with training-time metrics; trainers that call `predict_batch` | None |
| **Forcings at inference.** The forcing dates are looked up in the forcing stores of `forcing_data` (they were looked up in the predictor stores) | Inference with `forcing_data` whose stores do not hold the same dates as the predictor stores | None |
| **Computed variables removed from `d4p-create`.** `sin_lat`, `cos_lat`, `sin_lon`, `cos_lon`, `sin_julian_day`, `cos_julian_day` and `toa_solar_radiation` are no longer computed, and the `deep4production.utils.forcings` module is gone. Every name in `data.vars` must now be a variable of the source files: any other name raises `ValueError` (it was written as an all-NaN channel). Stores no longer carry `computed_forcing` in `variables_metadata`, and `d4p-inspect` has no "Computed" column | Dataset recipes that list any of these names | Remove them from `data.vars`. Stores already created with them still load and can be used as before |
| **`nearest_spatial` imputer.** It now aggregates the `num_nearest_neighbours` closest valid gridpoints (it skipped the closest one), and raises `ValueError` if there is no valid neighbour | Datasets created with this imputer | Imputed values of rebuilt stores differ slightly from old ones. Rebuild the stores if you need the corrected values |
| **Lagged predictors in `d4p-explain`.** Any model with lagged predictors (`num_lagged_x > 0`) is rejected with `NotImplementedError` | Explanation recipes for models trained with `num_lagged` | None: such models cannot be explained |
| **Dependencies.** The pixi files were removed. `anemoi-datasets` is an optional extra (`pip install ".[anemoi]"`). `torchvision` and `h5py` are no longer dependencies | Environments built with pixi; users of anemoi-datasets stores; code that imported `torchvision` or `h5py` through this package's environment | Install with `pip`. Add the `anemoi` extra to read anemoi-datasets stores. Install `torchvision` or `h5py` yourself if your own code needs them |
| **Store layout version 3.** `d4p-create` and the ResDiff residual cache write stores with `format_version` 3, the layout version of the d4p store: statistics and coordinates in float64 and units `"NaN"` when missing (see the next rows). The stores are still in Zarr format 2, written with zarr-python 2. Stores written before (`format_version` 2) and anemoi-datasets stores are still read (see [Zarr format and older stores](getting-started/data-conventions.md#zarr-format-and-older-stores)) | Code that reads `format_version` | None. Existing stores do not need to be rebuilt |
| **Statistics and coordinates in float64.** `mean`, `std`, `min`, `max`, `latitudes` and `longitudes` of new stores are float64 (they were float32); `data` stays float32. The normalization constants taken from a rebuilt store differ from those of the old store in about the 8th significant digit, so a model retrained on rebuilt stores is not bit-identical to one trained on the old stores | Users who rebuild stores and compare with earlier runs; code that expects float32 statistics | None. Read the statistics of a variable with `deep4production.utils.zarr.read_statistics` |
| **Unit conversion removed.** `data.unit_conversion` of `d4p-create`, `unit_conversion` of `d4p-downscale` (and the argument of the downscaler classes) and the `deep4production.utils.units` module (`UnitConverter`) are gone. Stores hold the values and the `units` attribute of the source files, and predictions are in the units of the predictand store the model was trained on | Recipes with a `unit_conversion` block; code that imports `deep4production.utils.units` or passes `unit_conversion` to a downscaler | Remove the blocks (see [Unit conversion](#unit-conversion)). Convert the source files before `d4p-create`, and the predictions after `d4p-downscale` if you need other units. Stores created with a conversion keep their converted values and units |
| **Missing units shown as `NaN`.** A variable with a missing or empty `units` attribute is stored with units `"NaN"` (`deep4production.utils.zarr.MISSING_UNITS`; it was `"N/A"`), with one warning. `d4p-inspect` shows `NaN` for it, also in older stores that hold `"N/A"` | Code that tests the `units` attribute for `"N/A"` | Compare with `MISSING_UNITS`, and also with `"N/A"` for older stores |
| **New `d4p-create` errors.** `d4p-create` checks the recipe and the sources before anything is written, and raises `ValueError` when: `data` has a key other than `vars`, `paths` and `imputer`; no source file is found for `data.paths` (it used to fail with an `IndexError`); none of the requested dates is in the source files; a variable of `data.vars` is in no source file (it used to be an all-NaN channel); a variable has a number of gridpoints different from the first source file (it used to fail with a NumPy broadcasting error); a variable has a `time` dimension of length 1 (a static field must have no `time` dimension; it used to be written at that one date only); or none of the files holding a variable has a date in the requested period (it used to be an all-NaN channel). Files without a `time` dimension no longer log a "Could not read" warning | Dataset recipes with other keys in `data`, static fields stored with a `time` dimension, sources on different grids | See [Errors](user-guide/datasets.md#errors) in the Datasets guide |
