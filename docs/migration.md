# Migration guide

This page lists what changed in the clean-up of `deep4downscaling` and how to update existing recipes and code.

| Change | Action needed |
| --- | --- |
| Classes and model modules renamed | Update `module:` / `name:` values in recipes and imports in code |
| MLflow removed | Replace the `Mlflow:` block with a `tracker:` block |
| Licence changed from GPL-3.0 to MIT | None |
| Checkpoints | None: checkpoints written before the rename still load, except those of the removed SMHI CNN and GNN4CD models |
| SMHI CNN and GNN4CD (with all graph support) removed | Use one of the remaining models; delete the `graph` key from recipes. See [Behaviour changes](#behaviour-changes) |
| Unit conversion removed | Remove `data.unit_conversion` from dataset recipes and `unit_conversion` from inference recipes; convert the source files instead (see [Unit conversion](#unit-conversion)) |
| Store layout version 3 (float64 statistics and coordinates, `NaN` units), still Zarr format 2 | None: existing stores still load |
| Training, inference, dataset and dependency behaviour | See [Behaviour changes](#behaviour-changes); the computed variables (`sin_lat`, ...) were removed from `d4d-create` |

## From deep4production

`deep4downscaling` version 2 is the former `deep4production` under a new name. Recipes and code written for `deep4production` need these changes:

| deep4production | deep4downscaling v2 |
| --- | --- |
| Package `deep4production` (imports, `module:` values in recipes) | `deep4downscaling` |
| Distribution name `d4p` | `deep4downscaling` |
| Commands `d4p-create`, `d4p-inspect`, `d4p-train`, `d4p-downscale`, `d4p-explain` | `d4d-create`, `d4d-inspect`, `d4d-train`, `d4d-downscale`, `d4d-explain` |
| Recipe keys `d4p_trainer`, `d4p_pydataset`, `d4p_downscaler`, `d4p_explainer` | `d4d_trainer`, `d4d_pydataset`, `d4d_downscaler`, `d4d_explainer` |
| Environment variable `D4P_LOG_LEVEL` | `D4D_LOG_LEVEL` |
| Store reader `format: d4p` | `format: d4d` |

- Module paths that start with `deep4production.` still work in recipes and in existing checkpoints: they are mapped to `deep4downscaling.` with a `FutureWarning`.
- The old recipe keys raise a `ValueError` that gives the new name. The old commands no longer exist.
- Existing Zarr stores still open.

The predictand is always flat inside the library (see [Tensor layout](user-guide/models.md#tensor-layout)):

- Remove `transform_to_2D` from the `predictands` block of training recipes; a true value raises a `ValueError`. The predictors keep theirs.
- `DeepESD` and `UNet` return `(B, V, GP)`. Their Gaussian head is `(B, V, 2, GP)` and their Bernoulli-gamma head is `(B, 1, 3, GP)` (it was `(B, 3, ...)`).
- The loss functions accept only these layouts. A custom model that returned `(B, V, H, W)` must end with `flatten(start_dim=2)`.
- Existing checkpoints still load: the weights do not change.

The flat layout is internal. Prediction files are written on the grid of the predictand (see
[Output](user-guide/inference.md#output)):

- Without `saving_info.template`, the variables had dimensions `(member, time, point)`. They now have `(member, time, lat, lon)`, or `(member, time, y, x)` with 2D `lat` and `lon` coordinates for rotated and projected grids. Station predictands keep `point`.
- Gridpoints without target data are written as NaN: where the template has a NaN, or, without a template, where the predictand was NaN at every time step in training. The template used to give only its grid.
- New checkpoints store the predictand coordinates in double precision (`lats_y`, `lons_y`) and the gridpoints without target data (`fixed_nan_y`).

Ensembles:

- `DeepESDTrainer` (`core.trainers.trainer_deepesd`) is now `EnsembleTrainer` (`core.trainers.trainer_ensemble`). The old names are mapped with a `FutureWarning`. It needs `CRPSLoss` or `CRPSSpectralLoss` and at least 2 `members` (`training_params.kwargs.members`).
- `CRPSSpectralLoss` takes the ensemble as one tensor `(B, M, V, GP)` instead of a list of members.
- The downscaler runs one forward pass per member for models with a random forward pass (`stochastic_forward`). Such a model used to run once, with its field copied to every member.
- For losses made of several terms, `losses.csv` has one `train_<term>` and one `val_<term>` column per term. Other runs keep the three columns.

Recipes:

The recipes of the repository have one folder per model and one training recipe per loss. `run_ID` and `model_save_name` are the same UPPERCASE name, so the best checkpoint is `<run_ID>_best.pt` (see `recipes/README.md`). Recipes copied from the old folders keep working: only the files of the repository moved.

| Old recipe | New recipe | `run_ID` and `model_save_name` |
| --- | --- | --- |
| `DEEPESD_MSE/train.yaml` | `DEEPESD/train_mse.yaml` | `DEEPESD_MSE` (the model was `DeepESD_Mse`) |
| `DEEPESD_ASYM/train.yaml` | `DEEPESD/train_asym.yaml` | `DEEPESD_ASYM` (the model was `DeepESD_asym`) |
| `DEEPESD_BG/train.yaml` | `DEEPESD/train_bergamma.yaml` | `DEEPESD_BERGAMMA` (they were `DEEPESD_BG` and `DeepESD_BerGamma`) |
| `DEEPESD_MSE/inference.yaml`, `DEEPESD_ASYM/inference.yaml`, `DEEPESD_BG/inference.yaml` | `DEEPESD/inference.yaml` | The ones of the training recipe |
| `DEEPESD_MSE/inference_cordex.yaml` | A commented block of `DEEPESD/inference.yaml` | |
| `DEEPESD_MSE/explain.yaml` | `DEEPESD/explain.yaml` | `DEEPESD_MSE` |
| `SONG_UNET_DET_ASYM/train.yaml` | `SONG_UNET/train_asym.yaml` | `SONG_UNET_ASYM` (they were `SONG_UNET_DET_ASYM` and `SongUNet_det_asym`) |
| `SONG_UNET_DET_ASYM/inference.yaml`, `explain.yaml` | `SONG_UNET/inference.yaml`, `explain.yaml` | `SONG_UNET_ASYM` |
| `RESDIFF/train.yaml`, `inference.yaml` | Same files | `RESDIFF` (the model was `ResDiff`) |
| `CPMGEM/train.yaml`, `inference.yaml` | Same files | `CPMGEM` |
| The `README.md` of each folder | `recipes/README.md` | |

New recipes: `NOISY_DEEPESD/`, `DOWNVIT/` and `CGAN/`.

## From deep4downscaling v1

Version 2 runs through YAML recipes (`d4d-train`, `d4d-downscale`), so the v1 training loops and notebooks have no direct equivalent. The models and losses ported from v1 changed as follows.

Models:

| v1 | v2 |
| --- | --- |
| `ViT`, `NoisyViT` | `DownViT` (`deep.models.vit.downvit`): `noise_injection: null` is `ViT`; `cln` or `concat` is `NoisyViT` |
| `NoisyDeepESD` | `NoisyDeepESD` (`deep.models.cnn.noisy_deepesd`) |
| `DeepESD_Discriminator` | `DeepESDDiscriminator` (`deep.models.cnn.discriminator`) |

- Shapes have no batch dimension: `x_shape` is `(C, H, W)` and `y_shape` is `(V, H, W)` or `(V, GP)`. The output is always `(B, V, GP)`, also for one variable. `num_vars` is removed.
- `last_relu: true` becomes `output_activation` with a ReLU for each variable.
- The `orog` tensor of `ViT` and `NoisyViT` is removed. Orography is a forcing on the predictand grid: set `f_shape: [1, GP]` and declare it in the `forcings` block of the recipe.
- `members_for_training` and the list output are removed. Each forward pass returns one member; `EnsembleTrainer` runs `members` passes per batch.
- `NoisyDeepESD`: `num_channels_noise` becomes `noise_channels` and `filters_last_conv` becomes `filters: [50, 25, <last>]`.
- `DeepESDDiscriminator` returns logits (apply `torch.sigmoid` for the v1 probability), takes `y` as `(B, V, GP)`, and `filters_last_conv` becomes `filters` (default `[50, 25, 25]`).
- The layers keep their v1 names, so a v1 `state_dict` loads into the v2 class.

Losses:

- `CRPSLoss` and `CRPSSpectralLoss` keep their arguments and give the same values and gradients. The ensemble is one tensor `(B, M, V, GP)` with the members on dimension 1, instead of a list; the target is `(B, V, GP)`.
- `last_components` keeps its keys but holds detached 0-d tensors instead of Python floats. The tracker logs them (see [Files written](user-guide/tracker.md#files-written)).

Conditional GAN:

- `standard_cgan_training_loop` becomes `CGANTrainer` (`core.trainers.trainer_cgan`), selected with `d4d_trainer` in the recipe (see [Train a conditional GAN](how-to/cgan.md)). The two steps of a batch and the losses are those of v1.
- The generator is the model of the recipe, and the discriminator and its optimizer are declared in `d4d_trainer.kwargs` (`discriminator_params`, `disc_optimizer_params`). `lambda_adv` and `lambda_recon` keep their names and defaults.
- `freq_train_gen` and `freq_train_disc` are removed: both networks train at every batch.
- The adversarial loss is `BCEWithLogitsLoss` on the logits of the discriminator, which gives the values of the v1 sigmoid and `BCELoss` and is safe with mixed precision. One `GradScaler` serves both optimizers.
- With validation data, the best checkpoint follows the validation reconstruction loss (`<model>_best.pt`); v1 overwrote the generator at every epoch. Checkpoints hold the generator, and the discriminator only in their `resume_state`.
- The adversarial training with FGSM (`adversarial_training_loop`) is not ported.

Explainability:

- `compute_asm` and `compute_sdm` (`deep.xai`) become `method: asm` and `method: sdm` of `d4d-explain` (see [ASM and SDM](user-guide/explainability.md#asm-and-sdm)). captum is not needed: the saliency is the gradient that `Explainer` computes.
- The ASM is the mean over the gridpoints. v1 divided the sum over `N` gridpoints by `N + 1`, so the v2 values are those of v1 times `(N + 1) / N`. The SDM has the v1 values.
- The maps are always post-processed (`postprocess=True` in v1); `noise_threshold: 0` turns the filter off. `batch_size` of v1 is `gridpoint_batch_size`.
- No mask is given: the gridpoints without data come from the template or from the checkpoint, and `target_region` selects a part of the domain.
- `compute_ism` (the saliency maps of one gridpoint) is `method: gradient` with a `point` `target_region`. It writes the signed gradient and its relative view `saliency_percent`; the noise filter of v1 is not applied.

Notebooks:

The v1 notebooks are not carried over. Each one corresponds to a recipe (see `recipes/README.md`); the [tutorials](tutorials/index.md) show complete runs.

| v1 notebook | v2 recipe |
| --- | --- |
| `downscaling_deepesd`, `downscaling_deepesd_canary_islands` | `DEEPESD/train_asym.yaml` |
| `cordexbench_downscaling_deepesd` | `DEEPESD/train_mse.yaml` |
| `downscaling_stochastic_deepesd` | `DEEPESD/train_bergamma.yaml` |
| `downscaling_cgan` | `CGAN/train.yaml` |
| `downscaling_vit` | `DOWNVIT/train_crps.yaml` (and `NOISY_DEEPESD/train_crps.yaml` for the CNN with noise) |
| `explainability_deepesd` | `DEEPESD/explain.yaml` |

Not ported: the v1 metrics (`metrics`, `metrics_ccs`), the figures of `viz`, the prediction functions of `deep.pred` (use `d4d-downscale`), the training loops of `deep.train` (use `d4d-train`) and the adversarial training with FGSM. The diagnostics of the [training tracker](user-guide/tracker.md) and `deep4downscaling.viz` replace the metrics and the figures.

## Renamed names

Recipe **keys** do not change (`run_ID`, `output_dir`, `d4d_trainer`, `d4d_pydataset`, `d4d_downscaler`, `d4d_explainer`, `model_info`, ...). Only the `module:` and `name:` **values** below change.

| What | Old | New |
| --- | --- | --- |
| Dataset writer class | `core.datasets.dataset` : `dataset` | same module : `DatasetWriter` |
| Training dataset class | `core.pydatasets.pydataset` : `pydataset` | same module : `PyDataset` |
| ResDiff training dataset | `core.pydatasets.pydataset_resdiff` : `pydataset_custom` | same module : `ResDiffPyDataset` |
| Base trainer | `core.trainers.trainer` : `trainer` | same module : `Trainer` |
| Ensemble trainer | `core.trainers.trainer_deepesd` : `trainer_custom` or `DeepESDTrainer` | `core.trainers.trainer_ensemble` : `EnsembleTrainer` |
| SongUNet trainer | `core.trainers.trainer_song_unet_det` : `trainer_custom` | same module : `SongUNetDetTrainer` |
| CPMGEM trainer | `core.trainers.trainer_cpmgem` : `trainer_custom` | same module : `CPMGEMTrainer` |
| ResDiff trainer | `core.trainers.trainer_resdiff` : `trainer_custom` | same module : `ResDiffTrainer` |
| Base downscaler | `core.downscalers.downscaler` : `downscaler` | same module : `Downscaler` |
| SongUNet downscaler | `core.downscalers.downscaler_song_unet_det` : `downscaler_custom` | same module : `SongUNetDetDownscaler` |
| CPMGEM downscaler | `core.downscalers.downscaler_cpmgem` : `downscaler_custom` | same module : `CPMGEMDownscaler` |
| ResDiff downscaler | `core.downscalers.downscaler_resdiff` : `downscaler_custom` | same module : `ResDiffDownscaler` |
| DeepESD model | `deep.models.cnn.DeepESD` : `DeepESD` | `deep.models.cnn.deepesd` : `DeepESD` |
| U-Net model | `deep.models.unet.abad_unet` : `abad_unet` | `deep.models.unet.unet` : `UNet` |
| Imputers class | `utils.imputers` : `d4dimputers` | same module : `Imputers` |
| GNN4CD trainer, downscaler, model and graph builder, `graphPredict` (`graph_predict`), SMHI CNN | `core.trainers.trainer_gnn4cd`, `core.downscalers.downscaler_gnn4cd`, `deep.models.gnn`, `deep.models.cnn.smhi_cnn` | Removed, no replacement. See [Behaviour changes](#behaviour-changes) |
| Coordinate conversion helper | `utils.general` : `latlon_to_xyz` | Removed, no replacement: nothing in the library used it |

All module paths start with `deep4downscaling.`.

### Unchanged

| Kind | Names |
| --- | --- |
| Explainers | `Explainer`, `ExplainerSongUNetDet` |
| Models | `SongUNet` (`unet.song_unet`), `build_edm_model`, `EDMPrecond` (`diffusion.edm_precond`) |
| Losses | Every class in `deep4downscaling.deep.loss` |
| Diagnostics and indices | `rmse`, `bias`, `relbias`, `Mean`, `P98`, `R01`, `SDII`, ... |
| Operators | `log1p`, `cubic`, `sqrt` |
| Imputers | `nearest_spatial`, `constant` |
| Normalizer methods | `none`, `mean_std`, `std`, `max`, `minmax_neg1_1` |
| Console commands | `d4d-create`, `d4d-inspect`, `d4d-train`, `d4d-downscale`, `d4d-explain` |

## Updating recipes

Search your recipes for the old values and replace them. Recipes that use the default classes (no `d4d_trainer`, `d4d_pydataset` or `d4d_downscaler` block) only need the model change.

### Trainer

Before:

```yaml
d4d_trainer:
  name: trainer_custom
  module: deep4downscaling.core.trainers.trainer_song_unet_det
```

After:

```yaml
d4d_trainer:
  name: SongUNetDetTrainer
  module: deep4downscaling.core.trainers.trainer_song_unet_det
```

The same applies to `d4d_downscaler` (e.g. `downscaler_custom` to `SongUNetDetDownscaler`) and `d4d_pydataset` (`pydataset_custom` to `ResDiffPyDataset`).

### Model

Before:

```yaml
model_info:
  model_params:
    name: DeepESD
    module: deep4downscaling.deep.models.cnn.DeepESD
    kwargs:
      x_shape: [15, 16, 16]
      y_shape: [1, 128, 128]
```

After:

```yaml
model_info:
  model_params:
    name: DeepESD
    module: deep4downscaling.deep.models.cnn.deepesd
    kwargs:
      x_shape: [15, 16, 16]
      y_shape: [1, 128, 128]
```

For the U-Net, change `module: deep4downscaling.deep.models.unet.abad_unet`, `name: abad_unet` to `module: deep4downscaling.deep.models.unet.unet`, `name: UNet`.

### Code

```python
# Before
from deep4downscaling.core.trainers.trainer import trainer
from deep4downscaling.deep.models.cnn.DeepESD import DeepESD

# After
from deep4downscaling.core.trainers.trainer import Trainer
from deep4downscaling.deep.models.cnn.deepesd import DeepESD
```

### Unit conversion

The library no longer converts units. Remove the `unit_conversion` block from the `data` block of dataset recipes and the top-level `unit_conversion` key from inference recipes: both now raise `ValueError` (a top-level `unit_conversion` key with a non-empty value is rejected by `d4d-train`, `d4d-downscale` and `d4d-explain`; an empty key is accepted).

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

Convert the source files before `d4d-create` (for example with CDO or xarray, see [Units](getting-started/data-conventions.md#units)). The predictions of `d4d-downscale` are in the units of the predictand store the model was trained on; convert them afterwards if you need other units.

## MLflow removal

MLflow is no longer a dependency and the `Mlflow:` block is no longer supported: `d4d-train` stops with an error if a recipe contains it. Training is monitored with the file-based tracker, configured with the `tracker:` block. It writes plain CSV files and figures to `<output_dir>/<run_ID>/outputs/tracker/`, so no server, user name or password is needed.

Before:

```yaml
Mlflow:
  tracking_uri: https://your-mlflow-server
  experiment: my_experiment
  run: DEEPESD_MSE
  # ... diagnostics to log
```

After (from `recipes/DEEPESD/train_mse.yaml`):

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
| `metrics` | Diagnostics from `deep4downscaling.utils.diagnostics`, under `default` (all predictands) or a variable name |
| `maps` | Ground truth vs prediction maps for a few fixed validation dates |

Omit the block to train without monitoring. See [Training tracker](user-guide/tracker.md) for all options.

## Licence

The library is now distributed under the **MIT** licence (previously GPL-3.0). See the [LICENSE](https://github.com/SantanderMetGroup/deep4downscaling/blob/devel/LICENSE) file.

## Existing checkpoints

Checkpoints written before the rename still load: the old module paths stored in them are mapped to the new ones when the checkpoint is read. Checkpoints of the removed SMHI CNN and GNN4CD models no longer load (`ModuleNotFoundError`). Existing `inference.yaml` and `explain.yaml` recipes keep working after updating their `d4d_downscaler` values; `model_file` does not change.

## Behaviour changes

| What changed | Who is affected | What to do |
| --- | --- | --- |
| **Best checkpoint.** With a `validation_period`, `<model_save_name>_best.pt` is written whenever the validation loss improves (among the epochs that meet the metric constraints), also without `patience_early_stopping`. The patience only decides when training stops | Runs that relied on having no `_best.pt` without a patience | None. To train for a fixed number of epochs, remove `patience_early_stopping` (setting it to `num_epochs` is no longer needed) |
| **Resume.** Checkpoints are written at the end of an epoch, and a run resumed with `saving_params.resume_checkpoint` continues at the epoch after the saved one (it used to train that epoch again). A checkpoint that already reached `num_epochs` trains nothing, and the log says so | Runs resumed from a checkpoint | None. `num_epochs` is still the total number of epochs |
| **Training is skipped when a checkpoint exists.** With `overwrite: false` and no `resume_checkpoint`, `d4d-train` does nothing if `outputs/models/` holds `<model_save_name>_best.pt`, `_epoch<N>.pt` or `_step<N>.pt`, and logs the files found. It used to check only `<model_save_name>.pt`. With `resume_checkpoint` set, training resumes without `overwrite: true` | Recipes with `overwrite: false` (or no `overwrite`) that are run again in the same run directory | Set `overwrite: true` to train from scratch, or `resume_checkpoint` to continue |
| **`ReduceLROnPlateau`.** Schedulers of this type are supported: they are stepped once per epoch with the validation loss, or with the training loss without validation data | Recipes that want a metric-driven scheduler | None |
| **Bernoulli-Gamma and Gaussian sampling.** For models trained with `NLLBerGammaLoss` or `NLLGaussianLoss`, the downscaler samples in normalized space and then applies the inverse predictand normalizer to the sample. `from_bergamma_to_pred` returns `(B, 1, ...)`; `from_gaussian_to_pred` reads `(B, C, 2, ...)` and returns `(B, C, ...)`. Inference with `batch_size > 1` works for these models | Predictions of these models with a predictand normalizer; code that calls the two functions | Downscale again to get the corrected predictions. Adapt code to the new shapes. For ensemble members, see the next row |
| **Ensemble members of distributional models.** For models trained with `NLLBerGammaLoss` or `NLLGaussianLoss`, `ensemble_size > 1` gives one independent sample per member (one sample used to be copied to every member). Member 0 is drawn from NumPy's global random state; members 1 to M-1 from their own generators, seeded from the global state without drawing from it, so a run with a fixed seed is reproducible. `from_bergamma_to_pred` and `from_gaussian_to_pred` take an optional `rng`. Deterministic models still repeat one prediction in every member | Inference of these models with `ensemble_size > 1` | None. Prediction files differ from older ones in members 1 to M-1; member 0 is drawn as before |
| **Bernoulli-Gamma `threshold`.** The `threshold` of `NLLBerGammaLoss` is optional at inference: a model trained without it is downscaled without shifting the amount. With a predictand normalizer the threshold is compared with the normalized target, so it is in normalized units, and it is added in normalized space at inference; `d4d-train` and the downscaler log one INFO line in that case | Models trained with `NLLBerGammaLoss`, in particular without `threshold` or with a normalized predictand | Check that the `threshold` of recipes with a normalized predictand is given in normalized units |
| **Tracker metric files.** At the start of training, the rows with `epoch` greater than or equal to the first epoch to train are removed from `metric_*.csv`. A run from scratch into an existing run directory starts from files with only the header; a resumed run keeps the rows up to the checkpoint epoch (epochs no longer appear twice) and computes the diagnostics on the same epochs as an uninterrupted run. The `epoch_XXXX/` folders of those epochs are removed too (see **Tracker snapshot folders**) | Runs with a `tracker` block that are resumed or run again in the same run directory | None. Copy the `metric_*.csv` files first if you need the rows of a previous run |
| **Tracker metrics that compare with the target.** Metrics such as `rmse`, `bias` and `relbias` are now computed when the target and the prediction hold the same days with a different time of day (for example targets stamped at 00:00 and predictions at 12:00): the prediction takes the time stamps of the target before the comparison. These metrics used to be all NaN in that case and their `metric_<name>_<var>.csv` file was not written | Runs with a `tracker` block that lists one of these metrics | None. Expect the `metric_<name>_<var>.csv` files that were missing |
| **Loss history in checkpoints.** `train_losses` and `valid_losses` hold the loss of every epoch (they held the last 100), and a new `best_val_loss` entry is stored with validation data. Resuming an older checkpoint with a shorter history restores the missing early epochs as NaN, with a warning | Code that reads these lists from checkpoints; long runs resumed from older checkpoints | None. Expect larger lists, indexed by epoch |
| **Training-time metrics of distributional models.** For `NLLGaussianLoss` and `NLLBerGammaLoss`, `training_params.metrics` (and `Trainer.predict_batch`) score the expected value of the predicted distribution, in the normalized model space: the Gaussian mean, and `p * (shape * scale + threshold)` for the Bernoulli-Gamma (`deep4downscaling.deep.postprocessors.expected_value`) | Runs of these models with training-time metrics; trainers that call `predict_batch` | None |
| **Forcings at inference.** The forcing dates are looked up in the forcing stores of `forcing_data` (they were looked up in the predictor stores) | Inference with `forcing_data` whose stores do not hold the same dates as the predictor stores | None |
| **Computed variables removed from `d4d-create`.** `sin_lat`, `cos_lat`, `sin_lon`, `cos_lon`, `sin_julian_day`, `cos_julian_day` and `toa_solar_radiation` are no longer computed, and the `deep4downscaling.utils.forcings` module is gone. Every name in `data.vars` must now be a variable of the source files: any other name raises `ValueError` (it was written as an all-NaN channel). Stores no longer carry `computed_forcing` in `variables_metadata`, and `d4d-inspect` has no "Computed" column | Dataset recipes that list any of these names | Remove them from `data.vars`. Stores already created with them still load and can be used as before |
| **`nearest_spatial` imputer.** It now aggregates the `num_nearest_neighbours` closest valid gridpoints (it skipped the closest one), and raises `ValueError` if there is no valid neighbour | Datasets created with this imputer | Imputed values of rebuilt stores differ slightly from old ones. Rebuild the stores if you need the corrected values |
| **Lagged predictors in `d4d-explain`.** Any model with lagged predictors (`num_lagged_x > 0`) is rejected with `NotImplementedError` | Explanation recipes for models trained with `num_lagged` | None: such models cannot be explained |
| **Dependencies.** The pixi files were removed. `anemoi-datasets` is an optional extra (`pip install ".[anemoi]"`). `torchvision`, `h5py`, `torch-geometric` and `scikit-learn` are no longer dependencies | Environments built with pixi; users of anemoi-datasets stores; code that imported one of these packages through this package's environment | Install with `pip`. Add the `anemoi` extra to read anemoi-datasets stores. Install the removed packages yourself if your own code needs them |
| **Exact resume.** Every checkpoint has a new `resume_state` entry: the raw training weights (only with `ema_decay`), the `GradScaler` state, the state of losses that change during training (`DWAWeightedMseLoss`), the early-stopping, constraint and checkpoint-cadence counters, and the Python, NumPy, PyTorch and CUDA random states. A resumed run restores all of it, and `metadata["selection"]` with training-time metrics. It reproduces an uninterrupted run exactly in a single process with `num_workers: 0` (or `persistent_workers: false`); with persistent data loader workers, several GPUs (only rank 0's random states are stored) or non-deterministic GPU kernels it is a valid continuation but not bit-identical. Loss settings such as the weights of `WeightedMseLoss` are always taken from the recipe. `load_model` ignores `resume_state` | Runs resumed from a checkpoint; runs with `ema_decay` (each checkpoint is larger by one copy of the model weights) | None. Checkpoints written by earlier versions still resume as before, with one warning that lists what cannot be restored. See [Resume training](how-to/resume-training.md) |
| **Tracker diagnostics and randomness.** The tracker diagnostics (metrics and maps) run with the random states saved and restored around them, so they no longer advance the training random streams | Runs with tracker metrics or maps: after the first diagnostic epoch they are not bit-identical to runs made with earlier versions. Runs without a tracker are unchanged | None |
| **Tracker snapshot folders.** At the start of training, the `epoch_XXXX/` folders of `outputs/tracker/` whose epoch will be trained again are removed: all of them for a run from scratch, the ones after the checkpoint epoch for a resumed run | Runs with a `tracker` block that are resumed or run again in the same run directory | None. Copy the `epoch_XXXX/` folders first if you need the figures of a previous run |
| **Output paths.** `saving_info.file` of `d4d-downscale` and `d4d-explain` may be an absolute path, used as it is; a relative path still goes under the run's `outputs/predictions/` (or `outputs/xai/`). `saving_info.prefix` of the split layout may contain a folder, relative or absolute. Missing folders are created. A `prefix` that ends in a folder separator raises `ValueError` | Inference and explanation recipes | None, unless a `prefix` ends in `/`: give it a file stem (e.g. `folder/DeepESD`) |
| **`NLLBerGammaLoss` and `Asym`.** `NLLBerGammaLoss` keeps the batch dimension, so it works with one sample per batch (values are unchanged), and raises `ValueError` for a target with more than one channel. The reference statistics of `Asym` work with a reference store of a single gridpoint | Recipes with these losses | None |
| **SMHI CNN and GNN4CD removed, with all graph support.** Removed: `deep.models.cnn.smhi_cnn`, `deep.models.gnn`, `GNN4CDTrainer`, `GNN4CDDownscaler`, `graph_predict`, the `graph` recipe key, the `graph` constructor argument and `graph` attribute of every trainer and downscaler (`Trainer`, `Downscaler` and their subclasses), the `GNN4CD` recipes and tutorial, and the `torch-geometric` and `scikit-learn` dependencies. A recipe with a non-empty `graph` key raises `ValueError: The 'graph' recipe key is no longer supported: graph models were removed from deep4downscaling.`; an empty or absent key is accepted. Checkpoints of the removed models no longer load (`ModuleNotFoundError`); their recipes fail with that error or, when they have a `graph` block, with the `ValueError` above. Remaining models: DeepESD, U-Net, SongUNet, CPMGEM and ResDiff | Users of these models; code that builds trainers or downscalers with positional arguments: each argument after `model_info` (trainers) or after `ensemble_size` (downscalers) is now one position earlier | Train one of the remaining models. Remove the `graph` key from recipes. Pass constructor arguments by keyword |
| **Store layout version 3.** `d4d-create` and the ResDiff residual cache write stores with `format_version` 3, the layout version of the d4d store: statistics and coordinates in float64 and units `"NaN"` when missing (see the next rows). The stores are still in Zarr format 2, written with zarr-python 2. Stores written before (`format_version` 2) and anemoi-datasets stores are still read (see [Zarr format and older stores](getting-started/data-conventions.md#zarr-format-and-older-stores)); `AnemoiZarrStore.attrs["format_version"]` is 3 | Code that reads `format_version` | None. Existing stores do not need to be rebuilt |
| **Statistics and coordinates in float64.** `mean`, `std`, `min`, `max`, `latitudes` and `longitudes` of new stores are float64 (they were float32), and `DatasetWriter.compute_stats_per_channel` returns float64 arrays; `data` stays float32. The normalization constants taken from a rebuilt store differ from those of the old store in about the 8th significant digit, so a model retrained on rebuilt stores is not bit-identical to one trained on the old stores | Users who rebuild stores and compare with earlier runs; code that expects float32 statistics | None. Read the statistics of a variable with `deep4downscaling.utils.zarr.read_statistics` |
| **Unit conversion removed.** `data.unit_conversion` of `d4d-create`, `unit_conversion` of `d4d-downscale` (and the argument of the downscaler classes), `DatasetWriter.convert_units` and the `deep4downscaling.utils.units` module (`UnitConverter`) are gone. Both recipe keys raise `ValueError`: a top-level `unit_conversion` key with a non-empty value is rejected by `d4d-train`, `d4d-downscale` and `d4d-explain` with `The 'unit_conversion' recipe key is no longer supported: deep4downscaling does not convert units.` (an empty key is accepted). Stores hold the values and the `units` attribute of the source files, and predictions are in the units of the predictand store the model was trained on | Recipes with a `unit_conversion` block; code that imports `deep4downscaling.utils.units` or passes `unit_conversion` to a downscaler | Remove the blocks (see [Unit conversion](#unit-conversion)). Convert the source files before `d4d-create`, and the predictions after `d4d-downscale` if you need other units. Stores created with a conversion keep their converted values and units |
| **Missing units shown as `NaN`.** A variable with a missing or empty `units` attribute is stored with units `"NaN"` (`deep4downscaling.utils.zarr.MISSING_UNITS`; it was `"N/A"`), with one warning. `d4d-inspect` shows `NaN` for it, also in older stores that hold `"N/A"` | Code that tests the `units` attribute for `"N/A"` | Compare with `MISSING_UNITS`, and also with `"N/A"` for older stores |
| **New `d4d-create` errors.** `d4d-create` checks the recipe and the sources before anything is written, and raises `ValueError` when: `data` has a key other than `vars`, `paths` and `imputer`; no source file is found for `data.paths` (it used to fail with an `IndexError`); none of the requested dates is in the source files; a variable of `data.vars` is in no source file (it used to be an all-NaN channel); a variable has a number of gridpoints different from the first source file (it used to fail with a NumPy broadcasting error); a variable has a `time` dimension of length 1 (a static field must have no `time` dimension; it used to be written at that one date only); or none of the files holding a variable has a date in the requested period (it used to be an all-NaN channel). Files without a `time` dimension no longer log a "Could not read" warning | Dataset recipes with other keys in `data`, static fields stored with a `time` dimension, sources on different grids | See [Errors](user-guide/datasets.md#errors) in the Datasets guide |
