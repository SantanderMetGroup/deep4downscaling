# Training

```bash
d4d-train train.yaml
```

`d4d-train` reads the training recipe, builds the trainer class named in `d4d_trainer`
(by default `deep4downscaling.core.trainers.trainer.Trainer`) and runs:

1. `get_pydatasets()`: the training and validation datasets (`PyDataset` by default);
2. `get_dataloaders()`: the PyTorch data loaders;
3. `train()`: the training loop, which writes checkpoints to `id_dir/outputs/models/`.

Ready-to-copy recipes are in `recipes/<MODEL>/`, one training recipe per loss
(`train_mse.yaml`, `train_crps.yaml`, ...); `recipes/README.md` lists them. This page
describes every block the code reads.

## Complete example

DeepESD trained with MSE on daily maximum temperature (`recipes/DEEPESD/train_mse.yaml`):

```yaml
run_ID: DEEPESD_MSE
output_dir: path/to/your/project
overwrite: true

data:
  load_in_memory: true
  training_period: [1961, 1962, 1963, 1964, 1965, 1966, 1968, 1969, 1970]
  validation_period: [1967, 1975]

  predictors:
    paths:
    - path/to/x_1961-1980.zarr
    variables:                       # null: every variable of the store
    normalizer:
      path_reference: path/to/x_1961-1980.zarr
      default: mean_std
    transform_to_2D: true

  predictands:
    paths:
    - path/to/y_1961-1980.zarr
    variables: [tasmax]
    normalizer:
      path_reference: path/to/y_1961-1980.zarr
      default: mean_std

dataloader:
  batch_size: 64
  shuffle: true
  num_workers: 0

model_info:
  saving_params:
    model_save_name: DEEPESD_MSE
  loss_params:
    name: MseLoss
    module: deep4downscaling.deep.loss
    kwargs:
      ignore_nans: true
  model_params:
    name: DeepESD
    module: deep4downscaling.deep.models.cnn.deepesd
    kwargs:
      x_shape: [15, 16, 16]          # (C, H, W) of the predictors, from d4d-inspect
      y_shape: [1, 128, 128]         # (C, H, W) of the predictands
      filters: [50, 25, 10]
      kernel_size: 3
  training_params:
    num_epochs: 1000
    patience_early_stopping: 30
    optimizer_params:
      lr: 0.0001

tracker:
  compute_diagnostics_every_n_epochs: 10
  metrics:
    default:
      - [Mean, bias]
      - rmse
  maps:
    num_dates: 3
```

## General keys

| Key | Required | Default | Meaning |
| --- | --- | --- | --- |
| `run_ID` | yes | | Name of the run directory |
| `output_dir` | yes | | Parent folder of the run directory (`id_dir = output_dir/run_ID`) |
| `overwrite` | no | `false` | Train even if `outputs/models/` already holds a checkpoint of `model_save_name` |
| `d4d_trainer` | no | base `Trainer` | Trainer class, see [Model-specific classes](#model-specific-classes) |
| `d4d_pydataset` | no | `PyDataset` | Training dataset class, see [Model-specific classes](#model-specific-classes) |
| `tracker` | no | no monitoring | File-based training tracker, see [Training tracker](tracker.md) |

`d4d-train` skips training when `overwrite` is false, `saving_params.resume_checkpoint` is
not set and `outputs/models/` holds a checkpoint of the model: `<model_save_name>_last.pt`,
`<model_save_name>_best.pt`, `<model_save_name>_epoch<n>.pt` or
`<model_save_name>_step<n>.pt` (see
[Files written](#files-written)). The files found are logged. With `resume_checkpoint` set,
training resumes; `overwrite: true` is not needed for that.

A recipe with an `Mlflow` block is rejected: MLflow is not supported any more. Use the
[`tracker`](tracker.md) block.

A recipe with a non-empty `graph` key (graph models were removed) or `unit_conversion` key
(units are not converted) is rejected with `ValueError`. An empty `graph:` or `unit_conversion:` line is accepted.

## `data`

| Key | Required | Default | Meaning |
| --- | --- | --- | --- |
| `training_period` | yes | | Years used for training, e.g. `[1961, 1962]` |
| `validation_period` | no | none | Years used for validation. Needed for early stopping, the best checkpoint, training-time metrics and tracker diagnostics |
| `load_in_memory` | no | `true` | Load the dates used by the samples into memory; otherwise the Zarr arrays are read lazily |
| `zarr_cache_mb` | no | none | Size in MB of an LRU cache around each store, useful with `load_in_memory: false` |
| `predictors` | yes | | Predictor block (x) |
| `predictands` | yes | | Predictand block (y) |
| `forcings` | no | none | Forcing block (f) |
| `sources` | no | none | Pool several simulations, see [Multi-source training](#multi-source-training) |

Periods are lists of whole years. A sample is a date present in both the predictor and the
predictand stores (and with its whole lag window present, see `num_lagged`). Dates that a
store declares missing are dropped. Only daily data are supported.

When the tracker computes diagnostics, `load_in_memory` must be written explicitly in the
recipe (the tracker reads `data["load_in_memory"]`).

### Predictor, predictand and forcing blocks

| Key | Blocks | Default | Meaning |
| --- | --- | --- | --- |
| `paths` | predictors, predictands | | Zarr stores, concatenated along time: each date is taken from the first store that holds it |
| `variables` | all | all variables of the first store | Channels to use, in this order |
| `normalizer` | all | none | Normalization, see [Normalizers](#normalizers) |
| `operator` | all | none | Element-wise transform before normalization, see [Operators](#operators) |
| `transform_to_2D` | predictors | `false` | Reshape `(C, G)` to `(C, H, W)` (regular grids only). Required by the CNN and U-Net models. Predictands have no such key: they are always `(V, GP)` inside the library |
| `num_lagged` | predictors | `0` | Number of previous days stacked with each input; samples become `(L, C, ...)` with `L = num_lagged + 1` |
| `format` | all | `auto` | Store reader: `d4d`, `anemoi` or `auto` |

Listing several stores in `paths` that cover the *same* dates does not pool them: the second
store contributes no samples. Use [`sources`](#multi-source-training) for that.

Forcings have no `paths`: they are read from the predictand stores, on the predictand grid.
The base trainer passes them to the model as `model(x, f)`; without forcings `f` is a tensor
of zeros with the shape of `y`. How a model uses them depends on its class (an extra input
for DeepESD with `f_shape`, `cond_high` for SongUNet).

`num_lagged` on the predictand block is read and stored in the checkpoint metadata, but no
dataset uses it.

### Normalizers

Normalizers are applied on the device, after the operators, by
`deep4downscaling.deep.preprocessing.InputNormalizer`. The statistics are read from the
store given in `path_reference` (a data store written by `d4d-create` or anemoi-datasets,
only that store, not every store in `paths`); the method is taken from the variable's own entry or from
`default`. A variable without a method is not normalized. An optional `fill_nan` replaces
the NaNs of the inputs after the normalization (see
[Missing values in the inputs](#missing-values-in-the-inputs)).

```yaml
normalizer:
  path_reference: path/to/y_1961-1980.zarr
  default: mean_std
  pr: std
```

| Method | Transform | Typical use |
| --- | --- | --- |
| `none` | unchanged | |
| `mean_std` | `(x - mean) / std` | predictors, temperature-like targets |
| `std` | `x / std` | precipitation (keeps zero at zero) |
| `max` | `x / max` | positive variables |
| `minmax_neg1_1` | `2 * (x - min) / (max - min) - 1` | diffusion targets (CPMGEM) |

For a variable with an [operator](#operators), the statistics are computed at training start
from the data of `path_reference` after applying the operator (for example mean and std of
`sqrt(pr)`, not of `pr`), so every method normalizes the transformed data. Values that the
operator turns into NaN (for example `sqrt` of a negative value) and the `missing_dates` of
anemoi stores are left out, and `path_reference` must hold the data, not only its statistics.
Checkpoints written by earlier versions of the library keep the raw statistics they were
trained with, so they still give the same predictions: `minmax_neg1_1` is unchanged, while
`mean_std` and `std` logged a warning and normalized the transformed data with raw
statistics. Retrain them to use the statistics of the transformed data.

The resolved normalizers (statistics, methods and `fill_nan`) are stored in the checkpoint,
so inference does not need the reference store.

#### Missing values in the inputs

A NaN in a predictor or a forcing reaches the model unchanged: the operators and the
normalization keep it, the first convolution spreads it to its neighbours, and the loss
becomes NaN. `ignore_nans` in the loss only skips NaNs of the **target**. Stores built with
anemoi-datasets and `allow_nans: true` (for example predictors upscaled from a regional
model, which have no data outside the regional domain) contain such NaNs; stores built with
`d4d-create` keep the gridpoints that are NaN at every date.

`fill_nan` in the `normalizer` block gives those values a number:

```yaml
predictors:
  normalizer:
    path_reference: path/to/x_1961-1980.zarr
    default: mean_std
    fill_nan: 0.0
```

- The fill is the **last** step, applied **after the operators and after the
  normalization**. The value is in normalized space: with `mean_std`, `0.0` is the mean of
  each variable. The statistics and the operators never see the filled value.
- It is accepted in the `predictors` and `forcings` blocks. A `predictands` block with
  `fill_nan` raises `ValueError`: the NaNs of the target mark gridpoints without data, which
  the loss skips with `ignore_nans`.
- It needs a `normalizer` block; inputs that are not normalized are not filled.
- Nothing warns when the inputs still contain NaNs. Use `d4d-inspect --scan-nans` to count
  them before training (see [`d4d-inspect`](datasets.md#d4d-inspect)).

### Operators

Operators are functions of `deep4downscaling.utils.operators`, applied per sample on the CPU
before normalization and inverted at inference after denormalization.

```yaml
operator:
  pr: sqrt          # per variable; `default:` applies to the others
```

| Name | Forward | Inverse |
| --- | --- | --- |
| `log1p` | `log(1 + x)` | `exp(x) - 1` |
| `cubic` | `x ** 3` | `x ** (1/3)` (NaN for negative values) |
| `sqrt` | `sqrt(x)` | `clip(x, 0) ** 2` |

### Multi-source training

`sources` pools several independent simulations (for example several GCM-RCM pairs). One
dataset is built per source and the samples are concatenated, so N simulations of the same
years give N times the samples. Each source is normalized on the CPU with its own
statistics, which brings simulations with different mean states to a common standardized
space.

```yaml
data:
  training_period: [1961, 1962, 1963]
  validation_period: [1967]
  predictors:                       # shared: variables, operator, methods, transform_to_2D, num_lagged
    variables:
    normalizer: {default: mean_std}
    transform_to_2D: true
  predictands:
    variables: [pr]
    normalizer: {default: std}
  sources:
    - name: GCM_A
      predictors:
        paths: [path/to/gcmA_x_hist.zarr, path/to/gcmA_x_ssp.zarr]
        normalizer: {path_reference: path/to/gcmA_x_hist.zarr}
      predictands:
        paths: [path/to/gcmA_y_hist.zarr, path/to/gcmA_y_ssp.zarr]
        normalizer: {path_reference: path/to/gcmA_y_hist.zarr}
    - name: GCM_B
      training_period: [1961, 1962]   # optional per-source period
      predictors:
        paths: [path/to/gcmB_x_hist.zarr]
        normalizer: {path_reference: path/to/gcmB_x_hist.zarr}
      predictands:
        paths: [path/to/gcmB_y_hist.zarr]
        normalizer: {path_reference: path/to/gcmB_y_hist.zarr}
```

- A source entry holds only what differs per source: `paths` and
  `normalizer.path_reference` of each block, an optional `name` and optional
  `training_period` / `validation_period`. The rest stays in the shared blocks; the
  `normalizer` of a source is merged into the shared one.
- All sources must agree on variables, grid, `transform_to_2D` and lags; a mismatch raises
  `ValueError`.
- The checkpoint stores the normalizers of the first source. At inference, set
  `normalizer_x` / `normalizer_y` / `normalizer_f` to the statistics of the simulation being
  downscaled (see [Inference](inference.md#normalizer-overrides)).
- The dataset class must accept `normalize_on_cpu` (`PyDataset` and `ResDiffPyDataset` do).

## `dataloader`

| Key | Default | Meaning |
| --- | --- | --- |
| `batch_size` | `1` (with a warning) | Samples per batch |
| `shuffle` | `false` (with a warning) | Shuffle the training samples |
| `num_workers` | `0` (with a warning) | Data loader workers |
| `pin_memory` | `true` on CUDA | Pinned host memory |
| `persistent_workers` | `true` when `num_workers > 0` | Keep workers alive between epochs |
| `prefetch_factor` | PyTorch default | Batches prefetched per worker (only with workers) |

The validation loader uses the same settings.

## Device

Training runs in a single process on one device: the GPU if CUDA is available, otherwise
the CPU. A recipe with a `hardware` block is rejected with `ValueError`, and `d4d-train`
stops when it is started as one of several parallel tasks (`srun` or `torchrun` with more
than one task).

## `model_info`

### `saving_params`

| Key | Required | Default | Meaning |
| --- | --- | --- | --- |
| `model_save_name` | yes | | Stem of the checkpoint files |
| `save_every_n_epochs` | no | none | Also keep `<name>_epoch<n>.pt` every n epochs |
| `save_every_n_steps` | no | none | Also keep `<name>_step<n>.pt` every n optimizer steps (checked at the end of each epoch) |
| `resume_checkpoint` | no | none | Checkpoint file in `outputs/models/` to resume from, see [Resume training](../how-to/resume-training.md) |

`<name>_last.pt` is always written: at the end of every epoch it replaces the one of the
previous epoch. See [Files written](#files-written) for when each checkpoint is written.

### `loss_params` and `model_params`

Both blocks name a class by `module` and `name` and pass `kwargs` to its constructor:

```yaml
loss_params:
  name: MseLoss
  module: deep4downscaling.deep.loss
  kwargs:
    ignore_nans: true
model_params:
  name: DeepESD
  module: deep4downscaling.deep.models.cnn.deepesd
  kwargs: {x_shape: [15, 16, 16], y_shape: [1, 128, 128]}
```

Always write `kwargs` (an empty mapping `{}` if there are none): without it the class is not
instantiated, and inference rebuilds the model from `model_params.kwargs` stored in the
checkpoint. See [Models](models.md) and [Losses](losses.md).

### `training_params`

| Key | Default | Meaning |
| --- | --- | --- |
| `num_epochs` | required | Number of epochs |
| `optimizer_params` | required (`lr`) | Keyword arguments of `torch.optim.Adam` (the optimizer is always Adam); `lr` is required |
| `scheduler_params` | none | Learning-rate scheduler, see below |
| `patience_early_stopping` | none (disabled) | Stop after this many epochs without a lower validation loss |
| `grad_clip` | none | Maximum L2 norm of the gradients |
| `ema_decay` | none | Keep an exponential moving average of the weights with this decay; checkpoints hold the EMA weights (and the raw training weights in `resume_state`) |
| `amp` | `false` | Mixed precision on CUDA: bfloat16 if the GPU supports it, otherwise float16 with a `GradScaler` |
| `compile` | `false` | `torch.compile` the model: `true` (mode `default`) or a mode name (`reduce-overhead`, `max-autotune`) |
| `metrics` | none | Training-time metrics, see below |
| `kwargs` | `{}` | Extra keyword arguments of the trainer's `model_backprop` (for example `noise_params` of the diffusion trainers, `members` of `EnsembleTrainer`) |
| `patching` | none | Patch-based training, `SongUNetDetTrainer` and `ResDiffTrainer` only |
| `pad_to_multiple` | none | Reflection padding of the predictand grid, `SongUNetDetTrainer` and `ResDiffTrainer` only |

#### Scheduler

```yaml
scheduler_params:
  type: LambdaLR                 # class of torch.optim.lr_scheduler
  lr_lambda: rampup_expdecay     # LambdaLR only: function of deep4downscaling.deep.schedulers
  kwargs:
    base_lr: 0.0002              # same value as optimizer_params.lr
    rampup_steps: 5000
    decay_rate: 1.0
    decay_interval: 1
    terminal_value: 1.0e-6
```

For `LambdaLR`, `kwargs` are frozen into the `lr_lambda` function; for any other type they
are passed to the scheduler constructor (so `kwargs` must be given). The scheduler is
stepped after every optimizer step, without arguments. `ReduceLROnPlateau` is the exception:
it is stepped once per epoch with the validation loss, or with the training loss when there
is no `validation_period`. `rampup_expdecay` ramps the learning rate
linearly from 0 to `base_lr` over `rampup_steps`, then decays it by `decay_rate` every
`decay_interval` steps, with a lower bound of `terminal_value`.

#### Early stopping and the best checkpoint

Every epoch ends by writing `<model_save_name>_last.pt`, which replaces the one of the
previous epoch. With a `validation_period`, an epoch whose validation loss is lower than the best so far
writes `<model_save_name>_best.pt`, with or without `patience_early_stopping`. With training-time
metrics, only epochs that meet the constraints count. `patience_early_stopping` only decides
when to stop: training stops after that many epochs without improvement. The epoch that
triggers the stop writes no checkpoint, so `_last.pt` is then the epoch before it. Without a
`validation_period` no `_best.pt` is written: use `_last.pt` or the periodic checkpoints.

#### Training-time metrics

`training_params.metrics` scores the model every epoch in the normalized model space, in
eval mode, on the validation set and, when a metric needs it, on a fixed subset of training
samples. Values are logged in the epoch line and written to
`outputs/models/<model_save_name>_metrics.csv`. Constraints exclude epochs from being the
best one.

```yaml
metrics:
  monitor:
    residual_gap: {variables: [pr]}      # metric name -> kwargs
  constraints:
    residual_gap_pr: {max: 1.25}         # <output key> -> {min, max}
  constraint_patience: 5                 # stop after 5 consecutive violating epochs
  train_subset_size: null                # null: as many samples as the validation set
```

| Metric | Outputs | Meaning |
| --- | --- | --- |
| `residual_gap` | `res_std_train_<var>`, `res_std_val_<var>`, `residual_gap_<var>` | Standard deviation of `target - prediction` on the training subset and on validation, and their ratio (validation / train) |

For models trained with `NLLGaussianLoss` or `NLLBerGammaLoss`, the prediction scored by the
metrics is the expected value of the predicted distribution, in the normalized model space
(`deep4downscaling.deep.postprocessors.expected_value`): the Gaussian mean, and
`p * (shape * scale + threshold)` for the Bernoulli-gamma.

Metrics need a `validation_period`, and trainers that override `model_backprop` must also
override `predict_batch` (`SongUNetDetTrainer` and `EnsembleTrainer` do; `CPMGEMTrainer` and
`ResDiffTrainer` do not, and raise `NotImplementedError`). `EnsembleTrainer` scores the mean of
its members. `CGANTrainer` keeps the base `predict_batch`, which scores the generator.

#### Patching and padding (SongUNet-based trainers)

```yaml
training_params:
  patching:
    enabled: true
    patch_shape_y: 128        # multiple of 2 ** (len(ch_mult) - 1)
    patch_shape_x: 128
    overlap_pix: 4            # default 4
    boundary_pix: 2           # default 2
    patch_num: 8              # random patches per image and step, default 8
  # pad_to_multiple: 16       # alternative: reflection padding, exclusive with patching
```

`patching` trains on random patches of a large domain (CorrDiff style); the backbone
channels must then be changed (see the comments in `recipes/SONG_UNET/train_asym.yaml`
and `recipes/RESDIFF/train.yaml`). `pad_to_multiple` pads a predictand grid whose size is
not a multiple of the U-Net downsampling factor and crops the prediction before the loss.
Both settings are stored in the checkpoint, so inference needs no extra keys.

## Model-specific classes

`d4d_trainer` and `d4d_pydataset` select a class by `module` and `name`; their `kwargs` are
passed to the constructor.

```yaml
d4d_trainer:
  name: ResDiffTrainer
  module: deep4downscaling.core.trainers.trainer_resdiff

d4d_pydataset:
  name: ResDiffPyDataset
  module: deep4downscaling.core.pydatasets.pydataset_resdiff
  kwargs:                      # required in this block (may be {})
    path_regressor: path/to/regressor_best.pt
```

| Class | Module | Use |
| --- | --- | --- |
| `Trainer` | `deep4downscaling.core.trainers.trainer` | Default. Calls `model(x, f)` |
| `EnsembleTrainer` | `deep4downscaling.core.trainers.trainer_ensemble` | For models with a random forward pass (`NoisyDeepESD`, `DownViT` with noise). Runs `members` forward passes per batch (`training_params.kwargs.members`, default 2, at least 2) and passes the stacked `(B, M, V, GP)` ensemble to a CRPS loss (`CRPSLoss` or `CRPSSpectralLoss`, required) |
| `CGANTrainer` | `deep4downscaling.core.trainers.trainer_cgan` | Conditional GAN: the model of the recipe is the generator, trained with the loss of the recipe (reconstruction) plus an adversarial loss against the discriminator of `d4d_trainer.kwargs.discriminator_params` (required). Other `d4d_trainer.kwargs`: `disc_optimizer_params`, `lambda_recon`, `lambda_adv`. Single process only. See [Train a conditional GAN](../how-to/cgan.md) |
| `SongUNetDetTrainer` | `deep4downscaling.core.trainers.trainer_song_unet_det` | Deterministic SongUNet: `model(x=0, t=0, cond_low=x, cond_high=f)`; optional patching and padding |
| `CPMGEMTrainer` | `deep4downscaling.core.trainers.trainer_cpmgem` | Sub-VP SDE diffusion; `training_params.kwargs.noise_params` (`beta_min`, `beta_max`, `t_min` default 1e-5) |
| `ResDiffTrainer` | `deep4downscaling.core.trainers.trainer_resdiff` | EDM residual diffusion; `training_params.kwargs.noise_params` (`P_mean`, `P_std`, `sigma_min`, `sigma_max`); needs `ResDiffPyDataset` |
| `PyDataset` | `deep4downscaling.core.pydatasets.pydataset` | Default dataset, returns `(x, y, f)` |
| `ResDiffPyDataset` | `deep4downscaling.core.pydatasets.pydataset_resdiff` | Caches the residuals of a frozen regressor and returns `(residual, c_low, c_high)` |

`ResDiffPyDataset` keyword arguments (under `d4d_pydataset.kwargs`):

| Key | Default | Meaning |
| --- | --- | --- |
| `path_regressor` | required | Checkpoint of the deterministic regressor. Its `predictands` block must equal the ResDiff one |
| `residuals.path` | required | Base path of the residuals cache (ends in `.zarr`); written once to `<path>_<training\|validation>.zarr` and reused |
| `add_pred_mean` | `true` | Pass the regressor mean as `cond_high` |
| `add_context_lowres` | `true` | Pass the predictors as `cond_low` |
| `standardize_residuals` | `false` | Standardize each residual channel; use `true` with `sigma_data: 1` |
| `regressor_batch_size` | `32` | Dates per regressor pass while computing the residuals |

See [Models](models.md) for which classes each model needs, and
[Add a model](../how-to/add-a-model.md) to write your own.

## Files written

| File | When |
| --- | --- |
| `outputs/models/<name>_last.pt` | Every epoch; replaces the one of the previous epoch |
| `outputs/models/<name>_best.pt` | Each epoch that improves the validation loss (needs a `validation_period`) |
| `outputs/models/<name>_epoch<n>.pt` | Every `save_every_n_epochs` epochs; `n` is the 0-based epoch index |
| `outputs/models/<name>_step<n>.pt` | When `save_every_n_steps` optimizer steps have passed since the last one; `n` is the global step |
| `outputs/models/<name>_metrics.csv` | Every epoch, with training-time metrics |
| `outputs/models/modelPlaceholder_monitor.pt` | First tracker diagnostic epoch (used to build the downscaler of the tracker) |
| `outputs/aux_files/` | Asym Gamma parameters, residual caches |
| `outputs/tracker/` | Tracker CSV files and figures, see [Training tracker](tracker.md) |
| `outputs/logs/train.log` | Log of the run, see [Logging](logging.md) |

A checkpoint is a dictionary saved with `torch.save`:

| Key | Content |
| --- | --- |
| `epoch`, `global_step` | Epoch index and optimizer steps at saving time |
| `train_losses`, `valid_losses` | Loss of every epoch, indexed by epoch (`valid_losses` is None without validation) |
| `best_val_loss` | Best validation loss so far, this epoch included; only with validation data |
| `model_state_dict` | Model weights (EMA weights when `ema_decay` is set), without the `torch.compile` prefix |
| `optimizer_state_dict`, `scheduler_state_dict` | Optimizer and scheduler states |
| `metadata` | `model_params` and `loss_params` (with `module`, `name`, `kwargs`), variables, grid sizes and coordinates, lags, operators, resolved normalizers, forcings and model-specific entries (noise parameters, patching, padding, regressor path) |
| `metrics_history` | Per-epoch metric rows, only with training-time metrics |
| `resume_state` | What a resumed run needs to continue exactly, see [Resuming](#resuming): raw training weights (only with `ema_decay`), `GradScaler` state, loss state, counters and random states |

`deep4downscaling.deep.utils.load_model` rebuilds the model from `metadata["model_params"]`;
the downscaler uses it. It ignores `resume_state`.

## Resuming

Set `saving_params.resume_checkpoint` to a checkpoint file in `outputs/models/` and run the
same recipe again. Training continues at the epoch after the one stored in the checkpoint.
Step-by-step guide: [Resume training](../how-to/resume-training.md).

The run continues from the state at the end of the checkpoint epoch. It restores:

- the model weights, optimizer and scheduler; with `ema_decay`, both the EMA weights and the
  raw training weights;
- the `GradScaler` state (float16 `amp`);
- the state of losses that change during training (`DWAWeightedMseLoss`). Other loss
  settings, such as the weights of `WeightedMseLoss`, are always taken from the recipe;
- the loss history, best validation loss, early-stopping and constraint counters, the
  checkpoint cadence of `save_every_n_epochs` / `save_every_n_steps`, and, with
  training-time metrics, the metrics history and the best epoch (`metadata["selection"]`);
- the Python, NumPy, PyTorch and CUDA random states.

A resumed run gives exactly the same results as a run that never stopped when it runs in a
single process with `dataloader.num_workers: 0` (or `persistent_workers: false`). It is a
valid continuation, but not bit-identical, with persistent data loader workers (the default
when `num_workers > 0`) or on GPU with non-deterministic kernels.

Checkpoints written by earlier versions have no `resume_state`. They still resume as before
(counters derived from the loss history, random states not restored and, with `ema_decay`,
training continues from the EMA weights), and one warning lists what cannot be restored.

With `ema_decay`, every checkpoint is larger by one copy of the model weights (the raw
training weights in `resume_state`).

## Related

- [Trainers API](../api/core/trainers.md)
- [PyDatasets API](../api/core/pydatasets.md)
- [Preprocessing API](../api/deep/preprocessing.md)
