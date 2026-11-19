# CPMGEM on the CORDEX-ML-Bench Alps domain

This tutorial trains CPMGEM (Addison et al., 2024), a score-based diffusion model that generates high-resolution precipitation conditioned on coarse predictors, on the Alps domain of the CORDEX-ML-Bench benchmark. CPMGEM learns to remove noise added by a continuous-time sub-VP stochastic differential equation (SDE); at inference, integrating the reverse SDE from pure noise produces one plausible precipitation field per run, so repeated runs give an ensemble. The data steps are those of the [DeepESD tutorial](deepesd.md); this tutorial focuses on what differs for diffusion models.

## What you will learn

- How to transform a skewed predictand (square root, then scaling to [-1, 1]) for diffusion training.
- How to configure the CPMGEM trainer, the conditioned SongUNet backbone, the noise schedule, EMA and the learning-rate warm-up.
- How the best checkpoint and early stopping behave when you train for a fixed number of epochs.
- How to set the sampling parameters and the ensemble size at inference, and what they cost.

## Requirements

- **Installation.** `deep4production` installed as described in the [installation guide](https://deep4production.readthedocs.io/en/latest/getting-started/installation/).
- **Data.** The CORDEX-ML-Bench Alps domain, downloaded as in the [DeepESD tutorial](deepesd.md#data).
- **Hardware.** One CUDA GPU. The backbone is a large U-Net, training runs for hundreds of epochs, and sampling needs hundreds of network evaluations per date and member. Reduce `batch_size` if the GPU runs out of memory; the [multi-GPU tutorial](deepesd_multi_gpu.md) shows how to spread training over several GPUs.

## Data

The data and project layout are those of the [DeepESD tutorial](deepesd.md#data):

- Predictors: 15 variables (`z`, `t`, `q`, `u`, `v` at 850, 700 and 500 hPa) from the upscaled CNRM-ALADIN63 RCM on the 2-degree 16 x 16 grid.
- Predictands: daily precipitation `pr` from the CNRM-ALADIN63 RCM on the 0.11-degree 128 x 128 grid.
- Training on 1961-1979 except 1967 and 1975, validation on 1967 and 1975, test on 1981.

### The model

CPMGEM uses the sub-VP SDE of Song et al. (2021) with a linear noise rate between `beta_min` and `beta_max`. During training, the trainer draws a time `t` uniformly in `[t_min, 1]` and Gaussian noise, perturbs the transformed precipitation field according to the SDE, and trains the network to predict that noise with a mean squared error loss. The network is a SongUNet (NCSN++ U-Net) that receives the noisy field, the time label and the predictors, upsampled to the 128 x 128 grid, as low-resolution conditioning. At inference, the CPMGEM downscaler integrates the reverse SDE with an Euler-Maruyama scheme from noise to a precipitation field, independently for every ensemble member.

## 1. Create the datasets

CPMGEM reads the same stores as DeepESD. Create them as in [step 1 of the DeepESD tutorial](deepesd.md#1-create-the-datasets):

```bash
d4p-create datasets/predictors_1961-1980.yaml
d4p-create datasets/predictands_1961-1980.yaml
d4p-create datasets/predictors_1981-2000.yaml
```

**Expected output.** The three stores in `datasets/`. No data-side change is needed when you switch architectures.

## 2. Inspect the datasets

```bash
d4p-inspect datasets/predictors_1961-1980.zarr
d4p-inspect datasets/predictands_1961-1980.zarr
```

**Expected output.** The report described in [step 2 of the DeepESD tutorial](deepesd.md#2-inspect-the-datasets). For CPMGEM:

- the number of predictor variables (15) sets `cond_low_channels`;
- the number of predictands (1) sets `in_channels`;
- the predictand grid (16384 = 128 x 128 gridpoints, `Regular grid: True`) must be an image whose height and width are divisible by `2^(len(ch_mult) - 1)`, here 8;
- the minimum and maximum of `pr` are used, after the square root, by the `minmax_neg1_1` normalizer.

## 3. Train

Create `cpmgem/train.yaml`:

```yaml
run_ID: cpmgem
output_dir: .
overwrite: true

# --- Trainer ---
d4p_trainer:
  name: CPMGEMTrainer
  module: deep4production.core.trainers.trainer_cpmgem

# --- Training data ---
data:
  load_in_memory: true
  training_period: [1961, 1962, 1963, 1964, 1965, 1966, 1968, 1969, 1970,
                    1971, 1972, 1973, 1974, 1976, 1977, 1978, 1979]
  validation_period: [1967, 1975]

  predictors:
    paths:
      - ./datasets/predictors_1961-1980.zarr
    variables:
    normalizer:
      path_reference: ./datasets/predictors_1961-1980.zarr
      default: mean_std
    transform_to_2D: true

  predictands:
    paths:
      - ./datasets/predictands_1961-1980.zarr
    variables: [pr]
    operator:
      pr: sqrt
    normalizer:
      path_reference: ./datasets/predictands_1961-1980.zarr
      default: minmax_neg1_1
    transform_to_2D: true

# --- Data loader ---
dataloader:
  batch_size: 16
  shuffle: true
  num_workers: 4

# --- Model, loss and training ---
model_info:
  saving_params:
    model_save_name: CPMGEM
    save_every_n_epochs: 50
  loss_params:
    name: MseLoss
    module: deep4production.deep.loss
    kwargs:
      ignore_nans: false
  model_params:
    name: SongUNet
    module: deep4production.deep.models.unet.song_unet
    kwargs:
      in_channels: 1
      cond_low_channels: 15
      cond_high_channels: 0
      widen_in_downsample: false
      nf: 128
      ch_mult: [1, 2, 2, 2]
      num_res_blocks: 4
      attn_at_levels: [3]
      dropout: 0.1
      fir: true
      fir_kernel: [1, 3, 3, 1]
      skip_rescale: true
      progressive_input: true
      cond_upsample: nearest
  training_params:
    num_epochs: 400
    patience_early_stopping: 400
    optimizer_params:
      lr: 0.0002
    ema_decay: 0.9999
    grad_clip: 1.0
    scheduler_params:
      type: LambdaLR
      lr_lambda: rampup_expdecay
      kwargs:
        base_lr: 0.0002
        rampup_steps: 5000
        decay_rate: 1.0
        decay_interval: 1
        terminal_value: 1.0e-6
    kwargs:
      noise_params:
        beta_min: 0.1
        beta_max: 20.0
        t_min: 1.0e-5

# --- Monitoring ---
tracker: {}
```

Important keys:

- `d4p_trainer`: the CPMGEM trainer, which implements the sub-VP SDE training step and stores the noise parameters in the checkpoint for the downscaler.
- `predictands.operator` and `predictands.normalizer`: precipitation is first transformed with a square root, which compresses the upper tail, and then scaled to [-1, 1] with `minmax_neg1_1`. The minimum and maximum after the square root are derived from the statistics of the store, so the store does not need to be recreated. The downscaler applies the inverse transformations to the samples.
- `loss_params`: mean squared error on the predicted noise. The noise has no missing values, so `ignore_nans: false`.
- `model_params.kwargs`: `in_channels` is the number of predictands, `cond_low_channels` the number of predictors, and `cond_high_channels: 0` disables high-resolution conditioning. `nf`, `ch_mult`, `num_res_blocks` and `attn_at_levels` set the width, depth and attention levels of the U-Net; `cond_upsample: nearest` upsamples the predictors to the predictand grid.
- `training_params.kwargs.noise_params`: `beta_min` and `beta_max` define the noise schedule, and `t_min` the smallest time drawn in training. They are saved in the checkpoint.
- `ema_decay`: an exponential moving average of the weights is kept, and the checkpoints hold the averaged weights.
- `grad_clip`: the gradient norm is clipped to this value.
- `scheduler_params`: `LambdaLR` with `rampup_expdecay` warms the learning rate up linearly over `rampup_steps` optimizer steps; with `decay_rate: 1.0` it then stays constant.
- `patience_early_stopping`, `save_every_n_epochs`: diffusion models are usually trained for a fixed number of epochs. Setting the patience equal to `num_epochs` keeps early stopping from interrupting training; removing the key has the same effect. `CPMGEM_best.pt` is written whenever the validation loss improves, with or without a patience. `save_every_n_epochs` adds `CPMGEM_epoch<N>.pt` checkpoints.
- `tracker: {}`: records the losses only (see [Monitoring the training](#monitoring-the-training)).

Run:

```bash
d4p-train cpmgem/train.yaml
```

**Expected output.** The log reports the scheduler, the number of samples and model parameters, and one line per epoch with the learning rate and the training and validation losses. The learning rate grows during the warm-up. The validation loss of a diffusion model is noisy, because it depends on the random times and noise drawn. Files under `cpmgem/outputs/`: `models/CPMGEM_best.pt`, `models/CPMGEM_epoch<N>.pt`, `tracker/losses.csv` and `logs/train.log`.

## 4. Downscale

### 4.1 Sampling settings

Create `cpmgem/inference.yaml`:

```yaml
run_ID: cpmgem
output_dir: .

input_data:
  paths:
    - ./datasets/predictors_1981-2000.zarr
  years: [1981]
  load_in_memory: true

ensemble_size: 6
model_file: CPMGEM_best.pt

d4p_downscaler:
  name: CPMGEMDownscaler
  module: deep4production.core.downscalers.downscaler_cpmgem
  kwargs:
    sampling_params:
      num_steps: 1000
      denoise: true

physical_bounds:
  pr: [0, null]

saving_info:
  file: 1981.nc

inference_params:
  batch_size: 4
  amp_dtype:
  compile: false
```

Important keys:

- `d4p_downscaler`: the CPMGEM downscaler, which replaces the single forward pass of the base downscaler with a reverse-SDE sampling chain per member.
- `ensemble_size`: number of members; each one starts from independent noise.
- `sampling_params.num_steps`: number of reverse-SDE steps (default 500). The paper uses 1000; fewer steps are faster and coarser.
- `sampling_params.denoise`: if true (default), the last step is noise-free, which gives a sharper field.
- `sampling_params.beta_min`, `beta_max`: read from the checkpoint; override them only if you know why.
- `sampling_params.t_min`: the smallest time reached by the sampler, 1e-3 by default. It is independent of the `t_min` used in training.
- `physical_bounds`: clamps precipitation to non-negative values after the inverse transformations.
- `inference_params.batch_size`: number of dates whose chains run in parallel on the GPU. `amp_dtype` (`bfloat16` or `float16`) enables mixed precision and `compile: true` compiles the network, which pays off over many steps.

The cost is roughly `ensemble_size x num_steps` network evaluations per date. For a quick check, use `num_steps: 50` and `ensemble_size: 1`.

Run:

```bash
d4p-downscale cpmgem/inference.yaml
```

**Expected output.** The log reports the loaded checkpoint, the number of dates (365) and the progress of the batches. The predictions are in `cpmgem/outputs/predictions/1981.nc`, with dimensions `(member, time, point)` and one independent sample per member, in mm per day.

Typical summaries of the ensemble:

```python
import xarray as xr

pred = xr.open_dataset("cpmgem/outputs/predictions/1981.nc")
ensemble_mean = pred["pr"].mean("member")
ensemble_spread = pred["pr"].std("member")
```

## 5. Plot the results

Use the `plot_run.py` script of the [DeepESD tutorial](deepesd.md#5-plot-the-results). It plots the first member:

```bash
python plot_run.py cpmgem cpmgem/outputs/predictions/1981.nc \
    path/to/data/ALPS_domain/test/historical/target/pr_tasmax_CNRM-CM5_1981-2000.nc \
    pr cpmgem
```

It writes `cpmgem_pr_days.png`, `cpmgem_pr_mean.png` and `cpmgem_loss.png`.

![Daily maps of precipitation with CPMGEM](images/cpmgem_pr_days.png)
*Target, CPMGEM prediction (first member) and difference of daily precipitation for selected test days.*

![Time-mean precipitation with CPMGEM](images/cpmgem_pr_mean.png)
*Time-mean precipitation of the target and the CPMGEM prediction (first member) over the downscaled period, and the bias.*

A single member is one of many plausible fields; on a given day it is not expected to match the target gridpoint by gridpoint. Assess it through statistics such as the time mean, percentiles and spatial structure, and use the ensemble mean and spread for point-wise comparisons.

## Monitoring the training

With `tracker: {}`, the tracker writes `cpmgem/outputs/tracker/losses.csv` (columns `epoch`, `train_loss`, `val_loss`) at the end of every epoch. Metrics and maps are possible, but each diagnostic epoch downscales the whole validation period, which for a diffusion model means a full sampling chain per date. If you want them, point the tracker at the CPMGEM downscaler and use a large interval:

```yaml
tracker:
  compute_diagnostics_every_n_epochs: 50
  func_module: deep4production.core.downscalers.downscaler_cpmgem
  func_name: CPMGEMDownscaler
  metrics:
    default:
      - [Mean, bias]
```

The tracker downscaler uses the default sampling settings (500 steps, one member). The metric CSV files and the `epoch_XXXX/` folders are described in the [DeepESD tutorial](deepesd.md#monitoring-the-training). MLflow is not supported.

## Troubleshooting

- **`CPMGEM_best.pt` does not exist.** The best checkpoint is written only when a validation period is given. Set `validation_period`, or use a periodic checkpoint (`CPMGEM_epoch<N>.pt`) as `model_file`.
- **Shape errors in the U-Net.** `in_channels` must equal the number of predictands and `cond_low_channels` the number of predictor variables. The predictand height and width must be divisible by `2^(len(ch_mult) - 1)`; both data blocks need `transform_to_2D: true`.
- **`KeyError: 'noise_params'`.** The CPMGEM trainer requires `training_params.kwargs.noise_params`.
- **`LambdaLR requires 'lr_lambda'`.** Add `lr_lambda: rampup_expdecay` to `scheduler_params`.
- **Negative precipitation.** Add `physical_bounds: {pr: [0, null]}` to the inference recipe.
- **Very slow inference.** Reduce `num_steps` or `ensemble_size`, increase `inference_params.batch_size`, or enable `amp_dtype: bfloat16` on recent GPUs.
- **Very slow training epochs.** Tracker metrics or maps with the CPMGEM downscaler sample the whole validation period; increase `compute_diagnostics_every_n_epochs` or record only the losses.
- **`Temporal frequency different from daily not implemented.`** Recreate the stores with `freq: 1D`.

## Next steps

- [ResDiff](resdiff.md): a two-stage alternative in which a regressor predicts the mean and a diffusion model samples only the residual, with far fewer sampling steps.
- [DeepESD](deepesd.md): the deterministic baseline and the Bernoulli-gamma model for precipitation.
- [GNN4CD](gnn4cd.md): graph neural network downscaling.
- [DeepESD on multiple GPUs](deepesd_multi_gpu.md): the `hardware` block applies to any trainer.
- Documentation: <https://deep4production.readthedocs.io/en/latest/>.

## References

- Addison, H., et al. (2024). Machine learning emulation of precipitation from km-scale regional climate simulations using a diffusion model. <https://arxiv.org/abs/2407.14158>
- Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S., and Poole, B. (2021). Score-based generative modeling through stochastic differential equations. ICLR. <https://arxiv.org/abs/2011.13456>
- CORDEX-ML-Bench repository: <https://github.com/WCRP-CORDEX/ml-benchmark>
- CORDEX-ML-Bench data on Zenodo: <https://zenodo.org/records/17957264>
