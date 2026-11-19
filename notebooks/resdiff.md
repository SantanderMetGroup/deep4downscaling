# ResDiff on the CORDEX-ML-Bench Alps domain

This tutorial trains ResDiff, a residual diffusion model in the style of CorrDiff (Mardani et al., 2023), for daily precipitation on the Alps domain of the CORDEX-ML-Bench benchmark. ResDiff has two stages: a deterministic regressor (a SongUNet used without noise) predicts the conditional mean, and an EDM-preconditioned diffusion model (Karras et al., 2022) samples the residual between the target and that mean, conditioned on the predictors and on the regressor output. The regressor captures the smooth large-scale signal, and the diffusion model concentrates on small-scale stochastic structure, which needs far fewer sampling steps than direct diffusion such as [CPMGEM](cpmgem.md).

## What you will learn

- How to train the deterministic SongUNet regressor with the asymmetric loss.
- How to train the residual diffusion model on the cached residuals of that regressor.
- Why the predictand blocks of both stages must be identical.
- How to configure the EDM Heun sampler and the ensemble size at inference.

## Requirements

- **Installation.** `deep4production` installed as described in the [installation guide](https://deep4production.readthedocs.io/en/latest/getting-started/installation/).
- **Data.** The CORDEX-ML-Bench Alps domain, downloaded as in the [DeepESD tutorial](deepesd.md#data).
- **Hardware.** One CUDA GPU. Both stages use large U-Nets; reduce `batch_size` if the GPU runs out of memory, or train on several GPUs as in the [multi-GPU tutorial](deepesd_multi_gpu.md).

## Data

The data and project layout are those of the [DeepESD tutorial](deepesd.md#data):

- Predictors: 15 variables (`z`, `t`, `q`, `u`, `v` at 850, 700 and 500 hPa) from the upscaled CNRM-ALADIN63 RCM on the 2-degree 16 x 16 grid.
- Predictands: daily precipitation `pr` from the CNRM-ALADIN63 RCM on the 0.11-degree 128 x 128 grid, in mm per day.
- Training on 1961-1979 except 1967 and 1975, validation on 1967 and 1975, test on 1981.

### The model

1. **Regressor.** A SongUNet trained as a regression model: its noisy-input slot is filled with zeros, its noise label is zero, and it is conditioned only on the predictors. It predicts `y_hat = f(x)`.
2. **Residual diffusion.** A SongUNet wrapped in the EDM preconditioner. It is trained with the EDM-weighted denoising score matching loss to generate the residual `r = y - y_hat`, conditioned on the predictors (low-resolution conditioning) and on `y_hat` (high-resolution conditioning). At inference, the downscaler runs the regressor once per date, samples one residual per ensemble member with the EDM Heun sampler, and returns `y_hat + r_hat`.

## 1. Create the datasets

Both stages read the same stores as DeepESD. Create them as in [step 1 of the DeepESD tutorial](deepesd.md#1-create-the-datasets):

```bash
d4p-create datasets/predictors_1961-1980.yaml
d4p-create datasets/predictands_1961-1980.yaml
d4p-create datasets/predictors_1981-2000.yaml
```

**Expected output.** The three stores in `datasets/`.

## 2. Inspect the datasets

```bash
d4p-inspect datasets/predictors_1961-1980.zarr
d4p-inspect datasets/predictands_1961-1980.zarr
```

**Expected output.** The report described in [step 2 of the DeepESD tutorial](deepesd.md#2-inspect-the-datasets). The number of predictor variables (15) sets `cond_low_channels` in both stages, the number of predictands (1) sets `in_channels`, and the predictand grid (128 x 128) must have a height and width divisible by `2^(len(ch_mult) - 1)`.

## 3. Train

### 3.1 Train the regressor

Create `song_unet_det_asym/train.yaml`:

```yaml
run_ID: song_unet_det_asym
output_dir: .
overwrite: true

d4p_trainer:
  name: SongUNetDetTrainer
  module: deep4production.core.trainers.trainer_song_unet_det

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
    transform_to_2D: true      # no normalizer: the asymmetric loss works on raw pr

dataloader:
  batch_size: 32
  shuffle: true
  num_workers: 4

model_info:
  saving_params:
    model_save_name: SongUNet_det_asym
  loss_params:
    name: Asym
    module: deep4production.deep.loss
    kwargs:
      ref_path: ./datasets/predictands_1961-1980.zarr
      var: pr
      type: full
      asym_path: ./song_unet_det_asym/outputs/aux_files/
      asym_weight: 1.0
      cdf_pow: 2.0
      threshold: 1.0
      appendix:
      ignore_nans: true
  model_params:
    name: SongUNet
    module: deep4production.deep.models.unet.song_unet
    kwargs:
      in_channels: 1
      cond_low_channels: 15
      cond_high_channels: 0
      widen_in_downsample: false
      nf: 64
      ch_mult: [1, 2, 2, 2]
      num_res_blocks: 2
      attn_at_levels: [2, 3]
      dropout: 0.1
      fir: true
      fir_kernel: [1, 3, 3, 1]
      skip_rescale: true
      progressive_input: true
      cond_upsample: nearest
      spatial_pe_freqs: 1
  training_params:
    num_epochs: 1000
    patience_early_stopping: 30
    grad_clip: 1.0
    amp: true
    optimizer_params:
      lr: 0.0001
    ema_decay: 0.9999
    scheduler_params:
      type: ReduceLROnPlateau
      kwargs:
        mode: min
        factor: 0.5
        patience: 15
        min_lr: 1.0e-6

tracker:
  compute_diagnostics_every_n_epochs: 10
  func_module: deep4production.core.downscalers.downscaler_song_unet_det
  func_name: SongUNetDetDownscaler
  metrics:
    default:
      - [Mean, bias]
      - rmse
```

Important keys:

- `d4p_trainer`: the deterministic SongUNet trainer (zero noisy input, zero noise label, predictors as `cond_low`). It accepts any regression loss.
- `predictands`: no `normalizer` and no `operator`, because the asymmetric loss fits gamma distributions to raw precipitation. This block must be repeated unchanged in the ResDiff recipe.
- `loss_params`: `Asym` is the mean absolute error plus `asym_weight` times a term that penalises underestimation, weighted by the gamma cumulative distribution function of the target raised to `cdf_pow`. The gamma distributions are fitted per gridpoint to the days above `threshold` (mm per day) in `ref_path` and cached in `asym_path` as `shape.npy`, `scale.npy` and `loc.npy`.
- `model_params.kwargs`: `spatial_pe_freqs: 1` adds four sinusoidal channels that encode the grid position; `0` disables them.
- `training_params.amp`: mixed precision on CUDA (bfloat16 when the GPU supports it, otherwise float16 with gradient scaling).
- `scheduler_params`: any class of `torch.optim.lr_scheduler`, here `ReduceLROnPlateau` with its keyword arguments. `ReduceLROnPlateau` is stepped once per epoch with the validation loss.
- `tracker.func_module`, `tracker.func_name`: the SongUNet downscaler, needed by the tracker to predict the validation period.

Run:

```bash
d4p-train song_unet_det_asym/train.yaml
```

**Expected output.** On the first run the gamma distributions of the loss are fitted before training. The log reports the number of samples and model parameters, whether AMP is enabled, and one line per epoch with the training and validation losses. Files under `song_unet_det_asym/outputs/`: `models/SongUNet_det_asym_best.pt` (needed in step 3.2), `aux_files/shape.npy`, `scale.npy`, `loc.npy`, `tracker/` and `logs/train.log`.

To look at the regressor on its own, downscale with its own recipe, `song_unet_det_asym/inference.yaml`:

```yaml
run_ID: song_unet_det_asym
output_dir: .

input_data:
  paths:
    - ./datasets/predictors_1981-2000.zarr
  years: [1981]
  load_in_memory: true

ensemble_size: 1
model_file: SongUNet_det_asym_best.pt

d4p_downscaler:
  name: SongUNetDetDownscaler
  module: deep4production.core.downscalers.downscaler_song_unet_det

saving_info:
  file: 1981.nc
```

```bash
d4p-downscale song_unet_det_asym/inference.yaml
python plot_run.py song_unet_det_asym song_unet_det_asym/outputs/predictions/1981.nc \
    path/to/data/ALPS_domain/test/historical/target/pr_tasmax_CNRM-CM5_1981-2000.nc \
    pr song_unet_det_asym
```

![Daily maps of precipitation with the SongUNet regressor](images/song_unet_det_asym_pr_days.png)
*Target, deterministic SongUNet (asymmetric loss) prediction and difference of daily precipitation for selected test days.*

![Time-mean precipitation with the SongUNet regressor](images/song_unet_det_asym_pr_mean.png)
*Time-mean precipitation of the target and the regressor prediction over the downscaled period, and the bias.*

The regressor gives a smooth field; the diffusion stage adds the small-scale variability.

### 3.2 Train the residual diffusion model

Create `resdiff/train.yaml`:

```yaml
run_ID: resdiff
output_dir: .
overwrite: true

d4p_trainer:
  name: ResDiffTrainer
  module: deep4production.core.trainers.trainer_resdiff

d4p_pydataset:
  name: ResDiffPyDataset
  module: deep4production.core.pydatasets.pydataset_resdiff
  kwargs:
    path_regressor: ./song_unet_det_asym/outputs/models/SongUNet_det_asym_best.pt
    add_pred_mean: true
    add_context_lowres: true
    standardize_residuals: true
    residuals:
      path: ./resdiff/outputs/aux_files/residuals.zarr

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

  predictands:                 # identical to the regressor recipe
    paths:
      - ./datasets/predictands_1961-1980.zarr
    variables: [pr]
    transform_to_2D: true

dataloader:
  batch_size: 16
  shuffle: true
  num_workers: 4

model_info:
  saving_params:
    model_save_name: ResDiff
  loss_params:
    name: WeightedDenoisingScoreMatchingLoss
    module: deep4production.deep.loss
    kwargs:
      ignore_nans: false
      sigma_data: 1.0
  model_params:
    name: build_edm_model
    module: deep4production.deep.models.diffusion.edm_precond
    kwargs:
      sigma_data: 1.0
      backbone:
        name: SongUNet
        module: deep4production.deep.models.unet.song_unet
        kwargs:
          in_channels: 1
          cond_low_channels: 15
          cond_high_channels: 1
          widen_in_downsample: false
          nf: 128
          ch_mult: [1, 2, 2, 2]
          num_res_blocks: 4
          attn_at_levels: [3]
          dropout: 0.13
          fir: true
          fir_kernel: [1, 3, 3, 1]
          skip_rescale: true
          progressive_input: true
          cond_upsample: fir
          spatial_pe_freqs: 1
  training_params:
    num_epochs: 300
    patience_early_stopping: 20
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
        P_mean: -1.2
        P_std: 1.2
        sigma_min: 0.002
        sigma_max: 80.0

tracker: {}
```

Important keys:

- `d4p_pydataset`: the residual dataset. On the first run it applies the regressor to every training and validation date and caches the residuals and the regressor predictions in two Zarr stores, `residuals_training.zarr` and `residuals_validation.zarr`, next to `residuals.path`. Later runs reuse complete stores. Samples are served as (residual, predictors, regressor prediction).
- `path_regressor`: the regressor checkpoint of step 3.1. It is saved in the ResDiff checkpoint and read again by the downscaler. A relative path is resolved against the directory you run the commands from.
- `add_pred_mean`: passes the regressor prediction to the diffusion U-Net as high-resolution conditioning; hence `cond_high_channels: 1`. Keep it true for the CorrDiff configuration.
- `add_context_lowres`: passes the predictors as low-resolution conditioning (`cond_low_channels: 15`).
- `standardize_residuals`: standardizes each residual channel with the training statistics, so that the residual has unit variance and matches `sigma_data: 1`. The statistics are stored in the checkpoint and inverted by the downscaler.
- `predictands`: must be identical to the regressor's (variables, operator and normalizer), because the residual is computed as the normalized predictand minus the regressor output, which is in the regressor's space. Here neither stage normalizes `pr`. If you train an MSE regressor with `pr: std`, use the same normalizer here.
- `loss_params`, `model_params`: `build_edm_model` wraps the `backbone` SongUNet in the EDM preconditioner; `sigma_data` must be the same in the loss and the model.
- `training_params.kwargs.noise_params`: the log-normal noise distribution of EDM training (`P_mean`, `P_std`) and its range (`sigma_min`, `sigma_max`), stored in the checkpoint as the default sampling range.

Run:

```bash
d4p-train resdiff/train.yaml
```

**Expected output.** On the first run the log reports that the residual stores are being written, then the usual model, sample and epoch lines; later runs report that the residual stores are already available. Files under `resdiff/outputs/`: `aux_files/residuals_training.zarr`, `aux_files/residuals_validation.zarr`, `models/ResDiff_best.pt`, `tracker/losses.csv` and `logs/train.log`.

## 4. Downscale

### 4.1 Sampling settings

Create `resdiff/inference.yaml`:

```yaml
run_ID: resdiff
output_dir: .

input_data:
  paths:
    - ./datasets/predictors_1981-2000.zarr
  years: [1981]
  load_in_memory: true

ensemble_size: 6
model_file: ResDiff_best.pt

d4p_downscaler:
  name: ResDiffDownscaler
  module: deep4production.core.downscalers.downscaler_resdiff
  kwargs:
    # path_regressor: path/to/SongUNet_det_asym_best.pt   # only if the regressor moved
    sampling_params:
      num_steps: 18
      rho: 7.0
      S_churn: 0.0
      S_min: 0.0
      S_max: .inf
      S_noise: 1.0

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

- `d4p_downscaler`: the ResDiff downscaler. It loads the regressor from the path stored in the checkpoint, or from `path_regressor` if given.
- `ensemble_size`: number of members; each member is an independent residual sample added to the same regressor prediction.
- `sampling_params.num_steps`: number of Heun steps (default 18, the CorrDiff value).
- `sampling_params.sigma_min`, `sigma_max`: read from the checkpoint by default.
- `sampling_params.rho`: curvature of the noise schedule (default 7.0).
- `S_churn`, `S_min`, `S_max`, `S_noise`: stochastic churn of Karras et al. (2022, Algorithm 2). `S_churn: 0` gives the deterministic Heun sampler, the recommended baseline.
- `physical_bounds`: clamps precipitation to non-negative values in physical units.
- `inference_params`: `batch_size` dates sampled in parallel; `compile: true` compiles the diffusion model (the regressor runs once per date and is not compiled).

The cost per date and member is roughly one regressor evaluation plus about two diffusion-network evaluations per Heun step, much less than the hundreds of reverse-SDE steps of CPMGEM.

Run:

```bash
d4p-downscale resdiff/inference.yaml
```

**Expected output.** The log reports the loaded checkpoint and regressor, the sampler settings, the number of dates (365) and the progress of the batches. The predictions are in `resdiff/outputs/predictions/1981.nc`, with dimensions `(member, time, point)`, in mm per day.

## 5. Plot the results

Use the `plot_run.py` script of the [DeepESD tutorial](deepesd.md#5-plot-the-results). It plots the first member:

```bash
python plot_run.py resdiff resdiff/outputs/predictions/1981.nc \
    path/to/data/ALPS_domain/test/historical/target/pr_tasmax_CNRM-CM5_1981-2000.nc \
    pr resdiff
```

It writes `resdiff_pr_days.png`, `resdiff_pr_mean.png` and `resdiff_loss.png`.

![Daily maps of precipitation with ResDiff](images/resdiff_pr_days.png)
*Target, ResDiff prediction (first member) and difference of daily precipitation for selected test days.*

![Time-mean precipitation with ResDiff](images/resdiff_pr_mean.png)
*Time-mean precipitation of the target and the ResDiff prediction (first member) over the downscaled period, and the bias.*

Comparing these figures with those of the regressor (step 3.1) separates the two contributions: the regressor gives the smooth mean field, and the difference between a ResDiff member and the regressor prediction is the sampled small-scale residual.

## Monitoring the training

With `tracker: {}`, the tracker writes `resdiff/outputs/tracker/losses.csv` at the end of every epoch. The regressor recipe also computes metrics every 10 epochs with the SongUNet downscaler, written as `metric_<name>_pr.csv` and `epoch_XXXX/` folders in `song_unet_det_asym/outputs/tracker/`. For the diffusion stage, metrics require `func_module: deep4production.core.downscalers.downscaler_resdiff` and `func_name: ResDiffDownscaler`, and sample the whole validation period at each diagnostic epoch; use a large `compute_diagnostics_every_n_epochs`. See the [DeepESD tutorial](deepesd.md#monitoring-the-training) for the configuration. MLflow is not supported.

## Troubleshooting

- **Residuals computed with an old regressor.** Complete residual stores are reused without checking which regressor produced them. Delete `residuals_training.zarr` and `residuals_validation.zarr` after retraining the regressor or changing the data. Incomplete stores from a failed run are detected and recomputed.
- **Inconsistent residuals.** The `predictands` blocks of the regressor and ResDiff recipes must be identical.
- **`ResDiff downscaler needs a regressor checkpoint`, or the regressor is not found.** The stored `path_regressor` is resolved from the current directory. Run `d4p-downscale` from the project directory, or set `path_regressor` in `d4p_downscaler.kwargs`.
- **Shape errors in the diffusion U-Net.** `in_channels` must equal the number of predictands, `cond_low_channels` the number of predictors (with `add_context_lowres: true`), and `cond_high_channels` the number of predictands (with `add_pred_mean: true`).
- **Unstable diffusion training.** `sigma_data` must match in the loss and the model, and `standardize_residuals: true` is expected with `sigma_data: 1`.
- **The asymmetric loss uses old gamma parameters.** Cached `shape.npy`, `scale.npy` and `loc.npy` in `asym_path` are loaded instead of refitting. Delete them, or set `appendix`, when the reference data change.
- **Negative precipitation.** Keep `physical_bounds: {pr: [0, null]}` in the inference recipe.
- **No `_best.pt` checkpoint.** It requires a `validation_period`.
- **Tracker diagnostics fail for the SongUNet or ResDiff runs.** Set `func_module` and `func_name` to the model's downscaler.

## Next steps

- [CPMGEM](cpmgem.md): direct (single-stage) diffusion downscaling.
- [DeepESD explainability](deepesd_explainability.md): explain the deterministic SongUNet regressor with `ExplainerSongUNetDet`.
- [DeepESD](deepesd.md) and [GNN4CD](gnn4cd.md): deterministic baselines.
- [DeepESD on multiple GPUs](deepesd_multi_gpu.md): the `hardware` block applies to both stages.
- Documentation: <https://deep4production.readthedocs.io/en/latest/>.

## References

- Mardani, M., et al. (2023). Generative residual diffusion modeling for km-scale atmospheric downscaling (CorrDiff). <https://arxiv.org/abs/2309.15214>
- Karras, T., Aittala, M., Aila, T., and Laine, S. (2022). Elucidating the design space of diffusion-based generative models (EDM). NeurIPS. <https://arxiv.org/abs/2206.00364>
- Song, Y., et al. (2021). Score-based generative modeling through stochastic differential equations. ICLR. <https://arxiv.org/abs/2011.13456>
- CORDEX-ML-Bench repository: <https://github.com/WCRP-CORDEX/ml-benchmark>
- CORDEX-ML-Bench data on Zenodo: <https://zenodo.org/records/17957264>
