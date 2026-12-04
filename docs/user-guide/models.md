# Models

Models live in `deep4downscaling.deep.models`, organized by family (`cnn`, `unet`,
`diffusion`). A recipe selects a model by module path and class name under
`model_info.model_params`, and passes `kwargs` to its constructor. The checkpoint stores this
block, so inference rebuilds the same model.

```yaml
model_info:
  model_params:
    name: DeepESD
    module: deep4downscaling.deep.models.cnn.deepesd
    kwargs:
      x_shape: [15, 16, 16]
      y_shape: [1, 128, 128]
```

Shapes and channel numbers (`x_shape`, `y_shape`, `cond_low_channels`, ...) come
from [`d4d-inspect`](datasets.md#d4d-inspect).

## Tensor layout

Inside the library the predictand is always flat, with V variables and GP gridpoints
(GP = H * W for a gridded predictand, in row-major order):

| Tensor | Layout |
| --- | --- |
| Predictors | `(B, C, H, W)` with `transform_to_2D: true`, else `(B, C, G)` |
| Target and forcings | `(B, V, GP)` |
| Output of a deterministic model | `(B, V, GP)` |
| Output with `NLLGaussianLoss` | `(B, V, 2, GP)`: mean and log-variance |
| Output with `NLLBerGammaLoss` | `(B, 1, 3, GP)`: `p`, log-shape and log-scale |

`y_shape` only describes the predictand (`[V, H, W]` or `[V, GP]`). The loss functions raise a
`ValueError` for any other layout. SongUNet and the diffusion models work on images
internally; their trainers and downscalers reshape the target to `(B, V, H, W)` for the
model and flatten its output. The layout is internal: prediction files keep the grid of the
data.

## Available models

| Model | Module | Class | Called as | Trainer | Downscaler | PyDataset |
| --- | --- | --- | --- | --- | --- | --- |
| DeepESD | `deep4downscaling.deep.models.cnn.deepesd` | `DeepESD` | `model(x, f)` | `Trainer` (or `DeepESDTrainer`) | `Downscaler` | `PyDataset` |
| U-Net | `deep4downscaling.deep.models.unet.unet` | `UNet` | `model(x)` | see note | see note | `PyDataset` |
| SongUNet (deterministic) | `deep4downscaling.deep.models.unet.song_unet` | `SongUNet` | `model(x, t, cond_low, cond_high)` | `SongUNetDetTrainer` | `SongUNetDetDownscaler` | `PyDataset` |
| ResDiff | `deep4downscaling.deep.models.diffusion.edm_precond` | `build_edm_model` (returns `EDMPrecond` around a `SongUNet`) | `model(x, sigma, cond_low, cond_high)` | `ResDiffTrainer` | `ResDiffDownscaler` | `ResDiffPyDataset` |
| CPMGEM | `deep4downscaling.deep.models.unet.song_unet` | `SongUNet` | `model(x, t, cond_low, cond_high)` | `CPMGEMTrainer` | `CPMGEMDownscaler` | `PyDataset` |

Module paths of the trainers, downscalers and datasets are listed in
[Training](training.md#model-specific-classes) and [Inference](inference.md#model-specific-downscalers).
Explainability is available for DeepESD (`Explainer`) and the deterministic SongUNet
(`ExplainerSongUNetDet`).

!!! note "U-Net"
    `UNet.forward` takes only the predictors, while the base `Trainer`
    and `Downscaler` call `model(x, f)`. No model-specific trainer or downscaler ships for
    this model, so training it needs a subclass that overrides `model_backprop` /
    `predict_batch` and `_predict_batch` (see [Add a model](../how-to/add-a-model.md)).

## Output heads

DeepESD and U-Net choose their output head with `loss_function_name`:

| `loss_function_name` | Output | Use with |
| --- | --- | --- |
| `NLLGaussianLoss` | mean and log-variance per predictand | `NLLGaussianLoss` |
| `NLLBerGammaLoss` | `p` (sigmoid), log-shape and log-scale; one predictand | `NLLBerGammaLoss` |
| other or none | one channel per predictand, through `output_activation` | deterministic losses |

`output_activation` applies an activation to selected output channels, for example a ReLU
on precipitation:

```yaml
output_activation:
  pr:
    module: torch.nn      # default torch.nn
    name: ReLU
    idx: 0                # output channel
    # kwargs: {}          # optional constructor arguments
```

## DeepESD

Three convolutional layers followed by a fully connected layer that maps the flattened
feature maps to the predictand grid. Optional forcings are flattened, projected and added
to the features. Requires `transform_to_2D: true` on the predictors.

| Argument | Default | Meaning |
| --- | --- | --- |
| `x_shape` | required | `(C, H, W)` of the predictors |
| `y_shape` | required | `(V, H, W)` or `(V, GP)` of the predictands (it describes the grid; the output is flat) |
| `f_shape` | none | Shape of the forcings; enables the forcing input |
| `filters` | `[50, 25, 10]` | Filters of the three convolutions |
| `kernel_size` | `3` | Kernel size (padding keeps the size) |
| `loss_function_name` | none | Output head |
| `output_activation` | none | Per-variable activations of the deterministic head |

Reference: Baño-Medina, J., Manzanas, R., Cimadevilla, E., Fernández, J., González-Abad, J.,
Cofiño, A. S., and Gutiérrez, J. M.: Downscaling multi-model climate projection ensembles
with deep learning (DeepESD): contribution to CORDEX EUR-44, Geosci. Model Dev., 15,
6747–6758, <https://doi.org/10.5194/gmd-15-6747-2022>, 2022.

Recipes: `recipes/DEEPESD_MSE`, `recipes/DEEPESD_ASYM`, `recipes/DEEPESD_BG`.

## U-Net

Four encoder levels, three decoder levels with skip connections, `num_final_res_increases`
extra upsampling stages beyond the input resolution, and 1x1 output convolutions.

| Argument | Default | Meaning |
| --- | --- | --- |
| `x_shape`, `y_shape` | required | `(C, H, W)` of predictors and predictands |
| `input_padding` | required | Padding of the predictors `(left, right, top, bottom)` |
| `kernel_size` | required | Kernel size of the convolution blocks |
| `padding` | required | Padding of the convolutions (int or `same`) |
| `batch_norm` | required | Batch normalization in the convolution blocks |
| `trans_conv` | required | Transposed convolutions (otherwise nearest upsampling and a convolution) |
| `num_final_res_increases` | required | Extra upsampling stages, each doubling the resolution |
| `base_channels` | `64` | Channels of the first level (doubled at each level) |
| `loss_function_name`, `output_activation` | none | Output head |

Reference: González-Abad, J., and Gutiérrez, J. M.: Are deep learning methods suitable for
downscaling global climate projections? An intercomparison for temperature and
precipitation over Spain, Artificial Intelligence for the Earth Systems, 4(4), 240121, 2025.

## SongUNet

Generalized NCSN++ U-Net with a noise-label embedding and two conditioning streams:
`cond_low` (low resolution, upsampled inside the network) and `cond_high` (already on the
target grid). It is the backbone of the diffusion models and, with `x = 0` and `t = 0`, a
deterministic regressor (`SongUNetDetTrainer`). Every spatial size seen by the network must
be a multiple of `2 ** (len(ch_mult) - 1)`; use `pad_to_multiple` or `patching`
([Training](training.md#patching-and-padding-songunet-based-trainers)) otherwise.

| Argument | Default | Meaning |
| --- | --- | --- |
| `in_channels` | required | Channels of `x` and of the output (number of predictands) |
| `cond_low_channels` | `0` | Channels of `cond_low` (predictors) |
| `cond_high_channels` | `0` | Channels of `cond_high` (forcings, regression mean) |
| `nf` | `128` | Base width |
| `ch_mult` | `(1, 2, 2, 2)` | Channel multiplier per level |
| `num_res_blocks` | `4` | Residual blocks per encoder level |
| `attn_at_levels` | `(2, 3)` | Levels with self-attention |
| `dropout` | `0.1` | Dropout in the residual blocks |
| `fir`, `fir_kernel` | `true`, `(1, 3, 3, 1)` | FIR up/downsampling |
| `skip_rescale` | `true` | Divide residual sums by `sqrt(2)` |
| `progressive_input` | `true` | Mix a downsampled input into each encoder level |
| `cond_upsample` | `fir` | Upsampling of `cond_low`: `fir` or `nearest` |
| `spatial_pe_freqs` | `0` | Spatial positional embedding frequencies (adds `4 * K` channels) |
| `widen_in_downsample` | `false` | Legacy layout of the downsampling block (detected from old checkpoints) |

Reference: Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S., and Poole, B.
(2020). Score-based generative modeling through stochastic differential equations. arXiv
preprint arXiv:2011.13456.

Recipe: `recipes/SONG_UNET_DET_ASYM`.

## ResDiff (EDMPrecond)

Residual diffusion inspired by CorrDiff (not an exact reimplementation). A separately
trained deterministic regressor (an MSE SongUNet) gives the mean; an EDM-preconditioned
SongUNet learns the distribution of the residual `y - mean` in normalized space.
`build_edm_model` builds the backbone from a nested spec and wraps it in `EDMPrecond`, which
applies the EDM scalings `c_skip`, `c_out`, `c_in` and `c_noise`.

```yaml
model_params:
  name: build_edm_model
  module: deep4downscaling.deep.models.diffusion.edm_precond
  kwargs:
    sigma_data: 1               # default 0.5; must match the loss sigma_data
    backbone:
      module: deep4downscaling.deep.models.unet.song_unet
      name: SongUNet
      kwargs:
        in_channels: 1          # residual channels (= predictands)
        cond_low_channels: 12   # predictors
        cond_high_channels: 1   # regression mean
```

Use it with `WeightedDenoisingScoreMatchingLoss`, `ResDiffTrainer`, `ResDiffPyDataset` and
`ResDiffDownscaler`. The regressor's `predictands` block (variables, operator, normalizer)
must equal the ResDiff one, and `standardize_residuals: true` goes with `sigma_data: 1`.

References: Karras, T., Aittala, M., Aila, T., and Laine, S. (2022). Elucidating the design
space of diffusion-based generative models. Advances in Neural Information Processing
Systems, 35, 26565–26577. Mardani, M., Brenowitz, N., Cohen, Y., Pathak, J., Chen, C. Y.,
Liu, C. C., et al. (2025). Residual corrective diffusion modeling for km-scale atmospheric
downscaling. Communications Earth & Environment, 6(1), 124.

Recipe: `recipes/RESDIFF`.

## CPMGEM setup

Direct-generation diffusion with a continuous-time sub-VP SDE: the SongUNet predicts the
noise of the high-resolution field conditioned on the low-resolution predictors
(`cond_high_channels: 0`). The CPMGEM recipe follows the paper: `sqrt` on `pr`,
`minmax_neg1_1` on every target, `MseLoss`, EMA, a warm-up scheduler and no early stopping.

```yaml
d4d_trainer:
  name: CPMGEMTrainer
  module: deep4downscaling.core.trainers.trainer_cpmgem
model_info:
  model_params:
    name: SongUNet
    module: deep4downscaling.deep.models.unet.song_unet
    kwargs: {in_channels: 1, cond_low_channels: 15, cond_high_channels: 0, cond_upsample: nearest}
  training_params:
    kwargs:
      noise_params: {beta_min: 0.1, beta_max: 20.0, t_min: 1.0e-5}
```

Reference: Addison, H., Kendon, E. J., Ravuri, S., Aitchison, L., and Watson, P. A. Machine
learning emulation of precipitation from km-scale UK regional climate simulations using a
diffusion model. Journal of Advances in Modeling Earth Systems, 18(3), e2025MS005140
(preprint arXiv:2407.14158).

Recipe: `recipes/CPMGEM`.

## Related

- [Models API](../api/deep/models.md)
- [Losses](losses.md)
- [Add a model](../how-to/add-a-model.md)
