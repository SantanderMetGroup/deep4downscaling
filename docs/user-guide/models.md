# Models

Models live in `deep4production.deep.models`, organized by family (`cnn`, `unet`, `gnn`,
`diffusion`). A recipe selects a model by module path and class name under
`model_info.model_params`, and passes `kwargs` to its constructor. The checkpoint stores this
block, so inference rebuilds the same model.

```yaml
model_info:
  model_params:
    name: DeepESD
    module: deep4production.deep.models.cnn.deepesd
    kwargs:
      x_shape: [15, 16, 16]
      y_shape: [1, 128, 128]
```

Shapes and channel numbers (`x_shape`, `y_shape`, `cond_low_channels`, `c_low`, ...) come
from [`d4p-inspect`](datasets.md#d4p-inspect).

## Available models

| Model | Module | Class | Called as | Trainer | Downscaler | PyDataset |
| --- | --- | --- | --- | --- | --- | --- |
| DeepESD | `deep4production.deep.models.cnn.deepesd` | `DeepESD` | `model(x, f)` | `Trainer` (or `DeepESDTrainer`) | `Downscaler` | `PyDataset` |
| SMHI CNN | `deep4production.deep.models.cnn.smhi_cnn` | `SMHICNN` | `model(x)` | see note | see note | `PyDataset` |
| U-Net | `deep4production.deep.models.unet.unet` | `UNet` | `model(x)` | see note | see note | `PyDataset` |
| SongUNet (deterministic) | `deep4production.deep.models.unet.song_unet` | `SongUNet` | `model(x, t, cond_low, cond_high)` | `SongUNetDetTrainer` | `SongUNetDetDownscaler` | `PyDataset` |
| GNN4CD | `deep4production.deep.models.gnn.gnn4cd` | `GNN4CD` (graph: `build_graph`) | `model(graph)` | `GNN4CDTrainer` | `GNN4CDDownscaler` | `PyDataset` |
| ResDiff | `deep4production.deep.models.diffusion.edm_precond` | `build_edm_model` (returns `EDMPrecond` around a `SongUNet`) | `model(x, sigma, cond_low, cond_high)` | `ResDiffTrainer` | `ResDiffDownscaler` | `ResDiffPyDataset` |
| CPMGEM | `deep4production.deep.models.unet.song_unet` | `SongUNet` | `model(x, t, cond_low, cond_high)` | `CPMGEMTrainer` | `CPMGEMDownscaler` | `PyDataset` |

Module paths of the trainers, downscalers and datasets are listed in
[Training](training.md#model-specific-classes) and [Inference](inference.md#model-specific-downscalers).
Explainability is available for DeepESD (`Explainer`) and the deterministic SongUNet
(`ExplainerSongUNetDet`).

!!! note "SMHI CNN and U-Net"
    `SMHICNN.forward` and `UNet.forward` take only the predictors, while the base `Trainer`
    and `Downscaler` call `model(x, f)`. No model-specific trainer or downscaler ships for
    these models, so training them needs a subclass that overrides `model_backprop` /
    `predict_batch` and `_predict_batch` (see [Add a model](../how-to/add-a-model.md)).

## Output heads

DeepESD, SMHI CNN and U-Net choose their output head with `loss_function_name`:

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
| `y_shape` | required | `(C, H, W)` or `(C, G)` of the predictands |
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

## SMHI CNN

Dilated convolution blocks with learnable maps at the input resolution, pixel-shuffle
blocks that increase the resolution, and a bilinear interpolation to the target grid.

| Argument | Default | Meaning |
| --- | --- | --- |
| `x_shape`, `y_shape` | required | `(C, H, W)` of predictors and predictands |
| `base_channels` | `50` | Channels of the convolution blocks |
| `kernel_size` | `3` | Kernel size |
| `dilation_rates` | `[1, 2, 4, 8, 16]` | Dilation rate of each block |
| `dilated_layer_indices` | `[1, 2, 3, 4, 5]` | One entry per block, same length as `dilation_rates` |
| `pixel_shuffle_blocks` | `2` | Number of pixel-shuffle blocks |
| `pixel_shuffle_upscale_factor` | `2` | Upscale factor of each block |
| `num_pre_maps` | `10` | Learnable pre-maps |
| `use_post_map_on_last` | `true` | Post-map in the pixel-shuffle blocks |
| `loss_function_name`, `output_activation` | none | Output head |

Reference: Fuentes-Franco, R., Krus, K., Ivanov, M., Koenigk, T., Wang, F., and
Aldama-Campino, A.: Pan-European high-resolution downscaling using deep learning, Journal of
Geophysical Research: Machine Learning and Computation, 2(4), e2025JH000630,
<https://doi.org/10.1029/2025JH000630>, 2025.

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

## GNN4CD

Graph neural network on a heterogeneous graph of low- and high-resolution nodes. A GRU
encodes the time sequence of each low node, a `GraphConv` passes it to the high nodes,
`GATv2Conv` layers process the high-high graph and an MLP predicts the outputs. Grids do not
need to be regular (`transform_to_2D: false`).

| Argument | Default | Meaning |
| --- | --- | --- |
| `c_low` | required | Features per low node (predictor variables) |
| `c_rnn_out` | required | Hidden size of the GRU |
| `pred_dim` | `1` | Output variables per high node |
| `c_high` | none | Static features per high node (forcings); none uses one dummy channel |
| `channels_downscaler_low_in` | `128` | Features of each low node fed to the `GraphConv` |
| `num_lagged_predictors` | `1` | Lagged steps; must match `data.predictors.num_lagged` |
| `num_layers_rnn` | `2` | GRU layers |
| `channels_downscaler_out` | `64` | Output channels of the `GraphConv` |
| `channels_downscaler_base` | `64` | Channels per attention head of the `GATv2Conv` layers |

The graph is built by `build_graph`, referenced in the `graph` block of the training recipe.
The trainer saves its edges to `outputs/aux_files/edge_index.pt`; `GNN4CDTrainer` loads them
from `d4p_trainer.kwargs.edge_index_path` and the inference recipe reuses them with
`graph: {path: edge_index.pt}`. Batch size must be 1.

```yaml
graph:
  name: build_graph
  module: deep4production.deep.models.gnn.gnn4cd
  kwargs:
    data_high: path/to/y.zarr                 # coordinates of the high nodes
    data_low: path/to/x.zarr                  # coordinates of the low nodes
    nearest_neighbours_high_to_high: 8        # default 8, distinct, bidirectional edges
    nearest_neighbours_low_to_high: 9         # default 9
```

Reference: Blasone, V., Coppola, E., Sanguinetti, G., Arora, V., Di Gioia, S., and
Bortolussi, L. (2025). Graph neural networks for hourly precipitation projections at the
convection permitting scale with a novel hybrid imperfect framework. Environmental Data
Science, 4, e47.

Recipe: `recipes/GNN4CD`.

## ResDiff (EDMPrecond)

Residual diffusion inspired by CorrDiff (not an exact reimplementation). A separately
trained deterministic regressor (an MSE SongUNet) gives the mean; an EDM-preconditioned
SongUNet learns the distribution of the residual `y - mean` in normalized space.
`build_edm_model` builds the backbone from a nested spec and wraps it in `EDMPrecond`, which
applies the EDM scalings `c_skip`, `c_out`, `c_in` and `c_noise`.

```yaml
model_params:
  name: build_edm_model
  module: deep4production.deep.models.diffusion.edm_precond
  kwargs:
    sigma_data: 1               # default 0.5; must match the loss sigma_data
    backbone:
      module: deep4production.deep.models.unet.song_unet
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
d4p_trainer:
  name: CPMGEMTrainer
  module: deep4production.core.trainers.trainer_cpmgem
model_info:
  model_params:
    name: SongUNet
    module: deep4production.deep.models.unet.song_unet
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
