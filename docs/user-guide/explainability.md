# Explainability

```bash
d4d-explain explain.yaml
```

`d4d-explain` computes gradient-based input attribution (saliency) maps of a trained model.
For each date it differentiates a scalar `S` (one predictand, averaged or summed over a
region of the predictand grid) with respect to every predictor channel and gridpoint. The
maps show which predictor channels and regions the model relies on, for example to compare a
univariate with a multivariate model, or perfect with imperfect predictors.

The explainer (`deep4downscaling.core.explainers.explainer.Explainer`) is a subclass of the
base `Downscaler`: it reuses the checkpoint, metadata, normalizers and date handling, and
writes its output to `id_dir/outputs/xai/`.

## Scope

- Only deterministic models: checkpoints trained with `NLLBerGammaLoss` or
  `NLLGaussianLoss` are refused, because their outputs are distribution parameters.
- Models trained with lagged predictors are not supported.
- Only the `gradient` method is implemented (`integrated-gradients` raises
  `NotImplementedError`).

## Recipe

`recipes/DEEPESD_MSE/explain.yaml`:

```yaml
run_ID: DEEPESD_MSE                 # same run directory as training
output_dir: path/to/your/project

input_data:
  paths:
  - path/to/x_1961-1980.zarr
  years: [1980]
  load_in_memory: true

model_file: DeepESD_Mse_best.pt     # file in id_dir/outputs/models/

saving_info:
  file: xai_1980.nc                 # file in id_dir/outputs/xai/
  template: path/to/template.nc     # optional: masks NaN gridpoints of the target region

d4d_explainer:
  name: Explainer
  module: deep4downscaling.core.explainers.explainer

explain_params:
  method: gradient
  target_var: tasmax
  reduction: mean
  input_space: normalized
  target_space: physical
  percent: true
  time_reduction: none
  batch_size: 8
  target_region:
    type: box
    i: [40, 88]
    j: [40, 88]
```

| Key | Required | Default | Meaning |
| --- | --- | --- | --- |
| `run_ID`, `output_dir` | yes | | Run directory, the same as in training |
| `input_data` | yes | | Predictors, as in [Inference](inference.md#input_data-and-forcing_data) |
| `model_file` | yes | | Checkpoint file name in `id_dir/outputs/models/` |
| `saving_info` | yes | | `file` (required) and optional `template`. A relative `file` is written under `id_dir/outputs/xai/`, an absolute path is used as it is; missing folders are created |
| `forcing_data` | no | none | Forcings, when the model uses them |
| `ensemble_size` | no | `1` | Passed to the downscaler; not used by the attribution |
| `d4d_explainer` | no | `Explainer` | Explainer class (`module`, `name`, `kwargs`) |
| `explain_params` | no | `{}` | Keyword arguments of `explain()` |

As in [Inference](inference.md#recipe-keys), a non-empty `graph` or `unit_conversion` key is
rejected with `ValueError`.

### Explainer classes

| Class | Module | Model call |
| --- | --- | --- |
| `Explainer` | `deep4downscaling.core.explainers.explainer` | `model(x, f)` (DeepESD and other models of the base trainer) |
| `ExplainerSongUNetDet` | `deep4downscaling.core.explainers.explainer_song_unet_det` | `model(x=0, t=0, cond_low=x)` (deterministic SongUNet) |

For another forward signature, subclass `Explainer` and override `_attribution_forward`.

### `explain_params`

| Key | Default | Values | Meaning |
| --- | --- | --- | --- |
| `method` | `gradient` | `gradient` (`grad`, `saliency`) | Attribution method |
| `target_var` | the only predictand | predictand name | Variable whose response is differentiated; required for multivariate models |
| `reduction` | `mean` | `mean`, `sum` | How the target region is reduced to `S` |
| `target_region` | whole valid domain | see below | Predictand region of `S` |
| `input_space` | `normalized` | `normalized`, `raw` | Gradient with respect to normalized predictors (channels comparable) or raw predictors (physical units) |
| `target_space` | `physical` | `physical`, `model` | `S` in physical units (denormalized; comparable across models) or in model output space |
| `percent` | `true` | bool | Also write the relative views (`saliency_percent`, `channel_contribution_percent`) |
| `time_reduction` | `none` | `none`, `mean_std` | Write every date, or only temporal mean and standard deviation (lower memory) |
| `batch_size` | `32` | int | Dates per forward/backward pass |
| `verbose` | `true` | bool | Log one line per batch |

With `target_space: physical` and an operator on the target (for example `sqrt` on `pr`),
the gradient stays in operator space.

### `target_region`

| Form | Example |
| --- | --- |
| Whole valid domain | `{type: all}` (or omit `target_region`) |
| Index box, half-open like NumPy slicing | `{type: box, i: [40, 88], j: [40, 88]}` |
| Single gridpoint | `{type: point, i: 64, j: 64}` |
| Geographic box (nearest gridpoints, inclusive) | `{type: box, lat: [44, 48], lon: [5, 15]}` |
| Geographic point | `{type: point, lat: 46.0, lon: 10.0}` |
| Flat (1D) predictand grids | `{type: box, g: [0, 500]}` |

`i` indexes rows (`H_y`), `j` columns (`W_y`). The region is intersected with the
gridpoints that have target data: the valid (non-NaN) mask of the template when one is given,
otherwise the gridpoints that had target data in training.

## Output

One NetCDF file at `id_dir/outputs/xai/<saving_info.file>` (or at `saving_info.file` when it is an absolute path). Dimensions are `time`, `var_x`
(predictor channels) and the predictor grid (`y_x`, `x_x` for 2D predictors, `gridpoint_x`
otherwise); predictor latitudes and longitudes are attached when available.

With `time_reduction: none`:

| Variable | Dimensions | Meaning |
| --- | --- | --- |
| `saliency` | `time`, `var_x`, grid | Signed gradient `dS/dx` |
| `channel_importance` | `time`, `var_x` | Mean of `abs(saliency)` over the grid, per channel |
| `saliency_percent` | `time`, `var_x`, grid | Share (%) of each pixel and channel in the per-date total of `abs(saliency)` |
| `channel_contribution_percent` | `time`, `var_x` | Share (%) of each channel, sums to 100 per date |

With `time_reduction: mean_std`: `saliency_mean`, `saliency_std`,
`channel_importance_mean` and, with `percent`, `saliency_percent_mean` and
`channel_contribution_percent_mean`.

The global attributes record `method`, `target_var`, `reduction`, `target_region`,
`input_space`, `target_space` and `time_reduction`. With `input_space: raw`, the percent
views are computed in normalized space so that predictors of small physical magnitude
(for example specific humidity) do not dominate.

## Related

- [Explainers API](../api/core/explainers.md)
- [Inference](inference.md)
- [DeepESD explainability tutorial](../tutorials/index.md)
