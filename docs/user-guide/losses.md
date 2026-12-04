# Loss functions

Loss functions live in [`deep4downscaling.deep.loss`](../api/deep/loss.md) and are all
re-exported by the package, so recipes always use `module: deep4downscaling.deep.loss`:

```yaml
model_info:
  loss_params:
    name: MseLoss
    module: deep4downscaling.deep.loss
    kwargs:
      ignore_nans: true
```

The trainers call `loss_function(target=y, output=prediction)` (the diffusion losses also
receive the noise level). With `ignore_nans: true` the gridpoints where the target is NaN
are left out.

## Available losses

| Class | Formulation | Model output | Typical use |
| --- | --- | --- | --- |
| `MseLoss` | `mean((y - y_hat)^2)` | same shape as the target | Deterministic regression (temperature, deterministic SongUNet, CPMGEM noise) |
| `MaeLoss` | `mean(abs(y - y_hat))` | same shape as the target | Deterministic regression |
| `WeightedMseLoss` | `sum_c(w_c * MSE_c) / sum_c(w_c)` | same shape as the target | Multivariate targets with fixed channel priorities |
| `DWAWeightedMseLoss` | as `WeightedMseLoss`, weights `N * softmax(r_c / T)` from each channel's loss descent rate, updated every epoch | same shape as the target | Multivariate targets where one channel learns slowly |
| `QuantisedMSELoss` | `MSE + alpha * QMSE`, QMSE the mean of per-bin MSEs weighted by the inverse bin counts (bins from quantiles of a reference store) | same shape as the target, one variable | Univariate targets with rare large values |
| `Asym` | `mean(abs(y - y_hat)) + asym_weight * mean(F(y)^cdf_pow * max(0, y - y_hat))`, `F` a Gamma CDF fitted per gridpoint | same shape as the target, one variable | Precipitation, penalizing underestimation of extremes |
| `NLLGaussianLoss` | `mean(0.5 * exp(-log_var) * (y - mean)^2 + 0.5 * log_var)` | `(B, V, 2, GP)`: mean, log-variance | Probabilistic temperature-like targets |
| `NLLBerGammaLoss` | Bernoulli NLL of occurrence plus Gamma NLL of the amount on wet gridpoints | `(B, 1, 3, GP)`: `p`, log-shape, log-scale | Probabilistic precipitation |
| `CRPSSpectralLoss` | fair CRPS of the ensemble + `lambda_spectral` * CRPS of the 2-D FFT coefficients | ensemble members (list or tensor) | Ensemble generators |
| `WeightedDenoisingScoreMatchingLoss` | `mean(lambda(sigma) * (D_theta - y)^2)`, `lambda = (sigma_data^2 + sigma^2) / (sigma_data * sigma)^2` | denoised prediction of `EDMPrecond` | ResDiff (EDM diffusion) |
| `BinaryCrossEntropyLoss` | BCE with logits of `y >= threshold` | logits | Precipitation occurrence |
| `BernoulliFocalLoss` | `mean(-alpha_t * (1 - p_t)^gamma * log(p_t))` on `y >= threshold` | logits | Occurrence with strong class imbalance |

## Arguments

| Class | Arguments (defaults) |
| --- | --- |
| `MseLoss`, `MaeLoss` | `ignore_nans` (required) |
| `WeightedMseLoss` | `weights` (one per predictand, in `predictands.variables` order), `ignore_nans` (false), `normalize_weights` (true) |
| `DWAWeightedMseLoss` | `num_channels`, `temperature` (2.0), `ignore_nans` (false), `normalize_weights` (true) |
| `QuantisedMSELoss` | `zarr_path`, `var`, `alpha` (1.0), `n_quantiles` (10), `threshold` (none), `ignore_nans` (true) |
| `Asym` | `ref_path` (`.zarr` or `.nc`), `var`, `ignore_nans`, `asym_path`, `type` (`full` or `per_year`, default `full`), `asym_weight` (1.0), `cdf_pow` (2.0), `threshold` (1.0), `appendix` (none) |
| `NLLGaussianLoss` | `ignore_nans` (required) |
| `NLLBerGammaLoss` | `ignore_nans` (required), `threshold` (none; in normalized units when the predictand has a normalizer) |
| `CRPSSpectralLoss` | `ignore_nans`, `H_shape`, `W_shape`, `beta` (1), `lambda_spectral` (0.1), `spatial_resolution` (none) |
| `WeightedDenoisingScoreMatchingLoss` | `ignore_nans` (false), `sigma_data` (0.5) |
| `BinaryCrossEntropyLoss` | `threshold` (number or one per channel, required), `ignore_nans` (false) |
| `BernoulliFocalLoss` | `gamma` (2.0), `alpha` (0.25), `threshold` (1.0), `ignore_nans` (false) |

## Pairing guide

### Temperature, deterministic

```yaml
loss_params:
  name: MseLoss
  module: deep4downscaling.deep.loss
  kwargs: {ignore_nans: true}
```

Normalize the predictand with `mean_std`.

### Precipitation, asymmetric

```yaml
loss_params:
  name: Asym
  module: deep4downscaling.deep.loss
  kwargs:
    ref_path: path/to/y_1961-1980.zarr
    var: pr
    asym_path: path/to/your/project/RUN/outputs/aux_files/
    type: full
    asym_weight: 1.0
    cdf_pow: 2.0
    threshold: 1.0
    ignore_nans: true
```

The Gamma parameters are fitted once on the wet days (`>= threshold`) of `ref_path` and
saved to `asym_path` as `shape.npy`, `scale.npy` and `loc.npy` (with an `appendix` suffix if
given); later runs load them. The loss works in physical units, so the predictand has no
normalizer or operator. Add a ReLU `output_activation` on `pr` for CNNs. `Asym` is tied to
the full grid and cannot be used with patched training.

### Precipitation, Bernoulli-Gamma

```yaml
loss_params:
  name: NLLBerGammaLoss
  module: deep4downscaling.deep.loss
  kwargs: {threshold: 0.999, ignore_nans: true}
model_params:
  kwargs:
    loss_function_name: NLLBerGammaLoss   # selects the Bernoulli-Gamma head
```

The predictand has no normalizer. At inference, precipitation is sampled from the predicted
distribution and `threshold` is added to the amount (see
[Inference](inference.md#stochastic-losses)).

The target must have one channel (one predictand); a target with more channels raises
`ValueError`. Any batch size works, including one sample per batch.

`threshold` is in the units of the target the loss receives. With a predictand normalizer it
is compared with the normalized target, so it is in normalized units, not in physical units;
`d4d-train` logs one INFO line in that case. Without `threshold` the target is not shifted,
and at inference the sampled amount is not shifted either.

### Diffusion

| Model | Loss |
| --- | --- |
| CPMGEM | `MseLoss` with `ignore_nans: false` on the predicted noise |
| ResDiff | `WeightedDenoisingScoreMatchingLoss` with the same `sigma_data` as `build_edm_model` |

### Several predictands

`WeightedMseLoss` with fixed weights, or `DWAWeightedMseLoss`, whose weights are updated by
`on_epoch_end()`; the base training loop calls it once per epoch.

## Adding a loss

Write an `nn.Module` whose `forward(target, output)` returns a scalar, export it from
`deep4downscaling/deep/loss/__init__.py` (import and `__all__`), add it to the table above
and to the [loss API page](../api/deep/loss.md). A loss with an extra argument (like
`sigma_t`) needs a trainer that passes it, see [Add a model](../how-to/add-a-model.md).

## Related

- [Models](models.md)
- [Training](training.md)
- [Loss API](../api/deep/loss.md)
