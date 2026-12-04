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
| `CRPSLoss` | fair CRPS of the ensemble, `mean(1/M sum_i abs(y - x_i)^beta - 1/(2M(M-1)) sum_i sum_j abs(x_i - x_j)^beta)` | `(B, M, V, GP)`: M ensemble members | Ensemble generators |
| `CRPSSpectralLoss` | `CRPSLoss` of the field + `lambda_spectral` * fair CRPS of its 2-D FFT coefficients | `(B, M, V, GP)`: M ensemble members | Ensemble generators that should keep the spatial structure |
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
| `CRPSLoss` | `ignore_nans` (required), `beta` (1) |
| `CRPSSpectralLoss` | `ignore_nans` (required), `H_shape`, `W_shape`, `beta` (1), `lambda_spectral` (0.1), `spatial_resolution` (none, in km) |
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

### Ensembles (CRPS)

```yaml
loss_params:
  name: CRPSSpectralLoss
  module: deep4downscaling.deep.loss
  kwargs:
    ignore_nans: true
    H_shape: 128            # len(lat) for gridpoints stacked as (lat, lon)
    W_shape: 128            # len(lon)
    beta: 1
    lambda_spectral: 0.1
    spatial_resolution: 12  # km; omit for no low-pass filter
```

`CRPSLoss` and `CRPSSpectralLoss` score an ensemble of M predictions. The ensemble is one
tensor of shape `(B, M, V, GP)`, with the members on the second dimension, and the target
is `(B, V, GP)`. B, V and GP must be the same in both; any other layout raises
`ValueError`. With M = 1 the spread term is zero and the loss is `mean(abs(y - x)^beta)`;
the spread term needs M >= 2. They are meant for the ensemble trainer, `EnsembleTrainer`
(`deep4downscaling.core.trainers.trainer_ensemble`).

The losses use the fair CRPS: the spread term is divided by `2M(M-1)` instead of `2M^2`,
so its expected value does not depend on the number of members.

`CRPSSpectralLoss` adds, following Nordhagen et al. (2025), the fair CRPS of the 2-D real
FFT of each field, weighted by `lambda_spectral`. The GP gridpoints are reshaped to
`(H_shape, W_shape)` in row-major order, so `H_shape * W_shape` must equal GP and the order
must match the one used to flatten the predictand. In the spectral term NaNs are replaced by
zero (`ignore_nans` only affects the field term) and the fields are cast to float32 before
the FFT. With `spatial_resolution` (grid spacing in km), the Fourier coefficients beyond the
Nyquist wavenumber `2 * pi / (2 * spatial_resolution)` are set to zero.

After every call the loss stores its terms in `last_components`, a dictionary of detached
0-d tensors on the device of the data:

| Class | Keys |
| --- | --- |
| `CRPSLoss` | `accuracy` (mean of the first term), `spread` (mean of the second term) |
| `CRPSSpectralLoss` | `field_accuracy`, `field_spread`, `spectral_accuracy`, `spectral_spread` |

Up to rounding, the loss equals `accuracy - spread` (for `CRPSSpectralLoss`,
`field_accuracy - field_spread + lambda_spectral * (spectral_accuracy - spectral_spread)`).
Because the values stay on the device, a trainer can add them up over an epoch and convert
them to numbers once, instead of synchronizing with the GPU at every batch.

## Adding a loss

Write an `nn.Module` whose `forward(target, output)` returns a scalar, export it from
`deep4downscaling/deep/loss/__init__.py` (import and `__all__`), add it to the table above
and to the [loss API page](../api/deep/loss.md). A loss with an extra argument (like
`sigma_t`) needs a trainer that passes it, see [Add a model](../how-to/add-a-model.md).

## Related

- [Models](models.md)
- [Training](training.md)
- [Loss API](../api/deep/loss.md)
