# Loss Functions

This package contains all loss functions available in **deep4downscaling**, organized by family. Every class is re-exported from `__init__.py` (and listed in `__all__`), so YAML recipes can always reference them as `module: deep4downscaling.deep.loss` regardless of which file they live in.

______________________________________________________________________

## Available loss functions

### Standard regression (`standard.py`)

Point-estimate losses for deterministic downscaling.

| Class | Description |
|---|---|
| `MaeLoss` | Mean Absolute Error. Supports NaN masking. |
| `MseLoss` | Mean Squared Error. Supports NaN masking. |
| `QuantisedMSELoss` | MSE + quantile-weighted MSE (QMSE), univariate targets only. Penalises errors in sparsely populated quantile bins more heavily. Requires a reference Zarr path to compute bin edges. |
| `WeightedMseLoss` | Per-channel MSE combined with fixed per-channel weights (optionally normalised by their sum). For multivariate targets. |
| `DWAWeightedMseLoss` | Per-channel MSE with Dynamic Weight Averaging (Liu et al. 2019): weights are recomputed each epoch from each channel's loss descent rate. Needs `on_epoch_end()` to be called once per epoch (the base trainer does it). |

______________________________________________________________________

### Negative log-likelihood (`nll.py`)

Probabilistic losses for models that output distribution parameters rather than point estimates.

| Class | Description |
|---|---|
| `NLLGaussianLoss` | NLL for a Gaussian distribution. Expects the model output to have shape `(B, V, 2, GP)` with `(mean, log_var)` along the third dimension. |
| `NLLBerGammaLoss` | NLL for a Bernoulli-Gamma distribution. Suitable for precipitation: models the occurrence probability jointly with the intensity distribution. Expects output shape `(B, 1, 3, GP)` with `(p, log_shape, log_scale)` along the third dimension and a target with one variable, `(B, 1, GP)` (any other number of variables raises `ValueError`). The optional `threshold` is subtracted from the target, so it is in the units of the target the loss receives: normalized units when the predictand has a normalizer. |

______________________________________________________________________

### Asymmetric precipitation loss (`asym.py`)

Specialized loss for precipitation downscaling that applies higher penalties on underestimation of heavy events.

| Class | Description |
|---|---|
| `Asym` | Combines MAE with a CDF-weighted asymmetric penalty term. Gamma distribution parameters are fitted once from a reference dataset (Zarr or NetCDF) and cached on disk as `.npy` files. Supports `per_year` or `full`-period fitting. The parameters follow the device of the input tensors. |

______________________________________________________________________

### Continuous Ranked Probability Score (`crps.py`)

Ensemble scoring rules, evaluated pointwise and, optionally, in the spectral domain. Both expect the ensemble as one tensor of shape `(B, M, V, GP)` (M members on the second dimension, M >= 1) and a target of shape `(B, V, GP)`. After every call, `last_components` holds the terms of the loss as detached 0-d tensors.

| Class | Description |
|---|---|
| `CRPSLoss` | Fair CRPS of the ensemble. Supports NaN masking. `last_components`: `accuracy`, `spread`. |
| `CRPSSpectralLoss` | Fair CRPS over the field plus `lambda_spectral` times the fair CRPS of its 2-D FFT (Nordhagen et al. 2025). The gridpoints are reshaped to `(H_shape, W_shape)`; the spectral term can be low-pass filtered at a given spatial resolution. NaN masking applies to the field term only. `last_components`: `field_accuracy`, `field_spread`, `spectral_accuracy`, `spectral_spread`. |

______________________________________________________________________

### Diffusion model losses (`diffusion.py`)

Losses designed specifically for score-based / EDM diffusion trainers.

| Class | Description |
|---|---|
| `WeightedDenoisingScoreMatchingLoss` | EDM-weighted denoising score-matching loss (Karras et al. 2022). Expects the model output to already be the denoised prediction `D_θ` from an `EDMPrecond` wrapper. The per-sample noise level `sigma_t` is passed as a third argument to `forward`. |

______________________________________________________________________

### Binary classification losses (`classification.py`)

Losses for models that predict precipitation occurrence or other binary fields. The model output is interpreted as logits.

| Class | Description |
|---|---|
| `BinaryCrossEntropyLoss` | Binary cross-entropy with logits. Binarizes the target at a threshold (single value or per-channel list, required argument). |
| `BernoulliFocalLoss` | Focal loss variant of BCE (Lin et al. 2017). Down-weights easy examples via a focusing parameter `gamma`. Suitable for datasets with heavy class imbalance between wet and dry days. |

______________________________________________________________________

## Recipe usage

Reference any loss by name under `model_info.loss_params` in a training YAML:

```yaml
model_info:
  loss_params:
    name: Asym                          # class name
    module: deep4downscaling.deep.loss   # always the top-level package
    kwargs:
      ref_path: /path/to/y.zarr
      var: pr
      ignore_nans: true
      asym_path: /path/to/output/asym_params
```

For losses with a non-standard `forward` signature (e.g. `WeightedDenoisingScoreMatchingLoss` takes `sigma_t`), the trainer is responsible for supplying the extra arguments; no change is needed in the recipe.
