# deep subpackage

Deep learning components of `deep4production`, used by the trainers and downscalers
in `deep4production.core`.

## Contents

- `models/`: neural network architectures, by family (`cnn/`, `unet/`, `gnn/`,
  `diffusion/`) plus the shared `blocks.py`. See `models/README.md`.
- `loss/`: loss functions (regression, NLL, asymmetric, CRPS, classification,
  diffusion). See `loss/README.md`.
- `preprocessing/`: `InputNormalizer`, the affine normalizer applied to tensors on
  the model's device during training and inference.
- `utils.py`: `StandardDataset`, `precipitation_NLL_trans`, the `EMA` of model
  weights, and the checkpoint functions `save_model`, `resume_model` and
  `load_model` (with `strip_wrapper_prefixes` and `resolve_songunet_downsample`).
- `postprocessors.py`: functions applied by the downscaler to the model output
  (`standard`, and `from_bergamma_to_pred` / `from_gaussian_to_pred`, which sample
  from the output of distributional models, from NumPy's global random state or
  from a given `numpy.random.Generator`), and `expected_value`, the mean of the
  predicted distribution as a torch tensor, used during training.
- `schedulers.py`: learning-rate lambdas for `LambdaLR` (`rampup_expdecay`),
  referenced from the `scheduler_params` block of training recipes.

Models, losses, schedulers and graph builders are referenced in YAML recipes by
`module` and `name` and imported dynamically.
