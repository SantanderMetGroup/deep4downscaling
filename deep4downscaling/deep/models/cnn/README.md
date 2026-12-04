# Convolutional neural networks

Lightweight CNN models for deterministic, distributional or stochastic statistical
downscaling, and a CNN discriminator for conditional GANs.

## Contents

- `deepesd.py`: `DeepESD`, three convolutional layers followed by fully connected
  output layers, with an optional forcing input.
- `noisy_deepesd.py`: `NoisyDeepESD`, a stochastic DeepESD that concatenates
  Gaussian noise channels to the input of each convolution and returns one
  ensemble member per forward pass (`stochastic_forward = True`).
- `discriminator.py`: `DeepESDDiscriminator`, a DeepESD-based discriminator for
  conditional GANs, called as `model(x, y)` with the predictors and the flat
  high-resolution field; it returns logits of shape `(B, 1)`.

`DeepESD` selects its output head with `loss_function_name` (`NLLGaussianLoss`,
`NLLBerGammaLoss` or a deterministic output with per-variable activations).
`NoisyDeepESD` has only the deterministic head. Shared building blocks are in
`../blocks.py`.

`NoisyDeepESD` and `DeepESDDiscriminator` are exported through
`deep4downscaling.deep.models.cnn`; `DeepESD` is imported from its module. Models
are referenced in recipes by module path and class name, e.g.
`module: deep4downscaling.deep.models.cnn.deepesd` and `name: DeepESD`.
