# Convolutional neural networks

Lightweight CNN models for deterministic or distributional statistical downscaling.

## Contents

- `deepesd.py`: `DeepESD`, three convolutional layers followed by fully connected
  output layers, with an optional forcing input.

The model selects its output head with `loss_function_name` (`NLLGaussianLoss`,
`NLLBerGammaLoss` or a deterministic output with per-variable activations). Shared
building blocks are in `../blocks.py`.

Models are referenced in recipes by module path and class name, e.g.
`module: deep4downscaling.deep.models.cnn.deepesd` and `name: DeepESD`.
