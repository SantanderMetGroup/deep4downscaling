# Convolutional neural networks

Lightweight CNN models for deterministic or distributional statistical downscaling.

## Contents

- `deepesd.py`: `DeepESD`, three convolutional layers followed by fully connected
  output layers, with an optional forcing input.
- `smhi_cnn.py`: `SMHICNN`, dilated convolution blocks with learnable maps,
  pixel-shuffle upscaling and bilinear interpolation to the target grid, plus its
  blocks `ConvWithLearnableMapsBlock` and `PixelShuffleBlock`.

Both models select their output head with `loss_function_name` (`NLLGaussianLoss`,
`NLLBerGammaLoss` or a deterministic output with per-variable activations). Shared
building blocks are in `../blocks.py`.

Models are referenced in recipes by module path and class name, e.g.
`module: deep4production.deep.models.cnn.deepesd` and `name: DeepESD`.
