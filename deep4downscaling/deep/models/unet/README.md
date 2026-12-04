# U-Net architectures

Encoder-decoder networks with skip connections for high-resolution spatial output,
plus the reflection padding that lets them run on grids of any size.

## Contents

- `song_unet.py`: `SongUNet`, a generalized NCSN++ (Song et al.) U-Net backbone
  with a noise-label embedding and optional low- and high-resolution conditioning.
  Used inside `EDMPrecond` for diffusion models, or on its own as a deterministic
  downscaler. Also holds its building blocks (`ResBlock`, `AttnBlock`,
  `PyramidDown`, `NoiseEmbedMLP`, `PositionalEmbedding`) and the FIR
  up/downsampling functions.
- `padding.py`: `ReflectPadder` and `build_padder`, which reflection-pad the
  predictand grid to a multiple of `2 ** (len(ch_mult) - 1)` for whole-domain
  training and crop the prediction back before the loss.
- `unet.py`: `UNet`, a U-Net with transposed-convolution or bilinear
  upsampling.

`SongUNet`, `ReflectPadder` and `build_padder` are exported through
`deep4downscaling.deep.models.unet`. Recipes reference models by their module path,
e.g. `module: deep4downscaling.deep.models.unet.song_unet`, `name: SongUNet`.
