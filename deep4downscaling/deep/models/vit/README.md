# Vision Transformers

Vision Transformer models for deterministic or stochastic (ensemble) statistical
downscaling.

## Contents

- `downvit.py`: `DownViT`, a Vision Transformer that embeds patches of the
  predictors as tokens, runs a transformer encoder and decodes the tokens to the
  predictand grid with a PixelShuffle or a per-token linear decoder. With
  `noise_injection` (`cln` or `concat`) it draws Gaussian noise in every forward
  pass and returns one ensemble member per call (`stochastic_forward = True`).
  An optional forcing on the predictand grid (e.g. orography) is added to the
  tokens.
- `blocks.py`: the building blocks of `DownViT`: `MultiHeadAttention`,
  `TransformerBlock`, `TransformerBlockCLN` (conditional layer normalization),
  `TransformerBlockConcat`, `NoiseEmbedding`, `ConditionalLayerNorm`, `CNNBlock`
  and `PixelShuffleDecoder`.

`DownViT` merges the `ViT` and `NoisyViT` models of deep4downscaling v1 and keeps
their layer names, so v1 checkpoints load into it. Shared building blocks of all
families are in `../blocks.py`.

Models are referenced in recipes by module path and class name, e.g.
`module: deep4downscaling.deep.models.vit.downvit` and `name: DownViT`.
