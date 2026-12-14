# Vision Transformers

Vision Transformer models for deterministic or stochastic (ensemble) statistical
downscaling.

## Contents

- `downvit.py`: `DownViT`, a Vision Transformer that embeds patches of the
  predictors as tokens, runs a transformer encoder and decodes the tokens to the
  predictand grid with a PixelShuffle decoder. `noise_injection` is none
  (deterministic), `concat` (noise channels), `dropout` (dropout kept at
  inference) or `concat+dropout`; unless none, every forward pass is random
  and returns one ensemble member per call (`stochastic_forward = True`).
  An optional forcing on the predictand grid (e.g. orography) is added to the
  tokens.
- `blocks.py`: the building blocks of `DownViT`: `MultiHeadAttention`,
  `TransformerBlock`, `TransformerBlockConcat`, `CNNBlock` and
  `PixelShuffleDecoder`.

`DownViT` merges the `ViT` and `NoisyViT` models of deep4downscaling v1 and keeps
their layer names, so v1 checkpoints load into it. Shared building blocks of all
families are in `../blocks.py`.

Models are referenced in recipes by module path and class name, e.g.
`module: deep4downscaling.deep.models.vit.downvit` and `name: DownViT`.
