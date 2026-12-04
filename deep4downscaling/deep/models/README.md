# Model Architectures

This package contains all neural network architectures available in **deep4downscaling**, organized by family. Models are referenced in YAML recipes via their `module` and `name` fields, which are resolved dynamically at runtime.

______________________________________________________________________

## Contents

- `cnn/`: convolutional networks (`DeepESD`, `NoisyDeepESD`) and the cGAN discriminator `DeepESDDiscriminator`.
- `unet/`: U-Net encoder-decoders (`SongUNet`, `UNet`) and the reflect padder used to fit inputs to the U-Net resolution levels (`padding.py`).
- `vit/`: Vision Transformers (`DownViT`) and their building blocks (`blocks.py`).
- `diffusion/`: the EDM preconditioner for diffusion models (`EDMPrecond`, `build_edm_model`) and the spatial patching utilities used for patch-based training and inference (`patching.py`).
- `blocks.py`: building blocks shared by several models (e.g. `impute_padding`, `UnitConv`, `UpLayer` and the output-activation helpers `build_output_activations` / `apply_output_activations`).

______________________________________________________________________

## Available architectures

### Convolutional Neural Networks (`cnn/`)

Lightweight, fast-to-train CNN models for deterministic, distributional or stochastic downscaling.

| Class | File | Description |
|---|---|---|
| `DeepESD` | `cnn/deepesd.py` | Three-layer convolutional network for spatial downscaling. Configurable filter sizes, kernel size, and output activation. [\[1\]](#ref-1) |
| `NoisyDeepESD` | `cnn/noisy_deepesd.py` | Stochastic DeepESD: Gaussian noise channels are concatenated to the input of each convolution, so every forward pass returns one ensemble member (`stochastic_forward = True`). For ensemble losses such as the CRPS. |
| `DeepESDDiscriminator` | `cnn/discriminator.py` | DeepESD-based discriminator for conditional GANs. Called as `model(x, y)` with the predictors and the flat high-resolution field `(B, V, GP)`; returns logits `(B, 1)` for `BCEWithLogitsLoss`. |

______________________________________________________________________

### Vision Transformers (`vit/`)

Transformer encoder over patches of the predictors, decoded to the predictand grid.

| Class | File | Description |
|---|---|---|
| `DownViT` | `vit/downvit.py` | Vision Transformer with a PixelShuffle or per-token linear decoder and an optional forcing input. With `noise_injection` (`cln`, conditional layer normalization [\[5\]](#ref-5), or `concat`, noise channels) it returns one ensemble member per forward pass. |

______________________________________________________________________

### U-Net architectures (`unet/`)

Encoder-decoder networks with skip connections, suited for high-resolution spatial output.

| Class | File | Description |
|---|---|---|
| `SongUNet` | `unet/song_unet.py` | Generalized NCSN++ U-Net backbone. Accepts a noisy input `x`, a scalar noise label `t`, and optional low-res and high-res conditioning streams. Used as the backbone inside `EDMPrecond` for diffusion models, or standalone as a deterministic downscaler. Supports FIR-filtered up/downsampling, attention at configurable levels, and spatial positional embeddings. [\[2\]](#ref-2) |
| `UNet` | `unet/unet.py` | UNet-style encoder-decoder with transposed convolution or bilinear upsampling. Configurable base channels, batch normalisation, and output activation. [\[3\]](#ref-3) |

______________________________________________________________________

### Diffusion / score-based models (`diffusion/`)

Wrappers that turn a backbone U-Net into an EDM-compatible denoising model.

| Class | File | Description |
|---|---|---|
| `EDMPrecond` | `diffusion/edm_precond.py` | EDM preconditioner wrapping any backbone `F_θ`. Applies the `c_skip`, `c_out`, `c_in`, `c_noise` scalings so the backbone sees a well-conditioned denoising problem. Used with `SongUNet` for the ResDiff / CorrDiff-style trainers. [\[4\]](#ref-4) |

______________________________________________________________________

## Recipe usage

Reference a model by class name and module path under `model_info.model_params`:

```yaml
model_info:
  model_params:
    name: DeepESD
    module: deep4downscaling.deep.models.cnn.deepesd
    kwargs:
      x_shape: [15, 16, 16]   # (C, H, W) — from d4d-inspect
      y_shape: [1, 128, 128]
      filters: [50, 25, 10]
      kernel_size: 3
```

For diffusion models, the `EDMPrecond` wrapper is built via a `build_edm_model` factory function that also receives the backbone specification as a nested dict — see `recipes/RESDIFF/train.yaml` for a full example.

______________________________________________________________________

## References

<a id="ref-1"></a>\[1\] Baño-Medina, J., Manzanas, R., Cimadevilla, E., Fernández, J., González-Abad, J., Cofiño, A. S., & Gutiérrez, J. M. (2022). Downscaling multi-model climate projection ensembles with deep learning (DeepESD): contribution to CORDEX EUR-44. *Geoscientific Model Development Discussions*, 2022, 1–14.

<a id="ref-2"></a>\[2\] Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S., & Poole, B. (2020). Score-based generative modeling through stochastic differential equations. *arXiv preprint arXiv:2011.13456*.

<a id="ref-3"></a>\[3\] González-Abad, J., & Gutiérrez, J. M. (2025). Are deep learning methods suitable for downscaling global climate projections? An intercomparison for temperature and precipitation over Spain. *Artificial Intelligence for the Earth Systems*, 4(4), 240121.

<a id="ref-4"></a>\[4\] Karras, T., Aittala, M., Aila, T., & Laine, S. (2022). Elucidating the design space of diffusion-based generative models. *Advances in Neural Information Processing Systems*, 35, 26565–26577.

<a id="ref-5"></a>\[5\] Lang, S., Alexe, M., Clare, M. C., Roberts, C., Adewoyin, R., Bouallègue, Z. B., et al. (2024). AIFS-CRPS: ensemble forecasting using a model trained with a loss function based on the continuous ranked probability score. *arXiv preprint arXiv:2412.15832*.
