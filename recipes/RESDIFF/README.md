# RESDIFF

Residual diffusion model (CorrDiff-inspired): an EDM-preconditioned SongUNet learns the
residual of a separately trained deterministic regressor, using `ResDiffTrainer`,
`ResDiffPyDataset` and `ResDiffDownscaler`.

| File | Command | Purpose |
| --- | --- | --- |
| `train.yaml` | `d4d-train train.yaml` | Compute and cache the residuals of the regressor, then train the diffusion model |
| `inference.yaml` | `d4d-downscale inference.yaml` | Sample an ensemble of downscaled fields (regressor mean + sampled residual) |

First train a deterministic regressor (for example [`../SONG_UNET_DET_ASYM/`](../SONG_UNET_DET_ASYM/)
with `MseLoss`) whose `predictands` block is identical to the one in `train.yaml`, and set
`path_regressor` to its checkpoint. Then copy this folder into your project as
`<output_dir>/RESDIFF/`, set the paths, and run the commands from inside it. See
[`../README.md`](../README.md) for the run directory layout.
