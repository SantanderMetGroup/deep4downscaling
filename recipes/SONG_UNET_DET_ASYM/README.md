# SONG_UNET_DET_ASYM

Deterministic SongUNet trained with the asymmetric loss (`Asym`) for precipitation, using
`SongUNetDetTrainer` and `SongUNetDetDownscaler`.

| File | Command | Purpose |
| --- | --- | --- |
| `train.yaml` | `d4d-train train.yaml` | Train the model; also documents pooling several simulations (`sources:`), patch-based training and padding |
| `inference.yaml` | `d4d-downscale inference.yaml` | Downscale new inputs to NetCDF |
| `explain.yaml` | `d4d-explain explain.yaml` | Gradient input attribution with `ExplainerSongUNetDet` |

Copy this folder into your project as `<output_dir>/SONG_UNET_DET_ASYM/`, set `output_dir`,
`asym_path` and the data paths, and run the commands from inside it. The same recipe with
`MseLoss` gives the regressor needed by [`../RESDIFF/`](../RESDIFF/). See
[`../README.md`](../README.md) for the run directory layout.
