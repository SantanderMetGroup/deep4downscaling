# DEEPESD_ASYM

DeepESD CNN trained with the asymmetric Gamma-based loss (`Asym`), which penalises the
underestimation of extreme precipitation.

| File | Command | Purpose |
| --- | --- | --- |
| `train.yaml` | `d4d-train train.yaml` | Train the model on raw precipitation (no predictand normalizer) |
| `inference.yaml` | `d4d-downscale inference.yaml` | Downscale new inputs to NetCDF |

Copy this folder into your project as `<output_dir>/DEEPESD_ASYM/`, set `output_dir`,
`asym_path` and the data paths, and run the commands from inside it. See
[`../README.md`](../README.md) for the run directory layout.
