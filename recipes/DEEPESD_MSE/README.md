# DEEPESD_MSE

DeepESD CNN trained with the mean squared error loss (example target: `tasmax`), the simplest
deterministic baseline.

| File | Command | Purpose |
| --- | --- | --- |
| `train.yaml` | `d4p-train train.yaml` | Train the model; includes the `hardware` (multi-GPU) and `tracker` blocks |
| `inference.yaml` | `d4p-downscale inference.yaml` | Downscale new inputs to one NetCDF file |
| `inference_cordex.yaml` | `d4p-downscale inference_cordex.yaml` | Downscale and write CORDEX-style files (one per variable, multi-year chunks) |
| `explain.yaml` | `d4p-explain explain.yaml` | Gradient input attribution with the base `Explainer` |

Copy this folder into your project as `<output_dir>/DEEPESD_MSE/`, set `output_dir` and the
data paths, and run the commands from inside it. See [`../README.md`](../README.md) for the
run directory layout.
