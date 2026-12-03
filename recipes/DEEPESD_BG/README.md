# DEEPESD_BG

DeepESD CNN trained with the Bernoulli-Gamma negative log-likelihood loss
(`NLLBerGammaLoss`), giving probabilistic precipitation predictions.

| File | Command | Purpose |
| --- | --- | --- |
| `train.yaml` | `d4p-train train.yaml` | Train the model on raw precipitation (no predictand normalizer) |
| `inference.yaml` | `d4p-downscale inference.yaml` | Downscale new inputs to NetCDF |

Copy this folder into your project as `<output_dir>/DEEPESD_BG/`, set `output_dir` and the
data paths, and run the commands from inside it. Attribution (`d4p-explain`) is not
available for this model, because its output is a distribution. See
[`../README.md`](../README.md) for the run directory layout.
