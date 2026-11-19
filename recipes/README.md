# Recipes

This folder contains YAML recipes for every `deep4production` workflow. A recipe is passed
to a console command (`d4p-create`, `d4p-train`, `d4p-downscale`, `d4p-explain`) and drives
the whole step without changes to the library code. Copy a folder into your project, replace
the `path/to/your/...` and `path_to_your_...` placeholders, and run the commands from inside
it.

## Contents

| Folder or file | Model / purpose | Files |
| --- | --- | --- |
| [`create_datasets/`](create_datasets/) | Convert NetCDF files to an AI-ready Zarr store (`d4p-create`) | `template.yaml` |
| [`DEEPESD_MSE/`](DEEPESD_MSE/) | DeepESD CNN, MSE loss (example target: `tasmax`) | `train.yaml`, `inference.yaml`, `inference_cordex.yaml`, `explain.yaml` |
| [`DEEPESD_ASYM/`](DEEPESD_ASYM/) | DeepESD CNN, asymmetric loss for precipitation | `train.yaml`, `inference.yaml` |
| [`DEEPESD_BG/`](DEEPESD_BG/) | DeepESD CNN, Bernoulli-Gamma NLL loss for precipitation | `train.yaml`, `inference.yaml` |
| [`SONG_UNET_DET_ASYM/`](SONG_UNET_DET_ASYM/) | Deterministic SongUNet, asymmetric loss | `train.yaml`, `inference.yaml`, `explain.yaml` |
| [`GNN4CD/`](GNN4CD/) | Graph neural network GNN4CD, asymmetric loss | `train.yaml`, `inference.yaml` |
| [`RESDIFF/`](RESDIFF/) | Residual diffusion model (CorrDiff-inspired) | `train.yaml`, `inference.yaml` |
| [`CPMGEM/`](CPMGEM/) | Continuous-time sub-VP SDE diffusion model | `train.yaml`, `inference.yaml` |
| [`launch_ddp.sbatch`](launch_ddp.sbatch) | SLURM launcher for multi-GPU / multi-node training (`sbatch ... launch_ddp.sbatch train.yaml`) | |

## Run directory

Every run lives in **one directory** named after its `run_ID`. That directory
(`id_dir = output_dir/run_ID`) holds the recipes of the run, and everything the run
*generates* goes under its `outputs/` subfolder:

```
<output_dir>/
  <run_ID>/                 # = id_dir, the run directory
    train.yaml              # d4p-train recipe
    inference.yaml          # d4p-downscale recipe
    explain.yaml            # d4p-explain recipe (optional)
    outputs/                # everything the run generates
      models/               #   checkpoints (.pt, metadata embedded)
      aux_files/            #   caches (residuals, graphs, Gamma parameters, ...)
      predictions/          #   downscaled NetCDF output
      tracker/              #   training tracker figures and CSV files
      xai/                  #   attribution maps written by d4p-explain
      logs/                 #   train.log
```

Both `run_ID` and `output_dir` are **required** in every `train.yaml`, `inference.yaml` and
`explain.yaml`; there is no default and no separate `id_dir` key. Set `run_ID` to the name
of the directory and `output_dir` to its parent (typically your project folder), e.g.
`run_ID: RESDIFF` and `output_dir: path/to/your/project` resolve to
`path/to/your/project/RESDIFF/`. Inference and attribution reuse the `run_ID` and
`output_dir` of training, so `model_file` is read from `id_dir/outputs/models/`.

**A second configuration is a second directory.** To try a variant, create a sibling
directory with its own `run_ID` and its own recipes (e.g. `RESDIFF_v2/`).

## Creating AI-ready datasets

Before training, raw NetCDF files are converted to the Zarr format of `deep4production` with
`d4p-create`. The template in `create_datasets/template.yaml` sets the input files,
variables, time range, unit conversions and NaN imputation. Run `d4p-inspect` on the
resulting Zarr store to check its variables and shapes (the `x_shape`, `y_shape` and channel
numbers of the model recipes come from there).

## Monitoring the training

Training is monitored with the built-in file-based tracker, configured with the `tracker:`
block of `train.yaml` (see `DEEPESD_MSE/train.yaml` for a commented example). It writes the
loss curve, validation metrics and maps of a few fixed validation dates to
`id_dir/outputs/tracker/`; no tracking server is needed. The log file is
`id_dir/outputs/logs/train.log`, and the log level is set with the `D4P_LOG_LEVEL`
environment variable.

## Common conventions

- **Predictand normalization.** `mean_std` for temperature-like variables and `std` (no mean
  removal) for precipitation. Exceptions: CPMGEM follows Addison et al. (2026), with `sqrt`
  on pr and `minmax_neg1_1` on every target; the Bernoulli-Gamma NLL and Asym losses fit
  their distributions on raw precipitation, so those recipes have no predictand normalizer
  or operator.
- **Inference post-processing** (all `inference.yaml`): `physical_bounds` clamps variables in
  physical units (e.g. `pr: [0, null]`, `hurs: [0, 100]`), `unit_conversion` converts at
  write time (e.g. `pr: {name: mm_day_to_flux}`), and `normalizer_x` / `normalizer_y` /
  `normalizer_f` replace the statistics stored in the checkpoint (needed for runs trained on
  several `sources`).
- **Missing dates.** Dates a store declares in `missing_dates` (e.g. 29 February from
  noleap sources in anemoi stores) are dropped from training and inference automatically.
- **Custom classes.** Model-specific behaviour is selected with the `d4p_trainer`,
  `d4p_pydataset`, `d4p_downscaler` and `d4p_explainer` blocks (`module`, `name` and
  optional `kwargs`). Without them the base classes `Trainer`, `PyDataset`, `Downscaler`
  and `Explainer` are used.

## Model recipes

### DeepESD, MSE loss

**Files:** `DEEPESD_MSE/train.yaml`, `DEEPESD_MSE/inference.yaml`,
`DEEPESD_MSE/inference_cordex.yaml`

DeepESD CNN trained with mean squared error (example target: `tasmax`, `mean_std`
normalized). The simplest and fastest deterministic baseline. The training recipe also shows
the `hardware` block for multi-GPU training and a fully commented `tracker` block.
`inference_cordex.yaml` writes the predictions as CORDEX-style files (one file per variable,
in aligned multi-year chunks). [\[1\]](#ref-1)

### DeepESD, asymmetric loss

**Files:** `DEEPESD_ASYM/train.yaml`, `DEEPESD_ASYM/inference.yaml`

DeepESD CNN trained with an asymmetric Gamma-based loss that penalises the underestimation
of extreme values more than overestimation. Recommended for precipitation. [\[1\]](#ref-1)

### DeepESD, Bernoulli-Gamma NLL loss

**Files:** `DEEPESD_BG/train.yaml`, `DEEPESD_BG/inference.yaml`

DeepESD CNN trained with a Bernoulli-Gamma negative log-likelihood loss, giving
probabilistic predictions for mixed discrete-continuous variables such as precipitation.
[\[1\]](#ref-1)

### SongUNet, deterministic, asymmetric loss

**Files:** `SONG_UNET_DET_ASYM/train.yaml`, `SONG_UNET_DET_ASYM/inference.yaml`

Deterministic SongUNet (NCSN++ backbone) with the asymmetric loss, using
`SongUNetDetTrainer` and `SongUNetDetDownscaler`. The diffusion pathway is bypassed: the
U-Net is conditioned only on the low-resolution predictors. The training recipe also
documents pooling several simulations (`sources:`), patch-based training and reflection
padding. [\[2\]](#ref-2)

### GNN4CD, asymmetric loss

**Files:** `GNN4CD/train.yaml`, `GNN4CD/inference.yaml`

Graph neural network on a bipartite heterogeneous graph between low- and high-resolution
grid nodes, using `GNN4CDTrainer` and `GNN4CDDownscaler`. Suited to irregular or
unstructured grids. The graph is built from the Zarr coordinates on the first run, cached at
`outputs/aux_files/edge_index.pt`, and reused at inference through `graph.path`.
[\[3\]](#ref-3)

### ResDiff, residual diffusion (CorrDiff-inspired)

**Files:** `RESDIFF/train.yaml`, `RESDIFF/inference.yaml`

Residual diffusion model inspired by CorrDiff [\[5\]](#ref-5), though not an exact
reimplementation, using `ResDiffTrainer`, `ResDiffPyDataset` and `ResDiffDownscaler`. A
separately trained deterministic regressor gives a mean prediction; the diffusion model (EDM
preconditioner + SongUNet) learns the distribution of the residual. It requires a
pre-trained deterministic regressor (an MSE SongUNet, e.g. `SONG_UNET_DET_ASYM` with
`MseLoss`) whose `predictands` block (variables, operator and normalizer) is identical to
the ResDiff one, because the residual is computed in the regressor's normalized space. Keep
`standardize_residuals: true` with `sigma_data: 1`: the residual is standardized per channel
and the downscaler inverts it with the statistics stored in the checkpoint.
[\[2\]](#ref-2) [\[4\]](#ref-4)

### CPMGEM, continuous-time sub-VP SDE diffusion

**Files:** `CPMGEM/train.yaml`, `CPMGEM/inference.yaml`

Direct-generation diffusion model based on a continuous-time sub-variance-preserving SDE,
using `CPMGEMTrainer` and `CPMGEMDownscaler`. It generates high-resolution fields in a single
diffusion process, without a separate regressor. [\[2\]](#ref-2) [\[6\]](#ref-6)

## Attribution (XAI) recipes

Gradient input attribution with `d4p-explain`. These recipes compute the gradient of a
reduced predictand response (a chosen `target_var`, averaged or summed over a predictand box
or gridpoint) with respect to the predictor input, and write per-date saliency maps plus a
per-channel contribution ranking to `id_dir/outputs/xai/`. Useful to see *which predictor
channels a model relies on*, e.g. to compare a univariate and a multivariate model, or
perfect (upscaled RCM) and imperfect (GCM) predictors. Valid for **deterministic
regressors** (MSE or Asym DeepESD, SongUNet); checkpoints trained with distributional losses
(Bernoulli-Gamma, Gaussian) are refused.

An `explain.yaml` lives next to `train.yaml` and `inference.yaml` in the run directory and
reuses the same `run_ID` and `output_dir`, so `d4p-explain ./explain.yaml` reads the
checkpoint from `id_dir/outputs/models/` and writes maps to `id_dir/outputs/xai/`.

### DeepESD

**File:** `DEEPESD_MSE/explain.yaml`

Base `Explainer` (forward `model(x, f)`) for a deterministic DeepESD CNN. [\[1\]](#ref-1)

### SongUNet (deterministic)

**File:** `SONG_UNET_DET_ASYM/explain.yaml`

`ExplainerSongUNetDet` (forward conditioned on `cond_low`) for deterministic SongUNet
models, univariate or multivariate. [\[2\]](#ref-2)

## References

<a id="ref-1"></a>\[1\] Baño-Medina, J., Manzanas, R., Cimadevilla, E., Fernández, J., González-Abad, J., Cofiño, A. S., & Gutiérrez, J. M. (2022). Downscaling multi-model climate projection ensembles with deep learning (DeepESD): contribution to CORDEX EUR-44. *Geoscientific Model Development Discussions*, 2022, 1–14.

<a id="ref-2"></a>\[2\] Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S., & Poole, B. (2020). Score-based generative modeling through stochastic differential equations. *arXiv preprint arXiv:2011.13456*.

<a id="ref-3"></a>\[3\] Blasone, V., Coppola, E., Sanguinetti, G., Arora, V., Di Gioia, S., & Bortolussi, L. (2025). Graph neural networks for hourly precipitation projections at the convection permitting scale with a novel hybrid imperfect framework. *Environmental Data Science*, 4, e47.

<a id="ref-4"></a>\[4\] Karras, T., Aittala, M., Aila, T., & Laine, S. (2022). Elucidating the design space of diffusion-based generative models. *Advances in Neural Information Processing Systems*, 35, 26565–26577.

<a id="ref-5"></a>\[5\] Mardani, M., Brenowitz, N., Cohen, Y., Pathak, J., Chen, C. Y., Liu, C. C., ... & Pritchard, M. (2025). Residual corrective diffusion modeling for km-scale atmospheric downscaling. *Communications Earth & Environment*, 6(1), 124.

<a id="ref-6"></a>\[6\] Addison, H., Kendon, E. J., Ravuri, S., Aitchison, L., & Watson, P. A. (2026). Machine learning emulation of precipitation from km‐scale UK regional climate simulations using a diffusion model. *Journal of Advances in Modeling Earth Systems*, 18(3), e2025MS005140.
