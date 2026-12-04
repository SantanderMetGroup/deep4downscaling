# Recipes

A recipe is a YAML file passed to a console command (`d4d-create`, `d4d-train`,
`d4d-downscale`, `d4d-explain`). It drives the whole step without changes to the library
code. There is one folder per model and, inside it, one training recipe per loss.

## Contents

| Folder | Model | Recipes |
| --- | --- | --- |
| `DEEPESD/` | DeepESD CNN [\[1\]](#ref-1) | `DEEPESD/train_mse.yaml`, `DEEPESD/train_asym.yaml`, `DEEPESD/train_bergamma.yaml`, `DEEPESD/inference.yaml`, `DEEPESD/explain.yaml` |
| `NOISY_DEEPESD/` | DeepESD with noise channels, trained as an ensemble | `NOISY_DEEPESD/train_crps.yaml`, `NOISY_DEEPESD/inference.yaml` |
| `DOWNVIT/` | Vision transformer, with or without noise [\[6\]](#ref-6) | `DOWNVIT/train_crps.yaml`, `DOWNVIT/train_mse.yaml`, `DOWNVIT/inference.yaml` |
| `CGAN/` | Conditional GAN: DeepESD generator and discriminator | `CGAN/train.yaml`, `CGAN/inference.yaml` |
| `SONG_UNET/` | Deterministic SongUNet [\[2\]](#ref-2) | `SONG_UNET/train_asym.yaml`, `SONG_UNET/inference.yaml`, `SONG_UNET/explain.yaml` |
| `CPMGEM/` | Diffusion model with a continuous-time sub-VP SDE [\[2\]](#ref-2) [\[5\]](#ref-5) | `CPMGEM/train.yaml`, `CPMGEM/inference.yaml` |
| `RESDIFF/` | Residual diffusion model, inspired by CorrDiff [\[3\]](#ref-3) [\[4\]](#ref-4) | `RESDIFF/train.yaml`, `RESDIFF/inference.yaml` |
| `create_datasets/` | Conversion of NetCDF files to a Zarr store | `template.yaml` |
| `launch_ddp.sbatch` | SLURM launcher for training on several GPUs or nodes | |

| Training recipe | Loss | What you get |
| --- | --- | --- |
| `train_mse.yaml` | Mean squared error | One deterministic field. The DeepESD one also shows the `hardware` and `tracker` blocks |
| `train_asym.yaml` | Asymmetric loss for precipitation | One deterministic field, with less underestimation of extremes |
| `train_bergamma.yaml` | Bernoulli-gamma negative log-likelihood | A distribution of precipitation per gridpoint; members are samples of it |
| `train_crps.yaml` | CRPS of an ensemble (`EnsembleTrainer`) | A model with noise; every member is a forward pass |
| `CGAN/train.yaml` | Reconstruction and adversarial losses (`CGANTrainer`) | A deterministic generator |
| `CPMGEM/train.yaml`, `RESDIFF/train.yaml` | Diffusion losses | An ensemble sampled with the reverse process |

## Using a recipe

1. Create the data stores with `d4d-create` (see [Creating the data](#creating-the-data)).
2. Copy the recipes you need into the run directory, `<output_dir>/<run_ID>/`.
3. Replace the `path/to/your/...` and `path_to_your_...` placeholders, and set `x_shape`,
   `y_shape` and the channel numbers of the model from `d4d-inspect`.
4. Run the command written at the top of the recipe from the run directory.

Each training recipe has its own `run_ID`, which is also the `model_save_name`, so its best
checkpoint is `<run_ID>_best.pt`:

| Training recipe | `run_ID` |
| --- | --- |
| `DEEPESD/train_mse.yaml` | `DEEPESD_MSE` |
| `DEEPESD/train_asym.yaml` | `DEEPESD_ASYM` |
| `DEEPESD/train_bergamma.yaml` | `DEEPESD_BERGAMMA` |
| `NOISY_DEEPESD/train_crps.yaml` | `NOISY_DEEPESD_CRPS` |
| `DOWNVIT/train_crps.yaml` | `DOWNVIT_CRPS` |
| `DOWNVIT/train_mse.yaml` | `DOWNVIT_MSE` |
| `CGAN/train.yaml` | `CGAN` |
| `SONG_UNET/train_asym.yaml` | `SONG_UNET_ASYM` |
| `CPMGEM/train.yaml` | `CPMGEM` |
| `RESDIFF/train.yaml` | `RESDIFF` |

A folder has one `inference.yaml` (and one `explain.yaml`). It is written for the first
training recipe of the folder: for another one, change `run_ID` and `model_file`.

## Run directory

Every run lives in one directory, `id_dir = output_dir/run_ID`. It holds the recipes of the
run, and everything the run writes goes under its `outputs/` folder:

```
<output_dir>/
  <run_ID>/                 # the run directory
    train_mse.yaml          # d4d-train recipe
    inference.yaml          # d4d-downscale recipe
    explain.yaml            # d4d-explain recipe (optional)
    outputs/
      models/               #   checkpoints (.pt, with their metadata)
      aux_files/            #   caches (residuals, Gamma parameters, ...)
      predictions/          #   downscaled NetCDF files
      tracker/              #   figures and CSV files of the training tracker
      xai/                  #   maps written by d4d-explain
      logs/                 #   train.log
```

`run_ID` and `output_dir` are required in every training, inference and explanation recipe.
Inference and explanation use the `run_ID` and `output_dir` of the training, so
`model_file` is read from `id_dir/outputs/models/`. A second configuration is a second
directory, with its own `run_ID`.

## Creating the data

`d4d-create` converts NetCDF files to the Zarr stores that the library reads. Write one
recipe per store (for example one for the predictors and one for the predictands) from
`create_datasets/template.yaml`, which sets the input files, the variables, the period and
the imputation of NaN:

```bash
d4d-create template.yaml
d4d-inspect path/to/your/output.zarr   # variables, period, shapes and statistics
```

The imputers are in `deep4downscaling.utils.imputers`. Values and units are copied without
conversion: convert the source files first if you need other units.

## Keys shared by the recipes

These blocks mean the same in every recipe, so they are documented once, in the user guide
(`docs/user-guide/`), and the recipes only carry short comments.

| Block | Where it is documented | Notes |
| --- | --- | --- |
| `data`, `dataloader` | `training.md` | `sources:` pools several simulations; `SONG_UNET/train_asym.yaml` has a commented example |
| `model_info` | `models.md`, `losses.md`, `training.md` | Model, loss, optimizer, checkpoints |
| `tracker` | `tracker.md` | Optional. `DEEPESD/train_mse.yaml` has an example |
| `hardware` | `docs/how-to/multi-gpu.md` | Optional. Launch with `launch_ddp.sbatch` |
| `patching`, `pad_to_multiple` | `training.md` | Only the SongUNet family; examples in `SONG_UNET/train_asym.yaml` |
| `saving_info`, `physical_bounds`, `normalizer_x` | `inference.md` | Output layout, CORDEX-style files, clamps and normalizer overrides |
| `explain_params` | `explainability.md` | Gradient maps, ASM and SDM |
| `d4d_trainer`, `d4d_pydataset`, `d4d_downscaler`, `d4d_explainer` | `training.md`, `inference.md` | Model-specific classes (`module`, `name`, `kwargs`); without them the base classes are used |

Conventions:

- **Normalization of the predictands.** `mean_std` for temperature-like variables and `std`
  (no mean removal) for precipitation. CPMGEM uses `sqrt` and `minmax_neg1_1`
  [\[5\]](#ref-5). The Bernoulli-gamma and asymmetric losses work on raw precipitation, so
  their recipes have no normalizer.
- **Missing dates.** Dates that a store lists in `missing_dates` are dropped from training
  and inference.
- **Log.** `id_dir/outputs/logs/train.log`; the level is set with the `D4D_LOG_LEVEL`
  environment variable.

## Notes on the models

- **DeepESD.** `inference.yaml` also shows the CORDEX-style output (one file per variable,
  in chunks of years). `explain.yaml` computes gradient maps, the aggregated saliency map
  and the saliency dispersion map.
- **NoisyDeepESD and DownViT with noise.** Trained with `EnsembleTrainer`, which runs the
  model `members` times per batch. At inference every member of `ensemble_size` is a new
  forward pass.
- **Conditional GAN.** The model of the recipe is the generator; the discriminator is
  declared in `d4d_trainer.kwargs`. See `docs/how-to/cgan.md`.
- **SongUNet.** Deterministic use of the NCSN++ backbone with `SongUNetDetTrainer` and
  `SongUNetDetDownscaler`: the network is conditioned only on the predictors.
  `explain.yaml` uses `ExplainerSongUNetDet`.
- **CPMGEM.** `CPMGEMTrainer` and `CPMGEMDownscaler`. Training and sampling need a GPU in
  practice.
- **ResDiff.** `ResDiffTrainer`, `ResDiffPyDataset` and `ResDiffDownscaler`. It needs a
  deterministic regressor trained first (a SongUNet with `MseLoss`) whose `predictands`
  block is the same as the ResDiff one, because the residual is computed in the normalized
  space of the regressor. Set `path_regressor` to its checkpoint and keep
  `standardize_residuals: true` with `sigma_data: 1`.

## References

<a id="ref-1"></a>\[1\] Baño-Medina, J., Manzanas, R., Cimadevilla, E., Fernández, J., González-Abad, J., Cofiño, A. S., & Gutiérrez, J. M. (2022). Downscaling multi-model climate projection ensembles with deep learning (DeepESD): contribution to CORDEX EUR-44. *Geoscientific Model Development Discussions*, 2022, 1–14.

<a id="ref-2"></a>\[2\] Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S., & Poole, B. (2020). Score-based generative modeling through stochastic differential equations. *arXiv preprint arXiv:2011.13456*.

<a id="ref-3"></a>\[3\] Karras, T., Aittala, M., Aila, T., & Laine, S. (2022). Elucidating the design space of diffusion-based generative models. *Advances in Neural Information Processing Systems*, 35, 26565–26577.

<a id="ref-4"></a>\[4\] Mardani, M., Brenowitz, N., Cohen, Y., Pathak, J., Chen, C. Y., Liu, C. C., ... & Pritchard, M. (2025). Residual corrective diffusion modeling for km-scale atmospheric downscaling. *Communications Earth & Environment*, 6(1), 124.

<a id="ref-5"></a>\[5\] Addison, H., Kendon, E. J., Ravuri, S., Aitchison, L., & Watson, P. A. (2026). Machine learning emulation of precipitation from km‐scale UK regional climate simulations using a diffusion model. *Journal of Advances in Modeling Earth Systems*, 18(3), e2025MS005140.

<a id="ref-6"></a>\[6\] Lang, S., Alexe, M., Clare, M. C., Roberts, C., Adewoyin, R., Bouallègue, Z. B., et al. (2024). AIFS-CRPS: ensemble forecasting using a model trained with a loss function based on the continuous ranked probability score. *arXiv preprint arXiv:2412.15832*.
