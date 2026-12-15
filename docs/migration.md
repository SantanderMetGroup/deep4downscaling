# Migration guide

This page is for users of `deep4downscaling` version 1. Version 2 runs through YAML recipes (`d4d-train`, `d4d-downscale`), so the v1 training loops and notebooks have no direct equivalent. The models and losses ported from v1 changed as follows.

Models:

| v1 | v2 |
| --- | --- |
| `ViT`, `NoisyViT` | `DownViT` (`deep.models.vit.downvit`): `noise_injection: null` is `ViT`; `cln` or `concat` is `NoisyViT` |
| `NoisyDeepESD` | `NoisyDeepESD` (`deep.models.cnn.noisy_deepesd`) |
| `DeepESD_Discriminator` | `DeepESDDiscriminator` (`deep.models.cnn.discriminator`) |

- Shapes have no batch dimension: `x_shape` is `(C, H, W)` and `y_shape` is `(V, H, W)` or `(V, GP)`. The output is always `(B, V, GP)`, also for one variable. `num_vars` is removed.
- `last_relu: true` becomes `output_activation` with a ReLU for each variable.
- The `orog` tensor of `ViT` and `NoisyViT` is removed. Orography is a forcing on the predictand grid: set `f_shape: [1, GP]` and declare it in the `forcings` block of the recipe.
- `members_for_training` and the list output are removed. Each forward pass returns one member; `EnsembleTrainer` runs `members` passes per batch.
- `NoisyDeepESD`: `num_channels_noise` becomes `noise_channels` and `filters_last_conv` becomes `filters: [50, 25, <last>]`.
- `DeepESDDiscriminator` returns logits (apply `torch.sigmoid` for the v1 probability), takes `y` as `(B, V, GP)`, and `filters_last_conv` becomes `filters` (default `[50, 25, 25]`).
- The layers keep their v1 names, so a v1 `state_dict` loads into the v2 class.

Losses:

- `CRPSLoss` and `CRPSSpectralLoss` keep their arguments and give the same values and gradients. The ensemble is one tensor `(B, M, V, GP)` with the members on dimension 1, instead of a list; the target is `(B, V, GP)`.
- `last_components` keeps its keys but holds detached 0-d tensors instead of Python floats. The tracker logs them (see [Files written](user-guide/tracker.md#files-written)).

Conditional GAN:

- `standard_cgan_training_loop` becomes `CGANTrainer` (`core.trainers.trainer_cgan`), selected with `d4d_trainer` in the recipe (see [Train a conditional GAN](how-to/cgan.md)). The two steps of a batch and the losses are those of v1.
- The generator is the model of the recipe, and the discriminator and its optimizer are declared in `d4d_trainer.kwargs` (`discriminator_params`, `disc_optimizer_params`). `lambda_adv` and `lambda_recon` keep their names and defaults.
- `freq_train_gen` and `freq_train_disc` are removed: both networks train at every batch.
- The adversarial loss is `BCEWithLogitsLoss` on the logits of the discriminator, which gives the values of the v1 sigmoid and `BCELoss` and is safe with mixed precision. One `GradScaler` serves both optimizers.
- With validation data, the best checkpoint follows the validation reconstruction loss (`<model>_best.pt`); v1 overwrote the generator at every epoch. Checkpoints hold the generator, and the discriminator only in their `resume_state`.
- The adversarial training with FGSM (`adversarial_training_loop`) is not ported.

Explainability:

- `compute_asm` and `compute_sdm` (`deep.xai`) become `method: asm` and `method: sdm` of `d4d-explain` (see [ASM and SDM](user-guide/explainability.md#asm-and-sdm)). captum is not needed: the saliency is the gradient that `Explainer` computes.
- The ASM is the mean over the gridpoints. v1 divided the sum over `N` gridpoints by `N + 1`, so the v2 values are those of v1 times `(N + 1) / N`. The SDM has the v1 values.
- The maps are always post-processed (`postprocess=True` in v1); `noise_threshold: 0` turns the filter off. `batch_size` of v1 is `gridpoint_batch_size`.
- No mask is given: the gridpoints without data come from the template or from the checkpoint, and `target_region` selects a part of the domain.
- `compute_ism` (the saliency maps of one gridpoint) is `method: gradient` with a `point` `target_region`. It writes the signed gradient and its relative view `saliency_percent`; the noise filter of v1 is not applied.

Normalization with operators:

- For a variable with an `operator` (for example `pr: sqrt`), the normalizer statistics are computed from the data of `path_reference` after applying the operator. Before, `mean_std` and `std` used the raw statistics (with a warning) and `minmax_neg1_1` applied the operator to the raw `min` and `max`, which gives the same result as now.
- `path_reference` must be a data store: stores holding only statistics (computed with an external script) raise an error.
- Checkpoints trained before this change keep their raw statistics and give the same predictions; retrain to use the operator-space statistics.

Notebooks:

The v1 notebooks are not carried over. Each one corresponds to a recipe (see `recipes/README.md`); the [tutorials](tutorials/index.md) show complete runs.

| v1 notebook | v2 recipe |
| --- | --- |
| `downscaling_deepesd`, `downscaling_deepesd_canary_islands` | `DEEPESD/train_asym.yaml` |
| `cordexbench_downscaling_deepesd` | `DEEPESD/train_mse.yaml` |
| `downscaling_stochastic_deepesd` | `DEEPESD/train_bergamma.yaml` |
| `downscaling_cgan` | `CGAN/train.yaml` |
| `downscaling_vit` | `DOWNVIT/train_crps.yaml` (and `NOISY_DEEPESD/train_crps.yaml` for the CNN with noise) |
| `explainability_deepesd` | `DEEPESD/explain.yaml` |

Not ported: the v1 metrics (`metrics`, `metrics_ccs`), the figures of `viz`, the prediction functions of `deep.pred` (use `d4d-downscale`), the training loops of `deep.train` (use `d4d-train`) and the adversarial training with FGSM. The diagnostics of the [training tracker](user-guide/tracker.md) and `deep4downscaling.viz` replace the metrics and the figures.
