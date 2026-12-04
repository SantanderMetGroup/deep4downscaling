# Train an ensemble with the CRPS

`EnsembleTrainer` trains a model whose forward pass draws random noise. It runs the model
several times per batch and scores the resulting ensemble with the continuous ranked
probability score (CRPS), which rewards members that are close to the target and different
from each other.

## 1. Choose the model and the loss

- **Model**: one with a random forward pass (`stochastic_forward = True`), so every call
  returns a different member of shape `(B, V, GP)`. The library ships
  [`NoisyDeepESD`](../user-guide/models.md#noisydeepesd) and
  [`DownViT`](../user-guide/models.md#downvit) with `noise_injection`.
- **Loss**: `CRPSLoss` or `CRPSSpectralLoss` (see
  [Ensembles (CRPS)](../user-guide/losses.md#ensembles-crps)). Any other loss raises
  `ValueError`.

## 2. Write the recipe

The complete recipes are `recipes/NOISY_DEEPESD/train_crps.yaml` and
`recipes/DOWNVIT/train_crps.yaml`. These are the blocks that differ from a deterministic
recipe:

```yaml
d4d_trainer:
  name: EnsembleTrainer
  module: deep4downscaling.core.trainers.trainer_ensemble

model_info:
  loss_params:
    name: CRPSLoss
    module: deep4downscaling.deep.loss
    kwargs: {ignore_nans: true}
  model_params:
    name: NoisyDeepESD
    module: deep4downscaling.deep.models.cnn.noisy_deepesd
    kwargs:
      x_shape: [15, 16, 16]     # (C, H, W) of the predictors
      y_shape: [1, 128, 128]    # (V, H, W) of the predictands
      noise_channels: 8
  training_params:
    num_epochs: 1000
    optimizer_params: {lr: 0.0001}
    kwargs:
      members: 2                # forward passes per batch, at least 2
```

`members` is the size of the training ensemble. Each member is a forward pass with its
gradient, so time and memory per batch grow with it. The losses use the fair CRPS, whose
expected value does not depend on the number of members, so 2 is enough to train.

## 3. Train

```bash
d4d-train train_crps.yaml
```

For every batch the trainer calls the model `members` times, stacks the fields as
`(B, M, V, GP)` and gives them to the loss.

## 4. Read the losses

`losses.csv` of the [tracker](../user-guide/tracker.md) has the terms of the loss next to
`train_loss` and `val_loss`:

| Column | Meaning |
| --- | --- |
| `train_accuracy`, `val_accuracy` | Mean distance between the members and the target |
| `train_spread`, `val_spread` | Mean distance between the members |

The loss is `accuracy - spread`. `CRPSSpectralLoss` writes `field_accuracy`,
`field_spread`, `spectral_accuracy` and `spectral_spread` instead. On the epochs of the
diagnostics, `loss_components.png` shows them.

A spread that stays near 0 means the model ignores its noise and the members are almost
equal. Training-time metrics (`training_params.metrics`) score the mean of the members.

## 5. Downscale

Every member of `ensemble_size` is a new forward pass, so the size of the ensemble is
chosen at inference and does not depend on `members`:

```yaml
ensemble_size: 10
model_file: NOISY_DEEPESD_CRPS_best.pt
```

The prediction file has a `member` dimension.

## Good to know

- **Deterministic `DownViT`**: without `noise_injection` it is trained with the base
  `Trainer` and a deterministic loss (`recipes/DOWNVIT/train_mse.yaml`).
- **Spectral term**: `CRPSSpectralLoss` needs `H_shape` and `W_shape`, the size of the
  predictand grid, so it applies to predictands on a grid.
- **One process**: `EnsembleTrainer` is not verified for multi-GPU (DDP) training.
- **As a generator**: a model with noise can also be the generator of a
  [conditional GAN](cgan.md).
