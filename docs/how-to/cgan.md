# Train a conditional GAN

`CGANTrainer` trains a model (the generator) against a discriminator. The generator learns
from two terms: a reconstruction loss against the target and an adversarial loss given by the
discriminator, which pushes the generated fields to look like real ones.

## 1. Choose the generator and the discriminator

- **Generator**: the model of the recipe (`model_info.model_params`). Any model called as
  `model(x, f)` that returns a field of shape `(B, V, GP)` works, for example `DeepESD`,
  `NoisyDeepESD` or `DownViT`.
- **Discriminator**: a model called as `discriminator(x, y)` that returns logits of shape
  `(B, 1)`. The library ships
  [`DeepESDDiscriminator`](../user-guide/models.md#deepesddiscriminator).
- **Reconstruction loss**: the loss of the recipe (`model_info.loss_params`), for example
  `MseLoss` or `MaeLoss`. Losses that need a distribution or an ensemble (`NLLGaussianLoss`,
  `NLLBerGammaLoss`, `CRPSLoss`) do not apply: the discriminator needs a field.

## 2. Write the recipe

The complete recipes are `recipes/CGAN/train.yaml` and `recipes/CGAN/inference.yaml`. To
write your own, start from a recipe that trains the generator alone and add the
`d4d_trainer` block:

```yaml
d4d_trainer:
  name: CGANTrainer
  module: deep4downscaling.core.trainers.trainer_cgan
  kwargs:
    discriminator_params:
      name: DeepESDDiscriminator
      module: deep4downscaling.deep.models.cnn.discriminator
      kwargs:
        x_shape: [15, 16, 16]     # (C, H, W) of the predictors
        y_shape: [1, 128, 128]    # (V, H, W) of the predictands
    disc_optimizer_params:
      lr: 0.0001
    lambda_recon: 1.0
    lambda_adv: 0.001

model_info:
  loss_params:
    name: MseLoss
    module: deep4downscaling.deep.loss
    kwargs: {ignore_nans: true}
  model_params:
    name: DeepESD
    module: deep4downscaling.deep.models.cnn.deepesd
    kwargs:
      x_shape: [15, 16, 16]
      y_shape: [1, 128, 128]
  training_params:
    num_epochs: 100
    optimizer_params: {lr: 0.0001}
```

| Key of `d4d_trainer.kwargs` | Default | Meaning |
| --- | --- | --- |
| `discriminator_params` | required | `module`, `name` and `kwargs` of the discriminator |
| `disc_optimizer_params` | `training_params.optimizer_params` | Arguments of the Adam optimizer of the discriminator |
| `lambda_recon` | `1.0` | Weight of the reconstruction term in the loss of the generator |
| `lambda_adv` | `1.0` | Weight of the adversarial term in the loss of the generator |

`training_params` (optimizer, scheduler, `grad_clip`, `ema_decay`, `amp`) applies to the
generator. The discriminator uses Adam with a constant learning rate.

## 3. Train

```bash
d4d-train train.yaml
```

Every batch takes two steps:

1. The discriminator is trained to tell the target from a generated field:
   `0.5 * (BCE(D(x, y), 1) + BCE(D(x, G(x)), 0))`.
2. The generator is trained with
   `lambda_recon * recon(y, G(x)) + lambda_adv * BCE(D(x, G(x)), 1)`.

`BCE` is the binary cross-entropy on the logits of the discriminator.

## 4. Read the losses

`losses.csv` of the [tracker](../user-guide/tracker.md) has these columns:

| Column | Meaning |
| --- | --- |
| `train_loss` | Loss of the generator (the weighted sum of its two terms) |
| `val_loss` | Reconstruction loss on the validation period |
| `train_g_recon` | Reconstruction term, before `lambda_recon`. Compare it with `val_loss` |
| `train_g_adv` | Adversarial term, before `lambda_adv` |
| `train_d_real` | Loss of the discriminator on the targets |
| `train_d_fake` | Loss of the discriminator on the generated fields |

The best checkpoint and the early stopping follow `val_loss`, so they select the generator
with the lowest reconstruction error. To keep generators of later epochs as well, set
`saving_params.save_every_n_epochs`.

A discriminator that wins (`train_d_real` and `train_d_fake` near 0, `train_g_adv` growing)
leaves the generator without a useful signal. Lower the learning rate of the discriminator or
`lambda_adv`.

## 5. Downscale

Checkpoints hold the generator, as for any other model, so `d4d-downscale` needs nothing
specific:

```yaml
model_file: CGAN_best.pt
```

## Good to know

- **Resuming**: checkpoints also hold the discriminator and its optimizer (in
  `resume_state`), so [a resumed training](resume-training.md) continues as if it had not
  stopped.
- **Targets with NaN**: gridpoints where the target is NaN are set to 0 in the real and in
  the generated field before the discriminator sees them. Use `ignore_nans: true` in the
  reconstruction loss.
- **One process**: `CGANTrainer` does not support multi-GPU (DDP) training.
- **Mixed precision**: with float16 `amp`, both optimizers share one `GradScaler`.
