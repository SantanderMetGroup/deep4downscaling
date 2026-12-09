# Trainers

This folder contains the classes that train a model from a recipe (`d4d-train`).

The trainer is selected with the `d4d_trainer` block of the recipe (`module`, `name`,
`kwargs`); without it the base `Trainer` is used. Every model-specific module defines a
model-specific class that subclasses `Trainer` and overrides `model_backprop` (and
`predict_batch` when training-time metrics are supported).

## Contents

- `trainer.py`: base `Trainer`. Builds the pydatasets, data loaders, model, loss and
  input normalizers, and runs the training loop: optimizer and scheduler, mixed
  precision, EMA, early stopping, training-time metrics, checkpoints
  (`<model>_last.pt`, `<model>_best.pt`, `<model>_epoch<n>.pt`, `<model>_step<n>.pt`)
  and monitoring through the file-based tracker (`tracker` block). `<model>_last.pt` is
  written at the end of every epoch and replaces the previous one. With validation data,
  `<model>_best.pt` is written whenever the validation loss improves, with or without
  `patience_early_stopping`. Checkpoints are written at the end of an epoch, and a run
  resumed from one (`resume_checkpoint`) continues at the next epoch. Checkpoints hold
  the loss of every epoch (`train_losses`, `valid_losses`) and, with validation data,
  the best validation loss so far (`best_val_loss`), so a resumed run restores the
  best checkpoint criterion and the early-stopping counter. Checkpoints written before
  this kept only the last 100 losses: on resume their lists are padded at the front
  with NaN (with a warning) and the best validation loss is the lowest stored one. At
  the start of training the tracker removes the `metric_<name>_<var>.csv` rows and
  the `epoch_XXXX` folders of the epochs that are trained again (all of them for a run
  from scratch), so resumed and rerun trainings do not duplicate them. Every checkpoint
  also holds a `resume_state` (raw training weights with EMA, GradScaler and loss
  state, counters and random states), so a resumed run continues from the full
  training state; checkpoints without it resume as before, with a warning. The tracker
  diagnostics do not shift the training random streams. Training-time metrics
  (`training_params.metrics`) of models trained with `NLLGaussianLoss` or
  `NLLBerGammaLoss` score the expected value of the predicted distribution, in the
  normalized space; the `NLLBerGammaLoss` `threshold` is in the normalized units of the
  target when the predictands have a normalizer.
- `trainer_ensemble.py`: models with a random forward pass, trained on an ensemble of
  forward passes of each batch with a CRPS loss.
- `trainer_cgan.py`: conditional GAN. The model of the recipe is the generator, trained
  with a reconstruction loss and an adversarial loss against a discriminator
  (`d4d_trainer.kwargs`). Single process only.
- `trainer_song_unet_det.py`: deterministic SongUNet regressor, with optional patched
  training and reflection padding.
- `trainer_cpmgem.py`: CPMGEM diffusion model (continuous-time sub-VP SDE).
- `trainer_resdiff.py`: residual diffusion (ResDiff) on top of a pretrained regressor.
