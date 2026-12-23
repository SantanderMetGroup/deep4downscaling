# Resume training

`d4d-train` can continue a training run from one of its checkpoints, for example after a
job hit its time limit.

## 1. Choose the checkpoint to resume from

`<model_save_name>_last.pt` is written at the end of every epoch and replaces the one of
the previous epoch, so it is always the last completed epoch: resume from it after a job
was killed or hit its time limit. The best checkpoint (`<model_save_name>_best.pt`) is only
written when the validation loss improves, and only with a `validation_period`. To keep
intermediate states as well, write periodic checkpoints:

```yaml
model_info:
  saving_params:
    model_save_name: DEEPESD_BERGAMMA
    save_every_n_epochs: 2      # writes DEEPESD_BERGAMMA_epoch<n>.pt
    save_every_n_steps: 300     # writes DEEPESD_BERGAMMA_step<n>.pt
```

- `_epoch<n>.pt` is written when `save_every_n_epochs` epochs have passed since the last one;
  `n` is the 0-based epoch index.
- `_step<n>.pt` is written at the end of an epoch when at least `save_every_n_steps`
  optimizer steps have passed since the last one; `n` is the global step.
- Files are not deleted; every periodic checkpoint is kept.
- Every checkpoint is written to a temporary file and then renamed, so a job killed while
  writing leaves the previous file intact.

## 2. Resume

Point `resume_checkpoint` to a file in `id_dir/outputs/models/` and run the same recipe
again. `overwrite: true` is not needed: with `resume_checkpoint` set, `d4d-train` trains even
though the models folder already holds checkpoints of the model.

```yaml
run_ID: DEEPESD_BERGAMMA
output_dir: path/to/your/project

model_info:
  saving_params:
    model_save_name: DEEPESD_BERGAMMA
    resume_checkpoint: DEEPESD_BERGAMMA_last.pt
```

```bash
d4d-train train_bergamma.yaml
```

The trainer builds the model, optimizer and scheduler from the recipe and then restores
from the checkpoint:

| Restored | From |
| --- | --- |
| Model weights (without `ema_decay`) | `model_state_dict` |
| With `ema_decay`: EMA weights | `model_state_dict` |
| With `ema_decay`: raw training weights | `resume_state` |
| Optimizer state (Adam moments, learning rate) | `optimizer_state_dict` |
| Scheduler state | `scheduler_state_dict`, when the recipe has a scheduler |
| `GradScaler` state (float16 `amp`) | `resume_state` |
| State of losses that change during training (`DWAWeightedMseLoss`) | `resume_state` |
| With `CGANTrainer`: discriminator weights and its optimizer | `resume_state` |
| First epoch (`epoch + 1`) and global step | `epoch` and `global_step` |
| Loss history and best validation loss | `train_losses`, `valid_losses` (every epoch) and `best_val_loss` |
| Early-stopping and constraint counters, checkpoint cadence, logged learning rate | `resume_state` |
| Metrics history and best epoch of training-time metrics | `metrics_history` and `metadata["selection"]` |
| Python, NumPy, PyTorch and CUDA random states | `resume_state` |

Checkpoints are written at the end of an epoch, so the stored `epoch` was fully trained and
the loop continues at the next one (epoch 7 for `DEEPESD_BERGAMMA_epoch6.pt`). If the
checkpoint already reached `num_epochs`, nothing is trained and the log says so. If the file
does not exist, a warning is logged and training starts from scratch.

## 3. Exact or not

A resumed run gives exactly the same checkpoints and losses as a run that never stopped when
it runs in a single process with `dataloader.num_workers: 0` (or
`dataloader.persistent_workers: false`). It is a valid continuation, but not bit-identical:

- with persistent data loader workers (the default when `num_workers > 0`);
- on GPU with non-deterministic kernels;
- when the number of CUDA devices differs from the run that wrote the checkpoint: the CUDA
  random states are not restored and a warning says so.

## 4. Older checkpoints

Checkpoints written by earlier versions have no `resume_state`. They still resume as before,
with one warning that lists what cannot be restored: the counters are derived from the loss
history, the random states are not restored and, with `ema_decay`, training continues from
the EMA weights.

Even older checkpoints kept only the losses of the last 100 epochs and no `best_val_loss`.
When such a checkpoint has fewer stored losses than completed epochs, the missing early
epochs are restored as NaN and a warning is logged; the best validation loss is then the
lowest stored one.

## Tips

- Keep the model, loss and data blocks unchanged: the weights are loaded into the model
  built from the current recipe, so its architecture must match the checkpoint.
- If you change `optimizer_params` or the scheduler, the restored optimizer and scheduler
  states still carry the old values (for example the learning rate).
- Loss settings (for example the weights of `WeightedMseLoss`) are taken from the recipe,
  not from the checkpoint. Only losses whose state changes during training
  (`DWAWeightedMseLoss`) are restored from the checkpoint.
- With `ema_decay`, the top-level weights of a checkpoint are the EMA weights and training
  resumes from the raw training weights stored in `resume_state`. Each checkpoint is larger
  by one copy of the model weights.
- The tracker rewrites `losses.csv` from the restored history; the resumed run writes a new log file `outputs/logs/train_<YYYYmmdd-HHMMSS>.log`.
- At the start of training the tracker removes, for the epochs greater than or equal to the
  first epoch to train, the rows of its metric files (`metric_<name>_<var>.csv`) and the
  `epoch_XXXX/` folders. A resumed run keeps the records up to the checkpoint epoch, so no
  epoch appears twice, and computes the diagnostics on the same epochs as an uninterrupted
  run. `losses.csv` has no duplicates.
- `num_epochs` is the total number of epochs, not the number of additional ones.

## Related

- [Training](../user-guide/training.md#files-written)
- [Trainers API](../api/core/trainers.md)
- [Workflow](../user-guide/workflow.md)
