# Resume training

`d4p-train` can continue a training run from one of its checkpoints, for example after a
job hit its time limit.

## 1. Write periodic checkpoints

The best checkpoint (`<model_save_name>_best.pt`) is only written when the validation loss
improves, and only with a `validation_period`. For long runs, also write periodic checkpoints:

```yaml
model_info:
  saving_params:
    model_save_name: DeepESD_BerGamma
    save_every_n_epochs: 2      # writes DeepESD_BerGamma_epoch<n>.pt
    save_every_n_steps: 300     # writes DeepESD_BerGamma_step<n>.pt
```

- `_epoch<n>.pt` is written when `save_every_n_epochs` epochs have passed since the last one;
  `n` is the 0-based epoch index.
- `_step<n>.pt` is written at the end of an epoch when at least `save_every_n_steps`
  optimizer steps have passed since the last one; `n` is the global step.
- Files are not deleted; every periodic checkpoint is kept.
- Without a `validation_period`, at least one of the two keys is required.

## 2. Resume

Point `resume_checkpoint` to a file in `id_dir/outputs/models/` and run the same recipe
again. `overwrite: true` is not needed: with `resume_checkpoint` set, `d4p-train` trains even
though the models folder already holds checkpoints of the model.

```yaml
run_ID: DEEPESD_BG
output_dir: path/to/your/project

model_info:
  saving_params:
    model_save_name: DeepESD_BerGamma
    save_every_n_epochs: 2
    resume_checkpoint: DeepESD_BerGamma_epoch6.pt
```

```bash
d4p-train train.yaml
```

The trainer builds the model, optimizer and scheduler from the recipe and then restores
from the checkpoint:

| Restored | From |
| --- | --- |
| Model weights | `model_state_dict` |
| Optimizer state (Adam moments, learning rate) | `optimizer_state_dict` |
| Scheduler state | `scheduler_state_dict`, when the recipe has a scheduler |
| First epoch (`epoch + 1`) and global step | `epoch` and `global_step` |
| Loss history, best validation loss and early-stopping counter | `train_losses`, `valid_losses` (every epoch) and `best_val_loss` |
| Best epoch and constraint counters of training-time metrics | `metrics_history` |

Checkpoints are written at the end of an epoch, so the stored `epoch` was fully trained and
the loop continues at the next one (epoch 7 for `DeepESD_BerGamma_epoch6.pt`). If the
checkpoint already reached `num_epochs`, nothing is trained and the log says so. If the file
does not exist, a warning is logged and training starts from scratch.

Older checkpoints kept only the losses of the last 100 epochs and no `best_val_loss`. When
such a checkpoint has fewer stored losses than completed epochs, the missing early epochs are
restored as NaN and a warning is logged; the best validation loss is then the lowest stored
one.

## Tips

- Keep the model, loss and data blocks unchanged: the weights are loaded into the model
  built from the current recipe, so its architecture must match the checkpoint.
- If you change `optimizer_params` or the scheduler, the restored optimizer and scheduler
  states still carry the old values (for example the learning rate).
- With `ema_decay`, checkpoints hold the EMA weights, and training resumes from them.
- Checkpoints of multi-GPU runs resume on any number of GPUs; under DDP every rank loads the
  file.
- The tracker rewrites `losses.csv` from the restored history; `train.log` is appended to.
- At the start of training the tracker removes the rows with `epoch` greater than or equal
  to the first epoch to train from its metric files (`metric_<name>_<var>.csv`). A resumed
  run keeps the rows up to the checkpoint epoch, so no epoch appears twice, and computes the
  diagnostics on the same epochs as an uninterrupted run. The `epoch_XXXX/` folders are not
  removed. `losses.csv` has no duplicates.
- `num_epochs` is the total number of epochs, not the number of additional ones.

## Related

- [Training](../user-guide/training.md#files-written)
- [Trainers API](../api/core/trainers.md)
- [Workflow](../user-guide/workflow.md)
