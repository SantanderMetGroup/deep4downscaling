# Distributed training

`d4d-train` can train on several GPUs and nodes with PyTorch DistributedDataParallel (DDP).
The recipe only changes in its `hardware` block; the launcher (`srun` or `torchrun`)
starts one process per GPU. The helpers are in `deep4downscaling.utils.distributed`.

## The `hardware` block

```yaml
hardware:
  num_nodes: 2
  gpus_per_node: 4
  master_port: 29500     # optional
```

| Key | Default | Meaning |
| --- | --- | --- |
| `num_nodes` | `1` | Number of nodes |
| `gpus_per_node` | `1` | GPUs (processes) per node |
| `master_port` | `29500` | Rendezvous port, used under SLURM when `MASTER_PORT` is not set |

- With `num_nodes * gpus_per_node <= 1` (or no block) DDP is not started: training runs in a
  single process, on the GPU if available, otherwise on the CPU.
- With more than one worker, `d4d-train` reads the rank from the launcher environment
  (SLURM first: `SLURM_PROCID`, `SLURM_LOCALID`, `SLURM_NTASKS`; then torchrun: `RANK`,
  `LOCAL_RANK`, `WORLD_SIZE`), binds each process to its local GPU and starts an NCCL
  process group. CUDA is required.
- Without launcher variables it stops with `RuntimeError`. If the launcher's world size
  differs from the recipe, a warning is logged and the launcher value is used.
- Under SLURM, `MASTER_ADDR` is taken from the first node of `SLURM_NODELIST` when not set.

## Launching

### SLURM

`recipes/launch_ddp.sbatch` runs one `d4d-train` task per GPU with `srun`:

```bash
sbatch --nodes=2 --ntasks-per-node=4 --gres=gpu:4 recipes/launch_ddp.sbatch train.yaml
```

The script sets `MASTER_PORT` from the job id (so concurrent jobs do not collide) and runs
`srun --kill-on-bad-exit=1 d4d-train "$RECIPE"`. The allocation must match the `hardware`
block (`--nodes` = `num_nodes`, `--ntasks-per-node` = `gpus_per_node`). Add the account,
partition and environment activation of your cluster to the script.

An interactive allocation works the same way:

```bash
srun --nodes=1 --ntasks-per-node=4 --gres=gpu:4 d4d-train train.yaml
```

### torchrun

On a single machine without SLURM:

```bash
torchrun --standalone --nproc_per_node=4 --no-python d4d-train train.yaml
```

with `hardware: {num_nodes: 1, gpus_per_node: 4}`. If the `hardware` block requests one
device, every process trains on its own, as a separate single-process run.

## Batch size and data

- `dataloader.batch_size` is the batch **per GPU**. The global batch is
  `batch_size * num_nodes * gpus_per_node`. To keep the optimization of a single-GPU run,
  divide `batch_size` by the number of GPUs, or scale the learning rate.
- Each process reads its own shard of the training set through a `DistributedSampler`
  (with `drop_last=False`, so the last shard may repeat a few samples). The sampler does the
  shuffling and is reseeded every epoch; `dataloader.shuffle` only sets whether it shuffles.
- The validation set is also sharded. Epoch losses and training-time metrics are averaged
  over all processes, so every rank sees the same values.
- `ddp_find_unused_parameters` in `training_params` is passed to `DistributedDataParallel`
  (default `false`).

## What runs on rank 0 only

| Task | Rank 0 | Other ranks |
| --- | --- | --- |
| Create `outputs/models`, `aux_files`, `predictions` and `logs/train.log` | yes | wait at a barrier |
| `INFO` log messages | yes | only `ERROR` |
| Checkpoints (`_best`, `_epoch<n>`, `_step<n>`) and EMA swap before saving | yes | wait at a barrier |
| Training tracker (CSV files and figures) | yes | no-op monitor |
| `<model_save_name>_metrics.csv` | yes | no |
| ResDiff residual cache | written by rank 0 | read after a barrier |

Forward, backward, validation and metric passes run on every rank. Checkpoints store the
unwrapped model, so their keys have no `module.` prefix and load on a single device. The
random states stored for resuming (`resume_state`) are those of rank 0: on resume, rank 0
restores them and the other ranks keep their own, so a resumed multi-GPU run is a valid
continuation but not bit-identical to an uninterrupted one (see
[Resuming](training.md#resuming)).

## Related

- [Multi-GPU how-to](../how-to/multi-gpu.md)
- [Training](training.md)
- [Logging](logging.md)
- [Multi-GPU tutorial](../tutorials/index.md)
