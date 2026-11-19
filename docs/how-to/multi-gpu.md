# Train on several GPUs

Steps to move a working single-GPU training recipe to DistributedDataParallel (DDP). See
[Distributed training](../user-guide/distributed.md) for how it works.

## 1. Add the `hardware` block

```yaml
hardware:
  num_nodes: 1          # nodes
  gpus_per_node: 4      # one process per GPU
```

`num_nodes * gpus_per_node` must be greater than 1; otherwise DDP is not started.

## 2. Adjust the batch size

`dataloader.batch_size` is per GPU, so the global batch becomes
`batch_size * num_nodes * gpus_per_node`. To reproduce a single-GPU run with
`batch_size: 64` on 4 GPUs, set `batch_size: 16`; or keep 64 and consider a larger learning
rate.

## 3. Launch

With SLURM, using the script of the repository (allocation equal to the `hardware` block):

```bash
sbatch --nodes=1 --ntasks-per-node=4 --gres=gpu:4 recipes/launch_ddp.sbatch train.yaml
```

Without SLURM, on one machine:

```bash
torchrun --standalone --nproc_per_node=4 --no-python d4p-train train.yaml
```

Do not run plain `d4p-train` with a multi-GPU `hardware` block: without launcher variables
it stops with `RuntimeError`.

## 4. Check the run

- `outputs/logs/train.log` (written by rank 0) starts with
  `DDP initialized: backend=nccl world_size=4 ...` and
  `Starting training for N epochs on CUDA:0 (DDP, world_size=4)`.
- The time per epoch should drop roughly with the number of GPUs; the number of steps per
  epoch drops by the same factor.
- Checkpoints, tracker files and logs are written once, by rank 0, and load on a single GPU
  or CPU for inference.

## Troubleshooting

| Symptom | Cause |
| --- | --- |
| Warning `Launcher world_size=... differs from recipe hardware` | The allocation does not match `hardware`; the launcher value is used |
| Several runs write the same files | `hardware` requests one device while the launcher starts several processes |
| Port already in use | Set `MASTER_PORT` (the sbatch script derives it from the job id) or `hardware.master_port` |
| Error about parameters that did not receive gradients | Set `training_params.ddp_find_unused_parameters: true` |

## Related

- [Distributed training](../user-guide/distributed.md)
- [Multi-GPU tutorial](../tutorials/index.md)
