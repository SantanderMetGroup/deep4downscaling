# DeepESD on multiple GPUs

This tutorial trains the DeepESD recipe of the [DeepESD tutorial](deepesd.md) on several GPUs, on one node or across nodes, with PyTorch DistributedDataParallel (DDP) launched by SLURM. Dataset creation, inspection and downscaling are unchanged; only the training step is parallelized, through a `hardware` block in the training recipe.

## What you will learn

- How DDP training works in `deep4downscaling` and how it changes the effective batch size.
- How to configure the `hardware` block of a training recipe.
- How to launch the training with SLURM using the provided `sbatch` script, or with `torchrun`.
- How to check that a multi-GPU run behaves as expected, and how to resume it.

## Requirements

- **Installation.** `deep4downscaling` installed as described in the [installation guide](https://deep4downscaling.readthedocs.io/en/latest/getting-started/installation/), with a CUDA build of PyTorch that matches the cluster drivers.
- **Data.** The CORDEX-ML-Bench Alps domain and the Zarr stores of the [DeepESD tutorial](deepesd.md#1-create-the-datasets).
- **Hardware.** A SLURM cluster with at least two CUDA GPUs; the NCCL backend is used. DDP is not available on CPU.

## Data

The data, periods and Zarr stores are those of the [DeepESD tutorial](deepesd.md#data): predictors `datasets/predictors_1961-1980.zarr` (15 variables, 16 x 16), predictands `datasets/predictands_1961-1980.zarr` (`tasmax` and `pr`, 128 x 128) and test predictors `datasets/predictors_1981-2000.zarr`. Training covers 1961-1979 except 1967 and 1975, validation 1967 and 1975, and test 1981.

### How DDP works in deep4downscaling

- Each GPU runs a process with an identical copy of the model and its own optimizer.
- A `DistributedSampler` splits the training set across processes, so each GPU sees a different part of the data at every epoch. The order is reshuffled every epoch when `shuffle: true`.
- After every backward pass the gradients are averaged across processes, so all copies stay identical. The effect is that of training with a larger batch.
- The training and validation losses are averaged across processes at the end of every epoch, so the logged values cover the whole dataset.
- Only the main process (rank 0) writes checkpoints, runs the tracker and logs. The other processes log errors only.

With `dataloader.batch_size: 64`, `num_nodes: 2` and `gpus_per_node: 4`:

- Batch per GPU: 64 samples.
- Effective batch per optimizer step: 64 x 2 x 4 = 512 samples.
- Steps per epoch: about one eighth of the single-GPU number.

Because the effective batch grows with the number of processes, a common starting point is to multiply the learning rate by the number of processes (linear scaling) and adjust it from there.

## 1. Create the datasets

Create the three Zarr stores as in [step 1 of the DeepESD tutorial](deepesd.md#1-create-the-datasets). Dataset creation runs on a single process; do it once before submitting the training job.

```bash
d4d-create datasets/predictors_1961-1980.yaml
d4d-create datasets/predictands_1961-1980.yaml
d4d-create datasets/predictors_1981-2000.yaml
```

**Expected output.** The three stores in `datasets/`.

## 2. Inspect the datasets

```bash
d4d-inspect datasets/predictors_1961-1980.zarr
d4d-inspect datasets/predictands_1961-1980.zarr
```

**Expected output.** The report described in [step 2 of the DeepESD tutorial](deepesd.md#2-inspect-the-datasets): 15 predictor variables on 256 gridpoints and the predictands on 16384 gridpoints, which give `x_shape: [15, 16, 16]` and `y_shape: [1, 128, 128]`.

## 3. Train

### 3.1 Add the hardware block

`deepesd_ddp/train.yaml` is the DeepESD recipe with a `hardware` block, a per-GPU batch size and a scaled learning rate:

```yaml
run_ID: deepesd_ddp
output_dir: .
overwrite: true

# --- Hardware / data-parallel training ---
hardware:
  num_nodes: 2
  gpus_per_node: 4
  # master_port: 29500

data:
  load_in_memory: true
  training_period: [1961, 1962, 1963, 1964, 1965, 1966, 1968, 1969, 1970,
                    1971, 1972, 1973, 1974, 1976, 1977, 1978, 1979]
  validation_period: [1967, 1975]

  predictors:
    paths:
      - ./datasets/predictors_1961-1980.zarr
    variables:
    normalizer:
      path_reference: ./datasets/predictors_1961-1980.zarr
      default: mean_std
    transform_to_2D: true

  predictands:
    paths:
      - ./datasets/predictands_1961-1980.zarr
    variables: [tasmax]
    normalizer:
      path_reference: ./datasets/predictands_1961-1980.zarr
      default: mean_std

dataloader:
  batch_size: 64        # per GPU; the effective batch is 64 x 8
  shuffle: true
  num_workers: 4

model_info:
  saving_params:
    model_save_name: DEEPESD_MSE_DDP
  loss_params:
    name: MseLoss
    module: deep4downscaling.deep.loss
    kwargs:
      ignore_nans: true
  model_params:
    name: DeepESD
    module: deep4downscaling.deep.models.cnn.deepesd
    kwargs:
      x_shape: [15, 16, 16]
      y_shape: [1, 128, 128]
      filters: [50, 25, 10]
      kernel_size: 3
  training_params:
    num_epochs: 1000
    patience_early_stopping: 30
    optimizer_params:
      lr: 0.0008        # 0.0001 x 8 processes (linear scaling)
    # ddp_find_unused_parameters: false

tracker:
  compute_diagnostics_every_n_epochs: 10
  metrics:
    default:
      - [Mean, bias]
      - rmse
```

Important keys:

- `hardware.num_nodes`, `hardware.gpus_per_node`: the number of processes expected is their product. When it is 1 (or the block is omitted), the trainer runs as a single process on one GPU or the CPU, and nothing else changes.
- `hardware.master_port`: rendezvous port, used only under SLURM and only when the `MASTER_PORT` environment variable is not set. The default is 29500.
- `dataloader.batch_size`: batch size per GPU.
- `training_params.ddp_find_unused_parameters`: set it to `true` only if the model has parameters that do not take part in the forward pass. For DeepESD this happens when `f_shape` is set but no forcings are given, which is why this recipe does not set `f_shape`.

### 3.2 Launch with SLURM

The repository provides `recipes/launch_ddp.sbatch`. Its essential lines are:

```bash
#SBATCH --job-name=d4d-ddp
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

RECIPE="$1"
export MASTER_PORT=$((20000 + (SLURM_JOB_ID % 10000)))
srun --kill-on-bad-exit=1 d4d-train "$RECIPE"
```

`srun` starts one task per GPU, and every task runs `d4d-train`. The port is derived from the job identifier so that concurrent jobs do not collide. Submit it from the project directory, with the allocation matching the `hardware` block:

```bash
sbatch --nodes=2 --ntasks-per-node=4 --gres=gpu:4 --cpus-per-task=8 \
    path/to/deep4downscaling/recipes/launch_ddp.sbatch deepesd_ddp/train.yaml
```

| `sbatch` option | Meaning | Must match |
| --- | --- | --- |
| `--nodes` | Number of nodes | `hardware.num_nodes` |
| `--ntasks-per-node` | Tasks per node, one per GPU | `hardware.gpus_per_node` |
| `--gres=gpu:N` | GPUs per node | `hardware.gpus_per_node` |
| `--cpus-per-task` | CPU cores per task | at least `dataloader.num_workers` |

Each task reads its rank from `SLURM_PROCID`, its GPU from `SLURM_LOCALID` and the number of processes from `SLURM_NTASKS`. If `MASTER_ADDR` is not set, it is taken from the first host of `SLURM_NODELIST` (expanded with `scontrol show hostnames`). If the number of processes started by the launcher differs from the `hardware` block, the launcher value is used and a warning is logged.

To launch without SLURM on a single node, use `torchrun`; the trainer then reads `RANK`, `LOCAL_RANK` and `WORLD_SIZE`:

```bash
torchrun --nproc_per_node=4 --no-python d4d-train deepesd_ddp/train.yaml
```

with `num_nodes: 1` and `gpus_per_node: 4` in the recipe.

**Expected output.** Only rank 0 writes to the log. The form of its first lines follows from the code; values are illustrative:

```text
2026-01-01 10:00:00 | INFO     | deep4downscaling.utils.distributed | DDP initialized: backend=nccl world_size=8 (num_nodes=2 x gpus_per_node=4) MASTER_ADDR=node001 MASTER_PORT=21234
2026-01-01 10:00:00 | INFO     | deep4downscaling.cli.train | d4d train: starting
2026-01-01 10:00:00 | INFO     | deep4downscaling.cli.train | Distributed training: rank=0/8 local_rank=0 device=cuda:0
...
2026-01-01 10:00:20 | INFO     | deep4downscaling.core.trainers.trainer | Dataloaders ready (DDP: world_size=8)
2026-01-01 10:00:21 | INFO     | deep4downscaling.core.trainers.trainer | Starting training for 1000 epochs on CUDA:0 (DDP, world_size=8)
2026-01-01 10:00:25 | INFO     | deep4downscaling.core.trainers.trainer | [10:00:25] Epoch 0000 | Step        114 | Time:  3.90s | LR: 8.00e-04 | Train Loss: 0.41234 | Val Loss: 0.35678 | model saved (best)
```

`Step` counts optimizer steps, which are fewer per epoch than in a single-GPU run because each step consumes the effective batch. The files under `deepesd_ddp/outputs/` are the same as in a single-GPU run: `models/DEEPESD_MSE_DDP_best.pt`, `tracker/` and `logs/train.log`.

### 3.3 Check a small configuration first

Before requesting several nodes, run on two GPUs of one node:

```yaml
hardware:
  num_nodes: 1
  gpus_per_node: 2
```

```bash
sbatch --nodes=1 --ntasks-per-node=2 --gres=gpu:2 \
    path/to/deep4downscaling/recipes/launch_ddp.sbatch deepesd_ddp/train.yaml
```

Check that the epoch line appears once per epoch, that the losses are comparable to a single-GPU run with the scaled learning rate, and that the best checkpoint downscales correctly (step 4).

### 3.4 Resume a run

Checkpoints hold the model without the DDP wrapper, so they have the same structure as single-GPU checkpoints. To resume, set `saving_params.resume_checkpoint` to a file in `outputs/models/` (for example a periodic checkpoint written with `save_every_n_epochs`). You can resume on a different number of GPUs, or on one GPU by removing the `hardware` block; remember to adapt the learning rate. Only the random states of rank 0 are stored in the checkpoint, so a resumed multi-GPU run continues correctly but is not bit-identical to an uninterrupted one.

## 4. Downscale

Downscaling runs on a single process. `deepesd_ddp/inference.yaml`:

```yaml
run_ID: deepesd_ddp
output_dir: .

input_data:
  paths:
    - ./datasets/predictors_1981-2000.zarr
  years: [1981]
  load_in_memory: true

ensemble_size: 1
model_file: DEEPESD_MSE_DDP_best.pt

saving_info:
  file: 1981.nc

inference_params:
  batch_size: 16
```

```bash
d4d-downscale deepesd_ddp/inference.yaml
```

**Expected output.** `deepesd_ddp/outputs/predictions/1981.nc`, with dimensions `member`, `time` and the two dimensions of the predictand grid. The keys are explained in [step 4 of the DeepESD tutorial](deepesd.md#4-downscale).

## 5. Plot the results

Use the `plot_run.py` script of the [DeepESD tutorial](deepesd.md#5-plot-the-results):

```bash
python plot_run.py deepesd_ddp deepesd_ddp/outputs/predictions/1981.nc \
    path/to/data/ALPS_domain/test/historical/target/pr_tasmax_CNRM-CM5_1981-2000.nc \
    tasmax deepesd_ddp
```

It writes `deepesd_ddp_tasmax_days.png`, `deepesd_ddp_tasmax_mean.png` and `deepesd_ddp_loss.png`. Compare the loss curve with that of the single-GPU run.

## Monitoring the training

The `tracker` block is read by rank 0 only; the other processes do not monitor. It writes `losses.csv` every epoch and, every `compute_diagnostics_every_n_epochs` epochs, the metric CSV files and an `epoch_XXXX/` folder with the loss curve, metric figures and maps, under `deepesd_ddp/outputs/tracker/`. The diagnostics downscale the validation period on rank 0, which pauses the other processes until it finishes; keep `compute_diagnostics_every_n_epochs` large on long runs. See the [DeepESD tutorial](deepesd.md#monitoring-the-training) for the configuration. MLflow is not supported.

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `hardware requested N workers ... but no launcher env vars are set` | `d4d-train` was started directly with a `hardware` block asking for more than one process | Launch with `srun` (or the `sbatch` script) or `torchrun`, or set both values to 1 |
| `DDP requires CUDA but torch.cuda.is_available() is False` | The job has no visible GPU, or PyTorch has no CUDA support | Request GPUs with `--gres` and install a CUDA build of PyTorch |
| `local_rank=X but only Y CUDA devices visible on this node` | `--gres=gpu:N` is smaller than `--ntasks-per-node` | Request as many GPUs per node as tasks per node |
| Warning `Launcher world_size=... differs from recipe hardware` | The allocation and the `hardware` block disagree | Make them match; the launcher value is used |
| The job hangs at start-up | The rendezvous port is blocked or already in use | Change the `MASTER_PORT` export in the `sbatch` script (`hardware.master_port` is ignored when `MASTER_PORT` is set) |
| Error about parameters that were not used in the loss | The model has parameters outside the forward pass | Remove them (for DeepESD, `f_shape` without forcings) or set `ddp_find_unused_parameters: true` |
| Loss diverges compared with one GPU | The effective batch grew and the learning rate is too high or too low | Tune `optimizer_params.lr`, starting from linear scaling |
| No `_best.pt` checkpoint | No validation data | Set a `validation_period` |

For dataset and recipe errors, see the troubleshooting section of the [DeepESD tutorial](deepesd.md#troubleshooting).

## Next steps

- [DeepESD](deepesd.md): the single-GPU tutorial and the Bernoulli-gamma variant.
- [DeepESD with anemoi-datasets](deepesd_anemoi.md) and [DeepESD explainability](deepesd_explainability.md).
- [CPMGEM](cpmgem.md) and [ResDiff](resdiff.md): larger diffusion models, where several GPUs shorten training most.
- Documentation: <https://deep4downscaling.readthedocs.io/en/latest/>.

## References

- Baño-Medina, J., et al. (2022). Downscaling multi-model climate projection ensembles with deep learning (DeepESD): contribution to CORDEX EUR-44. *Geoscientific Model Development*, 15, 6747-6758. <https://doi.org/10.5194/gmd-15-6747-2022>
- PyTorch DistributedDataParallel: <https://pytorch.org/docs/stable/notes/ddp.html>
- CORDEX-ML-Bench repository: <https://github.com/WCRP-CORDEX/ml-benchmark>
