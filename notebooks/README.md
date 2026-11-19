# deep4production tutorials

These tutorials apply `deep4production` to the Alps domain of the CORDEX-ML-Bench benchmark. Each one follows the same structure: data, dataset creation, inspection, training, downscaling, plotting, monitoring and troubleshooting, with complete recipes. Start with the DeepESD tutorial; the others reuse its datasets, project layout and plotting script.

| Tutorial | Model | What you learn | Hardware |
| --- | --- | --- | --- |
| [deepesd.md](deepesd.md) | DeepESD (MSE on `tasmax`; Bernoulli-gamma on `pr`) | The complete workflow: `d4p-create`, `d4p-inspect`, `d4p-train`, `d4p-downscale`, the tracker and plotting | CPU or one GPU |
| [deepesd_anemoi.md](deepesd_anemoi.md) | DeepESD | Building the Zarr stores with `anemoi-datasets` and reading them with `format: anemoi` | CPU or one GPU |
| [deepesd_multi_gpu.md](deepesd_multi_gpu.md) | DeepESD | Data-parallel training with the `hardware` block, SLURM and `torchrun` | SLURM cluster with two or more CUDA GPUs |
| [deepesd_explainability.md](deepesd_explainability.md) | DeepESD (MSE) | Gradient input attribution with `d4p-explain` | CPU or one GPU |
| [gnn4cd.md](gnn4cd.md) | GNN4CD | Graph construction, lagged predictors and the asymmetric loss | One GPU recommended |
| [cpmgem.md](cpmgem.md) | CPMGEM | Score-based (sub-VP SDE) diffusion, predictand transforms and ensemble sampling | One GPU |
| [resdiff.md](resdiff.md) | SongUNet regressor + ResDiff | Two-stage residual diffusion with EDM and the Heun sampler | One GPU |

## Common prerequisites

- **Installation.** Install `deep4production` as described in the [installation guide](https://deep4production.readthedocs.io/en/latest/getting-started/installation/). The package installs as `d4p`, is imported as `deep4production` and requires Python 3.12 or later. For GPU training, install the PyTorch build that matches your CUDA version. The plotting steps also use `matplotlib`, `pandas` and `xarray`.
- **Data.** Download the CORDEX-ML-Bench Alps domain (about 4 GB) as described in the [Data section of the DeepESD tutorial](deepesd.md#data).
- **Working directory.** Run every command from one project directory. The recipes use paths relative to it (`output_dir: .`), and each run writes its outputs to `<output_dir>/<run_ID>/outputs/` (`models/`, `aux_files/`, `predictions/`, `tracker/`, `xai/`, `logs/`).
- **Logging.** Set the log level with the `D4P_LOG_LEVEL` environment variable, for example `D4P_LOG_LEVEL=DEBUG`. The training log is also written to `outputs/logs/train.log`.
- **Monitoring.** Training is monitored with the file-based tracker configured in the `tracker` block of the training recipe. MLflow is not supported.

The figures in `images/` come from short runs on the same data. They illustrate the outputs of each step and do not represent the skill of fully trained models. Ready-to-copy recipes for every model are in the `recipes/` folder of the repository, and the full documentation is at <https://deep4production.readthedocs.io/en/latest/>.
