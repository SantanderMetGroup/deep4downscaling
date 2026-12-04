# deep4downscaling

`deep4downscaling` is a Python library and command-line framework for **deep learning statistical downscaling in production**. It turns raw climate NetCDF files into AI-ready Zarr stores, trains deep learning models on them and applies the trained models to new data. Every step is driven by a YAML recipe, so a run is reproducible from its recipes alone.

## What it provides

- **AI-ready datasets**: conversion of NetCDF files into chunked Zarr stores with statistics and NaN bookkeeping; anemoi-datasets stores are also readable
- **Deep learning models**: CNNs (DeepESD, NoisyDeepESD), vision transformers (DownViT), U-Nets (U-Net, SongUNet), conditional GANs and diffusion models (EDM, CPMGEM, ResDiff)
- **Losses**: regression, negative log-likelihood, asymmetric, CRPS, classification and diffusion losses
- **Training**: early stopping, mixed precision, EMA, checkpointing and resuming, multi-GPU and multi-node training (DDP)
- **Inference**: batched downscaling to NetCDF, optional CORDEX-style output files and formatting
- **Monitoring**: a file-based training tracker (loss curves, diagnostics and maps), no external server
- **Explainability (XAI)**: gradient-based input attribution of trained models, aggregated saliency maps and saliency dispersion maps

## The five commands

```mermaid
flowchart LR
    nc[NetCDF files] --> create[d4d-create]
    create --> zarr[Zarr stores]
    zarr --> inspect[d4d-inspect]
    zarr --> train[d4d-train]
    train --> ckpt[Checkpoint]
    ckpt --> downscale[d4d-downscale]
    ckpt --> explain[d4d-explain]
    downscale --> pred[Predictions NetCDF]
    explain --> xai[Attribution maps NetCDF]
```

| Command | Input | Output |
| --- | --- | --- |
| `d4d-create recipe.yaml` | NetCDF files | Zarr store at `output_path` |
| `d4d-inspect store.zarr` | Zarr store (d4d or anemoi) | Report of metadata and statistics |
| `d4d-train train.yaml` | Zarr stores | Checkpoints in `<output_dir>/<run_ID>/outputs/models/` |
| `d4d-downscale inference.yaml` | Checkpoint and Zarr stores | NetCDF in `<output_dir>/<run_ID>/outputs/predictions/` |
| `d4d-explain explain.yaml` | Checkpoint and Zarr stores | NetCDF in `<output_dir>/<run_ID>/outputs/xai/` |

Ready-to-copy recipes for every model are in the [`recipes/`](https://github.com/SantanderMetGroup/deep4downscaling/tree/devel/recipes) folder of the repository.

## Documentation map

This site follows the [Diátaxis](https://diataxis.fr/) framework:

| Section | Purpose |
| --- | --- |
| [Getting started](getting-started/installation.md) | Install the library and run a minimal example |
| [User guide](user-guide/workflow.md) | Understand concepts, recipes and design choices |
| [Tutorials](tutorials/index.md) | End-to-end Jupyter notebook workflows |
| [How-to guides](how-to/index.md) | Solve specific tasks quickly |
| [API reference](api/index.md) | Look up modules, classes and functions |
| [Migration guide](migration.md) | Update recipes and code to the current names |

## Quick install

```bash
git clone https://github.com/SantanderMetGroup/deep4downscaling.git
cd deep4downscaling
pip install --upgrade pip setuptools wheel
pip install .
```

For development:

```bash
pip install -e ".[docs]"
```

See [Installation](getting-started/installation.md) for conda, the tested versions, optional extras and GPU setups.

## License

MIT, see the [LICENSE](https://github.com/SantanderMetGroup/deep4downscaling/blob/devel/LICENSE) file in the repository.
