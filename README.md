<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.svg" width="450">
    <source media="(prefers-color-scheme: light)" srcset="docs/logo-light.svg" width="450">
    <img alt="deep4downscaling logo" src="docs/logo-light.svg" width="450">
  </picture>
</p>

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Description

`deep4downscaling` is a command-line library for deep learning statistical downscaling in
production settings. Every step is driven by a YAML recipe: raw NetCDF files are turned into
AI-ready Zarr datasets, models (CNNs, U-Nets and diffusion models) are
trained on those datasets, the trained models downscale new inputs to NetCDF, and gradient
input attribution shows which predictors a model relies on. Training is monitored with a
built-in file-based tracker that writes loss curves, validation metrics and sample maps to
the run directory, so no tracking server is needed.

`deep4downscaling` is the production counterpart of
[deep4downscaling](https://github.com/SantanderMetGroup/deep4downscaling), which provides the
building blocks (data preprocessing, architectures, losses, evaluation) for developing
downscaling models in Python. `deep4downscaling` packages those ideas into a reproducible,
recipe-driven workflow that scales from a laptop to multi-GPU HPC jobs.

**Documentation:** [deep4downscaling.readthedocs.io](https://deep4downscaling.readthedocs.io/en/latest/) (or build locally with `mkdocs serve`)

## Installation

Install with pip inside any virtual environment (venv, conda, ...):

```bash
git clone https://github.com/SantanderMetGroup/deep4downscaling/
cd deep4downscaling
pip install --upgrade pip setuptools wheel
pip install .
```

The package installs and is imported as `deep4downscaling` (Python >= 3.12).

With conda, `environment.yml` creates an environment with Python, `cartopy` and `cftime`
from conda-forge; pip installs the rest:

```bash
conda env create -f environment.yml
conda activate d4d
pip install .
```

To reproduce the tested set of versions, install the pinned dependencies first:

```bash
pip install -r requirements.txt
pip install .
```

Optional extras: `.[docs]` adds the documentation tools and `.[anemoi]` adds
`anemoi-datasets`, needed only to build anemoi stores. For development, install in
editable mode:

```bash
pip install -e ".[docs]"
```

For GPU training, install the PyTorch build that matches your CUDA version (see
[pytorch.org](https://pytorch.org/get-started/locally/)).

## Quickstart

The library provides five console commands, each taking a YAML recipe (or a Zarr store for
`d4d-inspect`):

| Command | Purpose |
| --- | --- |
| `d4d-create` | Convert raw NetCDF files into an AI-ready Zarr dataset |
| `d4d-inspect` | Print the structure, variables and shapes of a Zarr dataset |
| `d4d-train` | Train a model; outputs go to `<output_dir>/<run_ID>/outputs/` |
| `d4d-downscale` | Downscale new inputs with a trained model and write NetCDF |
| `d4d-explain` | Compute gradient input-attribution maps for a trained model |

```bash
d4d-create recipes/create_datasets/template.yaml   # NetCDF -> Zarr
d4d-inspect path/to/your/x.zarr                    # check variables and shapes
d4d-train train.yaml                               # train, monitored by the tracker
d4d-downscale inference.yaml                       # predictions in outputs/predictions/
d4d-explain explain.yaml                           # attribution maps in outputs/xai/
```

Ready-to-copy recipes for every model are in [`recipes/`](recipes/). Set the log level with
the `D4D_LOG_LEVEL` environment variable (for example `D4D_LOG_LEVEL=DEBUG`).

## Documentation

| Resource | Description |
| --- | --- |
| [Documentation site](https://deep4downscaling.readthedocs.io/en/latest/) | User guide, recipe reference, API reference |
| [`recipes/`](recipes/) | YAML recipes for dataset creation, training, inference and attribution |
| [`notebooks/`](notebooks/) | End-to-end tutorials on the CORDEX-BENCH Alps case study |
| [Contributing](https://deep4downscaling.readthedocs.io/en/latest/) | Branching model and pull request guidelines |

Build the docs locally:

```bash
pip install -e ".[docs]"
mkdocs serve
```

## Contributing

Pull requests target the `devel` branch. Create one `feature/<name>` branch per change from
`devel`; external contributors work from a fork and open the pull request against
`SantanderMetGroup/deep4downscaling`, base branch `devel`. Do not commit data, checkpoints or
run outputs.

| Branch | Purpose |
| --- | --- |
| `main` | Stable, release-ready code |
| `devel` | Active development and integration |
| `feature/<name>` | One branch per change, created from `devel` |

Questions and bug reports go to the
[GitHub issues](https://github.com/SantanderMetGroup/deep4downscaling/issues).

## License

MIT
