# Installation

## Requirements

- Python 3.12 or later (the smoke test runs on Python 3.13)
- A working PyTorch installation (CPU or CUDA)

The library depends on common scientific Python packages: `torch`, `numpy`, `xarray`, `pandas`, `zarr` (zarr-python 2 only; zarr-python 3 is not supported), `numcodecs`, `netcdf4`, `cftime`, `scipy`, `matplotlib`, `cartopy` and `pyyaml`. The version ranges are in `pyproject.toml` and in [Tested versions](#tested-versions).

| Name | Value |
| --- | --- |
| Distribution name (pip) | `deep4downscaling` |
| Import name | `deep4downscaling` |
| Console commands | `d4d-create`, `d4d-inspect`, `d4d-train`, `d4d-downscale`, `d4d-explain` |

## Install from source with pip

Use a virtual environment (venv, conda or similar).

```bash
git clone https://github.com/SantanderMetGroup/deep4downscaling.git
cd deep4downscaling
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install .
```

`pip install .` uses the version ranges in `pyproject.toml`.

## Install with conda

The repository includes a minimal `environment.yml`. It creates an environment named `d4d` with Python, `pip`, `cartopy` and `cftime` from conda-forge. These two packages have compiled dependencies that can fail to build with pip on HPC systems. pip then installs the library and the rest of its dependencies:

```bash
git clone https://github.com/SantanderMetGroup/deep4downscaling.git
cd deep4downscaling
conda env create -f environment.yml
conda activate d4d
pip install .
```

## Tested versions

`pip install .` only accepts versions inside the ranges of `pyproject.toml`. Each range starts at the oldest version verified by the smoke test and stops before the next release line that has not been tested.

| Package | Oldest tested | Newest tested | Range in `pyproject.toml` |
| --- | --- | --- | --- |
| `torch` | 2.7.1 | 2.15.0 | `>=2.7.1,<3` |
| `numpy` | 2.1.2 | 2.5.5 | `>=2.1.2,<3` |
| `xarray` | 2025.6.1 | 2026.9.0 | `>=2025.6.1,<2027` |
| `pandas` | 2.3.0 | 2.3.3 | `>=2.3.0,<3` |
| `zarr` | 2.18.7 | 2.18.7 | `>=2.18.7,<3` |
| `numcodecs` | 0.15.2 | 0.15.2 | `>=0.15.2,<0.16` |
| `netcdf4` | 1.7.2 | 1.7.5.1 | `>=1.7.2,<2` |
| `cftime` | 1.6.4 | 1.6.6.1 | `>=1.6.4,<2` |
| `scipy` | 1.16.0 | 1.18.1 | `>=1.16.0,<2` |
| `matplotlib` | 3.10.3 | 3.11.2 | `>=3.10.3,<4` |
| `cartopy` | 0.24.0 | 0.26.0 | `>=0.24.0,<0.27` |
| `pyyaml` | 6.0.2 | 6.0.4 | `>=6.0.2,<7` |

Both sets were tested on Python 3.13. The oldest set passed the full smoke test on CPU and GPU. The newest set passed the dataset checks, the training checks and DeepESD on real data on CPU, with results identical to the oldest set. Versions between the two are expected to work but were not tested one by one.

`requirements.txt` pins the direct dependencies to the oldest tested set. To reproduce that environment, install them before the library:

```bash
pip install -r requirements.txt
pip install .
```

### Editable install (development)

```bash
pip install -e .
```

### With documentation tools

To build the documentation site locally:

```bash
pip install -e ".[docs]"
mkdocs serve
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

### With anemoi-datasets

`deep4downscaling` reads anemoi-datasets stores with `zarr` and does not need `anemoi-datasets` for that. The package is only needed to build anemoi stores with `anemoi-datasets create`, as in the anemoi tutorial:

```bash
pip install ".[anemoi]"
```

## GPU support

`pip install .` installs the PyTorch build that pip resolves by default, which may be CPU-only. To train on GPUs, install a CUDA-enabled PyTorch that matches your driver, following the selector at [pytorch.org](https://pytorch.org/get-started/locally/). For example, for CUDA 11.8:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

## Verify the installation

```python
import deep4downscaling
print(deep4downscaling.__version__)
```

```bash
d4d-inspect --help
```

## Input data

Climate datasets are **not** bundled with the repository. See [Data conventions](data-conventions.md) for the format expected by `d4d-create`.

## Branches

| Branch | Purpose |
| --- | --- |
| `main` | Stable, release-ready code |
| `devel` | Active development and integration |

Contributions should target `devel`. See [Contributing](../contributing.md) for the full workflow.
