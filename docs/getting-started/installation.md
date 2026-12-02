# Installation

## Requirements

- Python 3.12 or later
- A working PyTorch installation (CPU or CUDA)

The library depends on common scientific Python packages: `torch`, `torch-geometric`, `numpy`, `xarray`, `pandas`, `zarr` (zarr-python 2, `<=2.18.7`; zarr-python 3 is not supported), `numcodecs` (`<0.16`), `netcdf4`, `cftime`, `scipy`, `scikit-learn`, `matplotlib`, `cartopy` and `pyyaml`. See `pyproject.toml` for the version ranges.

| Name | Value |
| --- | --- |
| Distribution name (pip) | `d4p` |
| Import name | `deep4production` |
| Console commands | `d4p-create`, `d4p-inspect`, `d4p-train`, `d4p-downscale`, `d4p-explain` |

## Install from source with pip

Use a virtual environment (venv, conda or similar).

```bash
git clone https://github.com/SantanderMetGroup/deep4production.git
cd deep4production
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install .
```

`pip install .` uses the version ranges in `pyproject.toml`.

## Install with conda

The repository includes a minimal `environment.yml`. It creates an environment named `d4p` with Python, `pip`, `cartopy` and `cftime` from conda-forge. These two packages have compiled dependencies that can fail to build with pip on HPC systems. pip then installs the library and the rest of its dependencies:

```bash
git clone https://github.com/SantanderMetGroup/deep4production.git
cd deep4production
conda env create -f environment.yml
conda activate d4p
pip install .
```

## Tested versions

`requirements.txt` pins the direct dependencies to the versions verified by the smoke test, among them `zarr==2.18.7` and `numcodecs==0.15.2`. To reproduce that environment, install them before the library:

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

`deep4production` reads anemoi-datasets stores with `zarr` and does not need `anemoi-datasets` for that. The package is only needed to build anemoi stores with `anemoi-datasets create`, as in the anemoi tutorial:

```bash
pip install ".[anemoi]"
```

## GPU support

`pip install .` installs the PyTorch build that pip resolves by default, which may be CPU-only. To train on GPUs, install a CUDA-enabled PyTorch that matches your driver, following the selector at [pytorch.org](https://pytorch.org/get-started/locally/). For example, for CUDA 11.8:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

`torch-geometric` (used by GNN4CD) must be compatible with the installed PyTorch version.

## Verify the installation

```python
import deep4production
print(deep4production.__version__)
```

```bash
d4p-inspect --help
```

## Input data

Climate datasets are **not** bundled with the repository. See [Data conventions](data-conventions.md) for the format expected by `d4p-create`.

## Branches

| Branch | Purpose |
| --- | --- |
| `main` | Stable, release-ready code |
| `devel` | Active development and integration |

Contributions should target `devel`. See [Contributing](../contributing.md) for the full workflow.
