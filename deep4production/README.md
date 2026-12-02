## Package Structure

This section gives an overview of the `deep4production` Python package, to help contributors find where code belongs and how the parts interact. Each subfolder has its own `README.md` with more detail.

### Overview

The package has five subpackages:

- **`cli/`**: command-line entry points.
- **`core/`**: the workflow: datasets, PyTorch datasets, trainers, downscalers and explainers.
- **`deep/`**: deep learning components: models, losses, preprocessing, postprocessors and schedulers.
- **`utils/`**: helper modules shared by the rest of the package.
- **`viz/`**: plotting functions.

The command-line tools in `cli/` read a YAML recipe and call the classes in `core/`. The classes in `core/` use the components in `deep/` and the helpers in `utils/`. The training tracker uses `viz/` to write figures.

______________________________________________________________________

### CLI (`cli/`)

Console scripts registered in `pyproject.toml`:

- `d4p-create`: build an AI-ready Zarr dataset from NetCDF files.
- `d4p-inspect`: print the metadata and statistics of a d4p or anemoi-datasets Zarr store.
- `d4p-train`: train a model in a run directory, optionally on several GPUs.
- `d4p-downscale`: apply a trained model to new inputs and write the predictions.
- `d4p-explain`: compute gradient-based input-attribution maps of a trained model.

______________________________________________________________________

### Core (`core/`)

- `datasets/`: conversion of NetCDF climate data into d4p Zarr stores (Zarr format 2).
- `pydatasets/`: PyTorch datasets that read the stores and serve training samples (base, ResDiff residuals, multi-source pooling).
- `trainers/`: the base training loop and model-specific trainers (DeepESD, GNN4CD, CPMGEM, ResDiff, deterministic SongUNet).
- `downscalers/`: inference with a trained model, with model-specific downscalers (GNN4CD, CPMGEM, ResDiff, deterministic SongUNet).
- `explainers/`: gradient-based input attribution (saliency) of trained deterministic models, used by `d4p-explain`.

Recipes select these classes by module and class name, so the names are part of the recipe interface.

______________________________________________________________________

### Deep learning (`deep/`)

- `models/`: neural network architectures by family (`cnn/`, `unet/`, `gnn/`, `diffusion/`) and the shared `blocks.py`.
- `loss/`: loss functions (regression, NLL, asymmetric, CRPS, classification, diffusion).
- `preprocessing/`: `InputNormalizer`, applied to tensors on the model's device.
- `postprocessors.py`: functions applied by the downscaler to the model output.
- `schedulers.py`: learning-rate schedules referenced from training recipes.
- `utils.py`: checkpoint functions, the EMA of model weights and other helpers.

______________________________________________________________________

### Utilities (`utils/`)

Helper modules for diagnostics, training metrics, the file-based tracker, xarray transformations, operators, imputers, dates, Zarr I/O and the store format, distributed training, run-directory paths and logging configuration.

______________________________________________________________________

### Visualization (`viz/`)

Plotting functions that return matplotlib figures: maps of target and prediction fields and power spectral density curves. They are used by the training tracker and the tutorials.
