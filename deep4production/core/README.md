# Core

This folder contains the core workflow of deep4production: building the data
stores, serving training samples, training models, applying them and explaining
their predictions.

## Organization

- `datasets/`: conversion of NetCDF climate data into d4p Zarr v2 stores
  (`dataset`).
- `pydatasets/`: PyTorch datasets that read the stores and serve training
  samples (`pydataset`, the residual dataset of ResDiff and the multi-source
  pooling).
- `trainers/`: training loops. `trainer.py` holds the base `trainer`; the other
  modules hold model-specific trainers  for DeepESD, GNN4CD,
  CPMGEM, ResDiff and the deterministic SongUNet.
- `downscalers/`: inference. `downscaler.py` holds the base `downscaler`, which
  loads a trained model, preprocesses the inputs and writes the predictions; the
  other modules hold model-specific downscalers  for GNN4CD,
  CPMGEM, ResDiff and the deterministic SongUNet.
- `explainers/`: gradient-based input attribution (saliency) of trained
  downscalers (`Explainer`, and a variant for the deterministic SongUNet).

Recipes refer to the model-specific classes by module and class name, so these
names are part of the recipe interface.
