# PyTorch datasets

This folder contains the PyTorch datasets that serve training samples from d4d
Zarr stores. The trainer selects one with the `d4d_pydataset` block of the
recipe (`module` and `name`); the default is `pydataset.pydataset`.

## Contents

- `pydataset.py`: `pydataset`, the base dataset. It reads predictors, predictands
  and forcings, aligns them in time (with optional lagged predictors), applies
  the per-channel operators and returns `(x, y, f)` samples.
- `pydataset_resdiff.py`: `ResDiffPyDataset`, the dataset of residual diffusion
  models (ResDiff / CorrDiff). It caches the residuals of a frozen regressor in a
  Zarr store and returns `(residual, c_low, c_high)` samples.
  `pool_residual_norm` pools the residual statistics of several sources.
- `pydataset_multi.py`: `MultiSourceDataset`, which pools one dataset per
  simulation (`data.sources` in the recipe), each normalized with its own
  statistics, and `merge_source_block`, which merges the shared and per-source
  recipe blocks.
