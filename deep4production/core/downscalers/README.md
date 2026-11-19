# Downscalers

This folder contains the inference classes that apply a trained model to predictor data and write the predictions to NetCDF (or return them as an `xarray.Dataset`).

## Contents

- `downscaler.py`: base class `Downscaler`. Loads the checkpoint and its metadata, reads the predictors (and optional forcings) from Zarr, normalizes them, runs deterministic models called as `model(x, f)` (or through `graph_predict`), postprocesses the output (deoperator, physical bounds, unit conversion) and writes it, optionally split into CORDEX-style files per variable and time chunk. For models trained with `NLLBerGammaLoss` or `NLLGaussianLoss`, it samples from the predicted distribution in normalized space and then applies the inverse predictand normalizer to the sample (the Bernoulli-Gamma `threshold` of the loss, if any, is also in normalized units). The model runs once per batch of dates; with `ensemble_size > 1` each member is an independent sample of the same distribution parameters: member 0 is drawn from NumPy's global random state and members 1 to M-1 from their own `numpy.random.Generator`, seeded once per downscaler from the global state (without drawing from it), so a run with a fixed `np.random.seed` is reproducible.
- `downscaler_song_unet_det.py`: model-specific downscaler for the deterministic SongUNet, with optional patched and padded inference.
- `downscaler_gnn4cd.py`: model-specific downscaler for GNN4CD graph models (PyTorch Geometric).
- `downscaler_cpmgem.py`: model-specific downscaler for CPMGEM, sampled with a reverse sub-VP SDE (Euler-Maruyama), one chain per ensemble member.
- `downscaler_resdiff.py`: model-specific downscaler for ResDiff / CorrDiff: deterministic regressor mean plus a residual sampled with the EDM Heun sampler.

The `d4p-downscale` command (`cli/downscale.py`) selects the class through the `d4p_downscaler` block of the inference recipe (`module` and `name`, plus optional `kwargs`); without it, the base `Downscaler` is used.
