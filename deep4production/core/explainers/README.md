# Explainers

This folder contains the gradient-based input-attribution (XAI) explainers used by
the `d4p-explain` command to show which predictor channels a trained downscaler
relies on.

## Contents

- `explainer.py`: `Explainer`, a subclass of the base `downscaler` that
  differentiates a target variable, reduced over a predictand box or gridpoint,
  with respect to the predictor input. It writes per-date saliency maps (or their
  temporal mean and standard deviation) as NetCDF to `<run>/outputs/xai/`. It
  handles models with the forward `model(x, f)`, such as DeepESD.
- `explainer_song_unet_det.py`: `ExplainerSongUNetDet`, which overrides the
  forward for the deterministic SongUNet (`model(x=0, t=0, cond_low=x)`).

Explainers are selected in the recipe with
`d4p_explainer: {name: <class>, module: <module path>}` (see
`recipes/DEEPESD_MSE/explain.yaml` and `recipes/SONG_UNET_DET_ASYM/explain.yaml`).
Only deterministic (e.g. MSE) checkpoints are supported, since the gradient is
taken on the model's direct output channels.
