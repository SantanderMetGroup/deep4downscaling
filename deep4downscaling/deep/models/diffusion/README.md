# Diffusion models

Wrappers and utilities that turn a U-Net backbone into an EDM denoising model and
run it patch by patch on large domains (CorrDiff / ResDiff style).

## Contents

- `edm_precond.py`: `EDMPrecond`, the EDM preconditioner (Karras et al. 2022) that
  wraps a backbone such as `SongUNet`, and `build_edm_model`, the factory used by
  recipes to build the backbone and the wrapper from one model entry.
- `patching.py`: patch-based diffusion utilities: `GridPatching2D` (full-cover
  grid with fuse, for inference), `RandomPatching2D` (random patches, for
  training), `build_spatial_pe` (spatial positional embedding shared with
  `SongUNet`), the conditioning assembly `assemble_cond_patches`, the builders
  `build_train_patcher` / `build_grid_patcher`, the validators and
  `run_regressor_patched`.

The public names are exported through `deep4downscaling.deep.models.diffusion`.
Recipes reference the factory by its module path, e.g.
`module: deep4downscaling.deep.models.diffusion.edm_precond`,
`name: build_edm_model` (see `recipes/RESDIFF/train.yaml`).
