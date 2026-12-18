# Visualization

This folder contains the plotting functions of `deep4downscaling`. They return matplotlib figures and are used by the training tracker and in the tutorials.

## Contents

- `spatial.py`: `plot_date_from_1D_spatial_field`, maps of fields defined on gridpoints (target, prediction and, optionally, their difference) for one date; `plot_date_multivar_from_1D_spatial_field`, the same for several variables in one figure (one row per variable).
- `xyplots.py`: `plot_psd`, `plot_psd_spatial` and `plot_psd_temporal`, power spectral density curves of a target and a prediction.

The public functions are exported through `deep4downscaling.viz`, which imports them from their submodules on first use, so `import deep4downscaling` does not load matplotlib or cartopy. In recipes they are referenced by module and name, e.g. `module: deep4downscaling.viz.xyplots`, `name: plot_psd_spatial`.
