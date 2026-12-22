# Inference

```bash
d4d-downscale inference.yaml
```

`d4d-downscale` builds the downscaler class named in `d4d_downscaler` (by default
`deep4downscaling.core.downscalers.downscaler.Downscaler`) and calls its `downscale` method.
The downscaler loads a checkpoint of the run, reads the predictors, applies the operators
and normalizers stored in the checkpoint, runs the model in batches of dates, maps the
output back to physical units and writes NetCDF files to `id_dir/outputs/predictions/`.

Ready-to-copy recipes are in `recipes/<MODEL>/inference.yaml`, one per model: it is written
for the first training recipe of the folder, and `run_ID` and `model_file` select another.

## Complete example

```yaml
run_ID: DEEPESD_MSE                 # same run directory as training
output_dir: path/to/your/project

input_data:
  paths:
  - path/to/x_1961-1980.zarr        # same variables (and order) as in training
  years: [1980]
  load_in_memory: true

ensemble_size: 1
model_file: DEEPESD_MSE_best.pt     # file in id_dir/outputs/models/

saving_info:
  file: DeepESD_1980.nc             # file in id_dir/outputs/predictions/
  template: path/to/template.nc     # optional

physical_bounds:                    # optional
  tasmax: [null, 60]

inference_params:                   # optional
  batch_size: 16
```

## Recipe keys

| Key | Required | Default | Meaning |
| --- | --- | --- | --- |
| `run_ID`, `output_dir` | yes | | Run directory, the same as in training |
| `input_data` | yes | | Predictors to downscale, see below |
| `ensemble_size` | yes | | Number of members. Deterministic models predict once and the field is repeated in every member. Models trained with `NLLBerGammaLoss` or `NLLGaussianLoss` draw one independent sample per member, see [Stochastic losses](#stochastic-losses). Models with a random forward pass (`NoisyDeepESD`, `DownViT` with noise) run one forward pass per member |
| `model_file` | yes | | Checkpoint file name in `id_dir/outputs/models/` |
| `saving_info` | yes | | Output files, see [Output](#output) |
| `forcing_data` | no | none | Forcings, needed when the model was trained with `data.forcings` |
| `physical_bounds` | no | none | Per-variable clamp in physical units |
| `normalizer_x`, `normalizer_y`, `normalizer_f` | no | checkpoint values | Replace the stored normalizers |
| `d4d_downscaler` | no | base `Downscaler` | Downscaler class (`module`, `name`, `kwargs`) |
| `inference_params` | no | `{}` | Keyword arguments of `downscale()` |

A recipe with a non-empty `graph` key (graph models were removed) or `unit_conversion` key
(units are not converted) is rejected with `ValueError`. An empty `graph:` or `unit_conversion:` line is accepted.

### `input_data` and `forcing_data`

| Key | Default | Meaning |
| --- | --- | --- |
| `paths` | required | Zarr stores, concatenated along time |
| `years` | required | Years to downscale; every date of these years found in the stores is predicted |
| `load_in_memory` | `true` | Load the needed dates into memory (also decides for the forcings) |
| `format` | `auto` | Store reader: `d4d`, `anemoi` or `auto` |
| `zarr_cache_mb` | none | LRU cache around each store |

`forcing_data` takes `paths`, `years`, `format` and `zarr_cache_mb`. The forcings of each
date are looked up in the forcing stores. The variables of
predictors and forcings are taken from the checkpoint, not from the recipe. The output time
axis uses the predictors' own timestamps (a store that stamps daily means at 12:00 is
written at 12:00).

### `inference_params`

| Key | Default | Meaning |
| --- | --- | --- |
| `batch_size` | `1` | Dates per forward pass (for diffusion models, sampling chains run in parallel) |
| `amp_dtype` | none | Autocast dtype on CUDA: `bfloat16`/`bf16`, `float16`/`fp16`/`half`, `float32` or none |
| `compile` | `false` | Wrap the model in `torch.compile(dynamic=True, mode="reduce-overhead")` |

!!! warning "Compiling ResDiff for inference"
    On some systems, inference of a ResDiff model with `compile: true` stops while the model
    is being compiled, with an error such as
    `InductorError: ImportError: ... version 'GLIBCXX_3.4.32' not found` (or `GLIBC_2.38`).
    The C++ kernels that `torch.compile` builds cannot be loaded there. If this happens, set
    `compile: false` in `inference_params`: inference is slower, and the predictions are the
    same up to floating-point rounding.

## Output

### Single file

```yaml
saving_info:
  file: DeepESD_1980.nc
  template: path/to/template.nc
  formatting:
    name: cordex_ml
    kwargs:
      attributes_dict:
        project_id: CORDEX
        activity_id: ML-Benchmark
```

| Key | Meaning |
| --- | --- |
| `file` | Output file: a relative path goes under `id_dir/outputs/predictions/`, an absolute path is used as it is |
| `template` | Optional NetCDF whose dimensions, coordinates and NaN mask are used for the output |
| `formatting` | Optional function of `deep4downscaling.utils.formatting` (`name`) and its `kwargs`; give `kwargs` whenever `formatting` is set |

One data variable is written per predictand, with dimensions `member`, `time` and the grid
of the predictand:

| Predictand | `template` | Spatial dimensions | Written as NaN |
| --- | --- | --- | --- |
| Any | given | Those of the template, with its coordinates | Gridpoints where the template variable has a NaN |
| Latitude-longitude grid | none | `lat`, `lon` | Gridpoints without target data in training |
| Other regular grids (rotated, projected) | none | `y`, `x`, with 2D `lat` and `lon` coordinates | Gridpoints without target data in training |
| Stations | none | `point`, with `lat` and `lon` coordinates | Stations without target data in training |

Without a template, the grid is rebuilt from the coordinates stored in the checkpoint. The
original names of the dimensions and the projection coordinates are not stored, so give a
template to keep them. The gridpoints without target data are those that are NaN at every
time step of the predictand stores. Checkpoints written before version 2 do not list them
and keep the coordinates in single precision: with those, give a template to mask the output
and to get the exact coordinates.

A multi-variable template gives each predictand the mask of the variable with the same name.

`cordex_ml` replaces the global attributes with those of `attributes_dict` (the CORDEX
ML-Benchmark attributes: `project_id`, `activity_id`, `source_type`, `esd_method_id`, ...;
see the [utilities API](../api/utils.md)).

### CORDEX-style split files

```yaml
saving_info:
  prefix: DeepESD
  split:
    by_variable: true      # default true: one file per predictand
    years_per_file: 5      # default 5
  template: path/to/template.nc
```

The presence of `split` enables it (an empty `split:` uses the defaults); `prefix` is then
required and `file` is ignored. Files are named
`<var>_<prefix>_day_<YYYYMMDD>-<YYYYMMDD>.nc` (or `<prefix>_day_...nc` with
`by_variable: false`) and stored as compressed float32. Chunks follow the CORDEX calendar:
they start in a year ending in 1 or 6, so incomplete chunks only appear at the ends of the
requested period. Each chunk is written and freed before the next one is predicted, so
memory holds one chunk at a time. Reassemble with
`xr.open_mfdataset("pr_DeepESD_day_*.nc", combine="by_coords")`.

### Output paths

- `file` and `prefix` may include folders. A relative path goes under
  `id_dir/outputs/predictions/`; an absolute path is used as it is.
- With a folder in `prefix`, the files go to that folder and the last part of `prefix` is
  the file stem: `prefix: 2041-2070/DeepESD` writes
  `id_dir/outputs/predictions/2041-2070/pr_DeepESD_day_...nc`.
- A `prefix` that ends in a folder separator (e.g. `DeepESD/`) raises `ValueError`.
- Missing folders are created.

## Post-processing

Each batch goes through these steps, in order:

1. **Denormalization** with the predictand normalizer (on the device).
2. **Distribution sampling**, chosen from the loss stored in the checkpoint (see below).
   For the stochastic losses the order of steps 1 and 2 is reversed: the model output holds
   distribution parameters, so the sample is drawn in normalized space and then
   denormalized.
3. **Inverse operator** (for example `x ** 2` for `sqrt`).
4. **Physical bounds**: `physical_bounds: {hurs: [0, 100], pr: [0, null]}` clamps each
   variable; `null` leaves one side open. Variables that are not predictands are skipped
   with a warning. A summary of the clamped cells is logged per variable.

The predictions are in the units of the predictand store the model was trained on: units are
never converted (see [Units](../getting-started/data-conventions.md#units)).

### Stochastic losses

| Training loss | Post-processing (`deep4downscaling.deep.postprocessors`) |
| --- | --- |
| `NLLBerGammaLoss` | `from_bergamma_to_pred`: input `(B, 1, 3, GP)` (`p`, `log_shape`, `log_scale` on axis 2). Samples occurrence from Bernoulli(`p`) and amount from Gamma(`exp(log_shape)`, `exp(log_scale)`), adds `threshold` (from the loss kwargs, optional: without it the amount is not shifted) to the amount. With a predictand normalizer the threshold is in normalized units and is added in normalized space, as in training; the downscaler logs one INFO line in that case. Returns `(B, 1, ...)` |
| `NLLGaussianLoss` | `from_gaussian_to_pred`: input `(B, V, 2, GP)` (mean and log-variance on axis 2). Samples Normal(`mean`, `exp(log_var) ** 0.5`). Returns `(B, V, GP)` |
| any other | `standard`: the output unchanged |

For both stochastic losses, the sample is drawn in normalized space and the inverse
predictand normalizer is applied to it. Any `inference_params.batch_size` works.

The base `Downscaler` runs these models once per date and, with `ensemble_size > 1`, draws
one independent sample per member from the same distribution parameters. Member 0 is drawn
from NumPy's global random state. Members 1 to M-1 use their own generators, seeded from the
global state without drawing from it, so a run whose global state is seeded beforehand
(`np.random.seed`) is reproducible. `CPMGEMDownscaler` and `ResDiffDownscaler` also produce
distinct members.

### Normalizer overrides

`normalizer_x`, `normalizer_y` and `normalizer_f` have the same form as the `normalizer`
blocks of the training recipe and replace the normalizers stored in the checkpoint:

```yaml
normalizer_x:
  path_reference: path/to/gcmB_x_hist.zarr
  default: mean_std
```

They are needed for models trained on several [`sources`](training.md#multi-source-training),
whose checkpoint stores the statistics of the first source. An override for a block the run
does not have (for example forcings) is ignored with a warning.

The stored normalizers keep the `fill_nan` of training (see
[Missing values in the inputs](training.md#missing-values-in-the-inputs)), so
`d4d-downscale` and `d4d-explain` fill the NaNs of the predictors and forcings in the same
place: after the operators and the normalization. An override replaces the whole block,
`fill_nan` included: repeat `fill_nan` in `normalizer_x` (or `normalizer_f`) to keep it.

## Model-specific downscalers

| Class | Module | `kwargs` |
| --- | --- | --- |
| `Downscaler` | `deep4downscaling.core.downscalers.downscaler` | none. Calls `model(x, f)` |
| `SongUNetDetDownscaler` | `deep4downscaling.core.downscalers.downscaler_song_unet_det` | none. Calls `model(x=0, t=0, cond_low=x, cond_high=f)`; patching and padding are read from the checkpoint |
| `CPMGEMDownscaler` | `deep4downscaling.core.downscalers.downscaler_cpmgem` | `sampling_params` |
| `ResDiffDownscaler` | `deep4downscaling.core.downscalers.downscaler_resdiff` | `sampling_params`, `path_regressor` |

### CPMGEM sampling

Reverse sub-VP SDE (Euler-Maruyama), one chain per member and date.

```yaml
d4d_downscaler:
  name: CPMGEMDownscaler
  module: deep4downscaling.core.downscalers.downscaler_cpmgem
  kwargs:
    sampling_params:
      num_steps: 1000
      denoise: true
```

| Key | Default | Meaning |
| --- | --- | --- |
| `num_steps` | `500` | Reverse SDE steps |
| `denoise` | `true` | Noise-free final step |
| `beta_min`, `beta_max` | checkpoint values (else 0.1 and 20.0) | Sub-VP SDE schedule |
| `t_min` | `1e-3` | Last time of the reverse integration (independent of the training `t_min`) |

### ResDiff sampling

The regressor gives the mean; the residual is sampled with the EDM Heun sampler on the
EDM-preconditioned SongUNet, one chain per member and date; the prediction is mean plus
residual.

```yaml
d4d_downscaler:
  name: ResDiffDownscaler
  module: deep4downscaling.core.downscalers.downscaler_resdiff
  kwargs:
    # path_regressor: path/to/regressor_best.pt   # default: path stored at training time
    sampling_params:
      num_steps: 18
      rho: 7.0
      S_churn: 0.0
```

| Key | Default | Meaning |
| --- | --- | --- |
| `num_steps` | `18` | Heun steps |
| `sigma_min`, `sigma_max` | checkpoint values (else 0.002 and 80.0) | Noise range |
| `rho` | `7.0` | Curvature of the noise schedule |
| `S_churn`, `S_min`, `S_max`, `S_noise` | `0.0`, `0.0`, `inf`, `1.0` | Stochastic churn (Karras et al. 2022, Algorithm 2); `S_churn: 0` is the deterministic Heun sampler |

The residual standardization, patching and padding used in training are read from the
checkpoint.

## Related

- [Downscalers API](../api/core/downscalers.md)
- [Models](models.md)
- [Workflow](workflow.md)
