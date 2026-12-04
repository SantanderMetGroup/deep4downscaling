# DeepESD explainability with d4d-explain

This tutorial computes gradient-based input attributions (saliency maps) for the DeepESD model trained in the [DeepESD tutorial](deepesd.md) on the CORDEX-ML-Bench Alps domain. `d4d-explain` differentiates a scalar summary of one predictand, averaged over a region of the high-resolution grid, with respect to every predictor channel and gridpoint, and shows which predictors the model relies on. Typical uses are comparing univariate and multivariate emulators, or perfect (upscaled RCM) and imperfect (GCM) predictors.

## What you will learn

- What `d4d-explain` computes and which models it supports.
- How to write an explanation recipe: target variable, target region, input and target spaces.
- How to run the attribution and read the output dataset.
- How to rank predictor channels and map the attribution on the predictor grid.
- How to compare attributions obtained with different predictors.

## Requirements

- **Installation.** `deep4downscaling` installed as described in the [installation guide](https://deep4downscaling.readthedocs.io/en/latest/getting-started/installation/), plus `matplotlib` for the analysis.
- **Data.** The CORDEX-ML-Bench Alps domain and the Zarr stores of the [DeepESD tutorial](deepesd.md#1-create-the-datasets).
- **A trained deterministic model.** The `deepesd_mse` run of the DeepESD tutorial (`deepesd_mse/outputs/models/DeepESD_Mse_best.pt`).
- **Hardware.** A GPU or a CPU. One backward pass per batch of dates is needed, so the cost is similar to downscaling.

## Data

The data and periods are those of the [DeepESD tutorial](deepesd.md#data). The attribution is computed for the test year 1981 with the predictors in `datasets/predictors_1981-2000.zarr`. The 15 predictor channels are, in store order:

```text
u_850 u_700 u_500  v_850 v_700 v_500  t_850 t_700 t_500  q_850 q_700 q_500  z_850 z_700 z_500
```

### What d4d-explain computes

For a predictand `target_var`, the explainer builds a scalar `S` by reducing that variable over a region of the predictand grid (`reduction: mean` or `sum`) and computes the gradient of `S` with respect to the predictor input. It writes:

- `saliency` (time, var_x, y_x, x_x): signed `dS / d(predictor)`, one map per date and predictor channel.
- `channel_importance` (time, var_x): the mean of `|saliency|` over the predictor grid.
- With `percent: true`, `saliency_percent` (time, var_x, y_x, x_x) and `channel_contribution_percent` (time, var_x): for each date, `|saliency|` normalized to sum to 100 % over all channels and gridpoints. This removes day-to-day changes in magnitude and makes dates comparable.

Two options set the spaces of the gradient:

- `input_space`: `normalized` (gradient with respect to the normalized predictors, so channels are comparable) or `raw` (physical predictor units).
- `target_space`: `physical` (the predictand is denormalized, so `S` is in physical units and comparable across models) or `model` (the raw network output).

Attribution differentiates the output channels of the model, which are the predictands only for deterministic models. Checkpoints trained with `NLLBerGammaLoss` or `NLLGaussianLoss` output distribution parameters, and the explainer refuses them; this tutorial therefore uses the MSE model. Models with lagged predictors are not supported.

## 1. Create the datasets

Use the stores of [step 1 of the DeepESD tutorial](deepesd.md#1-create-the-datasets). The explanation needs only the predictor store of the period to explain, here `datasets/predictors_1981-2000.zarr`.

**Expected output.** The stores in `datasets/`.

## 2. Inspect the datasets

```bash
d4d-inspect datasets/predictors_1981-2000.zarr
```

**Expected output.** The report of [step 2 of the DeepESD tutorial](deepesd.md#2-inspect-the-datasets). The variables and their order must match the predictors used in training.

## 3. Train

Train `deepesd_mse` as in [step 3 of the DeepESD tutorial](deepesd.md#3-train):

```bash
d4d-train deepesd_mse/train.yaml
```

**Expected output.** `deepesd_mse/outputs/models/DeepESD_Mse_best.pt`. The explainer reads the model, the normalization statistics and the grid from this checkpoint.

## 4. Downscale

Downscaling is not required for the attribution, but it is useful to check the model before explaining it:

```bash
d4d-downscale deepesd_mse/inference.yaml
```

**Expected output.** `deepesd_mse/outputs/predictions/1981.nc` (see [step 4 of the DeepESD tutorial](deepesd.md#4-downscale)).

## 5. Plot the results

Plot the predictions as in [step 5 of the DeepESD tutorial](deepesd.md#5-plot-the-results) to confirm that the model reproduces the reference before you interpret its attributions:

```bash
python plot_run.py deepesd_mse deepesd_mse/outputs/predictions/1981.nc \
    path/to/data/ALPS_domain/test/historical/target/pr_tasmax_CNRM-CM5_1981-2000.nc \
    tasmax deepesd_mse
```

## 6. Compute the attributions

Create `deepesd_mse/explain.yaml` in the run directory:

```yaml
run_ID: deepesd_mse
output_dir: .

input_data:
  paths:
    - ./datasets/predictors_1981-2000.zarr
  years: [1981]
  load_in_memory: true

model_file: DeepESD_Mse_best.pt

saving_info:
  file: xai_tasmax_1981_perfect.nc

d4d_explainer:
  name: Explainer
  module: deep4downscaling.core.explainers.explainer

explain_params:
  method: gradient
  target_var: tasmax
  reduction: mean
  input_space: normalized
  target_space: physical
  percent: true
  batch_size: 8
  target_region:
    type: box
    i: [40, 88]
    j: [40, 88]
```

Important keys:

- `run_ID`, `output_dir`: the run directory of the trained model. The checkpoint is read from `outputs/models/` and the result is written to `outputs/xai/`.
- `input_data`: the predictor stores and years to explain, as in an inference recipe.
- `saving_info.file`: output file name in `outputs/xai/`. An optional `template` (a NetCDF file on the predictand grid) restricts the region to gridpoints that are not missing in the template.
- `d4d_explainer`: the explainer class. The base `Explainer` calls the model as `model(x, f)`, which suits DeepESD; this block can be omitted because it is the default. For the deterministic SongUNet use `ExplainerSongUNetDet` from `deep4downscaling.core.explainers.explainer_song_unet_det`.
- `explain_params.method`: `gradient`. Integrated gradients are recognised but not implemented.
- `explain_params.target_var`: the predictand to explain. It is required when the model has several predictands.
- `explain_params.target_region`: the predictand gridpoints `S` is computed over:
  - `{type: all}`: the whole domain (also the default).
  - `{type: box, i: [i0, i1], j: [j0, j1]}`: an index box on the predictand grid, half-open as in NumPy slicing. Here the central 48 x 48 gridpoints of the 128 x 128 grid.
  - `{type: point, i: 64, j: 64}`: a single gridpoint.
  - Geographic boxes and points (`lat`, `lon`) require one-dimensional latitude and longitude axes. The Alps predictand grid is curvilinear, so use index boxes for this domain.
- `explain_params.time_reduction`: `none` (default) writes the per-date maps; `mean_std` accumulates and writes only their temporal mean and standard deviation, which saves memory for long periods.
- `explain_params.batch_size`: dates per forward and backward pass.

Run:

```bash
d4d-explain deepesd_mse/explain.yaml
```

**Expected output.** The log reports the loaded checkpoint, the output path, the explained variable and the number of gridpoints in the region (2304 for the box above), one line per batch, and the file written. The result is `deepesd_mse/outputs/xai/xai_tasmax_1981_perfect.nc`.

The explainer can also be used from Python, which is convenient to sweep regions or dates:

```python
from deep4downscaling.core.explainers.explainer import Explainer

explainer = Explainer(
    id_dir="deepesd_mse",
    input_data={"paths": ["./datasets/predictors_1981-2000.zarr"], "years": [1981]},
    model_file="DeepESD_Mse_best.pt",
    saving_info={"file": "xai_tasmax_1981_point.nc"},
)
ds = explainer.explain(target_var="tasmax", target_region={"type": "point", "i": 64, "j": 64})
```

## 7. Analyse the attributions

Load the dataset:

```python
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

ds = xr.open_dataset("deepesd_mse/outputs/xai/xai_tasmax_1981_perfect.nc")
print(ds)
print(ds.attrs["target_var"], ds.attrs["target_region"], ds.attrs["input_space"])
```

The attributes record the method, target variable, reduction, region and spaces used.

### Which predictor channels does DeepESD rely on?

`channel_contribution_percent` gives, for each date, the share of the total attribution carried by each channel. Its mean over the test year ranks the channels:

```python
share = ds["channel_contribution_percent"].mean("time").to_series().sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(share.index, share.values)
ax.set_ylabel("mean contribution (%)")
ax.set_title("DeepESD (MSE): contribution of each predictor channel to tasmax, 1981")
ax.tick_params(axis="x", rotation=60)
fig.tight_layout()
fig.savefig("deepesd_mse_xai_channels.png", dpi=120)
```

### Where on the predictor grid?

`saliency_percent` keeps the spatial structure. Its mean absolute value over the test year shows which large-scale gridpoints drive the prediction in the target region:

```python
channel = share.index[0]                     # most important channel
field = np.abs(ds["saliency_percent"].sel(var_x=channel)).mean("time")

fig, ax = plt.subplots(figsize=(5, 4.5))
image = ax.imshow(field.values, origin="lower", cmap="magma")
ax.set_title(f"Mean |saliency_percent|, {channel}")
ax.set_xlabel("predictor x index")
ax.set_ylabel("predictor y index")
fig.colorbar(image, ax=ax, label="% of total attribution")
fig.tight_layout()
fig.savefig("deepesd_mse_xai_map.png", dpi=120)
```

The signed `saliency` shows the direction of the sensitivity: positive values mean that increasing the predictor at that gridpoint increases the regional mean of the predictand.

### Perfect and imperfect predictors

To test how the model reacts to predictors from a different source, create a store from GCM (imperfect) predictors with `d4d-create`, using the same variables in the same order, and rerun the explanation with that store and another output file:

```yaml
input_data:
  paths:
    - ./datasets/predictors_gcm_1981-2000.zarr
  years: [1981]
saving_info:
  file: xai_tasmax_1981_imperfect.nc
```

Then compare the two `channel_contribution_percent` rankings. A larger share of a channel group (for example the humidity channels `q_*`) with imperfect predictors indicates that the model leans on those channels when the large-scale fields come from the GCM, which can motivate bias correction of the predictors or a different predictor set. Keep `target_space: physical` for any comparison between models whose predictands are normalized differently.

## Monitoring the training

The explanation step does not train. The model explained here was trained with the `tracker` block described in the [DeepESD tutorial](deepesd.md#monitoring-the-training), whose output is in `deepesd_mse/outputs/tracker/` (`losses.csv`, metric CSV files and one `epoch_XXXX/` folder per diagnostic epoch). Check the loss curve and the validation metrics before interpreting the attributions of a model. MLflow is not supported.

## Troubleshooting

- **`NotImplementedError` about distribution parameters.** The checkpoint was trained with `NLLBerGammaLoss` or `NLLGaussianLoss`. Explain a deterministic model (MSE, MAE or asymmetric loss).
- **`NotImplementedError` about single-step predictors.** The model uses lagged predictors, which the explainer does not support.
- **`target_region selects no valid gridpoints.`** The region is outside the grid, or every gridpoint in it is missing in the template.
- **Error about geographic `target_region`.** Geographic regions need one-dimensional latitude and longitude axes. Use an index box (`i`, `j`) on the curvilinear Alps grid.
- **`target_var` error.** The variable must be one of the predictands of the checkpoint.
- **Variables do not match.** The explained predictor store must contain the training variables; check it with `d4d-inspect`.
- **`Both 'output_dir' and 'run_ID' are required in the recipe`.** The explanation recipe needs both keys, with the values of the training recipe.

## Next steps

- [DeepESD](deepesd.md): train the model explained here, and the Bernoulli-gamma variant (which cannot be explained with gradients of its outputs).
- [ResDiff](resdiff.md): trains the deterministic SongUNet, which you can explain with `ExplainerSongUNetDet` (see `recipes/SONG_UNET_DET_ASYM/explain.yaml`).
- [DeepESD with anemoi-datasets](deepesd_anemoi.md) and [DeepESD on multiple GPUs](deepesd_multi_gpu.md).
- [CPMGEM](cpmgem.md): score-based diffusion for precipitation.
- Documentation: <https://deep4downscaling.readthedocs.io/en/latest/>.

## References

- Baño-Medina, J., et al. (2022). Downscaling multi-model climate projection ensembles with deep learning (DeepESD): contribution to CORDEX EUR-44. *Geoscientific Model Development*, 15, 6747-6758. <https://doi.org/10.5194/gmd-15-6747-2022>
- Simonyan, K., Vedaldi, A., and Zisserman, A. (2014). Deep inside convolutional networks: visualising image classification models and saliency maps. ICLR Workshop. <https://arxiv.org/abs/1312.6034>
- CORDEX-ML-Bench repository: <https://github.com/WCRP-CORDEX/ml-benchmark>
