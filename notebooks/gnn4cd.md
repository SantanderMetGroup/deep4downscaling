# GNN4CD on the CORDEX-ML-Bench Alps domain

This tutorial trains GNN4CD, a graph neural network for climate downscaling (Blasone et al., 2025), to emulate daily precipitation on the Alps domain of the CORDEX-ML-Bench benchmark. Instead of treating the predictand grid as an image, GNN4CD works on a heterogeneous graph whose nodes are the low-resolution predictor gridpoints and the high-resolution predictand gridpoints, and propagates information along its edges by message passing. Because the network depends only on the graph, a trained model can be applied to a graph built for another grid.

## What you will learn

- How to build the low-to-high and high-to-high graph from the coordinates of the Zarr stores.
- How to train a graph model with lagged predictors and flat (non-image) data.
- How to train with the asymmetric loss, which penalises the underestimation of heavy precipitation.
- How to downscale with the cached graph, or with a new graph for another grid.

## Requirements

- **Installation.** `deep4production` installed as described in the [installation guide](https://deep4production.readthedocs.io/en/latest/getting-started/installation/), including PyTorch Geometric.
- **Data.** The CORDEX-ML-Bench Alps domain, downloaded as in the [DeepESD tutorial](deepesd.md#data).
- **Hardware.** One GPU is recommended: every sample is a graph with 16384 high-resolution nodes. The GNN4CD trainer does not use mixed precision.

## Data

The data and project layout are those of the [DeepESD tutorial](deepesd.md#data). GNN4CD uses:

- Predictors: 15 variables (`z`, `t`, `q`, `u`, `v` at 850, 700 and 500 hPa) from the upscaled CNRM-ALADIN63 RCM on the 2-degree 16 x 16 grid, that is 256 low-resolution nodes, with one lagged day.
- Predictands: daily precipitation `pr` from the CNRM-ALADIN63 RCM on the 0.11-degree 128 x 128 grid, that is 16384 high-resolution nodes, in mm per day without normalization.
- Training on 1961-1979 except 1967 and 1975, validation on 1967 and 1975, test on 1981.

### The model

`build_graph` creates two edge types from the latitude and longitude of the stores, using nearest neighbours in (latitude, longitude):

- low to high: each high-resolution node receives edges from its `nearest_neighbours_low_to_high` nearest low-resolution nodes;
- high to high: each high-resolution node is linked to its `nearest_neighbours_high_to_high` nearest distinct high-resolution nodes; these edges are made bidirectional.

The network encodes the sequence of predictor values of each low-resolution node (current day and lags) with a GRU, passes the encoding to the high-resolution nodes with a graph convolution, processes the high-to-high graph with a stack of graph attention layers, and predicts the output variables at every high-resolution node with an MLP. The paper defaults are 8 high-to-high neighbours and 9 low-to-high neighbours.

## 1. Create the datasets

GNN4CD reads the same stores as DeepESD. Create them as in [step 1 of the DeepESD tutorial](deepesd.md#1-create-the-datasets):

```bash
d4p-create datasets/predictors_1961-1980.yaml
d4p-create datasets/predictands_1961-1980.yaml
d4p-create datasets/predictors_1981-2000.yaml
```

The `latitudes` and `longitudes` arrays written in each store define the graph nodes.

**Expected output.** `predictors_1961-1980.zarr`, `predictands_1961-1980.zarr` and `predictors_1981-2000.zarr` in `datasets/`.

## 2. Inspect the datasets

```bash
d4p-inspect datasets/predictors_1961-1980.zarr
d4p-inspect datasets/predictands_1961-1980.zarr
```

**Expected output.** The report described in [step 2 of the DeepESD tutorial](deepesd.md#2-inspect-the-datasets). For GNN4CD, check:

- the number of predictor variables (15), which sets `c_low`;
- the number of gridpoints of each store (256 and 16384), which are the numbers of low- and high-resolution nodes;
- the latitude and longitude ranges, which must cover the same region, because the graph links nodes by distance.

## 3. Train

### 3.1 The graph block

The `graph` block of the training recipe names the function that builds the edges. `d4p-train` calls it at start-up and saves the result to `outputs/aux_files/edge_index.pt` in the run directory; the GNN4CD trainer then loads that file through its `edge_index_path` argument. The graph is rebuilt every time `d4p-train` runs.

### 3.2 Training recipe

Create `gnn4cd/train.yaml`:

```yaml
run_ID: gnn4cd
output_dir: .
overwrite: true

# --- Trainer ---
d4p_trainer:
  name: GNN4CDTrainer
  module: deep4production.core.trainers.trainer_gnn4cd
  kwargs:
    edge_index_path: ./gnn4cd/outputs/aux_files/edge_index.pt

# --- Training data ---
data:
  load_in_memory: true
  training_period: [1961, 1962, 1963, 1964, 1965, 1966, 1968, 1969, 1970,
                    1971, 1972, 1973, 1974, 1976, 1977, 1978, 1979]
  validation_period: [1967, 1975]

  predictors:
    paths:
      - ./datasets/predictors_1961-1980.zarr
    variables:
    normalizer:
      path_reference: ./datasets/predictors_1961-1980.zarr
      default: mean_std
    transform_to_2D: false
    num_lagged: 1

  predictands:
    paths:
      - ./datasets/predictands_1961-1980.zarr
    variables: [pr]
    transform_to_2D: false

# --- Data loader ---
dataloader:
  batch_size: 1
  shuffle: true
  num_workers: 0

# --- Graph ---
graph:
  name: build_graph
  module: deep4production.deep.models.gnn.gnn4cd
  kwargs:
    data_high: ./datasets/predictands_1961-1980.zarr
    data_low: ./datasets/predictors_1961-1980.zarr
    nearest_neighbours_high_to_high: 8
    nearest_neighbours_low_to_high: 9

# --- Model, loss and training ---
model_info:
  saving_params:
    model_save_name: GNN4CD_asym
  loss_params:
    name: Asym
    module: deep4production.deep.loss
    kwargs:
      ref_path: ./datasets/predictands_1961-1980.zarr
      var: pr
      type: full
      asym_path: ./gnn4cd/outputs/aux_files/
      asym_weight: 1
      cdf_pow: 2
      appendix:
      ignore_nans: true
  model_params:
    name: GNN4CD
    module: deep4production.deep.models.gnn.gnn4cd
    kwargs:
      c_low: 15
      c_high:
      c_rnn_out: 15
      num_layers_rnn: 2
      num_lagged_predictors: 1
      channels_downscaler_low_in: 8
      channels_downscaler_out: 16
      channels_downscaler_base: 8
      pred_dim: 1
  training_params:
    num_epochs: 500
    patience_early_stopping: 20
    optimizer_params:
      lr: 0.0001

# --- Monitoring ---
tracker:
  compute_diagnostics_every_n_epochs: 10
  func_module: deep4production.core.downscalers.downscaler_gnn4cd
  func_name: GNN4CDDownscaler
  metrics:
    default:
      - [Mean, bias]
      - rmse
```

Important keys:

- `d4p_trainer`: the GNN4CD trainer. It attaches every batch to one static graph loaded from `edge_index_path`, which must be `outputs/aux_files/edge_index.pt` of this run directory.
- `transform_to_2D: false`: the data are served as flat lists of nodes, not images.
- `predictors.num_lagged`: number of previous days added to each sample (here the current day and the day before). It must equal `num_lagged_predictors` of the model. A date is used only if all its lagged days are in the requested period and in the store.
- `predictands`: no `normalizer` and no `operator`, because the asymmetric loss works on raw precipitation.
- `dataloader.batch_size`: must be 1 for the GNN4CD trainer.
- `graph.kwargs`: the stores whose coordinates define the high- and low-resolution nodes, and the numbers of neighbours.
- `loss_params`: `Asym` is the mean absolute error plus `asym_weight` times a term that penalises underestimation, weighted by the gamma cumulative distribution function of the target raised to `cdf_pow`. The gamma distribution is fitted per gridpoint to the wet days of `ref_path` (`type: full` fits the whole period, `per_year` averages yearly fits), and its parameters are saved in `asym_path` as `shape.npy`, `scale.npy` and `loc.npy` (with the `appendix` suffix when set).
- `model_params.kwargs`: `c_low` is the number of predictor variables; `c_high` is the number of high-resolution input features (empty: none, for example no orography); `pred_dim` is the number of predictands.
- `tracker.func_module`, `tracker.func_name`: the downscaler the tracker uses to predict the validation period for metrics and maps. Graph models need the GNN4CD downscaler.

Run:

```bash
d4p-train gnn4cd/train.yaml
```

**Expected output.** The log reports that the graph is ready and that the static graph for GNN4CD is being built from it, the loss and model that were created, the number of samples and model parameters, and one line per epoch with the training and validation losses. On the first run, the gamma distributions of the asymmetric loss are fitted before training starts. Files under `gnn4cd/outputs/`:

- `aux_files/edge_index.pt`: the graph.
- `aux_files/shape.npy`, `scale.npy`, `loc.npy`: the gamma parameters of the asymmetric loss, reused by later runs.
- `models/GNN4CD_asym_best.pt`: the best checkpoint.
- `tracker/` and `logs/train.log`.

## 4. Downscale

Create `gnn4cd/inference.yaml`:

```yaml
run_ID: gnn4cd
output_dir: .

d4p_downscaler:
  name: GNN4CDDownscaler
  module: deep4production.core.downscalers.downscaler_gnn4cd

input_data:
  paths:
    - ./datasets/predictors_1981-2000.zarr
  years: [1981]
  load_in_memory: true

ensemble_size: 1
model_file: GNN4CD_asym_best.pt

graph:
  path: edge_index.pt

saving_info:
  file: 1981.nc

inference_params:
  batch_size: 4
```

Important keys:

- `d4p_downscaler`: the GNN4CD downscaler, which builds one graph per sample and batches them.
- `input_data.years`: a date is downscaled only if its lagged days are also among the requested dates. With one lagged day, 1 January 1981 has no predecessor in the request and is skipped.
- `graph.path`: the graph file in `outputs/aux_files/`, written during training.
- `ensemble_size`: GNN4CD with the asymmetric loss is deterministic; keep 1.

To apply the trained model to another grid, build a new graph at inference time instead of loading one. The downscaler saves it as `outputs/aux_files/edge_index_B.pt`:

```yaml
graph:
  path:                 # empty: build the graph instead of loading it
  name: build_graph
  module: deep4production.deep.models.gnn.gnn4cd
  kwargs:
    data_high: path/to/new_predictands.zarr
    data_low: path/to/new_predictors.zarr
    nearest_neighbours_high_to_high: 8
    nearest_neighbours_low_to_high: 9
```

Run:

```bash
d4p-downscale gnn4cd/inference.yaml
```

**Expected output.** The log reports the loaded checkpoint and graph, the number of dates (364, because the first day has no lagged day) and one line per batch. The predictions are in `gnn4cd/outputs/predictions/1981.nc`, with dimensions `(member, time, point)`, in the units of the training predictands (mm per day).

## 5. Plot the results

Use the `plot_run.py` script of the [DeepESD tutorial](deepesd.md#5-plot-the-results):

```bash
python plot_run.py gnn4cd gnn4cd/outputs/predictions/1981.nc \
    path/to/data/ALPS_domain/test/historical/target/pr_tasmax_CNRM-CM5_1981-2000.nc \
    pr gnn4cd
```

It writes `gnn4cd_pr_days.png`, `gnn4cd_pr_mean.png` and `gnn4cd_loss.png`.

![Daily maps of precipitation with GNN4CD](images/gnn4cd_pr_days.png)
*Target, GNN4CD prediction and difference of daily precipitation for selected test days.*

![Time-mean precipitation with GNN4CD](images/gnn4cd_pr_mean.png)
*Time-mean precipitation of the target and the GNN4CD prediction over the downscaled period, and the bias.*

## Monitoring the training

The `tracker` block writes `losses.csv` every epoch and, every `compute_diagnostics_every_n_epochs` epochs, the metric CSV files (`metric_<name>_pr.csv`) and an `epoch_XXXX/` folder with the loss curve and the metric figures, under `gnn4cd/outputs/tracker/`. The diagnostics downscale the validation period with the downscaler named in `func_module` and `func_name`, which for this model is `GNN4CDDownscaler`; that prediction is expensive on a large graph, so use a large `compute_diagnostics_every_n_epochs`, or omit `metrics` to record only the losses. See the [DeepESD tutorial](deepesd.md#monitoring-the-training) for the metric syntax. MLflow is not supported.

## Troubleshooting

- **Batch size.** The GNN4CD trainer requires `batch_size: 1`.
- **`edge_index_path` not found.** It must point to `outputs/aux_files/edge_index.pt` inside this run directory (`output_dir/run_ID`), where `d4p-train` writes the graph.
- **Shape errors in the model.** `c_low` must equal the number of predictor variables, `num_lagged_predictors` must equal `predictors.num_lagged`, and `pred_dim` the number of predictands.
- **The asymmetric loss uses old gamma parameters.** If `shape.npy`, `scale.npy` and `loc.npy` exist in `asym_path`, they are loaded and `ref_path` is not read. Delete them, or set a different `appendix`, when you change the reference data or the predictand.
- **The first date of the period is missing.** With lagged predictors a date is used only if its previous days are among the requested dates (`years`, or the training and validation periods) and present in the stores. The first day of each block of consecutive years is therefore skipped. To cover it, request the preceding year as well.
- **`KeyError: 'path'` when building a graph at inference.** Keep the `path` key, empty, when you give `name`, `module` and `kwargs`.
- **Tracker diagnostics fail.** Set `func_module` and `func_name` to the GNN4CD downscaler.
- **No `_best.pt` checkpoint.** It requires a `validation_period`.
- **`Temporal frequency different from daily not implemented.`** Recreate the stores with `freq: 1D`.

## Next steps

- [DeepESD](deepesd.md): the convolutional baseline and the main tutorial.
- [CPMGEM](cpmgem.md) and [ResDiff](resdiff.md): probabilistic downscaling with diffusion models.
- [DeepESD on multiple GPUs](deepesd_multi_gpu.md): the `hardware` block for DDP training.
- [DeepESD with anemoi-datasets](deepesd_anemoi.md) and [DeepESD explainability](deepesd_explainability.md).
- Documentation: <https://deep4production.readthedocs.io/en/latest/>.

## References

- Blasone, V., Coppola, E., Sanguinetti, G., Arora, V., Di Gioia, S., and Bortolussi, L. (2025). Graph neural networks for hourly precipitation projections at the convection permitting scale with a novel hybrid imperfect framework. *Environmental Data Science*, 4, e47.
- Original GNN4CD implementation: <https://github.com/valebl/GNN4CD>
- CORDEX-ML-Bench repository: <https://github.com/WCRP-CORDEX/ml-benchmark>
- CORDEX-ML-Bench data on Zenodo: <https://zenodo.org/records/17957264>
