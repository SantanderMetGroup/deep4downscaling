# Workflow

A `deep4downscaling` project is driven by YAML recipes and five console commands. Each
command reads one recipe, builds the classes named in it and writes its results to disk,
so the stages can run on different machines (for example, dataset creation on a CPU node
and training on a GPU node).

```mermaid
flowchart LR
    A[NetCDF files] -->|d4d-create| B[d4d Zarr stores]
    B -->|d4d-inspect| B
    B -->|d4d-train| C[Checkpoint .pt]
    C -->|d4d-downscale| D[Predictions NetCDF]
    C -->|d4d-explain| E[Attribution maps NetCDF]
```

| Stage | Command | Recipe | Main class |
| --- | --- | --- | --- |
| 1. Create | `d4d-create recipe.yaml` | `recipes/create_datasets/template.yaml` | `deep4downscaling.core.datasets.dataset.DatasetWriter` |
| 2. Inspect | `d4d-inspect store.zarr` | none | `deep4downscaling.utils.zarr.zarr_inspect` |
| 3. Train | `d4d-train train.yaml` | `recipes/<MODEL>/train*.yaml` (one per loss) | `deep4downscaling.core.trainers.trainer.Trainer` (or a subclass) |
| 4. Downscale | `d4d-downscale inference.yaml` | `recipes/<MODEL>/inference.yaml` | `deep4downscaling.core.downscalers.downscaler.Downscaler` (or a subclass) |
| 5. Explain | `d4d-explain explain.yaml` | `recipes/<MODEL>/explain.yaml` | `deep4downscaling.core.explainers.explainer.Explainer` |

## 1. Create

`d4d-create` converts NetCDF files into a d4d Zarr store: one `(time, variable, gridpoint)`
array plus coordinates, per-channel statistics (mean, std, min, max), NaN indices and
metadata. NaN imputation is applied here; values and units are copied without conversion. Predictors and predictands are written to separate stores.

See [Datasets](datasets.md).

## 2. Inspect

`d4d-inspect` prints the period, grid, shape and a per-variable table of a store. Use it to
check a store and to read the values that the model recipes need (`x_shape`, `y_shape`,
number of channels). It also reads anemoi-datasets stores.

See [Datasets](datasets.md#d4d-inspect).

## 3. Train

`d4d-train` builds the training dataset (`PyDataset`), the model, the loss and the input
normalizers from the training recipe and runs the training loop. Model-specific behaviour
(diffusion, ensembles) is selected with the `d4d_trainer` and `d4d_pydataset`
blocks. Checkpoints carry all the metadata that inference needs.

See [Training](training.md), [Models](models.md), [Losses](losses.md),
[Training tracker](tracker.md) and [Logging](logging.md).

## 4. Downscale

`d4d-downscale` loads a checkpoint, reads new predictors, applies the stored normalizers
and operators, runs the model and writes NetCDF predictions. Stochastic models produce one
member per sampling chain. The downscaler class is selected with `d4d_downscaler`.

See [Inference](inference.md).

## 5. Explain

`d4d-explain` computes gradient-based saliency maps of a deterministic model: the gradient
of a predictand, reduced over a region, with respect to every predictor channel.

See [Explainability](explainability.md).

## Run directory

Training, inference and explanation recipes of one experiment share `output_dir` and
`run_ID`. Together they define the run directory `id_dir = output_dir/run_ID`; both keys are
required and there is no other way to set it. Everything a run generates goes under
`id_dir/outputs/`:

```
<output_dir>/
  <run_ID>/                  # id_dir
    train.yaml               # recipes (by convention, kept next to the outputs)
    inference.yaml
    explain.yaml
    outputs/
      models/                # checkpoints (.pt) and <model>_metrics.csv
      aux_files/             # caches: Asym Gamma parameters, residuals
      predictions/           # d4d-downscale output
      tracker/               # training tracker CSV files and figures
      xai/                   # d4d-explain output
      logs/                  # one file per run, named after its start time
        train_<YYYYmmdd-HHMMSS>.log      # log of d4d-train
        downscale_<YYYYmmdd-HHMMSS>.log  # log of d4d-downscale
        explain_<YYYYmmdd-HHMMSS>.log    # log of d4d-explain
```

`model_file` (inference, explanation) is a file name inside `outputs/models/`, and
`saving_info.file` is resolved under `outputs/predictions/` (or `outputs/xai/` for
`d4d-explain`) unless it is an absolute path. To try a variant, create a sibling run
directory with its own `run_ID`.

The layout is defined in `deep4downscaling.utils.paths` (see the
[utilities API](../api/utils.md)).

## Tutorials

The [tutorials](../tutorials/index.md) run the whole workflow on the CORDEX-BENCH Alps
domain for each model family.
