# Tutorials

End-to-end tutorials live in the
[`notebooks/`](https://github.com/SantanderMetGroup/deep4production/tree/devel/notebooks)
folder of the repository. They run the full workflow (dataset creation, inspection,
training, inference and evaluation) on the CORDEX-BENCH Alps domain, one tutorial per model
family.

!!! note "Input data"
    Climate data are not stored in the repository. Each tutorial explains how to download
    the CORDEX-BENCH Alps data and build the Zarr stores with `d4p-create`.

| Tutorial | What it teaches |
| --- | --- |
| [DeepESD](https://github.com/SantanderMetGroup/deep4production/blob/devel/notebooks/deepesd.md) | The whole workflow with the simplest model: `d4p-create`, `d4p-inspect`, recipes, `d4p-train`, the training tracker, `d4p-downscale` and evaluation |
| [DeepESD with anemoi-datasets](https://github.com/SantanderMetGroup/deep4production/blob/devel/notebooks/deepesd_anemoi.md) | Training and inference from anemoi-datasets Zarr stores instead of stores built with `d4p-create` |
| [DeepESD on several GPUs](https://github.com/SantanderMetGroup/deep4production/blob/devel/notebooks/deepesd_multi_gpu.md) | The `hardware` block, launching with SLURM, batch size under DDP and checking that the run scaled |
| [DeepESD explainability](https://github.com/SantanderMetGroup/deep4production/blob/devel/notebooks/deepesd_explainability.md) | `d4p-explain`: saliency maps, target regions and comparing perfect and imperfect predictors |
| [GNN4CD](https://github.com/SantanderMetGroup/deep4production/blob/devel/notebooks/gnn4cd.md) | A graph neural network: building the graph, lagged predictors and the GNN4CD trainer and downscaler |
| [CPMGEM](https://github.com/SantanderMetGroup/deep4production/blob/devel/notebooks/cpmgem.md) | A sub-VP SDE diffusion model: operators and `minmax_neg1_1` normalization, diffusion training and ensemble sampling |
| [ResDiff](https://github.com/SantanderMetGroup/deep4production/blob/devel/notebooks/resdiff.md) | Residual diffusion: training a deterministic SongUNet regressor, the residual dataset and EDM sampling |

## Suggested learning path

1. Start with **DeepESD** to learn the commands and the recipe format.
2. Read the [Workflow](../user-guide/workflow.md) and [Training](../user-guide/training.md)
   pages alongside it.
3. Move to **GNN4CD**, **CPMGEM** or **ResDiff** for the model family you need.
4. Use **DeepESD on several GPUs** when training gets slow, and **DeepESD explainability**
   once you have a trained deterministic model.

## Running the tutorials

The tutorials are Markdown files with the commands and recipes of each step. Run the
commands in a shell (or a notebook cell) inside the environment where `deep4production` is
installed; see the getting-started pages for the installation. The anemoi-datasets tutorial
also needs `anemoi-datasets`, installed with `pip install ".[anemoi]"`.
