# GNN4CD

Graph neural network GNN4CD trained with the asymmetric loss (`Asym`) for precipitation,
using `GNN4CDTrainer` and `GNN4CDDownscaler`.

| File | Command | Purpose |
| --- | --- | --- |
| `train.yaml` | `d4p-train train.yaml` | Build the graph from the Zarr coordinates (`graph:` block) and train the model |
| `inference.yaml` | `d4p-downscale inference.yaml` | Downscale new inputs with the cached graph (`graph.path: edge_index.pt`) |

Copy this folder into your project as `<output_dir>/GNN4CD/`, set `output_dir`,
`edge_index_path`, `asym_path` and the data paths, and run the commands from inside it. The
graph is saved to `outputs/aux_files/edge_index.pt` on the first training run. See
[`../README.md`](../README.md) for the run directory layout.
