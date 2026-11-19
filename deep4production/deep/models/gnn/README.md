# Graph neural networks

Models that work on graphs of gridpoints, so the predictand grid does not need to be
a regular `(H, W)` raster.

## Contents

- `gnn4cd.py`:
  - `GNN4CD`: graph neural network for climate downscaling (Blasone et al., 2025).
    A GRU encodes the time sequence of each low-resolution node, a `GraphConv`
    passes the encoding to the high-resolution nodes, `GATv2Conv` layers process
    the high-high graph and an MLP predicts the output variables.
  - `build_graph`: builds the low-to-high and high-high k-nearest-neighbour edges
    from the coordinates of a low-resolution and a high-resolution Zarr store.

## Recipe usage

Both names are referenced from recipes with
`module: deep4production.deep.models.gnn.gnn4cd`: `build_graph` under the `graph`
block (its edges are saved to `edge_index.pt` and loaded by the GNN4CD trainer and
downscaler), and `GNN4CD` under `model_info.model_params`. See
`recipes/GNN4CD/train.yaml`.
