# SPDX-License-Identifier: MIT

"""
This module contains the GNN4CD graph neural network for downscaling on irregular
grids, and the ``build_graph`` function that builds its static low/high-resolution
graph.

Author: Jorge Baño-Medina
"""

import numpy as np
import torch
import torch.nn as nn
import torch_geometric.nn as geometric_nn
from sklearn.neighbors import NearestNeighbors
from torch_geometric.data import HeteroData
from torch_geometric.nn import GATv2Conv, GraphConv

from deep4production.utils.zarr import open_zarr_store


def build_graph(
    data_high: str,
    data_low: str,
    nearest_neighbours_high_to_high: int = 8,
    nearest_neighbours_low_to_high: int = 9,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build the edges of the heterogeneous graph used by the GNN4CD model.

    The graph has two node types, ``low`` (low-resolution gridpoints) and ``high``
    (high-resolution gridpoints), and two edge types:

    - ``('low', 'to', 'high')``: each high node receives edges from its
      ``nearest_neighbours_low_to_high`` nearest low nodes (directed).
    - ``('high', 'within', 'high')``: each high node is linked to its
      ``nearest_neighbours_high_to_high`` nearest distinct high nodes (itself
      excluded). The edges are made bidirectional and duplicates are removed.

    Neighbours are found with ``sklearn.neighbors.NearestNeighbors`` on
    (latitude, longitude) pairs, i.e. with the Euclidean distance in degrees.

    Parameters
    ----------
    data_high : str
        Path to the high-resolution Zarr store. Its ``latitudes`` and
        ``longitudes`` arrays define the high nodes.

    data_low : str
        Path to the low-resolution Zarr store. Its ``latitudes`` and
        ``longitudes`` arrays define the low nodes.

    nearest_neighbours_high_to_high : int, optional
        Number of distinct neighbours of each high node, self excluded. By
        default 8, as in the GNN4CD paper.

    nearest_neighbours_low_to_high : int, optional
        Number of low nodes linked to each high node. By default 9, as in the
        GNN4CD paper.

    Returns
    -------
    low_to_high_edges : torch.Tensor
        ``torch.long`` tensor of shape ``(2, N_high * nearest_neighbours_low_to_high)``
        with the (low source, high target) indices, following the PyG convention.

    high_edges : torch.Tensor
        ``torch.long`` tensor of shape ``(2, num_edges)`` with the unique, bidirectional
        high-to-high edges.
    """
    coords_high = _read_coordinates(data_high)
    coords_low = _read_coordinates(data_low)

    high_edges = _build_high_to_high_edges(
        coords_high, nearest_neighbours_high_to_high
    )
    low_to_high_edges = _build_low_to_high_edges(
        coords_low, coords_high, nearest_neighbours_low_to_high
    )

    return low_to_high_edges, high_edges


def _read_coordinates(path: str) -> np.ndarray:
    """
    Read the gridpoint coordinates of a Zarr store.

    Parameters
    ----------
    path : str
        Path to the Zarr store. It must contain ``latitudes`` and ``longitudes``
        arrays of the same length.

    Returns
    -------
    np.ndarray
        Array of shape ``(N, 2)`` with the (latitude, longitude) of each gridpoint.
    """
    store = open_zarr_store(path, fmt="auto")
    lats = np.array(store["latitudes"][:])
    lons = np.array(store["longitudes"][:])
    return np.stack([lats, lons], axis=1)


def _build_high_to_high_edges(coords_high: np.ndarray, k: int) -> torch.Tensor:
    """
    Build the bidirectional k-nearest-neighbour edges between high nodes.

    Parameters
    ----------
    coords_high : np.ndarray
        Array of shape ``(N_high, 2)`` with the coordinates of the high nodes.

    k : int
        Number of distinct neighbours of each node, self excluded.

    Returns
    -------
    torch.Tensor
        ``torch.long`` tensor of shape ``(2, num_edges)`` with the unique edges,
        sorted by ``np.unique``.
    """
    num_high = coords_high.shape[0]

    # Ask for k + 1 neighbours and drop the first column, which is the node itself
    nn_high = NearestNeighbors(n_neighbors=k + 1).fit(coords_high)
    _, idx_hh = nn_high.kneighbors(coords_high)
    idx_hh = idx_hh[:, 1:]

    # Directed (i, j) pairs, symmetrised and deduplicated
    src = np.repeat(np.arange(num_high), k)
    dst = idx_hh.reshape(-1)
    pairs = np.stack(
        [
            np.concatenate([src, dst]),
            np.concatenate([dst, src]),
        ],
        axis=0,
    )
    pairs = np.unique(pairs, axis=1)

    return torch.from_numpy(pairs).to(torch.long).contiguous()


def _build_low_to_high_edges(
    coords_low: np.ndarray, coords_high: np.ndarray, k: int
) -> torch.Tensor:
    """
    Build the directed edges from the k nearest low nodes to each high node.

    Parameters
    ----------
    coords_low : np.ndarray
        Array of shape ``(N_low, 2)`` with the coordinates of the low nodes.

    coords_high : np.ndarray
        Array of shape ``(N_high, 2)`` with the coordinates of the high nodes.

    k : int
        Number of low nodes linked to each high node.

    Returns
    -------
    torch.Tensor
        ``torch.long`` tensor of shape ``(2, N_high * k)``. Row 0 holds the low
        (source) indices and row 1 the high (target) indices.
    """
    num_high = coords_high.shape[0]

    nn_low = NearestNeighbors(n_neighbors=k).fit(coords_low)
    _, idx_lh = nn_low.kneighbors(coords_high)  # (N_high, k)

    low_src = idx_lh.reshape(-1)
    high_dst = np.repeat(np.arange(num_high), k)

    return (
        torch.from_numpy(np.stack([low_src, high_dst], axis=0))
        .to(torch.long)
        .contiguous()
    )


class GNN4CD(nn.Module):
    """
    Graph Neural Network for Climate Downscaling (GNN4CD), adapted from
    https://github.com/valebl/GNN4CD/blob/main/models/GNN4CD_model.py.

    Blasone, V., Coppola, E., Sanguinetti, G., Arora, V., Di Gioia, S., &
    Bortolussi, L. (2025). Graph neural networks for hourly precipitation
    projections at the convection permitting scale with a novel hybrid imperfect
    framework. Environmental Data Science, 4, e47.

    The model works on the heterogeneous graph built by :func:`build_graph`. A GRU
    encodes the time sequence of each low node, a dense layer projects it, a
    ``GraphConv`` passes the encoding from low to high nodes, a stack of
    ``GATv2Conv`` layers processes the high-high graph, and an MLP predicts the
    output variables at each high node.

    Parameters
    ----------
    c_low : int
        Number of input features of each low node (predictor variables).

    c_rnn_out : int
        Hidden size of the GRU encoder.

    pred_dim : int, optional
        Number of output variables at each high node. By default 1.

    c_high : int or None, optional
        Number of static features of each high node (e.g. elevation). If None or
        0, one dummy feature channel is used so that the low-to-high
        ``GraphConv`` has a valid ``(source, target)`` channel pair. By default
        None.

    channels_downscaler_low_in : int, optional
        Output size of the dense layer, i.e. the number of features of each low
        node fed to the low-to-high ``GraphConv``. By default 128.

    num_lagged_predictors : int, optional
        Number of lagged time steps in addition to the current one. The GRU
        sequence length is ``num_lagged_predictors + 1``. By default 1.

    num_layers_rnn : int, optional
        Number of GRU layers. By default 2.

    channels_downscaler_out : int, optional
        Number of output channels of the low-to-high ``GraphConv``. By default 64.

    channels_downscaler_base : int, optional
        Number of output channels per attention head of the ``GATv2Conv``
        layers of the processor. By default 64.

    Notes
    -----
    The input of the dense layer is ``c_rnn_out * seq_len``. The reference
    implementation uses the GRU input size instead, which only works when it equals
    the hidden size.

    ``forward`` returns ``(pred_dim, N_high)``, transposed with respect to the
    reference implementation, so that the trainer can add a leading batch axis to
    obtain the ``(B, C, G)`` layout used by the losses of deep4production.
    """

    def __init__(
        self,
        c_low: int,
        c_rnn_out: int,
        pred_dim: int = 1,
        c_high: int | None = None,
        channels_downscaler_low_in: int = 128,
        num_lagged_predictors: int = 1,
        num_layers_rnn: int = 2,
        channels_downscaler_out: int = 64,
        channels_downscaler_base: int = 64,
    ) -> None:
        super().__init__()

        for arg_name, arg_value in (
            ("c_low", c_low),
            ("c_rnn_out", c_rnn_out),
            ("pred_dim", pred_dim),
            ("num_layers_rnn", num_layers_rnn),
            ("channels_downscaler_low_in", channels_downscaler_low_in),
            ("channels_downscaler_out", channels_downscaler_out),
            ("channels_downscaler_base", channels_downscaler_base),
        ):
            if arg_value < 1:
                raise ValueError(f"{arg_name} must be >= 1, got {arg_value}.")
        if num_lagged_predictors < 0:
            raise ValueError(
                f"num_lagged_predictors must be >= 0, got {num_lagged_predictors}."
            )

        self.c_low = c_low
        self.c_rnn_out = c_rnn_out
        self.pred_dim = pred_dim
        self.channels_downscaler_low_in = channels_downscaler_low_in
        self.num_lagged_predictors = num_lagged_predictors
        self.num_layers_rnn = num_layers_rnn
        self.channels_downscaler_out = channels_downscaler_out
        self.channels_downscaler_base = channels_downscaler_base
        # Current time step plus the lagged ones
        self.seq_len = num_lagged_predictors + 1
        self.c_high = c_high if c_high else 1

        # Pre-processor: (N_low, seq_len, c_low) -> (N_low, seq_len, c_rnn_out)
        self.rnn = nn.GRU(c_low, c_rnn_out, num_layers_rnn, batch_first=True)

        self.dense = nn.Sequential(
            nn.Linear(c_rnn_out * self.seq_len, channels_downscaler_low_in),
            nn.ReLU(),
        )

        # Downscaler: low -> high
        self.downscaler = geometric_nn.Sequential(
            "x, edge_index",
            [
                (
                    GraphConv(
                        (channels_downscaler_low_in, self.c_high),
                        out_channels=channels_downscaler_out,
                        aggr="mean",
                    ),
                    "x, edge_index -> x",
                )
            ],
        )

        # Processor: high -> high
        self.processor = self._build_processor()

        self.predictor = nn.Sequential(
            nn.Linear(channels_downscaler_base, channels_downscaler_base),
            nn.ReLU(),
            nn.Linear(channels_downscaler_base, 32),
            nn.ReLU(),
            nn.Linear(32, pred_dim),
        )

    def forward(self, data: HeteroData) -> torch.Tensor:
        """
        Predict the output variables at the high nodes of a graph.

        Parameters
        ----------
        data : HeteroData
            Graph (or PyG batch of graphs) with node features
            ``data["low"].x`` of shape ``(N_low, seq_len, c_low)`` and
            ``data["high"].x`` of shape ``(N_high, c_high)``, and the edge
            indices ``("low", "to", "high")`` and ``("high", "within", "high")``.

        Returns
        -------
        torch.Tensor
            Predictions of shape ``(pred_dim, N_high)``. For a batch of graphs,
            ``N_high`` is the total number of high nodes in the batch.
        """
        x_low = data["low"].x  # (N_low, seq_len, c_low)
        x_high = data["high"].x  # (N_high, c_high)

        # Pre-processor
        encod_rnn, _ = self.rnn(x_low)  # (N_low, seq_len, c_rnn_out)
        # (N_low, seq_len, c_rnn_out) -> (N_low, seq_len * c_rnn_out)
        encod_rnn = encod_rnn.flatten(start_dim=1)
        encod_rnn = self.dense(encod_rnn)

        # Downscaler
        edge_index_low_to_high = data["low", "to", "high"].edge_index
        encod_low2high = self.downscaler((encod_rnn, x_high), edge_index_low_to_high)

        # Processor
        edge_index_high = data.edge_index_dict[("high", "within", "high")]
        encod_high = self.processor(encod_low2high, edge_index_high)

        # Predictor
        x_high = self.predictor(encod_high)

        # (N_high, pred_dim) -> (pred_dim, N_high)
        x_high = x_high.permute(1, 0)

        return x_high

    def _build_processor(self) -> geometric_nn.Sequential:
        """
        Build the high-to-high processor.

        Batch norm, then four two-head ``GATv2Conv`` layers (heads concatenated)
        each followed by batch norm and ReLU, and a final one-head ``GATv2Conv``
        followed by ReLU.

        Returns
        -------
        geometric_nn.Sequential
            Processor mapping ``(N_high, channels_downscaler_out)`` to
            ``(N_high, channels_downscaler_base)``.
        """
        channels_in = self.channels_downscaler_out
        channels_base = self.channels_downscaler_base
        # Two attention heads, concatenated
        channels_hidden = channels_base * 2

        return geometric_nn.Sequential(
            "x, edge_index",
            [
                (geometric_nn.BatchNorm(channels_in), "x -> x"),
                (
                    _gatv2_conv(channels_in, channels_base, heads=2, dropout=0.2),
                    "x, edge_index -> x",
                ),
                (geometric_nn.BatchNorm(channels_hidden), "x -> x"),
                nn.ReLU(),
                (
                    _gatv2_conv(channels_hidden, channels_base, heads=2, dropout=0.2),
                    "x, edge_index -> x",
                ),
                (geometric_nn.BatchNorm(channels_hidden), "x -> x"),
                nn.ReLU(),
                (
                    _gatv2_conv(channels_hidden, channels_base, heads=2, dropout=0.2),
                    "x, edge_index -> x",
                ),
                (geometric_nn.BatchNorm(channels_hidden), "x -> x"),
                nn.ReLU(),
                (
                    _gatv2_conv(channels_hidden, channels_base, heads=2, dropout=0.2),
                    "x, edge_index -> x",
                ),
                (geometric_nn.BatchNorm(channels_hidden), "x -> x"),
                nn.ReLU(),
                (
                    _gatv2_conv(channels_hidden, channels_base, heads=1, dropout=0.0),
                    "x, edge_index -> x",
                ),
                nn.ReLU(),
            ],
        )


def _gatv2_conv(
    in_channels: int, out_channels: int, heads: int, dropout: float
) -> GATv2Conv:
    """
    Build a ``GATv2Conv`` layer with the settings shared by the GNN4CD processor.

    Parameters
    ----------
    in_channels : int
        Number of input features of each node.

    out_channels : int
        Number of output features per attention head.

    heads : int
        Number of attention heads. Their outputs are concatenated.

    dropout : float
        Dropout probability of the attention coefficients.

    Returns
    -------
    GATv2Conv
        Layer with mean aggregation, self-loops and bias.
    """
    return GATv2Conv(
        in_channels=in_channels,
        out_channels=out_channels,
        heads=heads,
        dropout=dropout,
        aggr="mean",
        add_self_loops=True,
        bias=True,
    )
