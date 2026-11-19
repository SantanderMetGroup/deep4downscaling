# SPDX-License-Identifier: MIT

"""
Downscaler for GNN4CD graph models (PyTorch Geometric).

Builds one ``HeteroData`` graph per sample (low-resolution and
high-resolution nodes) and runs the GNN on the batched graph. Everything else
is inherited from the base downscaler.

Author: Jorge Baño-Medina
"""

import torch
from torch_geometric.data import Batch, HeteroData

from deep4production.core.downscalers.downscaler import Downscaler


class GNN4CDDownscaler(Downscaler):
    """
    Downscaler for GNN4CD models using PyTorch Geometric.

    Implements :meth:`graph_predict`, which the base class calls when a
    ``graph`` configuration is given.

    Parameters
    ----------
    id_dir : str
        Run directory.

    input_data : dict
        Predictor configuration.

    model_file : str, optional
        Checkpoint filename. By default None.

    saving_info : dict, optional
        Output configuration. By default None.

    ensemble_size : int, optional
        Number of ensemble members. By default 1.

    graph : dict, optional
        Graph configuration (``path``, or ``module`` + ``name`` + ``kwargs``).
        By default None.

    forcing_data : dict, optional
        Forcing configuration, used as high-resolution node features.
        By default None.

    physical_bounds : dict, optional
        Per-variable clamp in physical space. By default None.

    unit_conversion : dict, optional
        Per-variable unit conversion at write time. By default None.

    normalizer_x : dict, optional
        Predictor normalizer override. By default None.

    normalizer_y : dict, optional
        Predictand normalizer override. By default None.

    normalizer_f : dict, optional
        Forcing normalizer override. By default None.

    Notes
    -----
    See the base class for the full description of the parameters.
    """

    def __init__(
        self,
        id_dir: str,
        input_data: dict,
        model_file: str | None = None,
        saving_info: dict | None = None,
        ensemble_size: int = 1,
        graph: dict | None = None,
        forcing_data: dict | None = None,
        physical_bounds: dict | None = None,
        unit_conversion: dict | None = None,
        normalizer_x: dict | None = None,
        normalizer_y: dict | None = None,
        normalizer_f: dict | None = None,
    ) -> None:
        """
        Initialize the downscaler. See the class docstring for the parameters.
        """
        super().__init__(
            id_dir=id_dir,
            input_data=input_data,
            model_file=model_file,
            saving_info=saving_info,
            ensemble_size=ensemble_size,
            graph=graph,
            forcing_data=forcing_data,
            physical_bounds=physical_bounds,
            unit_conversion=unit_conversion,
            normalizer_x=normalizer_x,
            normalizer_y=normalizer_y,
            normalizer_f=normalizer_f,
        )

    def graph_predict(
        self,
        x: torch.Tensor,
        edge_index: tuple[torch.Tensor, torch.Tensor],
        model: torch.nn.Module,
        f: torch.Tensor,
    ) -> torch.Tensor:
        """
        Batched GNN prediction through ``Batch.from_data_list``.

        Builds one ``HeteroData`` per sample and concatenates them into a
        single disconnected graph, so message passing runs on all samples in
        parallel.

        Parameters
        ----------
        x : torch.Tensor
            Low-resolution node features, ``(B, n_lag, C_low, G_low)`` for
            lagged models or ``(B, C_low, G_low)`` otherwise.

        edge_index : tuple[torch.Tensor, torch.Tensor]
            Low-to-high and high-within-high edge indices.

        model : torch.nn.Module
            GNN4CD model.

        f : torch.Tensor
            ``(B, C_high, G_high)`` high-resolution node features (zeros when
            no forcing data is configured).

        Returns
        -------
        torch.Tensor
            ``(B, C_y, G_high)`` prediction.
        """
        B = x.shape[0]
        graphs = []
        for b in range(B):
            data_graph = HeteroData()
            data_graph["low", "to", "high"].edge_index = edge_index[0].to(self.device)
            data_graph["high", "within", "high"].edge_index = edge_index[1].to(
                self.device
            )

            if x.dim() == 4:
                # (n_lag, C_low, G_low) -> (G_low, n_lag, C_low)
                data_graph["low"].x = x[b].permute(2, 0, 1)
            else:
                # (C_low, G_low) -> (G_low, 1, C_low)
                data_graph["low"].x = x[b].T.unsqueeze(1)

            # (C_high, G_high) -> (G_high, C_high), the PyG convention
            data_graph["high"].x = f[b].T

            graphs.append(data_graph)

        batched = Batch.from_data_list(graphs)

        with torch.inference_mode():
            pred = model(batched)  # (C_y, B * G_high)

        # (C_y, B * G_high) -> (B, C_y, G_high)
        C_y = pred.shape[0]
        return pred.reshape(C_y, B, self.G_y).permute(1, 0, 2)
