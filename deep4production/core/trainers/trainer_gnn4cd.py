# SPDX-License-Identifier: MIT

"""
Trainer for GNN4CD graph neural networks (PyTorch Geometric).

Author: Jorge Baño-Medina
"""

import logging
from collections.abc import Callable

import torch
from torch_geometric.data import HeteroData

from deep4production.core.trainers.trainer import Trainer

logger = logging.getLogger(__name__)


class GNN4CDTrainer(Trainer):
    """
    Trainer for GNN4CD models.

    The batch features are attached to one static heterogeneous graph (low
    and high resolution nodes), loaded once from a precomputed edge index.

    Parameters
    ----------
    data : dict
        The ``data`` block of the recipe.

    dataloader : dict
        The ``dataloader`` block of the recipe.

    id_dir : str
        Run directory (``output_dir/run_ID``).

    model_info : dict
        The ``model_info`` block of the recipe.

    graph : dict or None
        Graph builder of the recipe.

    d4dpy : dict or None
        Custom pydataset class, or None (or empty) for the default one.

    edge_index_path : str
        Path of the precomputed edge indices: element 0 holds the low-to-high
        edges and element 1 the high-to-high edges.

    tracker : dict, optional
        The ``tracker`` block of the recipe. By default None.

    normalizer_info_x : dict, optional
        Normalizer block of the predictors. By default None.

    normalizer_info_y : dict, optional
        Normalizer block of the predictands. By default None.

    normalizer_info_f : dict, optional
        Normalizer block of the forcings. By default None.

    hardware : dict, optional
        The ``hardware`` block of the recipe. By default None.

    Notes
    -----
    Batches must have size 1. This trainer does not use the AMP autocast or
    the ``GradScaler``.
    """

    def __init__(
        self,
        data: dict,
        dataloader: dict,
        id_dir: str,
        model_info: dict,
        graph: dict | None,
        d4dpy: dict | None,
        edge_index_path: str,
        tracker: dict | None = None,
        normalizer_info_x: dict | None = None,
        normalizer_info_y: dict | None = None,
        normalizer_info_f: dict | None = None,
        hardware: dict | None = None,
    ) -> None:
        """
        Build the trainer and the static graph. See the class docstring for the parameters.
        """
        super().__init__(
            data=data,
            dataloader=dataloader,
            id_dir=id_dir,
            model_info=model_info,
            graph=graph,
            d4dpy=d4dpy,
            tracker=tracker,
            normalizer_info_x=normalizer_info_x,
            normalizer_info_y=normalizer_info_y,
            normalizer_info_f=normalizer_info_f,
            hardware=hardware,
        )

        logger.info("Building static graph for GNN4CD")
        edge_index = torch.load(edge_index_path)

        self.graph = HeteroData()
        self.graph["low", "to", "high"].edge_index = edge_index[0]
        self.graph["high", "within", "high"].edge_index = edge_index[1]

        self.graph_on_device = False

    def model_backprop(
        self,
        model: torch.nn.Module,
        data: tuple,
        optimizer: torch.optim.Optimizer,
        loss_function: Callable,
        device: str | torch.device,
        is_this_training: bool = True,
    ) -> float:
        """
        Run the graph forward pass of one sample, compute the loss and backpropagate.

        Parameters
        ----------
        model : torch.nn.Module
            GNN4CD model, called on the static graph.

        data : tuple
            Batch ``(x, y, f)`` of size 1: predictors (1, C, G_low) or, when
            lagged, (1, seq, C, G_low); target (1, C, G_high); forcing
            (1, C, G_high) or the ``"N/A"`` sentinel (replaced by zeros).

        optimizer : torch.optim.Optimizer
            Optimizer whose gradients are reset.

        loss_function : Callable
            Loss called as ``loss_function(target, output)``.

        device : str or torch.device
            Device of the model.

        is_this_training : bool, optional
            Whether to backpropagate the loss. By default True.

        Returns
        -------
        float
            Loss of the batch.
        """
        x, y, f = data
        f_is_real = f[0] != "N/A"
        if not f_is_real:
            f = torch.zeros_like(y)

        if not self.graph_on_device:
            self.graph = self.graph.to(device)
            self.graph_on_device = True

        x = x.to(device)
        y = y.to(device)
        f = f.to(device)

        # Normalize before the GNN permutes; lagged (4-D) x has its channels at dim 2.
        cd_x = 2 if x.ndim == 4 else 1
        x, y, _ = self._normalize_inputs(x=x, y=y, channel_dim_x=cd_x)
        if f_is_real:
            _, _, f = self._normalize_inputs(f=f)

        # (1, seq, C, G_low) -> (G_low, seq, C)
        x = x[0].permute(2, 0, 1)
        # (1, C, G_high) -> (G_high, C)
        y = y[0].permute(1, 0)
        f = f[0].permute(1, 0)

        self.graph["low"].x = x
        self.graph["high"].x = f
        self.graph["high"].y = y

        prediction = model(self.graph)  # (G_high, C)

        # (G_high, C) -> (1, C, G_high)
        y = y.permute(1, 0).unsqueeze(0)
        # (G_high, C) -> (1, G_high, C)
        prediction = prediction.unsqueeze(0)
        optimizer.zero_grad()
        loss = loss_function(target=y, output=prediction)

        if is_this_training:
            loss.backward()

        return loss.item()
