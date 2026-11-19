# SPDX-License-Identifier: MIT

"""
Trainer for DeepESD models trained on an ensemble of stochastic forward passes.

Author: Jorge Baño-Medina
"""

from collections.abc import Callable

import torch

from deep4production.core.trainers.trainer import Trainer


class DeepESDTrainer(Trainer):
    """
    Trainer for DeepESD models that scores an ensemble of forward passes.

    Each batch is passed ``members`` times through the model and the loss is
    computed on the stacked ensemble.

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
        Graph builder, or None.

    d4dpy : dict or None
        Custom pydataset class, or None (or empty) for the default one.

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
    """

    def __init__(
        self,
        data: dict,
        dataloader: dict,
        id_dir: str,
        model_info: dict,
        graph: dict | None,
        d4dpy: dict | None,
        tracker: dict | None = None,
        normalizer_info_x: dict | None = None,
        normalizer_info_y: dict | None = None,
        normalizer_info_f: dict | None = None,
        hardware: dict | None = None,
    ) -> None:
        """
        Build the trainer. See the class docstring for the parameters.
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

    def model_backprop(
        self,
        model: torch.nn.Module,
        data: tuple,
        optimizer: torch.optim.Optimizer,
        loss_function: Callable,
        device: str | torch.device,
        is_this_training: bool = True,
        members: int = 2,
    ) -> torch.Tensor:
        """
        Run ``members`` forward passes of one batch, compute the loss and backpropagate.

        Parameters
        ----------
        model : torch.nn.Module
            Model to train, called as ``model(x, f)``.

        data : tuple
            Batch ``(x, y, f)``. ``f`` is the ``"N/A"`` sentinel when no forcing
            is configured.

        optimizer : torch.optim.Optimizer
            Optimizer whose gradients are reset.

        loss_function : Callable
            Loss called as ``loss_function(target=y, output=prediction)`` with
            the prediction of shape (B, M, C, H, W) or (B, M, C, G).

        device : str or torch.device
            Device of the model.

        is_this_training : bool, optional
            Whether to backpropagate the loss. By default True.

        members : int, optional
            Number of ensemble members (forward passes). By default 2.

        Returns
        -------
        torch.Tensor
            Detached loss of the batch.
        """
        x, y, f = self._prepare_batch(data, device)

        optimizer.zero_grad(set_to_none=True)

        with self._amp_ctx():
            prediction_list = []
            for _ in range(members):
                pred_m = model(x, f)
                prediction_list.append(pred_m)
            # (B, C, ...) per member -> (B, M, C, ...)
            prediction = torch.stack(prediction_list, dim=1)
            loss = loss_function(target=y, output=prediction)

        if is_this_training:
            self._backward(loss)

        return loss.detach()
