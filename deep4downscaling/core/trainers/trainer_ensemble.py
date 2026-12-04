# SPDX-License-Identifier: MIT

"""
Trainer for models with a random forward pass, trained on an ensemble of
forward passes of each batch with a CRPS loss.

Authors:
    Jorge Baño-Medina
    Jose González-Abad
"""

import logging
from collections.abc import Callable
from typing import Any

import torch

from deep4downscaling.core.trainers.trainer import Trainer

logger = logging.getLogger(__name__)

# Losses that take an ensemble of shape (B, M, V, GP).
ENSEMBLE_LOSSES = ("CRPSLoss", "CRPSSpectralLoss")
DEFAULT_MEMBERS = 2


class EnsembleTrainer(Trainer):
    """
    Trainer that scores an ensemble of forward passes of each batch.

    Every batch goes ``members`` times through the model, which draws new noise
    in each pass (for example ``NoisyDeepESD``, or ``DownViT`` with
    ``noise_injection``). The passes are stacked into an ensemble of shape
    (B, M, V, GP) and scored with a CRPS loss.

    ``members`` is read from ``training_params.kwargs`` of the recipe (2 by
    default)::

        d4d_trainer:
          module: deep4downscaling.core.trainers.trainer_ensemble
          name: EnsembleTrainer
        model_info:
          loss_params:
            module: deep4downscaling.deep.loss
            name: CRPSLoss
            kwargs: {ignore_nans: true}
          training_params:
            kwargs: {members: 2}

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

    d4dpy : dict, optional
        Custom pydataset class. By default None (the default pydataset).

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

    Raises
    ------
    ValueError
        If the loss is not one of ``ENSEMBLE_LOSSES`` or ``members`` is not an
        integer of at least 2.

    Notes
    -----
    The terms of the CRPS (accuracy and spread) are logged by the tracker as
    extra columns of ``losses.csv``. The training-time metrics
    (``training_params.metrics``) are computed on the mean of the members.
    """

    def __init__(
        self,
        data: dict,
        dataloader: dict,
        id_dir: str,
        model_info: dict,
        d4dpy: dict | None = None,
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
            d4dpy=d4dpy,
            tracker=tracker,
            normalizer_info_x=normalizer_info_x,
            normalizer_info_y=normalizer_info_y,
            normalizer_info_f=normalizer_info_f,
            hardware=hardware,
        )
        loss_name = self.loss_params.get("name")
        if loss_name not in ENSEMBLE_LOSSES:
            raise ValueError(
                f"EnsembleTrainer needs a loss that takes an ensemble "
                f"(one of {ENSEMBLE_LOSSES}), got '{loss_name}'."
            )
        members = self.kwargs_training.get("members", DEFAULT_MEMBERS)
        if not isinstance(members, int) or members < 2:
            raise ValueError(
                "training_params.kwargs.members must be an integer of at least 2 "
                f"(the fair CRPS needs two members), got {members!r}."
            )
        self.members = members
        if not getattr(self.model, "stochastic_forward", False):
            logger.warning(
                "%s does not declare a random forward pass (stochastic_forward): "
                "its ensemble members may be identical.",
                type(self.model).__name__,
            )

    def model_backprop(
        self,
        model: torch.nn.Module,
        data: tuple,
        optimizer: torch.optim.Optimizer,
        loss_function: Callable,
        device: str | torch.device,
        is_this_training: bool = True,
        **kwargs: Any,
    ) -> torch.Tensor:
        """
        Run ``members`` forward passes of one batch, compute the loss and backpropagate.

        Parameters
        ----------
        model : torch.nn.Module
            Model to train, called as ``model(x, f)``. Each call returns one
            member of shape (B, V, GP).

        data : tuple
            Batch ``(x, y, f)``. ``f`` is the ``"N/A"`` sentinel when no forcing
            is configured.

        optimizer : torch.optim.Optimizer
            Optimizer whose gradients are reset.

        loss_function : Callable
            Loss called as ``loss_function(target=y, output=ensemble)`` with the
            target of shape (B, V, GP) and the ensemble of shape (B, M, V, GP).

        device : str or torch.device
            Device of the model.

        is_this_training : bool, optional
            Whether to backpropagate the loss. By default True.

        **kwargs : Any
            The ``training_params.kwargs`` of the recipe. ``members`` is read
            when the trainer is built; the rest is unused.

        Returns
        -------
        torch.Tensor
            Detached loss of the batch.
        """
        x, y, f = self._prepare_batch(data, device)

        optimizer.zero_grad(set_to_none=True)

        with self._amp_ctx():
            ensemble = self._forward_members(model, x, f)
            loss = loss_function(target=y, output=ensemble)

        if is_this_training:
            self._backward(loss)

        return loss.detach()

    def predict_batch(
        self, model: torch.nn.Module, data: tuple, device: str | torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Predict one batch as the mean of the members, for the training-time metrics.

        Parameters
        ----------
        model : torch.nn.Module
            Model to evaluate.

        data : tuple
            Batch ``(x, y, f)``.

        device : str or torch.device
            Device of the model.

        Returns
        -------
        torch.Tensor
            Mean of the ``members`` forward passes, shape (B, V, GP), in the
            normalized space of the model.

        torch.Tensor
            Target, in the normalized space of the model.
        """
        x, y, f = self._prepare_batch(data, device)
        with self._amp_ctx():
            prediction = self._forward_members(model, x, f).mean(dim=1)
        return prediction, y

    def _forward_members(
        self, model: torch.nn.Module, x: torch.Tensor, f: torch.Tensor | str
    ) -> torch.Tensor:
        """
        Stack ``members`` forward passes of the same inputs.

        Parameters
        ----------
        model : torch.nn.Module
            Model, called as ``model(x, f)``.

        x : torch.Tensor
            Predictors of the batch.

        f : torch.Tensor or str
            Forcings of the batch, or the ``"N/A"`` sentinel.

        Returns
        -------
        torch.Tensor
            Ensemble of shape (B, M, V, GP). The model draws new noise in each
            pass, so the members differ.
        """
        return torch.stack([model(x, f) for _ in range(self.members)], dim=1)
