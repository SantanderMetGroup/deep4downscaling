# SPDX-License-Identifier: MIT

"""
Trainer for conditional GANs: a generator (the model of the recipe) trained
against a discriminator with a reconstruction loss and an adversarial loss.

Author: Jose González-Abad
"""

import logging
from collections.abc import Callable
from typing import Any

import torch

from deep4downscaling.core.trainers.trainer import Trainer, _TrainingState
from deep4downscaling.deep.utils import EMA

logger = logging.getLogger(__name__)


class CGANTrainer(Trainer):
    """
    Trainer of a conditional GAN with the standard (binary cross-entropy)
    adversarial loss.

    The generator is the model of the recipe (``model_info.model_params``): any
    model called as ``model(x, f)`` that returns a field of shape (B, V, GP).
    The discriminator is built from ``discriminator_params`` and is called as
    ``discriminator(x, y)``, returning logits of shape (B, 1).

    Every batch takes two steps:

    1. Discriminator: ``0.5 * (BCE(D(x, y), 1) + BCE(D(x, G(x)), 0))``, with
       the generated field computed without gradients.
    2. Generator: ``lambda_recon * recon(y, G(x)) + lambda_adv * BCE(D(x, G(x)), 1)``,
       where ``recon`` is the loss of the recipe (``model_info.loss_params``).

    The trainer options go in ``d4d_trainer.kwargs`` of the recipe::

        d4d_trainer:
          module: deep4downscaling.core.trainers.trainer_cgan
          name: CGANTrainer
          kwargs:
            discriminator_params:
              module: deep4downscaling.deep.models.cnn.discriminator
              name: DeepESDDiscriminator
              kwargs: {x_shape: [15, 16, 16], y_shape: [1, 128, 128]}
            disc_optimizer_params: {lr: 0.0001}
            lambda_recon: 1.0
            lambda_adv: 0.01

    Parameters
    ----------
    data : dict
        The ``data`` block of the recipe.

    dataloader : dict
        The ``dataloader`` block of the recipe.

    id_dir : str
        Run directory (``output_dir/run_ID``).

    model_info : dict
        The ``model_info`` block of the recipe. Its model is the generator and
        its loss the reconstruction loss.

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

    discriminator_params : dict, optional
        Recipe block of the discriminator, with ``module``, ``name`` and
        ``kwargs``. Required.

    disc_optimizer_params : dict, optional
        Keyword arguments of the Adam optimizer of the discriminator. By
        default None (the ``training_params.optimizer_params`` of the
        generator).

    lambda_adv : float, optional
        Weight of the adversarial term in the loss of the generator. By
        default 1.0.

    lambda_recon : float, optional
        Weight of the reconstruction term in the loss of the generator. By
        default 1.0.

    Raises
    ------
    ValueError
        If ``discriminator_params`` is missing, a weight is negative, or the
        training runs on several processes (multi-GPU).

    Notes
    -----
    - The training loss of ``losses.csv`` is the loss of the generator. Its
      terms (``g_recon``, ``g_adv``) and those of the discriminator
      (``d_real``, ``d_fake``) are logged by the tracker as extra columns.
    - The validation loss is the reconstruction loss alone. The best
      checkpoint and the early stopping follow it.
    - Checkpoints hold the generator, as for any other model, so the
      downscaler needs nothing specific. The discriminator and its optimizer
      are stored in the ``resume_state`` of the checkpoint, for resuming.
    - The gradient clipping, the scheduler and the EMA of the recipe apply to
      the generator. The discriminator has a constant learning rate.
    - Gridpoints where the target is NaN are set to 0 in the real and in the
      generated field before the discriminator sees them.
    - With float16 mixed precision, both optimizers share one ``GradScaler``,
      updated once per batch.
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
        discriminator_params: dict | None = None,
        disc_optimizer_params: dict | None = None,
        lambda_adv: float = 1.0,
        lambda_recon: float = 1.0,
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
        if self._distributed:
            raise ValueError(
                "CGANTrainer runs on a single process: launch the training "
                "without multi-GPU (DDP)."
            )
        if not discriminator_params:
            raise ValueError(
                "CGANTrainer needs the discriminator: set "
                "d4d_trainer.kwargs.discriminator_params (module, name, kwargs)."
            )
        for name, value in (("lambda_adv", lambda_adv), ("lambda_recon", lambda_recon)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                raise ValueError(
                    f"d4d_trainer.kwargs.{name} must be a number of at least 0, "
                    f"got {value!r}."
                )

        self.discriminator = self._build_from_recipe(discriminator_params, "Discriminator")
        self.disc_optimizer_params = (
            disc_optimizer_params or self.training_params.get("optimizer_params", {})
        )
        # Built in ``_prepare_model``, once the discriminator is on the device.
        self.disc_optimizer = None
        self.lambda_adv = lambda_adv
        self.lambda_recon = lambda_recon
        self.adversarial_loss = torch.nn.BCEWithLogitsLoss()
        # Terms of the loss of the last training batch (see ``_batch_components``).
        self._batch_terms = {}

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
        Train the discriminator on one batch and backpropagate the loss of the generator.

        The optimizer step of the generator is done by the training loop; the
        one of the discriminator is done here.

        Parameters
        ----------
        model : torch.nn.Module
            Generator, called as ``model(x, f)``. It returns a field of shape
            (B, V, GP).

        data : tuple
            Batch ``(x, y, f)``. ``f`` is the ``"N/A"`` sentinel when no forcing
            is configured.

        optimizer : torch.optim.Optimizer
            Optimizer of the generator, whose gradients are reset.

        loss_function : Callable
            Reconstruction loss, called as
            ``loss_function(target=y, output=prediction)``.

        device : str or torch.device
            Device of the models.

        is_this_training : bool, optional
            Whether to train. If False (validation), only the reconstruction
            loss is computed. By default True.

        **kwargs : Any
            The ``training_params.kwargs`` of the recipe (unused here).

        Returns
        -------
        torch.Tensor
            Detached loss of the batch: the loss of the generator when
            training, the reconstruction loss otherwise.

        Raises
        ------
        ValueError
            If the generator does not return a field with the shape of the
            target.
        """
        x, y, f = self._prepare_batch(data, device)

        optimizer.zero_grad(set_to_none=True)

        if not is_this_training:
            with self._amp_ctx():
                loss = loss_function(target=y, output=model(x, f))
            self._batch_terms = {}
            return loss.detach()

        # The discriminator cannot take NaN: gridpoints without target data are
        # set to 0 in the real and in the generated fields.
        no_data = torch.isnan(y)
        y_real = y.masked_fill(no_data, 0.0)

        # Discriminator step
        self.disc_optimizer.zero_grad(set_to_none=True)
        with self._amp_ctx():
            logits_real = self.discriminator(x, y_real)
            loss_d_real = self.adversarial_loss(logits_real, torch.ones_like(logits_real))

            with torch.no_grad():
                y_fake = model(x, f)
            if y_fake.shape != y.shape:
                raise ValueError(
                    "The generator of a cGAN must return a field with the shape "
                    f"of the target {tuple(y.shape)}, got {tuple(y_fake.shape)}."
                )
            logits_fake = self.discriminator(x, y_fake.masked_fill(no_data, 0.0))
            loss_d_fake = self.adversarial_loss(logits_fake, torch.zeros_like(logits_fake))

            loss_d = 0.5 * (loss_d_real + loss_d_fake)

        self._backward(loss_d)
        if self._scaler is not None:
            self._scaler.step(self.disc_optimizer)
        else:
            self.disc_optimizer.step()

        # Generator loss, scored by the discriminator just updated
        with self._amp_ctx():
            y_fake = model(x, f)
            logits_fake = self.discriminator(x, y_fake.masked_fill(no_data, 0.0))
            loss_g_adv = self.adversarial_loss(logits_fake, torch.ones_like(logits_fake))
            loss_g_recon = loss_function(target=y, output=y_fake)
            loss_g = self.lambda_recon * loss_g_recon + self.lambda_adv * loss_g_adv

        self._backward(loss_g)

        self._batch_terms = {
            "g_recon": loss_g_recon.detach(),
            "g_adv": loss_g_adv.detach(),
            "d_real": loss_d_real.detach(),
            "d_fake": loss_d_fake.detach(),
        }
        return loss_g.detach()

    def _batch_components(self, loss_function: Callable) -> dict[str, torch.Tensor]:
        """
        Terms of the losses of the batch that ``model_backprop`` just processed.

        Parameters
        ----------
        loss_function : Callable
            Reconstruction loss of the run (unused: the terms are built in
            ``model_backprop``).

        Returns
        -------
        dict[str, torch.Tensor]
            Detached scalars ``g_recon`` and ``g_adv`` (terms of the loss of
            the generator, before their weights) and ``d_real`` and ``d_fake``
            (terms of the loss of the discriminator). Empty for a validation
            batch.
        """
        return self._batch_terms

    def _prepare_model(
        self, model: torch.nn.Module, training_params: dict, device: str | torch.device
    ) -> torch.nn.Module:
        """
        Prepare the generator as the base trainer does, and the discriminator and its optimizer.

        Parameters
        ----------
        model : torch.nn.Module
            Generator.

        training_params : dict
            The ``training_params`` block of the recipe.

        device : str or torch.device
            Training device.

        Returns
        -------
        torch.nn.Module
            The generator, on the device (compiled when requested).
        """
        model = super()._prepare_model(model, training_params, device)
        self.discriminator = self.discriminator.to(device)
        self.disc_optimizer = torch.optim.Adam(
            self.discriminator.parameters(), **self.disc_optimizer_params
        )
        num_parameters = sum(p.numel() for p in self.discriminator.parameters())
        logger.info("Discriminator parameters: %s", format(num_parameters, ","))
        return model

    def _collect_resume_state(
        self,
        model: torch.nn.Module,
        ema: EMA | None,
        loss_function: Callable,
        state: _TrainingState,
    ) -> dict:
        """
        Collect the resume state of the base trainer, plus the discriminator and its optimizer.

        Parameters
        ----------
        model : torch.nn.Module
            Unwrapped generator.

        ema : EMA or None
            EMA of the weights of the generator, or None without EMA.

        loss_function : Callable
            Reconstruction loss.

        state : _TrainingState
            Training state.

        Returns
        -------
        dict
            The ``resume_state`` entry of the checkpoint, with two more keys:
            ``discriminator_state_dict`` and ``disc_optimizer_state_dict``.
        """
        resume_state = super()._collect_resume_state(model, ema, loss_function, state)
        resume_state["discriminator_state_dict"] = self.discriminator.state_dict()
        resume_state["disc_optimizer_state_dict"] = self.disc_optimizer.state_dict()
        return resume_state

    def _restore_resume_state(
        self,
        resume_state: dict,
        model: torch.nn.Module,
        ema: EMA | None,
        loss_function: Callable,
        state: _TrainingState,
    ) -> list[str]:
        """
        Restore the resume state of the base trainer, plus the discriminator and its optimizer.

        Parameters
        ----------
        resume_state : dict
            The ``resume_state`` of the checkpoint, or an empty dict.

        model : torch.nn.Module
            Generator (possibly compiled).

        ema : EMA or None
            EMA of the weights of the generator, or None without EMA.

        loss_function : Callable
            Reconstruction loss.

        state : _TrainingState
            Training state, updated in place.

        Returns
        -------
        list[str]
            Pieces the run needs that ``resume_state`` does not hold. Without
            the discriminator (a checkpoint of another trainer), it keeps its
            initial weights.
        """
        missing = super()._restore_resume_state(
            resume_state, model, ema, loss_function, state
        )
        disc_weights = resume_state.get("discriminator_state_dict")
        disc_optimizer = resume_state.get("disc_optimizer_state_dict")
        if disc_weights is None or disc_optimizer is None:
            missing.append(
                "the discriminator and its optimizer (the discriminator starts "
                "from its initial weights)"
            )
            return missing
        self.discriminator.load_state_dict(disc_weights)
        self.disc_optimizer.load_state_dict(disc_optimizer)
        return missing
