# SPDX-License-Identifier: MIT

"""
Trainer for the CPMGEM diffusion model (Addison et al. 2024, arXiv:2407.14158).

Implements the sub-VP SDE forward diffusion in continuous time, following
Song et al. (2021) and the mlde repository (https://github.com/henryaddison/mlde).

Sub-VP SDE marginal at time t in (0, 1]::

    B(t)    = beta_min * t + 0.5 * (beta_max - beta_min) * t**2
    mean(t) = exp(-0.5 * B(t)) * y_0
    std(t)  = 1 - exp(-B(t))
    y_t     = mean(t) + std(t) * eps,   eps ~ N(0, I)

``std`` is linear in ``exp(-B)``: the square-root form is the VP marginal,
whereas the sub-VP SDE (Song et al. 2021, appendix B; ``subVPSDE`` of
score_sde_pytorch) has variance ``(1 - exp(-B))**2``.

The model predicts the noise ``eps`` and is trained with MseLoss, equivalent to
the score-matching objective of the paper up to a constant weighting. The
standard pydataset is used, without residual precomputation.

Author: Jorge Baño-Medina
"""

import logging
from collections.abc import Callable
from typing import Any

import torch

from deep4downscaling.core.trainers.trainer import Trainer

logger = logging.getLogger(__name__)


class CPMGEMTrainer(Trainer):
    """
    Trainer for CPMGEM: direct-generation diffusion with the sub-VP SDE.

    Model of Addison et al. 2024 (arXiv:2407.14158).

    The ``noise_params`` of ``training_params.kwargs`` (``beta_min``,
    ``beta_max`` and optional ``t_min``, by default 1e-5) are stored in the
    metadata under ``training_params.noise_params`` for the downscaler.

    Parameters
    ----------
    data : dict
        The ``data`` block of the recipe.

    dataloader : dict
        The ``dataloader`` block of the recipe.

    id_dir : str
        Run directory (``output_dir/run_ID``).

    model_info : dict
        The ``model_info`` block of the recipe. ``training_params.kwargs``
        must contain ``noise_params``.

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
            d4dpy=d4dpy,
            tracker=tracker,
            normalizer_info_x=normalizer_info_x,
            normalizer_info_y=normalizer_info_y,
            normalizer_info_f=normalizer_info_f,
            hardware=hardware,
        )

        # Same metadata path as trainer_resdiff: metadata.training_params.noise_params.
        noise_params = model_info["training_params"]["kwargs"]["noise_params"]
        self.metadata_dict.setdefault("training_params", {})["noise_params"] = (
            noise_params
        )
        logger.info("CPMGEM trainer ready (continuous-time sub-VP SDE)")

    @staticmethod
    def _marginal_prob(
        y: torch.Tensor, t: torch.Tensor, beta_min: float, beta_max: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute the parameters of the sub-VP SDE marginal.

        Parameters
        ----------
        y : torch.Tensor
            Clean target (unused; kept for the signature of the SDE helpers).

        t : torch.Tensor
            Diffusion times, shape (B,).

        beta_min : float
            Beta at t = 0.

        beta_max : float
            Beta at t = 1.

        Returns
        -------
        torch.Tensor
            Mean coefficient ``exp(-0.5 * B(t))``, shape (B, 1, 1, 1).

        torch.Tensor
            Standard deviation ``1 - exp(-B(t))``, shape (B, 1, 1, 1).
        """
        B_t = beta_min * t + 0.5 * (beta_max - beta_min) * t**2
        log_mean_coeff = -0.5 * B_t
        mean = torch.exp(log_mean_coeff)[:, None, None, None]
        std = (1.0 - torch.exp(-B_t))[:, None, None, None]
        return mean, std

    def model_backprop(
        self,
        model: torch.nn.Module,
        data: tuple,
        optimizer: torch.optim.Optimizer,
        loss_function: Callable,
        noise_params: dict,
        device: str | torch.device,
        is_this_training: bool = True,
        **kwargs: Any,
    ) -> torch.Tensor:
        """
        Diffuse one batch, predict the noise, compute the loss and backpropagate.

        Draws ``t ~ U(t_min, 1)`` and ``eps ~ N(0, I)``, builds
        ``y_t = mean(t) * y + std(t) * eps`` and trains the model to predict
        ``eps`` from ``y_t``, the predictors and ``t``.

        Parameters
        ----------
        model : torch.nn.Module
            SongUNet-based CPMGEM model, called as
            ``model(x, t, cond_low, cond_high)``.

        data : tuple
            Batch ``(x, y, f)``: low-resolution predictors (B, C_x, H_x, W_x),
            high-resolution target (B, C_y, H_y, W_y) and high-resolution
            forcing (B, C_f, H_y, W_y) used as ``cond_high`` (requires
            ``model_params.cond_high_channels == C_f``), or the ``"N/A"``
            sentinel when no forcing is configured.

        optimizer : torch.optim.Optimizer
            Optimizer whose gradients are reset.

        loss_function : Callable
            Loss called as ``loss_function(target=eps, output=eps_pred)``.

        noise_params : dict
            ``beta_min``, ``beta_max`` and optional ``t_min`` (by default 1e-5),
            from ``training_params.kwargs``.

        device : str or torch.device
            Device of the model.

        is_this_training : bool, optional
            Whether to backpropagate the loss. By default True.

        **kwargs : Any
            Other ``training_params.kwargs`` of the recipe (unused).

        Returns
        -------
        torch.Tensor
            Detached loss of the batch.

        Notes
        -----
        The diffusion time and the forward diffusion are kept in float32;
        only the model and the loss run under autocast. The diffusion acts on
        the normalized target, so the predictand normalizer is essential here.
        """
        x, y, f = self._prepare_batch_with_cond_high(data, device)
        B = y.shape[0]

        beta_min = noise_params["beta_min"]
        beta_max = noise_params["beta_max"]
        t_min = noise_params.get("t_min", 1e-5)

        t = torch.rand(B, device=device) * (1.0 - t_min) + t_min  # (B,)
        mean, std = self._marginal_prob(y, t, beta_min, beta_max)
        eps = torch.randn_like(y)
        y_t = mean * y + std * eps

        optimizer.zero_grad(set_to_none=True)

        # Continuous sub-VP convention (score_sde_pytorch / mlde): the noise
        # label of the sinusoidal embedding is t * 999. Raw t in (0, 1] would
        # collapse most embedding channels, whose frequencies lie in [1e-4, 1].
        t_label = t * 999.0
        with self._amp_ctx():
            eps_pred = model(x=y_t, t=t_label, cond_low=x, cond_high=f)
            # (B, C, H, W) -> (B, C, GP)
            loss = loss_function(
                target=eps.flatten(start_dim=2),
                output=eps_pred.flatten(start_dim=2),
            )

        if is_this_training:
            self._backward(loss)

        return loss.detach()
