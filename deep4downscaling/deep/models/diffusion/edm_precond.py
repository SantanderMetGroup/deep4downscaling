# SPDX-License-Identifier: MIT

"""
EDM preconditioning wrapper (Karras et al. 2022) for CorrDiff-style
(residual-diffusion) models.

``EDMPrecond`` wraps a raw U-Net backbone ``F_theta`` and returns the denoised
prediction ``D_theta``::

    c_in(sigma)    = 1 / sqrt(sigma_data**2 + sigma**2)
    c_skip(sigma)  = sigma_data**2 / (sigma_data**2 + sigma**2)
    c_out(sigma)   = sigma_data * sigma / sqrt(sigma_data**2 + sigma**2)
    c_noise(sigma) = 0.25 * log(sigma)

    D_theta(x, sigma; c) = c_skip * x + c_out * F_theta(c_in * x, c_noise, c)

The EDM loss weighting ``lambda(sigma) = 1 / c_out**2`` is applied by
``deep4downscaling.deep.loss.WeightedDenoisingScoreMatchingLoss``.

The same preconditioner is used for training and inference (the sampler calls
``precond(x_t, sigma_t, cond_low, cond_high)`` exactly as the trainer does), which
is why it is an ``nn.Module`` of its own rather than part of the trainer or the
loss. CPMGEM's sub-VP SDE does not use this wrapper: that trainer calls the
backbone directly.

Author: Jorge Baño-Medina
"""

from __future__ import annotations

import torch
import torch.nn as nn

from deep4downscaling.utils.general import get_func_from_string


def build_edm_model(backbone: dict, sigma_data: float = 0.5) -> EDMPrecond:
    """
    Instantiate a backbone from a nested recipe spec and wrap it in an
    ``EDMPrecond``.

    This allows a single ``{module, name, kwargs}`` model entry in the recipe
    (what ``deep4downscaling.utils.general.get_func_from_string`` expects) while
    the backbone stays fully configurable::

        model_params:
          name: build_edm_model
          module: deep4downscaling.deep.models.diffusion.edm_precond
          kwargs:
            sigma_data: 0.5
            backbone:
              module: deep4downscaling.deep.models.unet.song_unet
              name: SongUNet
              kwargs: { ... }

    The checkpoint metadata stores these kwargs verbatim, so
    ``deep4downscaling.deep.utils.load_model`` rebuilds the same preconditioner at
    inference.

    Parameters
    ----------
    backbone : dict
        Backbone spec with keys ``module``, ``name`` and, optionally, ``kwargs``
        (an empty dict when missing).

    sigma_data : float, optional
        Standard deviation of the data. By default 0.5.

    Returns
    -------
    EDMPrecond
        Preconditioner wrapping the instantiated backbone.
    """
    net = get_func_from_string(
        module_string=backbone["module"],
        func_string=backbone["name"],
        kwargs=backbone.get("kwargs", {}),
    )
    return EDMPrecond(backbone=net, sigma_data=sigma_data)


class EDMPrecond(nn.Module):
    """
    EDM preconditioner wrapping a backbone ``F_theta``.

    Karras, T., Aittala, M., Aila, T., & Laine, S. (2022). Elucidating the design
    space of diffusion-based generative models. Advances in Neural Information
    Processing Systems, 35, 26565-26577.

    Parameters
    ----------
    backbone : nn.Module
        The raw U-Net. It must accept
        ``forward(x, t, cond_low=None, cond_high=None, pos_embd=None)``, where
        ``t`` is the scalar noise label (here ``c_noise``).

    sigma_data : float, optional
        Standard deviation of the data. Stored as the buffer ``sigma_data`` so it
        travels with the checkpoint. By default 0.5.
    """

    def __init__(self, backbone: nn.Module, sigma_data: float = 0.5) -> None:
        super().__init__()
        self.backbone = backbone
        self.register_buffer("sigma_data", torch.tensor(float(sigma_data)))

    def forward(
        self,
        x: torch.Tensor,
        sigma: torch.Tensor,
        cond_low: torch.Tensor | None = None,
        cond_high: torch.Tensor | None = None,
        pos_embd: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Compute the denoised prediction ``D_theta``.

        Parameters
        ----------
        x : torch.Tensor
            Noisy input at noise level ``sigma``, of shape (B, C, H, W).

        sigma : torch.Tensor
            Noise level per sample, of shape (B,) or (B, 1, 1, 1).

        cond_low : torch.Tensor or None, optional
            Low-resolution conditioning, passed to the backbone. By default None.

        cond_high : torch.Tensor or None, optional
            High-resolution conditioning, passed to the backbone. By default None.

        pos_embd : torch.Tensor or None, optional
            Global positional embedding gathered per patch, of shape
            (B, C_PE, H, W), passed to the backbone for patch-based diffusion
            (None for the whole-domain path). By default None.

        Returns
        -------
        torch.Tensor
            Denoised prediction of shape (B, C, H, W).
        """
        if sigma.dim() == 1:
            # (B,) -> (B, 1, 1, 1)
            sigma = sigma.view(-1, 1, 1, 1)

        # Preconditioning coefficients
        sd2 = self.sigma_data**2
        s2 = sigma**2
        c_in = 1.0 / (sd2 + s2).sqrt()
        c_skip = sd2 / (sd2 + s2)
        c_out = self.sigma_data * sigma / (sd2 + s2).sqrt()
        # (B, 1, 1, 1) -> (B,)
        c_noise = 0.25 * sigma.log().view(-1)

        # Backbone
        F_theta = self.backbone(
            x=c_in * x,
            t=c_noise,
            cond_low=cond_low,
            cond_high=cond_high,
            pos_embd=pos_embd,
        )
        return c_skip * x + c_out * F_theta
