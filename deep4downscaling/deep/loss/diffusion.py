# SPDX-License-Identifier: MIT

"""
Diffusion model loss functions (EDM-weighted denoising score matching).

Author: Jorge Baño-Medina
"""

import torch
import torch.nn as nn


class WeightedDenoisingScoreMatchingLoss(nn.Module):
    """
    EDM-weighted denoising score-matching loss (Karras et al. 2022)::

        L(theta) = E[ lambda(sigma) * || D_theta - target ||^2 ]
        lambda(sigma) = 1 / c_out^2 = (sigma_data^2 + sigma^2) / (sigma_data * sigma)^2

    Expects ``output`` to be the denoised prediction D_theta, i.e. the backbone
    has already been wrapped by an EDM preconditioner such as
    ``deep4downscaling.deep.models.diffusion.edm_precond.EDMPrecond``. This loss
    does not apply any c_skip / c_out rescaling itself.

    Parameters
    ----------
    ignore_nans : bool, optional
        Drop NaN entries from the per-element loss before averaging. By
        default False.

    sigma_data : float, optional
        Standard deviation of the data; must match the value used by the EDM
        preconditioner. By default 0.5.
    """

    def __init__(self, ignore_nans: bool = False, sigma_data: float = 0.5) -> None:
        super().__init__()
        self.ignore_nans = ignore_nans
        self.sigma_data = sigma_data

    def forward(
        self, target: torch.Tensor, output: torch.Tensor, sigma_t: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute the EDM-weighted squared error between output and target.

        Parameters
        ----------
        target : torch.Tensor
            Clean signal (residual or full field, depending on the trainer),
            shape (B, C, H, W).

        output : torch.Tensor
            Denoised prediction D_theta from the EDM preconditioner, shape
            (B, C, H, W).

        sigma_t : torch.Tensor
            Per-sample noise level used when corrupting ``target``, shape
            (B, 1, 1, 1) or broadcastable to the target.

        Returns
        -------
        torch.Tensor
            Scalar loss value.
        """
        weight = (self.sigma_data**2 + sigma_t**2) / (self.sigma_data * sigma_t) ** 2
        loss = weight * (output - target) ** 2
        if self.ignore_nans:
            loss = loss[~torch.isnan(loss)]
        return loss.mean()
