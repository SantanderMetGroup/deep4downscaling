# SPDX-License-Identifier: MIT

"""
Negative Log-Likelihood loss functions: Gaussian and Bernoulli-Gamma.

Authors:
    Jose González-Abad
"""

import torch
import torch.nn as nn


class NLLGaussianLoss(nn.Module):

    """
    Negative Log-Likelihood of a Gaussian distribution. It is possible to compute
    this metric over a target dataset with nans.

    Notes
    -----
    This loss function needs as input two values, corresponding to the mean and
    the logarithm of the variance. THese must be provided concatenated as an
    unique vector.

    Parameters
    ----------
    ignore_nans : bool
        Whether to allow the loss function to ignore nans in the
        target domain.
    """

    def __init__(self, ignore_nans: bool) -> None:
        super(NLLGaussianLoss, self).__init__()
        self.ignore_nans = ignore_nans

    def forward(self, target: torch.Tensor, output: torch.Tensor) -> torch.Tensor:

        """
        Compute the loss function for the target and output data

        Parameters
        ----------
        target : torch.Tensor
            Target/ground-truth data

        output : torch.Tensor
            Predicted data (model's output). This vector must be composed
            by the concatenation of the predicted mean and logarithm of the
            variance.
        """

        dim_target = target.shape[1]

        mean = output[:, :dim_target]
        log_var = output[:, dim_target:]
        precision = torch.exp(-log_var)

        if self.ignore_nans:
            nans_idx = torch.isnan(target)
            mean = mean[~nans_idx]
            log_var = log_var[~nans_idx]
            precision = precision[~nans_idx]
            target = target[~nans_idx]

        loss = torch.mean(0.5 * precision * (target-mean)**2 + 0.5 * log_var)
        return loss


class NLLBerGammaLoss(nn.Module):

    """
    Negative Log-Likelihood of a Bernoulli-gamma distributions. It is possible to compute
    this metric over a target dataset with nans.

    Notes
    -----
    This loss function needs as input three values, corresponding to the p, shape
    and scale parameters. THese must be provided concatenated as an unique vector.

    Parameters
    ----------
    ignore_nans : bool
        Whether to allow the loss function to ignore nans in the
        target domain.
    """

    def __init__(self, ignore_nans: bool) -> None:
        super(NLLBerGammaLoss, self).__init__()
        self.ignore_nans = ignore_nans

    def forward(self, target: torch.Tensor, output: torch.Tensor) -> torch.Tensor:

        """
        Compute the loss function for the target and output data

        Parameters
        ----------
        target : torch.Tensor
            Target/ground-truth data

        output : torch.Tensor
            Predicted data (model's output). This vector must be composed
            by the concatenation of the predicted p, shape and scale.
        """

        dim_target = target.shape[1]

        p = output[:, :dim_target]
        shape = torch.exp(output[:, dim_target:(dim_target*2)])
        scale = torch.exp(output[:, (dim_target*2):])

        if self.ignore_nans:
            nans_idx = torch.isnan(target)
            p = p[~nans_idx]
            shape = shape[~nans_idx]
            scale = scale[~nans_idx]
            target = target[~nans_idx]

        bool_rain = torch.greater(target, 0).type(torch.float32)
        epsilon = 0.000001

        noRainCase = (1 - bool_rain) * torch.log(1 - p + epsilon)
        rainCase = bool_rain * (torch.log(p + epsilon) +
                            (shape - 1) * torch.log(target + epsilon) -
                            shape * torch.log(scale + epsilon) -
                            torch.lgamma(shape + epsilon) -
                            target / (scale + epsilon))
        
        loss = -torch.mean(noRainCase + rainCase)
        return loss