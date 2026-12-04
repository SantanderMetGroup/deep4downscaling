# SPDX-License-Identifier: MIT

"""
Negative log-likelihood loss functions for parametric distributions
(Gaussian and Bernoulli-Gamma).

Author: Jorge Baño-Medina
"""

import torch
import torch.nn as nn

from deep4downscaling.deep.loss.layout import check_layout


class NLLGaussianLoss(nn.Module):
    """
    Negative log-likelihood of a Gaussian distribution parameterised by its
    mean and log-variance, up to an additive constant.

    Parameters
    ----------
    ignore_nans : bool
        Whether to ignore the gridpoints where the target is NaN.
    """

    def __init__(self, ignore_nans: bool) -> None:
        super(NLLGaussianLoss, self).__init__()
        self.ignore_nans = ignore_nans

    def forward(self, target: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        """
        Compute the Gaussian NLL of the target under the predicted parameters.

        Parameters
        ----------
        target : torch.Tensor
            Target data, shape (B, V, GP).

        output : torch.Tensor
            Predicted parameters, shape (B, V, P=2, GP), with the mean at
            index 0 and the log-variance at index 1 of P.

        Returns
        -------
        torch.Tensor
            Scalar loss, ``mean(0.5 * exp(-log_var) * (target - mean)**2
            + 0.5 * log_var)``.

        Raises
        ------
        ValueError
            If target or output do not have these layouts, or the third
            dimension of ``output`` is not 2.
        """
        check_layout(target, "(B, V, GP)", "target")
        check_layout(output, "(B, V, P, GP)", "output")
        if output.shape[2] != 2:
            raise ValueError(
                f"Expected P=2 (mean, log_var) in output.shape[2], "
                f"got {output.shape[2]}"
            )

        # Distribution parameters, each (B, V, GP)
        mean = output[:, :, 0, :]
        log_var = output[:, :, 1, :]
        precision = torch.exp(-log_var)

        if self.ignore_nans:
            nans_idx = torch.isnan(target)
            mean = mean[~nans_idx]
            log_var = log_var[~nans_idx]
            precision = precision[~nans_idx]
            target = target[~nans_idx]

        loss = torch.mean(0.5 * precision * (target - mean) ** 2 + 0.5 * log_var)
        return loss


class NLLBerGammaLoss(nn.Module):
    """
    Negative log-likelihood of a Bernoulli-Gamma distribution, used for
    precipitation: a Bernoulli term for occurrence and a Gamma term for the
    amount on wet gridpoints (target > 0).

    Parameters
    ----------
    ignore_nans : bool
        Whether to ignore the gridpoints where the target is NaN.

    threshold : float or None, optional
        If given, it is subtracted from the target and negative values are set
        to zero, so only values above the threshold count as wet. It is in
        the units of the target the loss receives, so in normalized units when
        the predictand is normalized. By default None (no shift).
    """

    def __init__(self, ignore_nans: bool, threshold: float | None = None) -> None:
        super(NLLBerGammaLoss, self).__init__()
        self.ignore_nans = ignore_nans
        self.threshold = threshold

    def forward(self, target: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        """
        Compute the Bernoulli-Gamma NLL of the target under the predicted
        parameters.

        Parameters
        ----------
        target : torch.Tensor
            Univariate target data, shape (B, 1, GP).

        output : torch.Tensor
            Predicted parameters, shape (B, 1, P=3, GP): the occurrence
            probability ``p`` and the logarithms of the Gamma shape and
            scale, in that order along P.

        Returns
        -------
        torch.Tensor
            Scalar loss value.

        Raises
        ------
        ValueError
            If target or output do not have these layouts, the third
            dimension of ``output`` is not 3, or the target or the output have
            more than one variable.
        """
        check_layout(target, "(B, 1, GP)", "target")
        check_layout(output, "(B, 1, P, GP)", "output")
        if output.shape[2] != 3:
            raise ValueError(
                f"Expected P=3 (p, shape, scale) in output.shape[2], "
                f"got {output.shape[2]}"
            )
        if target.shape[1] != 1 or output.shape[1] != 1:
            raise ValueError(
                f"Expected a univariate target and output (V=1 in shape[1]), "
                f"got {target.shape[1]} and {output.shape[1]}"
            )

        # (B, 1, GP) -> (B, GP)
        target = target[:, 0, :]

        # Distribution parameters, each (B, 1, P=3, GP) -> (B, GP)
        p = output[:, 0, 0, :]
        shape = torch.exp(output[:, 0, 1, :])
        scale = torch.exp(output[:, 0, 2, :])

        if self.threshold is not None:
            target = target - self.threshold
            target[target < 0] = 0

        if self.ignore_nans:
            nans_idx = torch.isnan(target)
            p = p[~nans_idx]
            shape = shape[~nans_idx]
            scale = scale[~nans_idx]
            target = target[~nans_idx]

        bool_rain = torch.greater(target, 0).type(torch.float32)
        epsilon = 0.000001
        noRainCase = (1 - bool_rain) * torch.log(1 - p + epsilon)
        rainCase = bool_rain * (
            torch.log(p + epsilon)
            + (shape - 1) * torch.log(target + epsilon)
            - shape * torch.log(scale + epsilon)
            - torch.lgamma(shape + epsilon)
            - target / (scale + epsilon)
        )
        loss = -torch.mean(noRainCase + rainCase)
        return loss
