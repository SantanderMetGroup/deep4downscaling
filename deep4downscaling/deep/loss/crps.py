# SPDX-License-Identifier: MIT

"""
Continuous Ranked Probability Score (CRPS) loss functions.

Authors:
    Jose González-Abad
    Carlota García
"""

import torch
import torch.nn as nn


class CRPSLoss(nn.Module):

    """
    Fair Continuous Ranked Probability Score (CRPS). It is possible to compute
    this metric over a target dataset with nans. This is the same as the standard
    CRPS, but the second term is divided by 2*M*(M-1) instead of M**2.

    Parameters
    ----------
    ignore_nans : bool
        Whether to allow the loss function to ignore nans in the
        target domain.

    beta : int
        Power parameter for the absolute differences in the CRPS computation.
    """

    def __init__(self, ignore_nans: bool, beta: int = 1) -> None:
        super(CRPSLoss, self).__init__()
        self.ignore_nans = ignore_nans
        self.beta = beta

    def forward(self, target: torch.Tensor, output) -> torch.Tensor:

        """
        Compute the loss function for the target and output data

        Parameters
        ----------
        target : torch.Tensor
            Target/ground-truth data

        output : list of torch.Tensor or torch.Tensor
            List of predicted data (model's outputs) for ensemble predictions,
            or a single tensor (which will be wrapped in a list automatically).
            For proper CRPS computation, at least 2 ensemble members are required.
        """

        if isinstance(output, torch.Tensor):
            output = [output]

        if self.ignore_nans:
            nans_idx = torch.isnan(target)
            target = target[~nans_idx]
            output = [out[~nans_idx] for out in output]

        # Number of ensemble members
        M = len(output)

        # Error between target and each prediction
        first_term = 0.0
        for i in range(M):
            first_term += torch.abs(target - output[i]) ** self.beta
        first_term = first_term / M

        # Difference between all pairs of predictions
        if M > 1:
            second_term = 0.0
            for i in range(M):
                for j in range(M):
                    second_term += torch.abs(output[i] - output[j]) ** self.beta
            second_term = second_term / (2*M*(M-1)) # Fair CRPS
        else:
            second_term = 0.0

        # Final loss
        loss = torch.mean(first_term - second_term)

        # Store last components
        self.last_components = {'accuracy': torch.mean(first_term).item(),
                                'spread': torch.mean(second_term).item() if M > 1 else 0.0}

        return loss


class CRPSSpectralLoss(nn.Module):

    """
    Fair Continuous Ranked Probability Score (CRPS). Following Nordhagen et al. (2025),
    we combine the pointwise and the spectral CRPS. The spectral CRPS is computed by
    applying a Fourier transform to the field and then computing the CRPS.

    Nordhagen, E. M., Haugen, H. H., Salihi, A. F. S., Ingstad, M. S.,
    Nipen, T. N., Seierstad, I. A., ... & Kristiansen, J. (2025).
    High-Resolution Probabilistic Data-Driven Weather Modeling with a
    Stretched-Grid. arXiv preprint arXiv:2511.23043.

    Parameters
    ----------
    ignore_nans : bool
        Whether to allow the loss function to ignore nans in the
        target domain. This only applies to the pointwise CRPS.

    H_shape : int
        Height of the predictand's spatial domain. The flattened gridpoint
        dimension is reshaped as (H_shape, W_shape) in row-major order, so
        H_shape and W_shape must match the order used when stacking the target
        (e.g., stack(gridpoint=('lat', 'lon')) implies H_shape=len(lat),
        W_shape=len(lon)).

    W_shape : int
        Width of the predictand's spatial domain. See H_shape.

    beta : int
        Power parameter for the absolute differences in the CRPS computation.

    lambda_spectral : float
        Weight for the spectral CRPS.

    spatial_resolution : float, optional
        Spatial resolution of the predictand grid in km. When provided, a
        low-pass filter is applied in the spectral CRPS branch to remove
        frequencies beyond the Nyquist limit k_N = 2*pi/(2*spatial_resolution).
        If None, no spectral filtering is applied.
    """

    def __init__(self, ignore_nans: bool,
                 H_shape: int, W_shape: int,
                 beta: int = 1,
                 lambda_spectral: float = 0.1,
                 spatial_resolution: float = None) -> None:
        super(CRPSSpectralLoss, self).__init__()
        self.ignore_nans = ignore_nans
        self.H_shape = H_shape
        self.W_shape = W_shape
        self.beta = beta
        self.lambda_spectral = lambda_spectral
        if spatial_resolution is not None and spatial_resolution <= 0:
            raise ValueError("spatial_resolution must be > 0 when provided.")
        self.spatial_resolution = spatial_resolution

    def _CRPS_pointwise(self, target: torch.Tensor, output,
                        *, filter_nans: bool = False):
        if self.ignore_nans and filter_nans:
            nans_idx = torch.isnan(target)
            target = target[~nans_idx]
            output = [out[~nans_idx] for out in output]

        # Number of ensemble members
        M = len(output)

        # Error between target and each prediction
        first_term = 0.0
        for i in range(M):
            first_term += torch.abs(target - output[i]) ** self.beta
        first_term = first_term / M

        # Difference between all pairs of predictions
        if M > 1:
            second_term = 0.0
            for i in range(M):
                for j in range(M):
                    second_term += torch.abs(output[i] - output[j]) ** self.beta
            second_term = second_term / (2*M*(M-1)) # Fair CRPS
        else:
            second_term = 0.0

        # Final loss
        loss = torch.mean(first_term - second_term)

        accuracy = torch.mean(first_term).item()
        spread = torch.mean(second_term).item() if M > 1 else 0.0

        return loss, accuracy, spread

    def _FFT(self, data: torch.Tensor) -> list[torch.Tensor]:
        # Fill nans with 0 for the FFT computation
        if isinstance(data, torch.Tensor): # For the target
            data = [torch.nan_to_num(data, nan=0.0)]
        else:
            data = [torch.nan_to_num(d, nan=0.0) for d in data]

        # Reshape last dim to (H, W); works for any number of leading dims:
        #   (B, gridpoint) -> (B, H, W)
        #   (B, n_vars, gridpoint) -> (B, n_vars, H, W)
        data = [member.view(*member.shape[:-1], self.H_shape, self.W_shape)
                for member in data]

        # rfft2 operates on the last two dims
        data = [torch.fft.rfft2(member) for member in data]

        # Optionally remove frequencies beyond the Nyquist limit
        if self.spatial_resolution is not None:
            k_nyquist = 2.0 * torch.pi / (2.0 * self.spatial_resolution)
            kx = 2.0 * torch.pi * torch.fft.rfftfreq(self.W_shape, d=self.spatial_resolution)
            ky = 2.0 * torch.pi * torch.fft.fftfreq(self.H_shape, d=self.spatial_resolution)
            k_radius = torch.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)
            low_pass_mask = k_radius <= k_nyquist
            low_pass_mask = low_pass_mask.to(device=data[0].device)
            data = [member * low_pass_mask for member in data]

        return data
        
    def forward(self, target: torch.Tensor, output) -> torch.Tensor:

        """
        Compute the loss function for the target and output data

        Parameters
        ----------
        target : torch.Tensor
            Target/ground-truth data

        output : list of torch.Tensor or torch.Tensor
            List of predicted data (model's outputs) for ensemble predictions,
            or a single tensor (which will be wrapped in a list automatically).
            For proper CRPS computation, at least 2 ensemble members are required.
        """

        if isinstance(output, torch.Tensor):
            output = [output]

        # Compute standard CRPS (spectral branch does not filter nans; see _CRPS_pointwise)
        crps_field, field_accuracy, field_spread = self._CRPS_pointwise(
            target, output, filter_nans=True)

        # Compute spectral CRPS
        target_fft = self._FFT(target)[0]
        output_fft = self._FFT(output)
        crps_spectral, spectral_accuracy, spectral_spread = self._CRPS_pointwise(
            target_fft, output_fft)

        # Compute total loss
        loss = crps_field + self.lambda_spectral * crps_spectral

        # Store last components
        self.last_components = {'field_accuracy': field_accuracy,
                                'field_spread': field_spread,
                                'spectral_accuracy': spectral_accuracy,
                                'spectral_spread': spectral_spread}

        return loss
