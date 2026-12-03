# SPDX-License-Identifier: MIT

"""
CRPS-based loss functions for ensemble predictions, evaluated in the spatial
and spectral domains.

Author: Jorge Baño-Medina
"""

import torch
import torch.nn as nn


class CRPSSpectralLoss(nn.Module):
    """
    Fair Continuous Ranked Probability Score (CRPS) of an ensemble plus a
    spectral CRPS term computed on the 2-D real FFT of the fields.

    The loss is ``CRPS_field + lambda_spectral * CRPS_spectral``. The fair
    CRPS of M members is::

        mean( 1/M * sum_i |y - x_i|^beta
              - 1/(2 M (M - 1)) * sum_i sum_j |x_i - x_j|^beta )

    where the second term is dropped when M = 1.

    Parameters
    ----------
    ignore_nans : bool
        Whether to ignore the gridpoints where the target is NaN in the
        spatial CRPS. In the spectral term NaNs are always replaced by zero
        before the FFT.

    H_shape : int
        Height of the spatial domain, used to reshape flattened fields.

    W_shape : int
        Width of the spatial domain, used to reshape flattened fields.

    beta : int, optional
        Exponent applied to the absolute differences. By default 1.

    lambda_spectral : float, optional
        Weight of the spectral CRPS term. By default 0.1.

    spatial_resolution : float or None, optional
        Grid spacing. If given, Fourier coefficients with radial wavenumber
        above the Nyquist wavenumber ``pi / spatial_resolution`` are set to
        zero. By default None (no filtering).

    Raises
    ------
    ValueError
        If ``spatial_resolution`` is given and is not positive.
    """

    def __init__(
        self,
        ignore_nans: bool,
        H_shape: int,
        W_shape: int,
        beta: int = 1,
        lambda_spectral: float = 0.1,
        spatial_resolution: float | None = None,
    ) -> None:
        super(CRPSSpectralLoss, self).__init__()
        self.ignore_nans = ignore_nans
        self.H_shape = H_shape
        self.W_shape = W_shape
        self.beta = beta
        self.lambda_spectral = lambda_spectral
        if spatial_resolution is not None and spatial_resolution <= 0:
            raise ValueError("spatial_resolution must be > 0 when provided.")
        self.spatial_resolution = spatial_resolution
        # Whether _CRPS_pointwise drops NaN gridpoints (spatial term only)
        self.filter_nans = False

    def forward(
        self, target: torch.Tensor, output: torch.Tensor | list[torch.Tensor]
    ) -> torch.Tensor:
        """
        Compute the spatial plus spectral CRPS loss.

        Parameters
        ----------
        target : torch.Tensor
            Target data, shape (B, H*W), (B, M, H*W) or already spatial.

        output : torch.Tensor or list[torch.Tensor]
            Ensemble members, each with the same shape as the target. A
            single tensor is treated as a one-member ensemble.

        Returns
        -------
        torch.Tensor
            Scalar loss value.
        """
        if isinstance(output, torch.Tensor):
            output = [output]

        # Spatial CRPS
        self.filter_nans = True
        crps_field = self._CRPS_pointwise(target, output)

        # Spectral CRPS
        target_fft = self._FFT(target)[0]
        output_fft = self._FFT(output)
        crps_spectral = self._CRPS_pointwise(target_fft, output_fft)

        loss = crps_field + self.lambda_spectral * crps_spectral
        return loss

    def _CRPS_pointwise(
        self, target: torch.Tensor, output: list[torch.Tensor]
    ) -> torch.Tensor:
        """
        Compute the fair CRPS of an ensemble, averaged over all elements.

        Parameters
        ----------
        target : torch.Tensor
            Target data (real or complex).

        output : list[torch.Tensor]
            Ensemble members, each with the same shape as the target.

        Returns
        -------
        torch.Tensor
            Scalar CRPS value.

        Notes
        -----
        When both ``ignore_nans`` and ``filter_nans`` are set, gridpoints where
        the target is NaN are removed from the target and every member first.
        """
        if self.ignore_nans and self.filter_nans:
            nans_idx = torch.isnan(target)
            target = target[~nans_idx]
            output = [out[~nans_idx] for out in output]

        M = len(output)

        # Error between the target and each member
        first_term = 0.0
        for i in range(M):
            first_term += torch.abs(target - output[i]) ** self.beta
        first_term = first_term / M

        # Spread between all pairs of members (fair CRPS)
        if M > 1:
            second_term = 0.0
            for i in range(M):
                for j in range(M):
                    second_term += torch.abs(output[i] - output[j]) ** self.beta
            second_term = second_term / (2 * M * (M - 1))
        else:
            second_term = 0.0

        loss = torch.mean(first_term - second_term)
        return loss

    def _FFT(self, data: torch.Tensor | list[torch.Tensor]) -> list[torch.Tensor]:
        """
        Compute the 2-D real FFT of each field, optionally low-pass filtered.

        Parameters
        ----------
        data : torch.Tensor or list[torch.Tensor]
            A single tensor (the target) or a list of ensemble members, with
            shape (B, H*W), (B, M, H*W) or already spatial. NaNs are replaced
            by zero.

        Returns
        -------
        list[torch.Tensor]
            Complex FFT coefficients of each input, shape (..., H, W // 2 + 1).

        Notes
        -----
        Sets ``self.filter_nans`` to False, since NaNs cannot be filtered in
        the spectral domain.
        """
        self.filter_nans = False

        if isinstance(data, torch.Tensor):
            data = [torch.nan_to_num(data, nan=0.0)]
        else:
            data = [torch.nan_to_num(d, nan=0.0) for d in data]

        B = data[0].shape[0]
        if data[0].ndim == 3:
            M = data[0].shape[1]

        if data[0].ndim == 2:
            # (B, H*W) -> (B, H, W)
            data = [member.view(B, self.H_shape, self.W_shape) for member in data]
        elif data[0].ndim == 3:
            # (B, M, H*W) -> (B, M, H, W)
            data = [member.view(B, M, self.H_shape, self.W_shape) for member in data]

        data = [torch.fft.rfft2(member) for member in data]

        if self.spatial_resolution is not None:
            data = self._low_pass_filter(data)

        return data

    def _low_pass_filter(self, data: list[torch.Tensor]) -> list[torch.Tensor]:
        """
        Zero the Fourier coefficients above the Nyquist wavenumber.

        Parameters
        ----------
        data : list[torch.Tensor]
            Output of ``torch.fft.rfft2``, shape (..., H, W // 2 + 1).

        Returns
        -------
        list[torch.Tensor]
            Filtered coefficients, same shapes as the input.
        """
        k_nyquist = 2.0 * torch.pi / (2.0 * self.spatial_resolution)
        kx = (
            2.0
            * torch.pi
            * torch.fft.rfftfreq(self.W_shape, d=self.spatial_resolution)
        )
        ky = (
            2.0
            * torch.pi
            * torch.fft.fftfreq(self.H_shape, d=self.spatial_resolution)
        )
        k_radius = torch.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)
        low_pass_mask = k_radius <= k_nyquist
        low_pass_mask = low_pass_mask.to(device=data[0].device)
        return [member * low_pass_mask for member in data]
