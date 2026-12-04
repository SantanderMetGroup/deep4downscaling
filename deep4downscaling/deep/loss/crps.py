# SPDX-License-Identifier: MIT

"""
Continuous Ranked Probability Score (CRPS) loss functions for ensemble
predictions, evaluated pointwise and, optionally, in the spectral domain.

Authors:
    Jose González-Abad
    Carlota García
"""

import torch
import torch.nn as nn

from deep4downscaling.deep.loss.layout import check_layout


class CRPSLoss(nn.Module):
    """
    Fair Continuous Ranked Probability Score (CRPS) of an ensemble. It can be
    computed over a target dataset with NaNs.

    For a target ``y`` and M members ``x_i`` the loss is::

        mean( 1/M * sum_i |y - x_i|^beta
              - 1/(2 M (M - 1)) * sum_i sum_j |x_i - x_j|^beta )

    This is the standard CRPS with the second (spread) term divided by
    ``2 M (M - 1)`` instead of ``2 M^2`` (fair CRPS). With one member the
    spread term is zero and the loss reduces to ``mean(|y - x_1|^beta)``.

    Parameters
    ----------
    ignore_nans : bool
        Whether to ignore the gridpoints where the target is NaN.

    beta : int, optional
        Exponent applied to the absolute differences. By default 1.

    Attributes
    ----------
    last_components : dict[str, torch.Tensor]
        Terms of the last call to ``forward``, as detached 0-d tensors on the
        device of the data: ``accuracy`` (mean of the first term) and
        ``spread`` (mean of the second term, zero with one member). Empty
        before the first call.
    """

    def __init__(self, ignore_nans: bool, beta: int = 1) -> None:
        super(CRPSLoss, self).__init__()
        self.ignore_nans = ignore_nans
        self.beta = beta
        self.last_components: dict[str, torch.Tensor] = {}

    def forward(self, target: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        """
        Compute the fair CRPS of the ensemble against the target.

        Parameters
        ----------
        target : torch.Tensor
            Target data, shape (B, V, GP).

        output : torch.Tensor
            Ensemble, shape (B, M, V, GP), with the M members on dimension 1.

        Returns
        -------
        torch.Tensor
            Scalar loss value.

        Raises
        ------
        TypeError
            If the output is not a tensor (e.g. a list of members).

        ValueError
            If the target or the output do not have these layouts, the
            output has no members, or B, V and GP of the output differ from
            those of the target.
        """
        _check_ensemble_layout(target, output)
        members = list(output.unbind(dim=1))

        if self.ignore_nans:
            target, members = _drop_nan_gridpoints(target, members)

        loss, accuracy, spread = _fair_crps(target, members, self.beta)

        self.last_components = {"accuracy": accuracy, "spread": spread}
        return loss


class CRPSSpectralLoss(nn.Module):
    """
    Fair Continuous Ranked Probability Score (CRPS) of an ensemble plus a
    spectral CRPS term. Following Nordhagen et al. (2025), the pointwise CRPS
    is combined with the CRPS of the 2-D real Fourier transform of the
    fields::

        loss = CRPS_field + lambda_spectral * CRPS_spectral

    Both terms are fair CRPS (see ``CRPSLoss``). In the spectral term the
    absolute differences are the moduli of the differences of the complex
    Fourier coefficients.

    Nordhagen, E. M., Haugen, H. H., Salihi, A. F. S., Ingstad, M. S.,
    Nipen, T. N., Seierstad, I. A., ... & Kristiansen, J. (2025).
    High-Resolution Probabilistic Data-Driven Weather Modeling with a
    Stretched-Grid. arXiv preprint arXiv:2511.23043.

    Parameters
    ----------
    ignore_nans : bool
        Whether to ignore the gridpoints where the target is NaN. This only
        applies to the pointwise CRPS: in the spectral term NaNs are always
        replaced by zero before the Fourier transform.

    H_shape : int
        Height of the predictand's spatial domain. The flattened gridpoint
        dimension is reshaped as (H_shape, W_shape) in row-major order, so
        H_shape and W_shape must match the order used when flattening the
        target (e.g., stack(gridpoint=('lat', 'lon')) implies
        H_shape=len(lat), W_shape=len(lon)).

    W_shape : int
        Width of the predictand's spatial domain. See H_shape.

    beta : int, optional
        Exponent applied to the absolute differences. By default 1.

    lambda_spectral : float, optional
        Weight of the spectral CRPS. By default 0.1.

    spatial_resolution : float or None, optional
        Spatial resolution of the predictand grid in km. When given, the
        Fourier coefficients whose radial wavenumber exceeds the Nyquist
        limit ``k_N = 2 * pi / (2 * spatial_resolution)`` are set to zero
        before the spectral CRPS. By default None (no filtering).

    Attributes
    ----------
    last_components : dict[str, torch.Tensor]
        Terms of the last call to ``forward``, as detached 0-d tensors on the
        device of the data: ``field_accuracy`` and ``field_spread`` (means of
        the first and second terms of the pointwise CRPS) and
        ``spectral_accuracy`` and ``spectral_spread`` (the same for the
        spectral CRPS). The spread entries are zero with one member. Empty
        before the first call.

    Raises
    ------
    ValueError
        If ``spatial_resolution`` is given and is not positive.

    Notes
    -----
    The fields are cast to float32 before the Fourier transform, because
    under mixed precision they can be half precision, which
    ``torch.fft.rfft2`` does not support for arbitrary sizes.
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
            raise ValueError(
                f"spatial_resolution must be > 0 when provided, got {spatial_resolution}."
            )
        self.spatial_resolution = spatial_resolution
        self.last_components: dict[str, torch.Tensor] = {}

        if spatial_resolution is None:
            low_pass_mask = None
        else:
            low_pass_mask = self._compute_low_pass_mask()
        self.register_buffer("_low_pass_mask", low_pass_mask, persistent=False)

    def forward(self, target: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        """
        Compute the pointwise plus spectral fair CRPS of the ensemble.

        Parameters
        ----------
        target : torch.Tensor
            Target data, shape (B, V, GP), with GP = H_shape * W_shape.

        output : torch.Tensor
            Ensemble, shape (B, M, V, GP), with the M members on dimension 1.

        Returns
        -------
        torch.Tensor
            Scalar loss value.

        Raises
        ------
        TypeError
            If the output is not a tensor (e.g. a list of members).

        ValueError
            If the target or the output do not have these layouts, the
            output has no members, B, V and GP of the output differ from
            those of the target, or GP differs from H_shape * W_shape.
        """
        _check_ensemble_layout(target, output)
        num_gridpoints = target.shape[-1]
        if num_gridpoints != self.H_shape * self.W_shape:
            raise ValueError(
                f"The number of gridpoints GP={num_gridpoints} of the target differs "
                f"from H_shape * W_shape = {self.H_shape} * {self.W_shape} = "
                f"{self.H_shape * self.W_shape}."
            )
        members = list(output.unbind(dim=1))

        # Pointwise CRPS
        field_target, field_members = target, members
        if self.ignore_nans:
            field_target, field_members = _drop_nan_gridpoints(target, members)
        crps_field, field_accuracy, field_spread = _fair_crps(
            field_target, field_members, self.beta
        )

        # Spectral CRPS
        target_fft = self._spectrum(target)
        members_fft = [self._spectrum(member) for member in members]
        crps_spectral, spectral_accuracy, spectral_spread = _fair_crps(
            target_fft, members_fft, self.beta
        )

        loss = crps_field + self.lambda_spectral * crps_spectral

        self.last_components = {
            "field_accuracy": field_accuracy,
            "field_spread": field_spread,
            "spectral_accuracy": spectral_accuracy,
            "spectral_spread": spectral_spread,
        }
        return loss

    def _spectrum(self, field: torch.Tensor) -> torch.Tensor:
        """
        Compute the 2-D real Fourier transform of a flattened field,
        low-pass filtered when ``spatial_resolution`` is set.

        Parameters
        ----------
        field : torch.Tensor
            Field of shape (B, V, GP). NaNs are replaced by zero and the
            values are cast to float32.

        Returns
        -------
        torch.Tensor
            Complex Fourier coefficients, shape (B, V, H_shape, W_shape // 2 + 1).
        """
        field = torch.nan_to_num(field, nan=0.0)
        field = field.float()

        # (B, V, GP) -> (B, V, H, W)
        field = field.reshape(*field.shape[:-1], self.H_shape, self.W_shape)

        spectrum = torch.fft.rfft2(field)

        if self._low_pass_mask is not None:
            spectrum = spectrum * self._low_pass_mask.to(device=spectrum.device)

        return spectrum

    def _compute_low_pass_mask(self) -> torch.Tensor:
        """
        Mask of the Fourier coefficients whose radial wavenumber does not
        exceed the Nyquist limit ``k_N = 2 * pi / (2 * spatial_resolution)``.

        Returns
        -------
        torch.Tensor
            Boolean mask of shape (H_shape, W_shape // 2 + 1), matching the
            output of ``torch.fft.rfft2``.
        """
        k_nyquist = 2.0 * torch.pi / (2.0 * self.spatial_resolution)
        kx = 2.0 * torch.pi * torch.fft.rfftfreq(self.W_shape, d=self.spatial_resolution)
        ky = 2.0 * torch.pi * torch.fft.fftfreq(self.H_shape, d=self.spatial_resolution)
        k_radius = torch.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)
        return k_radius <= k_nyquist


def _check_ensemble_layout(target: torch.Tensor, output: torch.Tensor) -> None:
    """
    Check that the target is (B, V, GP) and the ensemble (B, M, V, GP), with
    at least one member and B, V and GP equal in both.

    Parameters
    ----------
    target : torch.Tensor
        Target data.

    output : torch.Tensor
        Ensemble with the members on dimension 1.

    Returns
    -------
    None

    Raises
    ------
    TypeError
        If the output is not a tensor (e.g. a list of members).

    ValueError
        If any of these conditions does not hold.
    """
    if not isinstance(output, torch.Tensor):
        raise TypeError(
            f"The output must be a tensor of layout (B, M, V, GP), got "
            f"{type(output).__name__}. Stack the members with "
            f"torch.stack(members, dim=1)."
        )
    check_layout(target, "(B, V, GP)", "target")
    check_layout(output, "(B, M, V, GP)", "output")
    if output.shape[1] < 1:
        raise ValueError(
            f"The output must have at least one ensemble member (M >= 1 in "
            f"output.shape[1]), got shape {tuple(output.shape)}."
        )
    if output.shape[0] != target.shape[0] or output.shape[2:] != target.shape[1:]:
        raise ValueError(
            f"The output (B, M, V, GP) must have the B, V and GP of the target "
            f"{tuple(target.shape)}, got shape {tuple(output.shape)}."
        )


def _drop_nan_gridpoints(
    target: torch.Tensor, members: list[torch.Tensor]
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """
    Remove the gridpoints where the target is NaN from the target and from
    every member.

    Parameters
    ----------
    target : torch.Tensor
        Target data, shape (B, V, GP).

    members : list[torch.Tensor]
        Ensemble members, each with the shape of the target.

    Returns
    -------
    tuple[torch.Tensor, list[torch.Tensor]]
        The target values that are not NaN, shape (N,), and the values of
        each member at the same positions.
    """
    nans_idx = torch.isnan(target)
    target = target[~nans_idx]
    members = [member[~nans_idx] for member in members]
    return target, members


def _fair_crps(
    target: torch.Tensor, members: list[torch.Tensor], beta: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute the fair CRPS of an ensemble, averaged over all elements.

    Parameters
    ----------
    target : torch.Tensor
        Target data (real or complex).

    members : list[torch.Tensor]
        Ensemble members (at least one), each with the shape of the target.

    beta : int
        Exponent applied to the absolute differences.

    Returns
    -------
    loss : torch.Tensor
        Scalar fair CRPS, ``mean(first_term - second_term)``.

    accuracy : torch.Tensor
        Detached 0-d tensor, mean of the first term
        ``1/M * sum_i |y - x_i|^beta``.

    spread : torch.Tensor
        Detached 0-d tensor, mean of the second term
        ``1/(2 M (M - 1)) * sum_i sum_j |x_i - x_j|^beta``, zero when M = 1.

    Notes
    -----
    The sums run over every member and every ordered pair of members, in
    this order, so that the result is the same, to the last bit, as in
    deep4downscaling v1.
    """
    M = len(members)

    # Error between the target and each member
    first_term = 0.0
    for i in range(M):
        first_term += torch.abs(target - members[i]) ** beta
    first_term = first_term / M

    # Difference between all pairs of members (fair CRPS)
    if M > 1:
        second_term = 0.0
        for i in range(M):
            for j in range(M):
                second_term += torch.abs(members[i] - members[j]) ** beta
        second_term = second_term / (2 * M * (M - 1))
    else:
        second_term = 0.0

    loss = torch.mean(first_term - second_term)

    accuracy = torch.mean(first_term.detach())
    if M > 1:
        spread = torch.mean(second_term.detach())
    else:
        spread = torch.zeros((), dtype=accuracy.dtype, device=accuracy.device)

    return loss, accuracy, spread
