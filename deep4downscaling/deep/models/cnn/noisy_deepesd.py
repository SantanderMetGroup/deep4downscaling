# SPDX-License-Identifier: MIT

"""
NoisyDeepESD: stochastic variant of DeepESD that injects Gaussian noise
channels before each convolutional layer and returns one ensemble member per
forward pass.

Authors: Jose González-Abad, Carlota García
"""

import math
from collections.abc import Sequence

import torch

from deep4downscaling.deep.models.blocks import (
    apply_output_activations,
    build_output_activations,
    impute_padding,
)


class NoisyDeepESD(torch.nn.Module):
    """
    Stochastic DeepESD: three convolutional layers followed by a fully
    connected output layer, with Gaussian noise channels concatenated to the
    input of each convolution.

    The number of noise channels decreases through the network:

    - before ``conv_1``: ``noise_channels``;
    - before ``conv_2``: ``noise_channels - ceil(0.3 * noise_channels)``;
    - before ``conv_3``: ``noise_channels - ceil(0.6 * noise_channels)``.

    New noise is drawn in every forward pass, so each call returns one member
    of an ensemble. The model is meant to be trained with an ensemble loss such
    as the CRPS.

    Parameters
    ----------
    x_shape : Sequence[int]
        Shape of the predictors without the batch dimension, (C, H, W).

    y_shape : Sequence[int]
        Shape of the predictand without the batch dimension, (V, H, W) for
        gridded data or (V, GP) for a list of gridpoints. It only describes
        the predictand: the output of the model is always flat, (B, V, GP).

    noise_channels : int
        Number of noise channels concatenated to the predictors. Must be
        greater than 0.

    filters : Sequence[int] | None, optional
        Number of filters of the three convolutional layers. Only the first
        three values are used. By default ``[50, 25, 10]``.

    kernel_size : int, optional
        Kernel size of the convolutional layers. The padding keeps the spatial
        size. By default 3.

    output_activation : dict | None, optional
        Per-variable activations of the output, see
        :func:`deep4downscaling.deep.models.blocks.build_output_activations`.
        By default None (identity for every variable).

    Raises
    ------
    ValueError
        If the shapes, ``filters`` or ``noise_channels`` are not valid.

    Notes
    -----
    The class attribute ``stochastic_forward`` is True: the downscaler calls
    ``forward`` once per ensemble member and the ensemble trainer calls it once
    per member and batch.

    The model has no forcing input. The layers keep the names and creation
    order of ``NoisyDeepESD`` in deep4downscaling v1, so its checkpoints load
    into this class.
    """

    stochastic_forward = True

    def __init__(
        self,
        x_shape: Sequence[int],
        y_shape: Sequence[int],
        noise_channels: int,
        filters: Sequence[int] | None = None,
        kernel_size: int = 3,
        output_activation: dict | None = None,
    ) -> None:
        super().__init__()

        if filters is None:
            filters = [50, 25, 10]

        if len(x_shape) != 3:
            raise ValueError("X must have a dimension of length 3: (C, H, W)")
        if len(y_shape) < 2:
            raise ValueError(
                "Y must have a dimension of length 3: (C, H, W) or length 2: (C, GP)"
            )
        if len(filters) < 3:
            raise ValueError(
                f"filters must have at least 3 values, got {len(filters)}"
            )
        if noise_channels <= 0:
            raise ValueError(
                f"noise_channels must be greater than 0, got {noise_channels}"
            )

        num_input_vars, H, W = x_shape
        self.num_output_vars, *self.spatial = y_shape
        self.num_gridpoints = math.prod(self.spatial)

        self.x_shape = x_shape
        self.y_shape = y_shape
        self.noise_channels = noise_channels
        self.filters = filters
        self.kernel_size = kernel_size

        # Convolutional layers, each fed with its own noise channels
        self.conv_1 = torch.nn.Conv2d(
            in_channels=num_input_vars + noise_channels,
            out_channels=filters[0],
            kernel_size=kernel_size,
            padding=impute_padding(kernel_size, dilation=1),
        )

        self.num_noise_channels_2 = noise_channels - math.ceil(0.3 * noise_channels)
        self.conv_2 = torch.nn.Conv2d(
            in_channels=filters[0] + self.num_noise_channels_2,
            out_channels=filters[1],
            kernel_size=kernel_size,
            padding=impute_padding(kernel_size, dilation=1),
        )

        self.num_noise_channels_3 = noise_channels - math.ceil(0.6 * noise_channels)
        self.conv_3 = torch.nn.Conv2d(
            in_channels=filters[1] + self.num_noise_channels_3,
            out_channels=filters[2],
            kernel_size=kernel_size,
            padding=impute_padding(kernel_size, dilation=1),
        )

        # Output layer
        self.out = torch.nn.Linear(
            in_features=filters[2] * H * W,
            out_features=self.num_output_vars * self.num_gridpoints,
        )

        # Per-variable output activations
        self.output_activation, self._activation_map = build_output_activations(
            output_activation, self.num_output_vars
        )

    def forward(self, x: torch.Tensor, f: torch.Tensor | None = None) -> torch.Tensor:
        """
        Compute one ensemble member of the downscaled prediction.

        Parameters
        ----------
        x : torch.Tensor
            Predictors of shape (B, C, H, W).

        f : torch.Tensor | None, optional
            Forcing. Accepted so the model can be called as ``model(x, f)``,
            but ignored: the model has no forcing input. By default None.

        Returns
        -------
        torch.Tensor
            Flat prediction of shape (B, V, GP), with GP = H * W for a gridded
            predictand.
        """
        B = x.size(0)

        # Convolutional layers
        noise_1 = torch.randn(B, self.noise_channels, x.shape[2], x.shape[3], device=x.device)
        x = torch.cat((x, noise_1), dim=1)
        x = self.conv_1(x)
        x = torch.relu(x)

        noise_2 = torch.randn(
            B, self.num_noise_channels_2, x.shape[2], x.shape[3], device=x.device
        )
        x = torch.cat((x, noise_2), dim=1)
        x = self.conv_2(x)
        x = torch.relu(x)

        noise_3 = torch.randn(
            B, self.num_noise_channels_3, x.shape[2], x.shape[3], device=x.device
        )
        x = torch.cat((x, noise_3), dim=1)
        x = self.conv_3(x)
        x = torch.relu(x)

        x = torch.flatten(x, start_dim=1)

        # Output layer
        x = self.out(x)
        # (B, V * GP) -> (B, V, GP)
        x = x.view(B, self.num_output_vars, self.num_gridpoints)
        x = apply_output_activations(x, self._activation_map)

        return x
