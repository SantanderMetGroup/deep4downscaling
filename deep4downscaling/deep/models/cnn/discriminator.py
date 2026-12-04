# SPDX-License-Identifier: MIT

"""
DeepESD-based discriminator for conditional GANs: scores whether a
high-resolution field is real given the predictors.

Authors: Alfonso Hernanz, Jose González-Abad
"""

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F

from deep4downscaling.deep.models.blocks import impute_padding


class DeepESDDiscriminator(torch.nn.Module):
    """
    Discriminator of a DeepESD-based conditional GAN. It receives a pair of
    predictors ``x`` and a high-resolution field ``y`` and returns the logit of
    the probability that ``y`` is real.

    The predictors go through three convolutional layers (as in DeepESD); the
    flattened feature maps are concatenated with the flattened field and passed
    through three fully connected layers (256, 64 and 1 units). Every layer but
    the last is followed by a LeakyReLU with slope 0.2.

    Parameters
    ----------
    x_shape : Sequence[int]
        Shape of the predictors without the batch dimension, (C, H, W).

    y_shape : Sequence[int]
        Shape of the predictand without the batch dimension, (V, H, W) for
        gridded data or (V, GP) for a list of gridpoints. The field is given
        to ``forward`` flat, (B, V, GP).

    filters : Sequence[int] | None, optional
        Number of filters of the three convolutional layers. Only the first
        three values are used. By default ``[50, 25, 25]``.

    kernel_size : int, optional
        Kernel size of the convolutional layers. The padding keeps the spatial
        size. By default 3.

    Raises
    ------
    ValueError
        If the shapes or ``filters`` are not valid.

    Notes
    -----
    The output is a logit, with no final sigmoid, to be used with a loss that
    applies it, such as ``torch.nn.BCEWithLogitsLoss``. ``torch.sigmoid`` of
    the output gives the probability returned by ``DeepESD_Discriminator`` in
    deep4downscaling v1, whose checkpoints load into this class (same layer
    names and creation order).
    """

    def __init__(
        self,
        x_shape: Sequence[int],
        y_shape: Sequence[int],
        filters: Sequence[int] | None = None,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()

        if filters is None:
            filters = [50, 25, 25]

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

        num_input_vars, H, W = x_shape
        self.num_output_vars, *self.spatial = y_shape
        self.num_gridpoints = math.prod(self.spatial)

        self.x_shape = x_shape
        self.y_shape = y_shape
        self.filters = filters
        self.kernel_size = kernel_size
        self.negative_slope = 0.2

        # Convolutional layers
        self.conv_1 = torch.nn.Conv2d(
            in_channels=num_input_vars,
            out_channels=filters[0],
            kernel_size=kernel_size,
            padding=impute_padding(kernel_size, dilation=1),
        )

        self.conv_2 = torch.nn.Conv2d(
            in_channels=filters[0],
            out_channels=filters[1],
            kernel_size=kernel_size,
            padding=impute_padding(kernel_size, dilation=1),
        )

        self.conv_3 = torch.nn.Conv2d(
            in_channels=filters[1],
            out_channels=filters[2],
            kernel_size=kernel_size,
            padding=impute_padding(kernel_size, dilation=1),
        )

        # Fully connected layers
        features_x = filters[2] * H * W
        features_y = self.num_output_vars * self.num_gridpoints
        self.fc1 = torch.nn.Linear(in_features=features_x + features_y, out_features=256)
        self.fc2 = torch.nn.Linear(in_features=256, out_features=64)
        self.fc3 = torch.nn.Linear(in_features=64, out_features=1)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Score a pair of predictors and high-resolution field.

        Parameters
        ----------
        x : torch.Tensor
            Predictors of shape (B, C, H, W).

        y : torch.Tensor
            High-resolution field (real or generated) of shape (B, V, GP).

        Returns
        -------
        torch.Tensor
            Logits of shape (B, 1).
        """
        # Convolutional layers
        x = self.conv_1(x)
        x = F.leaky_relu(x, negative_slope=self.negative_slope)

        x = self.conv_2(x)
        x = F.leaky_relu(x, negative_slope=self.negative_slope)

        x = self.conv_3(x)
        x = F.leaky_relu(x, negative_slope=self.negative_slope)

        x = torch.flatten(x, start_dim=1)

        # Fully connected layers
        # (B, V, GP) -> (B, V * GP)
        y = torch.flatten(y, start_dim=1)
        xy = torch.cat((x, y), dim=1)

        xy = self.fc1(xy)
        xy = F.leaky_relu(xy, negative_slope=self.negative_slope)

        xy = self.fc2(xy)
        xy = F.leaky_relu(xy, negative_slope=self.negative_slope)

        logits = self.fc3(xy)

        return logits
