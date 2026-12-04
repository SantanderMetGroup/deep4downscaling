# SPDX-License-Identifier: MIT

"""
DeepESD convolutional network for statistical downscaling, with optional
forcing input and deterministic or distributional output heads.

Author: Jorge Baño-Medina
"""

import math
from collections.abc import Sequence

import numpy as np
import torch

from deep4downscaling.deep.models.blocks import (
    apply_output_activations,
    build_output_activations,
    impute_padding,
)


class DeepESD(torch.nn.Module):
    """
    DeepESD model: three convolutional layers followed by fully connected
    output layers that map the flattened feature maps to the predictand grid.

    The output head depends on ``loss_function_name``:

    - ``"NLLGaussianLoss"``: two linear layers for the mean and the log-variance.
    - ``"NLLBerGammaLoss"``: three linear layers for the probability of
      occurrence ``p`` (passed through a sigmoid) and the log-shape and
      log-scale of the gamma distribution.
    - Any other value (or None): one linear layer whose output channels go
      through the per-variable activations of ``output_activation``.

    Baño-Medina, J., Manzanas, R., Cimadevilla, E., Fernández, J., González-Abad,
    J., Cofiño, A. S., and Gutiérrez, J. M.: Downscaling multi-model climate
    projection ensembles with deep learning (DeepESD): contribution to CORDEX
    EUR-44, Geosci. Model Dev., 15, 6747–6758,
    https://doi.org/10.5194/gmd-15-6747-2022, 2022.

    Parameters
    ----------
    x_shape : Sequence[int]
        Shape of the predictors without the batch dimension, (C, H, W).

    y_shape : Sequence[int]
        Shape of the predictand without the batch dimension, (C, H, W) for
        gridded data or (C, GP) for a list of gridpoints.

    f_shape : Sequence[int] | None, optional
        Shape of the forcing input without the batch dimension. If given, the
        flattened forcing is mapped by a linear layer to the size of the
        flattened feature maps and added to them before the output layers.
        By default None (no forcing).

    filters : Sequence[int] | None, optional
        Number of filters of the three convolutional layers. Only the first
        three values are used for the convolutions. By default ``[50, 25, 10]``.

    kernel_size : int, optional
        Kernel size of the convolutional layers. The padding keeps the spatial
        size. By default 3.

    loss_function_name : str | None, optional
        Name of the loss function, which selects the output head (see above).
        By default None.

    output_activation : dict | None, optional
        Per-variable activations of the deterministic head, see
        :func:`deep4downscaling.deep.models.blocks.build_output_activations`.
        By default None (identity for every variable).
    """

    def __init__(
        self,
        x_shape: Sequence[int],
        y_shape: Sequence[int],
        f_shape: Sequence[int] | None = None,
        filters: Sequence[int] | None = None,
        kernel_size: int = 3,
        loss_function_name: str | None = None,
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
        if loss_function_name == "NLLBerGammaLoss" and y_shape[0] != 1:
            raise ValueError(
                "NLLBerGammaLoss requires a single predictand variable, "
                f"got y_shape={tuple(y_shape)}"
            )

        num_input_vars, H, W = x_shape
        self.num_output_vars, *self.spatial = y_shape

        self.x_shape = x_shape
        self.y_shape = y_shape
        self.filters = filters
        self.kernel_size = kernel_size
        self.loss_function_name = loss_function_name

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

        # Forcing
        self.f_shape = f_shape
        if f_shape is not None:
            input_forcing_features = int(np.prod(f_shape))
            flatten_features = H * W * filters[-1]
            self.mlp_forcing = torch.nn.Linear(
                in_features=input_forcing_features, out_features=flatten_features
            )

        # Output layers
        number_neurons_last_hidden = filters[2] * H * W
        number_neurons_output = self.num_output_vars * math.prod(self.spatial)
        if self.loss_function_name == "NLLGaussianLoss":
            self.out_mean = torch.nn.Linear(
                in_features=number_neurons_last_hidden,
                out_features=number_neurons_output,
            )
            self.out_log_var = torch.nn.Linear(
                in_features=number_neurons_last_hidden,
                out_features=number_neurons_output,
            )
        elif self.loss_function_name == "NLLBerGammaLoss":
            self.p = torch.nn.Linear(
                in_features=number_neurons_last_hidden,
                out_features=number_neurons_output,
            )
            self.log_shape = torch.nn.Linear(
                in_features=number_neurons_last_hidden,
                out_features=number_neurons_output,
            )
            self.log_scale = torch.nn.Linear(
                in_features=number_neurons_last_hidden,
                out_features=number_neurons_output,
            )
        else:
            self.out = torch.nn.Linear(
                in_features=number_neurons_last_hidden,
                out_features=number_neurons_output,
            )

        # Per-variable activations of the deterministic head
        self.output_activation, self._activation_map = build_output_activations(
            output_activation, self.num_output_vars
        )

    def forward(self, x: torch.Tensor, f: torch.Tensor | None) -> torch.Tensor:
        """
        Compute the downscaled prediction.

        Parameters
        ----------
        x : torch.Tensor
            Predictors of shape (B, C_in, H, W).

        f : torch.Tensor | None
            Forcing of shape (B, *f_shape). Ignored if None or if the model was
            built without ``f_shape``.

        Returns
        -------
        torch.Tensor
            With ``"NLLGaussianLoss"``, shape (B, C, 2, *spatial) holding the
            mean and log-variance along dim 2. With ``"NLLBerGammaLoss"``,
            shape (B, 3, *spatial) holding ``p``, log-shape and log-scale along
            dim 1. Otherwise, shape (B, C, *spatial).
        """
        B = x.size(0)

        # Convolutional layers
        x = self.conv_1(x)
        x = torch.relu(x)

        x = self.conv_2(x)
        x = torch.relu(x)

        x = self.conv_3(x)
        x = torch.relu(x)

        x = torch.flatten(x, start_dim=1)

        # Forcing
        if (f is not None) and (self.f_shape is not None):
            f = torch.flatten(f, start_dim=1)
            f = self.mlp_forcing(f)
            x = x + f

        # Output layers
        if self.loss_function_name == "NLLGaussianLoss":
            mean = self.out_mean(x)
            # (B, C * prod(spatial)) -> (B, C, 1, *spatial)
            mean = mean.view(B, self.num_output_vars, 1, *self.spatial)
            log_var = self.out_log_var(x)
            log_var = log_var.view(B, self.num_output_vars, 1, *self.spatial)
            out = torch.cat((mean, log_var), dim=2)
        elif self.loss_function_name == "NLLBerGammaLoss":
            p = self.p(x)
            # (B, prod(spatial)) -> (B, 1, *spatial)
            p = p.view(B, 1, *self.spatial)
            p = torch.sigmoid(p)
            log_shape = self.log_shape(x)
            log_shape = log_shape.view(B, 1, *self.spatial)
            log_scale = self.log_scale(x)
            log_scale = log_scale.view(B, 1, *self.spatial)
            out = torch.cat((p, log_shape, log_scale), dim=1)
        else:
            x = self.out(x)
            # (B, C * prod(spatial)) -> (B, C, *spatial)
            x = x.view(B, self.num_output_vars, *self.spatial)
            out = apply_output_activations(x, self._activation_map)

        return out
