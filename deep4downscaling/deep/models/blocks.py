# SPDX-License-Identifier: MIT

"""
Building blocks shared by the model architectures: padding helper, U-Net
convolution and upsampling blocks, and per-variable output activations.

Author: Jorge Baño-Medina
"""

from collections.abc import Mapping

import torch
import torch.nn as nn

from deep4downscaling.utils.general import get_func_from_string


def impute_padding(kernel_size: int, dilation: int = 1) -> int:
    """
    Compute the padding that keeps the spatial size of a stride-1 convolution.

    Parameters
    ----------
    kernel_size : int
        Size of the convolution kernel.

    dilation : int, optional
        Dilation rate of the convolution. By default 1.

    Returns
    -------
    int
        Padding value, ``dilation * (kernel_size - 1) // 2``.

    Notes
    -----
    The spatial size is only preserved exactly for odd kernel sizes.
    """
    return dilation * (kernel_size - 1) // 2


class UnitConv(nn.Module):
    """
    Two 2D convolutions, each followed by optional batch normalization and ReLU:
    conv => batch norm (optional) => ReLU (x2).

    Parameters
    ----------
    in_channels : int
        Number of input channels of the block.

    out_channels : int
        Number of output channels of both convolutions.

    kernel_size : int
        Kernel size of both convolutions.

    padding : int | str
        Padding of both convolutions, passed to ``nn.Conv2d``.

    batch_norm : bool
        Whether to apply batch normalization after each convolution.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        padding: int | str,
        batch_norm: bool,
    ) -> None:
        super().__init__()

        if batch_norm:
            self.conv = nn.Sequential(
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    padding=padding,
                ),
                nn.BatchNorm2d(num_features=out_channels),
                nn.ReLU(),
                nn.Conv2d(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    padding=padding,
                ),
                nn.BatchNorm2d(num_features=out_channels),
                nn.ReLU(),
            )
        else:
            self.conv = nn.Sequential(
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    padding=padding,
                ),
                nn.ReLU(),
                nn.Conv2d(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    padding=padding,
                ),
                nn.ReLU(),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the block.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, in_channels, H, W).

        Returns
        -------
        torch.Tensor
            Output tensor of shape (B, out_channels, H', W'), where H' and W'
            depend on ``padding``.
        """
        return self.conv(x)


class UpLayer(nn.Module):
    """
    Upsampling block that doubles the spatial resolution, either with a 2D
    transposed convolution or with nearest-neighbour upsampling followed by a
    2D convolution.

    Parameters
    ----------
    in_channels : int
        Number of input channels of the block.

    out_channels : int
        Number of output channels of the block.

    trans_conv : bool
        If True, use a transposed convolution (kernel size 2, stride 2).
        Otherwise, use nearest-neighbour upsampling (factor 2) followed by a
        convolution (kernel size 3, padding 1).
    """

    def __init__(self, in_channels: int, out_channels: int, trans_conv: bool) -> None:
        super().__init__()

        if trans_conv:
            self.layer_op = nn.ConvTranspose2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=2,
                stride=2,
            )
        else:
            self.layer_op = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="nearest"),
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=3,
                    padding=1,
                ),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the block.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, in_channels, H, W).

        Returns
        -------
        torch.Tensor
            Output tensor of shape (B, out_channels, 2 * H, 2 * W).
        """
        return self.layer_op(x)


def build_output_activations(
    output_activation: Mapping[str, dict] | None, num_output_vars: int
) -> tuple[nn.ModuleDict, dict[int, nn.Module]]:
    """
    Build the per-variable activations applied to the output channels of a model.

    Parameters
    ----------
    output_activation : Mapping[str, dict] | None
        Activation specification per output variable, as given in the recipe.
        Each value is a dict with the keys ``idx`` (output channel index),
        ``name`` (class or function name), and optionally ``module`` (module
        path, by default ``"torch.nn"``) and ``kwargs`` (keyword arguments used
        to instantiate it). If the resolved object is not an ``nn.Module``, it
        is called without arguments to build one. If None or empty, every
        channel uses the identity.

    num_output_vars : int
        Number of output channels. Each of them gets an ``nn.Identity`` unless
        ``output_activation`` overrides it.

    Returns
    -------
    nn.ModuleDict
        The activations from ``output_activation``, keyed by variable name, so
        they are registered as submodules of the model.

    dict[int, nn.Module]
        Activation to apply to each output channel, keyed by channel index.
    """
    activations = nn.ModuleDict()
    activation_map = {i: nn.Identity() for i in range(num_output_vars)}
    if not output_activation:
        return activations, activation_map

    for var_name, spec in output_activation.items():
        idx = spec["idx"]
        act_class = get_func_from_string(
            spec.get("module", "torch.nn"),
            spec["name"],
            kwargs=spec.get("kwargs", None),
        )
        act = act_class if isinstance(act_class, torch.nn.Module) else act_class()
        activations[var_name] = act
        activation_map[idx] = act

    return activations, activation_map


def apply_output_activations(
    x: torch.Tensor, activation_map: Mapping[int, nn.Module]
) -> torch.Tensor:
    """
    Apply a separate activation to each channel of a tensor.

    Parameters
    ----------
    x : torch.Tensor
        Tensor of shape (B, C, ...).

    activation_map : Mapping[int, nn.Module]
        Activation per channel index, as returned by
        :func:`build_output_activations`. Channels without an entry are left
        unchanged.

    Returns
    -------
    torch.Tensor
        Tensor of the same shape as ``x`` with the activations applied.
    """
    activated = []
    for idx in range(x.shape[1]):
        act = activation_map.get(idx, nn.Identity())
        activated.append(act(x[:, idx : idx + 1, ...]))
    return torch.cat(activated, dim=1)
