# SPDX-License-Identifier: MIT

"""
SMHI convolutional network for statistical downscaling: dilated convolutions
with learnable maps, pixel-shuffle upscaling and bilinear interpolation to the
target grid.

Author: Jorge Baño-Medina
"""

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from deep4production.deep.models.blocks import (
    apply_output_activations,
    build_output_activations,
    impute_padding,
)


class SMHICNN(nn.Module):
    """
    CNN for statistical downscaling following the SMHI design: a stack of
    dilated convolution blocks with learnable maps at the input resolution,
    pixel-shuffle blocks that increase the resolution, and a bilinear
    interpolation to the target grid.

    The number of output channels and the output format depend on
    ``loss_function_name``:

    - ``"NLLGaussianLoss"``: 2 * C_out channels, split into the mean and the
      log-variance.
    - ``"NLLBerGammaLoss"``: 3 channels, the probability of occurrence ``p``
      (passed through a sigmoid) and the log-shape and log-scale of the gamma
      distribution. C_out should be 1 (e.g. precipitation).
    - Any other value (or None): C_out channels that go through the
      per-variable activations of ``output_activation``.

    Fuentes-Franco, R., Krus, K., Ivanov, M., Koenigk, T., Wang, F., and
    Aldama-Campino, A.: Pan-European high-resolution downscaling using deep
    learning, Journal of Geophysical Research: Machine Learning and Computation,
    2(4), e2025JH000630, https://doi.org/10.1029/2025JH000630, 2025.

    Parameters
    ----------
    x_shape : Sequence[int]
        Shape of the predictors without the batch dimension, (C_in, H_in, W_in).

    y_shape : Sequence[int]
        Shape of the predictand without the batch dimension, (C_out, H_out,
        W_out). The bilinear interpolation needs two spatial dimensions.

    base_channels : int, optional
        Number of channels of the convolution blocks. By default 50.

    kernel_size : int, optional
        Kernel size of the convolutions. By default 3.

    dilation_rates : Sequence[int] | None, optional
        Dilation rate of each convolution block. By default ``[1, 2, 4, 8, 16]``.

    dilated_layer_indices : Sequence[int] | None, optional
        One entry per convolution block; must have the same length as
        ``dilation_rates``. Block ``k`` uses the dilation rate at the position
        of the first occurrence of ``dilated_layer_indices[k]``. By default
        ``[1, 2, 3, 4, 5]``.

    pixel_shuffle_blocks : int, optional
        Number of pixel-shuffle blocks. By default 2.

    pixel_shuffle_upscale_factor : int, optional
        Upscale factor of each pixel-shuffle block. By default 2.

    num_pre_maps : int, optional
        Number of learnable pre-maps of the convolution blocks and of every
        pixel-shuffle block except the last. By default 10.

    use_post_map_on_last : bool, optional
        Passed as ``use_post_map`` to every pixel-shuffle block. By default True.

    loss_function_name : str | None, optional
        Name of the loss function, which selects the output format (see above).
        By default None.

    output_activation : dict | None, optional
        Per-variable activations of the deterministic output, see
        :func:`deep4production.deep.models.blocks.build_output_activations`.
        By default None (identity for every variable).
    """

    def __init__(
        self,
        x_shape: Sequence[int],
        y_shape: Sequence[int],
        *,
        base_channels: int = 50,
        kernel_size: int = 3,
        dilation_rates: Sequence[int] | None = None,
        dilated_layer_indices: Sequence[int] | None = None,
        pixel_shuffle_blocks: int = 2,
        pixel_shuffle_upscale_factor: int = 2,
        num_pre_maps: int = 10,
        use_post_map_on_last: bool = True,
        loss_function_name: str | None = None,
        output_activation: dict | None = None,
    ) -> None:
        super().__init__()

        if dilation_rates is None:
            dilation_rates = [1, 2, 4, 8, 16]
        if dilated_layer_indices is None:
            dilated_layer_indices = [1, 2, 3, 4, 5]

        if len(dilated_layer_indices) != len(dilation_rates):
            raise ValueError(
                "dilated_layer_indices and dilation_rates must have the same "
                f"length, got {len(dilated_layer_indices)} and {len(dilation_rates)}"
            )
        if len(x_shape) != 3:
            raise ValueError("X must have a dimension of length 3: (C, H, W)")
        if len(y_shape) < 2:
            raise ValueError(
                "Y must have a dimension of length 3: (C, H, W) or length 2: (C, GP)"
            )

        C_in, H_in, W_in = x_shape
        C_out, *spatial_dims_out = y_shape
        self.C_out = C_out
        self.spatial_dims_out = spatial_dims_out

        self.x_shape = x_shape
        self.y_shape = y_shape
        self.base_channels = base_channels
        self.kernel_size = kernel_size
        self.dilation_rates = dilation_rates
        self.dilated_layer_indices = dilated_layer_indices
        self.pixel_shuffle_blocks = pixel_shuffle_blocks
        self.pixel_shuffle_upscale_factor = pixel_shuffle_upscale_factor
        self.num_pre_maps = num_pre_maps
        self.use_post_map_on_last = use_post_map_on_last
        self.loss_function_name = loss_function_name

        C_out_params = C_out
        if loss_function_name == "NLLGaussianLoss":
            C_out_params = C_out * 2  # mean and log-variance
        elif loss_function_name == "NLLBerGammaLoss":
            C_out_params = 3  # p, log-shape and log-scale

        # Dilated convolution blocks
        self.conv_blocks = nn.ModuleList()
        in_ch = C_in
        for i in dilated_layer_indices:
            dilation = dilation_rates[dilated_layer_indices.index(i)]
            conv = ConvWithLearnableMapsBlock(
                in_channels=in_ch,
                out_channels=base_channels,
                img_shape=(H_in, W_in),
                kernel_size=kernel_size,
                dilation=dilation,
                num_pre_maps=num_pre_maps,
            )
            self.conv_blocks.append(conv)
            in_ch = base_channels

        # Pixel-shuffle blocks; the last one outputs the C_out_params channels
        self.ps_blocks = nn.ModuleList()
        H_ps = H_in
        W_ps = W_in
        npm = num_pre_maps
        out_ch = base_channels * (pixel_shuffle_upscale_factor**2)
        for i in range(pixel_shuffle_blocks):
            if (i + 1) == pixel_shuffle_blocks:
                npm = C_out_params * (pixel_shuffle_upscale_factor**2)
                out_ch = C_out_params * (pixel_shuffle_upscale_factor**2)
            ps_block = PixelShuffleBlock(
                in_channels=base_channels,
                out_channels=out_ch,
                img_shape=(H_ps, W_ps),
                kernel_size=kernel_size,
                upscale_factor=pixel_shuffle_upscale_factor,
                num_pre_maps=npm,
                use_post_map=use_post_map_on_last,
            )
            self.ps_blocks.append(ps_block)
            H_ps *= pixel_shuffle_upscale_factor
            W_ps *= pixel_shuffle_upscale_factor

        # Per-variable activations of the deterministic output
        self.output_activation, self._activation_map = build_output_activations(
            output_activation, self.C_out
        )

    def forward(self, x: torch.Tensor, f: torch.Tensor | None = None) -> torch.Tensor:
        """
        Compute the downscaled prediction.

        Parameters
        ----------
        x : torch.Tensor
            Predictors of shape (B, C_in, H_in, W_in).

        f : torch.Tensor, optional
            Forcings. This model does not use them; the argument exists because
            the trainer and the downscaler call every model as ``model(x, f)``.
            By default None.

        Returns
        -------
        torch.Tensor
            With ``"NLLGaussianLoss"``, shape (B, C_out, 2, H_out, W_out)
            holding the mean and log-variance along dim 2. With
            ``"NLLBerGammaLoss"``, shape (B, 3, H_out, W_out) holding ``p``,
            log-shape and log-scale along dim 1. Otherwise, shape
            (B, C_out, H_out, W_out).
        """
        B = x.shape[0]

        # Dilated convolution blocks
        for block in self.conv_blocks:
            x = block(x)

        # Pixel-shuffle upscaling
        for ps_block in self.ps_blocks:
            x = ps_block(x)

        # Interpolation to the target grid
        x = F.interpolate(
            x, size=tuple(self.spatial_dims_out), mode="bilinear", align_corners=False
        )

        # Output layers
        if self.loss_function_name == "NLLGaussianLoss":
            mean = x[:, : self.C_out, ...]
            # (B, C_out, H_out, W_out) -> (B, C_out, 1, H_out, W_out)
            mean = mean.view(B, self.C_out, 1, *self.spatial_dims_out)
            log_var = x[:, self.C_out :, ...]
            log_var = log_var.view(B, self.C_out, 1, *self.spatial_dims_out)
            out = torch.cat((mean, log_var), dim=2)
        elif self.loss_function_name == "NLLBerGammaLoss":
            p = x[:, 0, ...]
            # (B, H_out, W_out) -> (B, 1, H_out, W_out)
            p = p.view(B, 1, *self.spatial_dims_out)
            p = torch.sigmoid(p)
            log_shape = x[:, 1, ...]
            log_shape = log_shape.view(B, 1, *self.spatial_dims_out)
            log_scale = x[:, 2, ...]
            log_scale = log_scale.view(B, 1, *self.spatial_dims_out)
            out = torch.cat((p, log_shape, log_scale), dim=1)
        else:
            out = apply_output_activations(x, self._activation_map)

        return out


class ConvWithLearnableMapsBlock(nn.Module):
    """
    Convolution block with a learnable map added after batch normalization:
    conv => batch norm => + 1x1 conv(learnable pre-maps) => ReLU => batch norm.

    Parameters
    ----------
    in_channels : int
        Number of input channels.

    out_channels : int
        Number of output channels.

    img_shape : tuple[int, int]
        Spatial shape (H, W) of the input, used for the learnable pre-maps.

    kernel_size : int, optional
        Kernel size of the main convolution. The padding keeps the spatial
        size. By default 3.

    dilation : int, optional
        Dilation rate of the main convolution. By default 1.

    num_pre_maps : int, optional
        Number of learnable pre-maps, projected to ``out_channels`` with a 1x1
        convolution. By default 10.

    Notes
    -----
    The same batch normalization layer (``bn``) is applied twice, before and
    after the activation.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        img_shape: tuple[int, int],
        kernel_size: int = 3,
        dilation: int = 1,
        num_pre_maps: int = 10,
    ) -> None:
        super().__init__()
        padding = impute_padding(kernel_size, dilation)

        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
        )

        # Learnable maps
        self.pre_maps = nn.Parameter(
            torch.zeros(1, num_pre_maps, img_shape[0], img_shape[1])
        )
        self.pre_conv = nn.Conv2d(
            in_channels=num_pre_maps, out_channels=out_channels, kernel_size=1
        )

        self.bn = nn.BatchNorm2d(num_features=out_channels)
        self.act = nn.ReLU(inplace=True)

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
            Output tensor of shape (B, out_channels, H, W).
        """
        x = self.conv(x)
        x = self.bn(x)

        maps = self.pre_conv(self.pre_maps)
        x = x + maps

        x = self.act(x)
        x = self.bn(x)
        return x


class PixelShuffleBlock(nn.Module):
    """
    Pixel-shuffle upscaling block with learnable maps:
    conv => batch norm => pixel shuffle => + learnable map => ReLU => batch norm.

    Parameters
    ----------
    in_channels : int
        Number of input channels.

    out_channels : int
        Number of channels of the convolution. The pixel shuffle divides them by
        ``upscale_factor ** 2``.

    img_shape : tuple[int, int]
        Spatial shape (H, W) of the input. The learnable maps have shape
        (H * upscale_factor, W * upscale_factor).

    kernel_size : int, optional
        Kernel size of the convolution. The padding keeps the spatial size.
        By default 3.

    upscale_factor : int, optional
        Upscale factor of the pixel shuffle. By default 2.

    num_pre_maps : int, optional
        Number of learnable pre-maps, projected to the output channels with a
        1x1 convolution. Only used if ``use_post_map`` is False. By default 10.

    use_post_map : bool, optional
        If True, add one learnable map per output channel directly. Otherwise,
        add the 1x1 projection of ``num_pre_maps`` learnable pre-maps. By
        default False.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        img_shape: tuple[int, int],
        kernel_size: int = 3,
        upscale_factor: int = 2,
        num_pre_maps: int = 10,
        use_post_map: bool = False,
    ) -> None:
        super().__init__()
        padding = impute_padding(kernel_size, dilation=1)

        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=padding,
        )
        self.pixel_shuffle = nn.PixelShuffle(upscale_factor)

        # Learnable maps
        self.use_post_map = use_post_map
        if self.use_post_map:
            self.post_maps = nn.Parameter(
                torch.zeros(
                    1,
                    out_channels // (upscale_factor**2),
                    img_shape[0] * upscale_factor,
                    img_shape[1] * upscale_factor,
                )
            )
        else:
            self.pre_maps = nn.Parameter(
                torch.zeros(
                    1,
                    num_pre_maps,
                    img_shape[0] * upscale_factor,
                    img_shape[1] * upscale_factor,
                )
            )
            self.pre_conv = nn.Conv2d(
                in_channels=num_pre_maps,
                out_channels=out_channels // (upscale_factor**2),
                kernel_size=1,
            )

        self.bn_1 = nn.BatchNorm2d(num_features=out_channels)
        self.bn_2 = nn.BatchNorm2d(num_features=out_channels // (upscale_factor**2))
        self.act = nn.ReLU(inplace=True)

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
            Output tensor of shape (B, out_channels // upscale_factor**2,
            H * upscale_factor, W * upscale_factor).
        """
        x = self.conv(x)
        x = self.bn_1(x)

        # (B, C * r**2, H, W) -> (B, C, H * r, W * r)
        x = self.pixel_shuffle(x)

        if self.use_post_map:
            x = x + self.post_maps
        else:
            maps = self.pre_conv(self.pre_maps)
            x = x + maps

        x = self.act(x)
        x = self.bn_2(x)
        return x
