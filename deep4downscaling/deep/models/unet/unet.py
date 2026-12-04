# SPDX-License-Identifier: MIT

"""
U-Net encoder-decoder for statistical downscaling, with optional extra
upsampling stages and deterministic or distributional output heads.

Author: Jorge Baño-Medina
"""

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from deep4downscaling.deep.models.blocks import (
    UnitConv,
    UpLayer,
    apply_output_activations,
    build_output_activations,
)


class UNet(torch.nn.Module):
    """
    U-Net for statistical downscaling: four encoder levels, three decoder levels
    with skip connections, ``num_final_res_increases`` extra upsampling stages
    that increase the resolution beyond that of the (padded) input, and 1x1
    convolutional output layers.

    The output head depends on ``loss_function_name``:

    - ``"NLLGaussianLoss"``: two 1x1 convolutions for the mean and the
      log-variance of each predictand variable.
    - ``"NLLBerGammaLoss"``: three 1x1 convolutions with one channel each for
      the probability of occurrence ``p`` (passed through a sigmoid) and the
      log-shape and log-scale of the gamma distribution.
    - Any other value (or None): one 1x1 convolution whose output channels go
      through the per-variable activations of ``output_activation``.

    González-Abad, J., and Gutiérrez, J. M.: Are deep learning methods suitable
    for downscaling global climate projections? An intercomparison for
    temperature and precipitation over Spain, Artificial Intelligence for the
    Earth Systems, 4(4), 240121, 2025.

    Parameters
    ----------
    x_shape : Sequence[int]
        Shape of the predictors without the batch dimension, (C, H, W).

    y_shape : Sequence[int]
        Shape of the predictand without the batch dimension, (V, H, W). The
        last layer of the network must have this spatial size; the output of
        the model is flat, (B, V, GP) with GP = H * W.

    input_padding : Sequence[int]
        Padding applied to the predictors with ``torch.nn.functional.pad``
        before the encoder, (left, right, top, bottom) for the last two
        dimensions.

    kernel_size : int
        Kernel size of the convolutions in the ``UnitConv`` blocks.

    padding : int | str
        Padding of the convolutions in the ``UnitConv`` blocks.

    batch_norm : bool
        Whether the ``UnitConv`` blocks use batch normalization.

    trans_conv : bool
        If True, the ``UpLayer`` blocks use transposed convolutions; otherwise,
        nearest-neighbour upsampling followed by a convolution.

    num_final_res_increases : int
        Number of extra upsampling stages (``UpLayer`` + ``UnitConv``, each
        doubling the resolution) after the decoder.

    base_channels : int, optional
        Number of channels of the first encoder level; level ``k`` has
        ``base_channels * 2**(k - 1)``. By default 64.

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
        input_padding: Sequence[int],
        kernel_size: int,
        padding: int | str,
        batch_norm: bool,
        trans_conv: bool,
        num_final_res_increases: int,
        base_channels: int = 64,
        loss_function_name: str | None = None,
        output_activation: dict | None = None,
    ) -> None:
        super().__init__()

        if len(x_shape) != 3:
            raise ValueError("X must have a dimension of length 3: (C, H, W)")
        if len(y_shape) != 3:
            raise ValueError("Y must have a dimension of length 3: (C, H, W)")

        self.num_input_vars = x_shape[0]
        self.num_output_vars, *self.spatial = y_shape

        self.x_shape = x_shape
        self.y_shape = y_shape
        self.loss_function_name = loss_function_name
        self.input_padding = input_padding
        self.kernel_size = int(kernel_size)
        self.padding = padding
        self.batch_norm = batch_norm
        self.trans_conv = trans_conv
        self.num_final_res_increases = num_final_res_increases
        self.base_channels = base_channels

        # Encoder
        self.down_conv_1 = UnitConv(
            in_channels=self.num_input_vars,
            out_channels=base_channels,
            kernel_size=self.kernel_size,
            padding=self.padding,
            batch_norm=self.batch_norm,
        )
        self.maxpool_1 = nn.MaxPool2d((2, 2))

        self.down_conv_2 = UnitConv(
            in_channels=base_channels,
            out_channels=base_channels * 2,
            kernel_size=self.kernel_size,
            padding=self.padding,
            batch_norm=self.batch_norm,
        )
        self.maxpool_2 = nn.MaxPool2d((2, 2))

        self.down_conv_3 = UnitConv(
            in_channels=base_channels * 2,
            out_channels=base_channels * 4,
            kernel_size=self.kernel_size,
            padding=self.padding,
            batch_norm=self.batch_norm,
        )
        self.maxpool_3 = nn.MaxPool2d((2, 2))

        self.down_conv_4 = UnitConv(
            in_channels=base_channels * 4,
            out_channels=base_channels * 8,
            kernel_size=self.kernel_size,
            padding=self.padding,
            batch_norm=self.batch_norm,
        )
        self.maxpool_4 = nn.MaxPool2d((2, 2))

        # Decoder
        self.trans_conv_1 = UpLayer(
            in_channels=base_channels * 8,
            out_channels=base_channels * 4,
            trans_conv=self.trans_conv,
        )
        self.up_conv_1 = UnitConv(
            in_channels=base_channels * 8,
            out_channels=base_channels * 4,
            kernel_size=self.kernel_size,
            padding=self.padding,
            batch_norm=self.batch_norm,
        )

        self.trans_conv_2 = UpLayer(
            in_channels=base_channels * 4,
            out_channels=base_channels * 2,
            trans_conv=self.trans_conv,
        )
        self.up_conv_2 = UnitConv(
            in_channels=base_channels * 4,
            out_channels=base_channels * 2,
            kernel_size=self.kernel_size,
            padding=self.padding,
            batch_norm=self.batch_norm,
        )

        self.trans_conv_3 = UpLayer(
            in_channels=base_channels * 2,
            out_channels=base_channels,
            trans_conv=self.trans_conv,
        )
        self.up_conv_3 = UnitConv(
            in_channels=base_channels * 2,
            out_channels=base_channels,
            kernel_size=self.kernel_size,
            padding=self.padding,
            batch_norm=self.batch_norm,
        )

        # Final upsampling stages: trans_conv_4, up_conv_4, trans_conv_5, ...
        for i in range(self.num_final_res_increases):
            setattr(
                self,
                f"trans_conv_{i + 4}",
                UpLayer(
                    in_channels=base_channels,
                    out_channels=base_channels,
                    trans_conv=self.trans_conv,
                ),
            )
            setattr(
                self,
                f"up_conv_{i + 4}",
                UnitConv(
                    in_channels=base_channels,
                    out_channels=base_channels,
                    kernel_size=self.kernel_size,
                    padding=self.padding,
                    batch_norm=self.batch_norm,
                ),
            )

        # Output layers
        if self.loss_function_name == "NLLGaussianLoss":
            self.out_mean = nn.Conv2d(
                in_channels=base_channels,
                out_channels=self.num_output_vars,
                kernel_size=1,
            )
            self.out_log_var = nn.Conv2d(
                in_channels=base_channels,
                out_channels=self.num_output_vars,
                kernel_size=1,
            )
        elif self.loss_function_name == "NLLBerGammaLoss":
            self.p = nn.Conv2d(in_channels=base_channels, out_channels=1, kernel_size=1)
            self.log_shape = nn.Conv2d(
                in_channels=base_channels, out_channels=1, kernel_size=1
            )
            self.log_scale = nn.Conv2d(
                in_channels=base_channels, out_channels=1, kernel_size=1
            )
        else:
            self.out = nn.Conv2d(
                in_channels=base_channels,
                out_channels=self.num_output_vars,
                kernel_size=1,
            )

        # Per-variable activations of the deterministic head
        self.output_activation, self._activation_map = build_output_activations(
            output_activation, self.num_output_vars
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
            Flat prediction, with V variables and GP = H * W gridpoints. With
            ``"NLLGaussianLoss"``, shape (B, V, 2, GP) holding the mean and
            log-variance along dim 2. With ``"NLLBerGammaLoss"``, shape
            (B, 1, 3, GP) holding ``p``, log-shape and log-scale along dim 2.
            Otherwise, shape (B, V, GP).
        """
        x = F.pad(x, self.input_padding)

        # Encoder
        x1 = self.down_conv_1(x)
        x1_maxpool = self.maxpool_1(x1)

        x2 = self.down_conv_2(x1_maxpool)
        x2_maxpool = self.maxpool_2(x2)

        x3 = self.down_conv_3(x2_maxpool)
        x3_maxpool = self.maxpool_3(x3)

        x4 = self.down_conv_4(x3_maxpool)

        # Decoder
        x5 = self.trans_conv_1(x4)
        x5 = torch.cat([x5, x3], dim=1)
        x5 = self.up_conv_1(x5)

        x6 = self.trans_conv_2(x5)
        x6 = torch.cat([x6, x2], dim=1)
        x6 = self.up_conv_2(x6)

        x7 = self.trans_conv_3(x6)
        x7 = torch.cat([x7, x1], dim=1)
        x7 = self.up_conv_3(x7)

        # Final upsampling stages
        x_out = x7
        for i in range(self.num_final_res_increases):
            trans_conv = getattr(self, f"trans_conv_{i + 4}")
            up_conv = getattr(self, f"up_conv_{i + 4}")
            x_out = trans_conv(x_out)
            x_out = up_conv(x_out)

        # Output layers
        if self.loss_function_name == "NLLGaussianLoss":
            mean = self.out_mean(x_out)
            # (B, V, H, W) -> (B, V, 1, GP)
            mean = mean.flatten(start_dim=2)
            mean = mean.unsqueeze(dim=2)
            log_var = self.out_log_var(x_out)
            log_var = log_var.flatten(start_dim=2)
            log_var = log_var.unsqueeze(dim=2)
            # (B, V, 2, GP)
            out = torch.cat((mean, log_var), dim=2)
        elif self.loss_function_name == "NLLBerGammaLoss":
            p = self.p(x_out)
            # (B, 1, H, W) -> (B, 1, 1, GP)
            p = p.flatten(start_dim=2)
            p = p.unsqueeze(dim=2)
            p = torch.sigmoid(p)
            log_shape = self.log_shape(x_out)
            log_shape = log_shape.flatten(start_dim=2)
            log_shape = log_shape.unsqueeze(dim=2)
            log_scale = self.log_scale(x_out)
            log_scale = log_scale.flatten(start_dim=2)
            log_scale = log_scale.unsqueeze(dim=2)
            # (B, 1, 3, GP)
            out = torch.cat((p, log_shape, log_scale), dim=2)
        else:
            out = self.out(x_out)
            out = apply_output_activations(out, self._activation_map)
            # (B, V, H, W) -> (B, V, GP)
            out = out.flatten(start_dim=2)

        return out
