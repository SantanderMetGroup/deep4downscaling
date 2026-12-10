# SPDX-License-Identifier: MIT

"""
DownViT: Vision Transformer for statistical downscaling, deterministic or
stochastic (noise injected in the encoder), with an optional forcing input.

Authors: Jose González-Abad, Carlota García Fernández
"""

import math
from collections.abc import Sequence

import torch
import torch.nn as nn

from deep4downscaling.deep.models.blocks import (
    apply_output_activations,
    build_output_activations,
)
from deep4downscaling.deep.models.vit.blocks import (
    CNNBlock,
    MultiHeadAttention,
    NoiseEmbedding,
    PixelShuffleDecoder,
    TransformerBlock,
    TransformerBlockCLN,
    TransformerBlockConcat,
)

_DECODERS = ("pixelshuffle", "linear")
_NOISE_INJECTIONS = (None, "cln", "concat")
_NOISE_MODES = ("patch", "global")


class DownViT(nn.Module):
    """
    Vision Transformer for statistical downscaling.

    The predictors are split into patches, embedded as tokens and processed by
    a transformer encoder. The tokens are then reshaped into a coarse grid,
    refined by a residual CNN block and decoded to the high-resolution grid of
    the predictand, either with a PixelShuffle decoder or with a per-token
    linear decoder.

    With ``noise_injection`` set, Gaussian noise is drawn in every forward pass
    and the model returns one member of an ensemble per call, to be trained
    with an ensemble loss such as the CRPS. Two mechanisms are available:

    - ``"cln"``: one noise sample is embedded and conditions every transformer
      block through conditional layer normalization (Lang et al., 2024).
    - ``"concat"``: raw noise channels are concatenated to the predictors
      before the patch embedding, to the tokens at each transformer block, and
      to the coarse grid before the CNN block (as in ``NoisyDeepESD``).

    Lang, S., Alexe, M., Clare, M. C., Roberts, C., Adewoyin, R., Bouallègue,
    Z. B., et al. (2024). AIFS-CRPS: ensemble forecasting using a model trained
    with a loss function based on the continuous ranked probability score.
    arXiv preprint arXiv:2412.15832.

    Parameters
    ----------
    x_shape : Sequence[int]
        Shape of the predictors without the batch dimension, (C, H, W). H and
        W must be divisible by ``patch_size``.

    y_shape : Sequence[int]
        Shape of the predictand without the batch dimension, (V, H, W) for a
        grid or (V, GP) for a list of gridpoints. With (V, GP) the grid is
        assumed square, so GP must be a perfect square. The output grid must
        be the token grid upscaled by the same integer factor ``scale`` in both
        directions. The output of the model is always flat, (B, V, GP).

    patch_size : int
        Size of the square patches of the predictors embedded as tokens.

    dim : int
        Dimension of the token embeddings. Must be divisible by ``num_heads``.

    depth : int
        Number of transformer blocks.

    num_heads : int
        Number of attention heads in each transformer block.

    mlp_dim : int
        Hidden dimension of the MLP in each transformer block.

    dropout : float, optional
        Dropout probability of the embeddings, the attention and the MLPs.
        By default 0.0.

    dropout_inference : float, optional
        Dropout probability of the same layers in evaluation mode (validation
        and inference), independent of ``dropout``. By default 0.0.

    decoder : str, optional
        Decoder from the token grid to the high-resolution grid. By default
        ``"pixelshuffle"``.

        - ``"pixelshuffle"``: x2 PixelShuffle stages followed by convolutions
          at full resolution, which see across patch borders and remove the
          seams of independent per-token decoding. ``scale`` must be a power
          of 2.
        - ``"linear"``: each token is decoded independently into a
          ``scale x scale`` patch by a linear layer, and the patches are
          folded back into the grid. It can produce seams at the patch
          borders.

    noise_injection : str | None, optional
        Noise injection mechanism: None (deterministic model), ``"cln"`` or
        ``"concat"`` (see above). By default None.

    noise_channels : int | None, optional
        Number of channels of each noise sample. Required (and greater than 0)
        when ``noise_injection`` is set; ignored otherwise. By default None.

    noise_dim : int | None, optional
        Dimension of the noise embedding. Required when
        ``noise_injection="cln"``; ignored otherwise. By default None.

    noise_mode : str, optional
        ``"patch"`` draws a different noise value for every token or grid
        cell (spatially varying); ``"global"`` draws one value per sample and
        channel and shares it across space. Only used when ``noise_injection``
        is set. By default ``"patch"``.

    f_shape : Sequence[int] | None, optional
        Shape of the forcing input without the batch dimension, (C_f, GP) or
        (C_f, H, W), on the predictand grid (e.g. orography). If given, each
        forcing patch of ``C_f x scale x scale`` values (the area of one token
        on the output grid) is projected by a linear layer to ``dim`` and added
        to the tokens after the transformer. By default None (no forcing).

    output_activation : dict | None, optional
        Per-variable activations of the output, see
        :func:`deep4downscaling.deep.models.blocks.build_output_activations`.
        By default None (identity for every variable).

    Raises
    ------
    ValueError
        If the shapes or options are not valid, or are not compatible with
        each other.

    Notes
    -----
    The attribute ``stochastic_forward`` is True when ``noise_injection`` is
    set or ``dropout_inference`` is greater than 0: the downscaler then calls
    ``forward`` once per ensemble member and the ensemble trainer calls it once
    per member and batch.

    The layers keep the names and creation order of the ``ViT`` and
    ``NoisyViT`` models of deep4downscaling v1, so their checkpoints load into
    this class (the forcing embedding keeps the v1 name
    ``orography_embedding``).
    """

    def __init__(
        self,
        x_shape: Sequence[int],
        y_shape: Sequence[int],
        patch_size: int,
        dim: int,
        depth: int,
        num_heads: int,
        mlp_dim: int,
        dropout: float = 0.0,
        dropout_inference: float = 0.0,
        decoder: str = "pixelshuffle",
        noise_injection: str | None = None,
        noise_channels: int | None = None,
        noise_dim: int | None = None,
        noise_mode: str = "patch",
        f_shape: Sequence[int] | None = None,
        output_activation: dict | None = None,
    ) -> None:
        super().__init__()

        if len(x_shape) != 3:
            raise ValueError("X must have a dimension of length 3: (C, H, W)")
        _validate_options(decoder, noise_injection, noise_channels, noise_dim, noise_mode)

        num_input_vars, H_in, W_in = x_shape
        if H_in % patch_size != 0 or W_in % patch_size != 0:
            raise ValueError(
                f"The spatial size of the predictors ({H_in}, {W_in}) must be "
                f"divisible by patch_size={patch_size}"
            )

        self.x_shape = x_shape
        self.y_shape = y_shape
        self.patch_size = patch_size
        self.dim = dim
        self.depth = depth
        self.num_heads = num_heads
        self.mlp_dim = mlp_dim
        self.dropout = dropout
        self.dropout_inference = dropout_inference
        self.decoder_type = decoder
        self.noise_injection = noise_injection
        self.noise_channels = noise_channels
        self.noise_dim = noise_dim
        self.noise_mode = noise_mode
        self.f_shape = f_shape
        self.stochastic_forward = noise_injection is not None or dropout_inference > 0

        # Token grid, output grid and upscaling factor
        self.num_output_vars = y_shape[0]
        self.H_tokens = H_in // patch_size
        self.W_tokens = W_in // patch_size
        self.num_patches = self.H_tokens * self.W_tokens
        self.H_out, self.W_out = _output_grid(y_shape)
        self.scale = self.H_out // self.H_tokens
        if (
            self.scale * self.H_tokens != self.H_out
            or self.scale * self.W_tokens != self.W_out
        ):
            raise ValueError(
                f"The output grid ({self.H_out}, {self.W_out}) must be the token "
                f"grid ({self.H_tokens}, {self.W_tokens}) upscaled by the same "
                "integer factor in both directions"
            )

        # Forcing patch embedding
        if f_shape is not None:
            if len(f_shape) < 2 or math.prod(f_shape[1:]) != self.H_out * self.W_out:
                raise ValueError(
                    "f_shape must be (C_f, GP) or (C_f, H, W) on the predictand grid "
                    f"of {self.H_out * self.W_out} gridpoints, got {tuple(f_shape)}"
                )
            self.num_forcing_channels = f_shape[0]
            self.orography_embedding = nn.Linear(
                in_features=self.num_forcing_channels * self.scale * self.scale,
                out_features=dim,
            )

        # Patch embedding
        patch_in_channels = num_input_vars
        if noise_injection == "concat":
            patch_in_channels += noise_channels
        self.patch_embedding = nn.Conv2d(
            in_channels=patch_in_channels,
            out_channels=dim,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.pos_embedding = nn.Parameter(torch.randn(1, self.num_patches, dim))
        self.dropout_emb = nn.Dropout(p=dropout)

        # Transformer
        if noise_injection == "cln":
            self.noise_embedding = NoiseEmbedding(
                noise_channels=noise_channels, noise_dim=noise_dim
            )
            self.transformer_blocks = nn.ModuleList([
                TransformerBlockCLN(
                    dim=dim,
                    num_heads=num_heads,
                    mlp_dim=mlp_dim,
                    noise_dim=noise_dim,
                    dropout=dropout,
                )
                for _ in range(depth)
            ])
        elif noise_injection == "concat":
            self.transformer_blocks = nn.ModuleList([
                TransformerBlockConcat(
                    dim=dim,
                    num_heads=num_heads,
                    mlp_dim=mlp_dim,
                    noise_channels=noise_channels,
                    dropout=dropout,
                )
                for _ in range(depth)
            ])
            self.noise_proj = nn.Conv2d(
                in_channels=dim + noise_channels, out_channels=dim, kernel_size=1
            )
        else:
            self.transformer_blocks = nn.ModuleList([
                TransformerBlock(
                    dim=dim, num_heads=num_heads, mlp_dim=mlp_dim, dropout=dropout
                )
                for _ in range(depth)
            ])
        self.norm = nn.LayerNorm(normalized_shape=dim)

        # Pre-decoder CNN block
        self.cnn_block = CNNBlock(dim=dim)

        # Decoder
        if decoder == "pixelshuffle":
            self.decoder = PixelShuffleDecoder(
                dim=dim, scale=self.scale, out_channels=self.num_output_vars
            )
        else:
            self.kernel_size = self.scale
            self.token_decoder = nn.Linear(
                in_features=dim, out_features=self.num_output_vars * self.kernel_size**2
            )
            self.fold = nn.Fold(
                output_size=(self.H_out, self.W_out),
                kernel_size=self.kernel_size,
                stride=self.scale,
            )

        # Per-variable output activations
        self.output_activation, self._activation_map = build_output_activations(
            output_activation, self.num_output_vars
        )

    def forward(self, x: torch.Tensor, f: torch.Tensor | None = None) -> torch.Tensor:
        """
        Compute the downscaled prediction (one ensemble member when noise is
        injected).

        Parameters
        ----------
        x : torch.Tensor
            Predictors of shape (B, C, H, W).

        f : torch.Tensor | None, optional
            Forcing of shape (B, *f_shape), e.g. (B, C_f, GP). Ignored if None
            or if the model was built without ``f_shape``. By default None.

        Returns
        -------
        torch.Tensor
            Flat prediction of shape (B, V, GP), with GP = H_out * W_out in
            row-major order.
        """
        B = x.shape[0]

        # Encoder
        if self.noise_injection == "cln":
            x = self._encode_cln(x)
        elif self.noise_injection == "concat":
            x = self._encode_concat(x)
        else:
            x = self._encode(x)

        # Forcing
        if (f is not None) and (self.f_shape is not None):
            x = x + self._embed_forcing(f)

        # Pre-decoder CNN block
        # (B, num_patches, dim) -> (B, dim, H_tokens, W_tokens)
        x = x.transpose(1, 2).view(B, self.dim, self.H_tokens, self.W_tokens)
        if self.noise_injection == "concat":
            z = self._grid_noise(B, self.H_tokens, self.W_tokens, x.device)
            x = torch.cat((x, z), dim=1)
            x = self.noise_proj(x)
        x = self.cnn_block(x)

        # Decoder: (B, V, H_out, W_out)
        x = self._decode(x)

        # (B, V, H_out, W_out) -> (B, V, GP)
        x = x.view(B, self.num_output_vars, -1)
        x = apply_output_activations(x, self._activation_map)

        return x

    def train(self, mode: bool = True) -> "DownViT":
        """
        Set the training or evaluation mode and the dropout probability of
        that mode: ``dropout`` in training, ``dropout_inference`` in
        evaluation.

        Parameters
        ----------
        mode : bool, optional
            True for training mode, False for evaluation mode (``eval()``).
            By default True.

        Returns
        -------
        DownViT
            The model itself.
        """
        super().train(mode)
        p = self.dropout if mode else self.dropout_inference
        for module in self.modules():
            if isinstance(module, nn.Dropout):
                module.p = p
                module.training = True
            elif isinstance(module, MultiHeadAttention):
                module.attn_dropout = p
                module.training = True
        return self

    def _embed_patches(self, x: torch.Tensor) -> torch.Tensor:
        """
        Embed the patches of the predictors as tokens with positional
        embeddings.

        Parameters
        ----------
        x : torch.Tensor
            Predictors (and noise channels, with ``"concat"``) of shape
            (B, C, H, W).

        Returns
        -------
        torch.Tensor
            Tokens of shape (B, num_patches, dim).
        """
        x = self.patch_embedding(x)
        # (B, dim, H_tokens, W_tokens) -> (B, num_patches, dim)
        x = x.flatten(2).transpose(1, 2)

        x = x + self.pos_embedding
        x = self.dropout_emb(x)
        return x

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Deterministic encoder: patch embedding and transformer blocks.

        Parameters
        ----------
        x : torch.Tensor
            Predictors of shape (B, C, H, W).

        Returns
        -------
        torch.Tensor
            Normalized tokens of shape (B, num_patches, dim).
        """
        x = self._embed_patches(x)
        for block in self.transformer_blocks:
            x = block(x)
        x = self.norm(x)
        return x

    def _encode_cln(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encoder conditioned on one embedded noise sample through conditional
        layer normalization.

        Parameters
        ----------
        x : torch.Tensor
            Predictors of shape (B, C, H, W).

        Returns
        -------
        torch.Tensor
            Normalized tokens of shape (B, num_patches, dim).
        """
        z = self._token_noise(x.shape[0], x.device)
        z = self.noise_embedding(z)

        x = self._embed_patches(x)
        for block in self.transformer_blocks:
            x = block(x, z)
        x = self.norm(x)
        return x

    def _encode_concat(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encoder with noise channels concatenated to the predictors and, with a
        new sample each time, to the tokens at every transformer block.

        Parameters
        ----------
        x : torch.Tensor
            Predictors of shape (B, C, H, W).

        Returns
        -------
        torch.Tensor
            Normalized tokens of shape (B, num_patches, dim).
        """
        B, _, H, W = x.shape
        z = self._grid_noise(B, H, W, x.device)
        x = torch.cat((x, z), dim=1)

        x = self._embed_patches(x)
        for block in self.transformer_blocks:
            z = self._token_noise(B, x.device)
            x = block(x, z)
        x = self.norm(x)
        return x

    def _token_noise(self, B: int, device: torch.device) -> torch.Tensor:
        """
        Draw Gaussian noise for the tokens.

        Parameters
        ----------
        B : int
            Batch size.

        device : torch.device
            Device of the noise.

        Returns
        -------
        torch.Tensor
            Noise of shape (B, num_patches, noise_channels), different for
            every token with ``noise_mode="patch"`` and shared by all the
            tokens of a sample with ``noise_mode="global"``.
        """
        if self.noise_mode == "patch":
            return torch.randn(B, self.num_patches, self.noise_channels, device=device)
        z = torch.randn(B, 1, self.noise_channels, device=device)
        return z.expand(-1, self.num_patches, -1)

    def _grid_noise(self, B: int, H: int, W: int, device: torch.device) -> torch.Tensor:
        """
        Draw Gaussian noise channels for a grid.

        Parameters
        ----------
        B : int
            Batch size.

        H, W : int
            Spatial size of the grid.

        device : torch.device
            Device of the noise.

        Returns
        -------
        torch.Tensor
            Noise of shape (B, noise_channels, H, W), different for every
            cell with ``noise_mode="patch"`` and constant in space with
            ``noise_mode="global"``.
        """
        if self.noise_mode == "patch":
            return torch.randn(B, self.noise_channels, H, W, device=device)
        z = torch.randn(B, self.noise_channels, 1, 1, device=device)
        return z.expand(-1, -1, H, W)

    def _embed_forcing(self, f: torch.Tensor) -> torch.Tensor:
        """
        Project the forcing patch under each token to the token dimension.

        Parameters
        ----------
        f : torch.Tensor
            Forcing of shape (B, C_f, GP) or (B, C_f, H_out, W_out).

        Returns
        -------
        torch.Tensor
            Forcing features of shape (B, num_patches, dim).
        """
        B = f.shape[0]
        C_f, scale = self.num_forcing_channels, self.scale

        # (B, C_f, GP) -> (B, C_f, H_tokens, scale, W_tokens, scale)
        f = f.reshape(B, C_f, self.H_tokens, scale, self.W_tokens, scale)
        # -> (B, H_tokens, W_tokens, C_f, scale, scale)
        f = f.permute(0, 2, 4, 1, 3, 5)
        # -> (B, num_patches, C_f * scale * scale)
        f = f.reshape(B, self.num_patches, C_f * scale * scale)

        return self.orography_embedding(f)

    def _decode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Decode the token grid to the high-resolution grid.

        Parameters
        ----------
        x : torch.Tensor
            Token grid of shape (B, dim, H_tokens, W_tokens).

        Returns
        -------
        torch.Tensor
            Output of shape (B, V, H_out, W_out).
        """
        if self.decoder_type == "pixelshuffle":
            return self.decoder(x)

        B = x.shape[0]
        V, K = self.num_output_vars, self.kernel_size

        # (B, dim, H_tokens, W_tokens) -> (B, num_patches, dim)
        x = x.view(B, self.dim, self.num_patches).transpose(1, 2)
        # (B, num_patches, V * K**2)
        x = self.token_decoder(x)

        # Fold the patches of each variable back into the grid
        # (B, num_patches, V * K**2) -> (B * V, K**2, num_patches)
        x = x.transpose(1, 2)
        x = x.reshape(B * V, K**2, self.num_patches)
        # (B * V, 1, H_out, W_out) -> (B, V, H_out, W_out)
        x = self.fold(x)
        x = x.view(B, V, self.H_out, self.W_out)
        return x


def _validate_options(
    decoder: str,
    noise_injection: str | None,
    noise_channels: int | None,
    noise_dim: int | None,
    noise_mode: str,
) -> None:
    """
    Check the decoder and noise options of ``DownViT``.

    Parameters
    ----------
    decoder : str
        Decoder name.

    noise_injection : str | None
        Noise injection mechanism.

    noise_channels : int | None
        Number of noise channels.

    noise_dim : int | None
        Dimension of the noise embedding.

    noise_mode : str
        Spatial structure of the noise.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If an option has an unknown value, or a noise option required by
        ``noise_injection`` is missing.
    """
    if decoder not in _DECODERS:
        raise ValueError(f"decoder must be one of {_DECODERS}, got {decoder!r}")
    if noise_injection not in _NOISE_INJECTIONS:
        raise ValueError(
            f"noise_injection must be one of {_NOISE_INJECTIONS}, got {noise_injection!r}"
        )
    if noise_mode not in _NOISE_MODES:
        raise ValueError(f"noise_mode must be one of {_NOISE_MODES}, got {noise_mode!r}")
    if noise_injection is not None and (noise_channels is None or noise_channels < 1):
        raise ValueError(
            f"noise_injection={noise_injection!r} requires noise_channels > 0, "
            f"got {noise_channels}"
        )
    if noise_injection == "cln" and (noise_dim is None or noise_dim < 1):
        raise ValueError(
            f"noise_injection='cln' requires noise_dim > 0, got {noise_dim}"
        )


def _output_grid(y_shape: Sequence[int]) -> tuple[int, int]:
    """
    Spatial size of the predictand grid.

    Parameters
    ----------
    y_shape : Sequence[int]
        (V, H, W) for a grid, or (V, GP) for a square grid given as
        gridpoints.

    Returns
    -------
    tuple[int, int]
        (H_out, W_out).

    Raises
    ------
    ValueError
        If ``y_shape`` has another length, or GP is not a perfect square.
    """
    if len(y_shape) == 3:
        return y_shape[1], y_shape[2]
    if len(y_shape) != 2:
        raise ValueError(
            "Y must have a dimension of length 3: (V, H, W) or length 2: (V, GP)"
        )

    num_gridpoints = y_shape[1]
    side = math.isqrt(num_gridpoints)
    if side * side != num_gridpoints:
        raise ValueError(
            "With y_shape (V, GP) the output grid is assumed square, so GP must be "
            f"a perfect square, got GP={num_gridpoints}"
        )
    return side, side
