# SPDX-License-Identifier: MIT

"""
Building blocks of the Vision Transformer downscaling model (DownViT): multi-head
self-attention, transformer encoder blocks (plain, conditioned on noise through
conditional layer normalization, and conditioned on noise through concatenation),
the noise embedding, the pre-decoder CNN block and the PixelShuffle decoder.

Authors: Jose González-Abad, Carlota García Fernández
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """
    Multi-head self-attention, computed with
    ``torch.nn.functional.scaled_dot_product_attention``.

    Parameters
    ----------
    dim : int
        Dimension of the token embeddings. Must be divisible by ``num_heads``.

    num_heads : int
        Number of attention heads.

    dropout : float, optional
        Dropout probability on the attention weights, only applied in training
        mode. By default 0.0.

    Raises
    ------
    ValueError
        If ``dim`` is not divisible by ``num_heads``.
    """

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()

        if dim % num_heads != 0:
            raise ValueError(
                f"dim must be divisible by num_heads, got dim={dim} and "
                f"num_heads={num_heads}"
            )

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.qkv_proj = nn.Linear(in_features=dim, out_features=3 * dim)
        self.out_proj = nn.Linear(in_features=dim, out_features=dim)
        self.attn_dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply self-attention to a sequence of tokens.

        Parameters
        ----------
        x : torch.Tensor
            Tokens of shape (B, N, dim).

        Returns
        -------
        torch.Tensor
            Tokens of shape (B, N, dim).
        """
        batch_size, seq_len, dim = x.shape

        qkv = self.qkv_proj(x)
        # (B, N, 3 * dim) -> (3, B, heads, N, head_dim)
        qkv = qkv.reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn_output = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_dropout if self.training else 0.0
        )

        # (B, heads, N, head_dim) -> (B, N, dim)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, dim)
        output = self.out_proj(attn_output)

        return output


class TransformerBlock(nn.Module):
    """
    Pre-norm transformer encoder block: multi-head self-attention and an MLP,
    each preceded by a layer normalization and added as a residual.

    Parameters
    ----------
    dim : int
        Dimension of the token embeddings.

    num_heads : int
        Number of attention heads.

    mlp_dim : int
        Hidden dimension of the MLP.

    dropout : float, optional
        Dropout probability in the attention and the MLP. By default 0.0.
    """

    def __init__(
        self, dim: int, num_heads: int, mlp_dim: int, dropout: float = 0.0
    ) -> None:
        super().__init__()

        self.attention = nn.Sequential(
            nn.LayerNorm(normalized_shape=dim),
            MultiHeadAttention(dim=dim, num_heads=num_heads, dropout=dropout),
        )

        self.mlp = nn.Sequential(
            nn.LayerNorm(normalized_shape=dim),
            nn.Linear(in_features=dim, out_features=mlp_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(in_features=mlp_dim, out_features=dim),
            nn.Dropout(p=dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the block.

        Parameters
        ----------
        x : torch.Tensor
            Tokens of shape (B, N, dim).

        Returns
        -------
        torch.Tensor
            Tokens of shape (B, N, dim).
        """
        x = x + self.attention(x)
        x = x + self.mlp(x)
        return x


class NoiseEmbedding(nn.Module):
    """
    Embedding of a noise sample: a two-layer MLP followed by a layer
    normalization.

    Parameters
    ----------
    noise_channels : int
        Number of channels of the noise sample.

    noise_dim : int
        Dimension of the noise embedding.
    """

    def __init__(self, noise_channels: int, noise_dim: int) -> None:
        super().__init__()

        self.mlp = nn.Sequential(
            nn.Linear(in_features=noise_channels, out_features=noise_dim),
            nn.GELU(),
            nn.Linear(in_features=noise_dim, out_features=noise_dim),
        )
        self.norm = nn.LayerNorm(normalized_shape=noise_dim)

    def forward(self, xi: torch.Tensor) -> torch.Tensor:
        """
        Embed a noise sample.

        Parameters
        ----------
        xi : torch.Tensor
            Noise of shape (B, N, noise_channels).

        Returns
        -------
        torch.Tensor
            Noise embedding of shape (B, N, noise_dim).
        """
        z = self.mlp(xi)
        return self.norm(z)


class ConditionalLayerNorm(nn.Module):
    """
    Layer normalization whose scale and shift are predicted from a noise
    embedding: ``(1 + gamma(z)) * LayerNorm(x) + beta(z)``.

    Parameters
    ----------
    dim : int
        Dimension of the normalized features.

    noise_dim : int
        Dimension of the noise embedding ``z``.

    zero_init : bool, optional
        If True, the layers predicting ``gamma`` and ``beta`` start at zero, so
        the block is a plain layer normalization at initialization. By default
        True.
    """

    def __init__(self, dim: int, noise_dim: int, zero_init: bool = True) -> None:
        super().__init__()

        self.norm = nn.LayerNorm(normalized_shape=dim, elementwise_affine=False)

        self.gamma = nn.Linear(in_features=noise_dim, out_features=dim)
        self.beta = nn.Linear(in_features=noise_dim, out_features=dim)

        if zero_init:
            nn.init.zeros_(self.gamma.weight)
            nn.init.zeros_(self.gamma.bias)
            nn.init.zeros_(self.beta.weight)
            nn.init.zeros_(self.beta.bias)

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """
        Normalize the features conditioned on the noise embedding.

        Parameters
        ----------
        x : torch.Tensor
            Features of shape (B, N, dim).

        z : torch.Tensor
            Noise embedding of shape (B, N, noise_dim).

        Returns
        -------
        torch.Tensor
            Normalized features of shape (B, N, dim).
        """
        x_norm = self.norm(x)
        gamma = self.gamma(z)
        beta = self.beta(z)
        return (1 + gamma) * x_norm + beta


class TransformerBlockCLN(nn.Module):
    """
    Transformer encoder block conditioned on noise through conditional layer
    normalization (Lang et al., 2024).

    Lang, S., Alexe, M., Clare, M. C., Roberts, C., Adewoyin, R., Bouallègue,
    Z. B., et al. (2024). AIFS-CRPS: ensemble forecasting using a model trained
    with a loss function based on the continuous ranked probability score.
    arXiv preprint arXiv:2412.15832.

    Parameters
    ----------
    dim : int
        Dimension of the token embeddings.

    num_heads : int
        Number of attention heads.

    mlp_dim : int
        Hidden dimension of the MLP.

    noise_dim : int
        Dimension of the noise embedding.

    dropout : float, optional
        Dropout probability in the attention and the MLP. By default 0.0.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_dim: int,
        noise_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        self.norm1 = ConditionalLayerNorm(dim=dim, noise_dim=noise_dim)
        self.attn = MultiHeadAttention(dim=dim, num_heads=num_heads, dropout=dropout)

        self.norm2 = ConditionalLayerNorm(dim=dim, noise_dim=noise_dim)
        self.mlp = nn.Sequential(
            nn.Linear(in_features=dim, out_features=mlp_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(in_features=mlp_dim, out_features=dim),
            nn.Dropout(p=dropout),
        )

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """
        Apply the block.

        Parameters
        ----------
        x : torch.Tensor
            Tokens of shape (B, N, dim).

        z : torch.Tensor
            Noise embedding of shape (B, N, noise_dim).

        Returns
        -------
        torch.Tensor
            Tokens of shape (B, N, dim).
        """
        x = x + self.attn(self.norm1(x, z))
        x = x + self.mlp(self.norm2(x, z))
        return x


class TransformerBlockConcat(nn.Module):
    """
    Transformer encoder block conditioned on noise through channel
    concatenation: the noise is concatenated to the tokens, projected back to
    ``dim`` and added as a residual before the attention.

    Parameters
    ----------
    dim : int
        Dimension of the token embeddings.

    num_heads : int
        Number of attention heads.

    mlp_dim : int
        Hidden dimension of the MLP.

    noise_channels : int
        Number of noise channels concatenated to the tokens.

    dropout : float, optional
        Dropout probability in the attention and the MLP. By default 0.0.

    zero_init : bool, optional
        If True, the noise projection starts at zero, so the block is a plain
        transformer block at initialization. By default True.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_dim: int,
        noise_channels: int,
        dropout: float = 0.0,
        zero_init: bool = True,
    ) -> None:
        super().__init__()

        self.noise_proj = nn.Linear(in_features=dim + noise_channels, out_features=dim)
        if zero_init:
            nn.init.zeros_(self.noise_proj.weight)
            nn.init.zeros_(self.noise_proj.bias)

        self.attention = nn.Sequential(
            nn.LayerNorm(normalized_shape=dim),
            MultiHeadAttention(dim=dim, num_heads=num_heads, dropout=dropout),
        )

        self.mlp = nn.Sequential(
            nn.LayerNorm(normalized_shape=dim),
            nn.Linear(in_features=dim, out_features=mlp_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(in_features=mlp_dim, out_features=dim),
            nn.Dropout(p=dropout),
        )

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """
        Apply the block.

        Parameters
        ----------
        x : torch.Tensor
            Tokens of shape (B, N, dim).

        z : torch.Tensor
            Noise of shape (B, N, noise_channels).

        Returns
        -------
        torch.Tensor
            Tokens of shape (B, N, dim).
        """
        x = x + self.noise_proj(torch.cat((x, z), dim=-1))
        x = x + self.attention(x)
        x = x + self.mlp(x)
        return x


class CNNBlock(nn.Module):
    """
    Residual convolutional block: Conv2d, GELU, Conv2d (3x3, no bias), added
    to its input.

    Parameters
    ----------
    dim : int
        Number of input and output channels.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels=dim, out_channels=dim, kernel_size=3, padding=1, bias=False
            ),
            nn.GELU(),
            nn.Conv2d(
                in_channels=dim, out_channels=dim, kernel_size=3, padding=1, bias=False
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the block.

        Parameters
        ----------
        x : torch.Tensor
            Feature map of shape (B, dim, H, W).

        Returns
        -------
        torch.Tensor
            Feature map of shape (B, dim, H, W).
        """
        return x + self.block(x)


class PixelShuffleDecoder(nn.Module):
    """
    PixelShuffle decoder with a convolutional tail at high resolution
    (ESPCN/EDSR style).

    The token grid (B, dim, H_tokens, W_tokens) is upsampled by factors of 2
    (Conv2d, PixelShuffle, GELU) up to the high-resolution grid, and then
    refined with plain 3x3 convolutions at full resolution. The number of
    channels is halved at each upsampling stage (with a floor of 32) to keep the
    computation at high resolution tractable. The convolutions preceding each
    PixelShuffle are initialized with ICNR (Aitken et al., 2017) to suppress
    checkerboard artifacts.

    Aitken, A., Ledig, C., Theis, L., Caballero, J., Wang, Z., and Shi, W.
    (2017). Checkerboard artifact free sub-pixel convolution: a note on
    sub-pixel convolution, resize convolution and convolution resize. arXiv
    preprint arXiv:1707.02937.

    Parameters
    ----------
    dim : int
        Number of channels of the token grid.

    scale : int
        Upscaling factor from the token grid to the output grid. Must be a
        power of 2.

    out_channels : int, optional
        Number of output channels (predictand variables). By default 1.

    Raises
    ------
    ValueError
        If ``scale`` is not a power of 2.
    """

    def __init__(self, dim: int, scale: int, out_channels: int = 1) -> None:
        super().__init__()

        if scale < 1 or (scale & (scale - 1)) != 0:
            raise ValueError(f"scale must be a power of 2, got {scale}")

        # Progressive x2 upsampling stages
        upsampling = []
        channels = dim
        for _ in range(int(math.log2(scale))):
            stage_out = max(channels // 2, 32)
            conv = nn.Conv2d(
                in_channels=channels,
                out_channels=stage_out * 4,
                kernel_size=3,
                padding=1,
            )
            self._icnr_init(conv.weight, upscale_factor=2)
            upsampling.extend([conv, nn.PixelShuffle(upscale_factor=2), nn.GELU()])
            channels = stage_out
        self.upsampling = nn.Sequential(*upsampling)

        # Convolutional tail at high resolution
        self.tail = nn.Sequential(
            nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(
                in_channels=channels, out_channels=out_channels, kernel_size=3, padding=1
            ),
        )

    @staticmethod
    def _icnr_init(weight: torch.Tensor, upscale_factor: int) -> None:
        """
        ICNR initialization (Aitken et al., 2017), in place. Makes the
        Conv2d + PixelShuffle pair equivalent to nearest-neighbour upsampling at
        initialization.

        Parameters
        ----------
        weight : torch.Tensor
            Weight of the convolution preceding the PixelShuffle, of shape
            (C_out, C_in, kH, kW), with C_out divisible by
            ``upscale_factor ** 2``. Modified in place.

        upscale_factor : int
            Upscaling factor of the PixelShuffle.

        Returns
        -------
        None
        """
        out_channels, in_channels, h, w = weight.shape
        sub_kernel = torch.empty(out_channels // upscale_factor**2, in_channels, h, w)
        nn.init.kaiming_normal_(sub_kernel)
        with torch.no_grad():
            weight.copy_(sub_kernel.repeat_interleave(upscale_factor**2, dim=0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Decode the token grid to the high-resolution grid.

        Parameters
        ----------
        x : torch.Tensor
            Token grid of shape (B, dim, H_tokens, W_tokens).

        Returns
        -------
        torch.Tensor
            Output of shape (B, out_channels, H_tokens * scale,
            W_tokens * scale).
        """
        x = self.upsampling(x)
        return self.tail(x)
