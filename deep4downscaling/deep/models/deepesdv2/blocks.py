# SPDX-License-Identifier: MIT

"""
Building blocks of the DeepESDv2 model.

Authors:
    Jose González-Abad
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class NeRFPositionalEncoding(nn.Module):
    """
    Multi-frequency sinusoidal positional encoding (Mildenhall et al., ECCV 2020).

    Each coordinate is mapped to sin/cos at geometrically increasing
    frequencies; for a scalar input *x* and *L* frequency levels

    .. math::
        \\gamma(x) = \\bigl[\\sin(2^0 \\pi x),\\; \\cos(2^0 \\pi x),\\;
        \\ldots,\\; \\sin(2^{L-1} \\pi x),\\; \\cos(2^{L-1} \\pi x)\\bigr]

    Applied to each of the ``coord_dim`` input dimensions this gives
    ``2 * coord_dim * num_frequencies`` features, optionally projected to
    ``output_dim`` by a learned linear layer. Coordinates are expected in
    roughly ``[-1, 1]``: the shortest wavelength is then ``2 / 2^(L-1)``.

    Parameters
    ----------
    coord_dim : int
        Dimensionality of the coordinates (2 for lat/lon).

    num_frequencies : int
        Number of frequency octaves *L*.

    output_dim : int or None, optional
        Size of the learned output projection. When None, the raw Fourier
        features are returned.
    """

    def __init__(self, coord_dim, num_frequencies, output_dim=None):
        super().__init__()
        self.coord_dim = coord_dim
        self.num_frequencies = num_frequencies

        freqs = (2.0 ** torch.arange(num_frequencies)) * math.pi   # (L,)
        self.register_buffer('freqs', freqs)

        raw_dim = 2 * coord_dim * num_frequencies
        self.output_proj = nn.Linear(raw_dim, output_dim) if output_dim is not None else None
        self._output_dim = output_dim if output_dim is not None else raw_dim

    @property
    def output_dim(self):
        return self._output_dim

    def forward(self, coords):
        """``coords``: (N, coord_dim) -> (N, output_dim)."""
        x = coords.unsqueeze(-1) * self.freqs                      # (N, D, L)
        x = torch.cat([x.sin(), x.cos()], dim=-1)                  # (N, D, 2L)
        x = x.reshape(x.shape[0], -1)                              # (N, 2DL)
        if self.output_proj is not None:
            x = self.output_proj(x)
        return x


class ConvStem(nn.Module):
    """
    Convolutional stem: two 3x3 convolutions that turn every predictor grid
    point into a ``dim``-dimensional token.

    Compared with a 1x1 (per-point linear) embedding, the 3x3 neighbourhood
    lets each token carry local horizontal structure of the fields (gradients,
    curvature: e.g. vorticity, convergence, advection) before self-attention.
    Early convolutions also make ViT optimisation easier (Xiao et al., 2021).

    Parameters
    ----------
    in_channels : int
        Number of predictor variables.

    dim : int
        Token dimension.
    """

    def __init__(self, in_channels, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, dim // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(dim // 2, dim, kernel_size=3, padding=1))

    def forward(self, x):
        """``x``: (B, C, H, W) -> (B, dim, H, W)."""
        return self.net(x)


class MultiHeadCrossAttention(nn.Module):
    """
    Multi-head cross-attention from decoder queries to encoder tokens.

    Uses ``F.scaled_dot_product_attention`` (FlashAttention / memory-efficient
    kernels), so the (N_q, N_kv) attention matrix is never materialised.
    The output projection is zero-initialised: with the residual connection of
    the surrounding block, each decoder block starts as the identity
    (DETR / Perceiver IO).

    Parameters
    ----------
    dim : int
        Dimension of queries and tokens. Must be divisible by ``num_heads``.

    num_heads : int
        Number of attention heads.

    dropout : float, optional
        Dropout on the attention weights (training only). Default 0.
    """

    def __init__(self, dim, num_heads, dropout=0.):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError('dim must be divisible by num_heads')
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.attn_dropout = dropout

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, queries, tokens):
        """``queries``: (B, N_q, dim), ``tokens``: (B, N_kv, dim) -> (B, N_q, dim)."""
        B, N_q, _ = queries.shape
        q = self.q_proj(queries).reshape(B, N_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(tokens).reshape(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(tokens).reshape(B, -1, self.num_heads, self.head_dim).transpose(1, 2)

        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_dropout if self.training else 0.0)   # (B, H, N_q, hd)
        return self.out_proj(out.transpose(1, 2).reshape(B, N_q, -1))


class CrossAttentionDecoderBlock(nn.Module):
    """
    Decoder block (Perceiver IO style): pre-norm cross-attention from the
    queries to the encoder tokens, then a pre-norm MLP, each with a residual
    connection. Queries never attend to each other, so every output point is
    decoded independently given the encoder tokens.

    Parameters
    ----------
    dim : int
        Dimension of queries and tokens.

    num_heads : int
        Number of attention heads.

    mlp_dim : int
        Hidden size of the MLP.

    dropout : float, optional
        Dropout probability. Default 0.
    """

    def __init__(self, dim, num_heads, mlp_dim, dropout=0.):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = MultiHeadCrossAttention(dim, num_heads, dropout)
        self.mlp = nn.Sequential(nn.LayerNorm(dim),
                                 nn.Linear(dim, mlp_dim),
                                 nn.GELU(),
                                 nn.Dropout(dropout),
                                 nn.Linear(mlp_dim, dim),
                                 nn.Dropout(dropout))

    def forward(self, queries, tokens):
        """``queries``: (B, N_q, dim), ``tokens``: (B, N_kv, dim) -> (B, N_q, dim)."""
        queries = queries + self.attn(self.norm_q(queries), self.norm_kv(tokens))
        return queries + self.mlp(queries)


def _cubic_bspline_weights(t):
    """Cubic B-spline weights of the 4 nodes around the fractional position ``t`` in [0, 1)."""
    t2, t3 = t * t, t * t * t
    return torch.stack([(1 - t) ** 3 / 6, (3 * t3 - 6 * t2 + 4) / 6,
                        (-3 * t3 + 3 * t2 + 3 * t + 1) / 6, t3 / 6], dim=-1)


class LatticeNoiseField(nn.Module):
    """
    Continuous multi-scale Gaussian noise field defined in physical coordinates.

    For every scale (lattice spacing *s*) and channel, white N(0, 1) noise is
    drawn on a regular lattice covering the domain. The lattice is shifted by
    a random offset in ``[0, s)^2`` per sample, so the field has no fixed
    lattice imprint, and it is evaluated at any point by cubic B-spline
    interpolation (smooth, no overshoot; correlation length of about
    ``0.8 * s``). Each value is divided by the exact standard deviation of the
    interpolation, so the field is N(0, 1) at every point.

    A draw (:meth:`sample`) depends only on the domain and the random
    generator, never on the points where it is evaluated. Evaluating one draw
    (:meth:`evaluate`) on subsets of points (chunks) or on a finer set of
    coordinates therefore samples the same continuous field.

    Parameters
    ----------
    coords : torch.Tensor
        (N, 2) default evaluation points in physical units (e.g. km), in the
        order of the model output.

    spacings : sequence of float
        Lattice spacing of each scale, in the units of ``coords``.

    channels_per_scale : int, optional
        Independent noise channels per scale. Default 4.
    """

    def __init__(self, coords, spacings, channels_per_scale=4):
        super().__init__()
        coords = torch.as_tensor(coords, dtype=torch.float32)
        if coords.dim() != 2 or coords.shape[1] != 2:
            raise ValueError('coords must have shape (N, 2)')
        if len(spacings) == 0 or min(spacings) <= 0:
            raise ValueError('spacings must be a non-empty sequence of positive values')

        origin = coords.min(dim=0).values
        self.register_buffer('origin', origin)
        self.register_buffer('coords', coords - origin)        # relative to the domain origin
        self.extent = tuple(float(v) for v in (coords - origin).max(dim=0).values)
        self.spacings = tuple(float(s) for s in spacings)
        self.channels_per_scale = int(channels_per_scale)
        # Nodes per axis: the lattice index u = (p + offset) / s + 1 lies in
        # [1, extent / s + 2) and the interpolation uses the nodes u - 1 ... u + 2
        self.num_nodes = [(int(math.floor(self.extent[0] / s)) + 4,
                           int(math.floor(self.extent[1] / s)) + 4) for s in self.spacings]

    @property
    def dim(self):
        """Number of noise values per point (scales x channels)."""
        return len(self.spacings) * self.channels_per_scale

    def sample(self, batch, device, generator=None):
        """
        Draw one field per sample.

        Returns a list with one ``(lattice, offset)`` pair per scale:
        ``lattice`` (batch, channels, n_y, n_x) and ``offset`` (batch, 2).
        ``generator`` (a ``torch.Generator`` on ``device``) makes the draw
        reproducible.
        """
        # The generator keyword is passed only when given: torch.compile cannot
        # trace randn(..., generator=...) with symbolic shapes.
        kwargs = {} if generator is None else {'generator': generator}
        draw = []
        for s, (n_y, n_x) in zip(self.spacings, self.num_nodes):
            lattice = torch.randn((batch, self.channels_per_scale, n_y, n_x), device=device, **kwargs)
            offset = torch.rand((batch, 2), device=device, **kwargs) * s
            draw.append((lattice, offset))
        return draw

    def evaluate(self, draw, coords=None, point_idx=None):
        """
        Evaluate a draw at a set of points.

        Parameters
        ----------
        draw : list
            Output of :meth:`sample`.

        coords : torch.Tensor or None, optional
            (N, 2) points in the physical units and reference frame of the
            coordinates given at construction. Default None (those
            coordinates).

        point_idx : torch.LongTensor or None, optional
            Subset of the construction coordinates to evaluate. Ignored when
            ``coords`` is given.

        Returns
        -------
        torch.Tensor
            (batch, N, n_scales * channels_per_scale).
        """
        if coords is not None:
            p = coords - self.origin
        else:
            p = self.coords if point_idx is None else self.coords[point_idx]
        steps = torch.arange(4, device=p.device)
        out = []
        for s, (n_y, n_x), (lattice, offset) in zip(self.spacings, self.num_nodes, draw):
            B, C = lattice.shape[:2]
            u = (p.unsqueeze(0) + offset.unsqueeze(1)) / s + 1.0            # (B, N, 2)
            base = torch.floor(u)
            w = _cubic_bspline_weights(u - base)                            # (B, N, 2, 4)
            base = base.long() - 1
            iy = (base[..., 0:1] + steps).clamp(0, n_y - 1)                 # (B, N, 4)
            ix = (base[..., 1:2] + steps).clamp(0, n_x - 1)
            wy, wx = w[..., 0, :], w[..., 1, :]
            flat = lattice.reshape(B, C, n_y * n_x)
            acc = 0.0
            for a in range(4):
                for b in range(4):
                    idx = (iy[..., a] * n_x + ix[..., b]).unsqueeze(1).expand(B, C, -1)   # (B, C, N)
                    acc = acc + (wy[..., a] * wx[..., b]).unsqueeze(1) * torch.gather(flat, 2, idx)
            norm = (wy.square().sum(-1) * wx.square().sum(-1)).sqrt().unsqueeze(1)        # (B, 1, N)
            out.append(acc / norm)
        return torch.cat(out, dim=1).transpose(1, 2)                         # (B, N, S * C)

    def forward(self, batch, device, generator=None, coords=None, point_idx=None):
        """Draw and evaluate in one call; see :meth:`sample` and :meth:`evaluate`."""
        return self.evaluate(self.sample(batch, device, generator), coords, point_idx)
