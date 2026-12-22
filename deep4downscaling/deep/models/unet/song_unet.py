# SPDX-License-Identifier: MIT

"""
SongUNet: generalized NCSN++ U-Net backbone for diffusion models.

Derived from Song et al. 2021 (NCSN++) and Addison et al. 2024 (CPMGEM), and
generalized to accept two conditioning streams at different spatial resolutions:

- ``cond_low``: low-resolution conditioning, upsampled internally (FIR or nearest).
- ``cond_high``: high-resolution conditioning, already at the target spatial size.

The same backbone is therefore reusable by different diffusion frameworks:

- CPMGEM-style (sub-VP SDE, low-res conditioning only): ``cond_high_channels=0``.
- CorrDiff-style (EDM, low-res inputs + regression mean): ``cond_high_channels>0``.

The SDE framework (sub-VP or EDM), the preconditioning, the noise schedule and the
loss weighting live outside this module, in the trainers, the loss functions and
the optional preconditioner wrappers (see
``deep4downscaling.deep.models.diffusion.edm_precond`` for EDM).

The scalar ``t`` passed to ``SongUNet.forward`` is a generic noise label, embedded
with a sinusoidal positional embedding followed by an MLP. The trainer decides its
meaning: the continuous diffusion time in (0, 1] for sub-VP, or
``c_noise = 0.25 * log(sigma)`` for EDM.

Architecture features (Song et al. 2021, Addison et al. 2024):

- BigGAN-style residual blocks with additive noise-label conditioning.
- DDPM++ attention blocks at user-specified levels.
- FIR-filtered up/downsampling (kernel ``[1, 3, 3, 1]``).
- Residual and skip branches rescaled by ``1 / sqrt(2)``.
- Progressive input (an input pyramid mixed in at each encoder level).
- Near-zero-initialised output convolutions.

Authors: Jorge Baño-Medina, Jesús Casado
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from deep4downscaling.deep.models.diffusion.patching import build_spatial_pe


class SongUNet(nn.Module):
    """
    Generalized Song et al. / NCSN++ U-Net backbone.

    The network maps a noisy input ``x`` of shape (B, in_channels, H, W), a scalar
    noise label ``t`` per sample and optional low- and high-resolution conditioning
    to an output with the same shape as ``x``. The meaning of the output is set by
    the outer training objective (score or noise for sub-VP, the raw network
    ``F_theta`` for an EDM preconditioner wrapper).

    Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S., & Poole, B.
    (2020). Score-based generative modeling through stochastic differential
    equations. arXiv preprint arXiv:2011.13456.

    Parameters
    ----------
    in_channels : int
        Number of channels of the noisy input ``x`` (and of the output).

    cond_low_channels : int, optional
        Number of channels of the low-resolution conditioning. 0 disables this
        stream. By default 0.

    cond_high_channels : int, optional
        Number of channels of the high-resolution conditioning. 0 disables this
        stream. By default 0.

    nf : int, optional
        Base channel width. The noise-label embedding has ``4 * nf`` features.
        By default 128.

    ch_mult : tuple[int, ...], optional
        Channel multiplier of each level; its length sets the number of levels.
        By default (1, 2, 2, 2).

    num_res_blocks : int, optional
        Number of residual blocks per encoder level. Each decoder level has
        ``num_res_blocks + 1`` residual blocks. By default 4.

    attn_at_levels : tuple[int, ...], optional
        Levels (0-indexed) where attention is applied. By default (2, 3).

    dropout : float, optional
        Dropout probability inside the residual blocks. By default 0.1.

    fir : bool, optional
        Whether to use FIR-filtered up/downsampling inside the residual blocks and
        the input pyramid (otherwise nearest upsampling and average pooling).
        By default True.

    fir_kernel : tuple[int, ...], optional
        1-D FIR prototype kernel. By default (1, 3, 3, 1).

    skip_rescale : bool, optional
        Whether to divide the residual and pyramid sums by ``sqrt(2)``.
        By default True.

    progressive_input : bool, optional
        Whether to mix a projected, downsampled copy of the input stack into each
        encoder level (NCSN++ "residual" progressive input). By default True.

    cond_upsample : str, optional
        How to upsample ``cond_low`` to the target resolution: ``"fir"`` or
        ``"nearest"``. By default ``"fir"``.

    spatial_pe_freqs : int, optional
        Number K of spatial positional-embedding frequencies per axis. 0 disables
        it; K > 0 adds 4*K channels to the input stack (see
        ``deep4downscaling.deep.models.diffusion.patching.build_spatial_pe``).
        K = 1 matches CorrDiff (Mardani et al. 2023). By default 0.

    widen_in_downsample : bool, optional
        If False, the downsampling residual block keeps its width and the first
        residual block of the next level widens, as in NCSN++, mlde and
        PhysicsNeMo. If True, the downsampling residual block itself widens to the
        next level's width (legacy d4d layout, about 1.6M more parameters at
        nf=128). Checkpoints that predate this flag are detected from their
        weights by ``deep4downscaling.deep.utils.load_model``. By default False.

    Notes
    -----
    The input stack is ``[x | upsampled cond_low | cond_high | spatial PE]``.
    Every spatial dimension seen by the network must be a multiple of
    ``2 ** (len(ch_mult) - 1)``.
    """

    def __init__(
        self,
        in_channels: int,
        cond_low_channels: int = 0,
        cond_high_channels: int = 0,
        nf: int = 128,
        ch_mult: tuple[int, ...] = (1, 2, 2, 2),
        num_res_blocks: int = 4,
        attn_at_levels: tuple[int, ...] = (2, 3),
        dropout: float = 0.1,
        fir: bool = True,
        fir_kernel: tuple[int, ...] = (1, 3, 3, 1),
        skip_rescale: bool = True,
        progressive_input: bool = True,
        cond_upsample: str = "fir",
        spatial_pe_freqs: int = 0,
        widen_in_downsample: bool = False,
    ) -> None:
        super().__init__()

        if cond_upsample not in ("fir", "nearest"):
            raise ValueError(
                f"cond_upsample must be 'fir' or 'nearest', got '{cond_upsample}'."
            )
        if spatial_pe_freqs < 0:
            raise ValueError(f"spatial_pe_freqs must be >= 0, got {spatial_pe_freqs}.")

        act = nn.SiLU()
        emb_dim = nf * 4
        chs = [nf * m for m in ch_mult]

        self.in_channels = in_channels
        self.cond_low_channels = cond_low_channels
        self.cond_high_channels = cond_high_channels
        self.act = act
        self.fir = fir
        self.fir_kernel = fir_kernel
        self.progressive_input = progressive_input
        self.cond_upsample = cond_upsample
        self.skip_rescale = skip_rescale
        self.nf = nf
        self.ch_mult = ch_mult
        self.num_res_blocks = num_res_blocks
        self.attn_at_levels = attn_at_levels
        self.dropout = dropout
        self.emb_dim = emb_dim

        # The spatial PE is a pure function of (H, W): it is built lazily on the
        # first forward and cached outside torch.compile, not stored in the state_dict.
        self.spatial_pe_freqs = spatial_pe_freqs
        self.spatial_pe_channels = 4 * spatial_pe_freqs
        self._spatial_pe_cache = None

        # Noise-label embedding
        self.noise_embed = NoiseEmbedMLP(nf)

        # Input projection
        net_in_ch = (
            in_channels
            + cond_low_channels
            + cond_high_channels
            + self.spatial_pe_channels
        )
        self.net_in_ch = net_in_ch
        self.in_conv = nn.Conv2d(
            in_channels=net_in_ch, out_channels=nf, kernel_size=3, padding=1
        )

        # The builders below create the layers in the order of the original
        # single-method constructor; that order fixes the random initialisation.
        self.widen_in_downsample = widen_in_downsample
        skip_chs = self._build_encoder(chs, net_in_ch)
        self._build_bottleneck(chs[-1])
        out_ch = self._build_decoder(chs, skip_chs)
        self._build_output_head(out_ch, net_in_ch)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond_low: torch.Tensor | None = None,
        cond_high: torch.Tensor | None = None,
        pos_embd: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Run the U-Net on a noisy input.

        Parameters
        ----------
        x : torch.Tensor
            Noisy input of shape (B, in_channels, H, W).

        t : torch.Tensor
            Scalar noise label per sample, of shape (B,) or (B, 1, 1, 1).

        cond_low : torch.Tensor or None, optional
            Low-resolution conditioning of shape (B, cond_low_channels, Hc, Wc),
            upsampled internally to (H, W). Required if and only if
            ``cond_low_channels > 0``. By default None.

        cond_high : torch.Tensor or None, optional
            High-resolution conditioning of shape (B, cond_high_channels, H, W).
            Required if and only if ``cond_high_channels > 0``. By default None.

        pos_embd : torch.Tensor or None, optional
            Global spatial positional embedding gathered per patch, of shape
            (B, 4*K, H, W). Only allowed when ``spatial_pe_freqs > 0``; when None,
            the PE is built over the local (H, W) grid. By default None.

        Returns
        -------
        torch.Tensor
            Output of shape (B, in_channels, H, W).
        """
        x_cat = self._stack_inputs(x, cond_low, cond_high, pos_embd)

        # Noise-label embedding
        if t.dim() > 1:
            # (B, 1, 1, 1) -> (B,)
            t = t.view(t.shape[0])
        t_emb = self.noise_embed(t)

        # Input projection
        h = self.in_conv(x_cat)
        skips = [h]

        # Encoder
        x_pyramid = x_cat
        for level in range(len(self.enc_resnets)):
            for resblock, attn in zip(self.enc_resnets[level], self.enc_attns[level]):
                h = resblock(h, t_emb)
                if attn is not None:
                    h = attn(h)
                skips.append(h)

            if self.enc_downs[level] is None:
                continue
            h = self.enc_downs[level](h, t_emb)
            if self.progressive_input:
                # Mix the projected input pyramid into h at the downsampled
                # resolution; the mixed signal also feeds the next pyramid level.
                x_pyramid = self.prog_downs[level](x_pyramid)
                h = x_pyramid + h
                if self.skip_rescale:
                    h = h / math.sqrt(2.0)
                x_pyramid = h
            skips.append(h)

        # Bottleneck
        h = self.mid_res1(h, t_emb)
        h = self.mid_attn(h)
        h = self.mid_res2(h, t_emb)

        # Decoder: every residual block concatenates one encoder skip
        for lvl_res, lvl_atn, upsampler in zip(
            self.dec_resnets, self.dec_attns, self.dec_ups
        ):
            for resblock in lvl_res:
                skip = skips.pop()
                h = torch.cat([h, skip], dim=1)
                h = resblock(h, t_emb)
            if lvl_atn is not None:
                h = lvl_atn(h)
            if upsampler is not None:
                h = upsampler(h, t_emb)
        if skips:
            raise RuntimeError(f"Unconsumed encoder skips: {len(skips)}.")

        # Output head
        h = self.out_norm(h)
        h = self.act(h)
        h = self.out_conv_mid(h)
        return self.out_conv(h)

    def _make_resblock(
        self, in_ch: int, out_ch: int, up: bool = False, down: bool = False
    ) -> ResBlock:
        """
        Build a residual block with the shared configuration of this network.

        Parameters
        ----------
        in_ch : int
            Number of input channels.

        out_ch : int
            Number of output channels.

        up : bool, optional
            Whether the block upsamples by 2. By default False.

        down : bool, optional
            Whether the block downsamples by 2. By default False.

        Returns
        -------
        ResBlock
            The new residual block.
        """
        return ResBlock(
            self.act,
            in_ch,
            out_ch,
            self.emb_dim,
            up=up,
            down=down,
            dropout=self.dropout,
            fir=self.fir,
            fir_kernel=self.fir_kernel,
            skip_rescale=self.skip_rescale,
        )

    def _build_encoder(self, chs: list[int], net_in_ch: int) -> list[int]:
        """
        Build the encoder levels, their downsampling blocks and the input pyramid.

        Each level has ``num_res_blocks`` residual blocks (each followed by an
        attention block or None) and, except the last level, a downsampling
        residual block and an input-pyramid projection (or None).

        Parameters
        ----------
        chs : list[int]
            Channel width of each level.

        net_in_ch : int
            Number of channels of the input stack.

        Returns
        -------
        list[int]
            Channel widths of the encoder skips, in the order they are pushed in
            ``forward``: the input projection, every residual block and every
            downsampling block. There are ``len(chs) * (num_res_blocks + 1)``
            skips, exactly as many as the decoder consumes.
        """
        num_levels = len(chs)
        self.enc_resnets = nn.ModuleList()
        self.enc_attns = nn.ModuleList()
        self.enc_downs = nn.ModuleList()
        self.prog_downs = nn.ModuleList()

        in_ch = self.nf
        pyramid_ch = net_in_ch
        skip_chs = [self.nf]
        for level in range(num_levels):
            out_ch = chs[level]
            use_attn = level in self.attn_at_levels
            lvl_res = nn.ModuleList()
            lvl_atn = nn.ModuleList()
            for _ in range(self.num_res_blocks):
                lvl_res.append(self._make_resblock(in_ch, out_ch))
                lvl_atn.append(
                    AttnBlock(out_ch, skip_rescale=self.skip_rescale)
                    if use_attn
                    else None
                )
                in_ch = out_ch
                skip_chs.append(in_ch)
            self.enc_resnets.append(lvl_res)
            self.enc_attns.append(lvl_atn)

            if level == num_levels - 1:
                self.enc_downs.append(None)
                self.prog_downs.append(None)
                continue

            next_ch = chs[level + 1] if self.widen_in_downsample else in_ch
            self.enc_downs.append(self._make_resblock(in_ch, next_ch, down=True))
            if self.progressive_input:
                self.prog_downs.append(
                    PyramidDown(
                        pyramid_ch, next_ch, fir=self.fir, fir_kernel=self.fir_kernel
                    )
                )
                pyramid_ch = next_ch
            else:
                self.prog_downs.append(None)
            in_ch = next_ch
            skip_chs.append(in_ch)
        return skip_chs

    def _build_bottleneck(self, ch: int) -> None:
        """
        Build the bottleneck: residual block, attention, residual block.

        Parameters
        ----------
        ch : int
            Channel width of the deepest level.
        """
        self.mid_res1 = self._make_resblock(ch, ch)
        self.mid_attn = AttnBlock(ch, skip_rescale=self.skip_rescale)
        self.mid_res2 = self._make_resblock(ch, ch)

    def _build_decoder(self, chs: list[int], skip_chs: list[int]) -> int:
        """
        Build the decoder levels, from the deepest to the shallowest.

        Each level has ``num_res_blocks + 1`` residual blocks, each consuming one
        encoder skip by channel concatenation (as in mlde), then a single attention
        block (or None) and, except the shallowest level, an upsampling residual
        block (or None).

        Parameters
        ----------
        chs : list[int]
            Channel width of each level.

        skip_chs : list[int]
            Channel widths of the encoder skips, as returned by ``_build_encoder``.
            The list is not modified.

        Returns
        -------
        int
            Channel width of the decoder output.
        """
        self.dec_resnets = nn.ModuleList()
        self.dec_attns = nn.ModuleList()
        self.dec_ups = nn.ModuleList()

        # Input width of each block = running width + width of the skip it pops.
        # With widen_in_downsample=False the downsampling skip of level l-1 keeps
        # chs[l-1], so it is narrower than the other skips of level l.
        remaining_skip_chs = list(skip_chs)
        ch = chs[-1]
        for level in reversed(range(len(chs))):
            out_ch = chs[level]
            use_attn = level in self.attn_at_levels
            lvl_res = nn.ModuleList()
            for i in range(self.num_res_blocks + 1):
                in_ch_blk = (ch if i == 0 else out_ch) + remaining_skip_chs.pop()
                lvl_res.append(self._make_resblock(in_ch_blk, out_ch))
            self.dec_resnets.append(lvl_res)
            self.dec_attns.append(
                AttnBlock(out_ch, skip_rescale=self.skip_rescale) if use_attn else None
            )
            ch = out_ch

            if level > 0:
                self.dec_ups.append(self._make_resblock(ch, ch, up=True))
            else:
                self.dec_ups.append(None)
        return ch

    def _build_output_head(self, ch: int, net_in_ch: int) -> None:
        """
        Build the output head: GroupNorm, then two 3x3 convolutions through a
        ``net_in_ch`` bottleneck, as in mlde.

        Both convolutions are near-zero initialised, so the initial output is
        close to 0 while gradients still flow from the first optimizer step.

        Parameters
        ----------
        ch : int
            Channel width of the decoder output.

        net_in_ch : int
            Number of channels of the input stack.
        """
        self.out_norm = nn.GroupNorm(
            num_groups=_num_groups(ch), num_channels=ch, eps=1e-6
        )
        self.out_conv_mid = nn.Conv2d(
            in_channels=ch, out_channels=net_in_ch, kernel_size=3, padding=1
        )
        self.out_conv = nn.Conv2d(
            in_channels=net_in_ch,
            out_channels=self.in_channels,
            kernel_size=3,
            padding=1,
        )
        _init_near_zero_(self.out_conv_mid.weight)
        nn.init.zeros_(self.out_conv_mid.bias)
        _init_near_zero_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def _stack_inputs(
        self,
        x: torch.Tensor,
        cond_low: torch.Tensor | None,
        cond_high: torch.Tensor | None,
        pos_embd: torch.Tensor | None,
    ) -> torch.Tensor:
        """
        Validate the inputs and concatenate them on the channel dimension.

        Parameters
        ----------
        x : torch.Tensor
            Noisy input of shape (B, in_channels, H, W).

        cond_low : torch.Tensor or None
            Low-resolution conditioning (see ``forward``).

        cond_high : torch.Tensor or None
            High-resolution conditioning (see ``forward``).

        pos_embd : torch.Tensor or None
            Global positional embedding gathered per patch (see ``forward``).

        Returns
        -------
        torch.Tensor
            ``[x | upsampled cond_low | cond_high | spatial PE]`` of shape
            (B, net_in_ch, H, W), or ``x`` itself when there is nothing to add.

        Raises
        ------
        ValueError
            If a conditioning tensor is missing or unexpected, or if ``pos_embd``
            has the wrong number of channels.
        """
        parts = [x]
        if self.cond_low_channels > 0:
            if cond_low is None:
                raise ValueError("cond_low_channels > 0 but cond_low is None.")
            parts.append(self._upsample_cond_low(cond_low, x.shape[-2:]))
        elif cond_low is not None:
            raise ValueError("cond_low was passed but cond_low_channels = 0.")

        if self.cond_high_channels > 0:
            if cond_high is None:
                raise ValueError("cond_high_channels > 0 but cond_high is None.")
            parts.append(cond_high)
        elif cond_high is not None:
            raise ValueError("cond_high was passed but cond_high_channels = 0.")

        if self.spatial_pe_freqs > 0:
            # Assigned before the append: under torch.compile the PE call is a graph
            # break, and an append pending across it makes every call recompile.
            pe = self._select_spatial_pe(x, pos_embd)
            parts.append(pe)
        elif pos_embd is not None:
            raise ValueError("pos_embd was passed but spatial_pe_freqs = 0.")

        if len(parts) == 1:
            return x
        return torch.cat(parts, dim=1)

    def _select_spatial_pe(
        self, x: torch.Tensor, pos_embd: torch.Tensor | None
    ) -> torch.Tensor:
        """
        Return the spatial positional embedding to append to the input stack.

        Patch-based diffusion supplies a global PE gathered per patch, which is
        used as is; building the PE locally would make every patch look like it
        spans the whole domain.

        Parameters
        ----------
        x : torch.Tensor
            Noisy input of shape (B, in_channels, H, W).

        pos_embd : torch.Tensor or None
            Global PE gathered per patch, of shape (B, 4*K, H, W), or None to use
            the PE of the local (H, W) grid.

        Returns
        -------
        torch.Tensor
            Positional embedding of shape (B, 4*K, H, W).

        Raises
        ------
        ValueError
            If ``pos_embd`` does not have ``spatial_pe_channels`` channels.
        """
        if pos_embd is not None:
            if pos_embd.shape[1] != self.spatial_pe_channels:
                raise ValueError(
                    f"pos_embd has {pos_embd.shape[1]} channels, expected "
                    f"spatial_pe_channels={self.spatial_pe_channels}."
                )
            return pos_embd
        pe = self._get_spatial_pe(x.shape[-2:], x.device, x.dtype)
        # (1, 4K, H, W) -> (B, 4K, H, W)
        return pe.expand(x.shape[0], -1, -1, -1)

    def _build_spatial_pe(
        self, H: int, W: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """
        Build the spatial PE over an (H, W) grid.

        Delegates to ``build_spatial_pe`` so that this local PE and the global PE
        gathered per patch by the patchers are identical.

        Parameters
        ----------
        H : int
            Grid height.

        W : int
            Grid width.

        device : torch.device
            Device of the returned tensor.

        dtype : torch.dtype
            Data type of the returned tensor.

        Returns
        -------
        torch.Tensor
            Positional embedding of shape (1, 4*K, H, W).
        """
        return build_spatial_pe(H, W, self.spatial_pe_freqs, device, dtype)

    @torch.compiler.disable
    def _get_spatial_pe(
        self, target_hw: tuple[int, int], device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """
        Return the cached spatial PE, rebuilding it on the first call or when the
        target shape, device or dtype changes.

        Parameters
        ----------
        target_hw : tuple[int, int]
            Target (H, W).

        device : torch.device
            Device of the returned tensor.

        dtype : torch.dtype
            Data type of the returned tensor.

        Returns
        -------
        torch.Tensor
            Positional embedding of shape (1, 4*K, H, W).

        Notes
        -----
        This method always runs eagerly, also inside a model compiled with
        ``torch.compile``. The PE is then built and cached outside the compiled
        graph, so with CUDA graphs (``mode="reduce-overhead"``) the cache does not
        live in the graph's memory pool, where the next replay would overwrite
        it; the compiled graph receives it as an input. Building it inside the
        graph would also need CPU kernels for the grid sizes, which do not load
        on every system.
        """
        H, W = target_hw
        cache = self._spatial_pe_cache
        if (
            cache is None
            or cache.shape[-2:] != (H, W)
            or cache.device != device
            or cache.dtype != dtype
        ):
            self._spatial_pe_cache = self._build_spatial_pe(H, W, device, dtype)
        return self._spatial_pe_cache

    def _upsample_cond_low(
        self, cond_low: torch.Tensor, target_hw: tuple[int, int]
    ) -> torch.Tensor:
        """
        Upsample the low-resolution conditioning to the target grid.

        FIR upsampling doubles the resolution; if the result does not match the
        target, it is resized bilinearly. Nearest upsampling goes straight to the
        target size.

        Parameters
        ----------
        cond_low : torch.Tensor
            Low-resolution conditioning of shape (B, C, Hc, Wc).

        target_hw : tuple[int, int]
            Target (H, W).

        Returns
        -------
        torch.Tensor
            Conditioning of shape (B, C, H, W).
        """
        # Already on the target grid (e.g. pre-upsampled by the reflection padder
        # to keep predictors aligned): FIR would upsample x2 and bilinearly
        # downsample back, smoothing the field for no reason.
        if tuple(cond_low.shape[-2:]) == tuple(target_hw):
            return cond_low
        if self.cond_upsample == "fir":
            up = fir_upsample(cond_low, self.fir_kernel)
        else:
            up = F.interpolate(cond_low, size=target_hw, mode="nearest")
        if up.shape[-2:] != target_hw:
            up = F.interpolate(up, size=target_hw, mode="bilinear", align_corners=False)
        return up


class ResBlock(nn.Module):
    """
    BigGAN-style residual block with additive noise-label conditioning.

    The block applies GroupNorm, activation, optional resampling, a 3x3
    convolution, adds a projection of the noise-label embedding, then GroupNorm,
    activation, dropout and a near-zero-initialised 3x3 convolution. The shortcut
    is resampled the same way and projected with a 1x1 convolution when the width
    or the resolution changes.

    Parameters
    ----------
    act : nn.Module
        Activation module (shared across blocks).

    in_ch : int
        Number of input channels.

    out_ch : int
        Number of output channels.

    emb_dim : int
        Number of features of the noise-label embedding.

    up : bool, optional
        Whether to upsample by 2. By default False.

    down : bool, optional
        Whether to downsample by 2. By default False.

    dropout : float, optional
        Dropout probability. By default 0.1.

    fir : bool, optional
        Whether to resample with FIR filters (otherwise nearest upsampling and
        average pooling). By default True.

    fir_kernel : tuple[int, ...], optional
        1-D FIR prototype kernel. By default (1, 3, 3, 1).

    skip_rescale : bool, optional
        Whether to divide the residual sum by ``sqrt(2)``. By default True.
    """

    def __init__(
        self,
        act: nn.Module,
        in_ch: int,
        out_ch: int,
        emb_dim: int,
        up: bool = False,
        down: bool = False,
        dropout: float = 0.1,
        fir: bool = True,
        fir_kernel: tuple[int, ...] = (1, 3, 3, 1),
        skip_rescale: bool = True,
    ) -> None:
        super().__init__()
        if up and down:
            raise ValueError("up and down are mutually exclusive.")

        self.act = act
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.up = up
        self.down = down
        self.fir = fir
        self.fir_kernel = fir_kernel
        self.skip_rescale = skip_rescale

        self.norm1 = nn.GroupNorm(
            num_groups=_num_groups(in_ch), num_channels=in_ch, eps=1e-6
        )
        self.conv1 = nn.Conv2d(
            in_channels=in_ch, out_channels=out_ch, kernel_size=3, padding=1
        )

        self.dense = nn.Linear(in_features=emb_dim, out_features=out_ch)
        nn.init.zeros_(self.dense.bias)

        self.norm2 = nn.GroupNorm(
            num_groups=_num_groups(out_ch), num_channels=out_ch, eps=1e-6
        )
        self.dropout = nn.Dropout(p=dropout)
        self.conv2 = nn.Conv2d(
            in_channels=out_ch, out_channels=out_ch, kernel_size=3, padding=1
        )
        _init_near_zero_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

        if in_ch != out_ch or up or down:
            self.skip_proj = nn.Conv2d(
                in_channels=in_ch, out_channels=out_ch, kernel_size=1
            )

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        """
        Apply the residual block.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape (B, in_ch, H, W).

        temb : torch.Tensor
            Noise-label embedding of shape (B, emb_dim).

        Returns
        -------
        torch.Tensor
            Output of shape (B, out_ch, H', W'), with (H', W') = (2H, 2W) if
            ``up``, (H/2, W/2) if ``down`` and (H, W) otherwise.
        """
        h = self.norm1(x)
        h = self.act(h)
        h = self._resample(h)
        x = self._resample(x)
        h = self.conv1(h)

        # Noise-label conditioning: (B, out_ch) -> (B, out_ch, 1, 1)
        temb_proj = self.act(temb)
        temb_proj = self.dense(temb_proj)
        h = h + temb_proj[:, :, None, None]

        h = self.norm2(h)
        h = self.act(h)
        h = self.dropout(h)
        h = self.conv2(h)

        if hasattr(self, "skip_proj"):
            x = self.skip_proj(x)
        if self.skip_rescale:
            return (x + h) / math.sqrt(2.0)
        return x + h

    def _resample(self, x: torch.Tensor) -> torch.Tensor:
        """
        Upsample or downsample by 2 according to the block configuration.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape (B, C, H, W).

        Returns
        -------
        torch.Tensor
            Resampled tensor, or ``x`` unchanged if the block neither upsamples
            nor downsamples.
        """
        if self.up:
            if self.fir:
                return fir_upsample(x, self.fir_kernel)
            return F.interpolate(x, scale_factor=2, mode="nearest")
        if self.down:
            if self.fir:
                return fir_downsample(x, self.fir_kernel)
            return F.avg_pool2d(x, 2, stride=2)
        return x


class AttnBlock(nn.Module):
    """
    Self-attention over spatial positions with GroupNorm pre-norm and a residual
    connection (DDPM++ attention block).

    Parameters
    ----------
    channels : int
        Number of input and output channels.

    skip_rescale : bool, optional
        Whether to divide the residual sum by ``sqrt(2)``. By default True.
    """

    def __init__(self, channels: int, skip_rescale: bool = True) -> None:
        super().__init__()
        self.channels = channels
        self.skip_rescale = skip_rescale
        self.norm = nn.GroupNorm(
            num_groups=_num_groups(channels), num_channels=channels, eps=1e-6
        )
        self.q = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=1)
        self.k = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=1)
        self.v = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=1)
        self.proj = nn.Conv2d(
            in_channels=channels, out_channels=channels, kernel_size=1
        )
        _init_near_zero_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the attention block.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape (B, C, H, W).

        Returns
        -------
        torch.Tensor
            Output of shape (B, C, H, W).
        """
        B, C, H, W = x.shape
        h = self.norm(x)

        # (B, C, H, W) -> (B, C, H*W)
        q = self.q(h).view(B, C, -1)
        k = self.k(h).view(B, C, -1)
        v = self.v(h).view(B, C, -1)

        # Attention weights between spatial positions: (B, H*W, H*W)
        w = torch.bmm(q.permute(0, 2, 1), k) * (C**-0.5)
        w = w.softmax(dim=-1)

        # (B, C, H*W) -> (B, C, H, W)
        h = torch.bmm(v, w.permute(0, 2, 1)).view(B, C, H, W)

        out = x + self.proj(h)
        if self.skip_rescale:
            return out / math.sqrt(2.0)
        return out


class PyramidDown(nn.Module):
    """
    Spatial downsampling by 2 (FIR or average pooling) followed by a 3x3
    convolution, for the progressive-input pyramid.

    Mirrors ``layerspp.Downsample(with_conv=True, fir=True)`` as used by
    ``cNCSNpp`` with ``progressive_input='residual'``: the pyramid is carried from
    level to level through a learnable convolution, not only downsampled.

    Parameters
    ----------
    in_ch : int
        Number of input channels.

    out_ch : int
        Number of output channels.

    fir : bool, optional
        Whether to downsample with a FIR filter (otherwise average pooling).
        By default True.

    fir_kernel : tuple[int, ...], optional
        1-D FIR prototype kernel. By default (1, 3, 3, 1).
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        fir: bool = True,
        fir_kernel: tuple[int, ...] = (1, 3, 3, 1),
    ) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.fir = fir
        self.fir_kernel = fir_kernel
        self.conv = nn.Conv2d(
            in_channels=in_ch, out_channels=out_ch, kernel_size=3, padding=1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Downsample and project the input.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape (B, in_ch, H, W).

        Returns
        -------
        torch.Tensor
            Output of shape (B, out_ch, H/2, W/2).
        """
        if self.fir:
            x = fir_downsample(x, self.fir_kernel)
        else:
            x = F.avg_pool2d(x, 2, stride=2)
        x = self.conv(x)
        return x


class NoiseEmbedMLP(nn.Module):
    """
    Embedding of a scalar noise label: sinusoidal positional embedding followed
    by a two-layer MLP with SiLU activation.

    Parameters
    ----------
    nf : int
        Size of the sinusoidal embedding. The output has ``4 * nf`` features.
    """

    def __init__(self, nf: int) -> None:
        super().__init__()
        emb_dim = nf * 4
        self.nf = nf
        self.emb_dim = emb_dim
        self.net = nn.Sequential(
            PositionalEmbedding(nf),
            nn.Linear(in_features=nf, out_features=emb_dim),
            nn.SiLU(),
            nn.Linear(in_features=emb_dim, out_features=emb_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Embed the noise labels.

        Parameters
        ----------
        t : torch.Tensor
            Noise label per sample, of shape (B,).

        Returns
        -------
        torch.Tensor
            Embedding of shape (B, 4 * nf).
        """
        return self.net(t)


class PositionalEmbedding(nn.Module):
    """
    Sinusoidal embedding of one scalar per sample.

    Parameters
    ----------
    dim : int
        Embedding size: ``dim // 2`` sine features followed by ``dim // 2`` cosine
        features, with frequencies spaced geometrically from 1 to 1/10000.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Embed the scalars.

        Parameters
        ----------
        t : torch.Tensor
            Scalars of shape (B,).

        Returns
        -------
        torch.Tensor
            Embedding of shape (B, 2 * (dim // 2)), in float32.
        """
        half = self.dim // 2
        steps = torch.arange(half, dtype=torch.float32, device=t.device)
        freqs = torch.exp(-math.log(10_000) * steps / (half - 1))
        # (B,) x (half,) -> (B, half)
        args = t[:, None].float() * freqs[None, :]
        return torch.cat([args.sin(), args.cos()], dim=-1)


def fir_downsample(
    x: torch.Tensor, kernel: tuple[int, ...] = (1, 3, 3, 1)
) -> torch.Tensor:
    """
    Downsample by 2 with a separable FIR low-pass filter.

    Parameters
    ----------
    x : torch.Tensor
        Input of shape (B, C, H, W).

    kernel : tuple[int, ...], optional
        1-D FIR prototype; the 2-D filter is its normalised outer product.
        By default (1, 3, 3, 1).

    Returns
    -------
    torch.Tensor
        Output of shape (B, C, H/2, W/2).
    """
    C = x.shape[1]
    k = _fir_kernel_2d(kernel, x.device, x.dtype)
    # (kH, kW) -> (C, 1, kH, kW): one depthwise filter per channel
    w = k.view(1, 1, *k.shape).expand(C, 1, -1, -1)
    pad = (k.shape[0] - 2) // 2
    x = F.pad(x, [pad, pad, pad, pad])
    return F.conv2d(x, w, stride=2, groups=C)


def fir_upsample(
    x: torch.Tensor, kernel: tuple[int, ...] = (1, 3, 3, 1)
) -> torch.Tensor:
    """
    Upsample by 2 with a transposed separable FIR filter.

    Parameters
    ----------
    x : torch.Tensor
        Input of shape (B, C, H, W).

    kernel : tuple[int, ...], optional
        1-D FIR prototype; the 2-D filter is its normalised outer product, scaled
        by 4 to preserve the mean. By default (1, 3, 3, 1).

    Returns
    -------
    torch.Tensor
        Output of shape (B, C, 2H, 2W).
    """
    C = x.shape[1]
    k = _fir_kernel_2d(kernel, x.device, x.dtype) * 4.0
    # (kH, kW) -> (C, 1, kH, kW): one depthwise filter per channel
    w = k.view(1, 1, *k.shape).expand(C, 1, -1, -1)
    kH = k.shape[0]
    pad = (kH - 2) // 2
    return F.conv_transpose2d(x, w, stride=2, padding=pad, groups=C)


def _fir_kernel_2d(
    kernel: tuple[int, ...], device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """
    Build a normalised 2-D FIR filter from a 1-D prototype.

    Parameters
    ----------
    kernel : tuple[int, ...]
        1-D FIR prototype.

    device : torch.device
        Device of the returned filter.

    dtype : torch.dtype
        Data type of the returned filter (computed in float32, then cast).

    Returns
    -------
    torch.Tensor
        Outer product of the prototype with itself, normalised to sum 1, of shape
        (len(kernel), len(kernel)).
    """
    k = torch.tensor(kernel, dtype=torch.float32, device=device)
    k = torch.outer(k, k)
    k = k / k.sum()
    return k.to(dtype)


def _num_groups(channels: int) -> int:
    """
    Number of GroupNorm groups for a given width: ``min(channels // 4, 32)``.

    Parameters
    ----------
    channels : int
        Number of channels.

    Returns
    -------
    int
        Number of groups.
    """
    return min(channels // 4, 32)


def _init_near_zero_(weight: torch.Tensor, scale: float = 1e-10) -> None:
    """
    Initialise a Conv2d weight in place with near-zero variance scaling.

    Matches ``default_init(scale=0)`` of score_sde_pytorch (mlde, Song et al.
    NCSN++): uniform with variance ``scale / fan_avg``, where ``scale = 1e-10``
    stands in for zero. The weights are vanishingly small (e.g. O(1e-7) for a 3x3
    convolution with 128 channels) but non-zero, so gradients propagate through a
    chain of "zero-initialised" layers from the first optimizer step. Biases are
    zeroed separately by the caller.

    Parameters
    ----------
    weight : torch.Tensor
        Conv2d weight of shape (out_ch, in_ch, kH, kW), modified in place.

    scale : float, optional
        Variance scale. By default 1e-10.

    Raises
    ------
    ValueError
        If ``weight`` is not 4-D.
    """
    if weight.dim() != 4:
        raise ValueError(f"expected 4D Conv2d weight, got {weight.dim()}D")
    out_ch, in_ch, kH, kW = weight.shape
    rf = kH * kW
    fan_avg = (in_ch + out_ch) * rf / 2.0
    bound = math.sqrt(3.0 * scale / fan_avg)
    nn.init.uniform_(weight, -bound, bound)
