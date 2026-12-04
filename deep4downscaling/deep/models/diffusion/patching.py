# SPDX-License-Identifier: MIT

"""
Patch-based (multi-)diffusion utilities for CorrDiff-style downscaling on large
domains (Mardani et al. 2023; MultiDiffusion, Bar-Tal et al. 2023).

Self-contained port of the functional Modulus / PhysicsNeMo ``image_batching`` /
``image_fuse`` algorithm (the framework itself is not a dependency). It is shared
by the RESDIFF trainers and downscalers and by the deterministic SongUNet
regressor stage:

- ``GridPatching2D``: deterministic full-cover patch grid with an
  accumulate-and-average ``fuse`` (inference and regressor tiling).
- ``RandomPatching2D``: ``patch_num`` random patches per step (training, as in
  CorrDiff's patched training loop). No fuse.
- ``build_spatial_pe``: NeRF-style spatial positional embedding, shared with
  ``SongUNet`` so that the global PE gathered by a patcher is identical to the PE
  the model would compute over the full grid.
- ``assemble_cond_patches`` and ``run_regressor_patched``: assemble the per-patch
  conditioning ``[local crops | global_lr thumbnail]`` and the per-patch global
  positional embedding.

Conditioning layout of a patched SongUNet: all conditioning is delivered at the
high-resolution patch grid through ``cond_high`` (``cond_low_channels == 0``). Per
P x P patch::

    diffusion : x = residual crop (C_y)
                cond_high = [mean_hr (C_y) | img_lr_hr (C_x) | global_lr (C_x)]
    regressor : x = zeros (C_y)
                cond_high = [img_lr_hr (C_x) | forcing_hr (C_f) | global_lr (C_x)]
    both      : pos_embd = global spatial PE gathered per patch (4*K)

``img_lr_hr`` is the native low-resolution predictor stack bilinearly upsampled to
the high-resolution grid once before patching; ``global_lr`` is that whole field
bilinearly resized to P x P and appended on the channel dimension of every patch.

Author: Jorge Baño-Medina
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_spatial_pe(
    H: int, W: int, K: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """
    Build a NeRF-style spatial positional encoding over an (H, W) grid.

    For each frequency index k in [0, K-1] the channels are, in order,
    ``sin(2**k * 2*pi * y/H)``, ``cos(2**k * 2*pi * y/H)``,
    ``sin(2**k * 2*pi * x/W)`` and ``cos(2**k * 2*pi * x/W)``.

    Parameters
    ----------
    H : int
        Grid height.

    W : int
        Grid width.

    K : int
        Number of frequencies per axis. K = 1 matches the 4-channel spatial PE of
        CorrDiff (Mardani et al. 2023).

    device : torch.device
        Device of the returned tensor.

    dtype : torch.dtype
        Data type of the returned tensor.

    Returns
    -------
    torch.Tensor
        Positional encoding of shape (1, 4*K, H, W).

    Notes
    -----
    This is the single source of truth for the PE: ``SongUNet._build_spatial_pe``
    delegates here, and the patchers build the full-domain PE with this function
    and gather per-patch crops, so the PE of a patch is exactly the slice of the
    full-domain PE at its location.
    """
    y = torch.arange(H, device=device, dtype=dtype).view(H, 1) / H  # (H, 1)
    x = torch.arange(W, device=device, dtype=dtype).view(1, W) / W  # (1, W)
    freqs = (2.0 ** torch.arange(K, device=device, dtype=dtype)) * (2.0 * math.pi)
    chans = []
    for f in freqs:
        chans.append((f * y).sin().expand(H, W))
        chans.append((f * y).cos().expand(H, W))
        chans.append((f * x).sin().expand(H, W))
        chans.append((f * x).cos().expand(H, W))
    # 4K x (H, W) -> (1, 4K, H, W)
    return torch.stack(chans, dim=0).unsqueeze(0)


def validate_patch_shape(patch_shape: Sequence[int], num_levels: int) -> None:
    """
    Check that a patch shape can be processed by a SongUNet.

    A SongUNet with ``num_levels`` levels halves the resolution ``num_levels - 1``
    times, so each spatial dimension it processes must be a multiple of
    ``2 ** (num_levels - 1)``; otherwise the encoder and decoder sizes do not match
    at the skip connections. The patch is what the network sees, so it must
    satisfy the constraint (patching does not fix the divisibility of the full
    grid).

    Parameters
    ----------
    patch_shape : Sequence[int]
        Patch shape (Py, Px).

    num_levels : int
        Number of SongUNet levels, i.e. ``len(ch_mult)``.

    Raises
    ------
    ValueError
        If ``Py`` or ``Px`` is not a multiple of ``2 ** (num_levels - 1)``.
    """
    div = 2 ** (num_levels - 1)
    py, px = patch_shape
    if py % div != 0 or px % div != 0:
        raise ValueError(
            f"patch_shape {tuple(patch_shape)} must be a multiple of "
            f"2^(num_levels-1) = {div} (num_levels = len(ch_mult) = {num_levels}); "
            f"got remainders ({py % div}, {px % div}). Choose a patch shape that is "
            f"divisible by {div} on both axes."
        )


class GridPatching2D:
    """
    Regular full-cover patch grid with reflection padding and an
    accumulate-and-average ``fuse`` that drops the outer ``boundary_pix`` ring of
    each patch.

    ``fuse(apply(x)) == x`` on the original domain: every patch is an exact crop of
    the same padded field, so overlapping pixels average identical values and, once
    the padding is cropped, the full field is recovered. When the patch covers the
    whole image, the patcher is a single full-domain window and both ``apply`` and
    ``fuse`` are the identity.

    Parameters
    ----------
    img_shape : Sequence[int]
        Full-domain shape (H, W).

    patch_shape : Sequence[int]
        Patch shape (Py, Px), at most (H, W).

    overlap_pix : int, optional
        Overlap between neighbouring patches, in pixels. By default 4.

    boundary_pix : int, optional
        Width of the outer ring of each patch that is dropped by ``fuse``. Must
        not exceed ``overlap_pix``. By default 2.

    Raises
    ------
    ValueError
        If ``overlap_pix < boundary_pix``, if the patch is larger than the image,
        or if the resulting stride is not positive.
    """

    def __init__(
        self,
        img_shape: Sequence[int],
        patch_shape: Sequence[int],
        overlap_pix: int = 4,
        boundary_pix: int = 2,
    ) -> None:
        if overlap_pix < boundary_pix:
            raise ValueError(
                f"overlap_pix ({overlap_pix}) must be >= boundary_pix "
                f"({boundary_pix}) so kept interiors still overlap (no seams)."
            )
        self.H, self.W = int(img_shape[0]), int(img_shape[1])
        self.Py, self.Px = int(patch_shape[0]), int(patch_shape[1])
        if self.Py > self.H or self.Px > self.W:
            raise ValueError(
                f"patch_shape {(self.Py, self.Px)} must be <= img_shape "
                f"{(self.H, self.W)} on both axes."
            )
        self.overlap = overlap_pix
        self.boundary = boundary_pix

        py = _axis_plan(self.H, self.Py, overlap_pix, boundary_pix)
        px = _axis_plan(self.W, self.Px, overlap_pix, boundary_pix)
        self._py, self._px = py, px
        self.by, self.bx = py["boundary_eff"], px["boundary_eff"]
        self.pad = (
            px["pad_before"],
            px["pad_after"],
            py["pad_before"],
            py["pad_after"],
        )
        self.padded_H = py["pad_before"] + self.H + py["pad_after"]
        self.padded_W = px["pad_before"] + self.W + px["pad_after"]
        self.origins = [(y0, x0) for y0 in py["origins"] for x0 in px["origins"]]
        self.patch_num = len(self.origins)
        self.active = self.Py < self.H or self.Px < self.W

    def new_origins(self, *args: object, **kwargs: object) -> None:
        """
        Do nothing: the grid origins are fixed at construction.

        Kept for API parity with ``RandomPatching2D.new_origins``.

        Parameters
        ----------
        *args : object
            Ignored.

        **kwargs : object
            Ignored.
        """
        return None

    def extract(self, field: torch.Tensor) -> torch.Tensor:
        """
        Reflection-pad a full-domain tensor and slice all grid patches.

        Parameters
        ----------
        field : torch.Tensor
            Full-domain tensor of shape (B, C, H, W).

        Returns
        -------
        torch.Tensor
            Patches of shape (patch_num * B, C, Py, Px), patch-major (index
            ``p * B + b``).
        """
        return _extract_patches(self._pad(field), self.origins, self.Py, self.Px)

    def apply(
        self, field: torch.Tensor, additional_input: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        Extract the grid patches, optionally appending the same extra input to
        every patch on the channel dimension (name follows Modulus).

        Parameters
        ----------
        field : torch.Tensor
            Full-domain tensor of shape (B, C, H, W).

        additional_input : torch.Tensor or None, optional
            Tensor of shape (B, C_add, Py, Px) appended to the patches of each
            sample. By default None.

        Returns
        -------
        torch.Tensor
            Patches of shape (patch_num * B, C + C_add, Py, Px).
        """
        patches = self.extract(field)
        if additional_input is not None:
            # (B, C_add, Py, Px) -> (patch_num * B, C_add, Py, Px)
            add = additional_input.repeat(self.patch_num, 1, 1, 1)
            patches = torch.cat([patches, add], dim=1)
        return patches

    def fuse(self, patches: torch.Tensor) -> torch.Tensor:
        """
        Accumulate and average the patch interiors back to the full domain.

        The outer ``boundary_pix`` ring of each patch is dropped; the remaining
        interior is summed into a padded accumulator and divided by the coverage
        count, then the reflection padding is cropped off.

        Parameters
        ----------
        patches : torch.Tensor
            Patches of shape (patch_num * B, C, Py, Px), patch-major.

        Returns
        -------
        torch.Tensor
            Full-domain tensor of shape (B, C, H, W), or ``patches`` unchanged for
            a single full-domain window.
        """
        if not self.active:
            return patches
        B = patches.shape[0] // self.patch_num
        C = patches.shape[1]
        dev, dt = patches.device, patches.dtype
        out = torch.zeros(B, C, self.padded_H, self.padded_W, device=dev, dtype=dt)
        cnt = torch.zeros(1, 1, self.padded_H, self.padded_W, device=dev, dtype=dt)
        by, bx = self.by, self.bx
        for p, (y0, x0) in enumerate(self.origins):
            blk = patches[p * B : (p + 1) * B]  # (B, C, Py, Px)
            ys, ye = y0 + by, y0 + self.Py - by
            xs, xe = x0 + bx, x0 + self.Px - bx
            out[:, :, ys:ye, xs:xe] += blk[:, :, by : self.Py - by, bx : self.Px - bx]
            cnt[:, :, ys:ye, xs:xe] += 1.0
        # The clamp only matters on the uncovered padding rim, cropped below
        out = out / cnt.clamp(min=1.0)
        pl, _, pt, _ = self.pad
        return out[:, :, pt : pt + self.H, pl : pl + self.W]

    def _pad(self, x: torch.Tensor) -> torch.Tensor:
        """
        Reflection-pad a full-domain tensor to the padded grid.

        Parameters
        ----------
        x : torch.Tensor
            Tensor of shape (B, C, H, W).

        Returns
        -------
        torch.Tensor
            Tensor of shape (B, C, padded_H, padded_W), or ``x`` unchanged when no
            padding is needed.
        """
        if self.pad == (0, 0, 0, 0):
            return x
        return F.pad(x, self.pad, mode="reflect")


class RandomPatching2D:
    """
    Extract ``patch_num`` random P x P patches per step, shared across the batch,
    as in CorrDiff's patched training.

    There is no reflection padding (origins are sampled fully in bounds) and no
    fuse (the diffusion loss is computed directly on the patches). Call
    ``new_origins`` once per step, then ``extract`` each of the aligned
    full-domain tensors (residual, conditioning, PE).

    Parameters
    ----------
    patch_shape : Sequence[int]
        Patch shape (Py, Px).

    patch_num : int, optional
        Number of patches per step. By default 8.
    """

    def __init__(self, patch_shape: Sequence[int], patch_num: int = 8) -> None:
        self.Py, self.Px = int(patch_shape[0]), int(patch_shape[1])
        self.patch_num = int(patch_num)
        self.origins = None

    def new_origins(
        self,
        H: int,
        W: int,
        device: torch.device | str | None,
        generator: torch.Generator | None = None,
    ) -> None:
        """
        Sample new patch origins uniformly within an (H, W) domain.

        Parameters
        ----------
        H : int
            Domain height.

        W : int
            Domain width.

        device : torch.device, str or None
            Unused (the origins are sampled on the CPU); kept for API parity with
            the callers.

        generator : torch.Generator or None, optional
            Random generator for ``torch.randint``. By default None (global RNG).

        Raises
        ------
        ValueError
            If the patch is larger than the domain.
        """
        if self.Py > H or self.Px > W:
            raise ValueError(
                f"patch_shape {(self.Py, self.Px)} must be <= img_shape {(H, W)}."
            )
        max_y, max_x = H - self.Py, W - self.Px
        ys = torch.randint(0, max_y + 1, (self.patch_num,), generator=generator)
        xs = torch.randint(0, max_x + 1, (self.patch_num,), generator=generator)
        self.origins = [(int(y), int(x)) for y, x in zip(ys, xs)]

    def extract(self, field: torch.Tensor) -> torch.Tensor:
        """
        Slice the patches at the current origins.

        Parameters
        ----------
        field : torch.Tensor
            Full-domain tensor of shape (B, C, H, W).

        Returns
        -------
        torch.Tensor
            Patches of shape (patch_num * B, C, Py, Px), patch-major (index
            ``p * B + b``).

        Raises
        ------
        RuntimeError
            If ``new_origins`` has not been called yet.
        """
        if self.origins is None:
            raise RuntimeError("call new_origins(H, W, device) before extract().")
        return _extract_patches(field, self.origins, self.Py, self.Px)


def assemble_cond_patches(
    patcher: GridPatching2D | RandomPatching2D,
    cond_local_full: torch.Tensor,
    global_source_full: torch.Tensor,
    K: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """
    Build the per-patch conditioning at the current origins of a patcher.

    For ``RandomPatching2D``, call ``patcher.new_origins(...)`` first. The result
    is::

        cond_high = [local crops of cond_local_full | global_lr thumbnail]
        pos_embd  = per-patch crop of the full-domain spatial PE (None if K == 0)

    where ``global_lr`` is ``global_source_full`` bilinearly resized to (Py, Px),
    the same thumbnail for every patch.

    Parameters
    ----------
    patcher : GridPatching2D or RandomPatching2D
        Patcher whose origins define the patches.

    cond_local_full : torch.Tensor
        Full-domain local conditioning of shape (B, C_local, H, W).

    global_source_full : torch.Tensor
        Full-domain field of shape (B, C_global, H', W') resized into the global
        thumbnail.

    K : int
        Number of spatial PE frequencies (0 disables the PE).

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor or None]
        ``cond_high`` of shape (patch_num * B, C_local + C_global, Py, Px) and
        ``pos_embd`` of shape (patch_num * B, 4*K, Py, Px), or None if K == 0.
    """
    B, _, H, W = cond_local_full.shape
    dev, dt = cond_local_full.device, cond_local_full.dtype

    global_lr = F.interpolate(
        global_source_full,
        size=(patcher.Py, patcher.Px),
        mode="bilinear",
        align_corners=False,
    )
    if hasattr(patcher, "apply"):
        cond_high = patcher.apply(cond_local_full, additional_input=global_lr)
    else:
        local_patches = patcher.extract(cond_local_full)
        # (B, C_global, Py, Px) -> (patch_num * B, C_global, Py, Px)
        global_patches = global_lr.repeat(patcher.patch_num, 1, 1, 1)
        cond_high = torch.cat([local_patches, global_patches], dim=1)

    pos_embd = None
    if K > 0:
        # (1, 4K, H, W) -> (B, 4K, H, W)
        pe_full = build_spatial_pe(H, W, K, dev, dt).expand(B, -1, -1, -1)
        pos_embd = patcher.extract(pe_full)
    return cond_high, pos_embd


def build_train_patcher(
    cfg: dict, backbone_kwargs: dict
) -> tuple[RandomPatching2D, int, dict]:
    """
    Build the training-time ``RandomPatching2D`` from a ``patching`` recipe block
    and validate the backbone layout.

    Only the parts of the layout that do not need runtime channel counts are
    checked here (``cond_low_channels``, ``spatial_pe_freqs`` and the patch-shape
    divisibility). ``cond_high_channels`` is checked once the first batch reveals
    C_x, C_y and C_f, with ``validate_patched_cond_high``. Shared by
    ``trainer_resdiff`` and ``trainer_song_unet_det``.

    Parameters
    ----------
    cfg : dict
        Patching block with keys ``patch_shape_y`` and ``patch_shape_x`` and,
        optionally, ``overlap_pix`` (default 4), ``boundary_pix`` (default 2) and
        ``patch_num`` (default 8).

    backbone_kwargs : dict
        Keyword arguments of the SongUNet backbone.

    Returns
    -------
    tuple[RandomPatching2D, int, dict]
        The patcher, the number K of spatial PE frequencies and the resolved patch
        configuration (persisted in the run metadata and read back by
        ``build_grid_patcher``).

    Raises
    ------
    ValueError
        If ``cond_low_channels != 0``, if ``spatial_pe_freqs < 1`` or if the patch
        shape is not compatible with ``ch_mult``.
    """
    py, px = int(cfg["patch_shape_y"]), int(cfg["patch_shape_x"])
    overlap = int(cfg.get("overlap_pix", 4))
    boundary = int(cfg.get("boundary_pix", 2))
    patch_num = int(cfg.get("patch_num", 8))

    if int(backbone_kwargs.get("cond_low_channels", 0)) != 0:
        raise ValueError(
            "patched runs require the backbone's cond_low_channels: 0 — all "
            "conditioning is delivered at the HR patch grid via cond_high."
        )
    K = int(backbone_kwargs.get("spatial_pe_freqs", 0))
    if K < 1:
        raise ValueError(
            "patched runs require spatial_pe_freqs >= 1 so each patch receives a "
            "GLOBAL positional embedding (its location in the full domain)."
        )
    validate_patch_shape((py, px), len(backbone_kwargs.get("ch_mult", (1,))))

    patcher = RandomPatching2D((py, px), patch_num=patch_num)
    patch_cfg = {
        "enabled": True,
        "patch_shape_y": py,
        "patch_shape_x": px,
        "overlap_pix": overlap,
        "boundary_pix": boundary,
        "patch_num": patch_num,
        "K": K,
    }
    return patcher, K, patch_cfg


def build_grid_patcher(
    patch_cfg: dict, img_shape: Sequence[int]
) -> tuple[GridPatching2D, int]:
    """
    Rebuild the inference-time ``GridPatching2D`` from a persisted patch
    configuration.

    Parameters
    ----------
    patch_cfg : dict
        Patch configuration as stored in the run metadata by
        ``build_train_patcher``.

    img_shape : Sequence[int]
        Full-domain shape (H, W).

    Returns
    -------
    tuple[GridPatching2D, int]
        The patcher and the number K of spatial PE frequencies.
    """
    patcher = GridPatching2D(
        img_shape,
        (patch_cfg["patch_shape_y"], patch_cfg["patch_shape_x"]),
        overlap_pix=patch_cfg.get("overlap_pix", 4),
        boundary_pix=patch_cfg.get("boundary_pix", 2),
    )
    return patcher, int(patch_cfg["K"])


def validate_patched_cond_high(
    cond_high_channels: int, C_x: int, C_y: int, C_f: int, stage: str
) -> None:
    """
    Check that the backbone's ``cond_high_channels`` matches the assembled patched
    conditioning ``[local crops | global_lr thumbnail]``.

    Called on the first training batch (and at inference), once C_x, C_y and C_f
    are known.

    Parameters
    ----------
    cond_high_channels : int
        ``cond_high_channels`` declared by the backbone.

    C_x : int
        Number of predictor channels.

    C_y : int
        Number of predictand channels.

    C_f : int
        Number of high-resolution forcing channels.

    stage : str
        ``"diffusion"`` (expects ``C_y + 2 * C_x``) or ``"regressor"`` (expects
        ``2 * C_x + C_f``).

    Raises
    ------
    ValueError
        If ``stage`` is unknown or the channel count does not match.
    """
    if stage == "diffusion":
        expected, layout = C_y + 2 * C_x, f"C_y({C_y}) + 2*C_x({C_x})"
    elif stage == "regressor":
        expected, layout = 2 * C_x + C_f, f"2*C_x({C_x}) + C_f({C_f})"
    else:
        raise ValueError(f"unknown stage '{stage}'")
    if int(cond_high_channels) != expected:
        raise ValueError(
            f"patched {stage}: backbone cond_high_channels must be {expected} "
            f"(= {layout}), got {cond_high_channels}. The patched conditioning is "
            f"[local crops | global_lr thumbnail]."
        )


def run_regressor_patched(
    model: nn.Module,
    cond_low_hr: torch.Tensor,
    forcing_hr: torch.Tensor | None,
    patcher: GridPatching2D,
    K: int,
    C_y: int,
) -> torch.Tensor:
    """
    Run a patched SongUNet regressor on the full domain: grid apply, forward and
    fuse.

    Shared by ``downscaler_song_unet_det``, ``downscaler_resdiff`` and
    ``pydataset_resdiff`` so the three call sites stay identical.

    Parameters
    ----------
    model : nn.Module
        Patched SongUNet regressor (``cond_low_channels=0``).

    cond_low_hr : torch.Tensor
        Normalized low-resolution predictors already upsampled to the
        high-resolution grid, of shape (B, C_x, H, W).

    forcing_hr : torch.Tensor or None
        High-resolution forcing (e.g. orography) of shape (B, C_f, H, W), or None.

    patcher : GridPatching2D
        Grid patcher matching the regressor's training geometry.

    K : int
        ``spatial_pe_freqs`` of the regressor backbone.

    C_y : int
        Number of predictand channels (the model's ``in_channels``).

    Returns
    -------
    torch.Tensor
        Fused mean prediction of shape (B, C_y, H, W).
    """
    B, _, H, W = cond_low_hr.shape
    dev, dt = cond_low_hr.device, cond_low_hr.dtype
    patcher.new_origins(H, W, dev)

    if forcing_hr is None:
        cond_local = cond_low_hr
    else:
        cond_local = torch.cat([cond_low_hr, forcing_hr], dim=1)
    cond_high, pos_embd = assemble_cond_patches(patcher, cond_local, cond_low_hr, K)

    Pn = patcher.patch_num
    x_in = torch.zeros(Pn * B, C_y, patcher.Py, patcher.Px, device=dev, dtype=dt)
    t = torch.zeros(Pn * B, device=dev)
    out_patches = model(
        x=x_in, t=t, cond_low=None, cond_high=cond_high, pos_embd=pos_embd
    )
    return patcher.fuse(out_patches)


def _extract_patches(
    field: torch.Tensor,
    origins: Sequence[tuple[int, int]],
    patch_y: int,
    patch_x: int,
) -> torch.Tensor:
    """
    Slice patch_y x patch_x windows at the given origins and stack them on the
    batch dimension.

    The order is patch-major, batch-minor: index ``p * B + b`` is patch ``p`` of
    sample ``b``. All patchers, the global-PE gather and the fuse use this order,
    so residual, conditioning and PE stay aligned.

    Parameters
    ----------
    field : torch.Tensor
        Tensor of shape (B, C, H, W), already padded (grid patcher) or with
        origins guaranteed in bounds (random patcher).

    origins : Sequence[tuple[int, int]]
        Top-left corners (y0, x0) of the patches.

    patch_y : int
        Patch height.

    patch_x : int
        Patch width.

    Returns
    -------
    torch.Tensor
        Patches of shape (len(origins) * B, C, patch_y, patch_x).
    """
    patches = [
        field[:, :, y0 : y0 + patch_y, x0 : x0 + patch_x] for (y0, x0) in origins
    ]
    return torch.cat(patches, dim=0)


def _axis_plan(size: int, patch: int, overlap: int, boundary: int) -> dict:
    """
    Tiling plan along one axis.

    When ``patch >= size`` the axis is not patched (single window, no reflection
    pad, no boundary crop). Otherwise the stride is
    ``patch - overlap - boundary``, the number of patches is
    ``ceil(size / stride)``, the leading edge is reflection-padded by ``boundary``
    and the trailing edge by whatever makes the grid even.

    Parameters
    ----------
    size : int
        Length of the axis.

    patch : int
        Patch length along the axis.

    overlap : int
        Overlap between neighbouring patches.

    boundary : int
        Width of the boundary ring dropped by the fuse.

    Returns
    -------
    dict
        Plan with keys ``num``, ``stride``, ``origins``, ``pad_before``,
        ``pad_after`` and ``boundary_eff``.

    Raises
    ------
    ValueError
        If the stride is not positive.
    """
    if patch >= size:
        return {
            "num": 1,
            "stride": patch,
            "origins": [0],
            "pad_before": 0,
            "pad_after": 0,
            "boundary_eff": 0,
        }
    stride = patch - overlap - boundary
    if stride <= 0:
        raise ValueError(
            f"patch ({patch}) - overlap ({overlap}) - boundary ({boundary}) = "
            f"{stride} must be > 0."
        )
    num = math.ceil(size / stride)
    pad_before = boundary
    padded = (num - 1) * stride + patch
    pad_after = padded - pad_before - size
    origins = [i * stride for i in range(num)]
    return {
        "num": num,
        "stride": stride,
        "origins": origins,
        "pad_before": pad_before,
        "pad_after": pad_after,
        "boundary_eff": boundary,
    }
