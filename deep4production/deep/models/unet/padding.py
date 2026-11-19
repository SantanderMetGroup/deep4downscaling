# SPDX-License-Identifier: MIT

"""
Reflection padding for whole-domain training on grids whose size is not a multiple
of ``2 ** (len(ch_mult) - 1)``.

A SongUNet halves its spatial dimensions once per level and doubles them back in
the decoder, so the skip concatenations only line up when H and W are multiples of
``2 ** (num_levels - 1)``. CORDEX grids rarely are (e.g. EUR-12i is 341x352, and
341 = 11 * 31 cannot be halved even once).

The padder reflection-pads the predictand grid up to the next multiple, the model
runs on the padded grid, and the prediction is cropped back before the loss, so
the padded rim never contributes a gradient and no loss function needs a mask.
Predictors are upsampled to the native grid first and padded afterwards, which
keeps every predictor pixel over its true location (interpolating straight to the
padded extent would stretch the low-resolution field over a domain it does not
cover).

Not needed with patching: ``GridPatching2D`` already reflection-pads internally to
build a full patch cover, so the two are mutually exclusive.

Author: Jorge Baño-Medina
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F


class ReflectPadder:
    """
    Reflection padder for a fixed (H, W) predictand grid.

    ``apply`` and ``apply_cond_low`` move tensors onto the padded grid the model is
    trained on, and ``crop`` brings a model output back to the native grid, so that
    ``crop(apply(x)) == x`` exactly. The padding is centred on each axis (see
    ``pad_plan``).

    Parameters
    ----------
    img_shape : Sequence[int]
        Native predictand grid (H, W).

    multiple : int
        The padded H and W are the smallest multiples of this value that are not
        smaller than H and W.

    Raises
    ------
    ValueError
        If ``multiple < 1``, or if a pad is not strictly smaller than the
        corresponding dimension (a limit of ``F.pad(mode="reflect")``).
    """

    def __init__(self, img_shape: Sequence[int], multiple: int) -> None:
        self.H, self.W = int(img_shape[0]), int(img_shape[1])
        self.multiple = int(multiple)
        self.amounts = pad_plan(self.H, self.W, self.multiple)
        left, right, top, bottom = self.amounts
        if max(left, right) >= self.W or max(top, bottom) >= self.H:
            raise ValueError(
                f"pad_to_multiple={self.multiple} needs pad {self.amounts} on a "
                f"{self.H}x{self.W} grid, which exceeds what reflection padding "
                f"allows. Use a smaller multiple (a shallower ch_mult) or crop."
            )
        self.padded_H, self.padded_W = self.H + top + bottom, self.W + left + right
        self.active = any(self.amounts)

    def padded_shape(self, *leading: int) -> tuple[int, ...]:
        """
        Shape of a tensor on the padded grid, e.g. to allocate the model input.

        Parameters
        ----------
        *leading : int
            Leading dimensions (e.g. batch and channels).

        Returns
        -------
        tuple[int, ...]
            ``(*leading, padded_H, padded_W)``.
        """
        return (*leading, self.padded_H, self.padded_W)

    def as_config(self) -> dict:
        """
        Serializable geometry, persisted in the run metadata for inference.

        Returns
        -------
        dict
            Padding block accepted by ``build_padder``, with keys ``enabled``,
            ``pad_to_multiple``, ``amounts``, ``H``, ``W``, ``padded_H`` and
            ``padded_W``.
        """
        return {
            "enabled": True,
            "pad_to_multiple": self.multiple,
            "amounts": list(self.amounts),
            "H": self.H,
            "W": self.W,
            "padded_H": self.padded_H,
            "padded_W": self.padded_W,
        }

    def apply(self, field: torch.Tensor | None) -> torch.Tensor | None:
        """
        Reflection-pad a tensor on the predictand grid.

        Parameters
        ----------
        field : torch.Tensor or None
            Tensor of shape (..., H, W). None is returned unchanged.

        Returns
        -------
        torch.Tensor or None
            Tensor of shape (..., padded_H, padded_W), or ``field`` unchanged when
            it is None or no padding is needed.

        Raises
        ------
        ValueError
            If the last two dimensions of ``field`` are not (H, W).
        """
        if field is None or not self.active:
            return field
        if tuple(field.shape[-2:]) != (self.H, self.W):
            raise ValueError(
                f"padder expects a {self.H}x{self.W} field, got "
                f"{tuple(field.shape[-2:])}."
            )
        return F.pad(field, self.amounts, mode="reflect")

    def apply_cond_low(self, x: torch.Tensor | None) -> torch.Tensor | None:
        """
        Bring native low-resolution predictors onto the padded grid.

        The predictors are bilinearly upsampled to (H, W) first and then
        reflection-padded, so they stay geographically aligned with the target
        (see the module docstring).

        Parameters
        ----------
        x : torch.Tensor or None
            Predictors of shape (B, C, Hc, Wc). None is returned unchanged.

        Returns
        -------
        torch.Tensor or None
            Predictors of shape (B, C, padded_H, padded_W), or ``x`` unchanged
            when it is None or no padding is needed.

        Raises
        ------
        ValueError
            If ``x`` is not 4-D (lagged predictors must be flattened onto the
            channel dimension first).
        """
        if x is None or not self.active:
            return x
        if x.dim() != 4:
            raise ValueError(
                f"padded cond_low must be (B, C, H, W); got {tuple(x.shape)}. "
                "Lagged predictors must be flattened onto the channel dim first."
            )
        x = F.interpolate(
            x, size=(self.H, self.W), mode="bilinear", align_corners=False
        )
        return F.pad(x, self.amounts, mode="reflect")

    def crop(self, field: torch.Tensor | None) -> torch.Tensor | None:
        """
        Crop a tensor on the padded grid back to the native grid.

        Parameters
        ----------
        field : torch.Tensor or None
            Tensor of shape (..., padded_H, padded_W). None is returned unchanged.

        Returns
        -------
        torch.Tensor or None
            View of shape (..., H, W), or ``field`` unchanged when it is None or no
            padding is needed.

        Raises
        ------
        ValueError
            If the last two dimensions of ``field`` are not (padded_H, padded_W).
        """
        if field is None or not self.active:
            return field
        if tuple(field.shape[-2:]) != (self.padded_H, self.padded_W):
            raise ValueError(
                f"padder expects a {self.padded_H}x{self.padded_W} field to crop, "
                f"got {tuple(field.shape[-2:])}."
            )
        left, _, top, _ = self.amounts
        return field[..., top : top + self.H, left : left + self.W]


def build_padder(
    cfg: dict | int | bool | None, img_shape: Sequence[int]
) -> ReflectPadder | None:
    """
    Build a ``ReflectPadder`` from a recipe value or a persisted metadata block.

    Parameters
    ----------
    cfg : dict, int, bool or None
        Either the recipe value ``pad_to_multiple`` (an int; None, False or a
        value <= 1 disable padding) or a ``padding`` metadata block as written by
        ``ReflectPadder.as_config`` (disabled unless ``enabled`` is true).

    img_shape : Sequence[int]
        Current predictand grid (H, W).

    Returns
    -------
    ReflectPadder or None
        The padder, or None when padding is disabled or the grid already divides
        evenly (so callers keep their fast path).

    Raises
    ------
    ValueError
        If a persisted block was built for a different grid than ``img_shape``
        (the recomputed padding would silently differ from training).
    """
    if cfg is None or cfg is False:
        return None
    if isinstance(cfg, dict):
        if not cfg.get("enabled", False):
            return None
        multiple = cfg["pad_to_multiple"]
        if "H" in cfg and (int(cfg["H"]), int(cfg["W"])) != tuple(map(int, img_shape)):
            raise ValueError(
                f"padding metadata was built for a {cfg['H']}x{cfg['W']} grid but "
                f"the current predictand grid is {img_shape[0]}x{img_shape[1]}."
            )
    else:
        multiple = cfg
    if int(multiple) <= 1:
        return None
    padder = ReflectPadder(img_shape, multiple)
    return padder if padder.active else None


def pad_plan(H: int, W: int, multiple: int) -> tuple[int, int, int, int]:
    """
    Reflection pad that brings (H, W) up to the next multiple, centred on each axis.

    Parameters
    ----------
    H : int
        Grid height.

    W : int
        Grid width.

    multiple : int
        Target multiple for both dimensions.

    Returns
    -------
    tuple[int, int, int, int]
        ``(left, right, top, bottom)`` pad amounts, in the order expected by
        ``F.pad``. When the fill is odd, the extra pixel goes right or bottom.

    Raises
    ------
    ValueError
        If ``multiple < 1``.
    """
    m = int(multiple)
    if m < 1:
        raise ValueError(f"pad_to_multiple must be >= 1, got {m}.")
    ph, pw = (-int(H)) % m, (-int(W)) % m
    return (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2)
