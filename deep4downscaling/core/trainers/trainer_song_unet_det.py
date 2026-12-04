# SPDX-License-Identifier: MIT

"""
Deterministic SongUNet trainer for precipitation downscaling.

The SongUNet backbone is used as a pure regression model, bypassing the
diffusion process:

- the noisy-input slot ``x`` is filled with zeros (no noise is added),
- the noise label ``t`` is zero, so the noise embedding is a fixed vector,
- ``cond_low`` carries the normalized low-resolution predictors.

This keeps the full UNet capacity (multi-scale ResBlocks, FIR resampling,
self-attention) with deterministic training and any regression loss (Asym,
MseLoss, MaeLoss, ...).

Author: Jorge Baño-Medina
"""

import logging
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F

from deep4downscaling.core.trainers.trainer import Trainer
from deep4downscaling.deep.models.diffusion.patching import (
    assemble_cond_patches,
    build_train_patcher,
    validate_patched_cond_high,
)
from deep4downscaling.deep.models.unet.padding import build_padder

logger = logging.getLogger(__name__)


class SongUNetDetTrainer(Trainer):
    """
    Deterministic SongUNet trainer.

    Overrides ``model_backprop`` and ``predict_batch`` to call the SongUNet
    signature ``(x, t, cond_low, cond_high)`` instead of the default ``(x, f)``.
    No extra recipe keys are required; two optional ``training_params`` keys
    are read:

    - ``patching`` (with ``enabled: true``): CorrDiff-style training on random
      patches of a large domain, with a global positional embedding.
    - ``pad_to_multiple``: reflection padding of domains whose size is not a
      multiple of the UNet downsampling factor.

    Both are stored in the metadata so the downscaler reproduces them.

    Parameters
    ----------
    data : dict
        The ``data`` block of the recipe.

    dataloader : dict
        The ``dataloader`` block of the recipe.

    id_dir : str
        Run directory (``output_dir/run_ID``).

    model_info : dict
        The ``model_info`` block of the recipe.

    d4dpy : dict or None
        Custom pydataset class, or None (or empty) for the default one.

    tracker : dict, optional
        The ``tracker`` block of the recipe. By default None.

    normalizer_info_x : dict, optional
        Normalizer block of the predictors. By default None.

    normalizer_info_y : dict, optional
        Normalizer block of the predictands. By default None.

    normalizer_info_f : dict, optional
        Normalizer block of the forcings. By default None.

    hardware : dict, optional
        The ``hardware`` block of the recipe. By default None.
    """

    def __init__(
        self,
        data: dict,
        dataloader: dict,
        id_dir: str,
        model_info: dict,
        d4dpy: dict | None,
        tracker: dict | None = None,
        normalizer_info_x: dict | None = None,
        normalizer_info_y: dict | None = None,
        normalizer_info_f: dict | None = None,
        hardware: dict | None = None,
    ) -> None:
        """
        Build the trainer. See the class docstring for the parameters.
        """
        super().__init__(
            data=data,
            dataloader=dataloader,
            id_dir=id_dir,
            model_info=model_info,
            d4dpy=d4dpy,
            tracker=tracker,
            normalizer_info_x=normalizer_info_x,
            normalizer_info_y=normalizer_info_y,
            normalizer_info_f=normalizer_info_f,
            hardware=hardware,
        )

        # Patched training: cond_high = [img_lr_hr | forcing_hr | global_lr].
        self.patcher = None
        self.K_pe = 0
        self._patch_validated = False
        patch_cfg = (model_info.get("training_params") or {}).get("patching")
        if patch_cfg and patch_cfg.get("enabled", False):
            self.patcher, self.K_pe, resolved_cfg = build_train_patcher(
                patch_cfg, model_info["model_params"]["kwargs"]
            )
            self.metadata_dict["patching"] = resolved_cfg
            logger.info("Patched regressor training enabled: %s", resolved_cfg)

        # The padder is built on the first batch, when (H_y, W_y) are known.
        self.pad_multiple = (model_info.get("training_params") or {}).get(
            "pad_to_multiple"
        )
        self.padder = None
        if self.pad_multiple and self.patcher is not None:
            raise ValueError(
                "pad_to_multiple and patching are mutually exclusive: the patcher "
                "already reflection-pads the domain to a full patch cover."
            )

        logger.info("Deterministic SongUNet trainer ready")

    def model_backprop(
        self,
        model: torch.nn.Module,
        data: tuple,
        optimizer: torch.optim.Optimizer,
        loss_function: Callable,
        device: str | torch.device,
        is_this_training: bool = True,
        **kwargs: Any,
    ) -> torch.Tensor:
        """
        Run the deterministic SongUNet forward pass of one batch, compute the loss and backpropagate.

        Parameters
        ----------
        model : torch.nn.Module
            SongUNet, called as ``model(x, t, cond_low, cond_high)`` with
            ``x = 0``, ``t = 0`` and ``cond_low`` the predictors.

        data : tuple
            Batch ``(x, y, f)``: predictors (B, C_x, H_x, W_x), target
            (B, C_y, H_y, W_y) and high-resolution forcing (B, C_f, H_y, W_y)
            used as ``cond_high`` (e.g. orography), or the ``"N/A"`` sentinel
            when no forcing is configured.

        optimizer : torch.optim.Optimizer
            Optimizer whose gradients are reset.

        loss_function : Callable
            Loss called as ``loss_function(target, output)``.

        device : str or torch.device
            Device of the model.

        is_this_training : bool, optional
            Whether to backpropagate the loss. By default True.

        **kwargs : Any
            The ``training_params.kwargs`` of the recipe (unused).

        Returns
        -------
        torch.Tensor
            Detached loss of the batch.
        """
        x, y, f = self._prepare_batch_with_cond_high(data, device)

        optimizer.zero_grad(set_to_none=True)

        if self.patcher is not None:
            loss = self._patched_forward_loss(model, x, y, f, loss_function)
        else:
            with self._amp_ctx():
                prediction = self._forward_whole(model, x, y, f)
                # (B, C, H, W) -> (B, C, GP)
                loss = loss_function(
                    target=y.flatten(start_dim=2),
                    output=prediction.flatten(start_dim=2),
                )

        if is_this_training:
            self._backward(loss)

        return loss.detach()

    def predict_batch(
        self, model: torch.nn.Module, data: tuple, device: str | torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Predict one batch over the whole domain, for the training-time metrics.

        Parameters
        ----------
        model : torch.nn.Module
            SongUNet to evaluate.

        data : tuple
            Batch ``(x, y, f)``.

        device : str or torch.device
            Device of the model.

        Returns
        -------
        torch.Tensor
            Prediction, in the normalized space of the model, (B, C, GP).

        torch.Tensor
            Target, in the normalized space of the model, (B, C, GP).
        """
        x, y, f = self._prepare_batch_with_cond_high(data, device)
        with self._amp_ctx():
            prediction = self._forward_whole(model, x, y, f)
        # (B, C, H, W) -> (B, C, GP)
        return prediction.flatten(start_dim=2), y.flatten(start_dim=2)

    def _forward_whole(
        self,
        model: torch.nn.Module,
        x: torch.Tensor,
        y: torch.Tensor,
        f: torch.Tensor | None,
    ) -> torch.Tensor:
        """
        Run the deterministic forward pass over the whole domain.

        Call it under the autocast context.

        Parameters
        ----------
        model : torch.nn.Module
            SongUNet.

        x : torch.Tensor
            Normalized predictors (``cond_low``).

        y : torch.Tensor
            Normalized target, used for the shapes.

        f : torch.Tensor or None
            Normalized high-resolution forcing (``cond_high``), or None.

        Returns
        -------
        torch.Tensor
            Prediction on the grid of ``y``.

        Notes
        -----
        With padding the model runs on the padded grid and the prediction is
        cropped back before the loss, so the rim contributes no gradient.
        """
        B = y.shape[0]
        if self.pad_multiple and self.padder is None:
            self.padder = build_padder(self.pad_multiple, y.shape[-2:])
            if self.padder is not None:
                self.metadata_dict["padding"] = self.padder.as_config()
                logger.info(
                    "Reflection padding: %dx%d -> %dx%d (pad %s)",
                    self.padder.H,
                    self.padder.W,
                    self.padder.padded_H,
                    self.padder.padded_W,
                    self.padder.amounts,
                )
        t = torch.zeros(B, device=y.device)
        if self.padder is not None:
            x_in = torch.zeros(
                self.padder.padded_shape(B, y.shape[1]),
                device=y.device,
                dtype=y.dtype,
            )
            cond_low = self.padder.apply_cond_low(x)
            cond_high = self.padder.apply(f) if f is not None else None
        else:
            x_in = torch.zeros_like(y)
            cond_low, cond_high = x, f
        prediction = model(x=x_in, t=t, cond_low=cond_low, cond_high=cond_high)
        if self.padder is not None:
            prediction = self.padder.crop(prediction)
        return prediction

    def _check_metrics_support(self) -> None:
        """
        Fail early when training-time metrics are combined with patched training.

        Returns
        -------
        None
        """
        super()._check_metrics_support()
        if self.patcher is not None:
            raise ValueError(
                "training_params.metrics is not supported with patched regressor training."
            )

    def _patched_forward_loss(
        self,
        model: torch.nn.Module,
        x: torch.Tensor,
        y: torch.Tensor,
        f: torch.Tensor | None,
        loss_function: Callable,
    ) -> torch.Tensor:
        """
        Run the patched deterministic forward pass and compute the loss.

        The predictors are bilinearly upsampled to the high-resolution grid and
        random P x P patches are drawn. Each patch is conditioned on
        ``cond_high = [img_lr_hr | forcing_hr | global_lr]`` plus a global
        positional embedding, and the loss is computed on the target patches.

        Parameters
        ----------
        model : torch.nn.Module
            SongUNet.

        x : torch.Tensor
            Normalized predictors (B, C_x, H_x, W_x).

        y : torch.Tensor
            Normalized target (B, C_y, H, W).

        f : torch.Tensor or None
            Normalized high-resolution forcing (B, C_f, H, W), or None.

        loss_function : Callable
            Spatially invariant loss (e.g. MseLoss, MaeLoss).

        Returns
        -------
        torch.Tensor
            Loss over the patches.

        Raises
        ------
        ValueError
            On the first call, if ``cond_high_channels`` does not match the
            conditioning or the loss has per-gridpoint parameters (Asym-style),
            which cannot be cropped to random patches.
        """
        B, C_y, H, W = y.shape
        C_x = x.shape[1]
        C_f = f.shape[1] if f is not None else 0

        if not self._patch_validated:
            validate_patched_cond_high(
                self.model_params["kwargs"]["cond_high_channels"],
                C_x,
                C_y,
                C_f,
                stage="regressor",
            )
            if torch.is_tensor(getattr(loss_function, "shape", None)):
                raise ValueError(
                    "Patched regressor training needs a spatially-invariant loss "
                    "(e.g. MseLoss / MaeLoss). The configured loss carries "
                    "per-gridpoint parameters (Asym-style) that cannot be cropped "
                    "to random patches."
                )
            self._patch_validated = True

        x_hr = F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False)
        cond_local = x_hr if f is None else torch.cat([x_hr, f], dim=1)

        self.patcher.new_origins(H, W, y.device)
        cond_high, pos_embd = assemble_cond_patches(
            self.patcher, cond_local, x_hr, self.K_pe
        )
        y_patches = self.patcher.extract(y)
        Pn = self.patcher.patch_num
        x_in = torch.zeros(
            Pn * B, C_y, self.patcher.Py, self.patcher.Px,
            device=y.device, dtype=y.dtype,
        )
        t = torch.zeros(Pn * B, device=y.device)

        with self._amp_ctx():
            prediction = model(
                x=x_in, t=t, cond_low=None, cond_high=cond_high, pos_embd=pos_embd
            )
            # (Pn * B, C, Py, Px) -> (Pn * B, C, Py * Px)
            return loss_function(
                target=y_patches.flatten(start_dim=2),
                output=prediction.flatten(start_dim=2),
            )
