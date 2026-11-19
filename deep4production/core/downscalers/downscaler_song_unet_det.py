# SPDX-License-Identifier: MIT

"""
Deterministic SongUNet downscaler.

Mirrors the inference side of ``trainer_song_unet_det``: the SongUNet is
called with zeros as the noisy input (``x``), a noise label fixed at 0 (``t``)
and the preprocessed low-resolution predictors as ``cond_low``. Optional
patched (tiled) and padded inference are rebuilt from the checkpoint
metadata. Preprocessing and postprocessing are inherited from the base
downscaler.

Author: Jorge Baño-Medina
"""

import logging

import torch
import torch.nn.functional as F

from deep4production.core.downscalers.downscaler import Downscaler
from deep4production.deep.models.diffusion.patching import (
    build_grid_patcher,
    run_regressor_patched,
)
from deep4production.deep.models.unet.padding import build_padder

logger = logging.getLogger(__name__)


class SongUNetDetDownscaler(Downscaler):
    """
    Deterministic SongUNet downscaler.

    Inherits all data, preprocessing and postprocessing logic from
    :class:`~deep4production.core.downscalers.downscaler.downscaler` and only
    overrides the forward step (:meth:`_predict_batch`). The model is
    deterministic, so ``ensemble_size > 1`` replicates the single prediction.

    Parameters
    ----------
    id_dir : str
        Run directory.

    input_data : dict
        Predictor configuration.

    model_file : str, optional
        Checkpoint filename. By default None.

    saving_info : dict, optional
        Output configuration. By default None.

    ensemble_size : int, optional
        Number of ensemble members. By default 1.

    graph : dict, optional
        Graph configuration (unused by this model). By default None.

    forcing_data : dict, optional
        Forcing configuration, used as high-resolution conditioning
        (``cond_high``, e.g. orography). By default None.

    physical_bounds : dict, optional
        Per-variable clamp in physical space. By default None.

    unit_conversion : dict, optional
        Per-variable unit conversion at write time. By default None.

    normalizer_x : dict, optional
        Predictor normalizer override. By default None.

    normalizer_y : dict, optional
        Predictand normalizer override. By default None.

    normalizer_f : dict, optional
        Forcing normalizer override. By default None.

    Notes
    -----
    See the base class for the full description of the parameters. Patched
    inference is enabled when the checkpoint metadata has an enabled
    ``patching`` block, and padded inference when it has a ``padding`` block.
    """

    def __init__(
        self,
        id_dir: str,
        input_data: dict,
        model_file: str | None = None,
        saving_info: dict | None = None,
        ensemble_size: int = 1,
        graph: dict | None = None,
        forcing_data: dict | None = None,
        physical_bounds: dict | None = None,
        unit_conversion: dict | None = None,
        normalizer_x: dict | None = None,
        normalizer_y: dict | None = None,
        normalizer_f: dict | None = None,
    ) -> None:
        """
        Initialize the downscaler. See the class docstring for the parameters.
        """
        super().__init__(
            id_dir=id_dir,
            input_data=input_data,
            model_file=model_file,
            saving_info=saving_info,
            ensemble_size=ensemble_size,
            graph=graph,
            forcing_data=forcing_data,
            physical_bounds=physical_bounds,
            unit_conversion=unit_conversion,
            normalizer_x=normalizer_x,
            normalizer_y=normalizer_y,
            normalizer_f=normalizer_f,
        )
        self._setup_patching()
        self._setup_padding()
        logger.info("Deterministic SongUNet downscaler ready")

    def _setup_patching(self) -> None:
        """
        Rebuild the CorrDiff-style grid patcher when the model was trained
        patched (enabled ``patching`` block in the metadata).

        Sets ``patcher`` (None when disabled) and ``K_pe``.

        Raises
        ------
        ValueError
            If patching is enabled but the predictand is not 2D.
        """
        self.patcher = None
        self.K_pe = 0
        patch_cfg = self.metadata.get("patching")
        if not (patch_cfg and patch_cfg.get("enabled", False)):
            return
        if not self.transform_to_2D_y:
            raise ValueError("patched inference requires transform_to_2D_y (2D fields).")
        self.patcher, self.K_pe = build_grid_patcher(patch_cfg, (self.H_y, self.W_y))
        logger.info(
            "Patched inference: %d patches of %dx%d over %dx%d domain",
            self.patcher.patch_num,
            self.patcher.Py,
            self.patcher.Px,
            self.H_y,
            self.W_y,
        )

    def _setup_padding(self) -> None:
        """
        Rebuild the reflection padder from the ``padding`` metadata block.

        Sets ``padder`` (None when padding is disabled). With a padder, the
        forward runs on the padded grid and the prediction is cropped back to
        ``(H_y, W_y)``.
        """
        self.padder = build_padder(self.metadata.get("padding"), (self.H_y, self.W_y))
        if self.padder is not None:
            logger.info(
                "Padded inference: %dx%d -> %dx%d (pad %s)",
                self.padder.H,
                self.padder.W,
                self.padder.padded_H,
                self.padder.padded_W,
                self.padder.amounts,
            )

    def _predict_batch(
        self, batch_dates: list[str], model: torch.nn.Module
    ) -> torch.Tensor:
        """
        Preprocess a batch of dates and run the deterministic SongUNet on it.

        Parameters
        ----------
        batch_dates : list[str]
            Target dates of the batch.

        model : torch.nn.Module
            SongUNet model.

        Returns
        -------
        torch.Tensor
            ``(B, C_y, H_y, W_y)`` (or ``(B, C_y, G_y)``) output in normalized
            space, on the device.

        Notes
        -----
        The predictors are always normalized with ``norm_x``, as in
        ``trainer_song_unet_det``. ``cond_high`` is None when the model was
        trained without forcings.
        """
        C_y = len(self.vars_y)
        B = len(batch_dates)
        inp = self._prepare_predictors(batch_dates)  # (B, C_x, H_x, W_x)
        f_cond = self._prepare_forcings(batch_dates)  # (B, C_f, H_y, W_y) or None

        with torch.inference_mode(), self._amp_ctx():
            if self.patcher is not None:
                # Upsample cond_low to the high-resolution grid once, then
                # apply, forward and fuse over the deterministic patch grid.
                inp_hr = F.interpolate(
                    inp,
                    size=(self.H_y, self.W_y),
                    mode="bilinear",
                    align_corners=False,
                )
                return run_regressor_patched(
                    model, inp_hr, f_cond, self.patcher, self.K_pe, C_y
                )

            if self.padder is not None:
                t = torch.zeros(B, device=self.device)
                x_in = torch.zeros(self.padder.padded_shape(B, C_y), device=self.device)
                out = model(
                    x=x_in,
                    t=t,
                    cond_low=self.padder.apply_cond_low(inp),
                    cond_high=self.padder.apply(f_cond),
                )
                return self.padder.crop(out)

            spatial = [self.H_y, self.W_y] if self.transform_to_2D_y else [self.G_y]
            t = torch.zeros(B, device=self.device)
            x_in = torch.zeros(B, C_y, *spatial, device=self.device)
            return model(x=x_in, t=t, cond_low=inp, cond_high=f_cond)
