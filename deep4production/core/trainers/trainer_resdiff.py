# SPDX-License-Identifier: MIT

"""
Trainer for residual diffusion (ResDiff) models.

The diffusion model learns the residual between the target and the prediction
of a pretrained deterministic regressor, with an EDM-preconditioned denoiser
and a log-normal noise schedule. The residuals are precomputed by the resdiff
pydataset.

Author: Jorge Baño-Medina
"""

import logging
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from deep4production.core.pydatasets.pydataset_multi import MultiSourceDataset
from deep4production.core.pydatasets.pydataset_resdiff import pool_residual_norm
from deep4production.core.trainers.trainer import Trainer
from deep4production.deep.models.diffusion.patching import (
    assemble_cond_patches,
    build_train_patcher,
    validate_patched_cond_high,
)
from deep4production.deep.models.unet.padding import build_padder

logger = logging.getLogger(__name__)


class ResDiffTrainer(Trainer):
    """
    Trainer for residual diffusion models.

    Reads the noise schedule from ``training_params.kwargs.noise_params`` and
    the regressor context from the ``kwargs`` of the custom pydataset
    (``path_regressor``, ``add_pred_mean``, ``add_context_lowres``), and stores
    them in the metadata for the downscaler. Two optional ``training_params``
    keys are read:

    - ``patching`` (with ``enabled: true``): CorrDiff-style training on random
      patches of a large domain, conditioned on
      ``cond_high = [mean_hr | img_lr_hr | global_lr]`` plus a global
      positional embedding. Requires ``add_pred_mean`` and
      ``add_context_lowres``.
    - ``pad_to_multiple``: reflection padding of domains whose size is not a
      multiple of the UNet downsampling factor.

    Parameters
    ----------
    data : dict
        The ``data`` block of the recipe.

    dataloader : dict
        The ``dataloader`` block of the recipe.

    id_dir : str
        Run directory (``output_dir/run_ID``).

    model_info : dict
        The ``model_info`` block of the recipe. ``training_params.kwargs``
        must contain ``noise_params``.

    graph : dict or None
        Graph builder, or None.

    d4dpy : dict
        Custom (resdiff) pydataset class; its ``kwargs`` must contain
        ``path_regressor``, ``add_pred_mean`` and ``add_context_lowres``.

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
        graph: dict | None,
        d4dpy: dict,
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
            graph=graph,
            d4dpy=d4dpy,
            tracker=tracker,
            normalizer_info_x=normalizer_info_x,
            normalizer_info_y=normalizer_info_y,
            normalizer_info_f=normalizer_info_f,
            hardware=hardware,
        )

        self.noise_params = model_info["training_params"]["kwargs"]["noise_params"]
        self.path_regressor = d4dpy["kwargs"]["path_regressor"]
        self.add_pred_mean = d4dpy["kwargs"]["add_pred_mean"]
        self.add_context_lowres = d4dpy["kwargs"]["add_context_lowres"]

        # Inference (downscaler_resdiff) tiles the full domain and fuses every
        # sampler step.
        self.patcher = None
        self.K_pe = 0
        self._patch_validated = False
        self.patch_cfg = None
        patch_cfg = (model_info.get("training_params") or {}).get("patching")
        if patch_cfg and patch_cfg.get("enabled", False):
            backbone_kwargs = model_info["model_params"]["kwargs"]["backbone"]["kwargs"]
            self.patcher, self.K_pe, self.patch_cfg = build_train_patcher(
                patch_cfg, backbone_kwargs
            )
            if not (self.add_pred_mean and self.add_context_lowres):
                raise ValueError(
                    "patched diffusion requires add_pred_mean: true and "
                    "add_context_lowres: true (mean_hr and img_lr are both part of "
                    "the per-patch conditioning)."
                )
            logger.info("Patched diffusion training enabled: %s", self.patch_cfg)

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

        logger.debug("ResDiff trainer self-update complete")

        self.update_metadata()

    def update_metadata(self) -> None:
        """
        Add the noise schedule, regressor context and patching geometry to the metadata.

        Returns
        -------
        None

        Notes
        -----
        The noise parameters go to ``metadata.training_params.noise_params``,
        the path shared with ``trainer_cpmgem``; ``setdefault`` keeps anything
        else stored under ``training_params``. The patching geometry is only
        stored for patched runs.
        """
        self.metadata_dict.setdefault("training_params", {})["noise_params"] = {
            k: v for k, v in self.noise_params.items()
        }
        self.metadata_dict["add_pred_mean"] = self.add_pred_mean
        self.metadata_dict["add_context_lowres"] = self.add_context_lowres
        self.metadata_dict["path_regressor"] = self.path_regressor
        if self.patch_cfg is not None:
            self.metadata_dict["patching"] = self.patch_cfg

    def get_pydatasets(self) -> tuple[Dataset, Dataset | None]:
        """
        Build the training and validation residual pydatasets and complete the metadata.

        Returns
        -------
        Dataset
            Training pydataset.

        Dataset or None
            Validation pydataset, or None when no ``validation_period`` is set.

        Notes
        -----
        The resdiff pydataset normalizes x, y and f on the CPU for the one-off
        precomputation of the residuals (the regressor and its training data
        live in normalized space), so it receives the normalizer blocks. In
        multi-source runs each source has its own statistics and its own
        residuals cache.
        """
        kwargs_pydataset = {
            "predictors": self.data["predictors"],
            "predictands": self.data["predictands"],
            "forcings": self.data.get("forcings", {}),
            "load_in_memory": self.data.get("load_in_memory", True),
            "cache_mb": self.data.get("zarr_cache_mb", None),
        }
        kwargs_pydataset.update(**self.d4dpy)
        kwargs_pydataset["normalizer_info_x"] = self.normalizer_info_x
        kwargs_pydataset["normalizer_info_y"] = self.normalizer_info_y
        kwargs_pydataset["normalizer_info_f"] = self.normalizer_info_f
        kwargs_pydataset.update({"dataset": "training"})
        if self.sources:
            train_dataset = self._build_multi_source(kwargs_pydataset, "training_period")
        else:
            train_dataset = self.pydataset(
                temporal_period=self.data["training_period"], **kwargs_pydataset
            )
        valid_dataset = None
        if self.data.get("validation_period", None) is not None:
            kwargs_pydataset.update({"dataset": "validation"})
            if self.sources:
                valid_dataset = self._build_multi_source(
                    kwargs_pydataset, "validation_period"
                )
            else:
                valid_dataset = self.pydataset(
                    temporal_period=self.data["validation_period"], **kwargs_pydataset
                )
        self.metadata_dict = self.cont_metadata(train_dataset)
        self._set_residual_norm(train_dataset, valid_dataset)
        logger.info("Pydatasets ready")
        return train_dataset, valid_dataset

    def sigma(
        self,
        P_mean: float | torch.Tensor,
        P_std: float | torch.Tensor,
        sigma_min: float,
        sigma_max: float,
        batch_size: int,
    ) -> torch.Tensor:
        """
        Sample one noise level per sample from a clamped log-normal distribution.

        Parameters
        ----------
        P_mean : float or torch.Tensor
            Mean of the log noise level.

        P_std : float or torch.Tensor
            Standard deviation of the log noise level.

        sigma_min : float
            Minimum noise level.

        sigma_max : float
            Maximum noise level.

        batch_size : int
            Number of samples.

        Returns
        -------
        torch.Tensor
            Noise levels of shape (batch_size, 1, 1, 1), on the CPU.
        """
        z = torch.randn(batch_size, 1, 1, 1)
        sigma_t = torch.exp(P_mean + P_std * z)
        sigma_t = sigma_t.clamp(min=sigma_min, max=sigma_max)
        return sigma_t

    def model_backprop(
        self,
        model: torch.nn.Module,
        data: tuple,
        optimizer: torch.optim.Optimizer,
        loss_function: Callable,
        device: str | torch.device,
        noise_params: dict,
        is_this_training: bool = True,
    ) -> torch.Tensor:
        """
        Noise the residual of one batch, denoise it, compute the loss and backpropagate.

        Parameters
        ----------
        model : torch.nn.Module
            EDM-preconditioned denoiser (e.g. ``EDMPrecond`` wrapping a
            SongUNet), called as ``model(x=r_t, sigma, cond_low, cond_high)``.
            All the EDM preconditioning (c_in, c_skip, c_out, c_noise) lives in
            the preconditioner.

        data : tuple
            Batch ``(residual, context_low_res, context_high_res)``.

        optimizer : torch.optim.Optimizer
            Optimizer whose gradients are reset.

        loss_function : Callable
            Loss called as ``loss_function(target, output, sigma_t)``; it
            applies the EDM weighting lambda(sigma).

        device : str or torch.device
            Device of the model.

        noise_params : dict
            ``P_mean``, ``P_std``, ``sigma_min`` and ``sigma_max``. ``sigma_data``
            belongs to the preconditioner and the loss.

        is_this_training : bool, optional
            Whether to backpropagate the loss. By default True.

        Returns
        -------
        torch.Tensor
            Detached loss of the batch.

        Notes
        -----
        The noise level and the noisy residual are computed in float32; only
        the model and the loss run under autocast.
        """
        r, c_low, c_high = self._prepare_residual_batch(data, device)
        sigma_t = self.sigma(
            noise_params["P_mean"],
            noise_params["P_std"],
            sigma_min=noise_params["sigma_min"],
            sigma_max=noise_params["sigma_max"],
            batch_size=r.shape[0],
        ).to(device)
        r_t = self._add_noise(r, sigma_t)

        optimizer.zero_grad(set_to_none=True)

        with self._amp_ctx():
            if self.patcher is not None:
                D_theta, r_target, sigma_p = self._patchify_diffusion(
                    r, r_t, c_low, c_high, sigma_t, model
                )
                loss = loss_function(target=r_target, output=D_theta, sigma_t=sigma_p)
            else:
                D_theta = self._denoise_whole(model, r_t, sigma_t, c_low, c_high)
                loss = loss_function(target=r, output=D_theta, sigma_t=sigma_t)

        if is_this_training:
            self._backward(loss)

        return loss.detach()

    def _source_pydataset_kwargs(self, name: str) -> dict:
        """
        Extra pydataset keyword arguments of one source.

        Parameters
        ----------
        name : str
            Name of the source.

        Returns
        -------
        dict
            ``{"source_name": name}``, so each source writes its own residuals
            cache (``RESIDUALS_<name>_<split>.zarr``).
        """
        return {"source_name": name}

    @staticmethod
    def _residual_parts(dataset: Dataset | None) -> list[Dataset]:
        """
        List the per-source residual pydatasets behind a dataset.

        Parameters
        ----------
        dataset : Dataset or None
            Single-source pydataset, ``MultiSourceDataset`` or None.

        Returns
        -------
        list[Dataset]
            The pydatasets of every source, ``[dataset]`` for a single source,
            or an empty list for None.
        """
        if dataset is None:
            return []
        if isinstance(dataset, MultiSourceDataset):
            return list(dataset.datasets)
        return [dataset]

    def _set_residual_norm(
        self, train_dataset: Dataset, valid_dataset: Dataset | None
    ) -> None:
        """
        Standardize the residuals of every split and source with the training statistics.

        The statistics are pooled over the training sources and stored in the
        metadata (``residual_norm``), so ``downscaler_resdiff`` can invert
        ``(r - mean) / std``. Nothing is done when the pydataset does not
        standardize the residuals, so raw-residual runs keep clean metadata.

        Parameters
        ----------
        train_dataset : Dataset
            Training pydataset.

        valid_dataset : Dataset or None
            Validation pydataset.

        Returns
        -------
        None
        """
        train_parts = self._residual_parts(train_dataset)
        if not getattr(train_parts[0], "standardize_residuals", False):
            return
        mean, std = pool_residual_norm(train_parts)
        for ds in train_parts + self._residual_parts(valid_dataset):
            ds.set_residual_norm(mean, std)
        self.metadata_dict["residual_norm"] = train_parts[0].get_residual_norm()

    def _prepare_residual_batch(
        self, data: tuple, device: str | torch.device
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """
        Move a residual batch to the device and normalize the low-resolution context.

        Parameters
        ----------
        data : tuple
            Batch ``(r, c_low, c_high)``; the contexts may be None.

        device : str or torch.device
            Target device.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]
            ``(r, c_low, c_high)`` on the device.

        Notes
        -----
        Only ``c_low`` is normalized here: ``r`` (residual of normalized
        values) and ``c_high`` (regressor prediction) were stored in
        normalized space by ``pydataset_resdiff``. Multi-source runs already
        normalized ``c_low`` per source on the CPU.
        """
        r, c_low, c_high = data
        r = self._to_device(r, device)
        if c_low is not None:
            c_low = self._to_device(c_low, device)
        if c_high is not None:
            c_high = self._to_device(c_high, device)

        if c_low is not None and self.norm_x is not None and not self._norm_on_cpu:
            c_low = self.norm_x(c_low)
        return r, c_low, c_high

    def _add_noise(self, r: torch.Tensor, sigma_t: torch.Tensor) -> torch.Tensor:
        """
        Corrupt the residual with Gaussian noise on the (optionally padded) model grid.

        Parameters
        ----------
        r : torch.Tensor
            Clean residual (B, C, H, W).

        sigma_t : torch.Tensor
            Noise levels (B, 1, 1, 1).

        Returns
        -------
        torch.Tensor
            Noisy residual ``r_t``, padded when padding is enabled.

        Notes
        -----
        The noise is drawn on the padded grid so it is i.i.d. there, as at
        inference; the loss target stays on the native grid.
        """
        if self.pad_multiple and self.padder is None:
            self.padder = build_padder(self.pad_multiple, r.shape[-2:])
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
        r_model = self.padder.apply(r) if self.padder is not None else r
        z = torch.randn_like(r_model)
        return r_model + sigma_t * z

    def _denoise_whole(
        self,
        model: torch.nn.Module,
        r_t: torch.Tensor,
        sigma_t: torch.Tensor,
        c_low: torch.Tensor | None,
        c_high: torch.Tensor | None,
    ) -> torch.Tensor:
        """
        Denoise the whole domain. Call it under the autocast context.

        Parameters
        ----------
        model : torch.nn.Module
            EDM-preconditioned denoiser.

        r_t : torch.Tensor
            Noisy residual (padded when padding is enabled).

        sigma_t : torch.Tensor
            Noise levels (B, 1, 1, 1).

        c_low : torch.Tensor or None
            Low-resolution context.

        c_high : torch.Tensor or None
            High-resolution context.

        Returns
        -------
        torch.Tensor
            Denoised residual ``D_theta`` on the native grid.
        """
        if self.padder is None:
            return model(x=r_t, sigma=sigma_t, cond_low=c_low, cond_high=c_high)
        D_theta = model(
            x=r_t,
            sigma=sigma_t,
            cond_low=self.padder.apply_cond_low(c_low),
            cond_high=self.padder.apply(c_high),
        )
        return self.padder.crop(D_theta)

    def _patchify_diffusion(
        self,
        r: torch.Tensor,
        r_t: torch.Tensor,
        c_low: torch.Tensor,
        c_high: torch.Tensor,
        sigma_t: torch.Tensor,
        model: torch.nn.Module,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Run the CorrDiff-style patched denoising for training.

        The clean and noisy residuals and the conditioning are cut into random
        P x P patches at shared origins, so they stay aligned. Each patch is
        conditioned on ``cond_high = [mean_hr | img_lr_hr | global_lr]`` plus
        a global positional embedding.

        Parameters
        ----------
        r : torch.Tensor
            Clean residual (B, C_y, H, W).

        r_t : torch.Tensor
            Noisy residual (B, C_y, H, W).

        c_low : torch.Tensor
            Low-resolution context (B, C_x, H_x, W_x).

        c_high : torch.Tensor
            Regressor mean at high resolution (mean_hr).

        sigma_t : torch.Tensor
            Noise levels (B, 1, 1, 1).

        model : torch.nn.Module
            EDM-preconditioned denoiser.

        Returns
        -------
        torch.Tensor
            Denoised patches ``D_theta``.

        torch.Tensor
            Clean residual patches (the loss target).

        torch.Tensor
            Noise level of every patch, so the EDM loss weighting matches it.
        """
        B, C_y, H, W = r.shape
        C_x = c_low.shape[1]

        if not self._patch_validated:
            bb = self.model_params["kwargs"]["backbone"]["kwargs"]
            validate_patched_cond_high(
                bb["cond_high_channels"], C_x, C_y, 0, stage="diffusion"
            )
            self._patch_validated = True

        # img_lr regridded once to the HR grid; mean_hr (c_high) is already at HR.
        c_low_hr = F.interpolate(c_low, size=(H, W), mode="bilinear", align_corners=False)
        cond_local = torch.cat([c_high, c_low_hr], dim=1)  # [mean_hr | img_lr_hr]

        self.patcher.new_origins(H, W, r.device)
        cond_high_p, pos_embd = assemble_cond_patches(
            self.patcher, cond_local, c_low_hr, self.K_pe
        )
        x_patches = self.patcher.extract(r_t)
        r_target = self.patcher.extract(r)
        sigma_p = sigma_t.repeat(self.patcher.patch_num, 1, 1, 1)

        D_theta = model(
            x=x_patches,
            sigma=sigma_p,
            cond_low=None,
            cond_high=cond_high_p,
            pos_embd=pos_embd,
        )
        return D_theta, r_target, sigma_p
