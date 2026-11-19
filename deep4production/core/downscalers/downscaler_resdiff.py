# SPDX-License-Identifier: MIT

"""
Downscaler for ResDiff / CorrDiff (Mardani et al. 2023).

Two-stage prediction: a deterministic regressor gives the mean prediction
``y_hat = regressor(x)``, a diffusion U-Net (EDM-preconditioned SongUNet)
samples the stochastic residual ``r_hat``, and the downscaled field is

    y = y_hat + r_hat          (in the normalized / operator-transformed space)

The residual is sampled with the EDM Heun sampler (Karras et al. 2022,
Alg. 1/2), calling the preconditioner at every step. Stochasticity is
controlled by S_churn / S_min / S_max / S_noise; S_churn=0 gives the
deterministic Heun sampler (recommended baseline). Preprocessing and
postprocessing are inherited from the base downscaler.

Author: Jorge Baño-Medina
"""

import logging
from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F

from deep4production.core.downscalers.downscaler import Downscaler
from deep4production.deep.models.diffusion.patching import (
    assemble_cond_patches,
    build_grid_patcher,
    run_regressor_patched,
)
from deep4production.deep.models.unet.padding import build_padder
from deep4production.deep.utils import load_model

logger = logging.getLogger(__name__)


class ResDiffDownscaler(Downscaler):
    """
    ResDiff / CorrDiff downscaler (Mardani et al. 2023).

    For each batch of dates it normalizes the low-resolution conditioning
    ``c_low``, runs the deterministic regressor once to get the
    high-resolution mean ``c_high``, samples one residual ``r_hat`` per
    ensemble member with the EDM Heun sampler conditioned on
    ``(c_low, c_high)``, and returns ``c_high + r_hat`` mapped to physical
    space by the base class postprocessing.

    Parameters
    ----------
    id_dir : str
        Run directory.

    input_data : dict
        Predictor configuration.

    model_file : str, optional
        Checkpoint filename of the diffusion model. By default None.

    saving_info : dict, optional
        Output configuration. By default None.

    ensemble_size : int, optional
        Number of ensemble members (independent residual draws). By default 1.

    graph : dict, optional
        Graph configuration (unused by this model). By default None.

    forcing_data : dict, optional
        Forcing configuration, fed to the regressor as ``cond_high`` (e.g.
        orography). By default None.

    sampling_params : dict, optional
        Sampler options, passed through ``d4p_downscaler.kwargs`` in the
        inference recipe:

        - ``num_steps`` (int): number of Heun steps. Default 18.
        - ``sigma_min`` (float): minimum noise level. Default from the
          metadata (``training_params.noise_params``), else 0.002.
        - ``sigma_max`` (float): maximum noise level. Default from the
          metadata, else 80.0.
        - ``rho`` (float): schedule curvature (EDM rho). Default 7.0.
        - ``S_churn`` (float): stochastic churn amplitude. Default 0.0.
        - ``S_min`` (float): churn lower noise bound. Default 0.0.
        - ``S_max`` (float): churn upper noise bound. Default inf.
        - ``S_noise`` (float): churn noise scale. Default 1.0.

        By default None (all defaults).

    path_regressor : str, optional
        Regressor checkpoint path, overriding the one stored in the training
        metadata (e.g. if the file has moved). By default None.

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
    Patched (tiled) and padded inference are configured independently for the
    two stages: the diffusion stage from this run's metadata and the
    regression stage from the regressor checkpoint's metadata.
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
        sampling_params: dict | None = None,
        path_regressor: str | None = None,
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
        self._setup_sampler(sampling_params)
        reg_meta = self._load_regressor(path_regressor)
        self._setup_patching(reg_meta)
        self._setup_padding(reg_meta)
        self._setup_residual_norm()

        logger.info(
            "ResDiff sampler: steps=%d sigma=[%g, %g] rho=%g S_churn=%g",
            self.num_steps,
            self.sigma_min,
            self.sigma_max,
            self.rho,
            self.S_churn,
        )

    @torch.inference_mode()
    def sample(
        self, c_low: torch.Tensor, c_high: torch.Tensor, model: torch.nn.Module
    ) -> torch.Tensor:
        """
        Draw residual samples ``r_hat`` for a batch of dates.

        Parameters
        ----------
        c_low : torch.Tensor
            ``(B, C_x, H_x, W_x)`` normalized low-resolution conditioning.

        c_high : torch.Tensor
            ``(B, C_y, H_y, W_y)`` regressor mean.

        model : torch.nn.Module
            EDM-preconditioned diffusion model.

        Returns
        -------
        torch.Tensor
            ``(B, C_y, H_y, W_y)`` residual sample.
        """
        C_y = len(self.vars_y)
        B = c_low.shape[0]
        shape = (B, C_y, self.H_y, self.W_y)
        if self.diff_patcher is not None:
            return self._edm_heun_sample_patched(model, c_low, c_high, shape)
        if self.diff_padder is not None:
            # Sample on the padded grid the model was trained on, then crop.
            r_hat = self._edm_heun_sample(
                model,
                self.diff_padder.apply_cond_low(c_low),
                self.diff_padder.apply(c_high),
                self.diff_padder.padded_shape(B, C_y),
            )
            return self.diff_padder.crop(r_hat)
        return self._edm_heun_sample(model, c_low, c_high, shape)

    def _setup_sampler(self, sampling_params: dict | None) -> None:
        """
        Set the EDM sampler parameters (see the class docstring).

        Parameters
        ----------
        sampling_params : dict or None
            Recipe sampler options; missing ones take the defaults (the noise
            range from the training metadata).
        """
        meta_noise = self.metadata.get("training_params", {}).get("noise_params", {})
        sp = sampling_params or {}

        self.num_steps = int(sp.get("num_steps", 18))
        self.sigma_min = float(sp.get("sigma_min", meta_noise.get("sigma_min", 0.002)))
        self.sigma_max = float(sp.get("sigma_max", meta_noise.get("sigma_max", 80.0)))
        self.rho = float(sp.get("rho", 7.0))
        self.S_churn = float(sp.get("S_churn", 0.0))
        self.S_min = float(sp.get("S_min", 0.0))
        self.S_max = float(sp.get("S_max", float("inf")))
        self.S_noise = float(sp.get("S_noise", 1.0))

    def _load_regressor(self, path_regressor: str | None) -> dict:
        """
        Load the deterministic regressor (``self.regressor``) in eval mode.

        Parameters
        ----------
        path_regressor : str or None
            Recipe override of the regressor path; otherwise the path stored
            in the training metadata is used.

        Returns
        -------
        dict
            Metadata of the regressor checkpoint.

        Raises
        ------
        ValueError
            If no regressor path is available.
        """
        reg_path = path_regressor or self.metadata.get("path_regressor", None)
        if reg_path is None:
            raise ValueError(
                "ResDiff downscaler needs a regressor checkpoint: provide "
                "`path_regressor` in the YAML or ensure it was saved in the "
                "training metadata by trainer_resdiff."
            )
        self.regressor, reg_meta = load_model(
            path=reg_path, map_location=self.device, return_metadata=True
        )
        self.regressor.to(self.device).eval()
        logger.info("Regressor loaded from %s", reg_path)
        return reg_meta

    def _setup_patching(self, reg_meta: dict) -> None:
        """
        Rebuild the grid patchers of the two stages from their training
        geometry. Both tile the full ``(H_y, W_y)`` grid; either may be absent.

        Sets ``diff_patcher`` / ``diff_K`` (from this run's metadata) and
        ``reg_patcher`` / ``reg_K`` (from the regressor's metadata).

        Parameters
        ----------
        reg_meta : dict
            Metadata of the regressor checkpoint.

        Raises
        ------
        ValueError
            If diffusion patching is enabled but the predictand is not 2D.
        """
        self.diff_patcher = self.reg_patcher = None
        self.diff_K = self.reg_K = 0
        dcfg = self.metadata.get("patching")
        if dcfg and dcfg.get("enabled", False):
            if not self.transform_to_2D_y:
                raise ValueError("patched diffusion inference requires transform_to_2D_y.")
            self.diff_patcher, self.diff_K = build_grid_patcher(dcfg, (self.H_y, self.W_y))
            logger.info(
                "Patched diffusion: %d patches per sampler step.",
                self.diff_patcher.patch_num,
            )
        rcfg = reg_meta.get("patching")
        if rcfg and rcfg.get("enabled", False):
            self.reg_patcher, self.reg_K = build_grid_patcher(rcfg, (self.H_y, self.W_y))
            logger.info(
                "Patched regressor: %d patches (tiled mean).", self.reg_patcher.patch_num
            )

    def _setup_padding(self, reg_meta: dict) -> None:
        """
        Rebuild the reflection padders of the two stages.

        Sets ``diff_padder`` (from this run's metadata) and ``reg_padder``
        (from the regressor's). Each stage runs on its own padded grid and is
        cropped back to ``(H_y, W_y)``, so both are summed on the native grid.

        Parameters
        ----------
        reg_meta : dict
            Metadata of the regressor checkpoint.
        """
        self.diff_padder = build_padder(
            self.metadata.get("padding"), (self.H_y, self.W_y)
        )
        self.reg_padder = build_padder(reg_meta.get("padding"), (self.H_y, self.W_y))
        if self.diff_padder is not None:
            logger.info(
                "Padded diffusion: %dx%d grid.",
                self.diff_padder.padded_H,
                self.diff_padder.padded_W,
            )
        if self.reg_padder is not None:
            logger.info(
                "Padded regressor: %dx%d grid.",
                self.reg_padder.padded_H,
                self.reg_padder.padded_W,
            )

    def _setup_residual_norm(self) -> None:
        """
        Set the residual de-standardization (inverse of ``pydataset_resdiff``).

        When the run was trained with ``standardize_residuals``, the diffusion
        model outputs residuals in unit-variance space, recovered as
        ``r = r_std * std + mean`` before adding the regressor mean. Sets
        ``_res_mean`` and ``_res_std`` (``(1, C, 1, 1)`` tensors, or None for
        runs trained on raw residuals).
        """
        self._res_mean = self._res_std = None
        rn = self.metadata.get("residual_norm", None)
        if rn is None or not rn.get("standardize", False):
            return
        mean = torch.tensor(rn["mean"], dtype=torch.float32, device=self.device)
        std = torch.tensor(rn["std"], dtype=torch.float32, device=self.device)
        # (C,) -> (1, C, 1, 1), to broadcast over (B, C, H, W)
        self._res_mean = mean.view(1, -1, 1, 1)
        self._res_std = std.view(1, -1, 1, 1)
        logger.info("Residual standardization active: de-standardizing samples.")

    def _sigmas(self) -> torch.Tensor:
        """
        EDM noise schedule (Karras et al. 2022, Eq. 5).

        Returns
        -------
        torch.Tensor
            ``(N + 1,)`` noise levels
            σ_i = (σ_max^{1/ρ} + i/(N-1) · (σ_min^{1/ρ} − σ_max^{1/ρ}))^ρ,
            with σ_N = 0 appended for the final clean step.
        """
        N = self.num_steps
        ramp = torch.linspace(0, 1, N, device=self.device)
        inv_rho = 1.0 / self.rho
        sigmas = (
            self.sigma_max**inv_rho
            + ramp * (self.sigma_min**inv_rho - self.sigma_max**inv_rho)
        ) ** self.rho
        return torch.cat([sigmas, torch.zeros(1, device=self.device)])  # (N+1,)

    @torch.inference_mode()
    def _edm_heun_sample(
        self,
        precond: torch.nn.Module,
        cond_low: torch.Tensor,
        cond_high: torch.Tensor,
        shape: tuple,
    ) -> torch.Tensor:
        """
        EDM Heun sampler on the whole domain (Karras et al. 2022, Alg. 1, or
        Alg. 2 with churn).

        Parameters
        ----------
        precond : torch.nn.Module
            EDM preconditioner; it returns the denoised estimate D_θ directly.

        cond_low : torch.Tensor
            Low-resolution conditioning.

        cond_high : torch.Tensor
            High-resolution conditioning (the regressor mean).

        shape : tuple
            Shape of the sample, ``(B, C_y, H, W)``.

        Returns
        -------
        torch.Tensor
            Sample at σ = 0.
        """
        B = shape[0]

        def denoise(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
            return precond(x, sigma.expand(B), cond_low=cond_low, cond_high=cond_high)

        return self._heun_loop(shape, denoise)

    @torch.inference_mode()
    def _edm_heun_sample_patched(
        self,
        model: torch.nn.Module,
        cond_low: torch.Tensor,
        cond_high: torch.Tensor,
        shape: tuple,
    ) -> torch.Tensor:
        """
        Patch-based EDM Heun sampler.

        The conditioning patches and the global positional embedding are
        built once (they do not change across steps); only the latent residual
        is patched, denoised and fused at every step, so cross-patch coherence
        is enforced at each iteration while the churn noise is added to the
        whole field.

        Parameters
        ----------
        model : torch.nn.Module
            Patched EDM preconditioner.

        cond_low : torch.Tensor
            ``(B, C_x, H_x, W_x)`` low-resolution conditioning.

        cond_high : torch.Tensor
            ``(B, C_y, H_y, W_y)`` regressor mean.

        shape : tuple
            Shape of the sample, ``(B, C_y, H_y, W_y)``.

        Returns
        -------
        torch.Tensor
            Sample at σ = 0.
        """
        B = shape[0]

        # Per-patch conditioning: local crops of [mean_hr | img_lr_hr] plus the
        # global low-resolution thumbnail and positional embedding.
        c_low_hr = F.interpolate(
            cond_low, size=(self.H_y, self.W_y), mode="bilinear", align_corners=False
        )
        cond_local = torch.cat([cond_high, c_low_hr], dim=1)
        self.diff_patcher.new_origins(self.H_y, self.W_y, self.device)  # no-op (grid)
        cond_high_p, pos_embd_p = assemble_cond_patches(
            self.diff_patcher, cond_local, c_low_hr, self.diff_K
        )

        def denoise(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
            return self._denoise_patched(model, x, sigma, cond_high_p, pos_embd_p, B)

        return self._heun_loop(shape, denoise)

    def _heun_loop(
        self,
        shape: tuple,
        denoise: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """
        Heun integration of the EDM probability-flow ODE, with optional churn.

        Draws ``x ~ N(0, σ_max² I)`` and integrates it down to σ = 0 over the
        schedule of :meth:`_sigmas`.

        Parameters
        ----------
        shape : tuple
            Shape of the sample.

        denoise : Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
            Denoiser ``D(x, σ)`` returning the clean estimate for a scalar σ.

        Returns
        -------
        torch.Tensor
            Sample at σ = 0.
        """
        sigmas = self._sigmas()
        x = torch.randn(shape, device=self.device) * sigmas[0]

        for i in range(self.num_steps):
            sigma_cur = sigmas[i]
            sigma_next = sigmas[i + 1]

            x, sigma_hat = self._churn(x, sigma_cur)

            # Euler step
            denoised = denoise(x, sigma_hat)
            d_cur = (x - denoised) / sigma_hat
            x_next = x + (sigma_next - sigma_hat) * d_cur

            # Heun correction (skipped on the clean step σ_next = 0)
            if sigma_next > 0:
                denoised_next = denoise(x_next, sigma_next)
                d_next = (x_next - denoised_next) / sigma_next
                x_next = x + (sigma_next - sigma_hat) * 0.5 * (d_cur + d_next)

            x = x_next

        return x

    def _churn(
        self, x: torch.Tensor, sigma_cur: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Stochastic churn: raise the noise level from σ_cur to
        σ_hat = σ_cur·(1 + γ) by adding fresh noise.

        γ is ``min(S_churn / num_steps, √2 − 1)`` inside ``[S_min, S_max]``
        and 0 elsewhere; with γ = 0 no noise is drawn.

        Parameters
        ----------
        x : torch.Tensor
            Current sample.

        sigma_cur : torch.Tensor
            Current noise level.

        Returns
        -------
        x : torch.Tensor
            Sample at noise level σ_hat.

        sigma_hat : torch.Tensor
            Raised noise level.
        """
        gamma = (
            min(self.S_churn / self.num_steps, 2**0.5 - 1)
            if self.S_min <= sigma_cur <= self.S_max
            else 0.0
        )
        sigma_hat = sigma_cur * (1.0 + gamma)
        if gamma > 0:
            x = x + (
                sigma_hat**2 - sigma_cur**2
            ).sqrt() * self.S_noise * torch.randn_like(x)
        return x, sigma_hat

    def _denoise_patched(
        self,
        model: torch.nn.Module,
        x_full: torch.Tensor,
        sigma_scalar: torch.Tensor,
        cond_high_p: torch.Tensor,
        pos_embd_p: torch.Tensor,
        B: int,
    ) -> torch.Tensor:
        """
        One patched denoiser call: patch the full-domain latent, denoise all
        patches with the fixed conditioning and fuse them back.

        Parameters
        ----------
        model : torch.nn.Module
            Patched EDM preconditioner.

        x_full : torch.Tensor
            ``(B, C, H, W)`` full-domain latent.

        sigma_scalar : torch.Tensor
            Noise level of this sampler step, broadcast to every patch.

        cond_high_p : torch.Tensor
            Per-patch conditioning.

        pos_embd_p : torch.Tensor
            Per-patch positional embedding.

        B : int
            Batch size.

        Returns
        -------
        torch.Tensor
            ``(B, C, H, W)`` fused denoised estimate.
        """
        x_patches = self.diff_patcher.extract(x_full)  # (P_num * B, C, P, P)
        sigma_pb = sigma_scalar.expand(self.diff_patcher.patch_num * B)
        D_patches = model(
            x_patches,
            sigma_pb,
            cond_low=None,
            cond_high=cond_high_p,
            pos_embd=pos_embd_p,
        )
        return self.diff_patcher.fuse(D_patches)  # (B, C, H, W)

    def _predict_block(
        self,
        dates: list[str],
        model: torch.nn.Module,
        batch_size: int = 1,
        verbose: bool = True,
    ) -> np.ndarray:
        """
        Run ResDiff inference over ``dates``.

        For each batch of dates the conditioning is preprocessed and the
        regressor is run once (its output is shared by all members); then
        each member draws a fresh residual.

        Parameters
        ----------
        dates : list[str]
            Target dates.

        model : torch.nn.Module
            EDM-preconditioned diffusion model.

        batch_size : int, optional
            Dates per batch. By default 1.

        verbose : bool, optional
            Whether to log every batch. By default True.

        Returns
        -------
        np.ndarray
            ``(M, T, C, G)`` predictions in physical space, one stochastic
            realization per member.
        """
        T = len(dates)
        M = self.ensemble_size

        # Allocated on the first batch and filled in place, to avoid holding
        # several copies of the output on long runs.
        out = None

        for i, batch_dates in self._iter_date_batches(
            dates, batch_size, verbose, n_members=M
        ):
            c_low = self._prepare_predictors(batch_dates)  # (B, C_x, H_x, W_x)
            # High-resolution forcing for the regressor; not the diffusion
            # model's cond_high, which is the regressor mean c_high.
            reg_cond_high = self._prepare_forcings(batch_dates)
            c_high = self._regressor_mean(c_low, reg_cond_high)  # (B, C_y, H_y, W_y)

            for member in range(M):
                arr = self._sample_member(c_low, c_high, model)
                if out is None:
                    out = np.empty((M, T) + arr.shape[1:], dtype=arr.dtype)
                out[member, i : i + arr.shape[0]] = arr
                del arr

            del c_low, c_high

        return out

    def _regressor_mean(
        self, c_low: torch.Tensor, reg_cond_high: torch.Tensor | None
    ) -> torch.Tensor:
        """
        Run the deterministic regressor (a SongUNet with zeros as noisy input
        and noise label) to get the high-resolution mean.

        Parameters
        ----------
        c_low : torch.Tensor
            ``(B, C_x, H_x, W_x)`` normalized low-resolution conditioning.

        reg_cond_high : torch.Tensor or None
            ``(B, C_f, H_y, W_y)`` normalized high-resolution forcing, or None
            when the regressor was trained without forcings.

        Returns
        -------
        torch.Tensor
            ``(B, C_y, H_y, W_y)`` regressor mean in normalized space.
        """
        with torch.inference_mode(), self._amp_ctx():
            B_cur = c_low.shape[0]
            C_y = len(self.vars_y)

            if self.reg_patcher is not None:
                # Upsample cond_low to the high-resolution grid, then apply,
                # forward and fuse over the regressor's own patch grid.
                c_low_hr = F.interpolate(
                    c_low,
                    size=(self.H_y, self.W_y),
                    mode="bilinear",
                    align_corners=False,
                )
                return run_regressor_patched(
                    self.regressor,
                    c_low_hr,
                    reg_cond_high,
                    self.reg_patcher,
                    self.reg_K,
                    C_y,
                )

            if self.reg_padder is not None:
                x_dummy = torch.zeros(
                    self.reg_padder.padded_shape(B_cur, C_y), device=self.device
                )
                t_dummy = torch.zeros(B_cur, device=self.device)
                out = self.regressor(
                    x=x_dummy,
                    t=t_dummy,
                    cond_low=self.reg_padder.apply_cond_low(c_low),
                    cond_high=self.reg_padder.apply(reg_cond_high),
                )
                return self.reg_padder.crop(out)

            x_dummy = torch.zeros(B_cur, C_y, self.H_y, self.W_y, device=self.device)
            t_dummy = torch.zeros(B_cur, device=self.device)
            return self.regressor(
                x=x_dummy, t=t_dummy, cond_low=c_low, cond_high=reg_cond_high
            )

    def _sample_member(
        self, c_low: torch.Tensor, c_high: torch.Tensor, model: torch.nn.Module
    ) -> np.ndarray:
        """
        Draw one residual, add it to the regressor mean and map the result to
        physical space.

        Parameters
        ----------
        c_low : torch.Tensor
            ``(B, C_x, H_x, W_x)`` normalized low-resolution conditioning.

        c_high : torch.Tensor
            ``(B, C_y, H_y, W_y)`` regressor mean in normalized space.

        model : torch.nn.Module
            EDM-preconditioned diffusion model.

        Returns
        -------
        np.ndarray
            ``(B, C, G)`` prediction in physical space.
        """
        with self._amp_ctx():
            r_hat = self.sample(c_low=c_low, c_high=c_high, model=model)
        # Undo the residual standardization so r_hat is in the same normalized
        # space as the regressor mean.
        if self._res_std is not None:
            r_hat = r_hat * self._res_std + self._res_mean
        return self._prediction_to_numpy(c_high + r_hat)
