# SPDX-License-Identifier: MIT

"""
Downscaler for CPMGEM: diffusion-based downscaling through a reverse sub-VP SDE.

Implements the Euler-Maruyama reverse-SDE sampler that is the time reversal of
the forward process used in ``trainer_cpmgem``. Sub-VP SDE (Song et al. 2021,
Appx. B; Addison et al. 2024, arXiv:2407.14158, mlde):

    B(t)    = β_min·t + ½(β_max − β_min)·t²
    f(y, t) = −½ β(t) y                              (forward drift)
    g²(t)   = β(t)·(1 − e^{−2B(t)})                  (forward diffusion², sub-VP)
    σ(t)    = 1 − e^{−B(t)}                          (marginal std, sub-VP)

The reverse SDE drift is f − g²·∇log p with score = −ε̂/σ, giving

    drift_rev = −½β y + g²·ε̂/σ
              = −½β y + β·(1 + e^{−B})·ε̂   (using 1−e^{−2B} = (1−e^{−B})(1+e^{−B}))

Reverse Euler-Maruyama step (time decreasing, step size h > 0; equivalent to
Song's EulerMaruyamaPredictor with dt = −1/N):

    y_{t-h} = y_t + h · [+½β(t) y_t − β(t)(1 + e^{−B(t)}) ε̂] + √(g²(t)·h) · z

where ε̂ = CPMGEM(y_t, x_cond, t · 999) and z ∼ N(0, I). The 999 factor matches
the score_sde_pytorch / mlde convention for continuous sub-VP positional
embeddings (the noise label is rescaled to the [0, 999] grid the sinusoidal
embedding was designed for) and must agree with the rescaling applied at
training time in ``trainer_cpmgem``.

Author: Jorge Baño-Medina
"""

import logging

import numpy as np
import torch

from deep4production.core.downscalers.downscaler import Downscaler

logger = logging.getLogger(__name__)


class CPMGEMDownscaler(Downscaler):
    """
    CPMGEM downscaler: replaces the single deterministic forward pass of the
    base class with a reverse-diffusion sampling chain per ensemble member.

    Inherits all data, preprocessing and postprocessing logic from
    :class:`~deep4production.core.downscalers.downscaler.Downscaler`.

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
        Number of ensemble members (independent sampling chains). By default 1.

    graph : dict, optional
        Graph configuration (unused by this model). By default None.

    forcing_data : dict, optional
        Forcing configuration, used as high-resolution conditioning
        (``cond_high``, e.g. orography). By default None.

    sampling_params : dict, optional
        Sampler options, passed through ``d4p_downscaler.kwargs`` in the
        inference recipe:

        - ``num_steps`` (int): number of reverse SDE steps. Default 500.
        - ``beta_min`` (float): β at t=0; must match training. Default from
          the metadata (``training_params.noise_params``), else 0.1.
        - ``beta_max`` (float): β at t=1; must match training. Default from
          the metadata, else 20.0.
        - ``t_min`` (float): lowest t reached by the sampler. Default 1e-3.
        - ``denoise`` (bool): noise-free final step for a sharper output.
          Default True.

        By default None (all defaults).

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
    ``t_min`` is decoupled from training: at training time the SDE is sampled
    down to 1e-5, but the score correction g²·ε̂/σ blows up as σ → 0, so the
    reverse sampling stops at 1e-3 (mlde / score_sde_pytorch default).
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

        meta_noise = self.metadata.get("training_params", {}).get("noise_params", {})
        sp = sampling_params or {}

        self.beta_min = float(sp.get("beta_min", meta_noise.get("beta_min", 0.1)))
        self.beta_max = float(sp.get("beta_max", meta_noise.get("beta_max", 20.0)))
        self.t_min = float(sp.get("t_min", 1e-3))
        self.num_steps = int(sp.get("num_steps", 500))
        self.denoise = bool(sp.get("denoise", True))

        logger.info(
            "CPMGEM sampler: beta_min=%g beta_max=%g t_min=%g steps=%d denoise=%s",
            self.beta_min,
            self.beta_max,
            self.t_min,
            self.num_steps,
            self.denoise,
        )

    @torch.inference_mode()
    def sample(
        self,
        x_cond: torch.Tensor,
        model: torch.nn.Module,
        f_cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Run the full reverse-diffusion chain, from y_1 ∼ N(0, I) to y_0.

        Parameters
        ----------
        x_cond : torch.Tensor
            ``(B, C_x, H_x, W_x)`` normalized low-resolution conditioning for a
            batch of dates.

        model : torch.nn.Module
            CPMGEM (SongUNet) model.

        f_cond : torch.Tensor, optional
            ``(B, C_f, H_y, W_y)`` high-resolution conditioning (``cond_high``,
            e.g. orography), shared across every step. By default None (model
            trained without forcings).

        Returns
        -------
        torch.Tensor
            ``(B, C_y, H_y, W_y)`` sample in normalized space; all B dates are
            sampled in parallel.
        """
        B = x_cond.shape[0]
        C_y = len(self.vars_y)
        y_t = torch.randn(B, C_y, self.H_y, self.W_y, device=self.device)

        ts = torch.linspace(1.0, self.t_min, self.num_steps + 1, device=self.device)
        dt = float((1.0 - self.t_min) / self.num_steps)

        for i, t in enumerate(ts[:-1]):
            # With denoise=True the last step adds no noise (Tweedie-style
            # denoising), which reduces the residual variance.
            last_step = i == self.num_steps - 1
            add_noise = not (last_step and self.denoise)
            y_t = self._reverse_step(
                y_t, x_cond, t, dt, model, add_noise=add_noise, f_cond=f_cond
            )

        logger.debug(
            "y_0 min=%.3f max=%.3f mean=%.3f std=%.3f",
            float(y_t.min()),
            float(y_t.max()),
            float(y_t.mean()),
            float(y_t.std()),
        )
        return y_t

    def _sde_coeffs(
        self, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sub-VP SDE coefficients at time ``t``.

        Parameters
        ----------
        t : torch.Tensor
            Scalar time in [t_min, 1].

        Returns
        -------
        beta_t : torch.Tensor
            β(t).

        g2 : torch.Tensor
            g²(t) = β(t)(1 − e^{−2B(t)}).

        std_t : torch.Tensor
            σ(t) = 1 − e^{−B(t)}, clamped to at least 1e-10.
        """
        beta_t = self.beta_min + (self.beta_max - self.beta_min) * t
        B_t = self.beta_min * t + 0.5 * (self.beta_max - self.beta_min) * t**2
        exp_neg_B = torch.exp(-B_t)
        std_t = (1.0 - exp_neg_B).clamp(min=1e-10)
        g2 = beta_t * (1.0 - exp_neg_B * exp_neg_B)
        return beta_t, g2, std_t

    @torch.inference_mode()
    def _reverse_step(
        self,
        y_t: torch.Tensor,
        x_cond: torch.Tensor,
        t_scalar: torch.Tensor,
        dt: float,
        model: torch.nn.Module,
        add_noise: bool = True,
        f_cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        One Euler-Maruyama reverse-SDE step, from t to t − dt.

        Parameters
        ----------
        y_t : torch.Tensor
            ``(B, C_y, H_y, W_y)`` noisy sample at time t.

        x_cond : torch.Tensor
            ``(B, C_x, H_x, W_x)`` low-resolution conditioning.

        t_scalar : torch.Tensor
            Scalar current time.

        dt : float
            Positive step size.

        model : torch.nn.Module
            CPMGEM (SongUNet) model.

        add_noise : bool, optional
            Whether to add the stochastic term. By default True.

        f_cond : torch.Tensor, optional
            ``(B, C_f, H_y, W_y)`` high-resolution conditioning. By default
            None.

        Returns
        -------
        torch.Tensor
            ``(B, C_y, H_y, W_y)`` sample at time t − dt.

        Notes
        -----
        The step is ``y_{t-h} = y_t + h·(½β y_t − g²·ε̂/σ) + √(g²·h)·z``. The
        +½β·y_t term grows |y| back from noise towards data and −g²·ε̂/σ is the
        score correction.
        """
        B = y_t.shape[0]
        t_batch = t_scalar.expand(B)  # (B,)

        # Same noise-label rescaling as in trainer_cpmgem.
        t_label = t_batch * 999.0
        eps_pred = model(x=y_t, t=t_label, cond_low=x_cond, cond_high=f_cond)

        beta_t, g2, std_t = self._sde_coeffs(t_scalar)

        y_next = y_t + dt * (0.5 * beta_t * y_t - g2 * (eps_pred / std_t))

        if add_noise:
            noise_std = torch.sqrt((g2 * dt).clamp(min=0.0))
            y_next = y_next + noise_std * torch.randn_like(y_t)

        return y_next

    def _predict_block(
        self,
        dates: list[str],
        model: torch.nn.Module,
        batch_size: int = 1,
        verbose: bool = True,
    ) -> np.ndarray:
        """
        Run reverse-diffusion sampling over ``dates``.

        For each batch of dates the conditioning is preprocessed once, then
        each ensemble member runs a fresh reverse-SDE chain with independent
        noise.

        Parameters
        ----------
        dates : list[str]
            Target dates.

        model : torch.nn.Module
            CPMGEM (SongUNet) model.

        batch_size : int, optional
            Number of dates whose chains run in parallel on the GPU. By
            default 1.

        verbose : bool, optional
            Whether to log every batch. By default True.

        Returns
        -------
        np.ndarray
            ``(M, T, C, G)`` predictions in physical space, one stochastic
            realization per member.
        """
        M = self.ensemble_size
        member_buffers = [[] for _ in range(M)]

        for _, batch_dates in self._iter_date_batches(
            dates, batch_size, verbose, n_members=M
        ):
            inp = self._prepare_predictors(batch_dates)  # (B, C_x, H_x, W_x)
            f_cond = self._prepare_forcings(batch_dates)  # (B, C_f, H_y, W_y) or None

            for member in range(M):
                with self._amp_ctx():
                    p_torch = self.sample(x_cond=inp, model=model, f_cond=f_cond)
                member_buffers[member].append(self._prediction_to_numpy(p_torch))
                del p_torch

            del inp, f_cond

        return np.stack([np.concatenate(buf, axis=0) for buf in member_buffers])
