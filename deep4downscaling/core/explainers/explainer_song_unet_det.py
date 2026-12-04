# SPDX-License-Identifier: MIT

"""
Gradient explainer for the deterministic SongUNet downscaler.

Mirrors the forward of ``downscaler_song_unet_det``: the model conditions only
through ``cond_low`` (the normalised predictors), with the noisy-input slot fed
zeros and the noise label fixed at t = 0. Everything else (model, metadata,
normalizers, preprocessing and target-region handling) is inherited from
``Explainer``.

Author: Jorge Baño-Medina
"""

import torch

from deep4downscaling.core.explainers.explainer import Explainer


class ExplainerSongUNetDet(Explainer):
    """
    Gradient explainer for deterministic SongUNet regressors.

    Parameters
    ----------
    id_dir : str
        Run directory (``output_dir/run_ID``).

    input_data : dict
        Predictor configuration, as for ``Explainer``.

    **kwargs : Any
        Forwarded to ``Explainer.__init__``.
    """

    def _attribution_forward(
        self, inp_norm: torch.Tensor, batch_dates: list
    ) -> torch.Tensor:
        """
        Deterministic SongUNet forward attached to the autograd graph.

        Parameters
        ----------
        inp_norm : torch.Tensor
            (B, C_x, H_x, W_x) normalised predictor tensor.

        batch_dates : list
            Unused (the deterministic model conditions only on ``cond_low``);
            kept for signature compatibility with ``Explainer``.

        Returns
        -------
        torch.Tensor
            (B, C_y, G_y) prediction in normalised space.
        """
        B = inp_norm.shape[0]
        C_y = len(self.vars_y)
        self._require_predictand_grid()
        x_in = torch.zeros(B, C_y, self.H_y, self.W_y, device=self.device)
        t = torch.zeros(B, device=self.device)
        out = self.model(x=x_in, t=t, cond_low=inp_norm)
        # (B, C_y, H_y, W_y) -> (B, C_y, G_y)
        return out.flatten(start_dim=2)
