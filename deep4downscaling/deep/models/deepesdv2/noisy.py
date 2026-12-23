# SPDX-License-Identifier: MIT

"""
NoisyDeepESDv2: the stochastic version of DeepESDv2, for training with
CRPS-type losses and generating ensembles.

Authors:
    Jose González-Abad
"""

import torch
import torch.nn as nn

from .blocks import LatticeNoiseField
from .deepesdv2 import DeepESDv2


class NoisyDeepESDv2(DeepESDv2):
    """
    Stochastic DeepESDv2. Each ensemble member is generated from one draw of a
    continuous multi-scale noise field, evaluated at every output point and
    added to that point's decoder query.

    Architecture (changes with respect to :class:`DeepESDv2` marked with ``*``)::

        predictors (B, C, H, W)
          └─ encoder (unchanged, deterministic)                → tokens

        query_i = [ NeRF(lat_i, lon_i) ‖ emb(covariable_1,i) ‖ ... ]
        * query_i += MLP( noise_field(y_i, x_i) )              one field draw per member
          └─ decoder_depth x [ cross-attention to tokens + MLP ]
          └─ Linear head (+ ReLU)

    Design choices:

    * **Noise per location, not per sample.** The noise is a spatial field
      (:class:`LatticeNoiseField`) made of several scales, each a smooth
      Gaussian field with its own correlation length. A member therefore has
      as many independent random values as the uncertainty of a
      high-resolution field needs. With a single global latent per member the
      model has to turn a few random numbers into small-scale variability,
      which it does with ring- and blob-shaped artefacts.
    * **Continuous field.** The field is defined in physical coordinates and
      one draw can be evaluated at any point. Points are still decoded
      independently, so ``query_idx`` and chunked decoding give the same
      member as decoding the full grid at once.
    * **Deterministic encoder.** The noise enters only the decoder queries.
      The predictors are encoded once and the tokens are shared by all
      members, so the cost of a member is the cost of the decoder.
    * **Deterministic start.** The last layer of the noise MLP is
      zero-initialised: at initialisation the model equals the deterministic
      DeepESDv2 and it learns how much noise to use.

    Parameters
    ----------
    x_shape, n_out, grid_coords, encoder_grid_coords, dim, depth, num_heads, \
mlp_dim, decoder_depth, nerf_num_frequencies, covariables, covar_embed_dim, \
num_vars, dropout, last_relu
        See :class:`DeepESDv2`.

    noise_coords : torch.Tensor
        (n_out, 2) coordinates of the output points in physical units (e.g.
        km on the model grid), in the order of the model output. These are
        separate from ``grid_coords`` (scaled to roughly ``[-1, 1]``) because
        the correlation lengths of the noise are set in physical units.

    noise_spacings : sequence of float
        Lattice spacing of each scale of the noise field, in the units of
        ``noise_coords``. The correlation length of a scale is about 0.8 times
        its spacing. A geometric sequence from the output grid spacing up to
        the size of the largest structures that vary between members is a
        sensible choice, e.g. ``(12.5, 25, 50, 100, 200)`` km for a 12.5 km
        grid.

    noise_channels : int, optional
        Independent noise channels per scale. Default 4.

    noise_dim : int, optional
        Hidden size of the MLP that maps the noise values to the query
        dimension. Default 64.

    members_for_training : int, optional
        Number of members returned in ensemble mode. Default 2.

    Notes
    -----
    As in the other noisy models of this package, the forward pass returns a
    list of ``members_for_training`` members in training mode or when
    gradients are enabled (``self.training or torch.is_grad_enabled()``), and
    a single member otherwise. Validation must therefore keep gradients
    enabled for a CRPS loss to receive several members.

    All the members are computed in a single pass over a batch of
    ``members * B`` queries. :meth:`sample` returns any number of members as
    one tensor.
    """

    def __init__(self, x_shape, n_out, grid_coords, encoder_grid_coords,
                 noise_coords, noise_spacings,
                 noise_channels=4, noise_dim=64, members_for_training=2,
                 dim=256, depth=4, num_heads=4, mlp_dim=1024, decoder_depth=2,
                 nerf_num_frequencies=8, covariables=None, covar_embed_dim=16,
                 num_vars=1, dropout=0., last_relu=False):
        super().__init__(x_shape=x_shape, n_out=n_out, grid_coords=grid_coords,
                         encoder_grid_coords=encoder_grid_coords, dim=dim, depth=depth,
                         num_heads=num_heads, mlp_dim=mlp_dim, decoder_depth=decoder_depth,
                         nerf_num_frequencies=nerf_num_frequencies, covariables=covariables,
                         covar_embed_dim=covar_embed_dim, num_vars=num_vars, dropout=dropout,
                         last_relu=last_relu)

        if noise_coords.shape[0] != n_out:
            raise ValueError('noise_coords must have n_out rows')
        if members_for_training < 1:
            raise ValueError('members_for_training must be at least 1')

        self.members_for_training = members_for_training

        # NOISE
        self.noise_field = LatticeNoiseField(noise_coords, noise_spacings, noise_channels)
        self.noise_mlp = nn.Sequential(nn.Linear(self.noise_field.dim, noise_dim),
                                       nn.GELU(),
                                       nn.Linear(noise_dim, dim))
        nn.init.zeros_(self.noise_mlp[-1].weight)
        nn.init.zeros_(self.noise_mlp[-1].bias)

    def sample(self, x, members=1, query_idx=None, generator=None):
        """
        Generate an ensemble.

        Parameters
        ----------
        x : torch.Tensor
            Predictors of shape (B, C, H, W).

        members : int, optional
            Number of members. Default 1.

        query_idx : torch.LongTensor or None, optional
            Output points to decode. Default None (all points).

        generator : torch.Generator or None, optional
            Random generator (on the device of ``x``) for reproducible noise.
            Each member's noise draw does not depend on ``query_idx``, so
            decoding the grid in chunks with generators in the same state
            gives the same members as decoding it at once.

        Returns
        -------
        torch.Tensor
            (members, B, N_q, num_vars), or (members, B, N_q) when
            ``num_vars == 1``.
        """
        B = x.shape[0]
        MB = members * B

        # The encoder is deterministic: encode once and share the tokens (member-major)
        tokens = self.encode(x).repeat(members, 1, 1)

        queries = self.queries(query_idx).unsqueeze(0).expand(MB, -1, -1)
        noise = self.noise_field(MB, x.device, generator, point_idx=query_idx)   # (MB, N_q, d)
        queries = queries + self.noise_mlp(noise.to(queries.dtype))

        for block in self.decoder:
            queries = block(queries, tokens)
        out = self.head(queries)

        if self.last_relu:
            out = torch.relu(out)
        if self.num_vars == 1:
            out = out.squeeze(-1)
        return out.view(members, B, *out.shape[1:])

    def forward(self, x, query_idx=None):
        """
        Parameters
        ----------
        x : torch.Tensor
            Predictors of shape (B, C, H, W).

        query_idx : torch.LongTensor or None, optional
            Output points to decode. Default None (all points).

        Returns
        -------
        list of torch.Tensor or torch.Tensor
            In ensemble mode (training, or gradients enabled), a list of
            ``members_for_training`` tensors; otherwise a single tensor. Each
            tensor is (B, N_q, num_vars), or (B, N_q) when ``num_vars == 1``.
        """
        is_ensemble_mode = self.training or torch.is_grad_enabled()

        if is_ensemble_mode:
            return list(self.sample(x, self.members_for_training, query_idx).unbind(0))
        return self.sample(x, 1, query_idx)[0]
