# SPDX-License-Identifier: MIT

"""
Standard regression loss functions: MAE, MSE, quantised MSE and per-channel
weighted MSE (fixed weights or Dynamic Weight Averaging).

Author: Jorge Baño-Medina
"""

import logging

import numpy as np
import torch
import torch.nn as nn

from deep4downscaling.utils.zarr import open_zarr_store

logger = logging.getLogger(__name__)


class MaeLoss(nn.Module):
    """
    Standard Mean Absolute Error (MAE). It can be computed over a target
    dataset with NaNs.

    Parameters
    ----------
    ignore_nans : bool
        Whether to ignore the gridpoints where the target is NaN.
    """

    def __init__(self, ignore_nans: bool) -> None:
        super(MaeLoss, self).__init__()
        self.ignore_nans = ignore_nans

    def forward(self, target: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        """
        Compute the MAE between target and output.

        Parameters
        ----------
        target : torch.Tensor
            Target data, shape (B, C, H, W) or (B, C, GP).

        output : torch.Tensor
            Model output, same shape as the target.

        Returns
        -------
        torch.Tensor
            Scalar loss value.
        """
        if target.ndim > 3:
            B, C, H, W = target.shape
            # (B, C, H, W) -> (B, C, H*W)
            target = target.reshape(B, C, -1)
        if output.ndim > 3:
            B, C, H, W = output.shape
            # (B, C, H, W) -> (B, C, H*W)
            output = output.reshape(B, C, -1)

        if self.ignore_nans:
            nans_idx = torch.isnan(target)
            output = output[~nans_idx]
            target = target[~nans_idx]

        loss = torch.mean(torch.abs(target - output))
        return loss


class MseLoss(nn.Module):
    """
    Standard Mean Squared Error (MSE). It can be computed over a target
    dataset with NaNs.

    Parameters
    ----------
    ignore_nans : bool
        Whether to ignore the gridpoints where the target is NaN.
    """

    def __init__(self, ignore_nans: bool) -> None:
        super(MseLoss, self).__init__()
        self.ignore_nans = ignore_nans

    def forward(self, target: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        """
        Compute the MSE between target and output.

        Parameters
        ----------
        target : torch.Tensor
            Target data, shape (B, C, H, W) or (B, C, GP).

        output : torch.Tensor
            Model output, same shape as the target.

        Returns
        -------
        torch.Tensor
            Scalar loss value.
        """
        if target.ndim > 3:
            B, C, H, W = target.shape
            # (B, C, H, W) -> (B, C, H*W)
            target = target.reshape(B, C, -1)
        if output.ndim > 3:
            B, C, H, W = output.shape
            # (B, C, H, W) -> (B, C, H*W)
            output = output.reshape(B, C, -1)

        if self.ignore_nans:
            nans_idx = torch.isnan(target)
            output = output[~nans_idx]
            target = target[~nans_idx]

        loss = torch.mean((target - output) ** 2)
        return loss


class QuantisedMSELoss(nn.Module):
    """
    Standard MSE plus a quantised MSE (QMSE) term, for univariate targets.

    The QMSE term splits the target values into ``n_quantiles`` bins whose
    edges are quantiles of a reference dataset, computes the MSE inside each
    non-empty bin, weights it by the inverse of the number of values in the
    bin and averages over bins. The final loss is ``MSE + alpha * QMSE``.

    Parameters
    ----------
    zarr_path : str
        Path to the Zarr store with the reference data used to compute the
        quantile bin edges (NaNs are removed before computing them).

    var : str
        Name of the target variable in the Zarr store.

    alpha : float, optional
        Weight of the QMSE term. By default 1.0.

    n_quantiles : int, optional
        Number of quantile bins. By default 10.

    threshold : float or None, optional
        If given, target values below it are set to NaN before computing the
        loss. By default None (no thresholding).

    ignore_nans : bool, optional
        Whether to ignore the gridpoints where the target is NaN. By default
        True.

    Notes
    -----
    When ``threshold`` is set, the target tensor passed to ``forward`` is
    modified in place.
    """

    def __init__(
        self,
        zarr_path: str,
        var: str,
        alpha: float = 1.0,
        n_quantiles: int = 10,
        threshold: float | None = None,
        ignore_nans: bool = True,
    ) -> None:
        super().__init__()

        self.alpha = alpha
        self.n_quantiles = n_quantiles
        self.threshold = threshold
        self.ignore_nans = ignore_nans

        self.mse = MseLoss(ignore_nans=ignore_nans)

        # Reference data, (B, C, GP) -> (B*GP,) for the selected variable
        z = open_zarr_store(zarr_path, fmt="auto")
        var_idx = z.attrs["variables"][var]
        data = np.array(z["data"][:, var_idx, :]).flatten()
        data = data[~np.isnan(data)]

        self.bin_edges = torch.tensor(
            np.quantile(data, np.linspace(0, 1, n_quantiles + 1)), dtype=torch.float32
        )

    def forward(self, target: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        """
        Compute ``MSE + alpha * QMSE`` between target and output.

        Parameters
        ----------
        target : torch.Tensor
            Target data, shape (B, 1, GP) or (B, 1, H, W). Modified in place
            when ``threshold`` is set.

        output : torch.Tensor
            Model output, shape (B, 1, GP) or (B, 1, H, W).

        Returns
        -------
        torch.Tensor
            Scalar loss value.

        Raises
        ------
        ValueError
            If target or output do not have 3 or 4 dimensions or have more
            than one channel.
        """
        self._check_univariate(target, "Target")
        self._check_univariate(output, "Output")

        if self.threshold is not None:
            target[target < self.threshold] = np.nan

        mse_val = self.mse(target, output)
        qmse_val = self._compute_qmse(target, output)
        return mse_val + self.alpha * qmse_val

    @staticmethod
    def _check_univariate(tensor: torch.Tensor, name: str) -> None:
        """
        Check that a tensor has shape (B, 1, GP) or (B, 1, H, W).

        Parameters
        ----------
        tensor : torch.Tensor
            Tensor to check.

        name : str
            Name of the tensor used in the error messages.

        Raises
        ------
        ValueError
            If the tensor does not have 3 or 4 dimensions or C != 1.
        """
        if tensor.ndim not in (3, 4):
            raise ValueError(
                f"{name} tensor must have shape (B, 1, G) or (B, 1, H, W). "
                f"Got shape: {tensor.shape}"
            )
        C = tensor.shape[1]
        if C != 1:
            raise ValueError(
                f"Only univariate regression is supported: {name} tensor must "
                f"have C=1, got C={C}"
            )

    def _compute_qmse(
        self, target: torch.Tensor, output: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute the quantised MSE for a batch.

        Parameters
        ----------
        target : torch.Tensor
            Target data, shape (B, C, H, W) or (B, C, GP).

        output : torch.Tensor
            Model output, same shape as the target.

        Returns
        -------
        torch.Tensor
            Mean over non-empty bins of ``mse_k / n_k``, where ``n_k`` is the
            number of target values in bin ``k``. Zero if all bins are empty.
        """
        if target.ndim > 3:
            B, C, H, W = target.shape
            # (B, C, H, W) -> (B, C, H*W)
            target = target.reshape(B, C, -1)
            output = output.reshape(B, C, -1)

        # (B, C, G) -> (B*C*G,)
        target = target.reshape(-1)
        output = output.reshape(-1)

        if self.ignore_nans:
            mask = ~torch.isnan(target)
            target = target[mask]
            output = output[mask]

        device = target.device
        edges = self.bin_edges.to(device)

        # bucketize returns indices in [0, n_bins + 1]; shift and clamp to bins
        bin_idx = torch.bucketize(target, edges, right=False) - 1
        bin_idx = torch.clamp(bin_idx, 0, self.n_quantiles - 1)

        qmse_terms = []
        for k in range(self.n_quantiles):
            mask_k = bin_idx == k
            freq = mask_k.sum()

            if freq == 0:
                continue

            errors_k = (target[mask_k] - output[mask_k]) ** 2
            mse_k = torch.mean(errors_k)

            weight_k = 1.0 / freq.float()
            qmse_terms.append(weight_k * mse_k)

        if len(qmse_terms) == 0:
            return torch.tensor(0.0, device=device)

        return torch.mean(torch.stack(qmse_terms))


class WeightedMseLoss(nn.Module):
    """
    Per-channel weighted Mean Squared Error (MSE) loss for multivariate
    regression.

    Each output channel's MSE is computed independently and the channels are
    combined as a weighted average::

        loss = sum_c ( w_c * MSE_c ) / sum_c ( w_c )     # normalize_weights=True
        loss = sum_c ( w_c * MSE_c )                     # normalize_weights=False

    where ``MSE_c`` is the mean squared error of channel ``c`` (averaged over the
    batch and spatial dimensions) and ``w_c`` is its weight. Use it to prioritise
    a hard channel (e.g. precipitation) over easier ones while keeping a single
    shared backbone. With all weights equal and ``normalize_weights=True`` this
    reduces exactly to ``MseLoss``.

    Parameters
    ----------
    weights : list[float] | tuple[float, ...] | torch.Tensor
        One weight per output channel, in the same order as
        ``data.predictands.variables`` in the recipe. Its length must equal the
        number of predictand channels. Stored as the ``weights`` buffer
        (float32).

    ignore_nans : bool, optional
        Whether to ignore NaNs in the target domain. NaNs are dropped per
        channel before that channel's mean is taken. By default False.

    normalize_weights : bool, optional
        If True, divide by ``sum(weights)`` so equal weights recover the plain
        ``MseLoss``; if False, use the raw weighted sum. By default True.

    Notes
    -----
    Recipe usage, under ``model_info.loss_params``::

        loss_params:
          name: WeightedMseLoss
          module: deep4downscaling.deep.loss
          kwargs:
            # one weight per predictand channel, in data.predictands.variables
            # order, e.g. 8 targets [tas, tasmax, tasmin, pr, hurs, psl, uas, vas]
            # with precipitation (index 3) up-weighted x5:
            weights: [1.0, 1.0, 1.0, 5.0, 1.0, 1.0, 1.0, 1.0]
            ignore_nans: false
            normalize_weights: true
    """

    def __init__(
        self,
        weights: list[float] | tuple[float, ...] | torch.Tensor,
        ignore_nans: bool = False,
        normalize_weights: bool = True,
    ) -> None:
        super(WeightedMseLoss, self).__init__()
        self.ignore_nans = ignore_nans
        self.normalize_weights = normalize_weights
        # Buffer so it follows the module across .to(device) and is saved with
        # the loss state_dict.
        self.register_buffer("weights", torch.as_tensor(weights, dtype=torch.float32))

    def forward(self, target: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        """
        Compute the per-channel weighted MSE between target and output.

        Parameters
        ----------
        target : torch.Tensor
            Target data, shape (B, C, H, W) or (B, C, G).

        output : torch.Tensor
            Model output, same shape as the target.

        Returns
        -------
        torch.Tensor
            Scalar loss value.
        """
        return self._combine(self._per_channel_mse(target, output))

    def _per_channel_mse(
        self, target: torch.Tensor, output: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute the mean squared error of each channel.

        Parameters
        ----------
        target : torch.Tensor
            Target data, shape (B, C, H, W) or (B, C, G).

        output : torch.Tensor
            Model output, same shape as the target.

        Returns
        -------
        torch.Tensor
            Per-channel MSE, shape (C,). When ``ignore_nans`` is set, NaNs in
            the target are excluded from each channel's mean.
        """
        if target.ndim > 3:
            B, C, H, W = target.shape
            # (B, C, H, W) -> (B, C, H*W)
            target = target.reshape(B, C, -1)
        if output.ndim > 3:
            B, C, H, W = output.shape
            # (B, C, H, W) -> (B, C, H*W)
            output = output.reshape(B, C, -1)

        sq_err = (target - output) ** 2  # (B, C, G)
        if self.ignore_nans:
            nan_mask = torch.isnan(target)
            sq_err = torch.where(nan_mask, torch.zeros_like(sq_err), sq_err)
            valid = (~nan_mask).sum(dim=(0, 2)).clamp(min=1)  # (C,) valid count
            return sq_err.sum(dim=(0, 2)) / valid
        return sq_err.mean(dim=(0, 2))  # (C,)

    def _combine(self, per_channel_mse: torch.Tensor) -> torch.Tensor:
        """
        Combine the per-channel MSE with ``self.weights``.

        Parameters
        ----------
        per_channel_mse : torch.Tensor
            Per-channel MSE, shape (C,).

        Returns
        -------
        torch.Tensor
            Weighted sum, divided by ``sum(weights)`` if ``normalize_weights``.

        Raises
        ------
        ValueError
            If the number of weights differs from the number of channels.
        """
        w = self.weights.to(per_channel_mse.device)
        if w.numel() != per_channel_mse.numel():
            raise ValueError(
                f"{type(self).__name__} got {w.numel()} weights but the target has "
                f"{per_channel_mse.numel()} channels; provide one weight per "
                f"predictand channel."
            )
        weighted = (w * per_channel_mse).sum()
        if self.normalize_weights:
            weighted = weighted / w.sum()
        return weighted


class DWAWeightedMseLoss(WeightedMseLoss):
    """
    Per-channel MSE with Dynamic Weight Averaging (DWA, Liu et al. 2019,
    "End-to-End Multi-Task Learning with Attention").

    The per-channel weights are not fixed: at the end of each epoch they are
    recomputed from how fast each channel's training loss is descending, so a
    slow-progressing channel (e.g. precipitation under multitask competition)
    is automatically up-weighted. With::

        L_c(t)   = mean per-channel training MSE at epoch t
        r_c(t-1) = L_c(t-1) / L_c(t-2)              (relative descending rate)
        w_c(t)   = N * softmax_c( r_c(t-1) / T )

    where N is the number of channels and T the temperature (larger T gives
    more uniform weights). Until two epochs of history exist the weights stay
    uniform, so DWA reduces to plain MSE at the start. The weights sum to N
    (average 1), so the loss scale stays comparable to plain MSE.

    Parameters
    ----------
    num_channels : int
        Number of predictand channels.

    temperature : float, optional
        DWA softmax temperature T. Larger values give weights closer to
        uniform. By default 2.0, the value used in the DWA paper.

    ignore_nans : bool, optional
        Drop NaNs per channel before averaging (see ``WeightedMseLoss``).
        By default False.

    normalize_weights : bool, optional
        Divide the weighted sum by ``sum(weights)``. DWA weights already sum to
        N, so this keeps the loss scale comparable to plain MSE. By default
        True.

    Notes
    -----
    Only training forward passes (gradient enabled) feed the epoch
    statistics; validation passes run under ``torch.no_grad()`` and are
    skipped.

    The weights are refreshed by ``on_epoch_end()``, which the base
    ``trainer.training_loop`` calls once per epoch (guarded by ``hasattr``).
    Custom trainers that do not use the base training loop must call
    ``loss_function.on_epoch_end()`` themselves at the end of each epoch.

    Recipe usage, under ``model_info.loss_params``::

        loss_params:
          name: DWAWeightedMseLoss
          module: deep4downscaling.deep.loss
          kwargs:
            num_channels: 8       # one entry per predictand channel
            temperature: 2.0      # DWA softmax temperature
            ignore_nans: false
            normalize_weights: true
    """

    def __init__(
        self,
        num_channels: int,
        temperature: float = 2.0,
        ignore_nans: bool = False,
        normalize_weights: bool = True,
    ) -> None:
        # Uniform weights (plain MSE) until two epochs of history are available
        super(DWAWeightedMseLoss, self).__init__(
            weights=[1.0] * int(num_channels),
            ignore_nans=ignore_nans,
            normalize_weights=normalize_weights,
        )
        self.num_channels = int(num_channels)
        self.temperature = float(temperature)

        # Running sum of the current epoch's per-channel training loss
        self.register_buffer("_epoch_loss_sum", torch.zeros(self.num_channels))
        self.register_buffer("_epoch_count", torch.zeros(()))
        # Mean per-channel loss of the two most recently completed epochs
        # (NaN until that epoch has been seen)
        self.register_buffer(
            "_prev_loss", torch.full((self.num_channels,), float("nan"))
        )
        self.register_buffer(
            "_prev_prev_loss", torch.full((self.num_channels,), float("nan"))
        )

    def forward(self, target: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        """
        Compute the DWA-weighted per-channel MSE and, on training passes,
        accumulate the per-channel loss for the epoch's weight update.

        Parameters
        ----------
        target : torch.Tensor
            Target data, shape (B, C, H, W) or (B, C, G).

        output : torch.Tensor
            Model output, same shape as the target.

        Returns
        -------
        torch.Tensor
            Scalar loss value.
        """
        per_channel_mse = self._per_channel_mse(target, output)

        # Validation runs under torch.no_grad(), so only training passes count
        if torch.is_grad_enabled():
            # Move the DWA buffers to the data device once, so accumulation
            # stays on-device (no per-batch host<->device sync)
            if self._epoch_loss_sum.device != per_channel_mse.device:
                dev = per_channel_mse.device
                self._epoch_loss_sum = self._epoch_loss_sum.to(dev)
                self._epoch_count = self._epoch_count.to(dev)
                self._prev_loss = self._prev_loss.to(dev)
                self._prev_prev_loss = self._prev_prev_loss.to(dev)
                self.weights = self.weights.to(dev)
            self._epoch_loss_sum += per_channel_mse.detach().float()
            self._epoch_count += 1

        return self._combine(per_channel_mse)

    @torch.no_grad()
    def on_epoch_end(self, epoch: int | None = None) -> None:
        """
        Refresh the per-channel weights from the epoch's training losses.

        Called once per epoch by the base trainer. Shifts the loss history,
        resets the accumulators and, once two epochs of history exist, sets
        ``w_c = N * softmax(r_c / T)`` with ``r_c = L_c(t-1) / L_c(t-2)``.
        Does nothing if no training batch was seen during the epoch.

        Parameters
        ----------
        epoch : int or None, optional
            Epoch index, used only in the log message. By default None.
        """
        if self._epoch_count.item() == 0:
            return

        epoch_loss = self._epoch_loss_sum / self._epoch_count  # (C,)

        # Shift history: prev -> prev_prev, current -> prev
        self._prev_prev_loss = self._prev_loss.clone()
        self._prev_loss = epoch_loss.clone()

        self._epoch_loss_sum.zero_()
        self._epoch_count.zero_()

        # Weights stay uniform until two completed epochs allow the ratio
        if not torch.isnan(self._prev_prev_loss).any():
            r = self._prev_loss / self._prev_prev_loss.clamp(min=1e-12)
            w = self.num_channels * torch.softmax(r / self.temperature, dim=0)
            self.weights = w.detach().to(self.weights.device)

        # The weights logged here are the ones applied during the next epoch
        loss_str = ", ".join(
            f"{v:.4e}" for v in self._prev_loss.detach().cpu().tolist()
        )
        w_str = ", ".join(f"{v:.4f}" for v in self.weights.detach().cpu().tolist())
        logger.info(
            "DWA | epoch %s | per-channel train MSE: [%s] | weights: [%s]",
            epoch,
            loss_str,
            w_str,
        )
