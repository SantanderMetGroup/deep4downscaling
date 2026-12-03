# SPDX-License-Identifier: MIT

"""
Binary classification loss functions (binary cross-entropy and focal loss)
for occurrence fields such as wet/dry days. The target is binarised with a
threshold and the model output is interpreted as logits.

Author: Jorge Baño-Medina
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BinaryCrossEntropyLoss(nn.Module):
    """
    Binary cross-entropy with logits for N-dimensional targets. The target is
    binarised as ``target >= threshold``.

    Parameters
    ----------
    threshold : float or list[float] or tuple[float, ...]
        Binarisation threshold. A single number is used for all channels; a
        list or tuple gives one threshold per channel and is stored as a
        float32 tensor.

    ignore_nans : bool, optional
        Whether to ignore NaNs in the target domain. By default False.

    Raises
    ------
    TypeError
        If ``threshold`` is not a number, list or tuple.
    """

    def __init__(
        self,
        threshold: float | list[float] | tuple[float, ...],
        ignore_nans: bool = False,
    ) -> None:
        super().__init__()
        if isinstance(threshold, (float, int)):
            self.threshold = threshold
        elif isinstance(threshold, (list, tuple)):
            self.threshold = torch.tensor(threshold, dtype=torch.float32)
        else:
            raise TypeError(
                f"threshold must be float, list, or tuple, got {type(threshold)}"
            )
        self.ignore_nans = ignore_nans

    def forward(self, target: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        """
        Compute the binary cross-entropy between the binarised target and the
        output logits.

        Parameters
        ----------
        target : torch.Tensor
            Target data, shape (B, C, H, W) or (B, C, G).

        output : torch.Tensor
            Logits, same shape as the target.

        Returns
        -------
        torch.Tensor
            Scalar loss value.

        Raises
        ------
        ValueError
            If the shapes of target and output differ, the tensors are not 3-D
            or 4-D, or the number of per-channel thresholds differs from C.
        """
        if target.shape != output.shape:
            raise ValueError(
                f"Target and output must have the same shape, got "
                f"target={target.shape}, output={output.shape}"
            )

        if target.ndim == 4:
            B, C, H, W = target.shape
            # (B, C, H, W) -> (B, C, H*W)
            target = target.reshape(B, C, -1)
            output = output.reshape(B, C, -1)
        elif target.ndim == 3:
            B, C, G = target.shape
        else:
            raise ValueError(
                f"Unsupported shape {target.shape}. Must be (B,C,G) or (B,C,H,W)."
            )

        thr = self._broadcast_threshold(C, target.device)
        target_bin = (target >= thr).float()

        # (B, C, G) -> (B*C*G,)
        target_flat = target_bin.reshape(-1).float()
        output_flat = output.reshape(-1)

        if self.ignore_nans:
            mask = ~torch.isnan(target_flat)
            output_flat = output_flat[mask]
            target_flat = target_flat[mask]

        target_flat = target_flat.long()

        loss = F.binary_cross_entropy_with_logits(output_flat, target_flat)
        return loss

    def _broadcast_threshold(self, C: int, device: torch.device) -> torch.Tensor:
        """
        Return the threshold(s) as a tensor broadcastable to (B, C, G).

        Parameters
        ----------
        C : int
            Number of channels of the target.

        device : torch.device
            Device of the target.

        Returns
        -------
        torch.Tensor
            Threshold tensor of shape (1, C, 1) for per-channel thresholds or
            (1, 1, 1) for a single threshold, on ``device``.

        Raises
        ------
        ValueError
            If the number of per-channel thresholds differs from C.
        """
        if isinstance(self.threshold, torch.Tensor):
            if self.threshold.numel() != C:
                raise ValueError(
                    f"Threshold list has {self.threshold.numel()} entries, "
                    f"but input has C={C} channels."
                )
            return self.threshold.view(1, C, 1).to(device)

        return torch.tensor(self.threshold, dtype=torch.float32, device=device).view(
            1, 1, 1
        )


class BernoulliFocalLoss(nn.Module):
    """
    Bernoulli focal loss for N-dimensional targets (Lin et al. 2017). The
    target is binarised as ``target >= threshold`` and the output is
    interpreted as logits::

        loss = mean( -alpha_t * (1 - p_t)^gamma * log(p_t + 1e-8) )

    Parameters
    ----------
    gamma : float, optional
        Focusing parameter; larger values down-weight easy examples more.
        By default 2.0.

    alpha : float, optional
        Weight of the positive class (``1 - alpha`` for the negative class).
        By default 0.25.

    threshold : float, optional
        Binarisation threshold, the same for all channels. By default 1.0.

    ignore_nans : bool, optional
        Whether to ignore NaNs in the target domain. By default False.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float = 0.25,
        threshold: float = 1.0,
        ignore_nans: bool = False,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.threshold = threshold
        self.ignore_nans = ignore_nans

    def forward(self, target: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        """
        Compute the focal loss between the binarised target and the output
        logits.

        Parameters
        ----------
        target : torch.Tensor
            Target data, shape (B, C, H, W) or (B, C, G).

        output : torch.Tensor
            Logits, same shape as the target.

        Returns
        -------
        torch.Tensor
            Scalar loss value.

        Raises
        ------
        ValueError
            If the shapes of target and output differ or the tensors are not
            3-D or 4-D.
        """
        if target.shape != output.shape:
            raise ValueError(
                f"Target and output must match shapes, got {target.shape} vs "
                f"{output.shape}"
            )

        if target.ndim == 4:
            B, C, H, W = target.shape
            # (B, C, H, W) -> (B, C, H*W)
            target = target.reshape(B, C, -1)
            output = output.reshape(B, C, -1)
        elif target.ndim == 3:
            B, C, G = target.shape
        else:
            raise ValueError(
                f"Unsupported shape {target.shape}. Must be (B,C,G) or (B,C,H,W)"
            )

        target_bin = (target >= self.threshold).float()

        # (B, C, G) -> (B*C*G,)
        target_flat = target_bin.reshape(-1)
        output_flat = output.reshape(-1)

        if self.ignore_nans:
            mask = ~torch.isnan(target_flat)
            target_flat = target_flat[mask]
            output_flat = output_flat[mask]

        # Probability of the true class
        p = torch.sigmoid(output_flat)
        pt = p * target_flat + (1 - p) * (1 - target_flat)

        focal_weight = (1 - pt) ** self.gamma
        alpha_t = self.alpha * target_flat + (1 - self.alpha) * (1 - target_flat)

        loss = -alpha_t * focal_weight * torch.log(pt + 1e-8)
        return loss.mean()
