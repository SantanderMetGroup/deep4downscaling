# SPDX-License-Identifier: MIT

"""
GPU-resident batch normalizer for model inputs and outputs.

Every per-variable normalization strategy of deep4downscaling (``mean_std``, ``std``,
``max``, ``minmax_neg1_1``, ``none``) is an affine map, so all of them are folded
into two flat ``(C,)`` buffers (``_norm_mul`` and ``_norm_add``) at construction.
The forward pass is then a single vectorized in-place ``mul_().add_()`` on the
tensor, whatever mix of strategies the channels use.

Operators (e.g. ``sqrt`` for precipitation) are non-linear and stay on the CPU
side. The statistics of a variable with an operator are computed in operator
space when the normalizer block is resolved; the ``stats_transform`` entry is
only set by checkpoints written before that, which held raw statistics.

Authors: Jorge Baño-Medina, Jesús Casado
"""

import importlib
import logging
from collections.abc import Iterable

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

_SUPPORTED_METHODS = ("none", "mean_std", "std", "max", "minmax_neg1_1")


class InputNormalizer(nn.Module):
    """
    Vectorized affine normalizer applied to model inputs (and inverted on outputs).

    Maps every per-variable normalization strategy onto the affine form
    ``y = mul * x + add`` and stores the per-channel coefficients as two persistent
    buffers (``_norm_mul`` and ``_norm_add``) of the normalizer's own
    ``state_dict``. The trainer stores ``normalizer_info`` in the checkpoint
    metadata, and the downscaler rebuilds the normalizer from it.

    Parameters
    ----------
    normalizer_info : dict
        The dict produced by ``PyDataset._resolve_normalizer_info()`` for
        predictors, predictands or forcings (also stored under
        ``metadata["normalizer_x"|"_y"|"_f"]`` in the checkpoint). It must contain:

        - ``"kwargs"``: ``{var_name: {"mean", "std", "min", "max",
          "stats_transform" (optional)}}``. The four statistics must be present
          for every variable, whatever its method.
        - ``"normalizer_func_per_variable"``: ``{var_name: method_name}`` where
          ``method_name`` is one of ``_SUPPORTED_METHODS``. Variables missing
          from this dict are not normalized.

        It may also contain ``"fill_nan"``: a finite number given to the NaNs of
        the tensor after the normalization. When it is absent, NaNs are kept.

    vars : Iterable[str]
        Variable names in channel order (matching the channel axis of the tensors).

    channel_dim : int, optional
        Channel axis of the tensors. By default 1, for the ``(B, C, ...)``
        convention. Use 2 for lagged tensors of shape ``(B, L, C, ...)``.

    Notes
    -----
    For variables with an operator the statistics are computed in operator space
    when the normalizer block is resolved, and ``stats_transform`` is None.
    Checkpoints written before that hold the raw statistics and the operator in
    ``stats_transform``: ``minmax_neg1_1`` then applies the operator to min and
    max, and ``mean_std`` / ``std`` log a warning, because the raw mean/std do not
    describe the operator-applied data.

    The NaNs are filled after the operators (applied on the CPU when the sample is
    read) and after the normalization, so ``fill_nan`` is a value in normalized
    space: with ``mean_std``, 0 is the mean of the variable. The statistics and the
    operators never see the filled value. ``inverse_transform`` does not undo the
    fill.

    Examples
    --------
    The trainer (``deep4downscaling.core.trainers.trainer``) builds and applies these
    normalizers automatically (see ``trainer._normalize_inputs``). Manual usage::

        from deep4downscaling.core.pydatasets.pydataset import PyDataset
        from deep4downscaling.deep.preprocessing.normalizer import InputNormalizer

        resolved = PyDataset._resolve_normalizer_info(
            normalizer_info_recipe, vars_x, predictand=False
        )
        norm_x = InputNormalizer(resolved, vars_x).to(device)

        for x, y, f in dataloader:
            x = x.to(device, non_blocking=True)
            x = norm_x(x)
            y_hat = model(x, ...)
            y_hat = norm_y.inverse_transform(y_hat)
    """

    def __init__(
        self,
        normalizer_info: dict,
        vars: Iterable[str],
        channel_dim: int = 1,
    ) -> None:
        super().__init__()
        if normalizer_info is None:
            raise ValueError(
                "normalizer_info is None — nothing to do. "
                "Skip InputNormalizer entirely for this block."
            )
        if channel_dim < 0:
            raise ValueError("channel_dim must be a non-negative axis index.")

        method_per_var = normalizer_info["normalizer_func_per_variable"]
        kwargs_per_var = normalizer_info["kwargs"]

        vars = list(vars)
        C = len(vars)
        mul = np.ones(C, dtype=np.float32)
        add = np.zeros(C, dtype=np.float32)

        for i, var in enumerate(vars):
            coefficients = _affine_coefficients(
                var, method_per_var.get(var), kwargs_per_var[var]
            )
            if coefficients is None:
                continue
            mul[i], add[i] = coefficients

        # Persistent so the coefficients are part of this module's state_dict
        self.register_buffer("_norm_mul", torch.from_numpy(mul), persistent=True)
        self.register_buffer("_norm_add", torch.from_numpy(add), persistent=True)

        self._vars = vars
        self._channel_dim = channel_dim
        self.fill_nan = _check_fill_nan(normalizer_info.get("fill_nan"))

    @property
    def vars(self) -> list:
        """
        Variable names in channel order.

        Returns
        -------
        list
            A copy of the list of variable names.
        """
        return list(self._vars)

    @property
    def channel_dim(self) -> int:
        """
        Default channel axis.

        Returns
        -------
        int
            The ``channel_dim`` given at construction.
        """
        return self._channel_dim

    def transform(
        self,
        x: torch.Tensor,
        in_place: bool = True,
        channel_dim: int | None = None,
    ) -> torch.Tensor:
        """
        Apply the affine normalization ``x * mul + add``, then give the NaNs the
        value ``fill_nan`` when it is set.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor with the channel axis at ``channel_dim`` (or
            ``self.channel_dim`` if not given).

        in_place : bool, optional
            Modify ``x`` in place to save memory. Set False when the caller still
            needs the unnormalized tensor afterwards. By default True.

        channel_dim : int or None, optional
            Per-call override of the channel axis, for callers that see the same
            variables in two layouts (e.g. the downscaler sees ``(B, C, ...)``
            for non-lagged and ``(B, L, C, ...)`` for lagged inputs). By default
            None, which uses ``self.channel_dim``.

        Returns
        -------
        torch.Tensor
            Normalized tensor. It is the same object as ``x`` when
            ``in_place=True`` and ``x`` is not an inference tensor.
        """
        cd = self._resolve_channel_dim(channel_dim)
        self._check_channels(x, cd)
        if not in_place or x.is_inference():
            # In-place ops on inference tensors are forbidden outside an
            # inference_mode context; clone() returns a normal tensor
            x = x.clone()
        shape = self._broadcast_shape(x.ndim, cd)
        x.mul_(self._norm_mul.view(shape)).add_(self._norm_add.view(shape))
        if self.fill_nan is not None:
            x.masked_fill_(torch.isnan(x), self.fill_nan)
        return x

    def inverse_transform(
        self,
        x: torch.Tensor,
        in_place: bool = True,
        channel_dim: int | None = None,
    ) -> torch.Tensor:
        """
        Invert the affine normalization: ``(x - add) / mul``.

        Use this on model predictions before computing metrics or writing them
        to disk.

        Parameters
        ----------
        x : torch.Tensor
            Normalized tensor with the channel axis at ``channel_dim`` (or
            ``self.channel_dim`` if not given).

        in_place : bool, optional
            Modify ``x`` in place to save memory. By default True.

        channel_dim : int or None, optional
            Per-call override of the channel axis. By default None, which uses
            ``self.channel_dim``.

        Returns
        -------
        torch.Tensor
            Denormalized tensor. It is the same object as ``x`` when
            ``in_place=True`` and ``x`` is not an inference tensor.
        """
        cd = self._resolve_channel_dim(channel_dim)
        self._check_channels(x, cd)
        if not in_place or x.is_inference():
            # In-place ops on inference tensors are forbidden outside an
            # inference_mode context; clone() returns a normal tensor
            x = x.clone()
        shape = self._broadcast_shape(x.ndim, cd)
        x.sub_(self._norm_add.view(shape)).div_(self._norm_mul.view(shape))
        return x

    def forward(self, x: torch.Tensor, channel_dim: int | None = None) -> torch.Tensor:
        """
        Normalize ``x`` in place (see :meth:`transform`).

        Parameters
        ----------
        x : torch.Tensor
            Input tensor with the channel axis at ``channel_dim``.

        channel_dim : int or None, optional
            Per-call override of the channel axis. By default None, which uses
            ``self.channel_dim``.

        Returns
        -------
        torch.Tensor
            Normalized tensor.
        """
        return self.transform(x, in_place=True, channel_dim=channel_dim)

    def _resolve_channel_dim(self, channel_dim: int | None) -> int:
        """
        Return the channel axis to use for one call.

        Parameters
        ----------
        channel_dim : int or None
            Per-call override, or None to use ``self.channel_dim``.

        Returns
        -------
        int
            The channel axis.
        """
        return self._channel_dim if channel_dim is None else int(channel_dim)

    def _broadcast_shape(self, ndim: int, channel_dim: int) -> tuple:
        """
        Shape that broadcasts the ``(C,)`` buffers along ``channel_dim``.

        Parameters
        ----------
        ndim : int
            Number of dimensions of the tensor to normalize.

        channel_dim : int
            Channel axis of that tensor.

        Returns
        -------
        tuple
            Tuple of ones of length ``ndim`` with ``-1`` at ``channel_dim``.
        """
        if channel_dim >= ndim:
            raise ValueError(
                f"channel_dim={channel_dim} is out of range for tensor of "
                f"ndim={ndim}."
            )
        shape = [1] * ndim
        shape[channel_dim] = -1
        return tuple(shape)

    def _check_channels(self, x: torch.Tensor, channel_dim: int) -> None:
        """
        Check that ``x`` has as many channels as the normalizer.

        Parameters
        ----------
        x : torch.Tensor
            Tensor to normalize.

        channel_dim : int
            Channel axis of ``x``.
        """
        C_expected = self._norm_mul.numel()
        C_got = x.shape[channel_dim]
        if C_got != C_expected:
            raise ValueError(
                f"InputNormalizer expected C={C_expected} channels at dim "
                f"{channel_dim} but got x.shape={tuple(x.shape)}."
            )


def _check_fill_nan(fill_nan: float | None) -> float | None:
    """
    Validate the value given to the NaNs after the normalization.

    Parameters
    ----------
    fill_nan : float or None
        Value from ``normalizer_info["fill_nan"]``, or None when not set.

    Returns
    -------
    float or None
        The value as a float, or None when not set.

    Raises
    ------
    ValueError
        If the value is not a finite number.
    """
    if fill_nan is None:
        return None
    if isinstance(fill_nan, bool) or not isinstance(fill_nan, (int, float)):
        raise ValueError(f"fill_nan must be a number; got {fill_nan!r}.")
    if not np.isfinite(fill_nan):
        raise ValueError(f"fill_nan must be finite; got {fill_nan!r}.")
    return float(fill_nan)


def _affine_coefficients(
    var: str, method: str | None, stats: dict
) -> tuple[float, float] | None:
    """
    Compute the affine coefficients ``(mul, add)`` of one variable.

    Parameters
    ----------
    var : str
        Variable name, used in messages.

    method : str or None
        Normalization method, one of ``_SUPPORTED_METHODS``, or None.

    stats : dict
        Statistics of the variable: ``"mean"``, ``"std"``, ``"min"``, ``"max"``
        and, optionally, ``"stats_transform"`` (name of a function in
        ``deep4downscaling.utils.operators``).

    Returns
    -------
    tuple[float, float] or None
        ``(mul, add)`` such that ``y = mul * x + add``, or None when the variable
        is not normalized (``method`` is None or ``"none"``).
    """
    mean_i = float(stats["mean"])
    std_i = float(stats["std"])
    min_i = float(stats["min"])
    max_i = float(stats["max"])
    stats_transform = stats.get("stats_transform")

    if method is None or method == "none":
        return None

    if method == "mean_std":
        if stats_transform is not None:
            logger.warning(
                "Variable '%s' uses 'mean_std' with operator '%s' and raw-space "
                "statistics (checkpoint written by an older version); retrain to "
                "normalize with operator-space statistics.",
                var,
                stats_transform,
            )
        if std_i == 0.0:
            raise ValueError(f"std=0 for variable '{var}'; cannot mean_std-normalize.")
        return 1.0 / std_i, -mean_i / std_i

    if method == "std":
        if stats_transform is not None:
            logger.warning(
                "Variable '%s' uses 'std' with operator '%s' and raw-space "
                "statistics (checkpoint written by an older version); retrain to "
                "normalize with operator-space statistics.",
                var,
                stats_transform,
            )
        if std_i == 0.0:
            raise ValueError(f"std=0 for variable '{var}'; cannot std-normalize.")
        return 1.0 / std_i, 0.0

    if method == "max":
        if max_i == 0.0:
            raise ValueError(f"max=0 for variable '{var}'; cannot max-normalize.")
        return 1.0 / max_i, 0.0

    if method == "minmax_neg1_1":
        return _minmax_neg1_1_coefficients(var, min_i, max_i, stats_transform)

    raise ValueError(
        f"Unknown normalization method '{method}' for variable '{var}'. "
        f"Supported: {_SUPPORTED_METHODS}"
    )


def _minmax_neg1_1_coefficients(
    var: str, min_i: float, max_i: float, stats_transform: str | None
) -> tuple[float, float]:
    """
    Compute the affine coefficients that map ``[min, max]`` to ``[-1, 1]``.

    Parameters
    ----------
    var : str
        Variable name, used in messages.

    min_i : float
        Minimum of the raw variable.

    max_i : float
        Maximum of the raw variable.

    stats_transform : str or None
        Name of a function in ``deep4downscaling.utils.operators`` applied to the
        minimum and maximum first, so that they describe the operator-applied
        data. None to use them as they are.

    Returns
    -------
    tuple[float, float]
        ``(mul, add)`` such that ``y = mul * x + add``.
    """
    if stats_transform is not None:
        ops = importlib.import_module("deep4downscaling.utils.operators")
        fn = getattr(ops, stats_transform)
        min_i = float(fn(min_i))
        max_i = float(fn(max_i))
    rng = max_i - min_i
    if rng == 0.0:
        raise ValueError(
            f"max == min for variable '{var}'; cannot minmax_neg1_1-normalize."
        )
    # y = 2*(x - min)/rng - 1 = (2/rng)*x - (2*min/rng + 1)
    return 2.0 / rng, -2.0 * min_i / rng - 1.0
