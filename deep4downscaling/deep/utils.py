# SPDX-License-Identifier: MIT

"""
Utilities for the deep learning models: a simple dataset, a precipitation
transformation, an exponential moving average of the weights, and the functions
that save, resume and load checkpoints.

Author: Jorge Baño-Medina
"""

import logging

import numpy as np
import torch
import torch.nn as nn
import xarray as xr
from torch.utils.data import Dataset

from deep4downscaling.utils.general import get_func_from_string

logger = logging.getLogger(__name__)


class StandardDataset(Dataset):
    """
    Standard PyTorch dataset of (x, y) pairs indexed along the first axis.

    Parameters
    ----------
    x : np.ndarray
        Predictor data. The first axis indexes the samples.

    y : np.ndarray
        Predictand data. The first axis indexes the samples.
    """

    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        self.x = torch.tensor(x)
        self.y = torch.tensor(y)

    def __len__(self) -> int:
        """
        Number of samples in the dataset.

        Returns
        -------
        int
            Size of the first axis of ``x``.
        """
        return self.x.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return the predictor and predictand of one sample.

        Parameters
        ----------
        idx : int
            Sample index.

        Returns
        -------
        x : torch.Tensor
            Predictor of the sample.

        y : torch.Tensor
            Predictand of the sample.
        """
        x = self.x[idx, :]
        y = self.y[idx, :]
        return x, y


def precipitation_NLL_trans(data: xr.Dataset, threshold: float) -> xr.Dataset:
    """
    Transform precipitation for the Bernoulli-Gamma NLL loss.

    Subtracts ``threshold - 1e-6`` from the data and sets the negative values (dry
    days) to zero, so that wet days (values >= ``threshold``) remain strictly
    positive.

    Parameters
    ----------
    data : xr.Dataset
        Precipitation data. It is not modified.

    threshold : float
        Amount from which a day is considered wet.

    Returns
    -------
    xr.Dataset
        The transformed data.
    """
    data_final = data.copy(deep=True)
    epsilon = 1e-06
    # Keep the threshold value itself in the distribution of wet days
    threshold = threshold - epsilon
    data_final = data_final - threshold
    data_final = xr.where(cond=data_final < 0, x=0, y=data_final)
    return data_final


class EMA:
    """
    Exponential moving average (EMA) of the model weights.

    Keeps a shadow copy of the trainable parameters, updated after each optimizer
    step as ``shadow = decay * shadow + (1 - decay) * param``. The shadow weights
    can be swapped into the model (e.g. for validation and saving) with
    :meth:`apply_shadow` and swapped back with :meth:`restore`.

    Parameters
    ----------
    model : nn.Module
        Model whose parameters are averaged. Only parameters with
        ``requires_grad=True`` are tracked.

    device : str or torch.device
        Device where the shadow weights are stored.

    decay : float, optional
        EMA decay rate. By default 0.5.
    """

    def __init__(
        self, model: nn.Module, device: str | torch.device, decay: float = 0.5
    ) -> None:
        self.model = model
        self.decay = decay
        self.shadow = {
            name: param.clone().detach().to(device)
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    def update(self) -> None:
        """
        Update the shadow weights with the current model weights.

        Call it after each optimizer step.
        """
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if name in self.shadow:
                    self.shadow[name] = (
                        self.decay * self.shadow[name] + (1 - self.decay) * param
                    )

    def load_shadow(self, state_dict: dict) -> None:
        """
        Set the shadow weights from a state dict, e.g. when resuming training.

        Parameters
        ----------
        state_dict : dict
            Tensors by parameter name, such as the ``model_state_dict`` of a
            checkpoint saved with the EMA weights applied. Only the names
            tracked by the EMA are read, and each tensor is copied to the
            device of its shadow weight.

        Raises
        ------
        KeyError
            If ``state_dict`` lacks a name tracked by the EMA. The shadow
            weights read before that name have already been replaced.
        """
        for name, shadow in list(self.shadow.items()):
            self.shadow[name] = state_dict[name].detach().to(shadow.device, copy=True)

    def apply_shadow(self) -> None:
        """
        Copy the shadow weights into the model, backing up the current weights.

        Call :meth:`restore` afterwards to put the training weights back.
        """
        self.backup = {
            name: param.data.clone()
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }
        for name, param in self.model.named_parameters():
            if name in self.shadow:
                param.data.copy_(self.shadow[name])

    def restore(self) -> None:
        """
        Restore the training weights saved by :meth:`apply_shadow`.

        Must be called after :meth:`apply_shadow`. The backup is discarded.
        """
        for name, param in self.model.named_parameters():
            if name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup = None


def save_model(
    model: nn.Module,
    path: str,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    global_step: int,
    train_losses: list,
    valid_losses: list | None,
    metadata: dict | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    extra: dict | None = None,
) -> None:
    """
    Save a training checkpoint to disk with ``torch.save``.

    The checkpoint is a dict with the keys ``epoch``, ``global_step``,
    ``train_losses``, ``valid_losses``, ``model_state_dict``,
    ``optimizer_state_dict``, ``scheduler_state_dict`` and ``metadata``, plus the
    entries of ``extra``.

    Parameters
    ----------
    model : nn.Module
        Model whose ``state_dict`` is saved.

    path : str
        Output path of the checkpoint.

    optimizer : torch.optim.Optimizer
        Optimizer whose ``state_dict`` is saved.

    epoch : int
        Current epoch.

    global_step : int
        Current global step.

    train_losses : list
        Training loss of every epoch, indexed by epoch. The full list is saved.

    valid_losses : list or None
        Validation loss of every epoch, indexed by epoch. The full list is
        saved; None (or an empty list) is saved as None.

    metadata : dict or None, optional
        Metadata needed to rebuild the model (see :func:`load_model`). By default
        None.

    scheduler : torch.optim.lr_scheduler.LRScheduler or None, optional
        Learning rate scheduler. If None, ``scheduler_state_dict`` is None. By
        default None.

    extra : dict or None, optional
        Additional top-level entries (the trainer adds ``best_val_loss``,
        ``metrics_history`` and ``resume_state``). They overwrite the keys above
        if they collide. By default None.

    Notes
    -----
    Checkpoints written before the full history was saved keep only the last
    100 losses; the trainer pads them when resuming (see
    ``Trainer._resume_from_checkpoint``). The ``resume_state`` entry is only
    read when resuming training; :func:`load_model` ignores it.
    """
    checkpoint = {
        "epoch": epoch,
        "global_step": global_step,
        "train_losses": list(train_losses),
        "valid_losses": list(valid_losses) if valid_losses else None,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "metadata": metadata,
    }
    if extra:
        checkpoint.update(extra)
    torch.save(checkpoint, path)


def strip_wrapper_prefixes(state_dict: dict) -> dict:
    """
    Remove the wrapper prefix from the keys of a ``state_dict``.

    Drops the ``_orig_mod.`` prefix (``torch.compile``), repeatedly, of
    checkpoints saved from a compiled model.

    Parameters
    ----------
    state_dict : dict
        State dict, possibly with prefixed keys.

    Returns
    -------
    dict
        New state dict with the same values and the prefix removed.
    """
    prefix = "_orig_mod."
    clean = {}
    for key, value in state_dict.items():
        while key.startswith(prefix):
            key = key[len(prefix):]
        clean[key] = value
    return clean


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """
    Remove the ``torch.compile`` wrapper of a model.

    Parameters
    ----------
    model : torch.nn.Module
        Possibly compiled model.

    Returns
    -------
    torch.nn.Module
        The underlying module (or the model itself if it is not compiled).
    """
    while hasattr(model, "_orig_mod"):
        model = model._orig_mod
    return model


def resume_model(
    model: nn.Module,
    path: str,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
) -> dict:
    """
    Load a checkpoint written by :func:`save_model` to resume training.

    The model, optimizer and scheduler are updated in place.

    Parameters
    ----------
    model : nn.Module
        Model to load the weights into.

    path : str
        Checkpoint path.

    optimizer : torch.optim.Optimizer or None, optional
        Optimizer to restore. If None, its state is not loaded. By default None.

    scheduler : torch.optim.lr_scheduler.LRScheduler or None, optional
        Scheduler to restore, if the checkpoint has a scheduler state. By default
        None.

    Returns
    -------
    dict
        The checkpoint, without ``model_state_dict`` (and without
        ``optimizer_state_dict`` when ``optimizer`` is given).

    Notes
    -----
    The checkpoint is loaded on the CPU and ``load_state_dict`` copies it to the
    device of each parameter. Loading it directly on the device would briefly
    hold the model state and the Adam moments (about three times the model size)
    at once, and then duplicate the Adam state when copying it into the
    optimizer, which can run out of memory even when training from scratch fits.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(strip_wrapper_prefixes(checkpoint["model_state_dict"]))
    del checkpoint["model_state_dict"]
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        del checkpoint["optimizer_state_dict"]
    if scheduler and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    logger.info(
        "Model resumed from epoch %s step %s",
        checkpoint["epoch"],
        checkpoint["global_step"],
    )
    return checkpoint


def resolve_songunet_downsample(model_params: dict, state_dict: dict) -> None:
    """
    Set ``widen_in_downsample`` on every SongUNet spec that lacks it.

    Walks ``model_params`` recursively and, for every dict with
    ``name == "SongUNet"`` whose ``kwargs`` have no ``widen_in_downsample``,
    infers the flag from the weights: it is True when the first downsampling
    convolution (``enc_downs.0.conv1.weight``) changes the number of channels.
    Checkpoints that predate the flag were built with the legacy widening
    downsample block; with equal widths both layouts are identical.

    Parameters
    ----------
    model_params : dict
        Model specification (``name``, ``module``, ``kwargs``), possibly with
        nested specifications (e.g. a diffusion backbone). It is modified in
        place. Values that are not dicts are ignored.

    state_dict : dict
        State dict of the checkpoint, with the wrapper prefixes removed.
    """
    if not isinstance(model_params, dict):
        return
    if model_params.get("name") == "SongUNet":
        kwargs = model_params.setdefault("kwargs", {})
        if "widen_in_downsample" not in kwargs:
            w = next(
                (
                    v
                    for k, v in state_dict.items()
                    if k.endswith("enc_downs.0.conv1.weight")
                ),
                None,
            )
            kwargs["widen_in_downsample"] = bool(
                w is not None and w.shape[0] != w.shape[1]
            )
    for v in model_params.values():
        resolve_songunet_downsample(v, state_dict)


def load_model(
    path: str,
    map_location: str | torch.device | None = None,
    return_metadata: bool = False,
) -> nn.Module | tuple[nn.Module, dict]:
    """
    Rebuild a model from a checkpoint written by :func:`save_model`.

    The model class is taken from ``metadata["model_params"]`` (``module``,
    ``name`` and ``kwargs``), the weights are loaded, and the model is put in
    evaluation mode.

    Parameters
    ----------
    path : str
        Checkpoint path.

    map_location : str, torch.device or None, optional
        Passed to ``torch.load``. By default None.

    return_metadata : bool, optional
        Whether to also return the checkpoint metadata. By default False.

    Returns
    -------
    nn.Module or tuple[nn.Module, dict]
        The model, or ``(model, metadata)`` if ``return_metadata`` is True. The
        returned metadata includes any ``widen_in_downsample`` flag set by
        :func:`resolve_songunet_downsample`.
    """
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    state_dict = strip_wrapper_prefixes(checkpoint["model_state_dict"])
    resolve_songunet_downsample(checkpoint["metadata"]["model_params"], state_dict)

    model_name, model_module, model_kwargs = (
        checkpoint["metadata"]["model_params"]["name"],
        checkpoint["metadata"]["model_params"]["module"],
        checkpoint["metadata"]["model_params"]["kwargs"],
    )
    model = get_func_from_string(model_module, model_name, model_kwargs)

    model.load_state_dict(state_dict)
    model.eval()
    if return_metadata:
        return model, checkpoint["metadata"]
    return model
