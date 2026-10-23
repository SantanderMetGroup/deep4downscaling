"""
This module contains utility functions for the deep learning models.

Authors: Jose González-Abad, Jorge Baño-Medina
"""

import torch
from torch.utils.data import Dataset
import numpy as np
import xarray as xr
from deep4production.utils.general import get_func_from_string
from deep4production.utils.log import get_logger

log = get_logger("deep.utils")


# --------------------------------------------------------------------------------------------------------------
class StandardDataset(Dataset):
    """
    Standard Pytorch dataset for pairs of x and y.
    Purpose: Provides batching and indexing for predictor and predictand arrays.
    Parameters:
        x (np.ndarray): Array representing the predictor data.
        y (np.ndarray): Array representing the predictand data.
    """

    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        self.x = torch.tensor(x)
        self.y = torch.tensor(y)

    def __len__(self) -> int:
        """
        Returns number of samples in the dataset.
        Returns:
            int: Number of samples.
        """
        return self.x.shape[0]

    def __getitem__(self, idx: int) -> (torch.Tensor, torch.Tensor):
        """
        Returns a tuple (x, y) for a given sample index.
        Parameters:
            idx (int): Sample index.
        Returns:
            tuple: (x, y)
        """
        x = self.x[idx, :]
        y = self.y[idx, :]
        return x, y


# --------------------------------------------------------------------------------------------------------------
def precipitation_NLL_trans(data: xr.Dataset, threshold: float) -> xr.Dataset:
    """
    Performs transformation for NLL Bernoulli-Gamma loss: sets threshold for wet days, zeros dry days.
    Parameters:
        data (xr.Dataset): Data to apply the transformation to.
        threshold (float): Threshold defining the amount for wet days.
    Returns:
        xr.Dataset: The transformed data.
    """
    data_final = data.copy(deep=True)
    epsilon = 1e-06
    threshold = (
        threshold - epsilon
    )  # Include in the distribution of wet days the threshold value
    data_final = data_final - threshold
    data_final = xr.where(cond=data_final < 0, x=0, y=data_final)
    return data_final


# --------------------------------------------------------------------------------------------------------------
class EMA:
    """
    Exponential Moving Average (EMA) utility for model weights.
    Purpose: Maintains shadow weights for model averaging during training.
    Parameters:
        model: PyTorch model.
        device: Device string ('cpu' or 'cuda').
        decay (float): EMA decay rate.
    """

    def __init__(self, model, device, decay=0.5):
        self.model = model
        self.decay = decay
        # Initialize shadow weights as a copy of model parameters
        self.shadow = {
            name: param.clone().detach().to(device)
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    def update(self):
        """
        Updates EMA shadow weights after each optimizer step.
        Returns:
            None
        """
        # Update EMA after each optimizer step
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if name in self.shadow:
                    self.shadow[name] = (
                        self.decay * self.shadow[name] + (1 - self.decay) * param
                    )

    def apply_shadow(self):
        """
        Copies EMA shadow weights to the model and saves current weights as backup.
        Call restore() afterwards to put the training weights back.
        Returns:
            None
        """
        self.backup = {
            name: param.data.clone()
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }
        for name, param in self.model.named_parameters():
            if name in self.shadow:
                param.data.copy_(self.shadow[name])

    def restore(self):
        """
        Restores training weights from the backup saved by apply_shadow().
        Returns:
            None
        """
        for name, param in self.model.named_parameters():
            if name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup = None


# --------------------------------------------------------------------------------------------------------------
def save_model(
    model,
    path,
    optimizer,
    epoch,
    global_step,
    train_losses,
    valid_losses,
    metadata=None,
    scheduler=None,
    extra=None,
):
    """
    Saves model checkpoint to disk, including optimizer, scheduler, losses, and metadata.
    Parameters:
        model: PyTorch model.
        path (str): Output path for checkpoint.
        optimizer: PyTorch optimizer.
        epoch (int): Current epoch.
        global_step (int): Current global step.
        train_losses (list): Training losses.
        valid_losses (list): Validation losses.
        metadata (dict, optional): Metadata dictionary.
        scheduler (optional): Learning rate scheduler.
        extra (dict, optional): Additional top-level entries (e.g. metrics_history).
    Returns:
        None
    """
    checkpoint = {
        "epoch": epoch,
        "global_step": global_step,
        "train_losses": train_losses[-100:],
        "valid_losses": valid_losses[-100:] if valid_losses else None,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "metadata": metadata,
    }
    if extra:
        checkpoint.update(extra)
    torch.save(checkpoint, path)


# --------------------------------------------------------------------------------------------------------------
def strip_wrapper_prefixes(state_dict):
    """Drop the ``_orig_mod.`` (torch.compile) and ``module.`` (DDP) key prefixes of checkpoints saved from a wrapped model."""
    prefixes = ("_orig_mod.", "module.")
    clean = {}
    for key, value in state_dict.items():
        while key.startswith(prefixes):
            key = key.split(".", 1)[1]
        clean[key] = value
    return clean


# --------------------------------------------------------------------------------------------------------------
def resume_model(model, path, optimizer=None, scheduler=None):
    """
    Loads model checkpoint and resumes training state.
    Parameters:
        model: PyTorch model.
        path (str): Checkpoint path.
        optimizer (optional): PyTorch optimizer.
        scheduler (optional): Learning rate scheduler.
    Returns:
        dict: Checkpoint dictionary.
    """
    # Load on CPU and dispatch to `device` parameter-by-parameter via
    # load_state_dict. Loading the whole checkpoint with map_location=device
    # would briefly hold (model_state + Adam moments ≈ 3× model size) on the
    # GPU/CPU at once and then double the Adam state during deep-copy into the
    # optimizer — enough to OOM at resume even when training from scratch fit.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(strip_wrapper_prefixes(checkpoint["model_state_dict"]))
    del checkpoint["model_state_dict"]
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        del checkpoint["optimizer_state_dict"]
    if scheduler and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    log.info(
        "Model resumed from epoch %s step %s",
        checkpoint["epoch"],
        checkpoint["global_step"],
    )
    return checkpoint


# --------------------------------------------------------------------------------------------------------------
def resolve_songunet_downsample(model_params, state_dict):
    """Set ``widen_in_downsample`` on every SongUNet spec that lacks it, inferring it from the weights.

    Checkpoints that predate the flag were built with the legacy widening downsample block,
    whose first conv changes width; with equal widths both layouts are identical.
    """
    if isinstance(model_params, dict):
        if model_params.get("name") == "SongUNet":
            kwargs = model_params.setdefault("kwargs", {})
            if "widen_in_downsample" not in kwargs:
                w = next(
                    (v for k, v in state_dict.items() if k.endswith("enc_downs.0.conv1.weight")),
                    None,
                )
                kwargs["widen_in_downsample"] = bool(w is not None and w.shape[0] != w.shape[1])
        for v in model_params.values():
            resolve_songunet_downsample(v, state_dict)


# --------------------------------------------------------------------------------------------------------------
def load_model(path, map_location=None, return_metadata=False):
    """
    Loads model from checkpoint, rebuilds model from metadata, loads weights, and returns model (and metadata).
    Parameters:
        path (str): Checkpoint path.
        map_location (optional): Device mapping for torch.load.
        return_metadata (bool): Whether to return metadata.
    Returns:
        model: PyTorch model.
        metadata (optional): Metadata dictionary.
    """
    # Load checkpoint
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    state_dict = strip_wrapper_prefixes(checkpoint["model_state_dict"])
    resolve_songunet_downsample(checkpoint["metadata"]["model_params"], state_dict)
    # Use metadata to rebuild model
    model_name, model_module, model_kwargs = (
        checkpoint["metadata"]["model_params"]["name"],
        checkpoint["metadata"]["model_params"]["module"],
        checkpoint["metadata"]["model_params"]["kwargs"],
    )
    model = get_func_from_string(model_module, model_name, model_kwargs)
    # Load weights
    model.load_state_dict(state_dict)
    # Evaluation mode
    model.eval()
    if return_metadata:
        return model, checkpoint["metadata"]
    else:
        return model
