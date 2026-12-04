# SPDX-License-Identifier: MIT

"""
Base trainer of deep4downscaling.

The ``trainer`` class builds the pydatasets, data loaders, model and loss from the
blocks of a training recipe and runs the training loop: optimizer and scheduler,
mixed precision (AMP), exponential moving average (EMA) of the weights,
multi-GPU training (DDP), early stopping, training-time metrics, checkpoints and
monitoring through the file-based tracker. Model-specific trainers
(``trainer_<model>.py``) subclass it and override ``model_backprop``.

Author: Jorge Baño-Medina
"""

import contextlib
import csv
import inspect
import logging
import math
import os
import random
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import numpy as np
import torch
import xarray as xr
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader as TorchDataLoader
from torch.utils.data import Dataset, Subset
from torch.utils.data.distributed import DistributedSampler

from deep4downscaling.core.pydatasets.pydataset_multi import (
    MultiSourceDataset,
    merge_source_block,
)
from deep4downscaling.deep.postprocessors import expected_value
from deep4downscaling.deep.preprocessing.normalizer import InputNormalizer
from deep4downscaling.deep.utils import EMA, resume_model, save_model
from deep4downscaling.utils.distributed import (
    all_reduce_mean,
    barrier,
    get_rank,
    get_world_size,
    is_distributed,
    is_main_process,
    unwrap_model,
)
from deep4downscaling.utils.general import get_func_from_string
from deep4downscaling.utils.metrics import build_metrics, check_constraints, summarize
from deep4downscaling.utils.monitors import build_monitor
from deep4downscaling.utils.paths import models_dir

logger = logging.getLogger(__name__)

# Keys of the random number generator states in ``resume_state["rng"]``.
_RNG_KEYS = ("python", "numpy", "torch", "cuda")

# Attributes of ``_TrainingState`` stored in ``resume_state["counters"]``.
_RESUME_COUNTERS = (
    "early_stopping_counter",
    "violation_counter",
    "epoch_ref",
    "step_ref",
    "current_lr",
)


@dataclass
class _MetricsSetup:
    """
    Static configuration of the training-time metrics of a run.

    Parameters
    ----------
    metrics : list
        Metric objects built by ``build_metrics`` (empty when no metric is set).

    constraints : dict
        Upper bounds per metric. Epochs that violate them cannot become the best
        epoch.

    constraint_patience : int or None
        Number of consecutive violating epochs that stops the training, or None
        to never stop because of the constraints.

    loaders : dict
        Data loaders scored by the metrics, keyed by split (``"validation"``,
        ``"train"``).

    csv_path : str
        Path of the ``<model>_metrics.csv`` file.
    """

    metrics: list
    constraints: dict
    constraint_patience: int | None
    loaders: dict
    csv_path: str


@dataclass
class _TrainingState:
    """
    Progress of a training run, updated in place by the training loop.

    Parameters
    ----------
    current_lr : float
        Learning rate after the last scheduler step.

    epoch_init : int, optional
        First epoch of the loop. When resuming, the epoch after the one stored
        in the checkpoint. By default 0.

    global_step : int, optional
        Number of optimizer steps done so far. By default 0.

    epoch_ref : int, optional
        Epoch of the last periodic (``save_every_n_epochs``) checkpoint, or the
        epoch of the resumed checkpoint when it has no ``resume_state``.
        By default 0.

    step_ref : int, optional
        Step of the last periodic (``save_every_n_steps``) checkpoint.
        By default 0.

    best_val_loss : float, optional
        Lowest validation loss of an epoch that met the metric constraints.
        By default infinity.

    early_stopping_counter : int, optional
        Number of epochs since the best epoch. By default 0.

    violation_counter : int, optional
        Number of consecutive epochs that violated the metric constraints.
        By default 0.

    train_losses : list[float], optional
        Training loss of every epoch, indexed by epoch. After resuming from an
        old checkpoint that kept only the last 100 losses, the missing early
        epochs are NaN. By default empty.

    valid_losses : list[float], optional
        Validation loss of every epoch, indexed by epoch (NaN for the missing
        early epochs, as ``train_losses``). By default empty.

    metrics_history : list[dict], optional
        One row per epoch with the losses and the training-time metrics.
        By default empty.

    loss_components : dict[str, dict[str, list[float]]], optional
        Terms of the loss, for losses made of several terms (for example the
        accuracy and spread of the CRPS): ``{"train": {term: values},
        "val": {term: values}}`` with one value per epoch, indexed by epoch.
        By default no terms.
    """

    current_lr: float
    epoch_init: int = 0
    global_step: int = 0
    epoch_ref: int = 0
    step_ref: int = 0
    best_val_loss: float = math.inf
    early_stopping_counter: int = 0
    violation_counter: int = 0
    train_losses: list[float] = field(default_factory=list)
    valid_losses: list[float] = field(default_factory=list)
    metrics_history: list[dict] = field(default_factory=list)
    loss_components: dict[str, dict[str, list[float]]] = field(
        default_factory=lambda: {"train": {}, "val": {}}
    )


def _steps_on_metric(scheduler: torch.optim.lr_scheduler.LRScheduler) -> bool:
    """
    Check whether a scheduler is stepped with a metric instead of after every batch.

    Parameters
    ----------
    scheduler : torch.optim.lr_scheduler.LRScheduler
        Learning rate scheduler.

    Returns
    -------
    bool
        True for ``ReduceLROnPlateau``, which needs the monitored loss.
    """
    return isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)


def _collect_rng_state() -> dict:
    """
    Collect the states of the global random number generators.

    Returns
    -------
    dict
        ``python`` (``random.getstate()``), ``numpy`` (``np.random.get_state()``),
        ``torch`` (``torch.get_rng_state()``) and ``cuda``
        (``torch.cuda.get_rng_state_all()``, or None when CUDA is not available),
        the keys of ``_RNG_KEYS``.
    """
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(rng: dict) -> None:
    """
    Set the global random number generators to the states of ``_collect_rng_state``.

    Parameters
    ----------
    rng : dict
        States returned by ``_collect_rng_state``. The CUDA states are only set
        when ``rng["cuda"]`` is not None.

    Returns
    -------
    None
    """
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None:
        torch.cuda.set_rng_state_all(rng["cuda"])


def _cuda_rng_matches(cuda_states: list[torch.Tensor] | None) -> bool:
    """
    Check whether stored CUDA random states fit the CUDA devices of this process.

    Parameters
    ----------
    cuda_states : list[torch.Tensor] or None
        CUDA states stored by ``_collect_rng_state``.

    Returns
    -------
    bool
        True when CUDA is not available and nothing was stored, or when one
        state was stored per visible CUDA device.
    """
    if not torch.cuda.is_available():
        return cuda_states is None
    return cuda_states is not None and len(cuda_states) == torch.cuda.device_count()


@contextlib.contextmanager
def _preserved_rng_state() -> Iterator[None]:
    """
    Restore the global random number generators when the block ends.

    Code run inside the block (e.g. the tracker diagnostics, which may sample)
    does not shift the random streams of the training.

    Yields
    ------
    None
        Nothing; the states are restored when the block ends, also on error.
    """
    rng = _collect_rng_state()
    try:
        yield
    finally:
        _restore_rng_state(rng)


class Trainer:
    """
    Base trainer: builds every training component from a recipe and trains the model.

    Parameters
    ----------
    data : dict
        The ``data`` block of the recipe: predictor/predictand/forcing blocks,
        ``training_period``, ``validation_period``, ``load_in_memory`` and the
        optional ``sources`` list for multi-source runs.

    dataloader : dict
        The ``dataloader`` block of the recipe (``batch_size``, ``shuffle``,
        ``num_workers``, ``pin_memory``, ``persistent_workers``,
        ``prefetch_factor``).

    id_dir : str
        Run directory (``output_dir/run_ID``).

    model_info : dict
        The ``model_info`` block of the recipe, with ``model_params``,
        ``loss_params``, ``saving_params`` and ``training_params``.

    d4dpy : dict, optional
        Custom pydataset class (``module``, ``name``, ``kwargs``). When not
        provided, ``deep4downscaling.core.pydatasets.pydataset.pydataset`` is used.

    tracker : dict, optional
        The ``tracker`` block of the recipe. When not provided, nothing is
        monitored.

    normalizer_info_x : dict, optional
        Normalizer block of the predictors. By default None (no normalization).

    normalizer_info_y : dict, optional
        Normalizer block of the predictands. By default None (no normalization).

    normalizer_info_f : dict, optional
        Normalizer block of the forcings. By default None (no normalization).

    hardware : dict, optional
        The ``hardware`` block of the recipe. By default an empty dict.

    Notes
    -----
    Mixed precision is enabled with ``training_params.amp: true`` on CUDA. It
    uses bfloat16 when the GPU supports it and float16 with a ``GradScaler``
    otherwise.
    """

    def __init__(
        self,
        data: dict,
        dataloader: dict,
        id_dir: str,
        model_info: dict,
        d4dpy: dict | None = None,
        tracker: dict | None = None,
        normalizer_info_x: dict | None = None,
        normalizer_info_y: dict | None = None,
        normalizer_info_f: dict | None = None,
        hardware: dict | None = None,
    ) -> None:
        """
        Build the trainer. See the class docstring for the parameters.
        """
        if d4dpy is None:
            d4dpy = {}
        logger.info("Starting d4d trainer")
        self.data = data
        self.dataloader = dataloader
        self.model_info = model_info
        self.saving_params = model_info["saving_params"]
        self.loss_params = model_info["loss_params"]
        self.model_params = model_info["model_params"]
        self.training_params = model_info["training_params"]
        self.d4dpy = d4dpy
        if d4dpy:
            self.pydataset = get_func_from_string(d4dpy["module"], d4dpy["name"])
            self.d4dpy = d4dpy["kwargs"]
        else:
            self.pydataset = get_func_from_string(
                "deep4downscaling.core.pydatasets.pydataset", "PyDataset"
            )

        self.hardware = hardware or {}
        self._setup_device()
        self._setup_amp()

        self.id_dir = id_dir
        self.model_dir = models_dir(id_dir)

        self.kwargs_training = self.training_params.get("kwargs", {})

        self.loss_function = self._build_from_recipe(self.loss_params, "Loss")
        self.model_save_name = model_info["saving_params"]["model_save_name"]
        self.model = self._build_from_recipe(self.model_params, "Model")
        self.model_path = f"{self.model_dir}/{self.model_save_name}.pt"

        self._setup_normalizers(
            data, normalizer_info_x, normalizer_info_y, normalizer_info_f
        )

        self.metadata_dict = self.build_metadata()

        # Non-main ranks get a no-op monitor, so monitoring I/O stays on rank 0.
        self._monitor_runner = None  # built on the first diagnostic epoch
        self.monitor = build_monitor(tracker, id_dir=id_dir, is_main=self._is_main)
        if self.monitor.needs_predictions:
            self._setup_monitor_inputs(tracker, data)

    def build_metadata(self) -> dict:
        """
        Build the metadata dictionary with the loss and model parameters.

        Returns
        -------
        dict
            Metadata with ``id_dir``, ``loss_params`` and ``model_params``. The
            ``name`` and ``module`` keys are placed last in each block.
        """
        metadata_dict = {}
        metadata_dict["id_dir"] = self.id_dir
        metadata_dict["loss_params"] = {
            k: v for k, v in self.loss_params.items() if k not in ["name", "module"]
        }
        metadata_dict["loss_params"]["name"] = self.loss_params["name"]
        metadata_dict["loss_params"]["module"] = self.loss_params["module"]
        metadata_dict["model_params"] = {
            k: v for k, v in self.model_params.items() if k not in ["name", "module"]
        }
        metadata_dict["model_params"]["name"] = self.model_params["name"]
        metadata_dict["model_params"]["module"] = self.model_params["module"]
        return metadata_dict

    def cont_metadata(self, pydataset: Dataset) -> dict:
        """
        Complete the metadata with the information of the training pydataset.

        Adds the variables, lagged information, spatial information, operators
        and forcings, and builds the input normalizers (``self.norm_x``,
        ``self.norm_y``, ``self.norm_f``) now that the variable order is known.

        Parameters
        ----------
        pydataset : Dataset
            Training pydataset.

        Returns
        -------
        dict
            The updated ``self.metadata_dict`` (modified in place).
        """
        self.metadata_dict["vars_x"], self.metadata_dict["vars_y"] = (
            pydataset.get_vars()
        )
        self.metadata_dict["num_lagged_x"], self.metadata_dict["num_lagged_y"] = (
            pydataset.get_lagged_info()
        )
        self.metadata_dict["lats_y"], self.metadata_dict["lons_y"] = (
            pydataset.get_coords()
        )
        # (C_y, G_y) gridpoints without target data: the downscaler writes
        # them as NaN.
        self.metadata_dict["fixed_nan_y"] = pydataset.get_fixed_nan()
        self.metadata_dict["transform_to_2D_x"] = pydataset.get_transform2D()
        (
            self.metadata_dict["H_x"],
            self.metadata_dict["W_x"],
            self.metadata_dict["H_y"],
            self.metadata_dict["W_y"],
        ) = pydataset.get_spatial_dims()
        self.metadata_dict["G_x"], self.metadata_dict["G_y"] = (
            pydataset.get_num_gridpoints()
        )
        if self.data["predictors"].get("operator", None) is not None:
            self.metadata_dict["operator_x"] = pydataset.get_operator_info(
                predictands=False
            )
        if self.data["predictands"].get("operator", None) is not None:
            self.metadata_dict["operator_y"] = pydataset.get_operator_info(
                predictands=True
            )
        vars_f, idx_vars_f, _, operator_f = pydataset.get_forcings_info()
        self.metadata_dict["vars_f"] = vars_f
        self.metadata_dict["idx_vars_f"] = idx_vars_f
        self.metadata_dict["operator_f"] = operator_f
        self._build_input_normalizers(pydataset, vars_f, operator_f)
        return self.metadata_dict

    def get_pydatasets(self) -> tuple[Dataset, Dataset | None]:
        """
        Build the training and validation pydatasets and complete the metadata.

        Returns
        -------
        Dataset
            Training pydataset.

        Dataset or None
            Validation pydataset, or None when no ``validation_period`` is set.

        Notes
        -----
        When the tracker logs diagnostics, the ground truth of the validation
        period is stored in ``self.tgt_monitor``.
        """
        kwargs_pydataset = {
            "predictors": self.data["predictors"],
            "predictands": self.data["predictands"],
            "forcings": self.data.get("forcings", {}),
            "load_in_memory": self.data.get("load_in_memory", True),
            "cache_mb": self.data.get("zarr_cache_mb", None),
        }
        kwargs_pydataset.update(**self.d4dpy)
        if self.sources:
            train_dataset = self._build_multi_source(
                kwargs_pydataset, "training_period"
            )
        else:
            train_dataset = self.pydataset(
                temporal_period=self.data["training_period"], **kwargs_pydataset
            )
        valid_dataset = None
        if self.data.get("validation_period", None) is not None:
            if self.sources:
                valid_dataset = self._build_multi_source(
                    kwargs_pydataset, "validation_period"
                )
            else:
                valid_dataset = self.pydataset(
                    temporal_period=self.data["validation_period"], **kwargs_pydataset
                )
            if self.monitor.needs_predictions:
                self.tgt_monitor = valid_dataset.get_target_samples()
        self.metadata_dict = self.cont_metadata(train_dataset)
        logger.info("Pydatasets ready")
        return train_dataset, valid_dataset

    def get_dataloaders(
        self, train_dataset: Dataset, valid_dataset: Dataset | None
    ) -> tuple[TorchDataLoader, TorchDataLoader | None]:
        """
        Build the training and validation data loaders.

        Parameters
        ----------
        train_dataset : Dataset
            Training pydataset.

        valid_dataset : Dataset or None
            Validation pydataset, or None without validation.

        Returns
        -------
        TorchDataLoader
            Training data loader.

        TorchDataLoader or None
            Validation data loader, or None without validation.

        Notes
        -----
        Under DDP each rank reads its own shard through a ``DistributedSampler``,
        which also takes over the shuffling.
        """
        kwargs_dataloader = self._dataloader_kwargs()
        if self._distributed:
            return self._get_distributed_dataloaders(
                train_dataset, valid_dataset, kwargs_dataloader
            )

        train_dataloader = TorchDataLoader(train_dataset, **kwargs_dataloader)
        valid_dataloader = None
        if valid_dataset is not None:
            valid_dataloader = TorchDataLoader(valid_dataset, **kwargs_dataloader)
        logger.info("Dataloaders ready")
        return train_dataloader, valid_dataloader

    def get_num_trainable_parameters(self) -> int:
        """
        Count the trainable parameters of the model.

        Returns
        -------
        int
            Number of parameters with ``requires_grad=True``.
        """
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def model_backprop(
        self,
        model: torch.nn.Module,
        data: tuple,
        optimizer: torch.optim.Optimizer,
        loss_function: Callable,
        device: str | torch.device,
        is_this_training: bool = True,
        **kwargs: Any,
    ) -> torch.Tensor:
        """
        Run the forward pass of one batch, compute the loss and backpropagate.

        The optimizer step is done by the training loop, not here.

        Parameters
        ----------
        model : torch.nn.Module
            Model to train, called as ``model(x, f)``.

        data : tuple
            Batch ``(x, y, f)``. ``f`` is the ``"N/A"`` sentinel when no forcing
            is configured.

        optimizer : torch.optim.Optimizer
            Optimizer whose gradients are reset.

        loss_function : Callable
            Loss called as ``loss_function(target=y, output=prediction)``.

        device : str or torch.device
            Device of the model.

        is_this_training : bool, optional
            Whether to backpropagate the loss. By default True.

        **kwargs : Any
            The ``training_params.kwargs`` of the recipe (unused here).

        Returns
        -------
        torch.Tensor
            Detached loss of the batch. It is not moved to the CPU, so the loop
            does not synchronize with the GPU at every batch.
        """
        x, y, f = self._prepare_batch(data, device)

        optimizer.zero_grad(set_to_none=True)

        with self._amp_ctx():
            prediction = model(x, f)
            loss = loss_function(target=y, output=prediction)

        if is_this_training:
            self._backward(loss)

        return loss.detach()

    def predict_batch(
        self, model: torch.nn.Module, data: tuple, device: str | torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Predict one batch without loss or backpropagation, for the training-time metrics.

        Parameters
        ----------
        model : torch.nn.Module
            Model to evaluate.

        data : tuple
            Batch ``(x, y, f)``.

        device : str or torch.device
            Device of the model.

        Returns
        -------
        torch.Tensor
            Prediction, in the normalized space of the model, with the shape of
            the target. For models trained with ``NLLGaussianLoss`` or
            ``NLLBerGammaLoss`` it is the expected value of the predicted
            distribution (see ``deep4downscaling.deep.postprocessors.expected_value``);
            for other losses it is the model output itself.

        torch.Tensor
            Target, in the normalized space of the model.

        Notes
        -----
        Trainers that override ``model_backprop`` must override this method too.
        The Bernoulli-Gamma expected value adds the ``threshold`` of the loss
        kwargs, which is in the normalized units of the target.
        """
        x, y, f = self._prepare_batch(data, device)
        with self._amp_ctx():
            prediction = model(x, f)
            # Distributional heads are scored on their expected value; other
            # losses get the model output back unchanged.
            prediction = expected_value(
                prediction,
                self.loss_params.get("name"),
                threshold=self._loss_threshold(),
            )
        return prediction, y

    def _loss_threshold(self) -> float | None:
        """
        Read the ``threshold`` of the loss kwargs (used by ``NLLBerGammaLoss``).

        Returns
        -------
        float or None
            The threshold, or None when ``loss_params`` has no ``kwargs`` or the
            kwargs have no ``threshold``.
        """
        loss_kwargs = self.loss_params.get("kwargs") or {}
        return loss_kwargs.get("threshold", None)

    def update_params(
        self,
        optimizer: torch.optim.Optimizer,
        lr: float,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    ) -> float:
        """
        Step the optimizer and, if given, the scheduler.

        Parameters
        ----------
        optimizer : torch.optim.Optimizer
            Optimizer to step.

        lr : float
            Current learning rate.

        scheduler : torch.optim.lr_scheduler.LRScheduler, optional
            Learning rate scheduler. By default None.

        Returns
        -------
        float
            Learning rate after the scheduler step (``lr`` without scheduler).
        """
        optimizer.step()
        if scheduler is not None and not _steps_on_metric(scheduler):
            scheduler.step()
            lr = scheduler.get_last_lr()[0]
        return lr

    def training_loop(
        self,
        training_params: dict,
        saving_params: dict,
        model: torch.nn.Module,
        loss_function: Callable,
        device: str | torch.device,
        train_data: TorchDataLoader,
        valid_data: TorchDataLoader | None = None,
        ema_decay: float | None = None,
        metadata: dict | None = None,
        kwargs: dict | None = None,
    ) -> tuple[list[float], list[float] | None]:
        """
        Train the model: epoch loop with validation, early stopping and checkpoints.

        Parameters
        ----------
        training_params : dict
            The ``training_params`` block (``num_epochs``, ``optimizer_params``,
            ``scheduler_params``, ``patience_early_stopping``, ``grad_clip``,
            ``compile``, ``metrics``, ...).

        saving_params : dict
            The ``saving_params`` block (``save_every_n_epochs``,
            ``save_every_n_steps``, ``resume_checkpoint``).

        model : torch.nn.Module
            Model to train.

        loss_function : Callable
            Loss function.

        device : str or torch.device
            Device to train on.

        train_data : TorchDataLoader
            Training data loader.

        valid_data : TorchDataLoader, optional
            Validation data loader. By default None.

        ema_decay : float, optional
            Decay of the exponential moving average of the weights. By default
            None (no EMA).

        metadata : dict, optional
            Metadata stored in the checkpoints. By default None.

        kwargs : dict, optional
            Extra keyword arguments of ``model_backprop``. By default an empty dict.

        Returns
        -------
        list[float]
            Training loss of every epoch.

        list[float] or None
            Validation loss of every epoch, or None without validation losses.

        Notes
        -----
        Checkpoints are written by rank 0 only and, with EMA, hold the EMA
        weights. With validation data, every epoch whose validation loss is the
        lowest so far (among the epochs that met the metric constraints) writes
        the best checkpoint (``<model>_best.pt``), whether or not
        ``patience_early_stopping`` is set; the patience only decides when the
        training stops. When early stopping triggers, the loop stops before the
        checkpoints of that epoch are written.

        Every checkpoint is written at the end of an epoch, so its ``epoch`` is
        the last epoch that was fully trained and validated. A resumed run
        continues at the next epoch, and nothing is trained when that epoch is
        already ``num_epochs``. Before the first epoch the monitor is told the
        first epoch of the run (``on_training_start``), so the tracker removes
        the metric rows and the snapshot folders of the epochs that are trained
        again.

        Every checkpoint also stores a ``resume_state`` (see
        ``_collect_resume_state``), so that a run resumed from it continues as
        if it had not stopped: same weights, optimizer, scheduler, GradScaler,
        loss state, counters and random number generators at the start of the
        next epoch. The random states are restored right before the epoch
        loop, after everything that draws random numbers during the set-up.
        The tracker diagnostics run with the random states saved and restored
        around them, so they do not shift the training random streams.
        """
        if kwargs is None:
            kwargs = {}
        num_epochs = training_params["num_epochs"]
        patience_early_stopping = training_params.get("patience_early_stopping", None)
        grad_clip = training_params.get("grad_clip", None)

        model = self._prepare_model(model, training_params, device)
        metric_setup = self._setup_training_metrics(
            training_params, train_data, valid_data
        )

        optimizer_params = training_params.get("optimizer_params", {})
        optimizer = torch.optim.Adam(model.parameters(), **optimizer_params)
        state = _TrainingState(current_lr=optimizer_params["lr"])
        scheduler = self._build_scheduler(training_params, optimizer)

        # EMA is built on the unwrapped module so its keys have no DDP prefix.
        ema = None
        if ema_decay is not None:
            ema = EMA(unwrap_model(model), decay=ema_decay, device=device)

        resumed_rng = self._resume_from_checkpoint(
            saving_params, model, optimizer, scheduler, ema, loss_function, state,
            metric_setup, metadata,
        )
        # The tracker drops the metric rows and folders of the epochs trained again.
        self.monitor.on_training_start(state.epoch_init)

        self._log_training_start(num_epochs, device)
        if state.epoch_init > 0 and state.epoch_init >= num_epochs and self._is_main:
            logger.info(
                "The resumed checkpoint already completed %d of %d epochs: "
                "nothing left to train.",
                state.epoch_init,
                num_epochs,
            )
        # Restored last, after everything that draws random numbers in the set-up.
        if resumed_rng is not None:
            _restore_rng_state(resumed_rng)
        for epoch in range(state.epoch_init, num_epochs):
            epoch_start = time.time()
            self._set_sampler_epoch(train_data, epoch)

            train_loss, train_terms = self._train_one_epoch(
                model, train_data, optimizer, scheduler, ema, loss_function,
                device, grad_clip, state, kwargs,
            )
            state.train_losses.append(train_loss)
            # Losses with adaptive per-channel weights (e.g. DWA) update them here.
            if hasattr(loss_function, "on_epoch_end"):
                loss_function.on_epoch_end(epoch=epoch)

            val_loss, val_terms = self._validate_one_epoch(
                model, valid_data, optimizer, loss_function, device, kwargs
            )
            if valid_data is not None:
                state.valid_losses.append(val_loss)
            self._record_loss_components(state, epoch, train_terms, val_terms)

            # Schedulers driven by a metric step once per epoch, on the validation
            # loss when there is validation data and on the training loss otherwise.
            if scheduler is not None and _steps_on_metric(scheduler):
                scheduler.step(val_loss if valid_data is not None else train_loss)
                state.current_lr = scheduler.get_last_lr()[0]

            constraints_ok, violated, metric_values = self._score_training_metrics(
                model, metric_setup, state, epoch, train_loss, val_loss, device
            )
            self.monitor.log_losses(
                epoch,
                state.train_losses,
                state.valid_losses if valid_data is not None else None,
                state.loss_components if state.loss_components["train"] else None,
            )

            epoch_time = np.round(time.time() - epoch_start, 2)
            timestamp = time.strftime("[%H:%M:%S]")
            log_msg = self._format_epoch_line(
                timestamp, epoch, epoch_time, state, train_loss, val_loss,
                metric_setup, metric_values, violated,
            )

            is_best, stop_early = self._check_early_stopping(
                state, epoch, val_loss, constraints_ok, patience_early_stopping,
                metric_setup, metric_values, metadata, timestamp,
            )
            if stop_early:
                break
            if self._constraints_exhausted(
                state, metric_setup, constraints_ok, violated, log_msg, timestamp
            ):
                break

            kwargs_save = self._checkpoint_kwargs(
                model, optimizer, scheduler, state, epoch, valid_data, metadata,
                metric_setup,
            )
            log_msg += self._save_checkpoints(
                kwargs_save, ema, loss_function, saving_params, valid_data, state,
                epoch, is_best,
            )
            # Other ranks wait until rank 0 has written the checkpoints.
            barrier()

            # The diagnostics may sample: they must not shift the training RNG.
            with _preserved_rng_state():
                self.monitor.maybe_log_diagnostics(
                    epoch=epoch,
                    vars=self.metadata_dict["vars_y"],
                    tgt=getattr(self, "tgt_monitor", None),
                    predict=lambda: self._monitor_predict(model, kwargs_save),
                    to_model_space=self._to_model_space,
                )

            if self._is_main:
                logger.info("%s", log_msg)

        # Metrics always have validation data, so the best epoch is tracked.
        if (
            metric_setup.metrics
            and math.isinf(state.best_val_loss)
            and self._is_main
        ):
            logger.warning(
                "No epoch met the metric constraints %s: no %s_best.pt was written.",
                metric_setup.constraints,
                self.model_save_name,
            )

        if self._is_main:
            logger.info("Training completed successfully.")
        return state.train_losses, state.valid_losses if state.valid_losses else None

    def train(
        self, train_dataloader: TorchDataLoader, valid_dataloader: TorchDataLoader | None
    ) -> tuple[list[float], list[float] | None]:
        """
        Train the model with the configuration of the recipe.

        Parameters
        ----------
        train_dataloader : TorchDataLoader
            Training data loader.

        valid_dataloader : TorchDataLoader or None
            Validation data loader, or None without validation.

        Returns
        -------
        list[float]
            Training loss of every epoch.

        list[float] or None
            Validation loss of every epoch, or None without validation losses.
        """
        logger.info("Configuration ready for: %s", self.model_save_name)
        train_loss, val_loss = self.training_loop(
            model=self.model,
            train_data=train_dataloader,
            valid_data=valid_dataloader,
            loss_function=self.loss_function,
            training_params=self.training_params,
            saving_params=self.saving_params,
            device=self.device,
            ema_decay=self.training_params.get("ema_decay", None),
            metadata=self.metadata_dict,
            kwargs=self.kwargs_training,
        )
        logger.info("%s: training finished successfully.", self.model_save_name)
        return train_loss, val_loss

    # Construction helpers

    def _setup_device(self) -> None:
        """
        Select the training device and read the DDP rank information.

        Sets ``_distributed``, ``_world_size``, ``_rank``, ``_is_main``,
        ``_local_rank``, ``device`` and ``device_type``.

        Returns
        -------
        None

        Notes
        -----
        Under DDP each rank uses its local GPU (``cuda:<LOCAL_RANK>``); otherwise
        the device is ``"cuda"`` when available and ``"cpu"`` if not.
        ``device_type`` is the coarse type (``"cuda"`` or ``"cpu"``) used where
        the device index does not matter.
        """
        self._distributed = is_distributed()
        self._world_size = get_world_size()
        self._rank = get_rank()
        self._is_main = is_main_process()
        if self._distributed:
            self._local_rank = int(
                os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", 0))
            )
            self.device = f"cuda:{self._local_rank}"
        else:
            self._local_rank = 0
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device_type = "cuda" if str(self.device).startswith("cuda") else "cpu"

    def _setup_amp(self) -> None:
        """
        Configure mixed precision from ``training_params.amp``.

        Sets ``_amp_enabled``, ``_amp_dtype`` and ``_scaler``.

        Returns
        -------
        None

        Notes
        -----
        AMP is only enabled on CUDA. bfloat16 is used when the GPU supports it,
        float16 otherwise. Only float16 needs a ``GradScaler``, since bfloat16
        has the exponent range of float32.
        """
        amp_cfg = self.training_params.get("amp", False)
        want_amp = bool(amp_cfg) and self.device_type == "cuda"
        amp_dtype = (
            torch.bfloat16
            if (want_amp and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        self._amp_enabled = want_amp
        self._amp_dtype = amp_dtype
        self._scaler = (
            torch.amp.GradScaler(self.device_type)
            if want_amp and amp_dtype == torch.float16
            else None
        )
        if want_amp:
            logger.info(
                "AMP enabled (dtype=%s, scaler=%s)",
                amp_dtype,
                "on" if self._scaler else "off",
            )

    @staticmethod
    def _build_from_recipe(params: dict, label: str) -> Any:
        """
        Instantiate the class named in a recipe block (loss or model).

        Parameters
        ----------
        params : dict
            Recipe block with ``module``, ``name`` and optional ``kwargs``.

        label : str
            Name used in the log message (``"Loss"`` or ``"Model"``).

        Returns
        -------
        Any
            The instance (or the class itself when the block has no ``kwargs``).
        """
        instance = get_func_from_string(
            module_string=params["module"],
            func_string=params["name"],
            kwargs=params.get("kwargs", None),
        )
        logger.info("%s ready: %s from %s", label, params["name"], params["module"])
        return instance

    def _setup_normalizers(
        self,
        data: dict,
        normalizer_info_x: dict | None,
        normalizer_info_y: dict | None,
        normalizer_info_f: dict | None,
    ) -> None:
        """
        Store the normalizer blocks; the normalizer modules are built later.

        Parameters
        ----------
        data : dict
            The ``data`` block of the recipe.

        normalizer_info_x : dict or None
            Normalizer block of the predictors.

        normalizer_info_y : dict or None
            Normalizer block of the predictands.

        normalizer_info_f : dict or None
            Normalizer block of the forcings.

        Returns
        -------
        None

        Notes
        -----
        Multi-source runs (``data.sources``) normalize each source on the CPU
        with its own statistics, and the GPU normalizers are never applied to a
        batch. They are still built, since the checkpoint needs them as the
        default for inference: their blocks are resolved against the first
        source. Inference is expected to override ``normalizer_x``/``_y``/``_f``
        with the statistics of the case being run.
        """
        self.normalizer_info_x = normalizer_info_x
        self.normalizer_info_y = normalizer_info_y
        self.normalizer_info_f = normalizer_info_f
        self.norm_x = None
        self.norm_y = None
        self.norm_f = None
        self.sources = data.get("sources", None)
        self._norm_on_cpu = self.sources is not None
        if not self._norm_on_cpu:
            return

        ref = self.sources[0]
        self.normalizer_info_x = merge_source_block(
            data.get("predictors", {}), ref.get("predictors", {})
        ).get("normalizer", None)
        self.normalizer_info_y = merge_source_block(
            data.get("predictands", {}), ref.get("predictands", {})
        ).get("normalizer", None)
        self.normalizer_info_f = (
            merge_source_block(
                data.get("forcings", {}), ref.get("forcings", {})
            ).get("normalizer", None)
            if data.get("forcings")
            else None
        )
        logger.info(
            "Multi-source run: %d sources, normalization applied per source "
            "on CPU. Checkpoint default normalizers taken from '%s'.",
            len(self.sources),
            ref.get("name", "source_0"),
        )

    def _setup_monitor_inputs(self, cfg: dict, data: dict) -> None:
        """
        Prepare the validation-period prediction used by the tracker diagnostics.

        Resolves the downscaler class and the input and forcing specifications
        of the validation period.

        Parameters
        ----------
        cfg : dict
            The ``tracker`` block. Optional keys ``func_name`` and
            ``func_module`` select the downscaler (by default
            ``deep4downscaling.core.downscalers.downscaler.downscaler``).

        data : dict
            The ``data`` block of the recipe.

        Returns
        -------
        None

        Notes
        -----
        In multi-source runs the shared blocks carry no ``paths``, so the
        prediction uses the first source. The forcings are read from the
        predictand stores, as the pydataset does.
        """
        d4d_name = cfg.get("func_name", "Downscaler")
        d4d_module = cfg.get(
            "func_module", "deep4downscaling.core.downscalers.downscaler"
        )
        self.d4d_func = get_func_from_string(
            module_string=d4d_module, func_string=d4d_name
        )
        ref = self.sources[0] if self.sources else data
        self.input_data = {
            "paths": ref["predictors"]["paths"],
            "years": data["validation_period"],
            "load_in_memory": data["load_in_memory"],
        }
        if data.get("forcings", None) is not None:
            self.forcing_data = {
                "paths": ref["predictands"]["paths"],
                "years": data["validation_period"],
                "load_in_memory": data["load_in_memory"],
            }
        else:
            self.forcing_data = None

    def _build_input_normalizers(
        self, pydataset: Dataset, vars_f: list[str] | None, operator_f: dict | None
    ) -> None:
        """
        Build the GPU input normalizers and store their resolved blocks in the metadata.

        Parameters
        ----------
        pydataset : Dataset
            Training pydataset, which resolves the normalizer blocks against its
            reference statistics.

        vars_f : list[str] or None
            Forcing variables, or None without forcings.

        operator_f : dict or None
            Operator information of the forcings.

        Returns
        -------
        None
        """
        if self.normalizer_info_x is not None:
            resolved_x, self.norm_x = self._build_input_normalizer(
                pydataset, self.normalizer_info_x, self.metadata_dict["vars_x"], "X",
                predictand=False,
                operator_info=self.metadata_dict.get("operator_x"),
            )
            self.metadata_dict["normalizer_x"] = resolved_x
        if self.normalizer_info_y is not None:
            resolved_y, self.norm_y = self._build_input_normalizer(
                pydataset, self.normalizer_info_y, self.metadata_dict["vars_y"], "Y",
                predictand=True,
                operator_info=self.metadata_dict.get("operator_y"),
            )
            self.metadata_dict["normalizer_y"] = resolved_y
        if self.normalizer_info_f is not None and vars_f is not None:
            resolved_f, self.norm_f = self._build_input_normalizer(
                pydataset, self.normalizer_info_f, vars_f, "F",
                predictand=False, forcing=True, operator_info=operator_f,
            )
            self.metadata_dict["normalizer_f"] = resolved_f

    @staticmethod
    def _build_input_normalizer(
        pydataset: Dataset,
        normalizer_info: dict,
        vars: list[str],
        name: str,
        **resolve_kwargs: Any,
    ) -> tuple[dict, InputNormalizer]:
        """
        Resolve one normalizer block and build its ``InputNormalizer``.

        Parameters
        ----------
        pydataset : Dataset
            Pydataset that resolves the block (``_resolve_normalizer_info``).

        normalizer_info : dict
            Normalizer block of the recipe.

        vars : list[str]
            Variables, in channel order.

        name : str
            Name used in the log message (``"X"``, ``"Y"`` or ``"F"``).

        **resolve_kwargs : Any
            Keyword arguments of ``_resolve_normalizer_info`` (``predictand``,
            ``forcing``, ``operator_info``).

        Returns
        -------
        dict
            Resolved normalizer block.

        InputNormalizer
            Normalizer module (channel dimension 1).
        """
        resolved = pydataset._resolve_normalizer_info(
            normalizer_info, vars, **resolve_kwargs
        )
        normalizer = InputNormalizer(resolved, vars, channel_dim=1)
        logger.info(
            "InputNormalizer (%s) ready: %s",
            name,
            resolved.get("normalizer_func_per_variable"),
        )
        return resolved, normalizer

    def _build_multi_source(
        self, kwargs_pydataset: dict, period_key: str
    ) -> MultiSourceDataset:
        """
        Build one pydataset per entry of ``data.sources`` and pool them.

        Each source merges its own ``paths`` and ``normalizer.path_reference``
        into the shared predictor/predictand/forcing blocks, and normalizes on
        the CPU with its own statistics, so that sources with different mean
        states reach the model in a common standardized space.

        Parameters
        ----------
        kwargs_pydataset : dict
            Shared keyword arguments assembled by ``get_pydatasets``.

        period_key : str
            ``"training_period"`` or ``"validation_period"``. A source may
            override it, to make a shorter coverage explicit in the recipe.

        Returns
        -------
        MultiSourceDataset
            The pooled pydatasets.
        """
        # A custom pydataset without this argument would return unnormalized
        # samples, and the trainer does not normalize multi-source batches.
        if "normalize_on_cpu" not in inspect.signature(self.pydataset).parameters:
            raise TypeError(
                f"pydataset class '{self.pydataset.__name__}' does not accept "
                "`normalize_on_cpu`, so it cannot apply the per-source statistics "
                "that `data.sources` requires."
            )
        datasets, names = [], []
        for i, source in enumerate(self.sources):
            name = source.get("name", f"source_{i}")
            period = source.get(period_key, self.data[period_key])
            kwargs = {
                **kwargs_pydataset,
                "predictors": merge_source_block(
                    self.data.get("predictors", {}), source.get("predictors", {})
                ),
                "predictands": merge_source_block(
                    self.data.get("predictands", {}), source.get("predictands", {})
                ),
                "forcings": (
                    merge_source_block(
                        self.data.get("forcings", {}), source.get("forcings", {})
                    )
                    if self.data.get("forcings")
                    else {}
                ),
                "normalize_on_cpu": True,
                **self._source_pydataset_kwargs(name),
            }
            kwargs["normalizer_info_x"] = kwargs["predictors"].get("normalizer")
            kwargs["normalizer_info_y"] = kwargs["predictands"].get("normalizer")
            kwargs["normalizer_info_f"] = kwargs["forcings"].get("normalizer")
            logger.info("Building source '%s' (%s)", name, period_key)
            datasets.append(self.pydataset(temporal_period=period, **kwargs))
            names.append(name)
        return MultiSourceDataset(datasets, names=names)

    def _source_pydataset_kwargs(self, name: str) -> dict:
        """
        Extra pydataset keyword arguments of one source.

        Subclasses override it (e.g. for per-source caches).

        Parameters
        ----------
        name : str
            Name of the source.

        Returns
        -------
        dict
            Extra keyword arguments (empty in the base trainer).
        """
        return {}

    def _dataloader_kwargs(self) -> dict:
        """
        Build the data loader keyword arguments from the ``dataloader`` block.

        Returns
        -------
        dict
            Keyword arguments shared by the training and validation loaders.

        Notes
        -----
        Missing ``num_workers``, ``shuffle`` and ``batch_size`` default to 0,
        False and 1 with a warning. Host memory is pinned on CUDA, and workers
        are kept alive between epochs when there is at least one worker.
        """
        num_workers = self.dataloader.get("num_workers", 0)
        if self.dataloader.get("num_workers", None) is None:
            logger.warning(
                "Number of workers not specified in YAML; using num_workers=0"
            )
        shuffle = self.dataloader.get("shuffle", False)
        if self.dataloader.get("shuffle", None) is None:
            logger.warning("Shuffle not specified in YAML; using shuffle=False")
        batch_size = self.dataloader.get("batch_size", 1)
        if self.dataloader.get("batch_size", None) is None:
            logger.warning("Batch size not specified in YAML; using batch_size=1")
        kwargs_dataloader = {
            "batch_size": batch_size,
            "shuffle": shuffle,
            "num_workers": num_workers,
        }
        if self.device_type == "cuda":
            kwargs_dataloader["pin_memory"] = self.dataloader.get("pin_memory", True)
        if num_workers > 0:
            kwargs_dataloader["persistent_workers"] = self.dataloader.get(
                "persistent_workers", True
            )
            # prefetch_factor is only valid with workers; PyTorch default if unset.
            if "prefetch_factor" in self.dataloader:
                kwargs_dataloader["prefetch_factor"] = self.dataloader[
                    "prefetch_factor"
                ]
        return kwargs_dataloader

    def _get_distributed_dataloaders(
        self,
        train_dataset: Dataset,
        valid_dataset: Dataset | None,
        kwargs_dataloader: dict,
    ) -> tuple[TorchDataLoader, TorchDataLoader | None]:
        """
        Build the data loaders of a DDP run, sharded with ``DistributedSampler``.

        Parameters
        ----------
        train_dataset : Dataset
            Training pydataset.

        valid_dataset : Dataset or None
            Validation pydataset, or None without validation.

        kwargs_dataloader : dict
            Keyword arguments from ``_dataloader_kwargs`` (modified in place).

        Returns
        -------
        TorchDataLoader
            Training data loader.

        TorchDataLoader or None
            Validation data loader, or None without validation.

        Notes
        -----
        The sampler is incompatible with the ``shuffle`` argument of the data
        loader, so it takes over the shuffling. The training loop calls its
        ``set_epoch`` so the order changes at every epoch.
        """
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=self._world_size,
            rank=self._rank,
            shuffle=kwargs_dataloader["shuffle"],
            drop_last=False,
        )
        kwargs_dataloader["sampler"] = train_sampler
        kwargs_dataloader["shuffle"] = False
        train_dataloader = TorchDataLoader(train_dataset, **kwargs_dataloader)
        valid_dataloader = None
        if valid_dataset is not None:
            valid_kwargs = {**kwargs_dataloader}
            valid_kwargs["sampler"] = DistributedSampler(
                valid_dataset,
                num_replicas=self._world_size,
                rank=self._rank,
                shuffle=False,
                drop_last=False,
            )
            valid_dataloader = TorchDataLoader(valid_dataset, **valid_kwargs)
        if self._is_main:
            logger.info("Dataloaders ready (DDP: world_size=%d)", self._world_size)
        return train_dataloader, valid_dataloader

    # Batch helpers shared with the model-specific trainers

    def _amp_ctx(self) -> contextlib.AbstractContextManager:
        """
        Return the autocast context when AMP is enabled, a null context otherwise.

        Returns
        -------
        contextlib.AbstractContextManager
            ``torch.amp.autocast`` or ``contextlib.nullcontext``.
        """
        if self._amp_enabled:
            return torch.amp.autocast(device_type=self.device_type, dtype=self._amp_dtype)
        return contextlib.nullcontext()

    def _to_device(self, tensor: torch.Tensor, device: str | torch.device) -> torch.Tensor:
        """
        Move a tensor to the device, asynchronously on CUDA.

        Parameters
        ----------
        tensor : torch.Tensor
            Tensor to move.

        device : str or torch.device
            Target device.

        Returns
        -------
        torch.Tensor
            The tensor on ``device``.
        """
        return tensor.to(device, non_blocking=self.device_type == "cuda")

    def _backward(self, loss: torch.Tensor) -> None:
        """
        Backpropagate the loss, through the ``GradScaler`` when float16 AMP is on.

        Parameters
        ----------
        loss : torch.Tensor
            Scalar loss.

        Returns
        -------
        None
        """
        if self._scaler is not None:
            self._scaler.scale(loss).backward()
        else:
            loss.backward()

    def _normalize_inputs(
        self,
        x: torch.Tensor | None = None,
        y: torch.Tensor | None = None,
        f: torch.Tensor | None = None,
        channel_dim_x: int = 1,
        channel_dim_y: int = 1,
        channel_dim_f: int = 1,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """
        Apply the GPU input normalizers to the given tensors.

        Parameters
        ----------
        x : torch.Tensor, optional
            Predictors, already on the device. By default None.

        y : torch.Tensor, optional
            Predictands, already on the device. By default None.

        f : torch.Tensor, optional
            Forcings, already on the device. By default None.

        channel_dim_x : int, optional
            Channel dimension of ``x``. By default 1.

        channel_dim_y : int, optional
            Channel dimension of ``y``. By default 1.

        channel_dim_f : int, optional
            Channel dimension of ``f``. By default 1.

        Returns
        -------
        tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]
            ``(x, y, f)``; a tensor without normalizer is returned unchanged.

        Notes
        -----
        Multi-source runs return the tensors unchanged: each source was already
        normalized on the CPU with its own statistics.
        """
        if self._norm_on_cpu:
            return x, y, f
        if x is not None and self.norm_x is not None:
            x = self.norm_x(x, channel_dim=channel_dim_x)
        if y is not None and self.norm_y is not None:
            y = self.norm_y(y, channel_dim=channel_dim_y)
        if f is not None and self.norm_f is not None:
            f = self.norm_f(f, channel_dim=channel_dim_f)
        return x, y, f

    def _prepare_batch(
        self, data: tuple, device: str | torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Move a batch to the device and normalize it; missing forcings become zeros.

        Parameters
        ----------
        data : tuple
            Batch ``(x, y, f)``. ``f`` is the ``"N/A"`` sentinel when no forcing
            is configured.

        device : str or torch.device
            Target device.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            Normalized ``(x, y, f)``. Without forcings ``f`` is a zero tensor
            with the shape of ``y`` and is not normalized.
        """
        x, y, f = data
        x = self._to_device(x, device)
        y = self._to_device(y, device)

        if f[0] != "N/A":
            f = self._to_device(f, device)
            f_is_real = True
        else:
            B, Cy, *spatial = y.shape
            f = torch.zeros(B, Cy, *spatial, device=device)
            f_is_real = False

        x, y, _ = self._normalize_inputs(x=x, y=y)
        if f_is_real:
            _, _, f = self._normalize_inputs(f=f)
        return x, y, f

    def _prepare_batch_with_cond_high(
        self, data: tuple, device: str | torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """
        Move a batch to the device and normalize it; missing forcings become None.

        Used by the SongUNet-based trainers, where the forcing is the optional
        high-resolution conditioning (``cond_high``).

        Parameters
        ----------
        data : tuple
            Batch ``(x, y, f)``. ``f`` is a tensor, or the ``"N/A"`` sentinel
            (collated into a list of strings) when no forcing is configured.

        device : str or torch.device
            Target device.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]
            Normalized ``(x, y, f)``, with ``f`` None without forcings. ``y``
            and ``f`` are images, (B, C, H_y, W_y): SongUNet is an image
            backbone. These trainers flatten prediction and target to
            (B, C, GP) before the loss.

        Notes
        -----
        The forcing is tested with ``torch.is_tensor`` because the default
        collate turns the per-sample ``"N/A"`` strings into a list.
        """
        x, y, f = data
        x = self._to_device(x, device)
        y = self._to_device(y, device)
        if not torch.is_tensor(f):
            x, y, _ = self._normalize_inputs(x=x, y=y)
            return x, self._predictand_to_grid(y), None
        f = self._to_device(f, device)
        x, y, f = self._normalize_inputs(x=x, y=y, f=f)
        return x, self._predictand_to_grid(y), self._predictand_to_grid(f)

    def _predictand_to_grid(self, tensor: torch.Tensor) -> torch.Tensor:
        """
        Reshape a flat predictand or forcing batch to the predictand grid.

        Parameters
        ----------
        tensor : torch.Tensor
            Batch of shape (B, C, GP).

        Returns
        -------
        torch.Tensor
            View of shape (B, C, H_y, W_y).

        Raises
        ------
        ValueError
            If the predictand is not on a regular grid.
        """
        H_y = self.metadata_dict.get("H_y")
        W_y = self.metadata_dict.get("W_y")
        if H_y is None or W_y is None:
            raise ValueError(
                f"{type(self).__name__} needs a predictand on a regular grid: "
                "the model is an image backbone."
            )
        return tensor.unflatten(dim=-1, sizes=(H_y, W_y))

    # Training-loop helpers

    def _prepare_model(
        self, model: torch.nn.Module, training_params: dict, device: str | torch.device
    ) -> torch.nn.Module:
        """
        Move the model and normalizers to the device and wrap the model for DDP and compile.

        Parameters
        ----------
        model : torch.nn.Module
            Model to train.

        training_params : dict
            The ``training_params`` block (``ddp_find_unused_parameters``,
            ``compile``).

        device : str or torch.device
            Training device.

        Returns
        -------
        torch.nn.Module
            The model, wrapped in DDP and/or compiled when requested.
        """
        model = model.to(device)
        if self.norm_x is not None:
            self.norm_x = self.norm_x.to(device)
        if self.norm_y is not None:
            self.norm_y = self.norm_y.to(device)
        if self.norm_f is not None:
            self.norm_f = self.norm_f.to(device)
        model_size = sum(p.numel() for p in model.parameters())
        model_mb = model_size * 4 / (1024**2)  # float32
        if self._is_main:
            logger.info(
                "Model parameters: %s (%.2f MB)", format(model_size, ","), model_mb
            )

        # DDP wraps after .to(device) so its buckets live on the right GPU.
        if self._distributed:
            find_unused = bool(training_params.get("ddp_find_unused_parameters", False))
            model = DDP(
                model,
                device_ids=[self._local_rank],
                output_device=self._local_rank,
                find_unused_parameters=find_unused,
            )

        compile_cfg = training_params.get("compile", False)
        if compile_cfg:
            model = self._compile_model(model, compile_cfg)
        return model

    @staticmethod
    def _compile_model(model: torch.nn.Module, compile_cfg: bool | str) -> torch.nn.Module:
        """
        Compile the model with ``torch.compile``.

        Parameters
        ----------
        model : torch.nn.Module
            Model to compile.

        compile_cfg : bool or str
            ``training_params.compile``: True for the default mode, or a mode
            name such as ``"reduce-overhead"`` or ``"max-autotune"``.

        Returns
        -------
        torch.nn.Module
            The compiled model, or the model unchanged on PyTorch < 2.0.

        Notes
        -----
        The first epoch is slow because of the kernel compilation. The compiled
        model keeps the ``state_dict`` interface, so checkpoints are unaffected.
        """
        if not hasattr(torch, "compile"):
            logger.warning(
                "torch.compile requires PyTorch >= 2.0; skipping (upgrade to benefit)."
            )
            return model
        compile_mode = compile_cfg if isinstance(compile_cfg, str) else "default"
        model = torch.compile(model, mode=compile_mode)
        logger.info(
            "Model compiled (mode=%s); first epoch will be slow (kernel compilation).",
            compile_mode,
        )
        return model

    def _setup_training_metrics(
        self,
        training_params: dict,
        train_data: TorchDataLoader,
        valid_data: TorchDataLoader | None,
    ) -> _MetricsSetup:
        """
        Build the training-time metrics of ``training_params.metrics``.

        Parameters
        ----------
        training_params : dict
            The ``training_params`` block.

        train_data : TorchDataLoader
            Training data loader.

        valid_data : TorchDataLoader or None
            Validation data loader.

        Returns
        -------
        _MetricsSetup
            Metrics, constraints and the data loaders they score.

        Notes
        -----
        The metrics are scored every epoch in eval mode. Epochs that violate
        the ``constraints`` never become the best epoch, and
        ``constraint_patience`` consecutive violations stop the training.
        """
        metrics_cfg = training_params.get("metrics") or {}
        metrics = build_metrics(metrics_cfg.get("monitor"), self.metadata_dict["vars_y"])
        constraints = metrics_cfg.get("constraints") or {}
        constraint_patience = metrics_cfg.get("constraint_patience", None)
        loaders = {}
        csv_path = f"{self.model_path[:-3]}_metrics.csv"
        if constraints and not metrics:
            raise ValueError(
                "training_params.metrics.constraints needs training_params.metrics.monitor."
            )
        if metrics:
            self._check_metrics_support()
            if valid_data is None:
                raise ValueError("training_params.metrics needs a validation_period.")
            loaders["validation"] = valid_data
            if any("train" in m.splits for m in metrics):
                n_train = metrics_cfg.get("train_subset_size") or len(valid_data.dataset)
                loaders["train"] = self._build_train_eval_loader(train_data, n_train)
        return _MetricsSetup(metrics, constraints, constraint_patience, loaders, csv_path)

    def _check_metrics_support(self) -> None:
        """
        Fail early when a trainer with a custom forward pass has no ``predict_batch``.

        Returns
        -------
        None
        """
        cls = type(self)
        if (
            cls.model_backprop is not Trainer.model_backprop
            and cls.predict_batch is Trainer.predict_batch
        ):
            raise NotImplementedError(
                f"training_params.metrics: {cls.__module__} overrides model_backprop but "
                "not predict_batch, so its predictions cannot be scored."
            )

    def _build_train_eval_loader(self, train_data: TorchDataLoader, n: int) -> TorchDataLoader:
        """
        Build a loader over a fixed, evenly spaced subset of the training samples.

        Parameters
        ----------
        train_data : TorchDataLoader
            Training data loader.

        n : int
            Number of samples (clipped to the dataset size, at least 1).

        Returns
        -------
        TorchDataLoader
            Unshuffled loader scored in eval mode by the training-time metrics.
        """
        dataset = train_data.dataset
        n = max(1, min(int(n), len(dataset)))
        idx = sorted(set(np.linspace(0, len(dataset) - 1, n).round().astype(int).tolist()))
        subset = Subset(dataset, idx)
        num_workers = min(4, self.dataloader.get("num_workers", 0) or 0)
        kwargs = {
            "batch_size": train_data.batch_size,
            "shuffle": False,
            "num_workers": num_workers,
        }
        if self.device_type == "cuda":
            kwargs["pin_memory"] = True
        if num_workers > 0:
            kwargs["persistent_workers"] = True
        if self._distributed:
            kwargs["sampler"] = DistributedSampler(
                subset,
                num_replicas=self._world_size,
                rank=self._rank,
                shuffle=False,
                drop_last=False,
            )
        logger.info(
            "Training-time metrics: scoring %d fixed training samples per epoch", len(idx)
        )
        return TorchDataLoader(subset, **kwargs)

    def _build_scheduler(
        self, training_params: dict, optimizer: torch.optim.Optimizer
    ) -> torch.optim.lr_scheduler.LRScheduler | None:
        """
        Build the learning rate scheduler of ``training_params.scheduler_params``.

        Parameters
        ----------
        training_params : dict
            The ``training_params`` block. ``scheduler_params.type`` names a
            class of ``torch.optim.lr_scheduler``; ``LambdaLR`` also needs
            ``lr_lambda``, a function of ``deep4downscaling.deep.schedulers``
            whose parameters are frozen with ``scheduler_params.kwargs``.

        optimizer : torch.optim.Optimizer
            Optimizer to schedule.

        Returns
        -------
        torch.optim.lr_scheduler.LRScheduler or None
            The scheduler, or None when no ``scheduler_params`` is set.
        """
        scheduler_params = training_params.get("scheduler_params", None)
        if scheduler_params is None:
            return None
        scheduler_type = scheduler_params["type"]
        scheduler_func = get_func_from_string(
            module_string="torch.optim.lr_scheduler", func_string=scheduler_type
        )
        scheduler_kwargs = scheduler_params.get("kwargs", None)
        if scheduler_type == "LambdaLR":
            lambda_name = scheduler_params.get("lr_lambda", None)
            if lambda_name is None:
                raise ValueError("LambdaLR requires 'lr_lambda' parameter in config YAML")
            lr_lambda_func = get_func_from_string(
                module_string="deep4downscaling.deep.schedulers",
                func_string=lambda_name,
            )
            lr_lambda = partial(lr_lambda_func, **scheduler_kwargs)
            scheduler = scheduler_func(optimizer, lr_lambda=lr_lambda)
        else:
            scheduler = scheduler_func(optimizer, **scheduler_kwargs)
        logger.info("Loaded scheduler: %s", scheduler_type)
        return scheduler

    def _resume_from_checkpoint(
        self,
        saving_params: dict,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None,
        ema: EMA | None,
        loss_function: Callable,
        state: _TrainingState,
        metric_setup: _MetricsSetup,
        metadata: dict | None,
    ) -> dict | None:
        """
        Restore the model, optimizer, scheduler and training state from ``resume_checkpoint``.

        Parameters
        ----------
        saving_params : dict
            The ``saving_params`` block. ``resume_checkpoint`` is a file name in
            the models folder; nothing is done when it is not set.

        model : torch.nn.Module
            Model (possibly wrapped); the weights are loaded into the unwrapped
            module so the saved keys match.

        optimizer : torch.optim.Optimizer
            Optimizer to restore.

        scheduler : torch.optim.lr_scheduler.LRScheduler or None
            Scheduler to restore.

        ema : EMA or None
            EMA of the weights. Its shadow weights are set to the top-level
            ``model_state_dict`` of the checkpoint.

        loss_function : Callable
            Loss function, whose state is restored when it is an ``nn.Module``.

        state : _TrainingState
            Training state, updated in place.

        metric_setup : _MetricsSetup
            Training-time metrics of the run.

        metadata : dict or None
            Checkpoint metadata of this run. With training-time metrics, the
            ``selection`` of the checkpoint metadata is copied into it
            (modified in place).

        Returns
        -------
        dict or None
            Random states to restore right before the first epoch (see
            ``_collect_rng_state``), on rank 0 only. None when nothing is
            resumed, on the other ranks, or when the checkpoint has no random
            states.

        Notes
        -----
        A missing checkpoint file only logs a warning, and training starts from
        scratch. Checkpoints are written at the end of an epoch, so training
        continues at the epoch after the stored ``epoch``.

        The training weights, the GradScaler and loss states and the counters
        (early stopping, constraints, checkpoint cadence, logged learning rate)
        come from the ``resume_state`` of the checkpoint. With EMA, the
        top-level ``model_state_dict`` holds the EMA weights and
        ``resume_state["model_state_dict"]`` the raw training weights. A
        checkpoint without ``resume_state`` resumes as before it existed: the
        top-level weights are both the training and the EMA weights, the
        counters are derived from the loss history (``_restore_history``),
        ``epoch_ref`` and ``step_ref`` are the epoch and step of the checkpoint,
        and the random states are not restored. One warning lists what could
        not be restored (``_warn_resume_gaps``).
        """
        if saving_params.get("resume_checkpoint", None) is None:
            return None
        path_checkpoint = f"{self.model_dir}/{saving_params['resume_checkpoint']}"
        if not os.path.exists(path_checkpoint):
            if self._is_main:
                logger.warning(
                    "Checkpoint specified for resuming training not found at %s; "
                    "starting from scratch.",
                    path_checkpoint,
                )
            return None

        if self._is_main:
            logger.info("Resuming training from checkpoint: %s", path_checkpoint)
        checkpoint = resume_model(
            path=path_checkpoint,
            model=unwrap_model(model),
            optimizer=optimizer,
            scheduler=scheduler,
        )
        # The top-level weights are the EMA weights when the checkpoint has EMA.
        if ema is not None:
            ema.load_shadow(dict(unwrap_model(model).named_parameters()))
        state.epoch_ref = checkpoint["epoch"]
        state.epoch_init = checkpoint["epoch"] + 1
        state.step_ref = state.global_step = checkpoint["global_step"]
        self._restore_history(state, checkpoint, metric_setup)
        stored_selection = (checkpoint.get("metadata") or {}).get("selection")
        if metric_setup.metrics and metadata is not None and stored_selection is not None:
            metadata["selection"] = stored_selection

        resume_state = checkpoint.get("resume_state")
        missing = self._restore_resume_state(
            resume_state or {}, model, ema, loss_function, state
        )
        rng, missing_rng = self._select_rng_state((resume_state or {}).get("rng"))
        self._warn_resume_gaps(
            path_checkpoint, resume_state is not None, missing + missing_rng
        )
        if self._is_main:
            logger.info(
                "Resume training: checkpoint=%s last completed epoch=%d "
                "global_step=%d; continuing at epoch %d",
                path_checkpoint,
                checkpoint["epoch"],
                state.global_step,
                state.epoch_init,
            )
        return rng

    def _restore_history(
        self, state: _TrainingState, checkpoint: dict, metric_setup: _MetricsSetup
    ) -> None:
        """
        Restore the loss and metrics history, the best validation loss and the counters.

        Parameters
        ----------
        state : _TrainingState
            Training state, updated in place. ``epoch_init`` must be set.

        checkpoint : dict
            Checkpoint returned by ``resume_model``.

        metric_setup : _MetricsSetup
            Training-time metrics of the run.

        Returns
        -------
        None

        Notes
        -----
        Checkpoints store the loss of every epoch and the best validation loss
        (``best_val_loss``), and the terms of the loss of every epoch
        (``loss_components``) when the loss has terms. Older checkpoints kept
        only the last 100 losses and
        no ``best_val_loss``: their lists are padded at the front with NaN so
        the list index is the epoch again (with a warning), and the best
        validation loss falls back to the lowest stored one. See
        ``_restore_best_val_loss`` for the early-stopping counter. With
        training-time metrics, ``_restore_metrics_state`` then sets both from
        the stored metrics history.
        """
        # Checkpoints without validation store None instead of an empty list.
        num_done = checkpoint["epoch"] + 1
        stored_train = checkpoint.get("train_losses") or []
        stored_valid = checkpoint.get("valid_losses") or []
        state.train_losses = self._pad_loss_history(stored_train, num_done)
        state.valid_losses = (
            self._pad_loss_history(stored_valid, num_done) if stored_valid else []
        )
        num_stored = min(len(stored_train), len(stored_valid or stored_train))
        if num_stored < num_done and self._is_main:
            logger.warning(
                "The checkpoint holds the losses of the last %d of %d epochs: the "
                "early loss history is not available in this checkpoint. The "
                "missing epochs are set to NaN.",
                num_stored,
                num_done,
            )
        stored_components = checkpoint.get("loss_components") or {}
        state.loss_components = {
            split: {
                term: self._pad_loss_history(values, num_done)
                for term, values in (stored_components.get(split) or {}).items()
            }
            for split in ("train", "val")
        }
        if state.valid_losses:
            self._restore_best_val_loss(state, checkpoint.get("best_val_loss", None))
        if metric_setup.metrics and checkpoint.get("metrics_history"):
            self._restore_metrics_state(state, checkpoint["metrics_history"])

    def _restore_resume_state(
        self,
        resume_state: dict,
        model: torch.nn.Module,
        ema: EMA | None,
        loss_function: Callable,
        state: _TrainingState,
    ) -> list[str]:
        """
        Restore the raw weights, GradScaler, loss state and counters of a ``resume_state``.

        Parameters
        ----------
        resume_state : dict
            The ``resume_state`` of the checkpoint (see ``_collect_resume_state``),
            or an empty dict for a checkpoint written without it.

        model : torch.nn.Module
            Model (possibly wrapped). The raw training weights are loaded into
            the unwrapped module.

        ema : EMA or None
            EMA of the weights, or None without EMA.

        loss_function : Callable
            Loss function.

        state : _TrainingState
            Training state; the counters and ``current_lr`` are updated in place.

        Returns
        -------
        list[str]
            Pieces the current run needs that ``resume_state`` does not hold.
            For them the run keeps what was restored from the rest of the
            checkpoint (e.g. the EMA weights as training weights, the counters
            derived from the loss history).
        """
        missing = []
        raw_weights = resume_state.get("model_state_dict")
        if raw_weights is not None:
            unwrap_model(model).load_state_dict(raw_weights)
        elif ema is not None:
            missing.append(
                "the raw training weights (training continues from the "
                "model_state_dict of the checkpoint)"
            )

        scaler_state = resume_state.get("scaler_state_dict")
        if self._scaler is not None and scaler_state:
            self._scaler.load_state_dict(scaler_state)
        elif self._scaler is not None:
            missing.append("the GradScaler state")

        if not self._restore_loss_state(loss_function, resume_state.get("loss_state_dict")):
            missing.append("the loss state")

        counters = resume_state.get("counters")
        if counters is None or any(name not in counters for name in _RESUME_COUNTERS):
            missing.append(
                "the early-stopping, constraint and checkpoint-cadence counters "
                "and the logged learning rate"
            )
            return missing
        for name in _RESUME_COUNTERS:
            setattr(state, name, counters[name])
        return missing

    @staticmethod
    def _restore_loss_state(loss_function: Callable, loss_state: dict | None) -> bool:
        """
        Load a stored state into a loss whose state changes during training.

        Parameters
        ----------
        loss_function : Callable
            Loss function. Only an ``nn.Module`` with ``on_epoch_end`` (e.g.
            ``DWAWeightedMseLoss``) has a state that training changes; the
            buffers of the other losses come from the recipe and are kept.

        loss_state : dict or None
            ``resume_state["loss_state_dict"]`` of the checkpoint, or None.

        Returns
        -------
        bool
            False when the loss has a state (e.g. the epoch statistics of
            ``DWAWeightedMseLoss``) and ``loss_state`` is None or has other
            keys, so nothing is loaded. True otherwise.
        """
        if not isinstance(loss_function, torch.nn.Module):
            return True
        if not hasattr(loss_function, "on_epoch_end"):
            return True
        current = loss_function.state_dict()
        if loss_state is None or set(loss_state) != set(current):
            return not current
        loss_function.load_state_dict(loss_state)
        return True

    def _select_rng_state(self, rng: dict | None) -> tuple[dict | None, list[str]]:
        """
        Select the stored random states that this process restores.

        Parameters
        ----------
        rng : dict or None
            ``resume_state["rng"]`` of the checkpoint, or None.

        Returns
        -------
        dict or None
            States to restore. Only rank 0 restores them; the other ranks get
            None and keep their current states. The CUDA states are left out
            when they do not fit the CUDA devices of this process.

        list[str]
            Random states that cannot be restored (always empty on the other
            ranks).
        """
        if not self._is_main:
            return None, []
        if rng is None or any(key not in rng for key in _RNG_KEYS):
            return None, ["the random number generator states"]
        if _cuda_rng_matches(rng["cuda"]):
            return rng, []
        return {**rng, "cuda": None}, [
            "the CUDA random number generator states (the CUDA devices differ "
            "from those of the checkpoint)"
        ]

    def _warn_resume_gaps(
        self, path_checkpoint: str, has_resume_state: bool, missing: list[str]
    ) -> None:
        """
        Warn once (rank 0) about the training state that a resume cannot restore.

        Parameters
        ----------
        path_checkpoint : str
            Path of the resumed checkpoint.

        has_resume_state : bool
            Whether the checkpoint has a ``resume_state``.

        missing : list[str]
            Pieces that cannot be restored. Nothing is logged when empty.

        Returns
        -------
        None
        """
        if not missing or not self._is_main:
            return
        if has_resume_state:
            logger.warning(
                "The 'resume_state' of checkpoint %s lacks %s. The resumed run "
                "may differ from an uninterrupted one.",
                path_checkpoint,
                "; ".join(missing),
            )
            return
        logger.warning(
            "Checkpoint %s has no 'resume_state' (written by an older version), "
            "so %s cannot be restored. Training resumes as before, but it may "
            "differ from an uninterrupted run.",
            path_checkpoint,
            "; ".join(missing),
        )

    @staticmethod
    def _pad_loss_history(losses: list[float], num_epochs: int) -> list[float]:
        """
        Pad a resumed loss history at the front so its index is the epoch.

        Parameters
        ----------
        losses : list[float]
            Losses stored in the checkpoint: the last ``len(losses)`` epochs.

        num_epochs : int
            Number of epochs completed by the checkpoint (its ``epoch`` + 1).

        Returns
        -------
        list[float]
            A new list of length ``max(num_epochs, len(losses))``: the stored
            losses preceded by NaN for the epochs they do not cover.
        """
        missing = num_epochs - len(losses)
        if missing <= 0:
            return list(losses)
        return [float("nan")] * missing + list(losses)

    @staticmethod
    def _restore_best_val_loss(state: _TrainingState, stored_best: float | None) -> None:
        """
        Restore the best validation loss and the early-stopping counter.

        Parameters
        ----------
        state : _TrainingState
            Training state, updated in place. ``valid_losses`` must hold the
            resumed validation history, indexed by epoch (NaN for the epochs
            not available).

        stored_best : float or None
            ``best_val_loss`` stored in the checkpoint, or None for checkpoints
            written before it was stored.

        Returns
        -------
        None

        Notes
        -----
        With ``stored_best`` the counter is the number of epochs after the
        first epoch with that loss, or the length of the history when no epoch
        has it (e.g. ``inf``, when no epoch met the metric constraints).
        Without it, the best loss is the lowest entry of the history, ignoring
        NaN, and the counter is the number of epochs after it; nothing is
        restored when every entry is NaN.
        """
        valid = np.asarray(state.valid_losses, dtype=float)
        if stored_best is not None:
            state.best_val_loss = float(stored_best)
            hits = (
                np.flatnonzero(valid == state.best_val_loss)
                if math.isfinite(state.best_val_loss)
                else np.array([], dtype=int)
            )
            state.early_stopping_counter = (
                len(valid) - 1 - int(hits[0]) if hits.size else len(valid)
            )
            return
        if np.isnan(valid).all():
            return
        best_idx = int(np.nanargmin(valid))
        state.best_val_loss = float(valid[best_idx])
        state.early_stopping_counter = len(valid) - 1 - best_idx

    @staticmethod
    def _restore_metrics_state(state: _TrainingState, metrics_history: list[dict]) -> None:
        """
        Restore the best epoch and the counters from a resumed metrics history.

        With training-time metrics the best epoch is the one with the lowest
        validation loss among the epochs that met the constraints.

        Parameters
        ----------
        state : _TrainingState
            Training state, updated in place. ``epoch_init`` must be set: only
            the rows of the epochs before it (the epochs already trained) are
            kept.

        metrics_history : list[dict]
            Metrics history stored in the checkpoint.

        Returns
        -------
        None
        """
        state.metrics_history = [
            r for r in metrics_history if r["epoch"] < state.epoch_init
        ]
        ok_rows = [r for r in state.metrics_history if r["constraints_ok"]]
        best_row = min(ok_rows, key=lambda r: r["val_loss"]) if ok_rows else None
        state.best_val_loss = best_row["val_loss"] if best_row else math.inf
        state.early_stopping_counter = sum(
            1
            for r in state.metrics_history
            if best_row is None or r["epoch"] > best_row["epoch"]
        )
        state.violation_counter = 0
        for r in reversed(state.metrics_history):
            if r["constraints_ok"]:
                break
            state.violation_counter += 1

    def _log_training_start(self, num_epochs: int, device: str | torch.device) -> None:
        """
        Log the start of the training.

        Parameters
        ----------
        num_epochs : int
            Total number of epochs.

        device : str or torch.device
            Training device.

        Returns
        -------
        None

        Notes
        -----
        With ``NLLBerGammaLoss``, a ``threshold`` and a predictand normalizer,
        it also logs that the threshold is compared with the normalized target.
        """
        if not self._is_main:
            return
        world_tag = f" (DDP, world_size={self._world_size})" if self._distributed else ""
        logger.info(
            "Starting training for %d epochs on %s%s",
            num_epochs,
            str(device).upper(),
            world_tag,
        )
        threshold = self._loss_threshold()
        if (
            self.loss_params.get("name") == "NLLBerGammaLoss"
            and threshold is not None
            and self.normalizer_info_y is not None
        ):
            logger.info(
                "NLLBerGammaLoss threshold %s is compared with the normalized "
                "target, so it is in normalized units, not in physical units.",
                threshold,
            )

    def _set_sampler_epoch(self, train_data: TorchDataLoader, epoch: int) -> None:
        """
        Reseed the DDP sampler so the shuffled order changes at every epoch.

        Parameters
        ----------
        train_data : TorchDataLoader
            Training data loader.

        epoch : int
            Current epoch.

        Returns
        -------
        None
        """
        if self._distributed and hasattr(train_data, "sampler"):
            sampler = train_data.sampler
            if isinstance(sampler, DistributedSampler):
                sampler.set_epoch(epoch)

    def _train_one_epoch(
        self,
        model: torch.nn.Module,
        train_data: TorchDataLoader,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None,
        ema: EMA | None,
        loss_function: Callable,
        device: str | torch.device,
        grad_clip: float | None,
        state: _TrainingState,
        kwargs: dict,
    ) -> tuple[float, dict[str, float]]:
        """
        Train the model for one epoch.

        For every batch: forward and backward pass (``model_backprop``),
        gradient clipping and optimizer/scheduler step, EMA update.

        Parameters
        ----------
        model : torch.nn.Module
            Model to train.

        train_data : TorchDataLoader
            Training data loader.

        optimizer : torch.optim.Optimizer
            Optimizer.

        scheduler : torch.optim.lr_scheduler.LRScheduler or None
            Scheduler, stepped after every optimizer step.

        ema : EMA or None
            EMA of the weights, updated after every step (needed by diffusion
            models with a high decay).

        loss_function : Callable
            Loss function.

        device : str or torch.device
            Training device.

        grad_clip : float or None
            Maximum L2 norm of the gradients, or None to not clip.

        state : _TrainingState
            Training state; ``global_step`` and ``current_lr`` are updated in place.

        kwargs : dict
            Extra keyword arguments of ``model_backprop``.

        Returns
        -------
        float
            Mean training loss of the epoch, averaged over the DDP ranks.

        dict[str, float]
            Mean of every term of the loss (see ``_batch_components``),
            averaged in the same way. Empty for losses without terms.
        """
        num_batches = len(train_data)
        model.train()
        # Accumulated on the device: one GPU sync (.item()) per epoch.
        train_loss_sum = torch.zeros((), device=device)
        term_sums = {}
        for batch_data in train_data:
            batch_loss = self.model_backprop(
                model=model,
                data=batch_data,
                optimizer=optimizer,
                loss_function=loss_function,
                device=device,
                is_this_training=True,
                **kwargs,
            )
            train_loss_sum = self._accumulate_loss(train_loss_sum, batch_loss, device)
            self._accumulate_components(
                term_sums, self._batch_components(loss_function), device
            )
            state.current_lr = self._optimizer_step(
                model, optimizer, scheduler, grad_clip, state.current_lr
            )
            if ema is not None:
                ema.update()
            state.global_step += 1
        train_loss = self._epoch_mean_loss(train_loss_sum, num_batches)
        return train_loss, self._epoch_mean_components(term_sums, num_batches)

    def _validate_one_epoch(
        self,
        model: torch.nn.Module,
        valid_data: TorchDataLoader | None,
        optimizer: torch.optim.Optimizer,
        loss_function: Callable,
        device: str | torch.device,
        kwargs: dict,
    ) -> tuple[float | None, dict[str, float]]:
        """
        Compute the validation loss of the epoch.

        Parameters
        ----------
        model : torch.nn.Module
            Model to evaluate (set to eval mode).

        valid_data : TorchDataLoader or None
            Validation data loader.

        optimizer : torch.optim.Optimizer
            Optimizer (``model_backprop`` resets its gradients).

        loss_function : Callable
            Loss function.

        device : str or torch.device
            Training device.

        kwargs : dict
            Extra keyword arguments of ``model_backprop``.

        Returns
        -------
        float or None
            Mean validation loss, averaged over the DDP ranks, or None without
            validation data.

        dict[str, float]
            Mean of every term of the loss (see ``_batch_components``),
            averaged in the same way. Empty for losses without terms and
            without validation data.
        """
        if valid_data is None:
            return None, {}
        model.eval()
        with torch.no_grad():
            num_batches = len(valid_data)
            val_loss_sum = torch.zeros((), device=device)
            term_sums = {}
            for batch_data in valid_data:
                batch_loss = self.model_backprop(
                    model=model,
                    data=batch_data,
                    optimizer=optimizer,
                    loss_function=loss_function,
                    device=device,
                    is_this_training=False,
                    **kwargs,
                )
                val_loss_sum = self._accumulate_loss(val_loss_sum, batch_loss, device)
                self._accumulate_components(
                    term_sums, self._batch_components(loss_function), device
                )
            val_loss = self._epoch_mean_loss(val_loss_sum, num_batches)
            return val_loss, self._epoch_mean_components(term_sums, num_batches)

    @staticmethod
    def _accumulate_loss(
        loss_sum: torch.Tensor,
        batch_loss: torch.Tensor | float,
        device: str | torch.device,
    ) -> torch.Tensor:
        """
        Add a batch loss to the running sum.

        Parameters
        ----------
        loss_sum : torch.Tensor
            Running sum (scalar tensor on the device).

        batch_loss : torch.Tensor or float
            Loss of the batch. Some trainers return a float (``.item()``).

        device : str or torch.device
            Device of the running sum.

        Returns
        -------
        torch.Tensor
            Updated running sum.
        """
        if not torch.is_tensor(batch_loss):
            batch_loss = torch.as_tensor(batch_loss, device=device)
        return loss_sum + batch_loss.detach()

    @staticmethod
    def _epoch_mean_loss(loss_sum: torch.Tensor, num_batches: int) -> float:
        """
        Average the summed loss over the batches and the DDP ranks.

        Parameters
        ----------
        loss_sum : torch.Tensor
            Sum of the batch losses.

        num_batches : int
            Number of batches.

        Returns
        -------
        float
            Mean loss, identical on every rank.
        """
        loss_local = loss_sum / num_batches
        loss_local = all_reduce_mean(loss_local)
        return loss_local.item()

    def _batch_components(self, loss_function: Callable) -> dict[str, torch.Tensor]:
        """
        Terms of the loss of the batch that ``model_backprop`` just processed.

        Parameters
        ----------
        loss_function : Callable
            Loss function of the run.

        Returns
        -------
        dict[str, torch.Tensor]
            Detached scalar of every term, keyed by its name: the
            ``last_components`` of the loss (set by ``CRPSLoss`` and
            ``CRPSSpectralLoss``), or an empty dict for losses without terms.

        Notes
        -----
        The terms are logged by the tracker as extra columns of ``losses.csv``
        and stored in the checkpoints. Trainers whose loss is built in
        ``model_backprop`` override this method to return their own terms.
        """
        return getattr(loss_function, "last_components", None) or {}

    def _accumulate_components(
        self,
        term_sums: dict[str, torch.Tensor],
        components: dict[str, torch.Tensor],
        device: str | torch.device,
    ) -> None:
        """
        Add the terms of a batch to their running sums.

        Parameters
        ----------
        term_sums : dict[str, torch.Tensor]
            Running sum of every term, updated in place. A term seen for the
            first time starts at zero.

        components : dict[str, torch.Tensor]
            Terms of the batch (see ``_batch_components``).

        device : str or torch.device
            Device of the running sums.

        Returns
        -------
        None
        """
        for term, value in components.items():
            term_sum = term_sums.get(term, torch.zeros((), device=device))
            term_sums[term] = self._accumulate_loss(term_sum, value, device)

    def _epoch_mean_components(
        self, term_sums: dict[str, torch.Tensor], num_batches: int
    ) -> dict[str, float]:
        """
        Average the summed terms of the loss over the batches and the DDP ranks.

        Parameters
        ----------
        term_sums : dict[str, torch.Tensor]
            Sum of every term over the batches of the epoch.

        num_batches : int
            Number of batches.

        Returns
        -------
        dict[str, float]
            Mean of every term (one GPU sync per term and epoch).
        """
        return {
            term: self._epoch_mean_loss(term_sum, num_batches)
            for term, term_sum in term_sums.items()
        }

    @staticmethod
    def _record_loss_components(
        state: _TrainingState,
        epoch: int,
        train_terms: dict[str, float],
        val_terms: dict[str, float],
    ) -> None:
        """
        Append the terms of the loss of one epoch to the training state.

        Parameters
        ----------
        state : _TrainingState
            Training state; ``loss_components`` is updated in place.

        epoch : int
            Current epoch.

        train_terms : dict[str, float]
            Training mean of every term.

        val_terms : dict[str, float]
            Validation mean of every term (empty without validation data).

        Returns
        -------
        None

        Notes
        -----
        A term without values for the earlier epochs (a run resumed from a
        checkpoint that did not store it) is padded with NaN, so the index of
        every list is the epoch.
        """
        for split, terms in (("train", train_terms), ("val", val_terms)):
            history = state.loss_components[split]
            for term, value in terms.items():
                values = history.setdefault(term, [])
                values.extend([float("nan")] * (epoch - len(values)))
                values.append(value)

    def _optimizer_step(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None,
        grad_clip: float | None,
        current_lr: float,
    ) -> float:
        """
        Clip the gradients and step the optimizer and scheduler (AMP-aware).

        Parameters
        ----------
        model : torch.nn.Module
            Model being trained.

        optimizer : torch.optim.Optimizer
            Optimizer.

        scheduler : torch.optim.lr_scheduler.LRScheduler or None
            Scheduler.

        grad_clip : float or None
            Maximum L2 norm of the gradients, or None to not clip.

        current_lr : float
            Current learning rate.

        Returns
        -------
        float
            Learning rate after the scheduler step.

        Notes
        -----
        With a ``GradScaler`` the gradients are unscaled before clipping, so the
        clipping sees their real magnitude.
        """
        if self._scaler is None:
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            return self.update_params(
                optimizer=optimizer, lr=current_lr, scheduler=scheduler
            )

        if grad_clip is not None:
            self._scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        self._scaler.step(optimizer)
        self._scaler.update()
        if scheduler is not None and not _steps_on_metric(scheduler):
            scheduler.step()
            current_lr = scheduler.get_last_lr()[0]
        return current_lr

    def _score_training_metrics(
        self,
        model: torch.nn.Module,
        metric_setup: _MetricsSetup,
        state: _TrainingState,
        epoch: int,
        train_loss: float,
        val_loss: float | None,
        device: str | torch.device,
    ) -> tuple[bool, list[str], dict]:
        """
        Score the training-time metrics of the epoch and check the constraints.

        The epoch row is appended to ``state.metrics_history`` and rank 0
        rewrites ``<model>_metrics.csv``.

        Parameters
        ----------
        model : torch.nn.Module
            Model to score.

        metric_setup : _MetricsSetup
            Training-time metrics of the run.

        state : _TrainingState
            Training state; ``metrics_history`` is updated in place.

        epoch : int
            Current epoch.

        train_loss : float
            Training loss of the epoch.

        val_loss : float or None
            Validation loss of the epoch.

        device : str or torch.device
            Training device.

        Returns
        -------
        bool
            Whether the epoch met every constraint (True without metrics).

        list[str]
            Names of the violated constraints.

        dict
            Metric values by name (empty without metrics).
        """
        if not metric_setup.metrics:
            return True, [], {}
        metric_values = self._compute_training_metrics(
            model, metric_setup.metrics, metric_setup.loaders, device
        )
        constraints_ok, violated = check_constraints(
            metric_values, metric_setup.constraints
        )
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            **metric_values,
            "constraints_ok": constraints_ok,
        }
        state.metrics_history.append(row)
        if self._is_main:
            self._write_metrics_csv(metric_setup.csv_path, state.metrics_history)
        return constraints_ok, violated, metric_values

    def _compute_training_metrics(
        self,
        model: torch.nn.Module,
        metrics: list,
        loaders: dict,
        device: str | torch.device,
    ) -> dict:
        """
        Run one eval pass per split needed by the metrics.

        Parameters
        ----------
        model : torch.nn.Module
            Model to score (set to eval mode).

        metrics : list
            Metric objects.

        loaders : dict
            Data loaders by split.

        device : str or torch.device
            Training device.

        Returns
        -------
        dict
            Merged ``{name: value}`` of every metric.
        """
        for m in metrics:
            m.reset()
        model.eval()
        with torch.no_grad():
            for split, loader in loaders.items():
                users = [m for m in metrics if split in m.splits]
                for batch_data in loader if users else []:
                    prediction, target = self.predict_batch(model, batch_data, device)
                    for m in users:
                        m.update(split, prediction, target)
        values = {}
        for m in metrics:
            values.update(m.compute())
        return values

    @staticmethod
    def _write_metrics_csv(path: str, history: list[dict]) -> None:
        """
        Rewrite ``<model>_metrics.csv`` (one row per epoch) from the full history.

        Parameters
        ----------
        path : str
            Path of the CSV file.

        history : list[dict]
            One row per epoch.

        Returns
        -------
        None
        """
        columns = list(dict.fromkeys(k for row in history for k in row))
        with open(os.path.expanduser(path), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(history)

    @staticmethod
    def _format_epoch_line(
        timestamp: str,
        epoch: int,
        epoch_time: float,
        state: _TrainingState,
        train_loss: float,
        val_loss: float | None,
        metric_setup: _MetricsSetup,
        metric_values: dict,
        violated: list[str],
    ) -> str:
        """
        Build the per-epoch summary line.

        Parameters
        ----------
        timestamp : str
            Wall-clock time of the end of the epoch (``[HH:MM:SS]``).

        epoch : int
            Current epoch.

        epoch_time : float
            Duration of the epoch, in seconds.

        state : _TrainingState
            Training state (step and learning rate).

        train_loss : float
            Training loss of the epoch.

        val_loss : float or None
            Validation loss of the epoch.

        metric_setup : _MetricsSetup
            Training-time metrics of the run.

        metric_values : dict
            Metric values of the epoch.

        violated : list[str]
            Names of the violated constraints.

        Returns
        -------
        str
            The summary line; the checkpoint notes are appended later.
        """
        log_msg = (
            f"{timestamp} Epoch {epoch:04d} | Step {state.global_step:10d} "
            f"| Time: {epoch_time:5.2f}s | LR: {state.current_lr:.2e} "
            f"| Train Loss: {train_loss:.5f}"
        )
        if val_loss is not None:
            log_msg += f" | Val Loss: {val_loss:.5f}"
        if metric_setup.metrics:
            log_msg += f" | {summarize(metric_setup.metrics, metric_values)}"
            if violated:
                log_msg += f" (over: {', '.join(violated)})"
        return log_msg

    def _check_early_stopping(
        self,
        state: _TrainingState,
        epoch: int,
        val_loss: float | None,
        constraints_ok: bool,
        patience: int | None,
        metric_setup: _MetricsSetup,
        metric_values: dict,
        metadata: dict | None,
        timestamp: str,
    ) -> tuple[bool, bool]:
        """
        Update the best epoch and the early-stopping counter.

        With validation data the best epoch is always tracked, so the best
        checkpoint is written with or without early stopping; ``patience`` only
        decides whether the training stops. Without validation data nothing is
        done.

        Parameters
        ----------
        state : _TrainingState
            Training state; ``best_val_loss`` and ``early_stopping_counter`` are
            updated in place.

        epoch : int
            Current epoch.

        val_loss : float or None
            Validation loss of the epoch, or None without validation data.

        constraints_ok : bool
            Whether the epoch met the metric constraints. A violating epoch
            cannot become the best one.

        patience : int or None
            ``patience_early_stopping``, or None to never stop early. The best
            epoch is tracked in both cases.

        metric_setup : _MetricsSetup
            Training-time metrics of the run.

        metric_values : dict
            Metric values of the epoch.

        metadata : dict or None
            Checkpoint metadata. With metrics, the selection of the best epoch
            is stored under ``"selection"`` (modified in place).

        timestamp : str
            Wall-clock time used in the log message.

        Returns
        -------
        bool
            Whether this epoch is the new best one (its checkpoint is saved).

        bool
            Whether the training has to stop (always False without ``patience``).
        """
        if val_loss is None:
            return False, False

        if val_loss < state.best_val_loss and constraints_ok:
            state.best_val_loss = val_loss
            state.early_stopping_counter = 0
            if metric_setup.metrics and metadata is not None:
                metadata["selection"] = {
                    "constraints": metric_setup.constraints,
                    "epoch_best": epoch,
                    "val_loss": val_loss,
                    "values_at_best": metric_values,
                }
            return True, False

        state.early_stopping_counter += 1
        if patience is None or state.early_stopping_counter < patience:
            return False, False
        if self._is_main:
            logger.info(
                "[%s] Early stopping triggered at epoch %04d (%d epochs without "
                "improvement).",
                timestamp,
                epoch,
                state.early_stopping_counter,
            )
        return False, True

    def _constraints_exhausted(
        self,
        state: _TrainingState,
        metric_setup: _MetricsSetup,
        constraints_ok: bool,
        violated: list[str],
        log_msg: str,
        timestamp: str,
    ) -> bool:
        """
        Check whether the metric constraints stayed violated for too long.

        Parameters
        ----------
        state : _TrainingState
            Training state; ``violation_counter`` is updated in place.

        metric_setup : _MetricsSetup
            Training-time metrics of the run.

        constraints_ok : bool
            Whether the epoch met the constraints.

        violated : list[str]
            Names of the violated constraints.

        log_msg : str
            Summary line of the epoch, logged before stopping.

        timestamp : str
            Wall-clock time used in the log message.

        Returns
        -------
        bool
            True when ``constraint_patience`` consecutive epochs violated the
            constraints and the training has to stop.
        """
        if not metric_setup.metrics or metric_setup.constraint_patience is None:
            return False
        state.violation_counter = 0 if constraints_ok else state.violation_counter + 1
        if state.violation_counter < metric_setup.constraint_patience:
            return False
        if self._is_main:
            logger.info("%s", log_msg)
            logger.info(
                "[%s] Constraint(s) %s violated for %d consecutive epochs: stopping.",
                timestamp,
                ", ".join(violated),
                state.violation_counter,
            )
        return True

    def _checkpoint_kwargs(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None,
        state: _TrainingState,
        epoch: int,
        valid_data: TorchDataLoader | None,
        metadata: dict | None,
        metric_setup: _MetricsSetup,
    ) -> dict:
        """
        Collect the keyword arguments of ``save_model`` for this epoch.

        Parameters
        ----------
        model : torch.nn.Module
            Model (possibly wrapped). The unwrapped module is saved, so the keys
            of the state dict carry no ``module.`` prefix.

        optimizer : torch.optim.Optimizer
            Optimizer.

        scheduler : torch.optim.lr_scheduler.LRScheduler or None
            Scheduler.

        state : _TrainingState
            Training state.

        epoch : int
            Current epoch.

        valid_data : TorchDataLoader or None
            Validation data loader.

        metadata : dict or None
            Checkpoint metadata.

        metric_setup : _MetricsSetup
            Training-time metrics of the run.

        Returns
        -------
        dict
            Keyword arguments of ``save_model`` (everything but ``path``). The
            ``extra`` entries are ``best_val_loss`` (with validation data: the
            best validation loss so far, this epoch included),
            ``metrics_history`` (with training-time metrics) and
            ``loss_components`` (for losses made of several terms). The
            ``resume_state`` is added by ``_save_checkpoints``.
        """
        extra = {}
        if valid_data is not None:
            extra["best_val_loss"] = state.best_val_loss
        if metric_setup.metrics:
            extra["metrics_history"] = state.metrics_history
        if state.loss_components["train"]:
            extra["loss_components"] = state.loss_components
        return {
            "epoch": epoch,
            "global_step": state.global_step,
            "train_losses": state.train_losses,
            "valid_losses": state.valid_losses if valid_data else None,
            "model": unwrap_model(model),
            "optimizer": optimizer,
            "scheduler": scheduler if scheduler else None,
            "metadata": metadata,
            "extra": extra or None,
        }

    def _save_checkpoints(
        self,
        kwargs_save: dict,
        ema: EMA | None,
        loss_function: Callable,
        saving_params: dict,
        valid_data: TorchDataLoader | None,
        state: _TrainingState,
        epoch: int,
        is_best: bool,
    ) -> str:
        """
        Write the best and periodic (epoch and step) checkpoints of the epoch.

        Parameters
        ----------
        kwargs_save : dict
            Keyword arguments of ``save_model``. It is not modified: the
            ``resume_state`` is added to a copy of its ``extra``.

        ema : EMA or None
            EMA of the weights. Its weights are applied before saving and the
            training weights are restored afterwards.

        loss_function : Callable
            Loss function, whose state goes into the ``resume_state``.

        saving_params : dict
            The ``saving_params`` block (``save_every_n_epochs``,
            ``save_every_n_steps``).

        valid_data : TorchDataLoader or None
            Validation data loader.

        state : _TrainingState
            Training state; ``epoch_ref`` and ``step_ref`` are updated in place.

        epoch : int
            Current epoch.

        is_best : bool
            Whether this epoch is the new best one.

        Returns
        -------
        str
            Notes appended to the epoch summary line.

        Notes
        -----
        Only rank 0 writes files and applies the EMA weights. Without validation
        data at least one of ``save_every_n_epochs`` and ``save_every_n_steps``
        is required.

        ``epoch_ref`` and ``step_ref`` are updated before the files are
        written, so the ``resume_state`` of every checkpoint of the epoch holds
        the values of the start of the next epoch.
        """
        save_every_n_epochs = saving_params.get("save_every_n_epochs", None)
        save_every_n_steps = saving_params.get("save_every_n_steps", None)
        if (
            valid_data is None
            and save_every_n_epochs is None
            and save_every_n_steps is None
        ):
            raise ValueError(
                "If no validation data is provided, please specify "
                "'save_every_n_epochs' and/or 'save_every_n_steps' in 'saving_params' "
                "to determine when to save the model."
            )

        save_epoch = (
            save_every_n_epochs is not None
            and epoch - state.epoch_ref >= save_every_n_epochs
        )
        save_step = (
            save_every_n_steps is not None
            and state.global_step - state.step_ref >= save_every_n_steps
        )
        if save_epoch:
            state.epoch_ref = epoch
        if save_step:
            state.step_ref = state.global_step
        if not self._is_main or not (is_best or save_epoch or save_step):
            return ""

        # Collected before the EMA weights are applied, to keep the raw weights.
        resume_state = self._collect_resume_state(
            kwargs_save["model"], ema, loss_function, state
        )
        kwargs_save = {
            **kwargs_save,
            "extra": {**(kwargs_save["extra"] or {}), "resume_state": resume_state},
        }
        if ema is not None:
            ema.apply_shadow()

        log_suffix = ""
        if is_best:
            self._write_checkpoint(f"{self.model_path[:-3]}_best.pt", kwargs_save)
            log_suffix += " | model saved (best)"
        if save_epoch:
            self._write_checkpoint(
                f"{self.model_path[:-3]}_epoch{epoch}.pt", kwargs_save
            )
            log_suffix += " | model saved (epoch)"
        if save_step:
            self._write_checkpoint(
                f"{self.model_path[:-3]}_step{state.global_step}.pt", kwargs_save
            )
            log_suffix += " | model saved (step)"

        if ema is not None:
            ema.restore()
        return log_suffix

    def _collect_resume_state(
        self,
        model: torch.nn.Module,
        ema: EMA | None,
        loss_function: Callable,
        state: _TrainingState,
    ) -> dict:
        """
        Collect what a resumed run needs, beyond the other checkpoint keys, to continue.

        Called at the end of an epoch, after the checkpoint references are
        updated and before the EMA weights are applied.

        Parameters
        ----------
        model : torch.nn.Module
            Unwrapped model, holding the raw training weights.

        ema : EMA or None
            EMA of the weights, or None without EMA.

        loss_function : Callable
            Loss function.

        state : _TrainingState
            Training state.

        Returns
        -------
        dict
            The ``resume_state`` entry of the checkpoint:

            - ``model_state_dict``: copy of the raw training weights, on the
              CPU. Only with EMA, since the top-level ``model_state_dict``
              then holds the EMA weights.
            - ``scaler_state_dict``: state of the ``GradScaler``, or None.
            - ``loss_state_dict``: state of the loss when it is an
              ``nn.Module``, or None.
            - ``counters``: ``early_stopping_counter``, ``violation_counter``,
              ``epoch_ref``, ``step_ref`` and ``current_lr`` for the next epoch.
            - ``rng``: states of the random number generators (see
              ``_collect_rng_state``).

        Notes
        -----
        The raw weights are copied because ``EMA.apply_shadow`` overwrites the
        parameters in place before the checkpoint is written.
        """
        resume_state = {}
        if ema is not None:
            resume_state["model_state_dict"] = {
                name: tensor.detach().to("cpu", copy=True)
                for name, tensor in model.state_dict().items()
            }
        resume_state["scaler_state_dict"] = (
            self._scaler.state_dict() if self._scaler is not None else None
        )
        resume_state["loss_state_dict"] = (
            loss_function.state_dict()
            if isinstance(loss_function, torch.nn.Module)
            else None
        )
        resume_state["counters"] = {name: getattr(state, name) for name in _RESUME_COUNTERS}
        resume_state["rng"] = _collect_rng_state()
        return resume_state

    def _write_checkpoint(self, path: str, kwargs_save: dict) -> None:
        """
        Save a checkpoint on rank 0.

        Parameters
        ----------
        path : str
            Path of the checkpoint (``~`` is expanded).

        kwargs_save : dict
            Keyword arguments of ``save_model``.

        Returns
        -------
        None
        """
        if self._is_main:
            save_model(path=os.path.expanduser(path), **kwargs_save)

    # Monitoring helpers

    def _monitor_predict(self, model: torch.nn.Module, kwargs_save: dict) -> xr.Dataset:
        """
        Predict the validation period for the tracker diagnostics.

        Parameters
        ----------
        model : torch.nn.Module
            Model to predict with (set to eval mode).

        kwargs_save : dict
            Keyword arguments of ``save_model``, used to write the placeholder
            checkpoint that carries the metadata.

        Returns
        -------
        xr.Dataset
            Prediction over the validation period. The ground truth is
            ``self.tgt_monitor``.

        Notes
        -----
        The downscaler is built on the first call, from a placeholder checkpoint
        (``modelPlaceholder_monitor.pt``), and reused on later epochs. It is
        built with the random states saved and restored around it, so the
        prediction of a stochastic model does not depend on whether the
        downscaler was built in this call (e.g. the first diagnostic epoch
        after a resume).
        """
        if self._monitor_runner is None:
            path_placeholder = f"{self.model_dir}/modelPlaceholder_monitor.pt"
            save_model(path=os.path.expanduser(path_placeholder), **kwargs_save)
            with _preserved_rng_state():
                self._monitor_runner = self.d4d_func(
                    id_dir=self.id_dir,
                    input_data=self.input_data,
                    forcing_data=self.forcing_data,
                    model_file="modelPlaceholder_monitor.pt",
                )
        model.eval()
        return self._monitor_runner.downscale(
            model=unwrap_model(model), return_pred=True, verbose=False
        )

    def _to_model_space(self, ds: xr.Dataset) -> xr.Dataset:
        """
        Transform a predictand dataset in physical units to the normalized space of the model.

        Reproduces the training transform: the per-variable operator
        (``operator_y``, e.g. ``sqrt`` for pr/hurs) followed by the affine
        normalizer ``self.norm_y``. Used by tracker metrics with
        ``space: model``, so errors are dimensionless and comparable across
        variables.

        Parameters
        ----------
        ds : xr.Dataset
            Predictand fields in physical units.

        Returns
        -------
        xr.Dataset
            The fields in model space, with the coordinates of ``ds``. ``ds``
            itself when no predictand normalizer is configured.
        """
        if self.norm_y is None:
            return ds
        vars_y = self.metadata_dict["vars_y"]
        # Stack the variables into (T, C, G) in channel order
        arr = np.stack(
            [np.asarray(ds[v].values, dtype=np.float32) for v in vars_y], axis=1
        )
        # The operator precedes the affine, as in pydataset.preprocess.
        op_info = self.metadata_dict.get("operator_y", None)
        if op_info is not None:
            for c, v in enumerate(vars_y):
                op_name = op_info["operator_func_per_variable"].get(v)
                if op_name is not None:
                    op_fn = get_func_from_string(op_info["module"], op_name)
                    arr[:, c] = op_fn(arr[:, c])
        device = next(self.norm_y.buffers()).device
        t = torch.from_numpy(arr).to(device)
        t = self.norm_y.transform(t, in_place=False, channel_dim=1)
        arr = t.detach().cpu().numpy()
        out = ds.copy()
        for c, v in enumerate(vars_y):
            out[v] = (ds[v].dims, arr[:, c])
        return out
