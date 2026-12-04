# SPDX-License-Identifier: MIT

"""
Training monitors: the interface between the trainer and the training tracker.

The trainer calls the hooks of a single monitor object and never checks which
backend is active. Two monitors exist: ``Monitor``, which does nothing (used on
non-main ranks and when no tracker is configured), and ``TrackerMonitor``, which
writes CSV files and figures under ``<id_dir>/outputs/tracker/`` through
``deep4downscaling.utils.tracker``.

Monitors only record results. They never touch the model: the trainer owns the
prediction and passes a callback, so the validation prediction only runs on the
epochs in which it is recorded.

Author: Jorge Baño-Medina
"""

import os
from collections.abc import Callable

import xarray as xr

from deep4downscaling.utils.paths import tracker_dir
from deep4downscaling.utils.tracker import (
    tracker_epoch_logs,
    tracker_remove_epoch_dirs,
    tracker_truncate_metrics,
    tracker_write_losses,
)


class Monitor:
    """
    Monitor that records nothing. Every hook is a safe no-op.

    Notes
    -----
    ``needs_predictions`` tells the trainer whether it has to prepare the
    validation-period prediction used by the diagnostics. ``needs_model_space``
    is True when a configured metric is computed on the normalized fields of the
    model, so the trainer transforms the fields before passing them.
    """

    backend = "none"
    needs_predictions = False
    needs_model_space = False

    def on_training_start(self, epoch_init: int) -> None:
        """
        Prepare the records for a training run that starts at ``epoch_init``.

        Called once by the trainer, after a possible resume and before the
        first epoch.

        Parameters
        ----------
        epoch_init : int
            First epoch that will be trained: 0 for a run from scratch, the
            epoch after the checkpoint epoch for a resumed run.

        Returns
        -------
        None
        """

    def log_losses(self, epoch: int, train_losses: list[float],
                   valid_losses: list[float] | None,
                   loss_components: dict[str, dict[str, list[float]]] | None = None,
                   ) -> None:
        """
        Record the training and validation losses up to the current epoch.

        Parameters
        ----------
        epoch : int
            Current epoch.

        train_losses : list[float]
            Training loss of every epoch so far.

        valid_losses : list[float] or None
            Validation loss of every epoch so far, or None without validation data.

        loss_components : dict[str, dict[str, list[float]]], optional
            Terms of the loss of every epoch so far, for losses made of several
            terms: ``{"train": {term: values}, "val": {term: values}}``. By
            default None.

        Returns
        -------
        None
        """

    def maybe_log_diagnostics(self, epoch: int, vars: list[str], tgt: xr.Dataset,
                              predict: Callable[[], xr.Dataset],
                              to_model_space: Callable[[xr.Dataset], xr.Dataset] | None = None,
                              ) -> None:
        """
        Compute and record the validation diagnostics if this epoch is due.

        Parameters
        ----------
        epoch : int
            Current epoch.

        vars : list[str]
            Names of the predictand variables.

        tgt : xr.Dataset
            Ground truth over the validation period.

        predict : Callable[[], xr.Dataset]
            Callback returning the prediction over the validation period. It is
            only called when the diagnostics are recorded.

        to_model_space : Callable[[xr.Dataset], xr.Dataset], optional
            Function mapping a dataset in physical units to the normalized space
            of the model. Only used by metrics declared with ``space: model``.
            By default None.

        Returns
        -------
        None
        """


class TrackerMonitor(Monitor):
    """
    Monitor that writes CSV files and figures to ``<id_dir>/outputs/tracker/``.

    Parameters
    ----------
    cfg : dict
        The ``tracker`` block of the training recipe. Keys: ``metrics``, ``maps``
        and ``compute_diagnostics_every_n_epochs``, all optional.

    id_dir : str
        Run directory (``output_dir/run_ID``).
    """

    backend = "tracker"

    def __init__(self, cfg: dict, id_dir: str) -> None:
        self.tracker_dir = tracker_dir(id_dir)
        os.makedirs(self.tracker_dir, exist_ok=True)
        self.metrics = cfg.get("metrics", None)
        self.maps = cfg.get("maps", None)
        self.compute_every = cfg.get("compute_diagnostics_every_n_epochs", None)
        self.needs_predictions = self.metrics is not None or self.maps is not None
        self.needs_model_space = _any_model_space(self.metrics)
        self._diag_ref = 0
        # Kept so the diagnostics snapshot can redraw the loss curve.
        self._train_losses = []
        self._valid_losses = None
        self._loss_components = None

    def on_training_start(self, epoch_init: int) -> None:
        """
        Drop the records of the epochs trained again and align the diagnostics cadence.

        The ``metric_<name>_<var>.csv`` files are append-only. Their rows with
        ``epoch >= epoch_init`` belong to epochs that this run trains again (a
        resumed run) or to a previous run in the same run directory (a run from
        scratch), so they are removed before the first epoch. For the same
        reason the ``epoch_XXXX`` snapshot folders with ``XXXX >= epoch_init``
        are removed.

        Parameters
        ----------
        epoch_init : int
            First epoch that will be trained: 0 for a run from scratch, the
            epoch after the checkpoint epoch for a resumed run.

        Returns
        -------
        None

        Notes
        -----
        With ``epoch_init == 0`` every existing metric file keeps only its
        header, and the next diagnostic epoch appends to it as to a new file.
        Files without rows to remove are not rewritten, so the tracker folder
        of a new run is left untouched.

        Without interruptions the diagnostics run on the multiples of
        ``compute_diagnostics_every_n_epochs`` (epoch 0 excluded). After a
        resume the reference epoch is set to the last such multiple that is
        not after the checkpoint epoch, so the resumed run computes the
        diagnostics on the same epochs as an uninterrupted run. For a run from
        scratch it stays 0. The ``losses.csv`` file is not modified here.
        """
        tracker_truncate_metrics(self.tracker_dir, epoch_init)
        tracker_remove_epoch_dirs(self.tracker_dir, epoch_init)
        self._diag_ref = 0
        if self.compute_every and epoch_init > 0:
            last_epoch = epoch_init - 1
            self._diag_ref = (last_epoch // self.compute_every) * self.compute_every

    def log_losses(self, epoch: int, train_losses: list[float],
                   valid_losses: list[float] | None,
                   loss_components: dict[str, dict[str, list[float]]] | None = None,
                   ) -> None:
        """
        Write the loss history to ``losses.csv``.

        Parameters
        ----------
        epoch : int
            Current epoch.

        train_losses : list[float]
            Training loss of every epoch so far.

        valid_losses : list[float] or None
            Validation loss of every epoch so far, or None without validation data.

        loss_components : dict[str, dict[str, list[float]]], optional
            Terms of the loss of every epoch so far, written as extra columns
            (see ``tracker_write_losses``). By default None.

        Returns
        -------
        None
        """
        self._train_losses = train_losses
        self._valid_losses = valid_losses
        self._loss_components = loss_components
        tracker_write_losses(
            train_losses, valid_losses, self.tracker_dir, loss_components
        )

    def maybe_log_diagnostics(self, epoch: int, vars: list[str], tgt: xr.Dataset,
                              predict: Callable[[], xr.Dataset],
                              to_model_space: Callable[[xr.Dataset], xr.Dataset] | None = None,
                              ) -> None:
        """
        Write the metric and map diagnostics if this epoch is due.

        Parameters
        ----------
        epoch : int
            Current epoch.

        vars : list[str]
            Names of the predictand variables.

        tgt : xr.Dataset
            Ground truth over the validation period.

        predict : Callable[[], xr.Dataset]
            Callback returning the prediction over the validation period.

        to_model_space : Callable[[xr.Dataset], xr.Dataset], optional
            Function mapping a dataset in physical units to the normalized space
            of the model. By default None.

        Returns
        -------
        None
        """
        if not self.needs_predictions:
            return
        if not self._is_due(epoch):
            return
        self._diag_ref = epoch
        prd = predict()

        tgt_model = prd_model = None
        if self.needs_model_space and to_model_space is not None:
            tgt_model = to_model_space(tgt)
            prd_model = to_model_space(prd)

        tracker_epoch_logs(
            tgt=tgt,
            prd=prd,
            vars=vars,
            tracker_dir=self.tracker_dir,
            epoch=epoch,
            train_losses=self._train_losses,
            valid_losses=self._valid_losses,
            metrics_info=self.metrics,
            maps_info=self.maps,
            tgt_model=tgt_model,
            prd_model=prd_model,
            loss_components=self._loss_components,
        )

    def _is_due(self, epoch: int) -> bool:
        """
        Check whether enough epochs have passed since the last diagnostics.

        Parameters
        ----------
        epoch : int
            Current epoch.

        Returns
        -------
        bool
            True if ``compute_diagnostics_every_n_epochs`` is set and at least
            that many epochs have passed since the last diagnostics.
        """
        if self.compute_every is None:
            return False
        return (epoch - self._diag_ref) >= self.compute_every


def build_monitor(tracker_cfg: dict | None, *, id_dir: str, is_main: bool) -> Monitor:
    """
    Build the monitor of this process.

    Parameters
    ----------
    tracker_cfg : dict or None
        The ``tracker`` block of the training recipe, or None to record nothing.

    id_dir : str
        Run directory (``output_dir/run_ID``).

    is_main : bool
        Whether this is the main process (rank 0). Other ranks record nothing.

    Returns
    -------
    Monitor
        A ``TrackerMonitor`` on the main process when a tracker is configured,
        otherwise the no-op ``Monitor``.
    """
    if not is_main or tracker_cfg is None:
        return Monitor()
    return TrackerMonitor(tracker_cfg, id_dir)


def _any_model_space(metrics: dict | None) -> bool:
    """
    Check whether any configured metric is computed in the model space.

    Parameters
    ----------
    metrics : dict or None
        The ``metrics`` block of the tracker configuration (``default`` and
        per-variable lists of entries).

    Returns
    -------
    bool
        True if any entry is a dict with ``space: model``.
    """
    if not metrics:
        return False
    for entries in metrics.values():
        for entry in entries:
            if isinstance(entry, dict) and entry.get("space") == "model":
                return True
    return False
