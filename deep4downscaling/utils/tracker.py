# SPDX-License-Identifier: MIT

"""
d4d-tracker: in-house, dependency-free training monitor.

d4d-tracker writes monitoring artifacts (figures and CSV) straight to
``<output_dir>/<run_ID>/outputs/tracker/`` on the local filesystem. Metrics
follow the ``default`` + per-variable configuration convention and are resolved
by name from ``deep4downscaling.utils.diagnostics`` with ``get_func_from_string``.

Output layout
-------------
Persistent CSV state lives at the ``tracker/`` root (appended over training;
at the start of a run, ``tracker_truncate_metrics`` removes the metric rows and
``tracker_remove_epoch_dirs`` the snapshot folders of the epochs that will be
trained again, so a resumed or rerun training does not duplicate them or leave
stale ones); every diagnostic epoch gets a self-contained snapshot folder
holding *all* of that epoch's figures (no extra nesting, the filename carries
the detail)::

    tracker/
        losses.csv                       # one row per epoch (data, continuous)
        metric_<name>_<var>.csv          # min/mean/max history per metric
        epoch_0000/
            loss_curve.png
            loss_components.png          # only for losses made of several terms
            evolution_<name>_<var>.png   # per-gridpoint min/mean/max so far
            group_<name>.png             # cross-variable panel (group: true)
            map_<date>.png               # ground truth vs prediction, all vars
        epoch_0010/
            ...

Only three scalars per epoch per metric are persisted (min/mean/max), never
the gridpoint fields, so the on-disk footprint stays bounded; each logged
epoch is drawn as a vertical min->max line with a marker at the spatial mean.

Authors: Jorge Baño-Medina, Jesús Casado
"""

import csv
import logging
import os
import re
import shutil

import matplotlib
import numpy as np
import xarray as xr

# Headless-safe backend: training typically runs on HPC nodes with no display.
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from deep4downscaling.utils.general import get_func_from_string

logger = logging.getLogger(__name__)

DIAGNOSTIC_MODULE = "deep4downscaling.utils.diagnostics"

# Diagnostics that rely on physical-unit (mm) thresholds and are therefore
# meaningless in the model's normalized [-1,1] space.
_THRESHOLD_INDICES = {"R01", "R20", "Rx1day", "SDII", "P98Wet"}

# Name of the per-epoch snapshot folders written by ``_epoch_dir``.
_EPOCH_DIR_NAME = re.compile(r"epoch_([0-9]{4})")


def tracker_write_losses(
    train_losses: list[float],
    valid_losses: list[float] | None,
    tracker_dir: str,
    loss_components: dict[str, dict[str, list[float]]] | None = None,
) -> None:
    """
    Persist the per-epoch train/validation losses to ``tracker/losses.csv``.

    The file is fully rewritten, one row per epoch. This is cheap, so it is
    refreshed every epoch; the matching figure is only rendered on diagnostic
    epochs (see ``tracker_epoch_logs``).

    Losses made of several terms (e.g. the accuracy and spread terms of the
    CRPS) add one ``train_<term>`` and one ``val_<term>`` column per term after
    the three standard columns. Without terms the file has the three standard
    columns only.

    Parameters
    ----------
    train_losses : list[float]
        Training loss of every epoch so far, indexed by epoch. Epochs whose
        loss is not available (NaN, e.g. the early epochs of a run resumed from
        an old checkpoint that kept only the last 100 losses) are written as
        ``nan``.

    valid_losses : list[float] or None
        Validation loss of every epoch so far. If None or empty, the
        ``val_loss`` column is left empty.

    tracker_dir : str
        Root folder of the tracker. Created if it does not exist.

    loss_components : dict[str, dict[str, list[float]]], optional
        Terms of the loss: ``{"train": {term: values}, "val": {term: values}}``
        with one value per epoch, indexed by epoch. By default None (no terms).
    """
    os.makedirs(tracker_dir, exist_ok=True)
    have_val = valid_losses is not None and len(valid_losses) > 0
    component_columns = _loss_component_columns(loss_components)
    with open(os.path.join(tracker_dir, "losses.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", *component_columns])
        for epoch, tr in enumerate(train_losses):
            val = valid_losses[epoch] if have_val and epoch < len(valid_losses) else ""
            terms = [
                values[epoch] if epoch < len(values) else ""
                for values in component_columns.values()
            ]
            writer.writerow([epoch, tr, val, *terms])


def _loss_component_columns(
    loss_components: dict[str, dict[str, list[float]]] | None,
) -> dict[str, list[float]]:
    """
    Lay out the terms of the loss as columns of ``losses.csv``.

    Parameters
    ----------
    loss_components : dict[str, dict[str, list[float]]] or None
        Terms of the loss, see ``tracker_write_losses``.

    Returns
    -------
    dict[str, list[float]]
        Values per epoch keyed by column name: for every term,
        ``train_<term>`` and then ``val_<term>`` (the latter only when the
        term has validation values). Empty without terms.
    """
    if not loss_components:
        return {}
    train_terms = loss_components.get("train") or {}
    valid_terms = loss_components.get("val") or {}
    columns = {}
    for term, values in train_terms.items():
        columns[f"train_{term}"] = values
        if valid_terms.get(term):
            columns[f"val_{term}"] = valid_terms[term]
    return columns


def tracker_truncate_metrics(tracker_dir: str, epoch_init: int) -> None:
    """
    Remove the rows with ``epoch >= epoch_init`` from every ``metric_*.csv`` file.

    Called at the start of a training run, so the epochs trained again after a
    resume, or the rows of a previous run in the same run directory, are not
    appended a second time.

    Parameters
    ----------
    tracker_dir : str
        Root folder of the tracker. Nothing is done if it does not exist.

    epoch_init : int
        First epoch of the training run. With 0 every file keeps only its
        header.

    Notes
    -----
    Each file is read with the ``csv`` module and written again (to a temporary
    file that then replaces it) only when at least one row is removed. Rows
    that are empty or whose ``epoch`` is not an integer (e.g. a line cut by an
    interrupted run) are removed too. Empty files are left untouched.
    """
    if not os.path.isdir(tracker_dir):
        return
    for file_name in sorted(os.listdir(tracker_dir)):
        if not (file_name.startswith("metric_") and file_name.endswith(".csv")):
            continue
        csv_path = os.path.join(tracker_dir, file_name)
        if not os.path.isfile(csv_path):
            continue
        with open(csv_path, "r", newline="") as f:
            rows = list(csv.reader(f))
        if not rows:
            continue
        header, body = rows[0], rows[1:]
        kept = []
        for row in body:
            row_epoch = _metric_row_epoch(row)
            if row_epoch is not None and row_epoch < epoch_init:
                kept.append(row)
        if len(kept) == len(body):
            continue
        tmp_path = f"{csv_path}.tmp"
        with open(tmp_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(kept)
        os.replace(tmp_path, csv_path)
        logger.info(
            "Tracker: removed %d row(s) with epoch >= %d from %s",
            len(body) - len(kept),
            epoch_init,
            file_name,
        )


def tracker_remove_epoch_dirs(tracker_dir: str, epoch_init: int) -> None:
    """
    Remove the snapshot folders ``epoch_XXXX`` with ``epoch >= epoch_init``.

    Called at the start of a training run, next to ``tracker_truncate_metrics``,
    so the snapshots of the epochs trained again after a resume, or of a
    previous run in the same run directory, do not remain mixed with the new
    ones.

    Parameters
    ----------
    tracker_dir : str
        Root folder of the tracker. Nothing is done if it does not exist.

    epoch_init : int
        First epoch of the training run. With 0 every snapshot folder is
        removed.

    Notes
    -----
    Only folders directly inside ``tracker_dir`` whose name is exactly
    ``epoch_`` followed by four digits are removed. Other files and folders,
    and symbolic links, are left untouched.
    """
    if not os.path.isdir(tracker_dir):
        return
    removed = []
    for name in sorted(os.listdir(tracker_dir)):
        match = _EPOCH_DIR_NAME.fullmatch(name)
        if match is None or int(match.group(1)) < epoch_init:
            continue
        path = os.path.join(tracker_dir, name)
        if os.path.islink(path) or not os.path.isdir(path):
            continue
        shutil.rmtree(path)
        removed.append(name)
    if removed:
        logger.info(
            "Tracker: removed %d epoch folder(s) with epoch >= %d",
            len(removed),
            epoch_init,
        )


def tracker_epoch_logs(
    tgt: xr.Dataset,
    prd: xr.Dataset,
    vars: list[str],
    tracker_dir: str,
    epoch: int,
    train_losses: list[float],
    valid_losses: list[float] | None = None,
    metrics_info: dict | None = None,
    maps_info: dict | None = None,
    tgt_model: xr.Dataset | None = None,
    prd_model: xr.Dataset | None = None,
    loss_components: dict[str, dict[str, list[float]]] | None = None,
) -> None:
    """
    Render a full per-epoch snapshot into ``tracker/epoch_XXXX/``.

    The snapshot holds the loss curve (and the curves of the loss terms, for
    losses that have them), the per-gridpoint metric-evolution
    figures and the random-date ground-truth vs. prediction maps. Persistent
    metric CSVs are appended at the tracker root. Called on diagnostic epochs
    only.

    Parameters
    ----------
    tgt : xr.Dataset
        Target fields in physical units.

    prd : xr.Dataset
        Predicted fields in physical units.

    vars : list[str]
        Variables to log.

    tracker_dir : str
        Root folder of the tracker.

    epoch : int
        Current epoch.

    train_losses : list[float]
        Training loss of every epoch so far.

    valid_losses : list[float], optional
        Validation loss of every epoch so far. If not provided, only the
        training curve is drawn.

    metrics_info : dict, optional
        Metric configuration (``default`` + per-variable entries, see
        ``_parse_metric_entry``). If not provided, no metric is logged.

    maps_info : dict, optional
        Map configuration (``num_dates``, ``seed``, ``diff``, ``cmap``; a
        ``set_extent`` key is accepted and ignored). If not provided, no map
        is drawn.

    tgt_model : xr.Dataset, optional
        Target fields in the model's normalized [-1,1] space, used by metrics
        declared with ``space: model``.

    prd_model : xr.Dataset, optional
        Predicted fields in the model's normalized space. Maps always use the
        physical fields.

    loss_components : dict[str, dict[str, list[float]]], optional
        Terms of the loss (see ``tracker_write_losses``), drawn into
        ``loss_components.png``. By default None (no figure).
    """
    fig_dir = _epoch_dir(tracker_dir, epoch)
    _plot_losses(train_losses, valid_losses, fig_dir)
    if loss_components and loss_components.get("train"):
        _plot_loss_components(loss_components, fig_dir)
    if metrics_info is not None:
        _metric_logs(
            tgt,
            prd,
            tgt_model,
            prd_model,
            vars,
            metrics_info,
            tracker_dir,
            fig_dir,
            epoch,
        )
    if maps_info is not None:
        _map_logs(tgt, prd, vars, maps_info, fig_dir, epoch)


def _metric_row_epoch(row: list[str]) -> int | None:
    """
    Read the epoch of one row of a metric CSV.

    Parameters
    ----------
    row : list[str]
        Row as returned by ``csv.reader``; the epoch is the first field.

    Returns
    -------
    int or None
        The epoch, or None when the row is empty or its first field is not an
        integer.
    """
    if not row:
        return None
    try:
        return int(row[0])
    except ValueError:
        return None


def _epoch_dir(tracker_dir: str, epoch: int) -> str:
    """
    Create the per-epoch snapshot folder ``tracker/epoch_XXXX``.

    Parameters
    ----------
    tracker_dir : str
        Root folder of the tracker.

    epoch : int
        Current epoch.

    Returns
    -------
    str
        Path of the snapshot folder.
    """
    path = os.path.join(tracker_dir, f"epoch_{epoch:04d}")
    os.makedirs(path, exist_ok=True)
    return path


def _parse_metric_entry(entry: str | list | tuple | dict) -> tuple:
    """
    Translate one configured metric entry into its components.

    Accepted forms:

    - ``"rmse"``: diagnostic only.
    - ``["Mean", "bias"]``: [index, diagnostic].
    - ``{diagnostic: bias, index: Mean, abs: true, space: model, group: true}``:
      dict form, the only one exposing ``abs``, ``space``, ``group`` and
      ``name``.

    ``abs`` takes the absolute value of the per-gridpoint field *before* the
    spatial min/mean/max reduction (e.g. mean |bias| instead of mean signed
    bias, which would let positive and negative errors cancel).

    ``space`` is ``"physical"`` (default) or ``"model"``; the latter computes the
    diagnostic on the normalized [-1,1] fields (dimensionless, comparable across
    variables) and prefixes the display name with ``model_``.

    ``group`` (model-space cross-variable metrics) replaces the per-variable
    panel with a single combined panel overlaying every variable.

    Parameters
    ----------
    entry : str, list, tuple or dict
        The configured metric entry.

    Returns
    -------
    tuple
        ``(display_name, diagnostic, index, take_abs, space, group)``.
    """
    name = None
    take_abs = False
    space = "physical"
    group = False
    if isinstance(entry, dict):
        diagnostic = entry["diagnostic"]
        index = entry.get("index")
        take_abs = bool(entry.get("abs", False))
        space = entry.get("space", "physical")
        group = bool(entry.get("group", False))
        name = entry.get("name")
    elif isinstance(entry, (list, tuple)) and len(entry) == 2:
        index, diagnostic = entry
    else:
        diagnostic, index = str(entry), None

    if name is None:
        name = f"{index}_{diagnostic}" if index is not None else str(diagnostic)
        if take_abs:
            name = f"abs_{name}"
        if space == "model":
            name = f"model_{name}"
    return name, str(diagnostic), index, take_abs, space, group


def _resolve_metric_entries(metrics_info: dict, var: str) -> list:
    """
    Collect the metric entries applying to a variable.

    Parameters
    ----------
    metrics_info : dict
        Metric configuration with an optional ``default`` list and optional
        per-variable lists.

    var : str
        Variable name.

    Returns
    -------
    list
        The ``default`` entries followed by the entries of ``var``.
    """
    entries = []
    if "default" in metrics_info:
        entries.extend(metrics_info["default"])
    if var in metrics_info:
        entries.extend(metrics_info[var])
    return entries


def _plot_losses(
    train_losses: list[float], valid_losses: list[float] | None, fig_dir: str
) -> None:
    """
    Render the loss curve (train and optional validation) into
    ``fig_dir/loss_curve.png``.

    Parameters
    ----------
    train_losses : list[float]
        Training loss of every epoch so far, indexed by epoch. NaN entries
        (epochs whose loss is not available) leave a gap in the curve.

    valid_losses : list[float] or None
        Validation loss of every epoch so far. Not drawn if None or empty.

    fig_dir : str
        Snapshot folder of the epoch.
    """
    have_val = valid_losses is not None and len(valid_losses) > 0
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(np.arange(len(train_losses)), train_losses, label="train", color="tab:blue")
    if have_val:
        ax.plot(
            np.arange(len(valid_losses)),
            valid_losses,
            label="validation",
            color="tab:orange",
        )
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title("Loss evolution")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(fig_dir, "loss_curve.png"), bbox_inches="tight", dpi=150)
    plt.close(fig)


def _plot_loss_components(
    loss_components: dict[str, dict[str, list[float]]], fig_dir: str
) -> None:
    """
    Render the terms of the loss, one panel per term, into
    ``fig_dir/loss_components.png``.

    Parameters
    ----------
    loss_components : dict[str, dict[str, list[float]]]
        Terms of the loss: ``{"train": {term: values}, "val": {term: values}}``
        with one value per epoch. It must have at least one training term.

    fig_dir : str
        Snapshot folder of the epoch.
    """
    train_terms = loss_components["train"]
    valid_terms = loss_components.get("val") or {}
    fig, axes = plt.subplots(
        1, len(train_terms), figsize=(5 * len(train_terms), 4), squeeze=False
    )
    for ax, (term, values) in zip(axes[0], train_terms.items()):
        ax.plot(np.arange(len(values)), values, label="train", color="tab:blue")
        if valid_terms.get(term):
            ax.plot(
                np.arange(len(valid_terms[term])),
                valid_terms[term],
                label="validation",
                color="tab:orange",
            )
        ax.set_xlabel("epoch")
        ax.set_title(term)
        ax.legend()
        ax.grid(True, alpha=0.3)
    fig.savefig(
        os.path.join(fig_dir, "loss_components.png"), bbox_inches="tight", dpi=150
    )
    plt.close(fig)


def _append_metric_row(
    csv_path: str, epoch: int, vmin: float, vmean: float, vmax: float
) -> None:
    """
    Append one (epoch, min, mean, max) row, writing the header once.

    Parameters
    ----------
    csv_path : str
        Path of the metric CSV.

    epoch : int
        Current epoch.

    vmin : float
        Minimum across gridpoints.

    vmean : float
        Mean across gridpoints.

    vmax : float
        Maximum across gridpoints.
    """
    new_file = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["epoch", "min", "mean", "max"])
        writer.writerow([epoch, vmin, vmean, vmax])


def _read_metric_csv(
    csv_path: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Read back the full (epoch, min, mean, max) history of a metric.

    Parameters
    ----------
    csv_path : str
        Path of the metric CSV.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        Epochs, minima, means and maxima.
    """
    epochs, mins, means, maxs = [], [], [], []
    with open(csv_path, "r", newline="") as f:
        for row in csv.DictReader(f):
            epochs.append(int(row["epoch"]))
            mins.append(float(row["min"]))
            means.append(float(row["mean"]))
            maxs.append(float(row["max"]))
    return np.array(epochs), np.array(mins), np.array(means), np.array(maxs)


def _plot_metric_evolution(csv_path: str, png_path: str, title: str) -> None:
    """
    Draw the metric history: one vertical line per logged epoch spanning
    min->max across gridpoints, with a marker at the spatial mean.

    Parameters
    ----------
    csv_path : str
        Path of the metric CSV.

    png_path : str
        Path of the output figure.

    title : str
        Metric label, used for the y axis and the title.
    """
    epochs, mins, means, maxs = _read_metric_csv(csv_path)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.vlines(
        epochs,
        mins,
        maxs,
        color="tab:blue",
        alpha=0.6,
        linewidth=1.5,
        label="min–max (gridpoints)",
    )
    ax.plot(
        epochs,
        means,
        "o-",
        color="tab:red",
        markersize=4,
        linewidth=1.0,
        label="mean (gridpoints)",
    )
    ax.axhline(0.0, color="grey", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_xlabel("epoch")
    ax.set_ylabel(title)
    ax.set_title(f"{title} — per-gridpoint evolution")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(png_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def _plot_metric_group(
    name: str, group_vars: list[str], tracker_dir: str, fig_dir: str
) -> None:
    """
    Draw the combined cross-variable panel ``fig_dir/group_<name>.png``.

    It overlays the spatial-mean evolution of every variable that shares this
    metric (one line per variable), reusing the already persisted
    ``metric_<name>_<var>.csv`` files. Only meaningful for dimensionless
    (model-space) metrics, where the variables live on a common scale. Nothing
    is written if none of the CSVs exists.

    Parameters
    ----------
    name : str
        Display name of the metric.

    group_vars : list[str]
        Variables to overlay.

    tracker_dir : str
        Root folder of the tracker.

    fig_dir : str
        Snapshot folder of the epoch.
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    plotted = False
    for var in group_vars:
        csv_path = os.path.join(tracker_dir, f"metric_{name}_{var}.csv")
        if not os.path.exists(csv_path):
            continue
        epochs, _mins, means, _maxs = _read_metric_csv(csv_path)
        ax.plot(epochs, means, "o-", markersize=3, linewidth=1.2, label=var)
        plotted = True
    if not plotted:
        plt.close(fig)
        return
    ax.axhline(0.0, color="grey", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_xlabel("epoch")
    ax.set_ylabel(name)
    ax.set_title(f"{name} — spatial mean, all variables")
    ax.legend(ncol=2, fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.savefig(
        os.path.join(fig_dir, f"group_{name}.png"), bbox_inches="tight", dpi=150
    )
    plt.close(fig)


def _metric_logs(
    tgt: xr.Dataset,
    prd: xr.Dataset,
    tgt_model: xr.Dataset | None,
    prd_model: xr.Dataset | None,
    vars: list[str],
    metrics_info: dict,
    tracker_dir: str,
    fig_dir: str,
    epoch: int,
) -> None:
    """
    Log every configured metric of every variable.

    For each variable/diagnostic, compute the per-gridpoint field, reduce it to
    (min, mean, max) across gridpoints, append those to the persistent
    per-metric CSV at the tracker root, and (re)draw the evolution figure into
    ``fig_dir``. ``group: true`` entries skip the per-variable panel and are
    instead drawn as one combined cross-variable panel per metric.

    Parameters
    ----------
    tgt : xr.Dataset
        Target fields in physical units.

    prd : xr.Dataset
        Predicted fields in physical units.

    tgt_model : xr.Dataset or None
        Target fields in the normalized model space.

    prd_model : xr.Dataset or None
        Predicted fields in the normalized model space.

    vars : list[str]
        Variables to log.

    metrics_info : dict
        Metric configuration.

    tracker_dir : str
        Root folder of the tracker.

    fig_dir : str
        Snapshot folder of the epoch.

    epoch : int
        Current epoch.
    """
    grouped = {}  # metric name -> [vars successfully written], for combined panels
    for var in vars:
        logged = []
        for entry in _resolve_metric_entries(metrics_info, var):
            name, diagnostic, index, take_abs, space, group = _parse_metric_entry(entry)
            fields = _select_space(
                var, name, diagnostic, index, space, tgt, prd, tgt_model, prd_model
            )
            if fields is None:
                continue
            t_ds, p_ds = fields

            values = _gridpoint_values(
                t_ds[var], p_ds[var], diagnostic, index, take_abs
            )
            if values.size == 0 or np.all(np.isnan(values)):
                logger.warning("[%s] metric %s is empty/all-NaN; skipping.", var, name)
                continue

            csv_path = os.path.join(tracker_dir, f"metric_{name}_{var}.csv")
            _append_metric_row(
                csv_path,
                epoch,
                float(np.nanmin(values)),
                float(np.nanmean(values)),
                float(np.nanmax(values)),
            )
            if group:
                # Combined panel drawn once after the variable loop.
                grouped.setdefault(name, []).append(var)
            else:
                png_path = os.path.join(fig_dir, f"evolution_{name}_{var}.png")
                _plot_metric_evolution(csv_path, png_path, f"{name} [{var}]")
            logged.append(name)
        if logged:
            logger.info("[%s] Tracker metrics logged: %s", var, logged)

    for name, gvars in grouped.items():
        _plot_metric_group(name, gvars, tracker_dir, fig_dir)
        logger.info("Tracker grouped panel: %s (%d vars)", name, len(gvars))


def _select_space(
    var: str,
    name: str,
    diagnostic: str,
    index: str | None,
    space: str,
    tgt: xr.Dataset,
    prd: xr.Dataset,
    tgt_model: xr.Dataset | None,
    prd_model: xr.Dataset | None,
) -> tuple[xr.Dataset, xr.Dataset] | None:
    """
    Pick the target/prediction fields of a metric (physical or model space).

    Parameters
    ----------
    var : str
        Variable name, used in the log messages.

    name : str
        Display name of the metric, used in the log messages.

    diagnostic : str
        Name of the diagnostic.

    index : str or None
        Name of the index, if any.

    space : str
        ``"model"`` for the normalized fields; any other value selects the
        physical fields.

    tgt : xr.Dataset
        Target fields in physical units.

    prd : xr.Dataset
        Predicted fields in physical units.

    tgt_model : xr.Dataset or None
        Target fields in the normalized model space.

    prd_model : xr.Dataset or None
        Predicted fields in the normalized model space.

    Returns
    -------
    tuple[xr.Dataset, xr.Dataset] or None
        Target and prediction, or None (with a warning) when a model-space
        metric uses a physical-threshold index or no model-space fields are
        available.
    """
    if space != "model":
        return tgt, prd
    if index in _THRESHOLD_INDICES or diagnostic in _THRESHOLD_INDICES:
        logger.warning(
            "[%s] metric %s uses a physical-threshold index in model space; skipping.",
            var,
            name,
        )
        return None
    if tgt_model is None or prd_model is None:
        logger.warning(
            "[%s] metric %s requested model space but none is available; skipping.",
            var,
            name,
        )
        return None
    return tgt_model, prd_model


def _gridpoint_values(
    target: xr.DataArray,
    prediction: xr.DataArray,
    diagnostic: str,
    index: str | None,
    take_abs: bool,
) -> np.ndarray:
    """
    Compute the per-gridpoint field of a diagnostic as a float array.

    Parameters
    ----------
    target : xr.DataArray
        Target field.

    prediction : xr.DataArray
        Predicted field.

    diagnostic : str
        Name of a function of ``deep4downscaling.utils.diagnostics``, called
        with ``spatial=True``.

    index : str or None
        Name of the index passed to the diagnostic, if any.

    take_abs : bool
        Whether to take the absolute value of the field.

    Returns
    -------
    np.ndarray
        The field values, with non-finite values replaced by NaN.
    """
    prediction = _align_time_stamps(target, prediction)
    kwargs = {"target": target, "prediction": prediction, "spatial": True}
    if index is not None:
        kwargs["index"] = index
    field = get_func_from_string(DIAGNOSTIC_MODULE, diagnostic, kwargs=kwargs)
    values = np.asarray(getattr(field, "values", field), dtype=float)
    if take_abs:
        values = np.abs(values)
    # Drop non-finite gridpoints (e.g. relbias -> inf where target ~ 0)
    # so a single bad point doesn't blow up the min/max markers.
    values = np.where(np.isfinite(values), values, np.nan)
    return values


def _align_time_stamps(target: xr.DataArray, prediction: xr.DataArray) -> xr.DataArray:
    """
    Give the prediction the time stamps of the target when both hold the same
    calendar days.

    The targets are stamped at midnight and the predictions keep the stamp of
    their input store (for example 12:00). Diagnostics that subtract the two
    fields step by step (``rmse``) align them on ``time``, so different stamps
    would leave no common steps and give NaN.

    Parameters
    ----------
    target : xr.DataArray
        Target field.

    prediction : xr.DataArray
        Predicted field.

    Returns
    -------
    xr.DataArray
        ``prediction`` with the ``time`` coordinate of ``target`` when the two
        have the same days in the same order but different stamps; otherwise
        ``prediction`` unchanged.
    """
    if "time" not in target.coords or "time" not in prediction.coords:
        return prediction
    t_time = np.atleast_1d(target["time"].values)
    p_time = np.atleast_1d(prediction["time"].values)
    if t_time.shape != p_time.shape or np.array_equal(t_time, p_time):
        return prediction
    same_days = np.array_equal(
        t_time.astype("datetime64[D]"), p_time.astype("datetime64[D]")
    )
    if not same_days or "time" not in prediction.dims:
        return prediction
    return prediction.assign_coords(time=target["time"].values)


def _map_logs(
    tgt: xr.Dataset,
    prd: xr.Dataset,
    vars: list[str],
    maps_info: dict,
    fig_dir: str,
    epoch: int,
) -> None:
    """
    Plot ground-truth vs. prediction maps for a few random validation dates,
    one figure per date with one row per variable.

    The dates are drawn with a fixed seed so the *same* dates are reused every
    epoch, making snapshots directly comparable across training.

    Parameters
    ----------
    tgt : xr.Dataset
        Target fields in physical units.

    prd : xr.Dataset
        Predicted fields in physical units.

    vars : list[str]
        Variables to plot.

    maps_info : dict
        Map configuration: ``num_dates`` (default 3), ``seed`` (default 42),
        ``diff`` (default True) and ``cmap`` (default ``"YlGnBu"``), either one
        colormap name for all variables or a ``{variable: colormap}`` dict
        (variables left out use ``"YlGnBu"``). ``set_extent`` is ignored.

    fig_dir : str
        Snapshot folder of the epoch.

    epoch : int
        Current epoch, shown in the figure title.
    """
    from deep4downscaling.viz.spatial import plot_date_multivar_from_1D_spatial_field

    num_dates = maps_info.get("num_dates", 3)
    seed = maps_info.get("seed", 42)
    diff = maps_info.get("diff", True)
    cmap = maps_info.get("cmap", "YlGnBu")
    if isinstance(cmap, dict):
        cmaps = {var: cmap.get(var, "YlGnBu") for var in vars}
    else:
        cmaps = {var: cmap for var in vars}

    times = np.asarray(tgt[vars[0]]["time"].values)
    n = min(num_dates, len(times))
    rng = np.random.default_rng(seed)
    # Target and prediction are aligned by position, so the time step is
    # selected by index: their time coordinates may not match exactly.
    time_indices = np.sort(rng.choice(len(times), size=n, replace=False))
    for time_index in time_indices:
        date_str = str(times[time_index])[:10]
        fig = plot_date_multivar_from_1D_spatial_field(
            target=tgt,
            prediction=prd,
            variables=list(vars),
            time_index=int(time_index),
            cmaps=cmaps,
            suptitle=f"{date_str} (epoch {epoch})",
            diff=diff,
        )
        fig.savefig(
            os.path.join(fig_dir, f"map_{date_str}.png"),
            bbox_inches="tight",
            dpi=150,
        )
        plt.close(fig)
    logger.info("Tracker maps logged: %d dates, %d variables", n, len(vars))
