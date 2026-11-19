# SPDX-License-Identifier: MIT

"""
Canonical on-disk layout for a d4p run directory.

Every run lives in a single self-contained directory ``id_dir = output_dir/run_ID``
that holds the run's recipes and launch scripts (``train.yaml``, ``inference.yaml``,
``train.sh``, ``inference.sh``). Everything the run *generates* goes under an
``outputs/`` subdirectory of ``id_dir``::

    id_dir/
      train.yaml  inference.yaml  train.sh  inference.sh
      outputs/
        models/        # checkpoints (.pt, metadata embedded)
        aux_files/     # caches (residuals, graphs, ...)
        predictions/   # downscaled NetCDF output
        tracker/       # d4p-tracker figures + CSV
        xai/           # d4p-explain input-attribution maps

Keeping the convention in one module means a future change to the layout is a
single edit here rather than a scattered set of string literals.

Author: Jorge Baño-Medina
"""

import os


def outputs_dir(id_dir: str) -> str:
    """
    Directory holding everything a run generates.

    Parameters
    ----------
    id_dir : str
        Run directory.

    Returns
    -------
    str
        ``id_dir/outputs``.
    """
    return os.path.join(id_dir, "outputs")


def models_dir(id_dir: str) -> str:
    """
    Checkpoint directory of a run.

    Parameters
    ----------
    id_dir : str
        Run directory.

    Returns
    -------
    str
        ``id_dir/outputs/models``.
    """
    return os.path.join(outputs_dir(id_dir), "models")


def aux_dir(id_dir: str) -> str:
    """
    Auxiliary-cache directory of a run.

    Parameters
    ----------
    id_dir : str
        Run directory.

    Returns
    -------
    str
        ``id_dir/outputs/aux_files``.
    """
    return os.path.join(outputs_dir(id_dir), "aux_files")


def predictions_dir(id_dir: str) -> str:
    """
    Prediction-output directory of a run.

    Parameters
    ----------
    id_dir : str
        Run directory.

    Returns
    -------
    str
        ``id_dir/outputs/predictions``.
    """
    return os.path.join(outputs_dir(id_dir), "predictions")


def tracker_dir(id_dir: str) -> str:
    """
    d4p-tracker output directory of a run.

    Parameters
    ----------
    id_dir : str
        Run directory.

    Returns
    -------
    str
        ``id_dir/outputs/tracker``.
    """
    return os.path.join(outputs_dir(id_dir), "tracker")


def xai_dir(id_dir: str) -> str:
    """
    d4p-explain attribution-map directory of a run.

    Parameters
    ----------
    id_dir : str
        Run directory.

    Returns
    -------
    str
        ``id_dir/outputs/xai``.
    """
    return os.path.join(outputs_dir(id_dir), "xai")


def resolve_id_dir(output_dir: str, run_ID: str) -> str:
    """
    Absolute run directory from the output directory and the run identifier.

    Parameters
    ----------
    output_dir : str
        Parent directory of all runs.

    run_ID : str
        Run identifier (name of the run subdirectory).

    Returns
    -------
    str
        Absolute path of ``output_dir/run_ID``.
    """
    return os.path.abspath(os.path.join(output_dir, run_ID))
