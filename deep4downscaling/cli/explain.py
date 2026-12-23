# SPDX-License-Identifier: MIT

"""
Console script ``d4d-explain``: gradient-based input attribution of a trained
model, as described in a YAML recipe. The attribution maps are written to
``id_dir/outputs/xai/``.

Usage: ``d4d-explain path/to/recipe.yaml``

Author: Jorge Baño-Medina
"""

import logging
import os
import sys

import yaml

from deep4downscaling.utils.general import check_removed_keys, get_func_from_string
from deep4downscaling.utils.log import setup_logging, start_run_log
from deep4downscaling.utils.paths import resolve_id_dir

logger = logging.getLogger(__name__)


def main() -> None:
    """
    Entry point of ``d4d-explain``.

    Reads the recipe given as ``sys.argv[1]``, builds the explainer and runs
    the attribution. The run directory is ``id_dir = output_dir/run_ID``, the
    same as in training and inference: the checkpoint is read from
    ``id_dir/outputs/models/`` and the maps are written to
    ``id_dir/outputs/xai/``.

    Returns
    -------
    None

    Notes
    -----
    Recipe keys:

    - Required: ``output_dir``, ``run_ID``, ``input_data``, ``model_file``,
      ``saving_info``.
    - Optional: ``forcing_data`` (default None), ``ensemble_size`` (default
      1), ``d4d_explainer`` (``module``, ``name``
      and ``kwargs`` of a custom explainer class; by default
      ``deep4downscaling.core.explainers.explainer.Explainer``) and
      ``explain_params`` (keyword arguments of ``explain()``, e.g. ``method``,
      ``target_var``, ``reduction``, ``target_region``).

    The process exits with status 1 if the command line is wrong or
    ``output_dir`` or ``run_ID`` is missing. A recipe with a removed key
    (``graph`` or ``unit_conversion``) raises a ``ValueError``, see
    ``deep4downscaling.utils.general.check_removed_keys``.
    """
    setup_logging(level=os.environ.get("D4D_LOG_LEVEL", "INFO"))

    if len(sys.argv) != 2:
        logger.error("Usage: d4d-explain path/to/config.yaml")
        sys.exit(1)

    config = _read_config(sys.argv[1])
    check_removed_keys(config)

    id_dir = _resolve_run_dir(config)
    start_run_log(id_dir, "explain", sys.argv[1])
    logger.info("d4d explain: starting")
    explainer_kwargs = _read_explainer_kwargs(config, id_dir)
    explainer_cls, extra_kwargs = _load_explainer_class(config)
    explain_params = config.get("explain_params", {}) or {}

    explainer = explainer_cls(**explainer_kwargs, **extra_kwargs)
    explainer.explain(**explain_params)


def _read_config(config_file: str) -> dict:
    """
    Read a YAML recipe.

    Parameters
    ----------
    config_file : str
        Path of the YAML file.

    Returns
    -------
    dict
        The parsed recipe.
    """
    with open(config_file, "r") as f:
        return yaml.safe_load(f)


def _resolve_run_dir(config: dict) -> str:
    """
    Build the run directory ``id_dir = output_dir/run_ID`` from the recipe.

    Parameters
    ----------
    config : dict
        The recipe. Must contain non-empty ``output_dir`` and ``run_ID``.

    Returns
    -------
    str
        Absolute path of the run directory.

    Notes
    -----
    Logs an error and exits with status 1 if a key is missing or empty.
    """
    run_ID = config.get("run_ID", None)
    output_dir = config.get("output_dir", None)
    if not output_dir or not run_ID:
        logger.error(
            "Both 'output_dir' and 'run_ID' are required in the recipe "
            "(id_dir = output_dir/run_ID). Missing: %s",
            ", ".join(
                k
                for k, v in (("output_dir", output_dir), ("run_ID", run_ID))
                if not v
            ),
        )
        sys.exit(1)
    return resolve_id_dir(output_dir, run_ID)


def _read_explainer_kwargs(config: dict, id_dir: str) -> dict:
    """
    Collect the keyword arguments of the explainer from the recipe.

    Parameters
    ----------
    config : dict
        The recipe.

    id_dir : str
        Run directory.

    Returns
    -------
    dict
        Keyword arguments ``id_dir``, ``input_data``, ``ensemble_size``,
        ``model_file``, ``saving_info`` and ``forcing_data``.
    """
    return {
        "id_dir": id_dir,
        "input_data": config["input_data"],
        "ensemble_size": config.get("ensemble_size", 1),
        "model_file": config["model_file"],
        "saving_info": config["saving_info"],
        "forcing_data": config.get("forcing_data", None),
    }


def _load_explainer_class(config: dict) -> tuple[type, dict]:
    """
    Import the explainer class named in the recipe.

    Parameters
    ----------
    config : dict
        The recipe. Its optional ``d4d_explainer`` block gives the ``module``,
        ``name`` and ``kwargs`` of the class.

    Returns
    -------
    type
        The explainer class. By default
        ``deep4downscaling.core.explainers.explainer.Explainer``.

    dict
        Extra keyword arguments of the class from ``d4d_explainer.kwargs``
        (empty by default).
    """
    d4d = config.get("d4d_explainer", None)
    if d4d is None:
        explainer_cls = get_func_from_string(
            "deep4downscaling.core.explainers.explainer", "Explainer"
        )
        return explainer_cls, {}

    explainer_cls = get_func_from_string(d4d["module"], d4d["name"])
    return explainer_cls, d4d.get("kwargs", {}) or {}
