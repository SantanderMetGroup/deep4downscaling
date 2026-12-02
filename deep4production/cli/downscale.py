# SPDX-License-Identifier: MIT

"""
Console script ``d4p-downscale``: downscale new input data with a trained model,
as described in a YAML recipe.

Usage: ``d4p-downscale path/to/recipe.yaml``

Author: Jorge Baño-Medina
"""

import logging
import os
import sys

import yaml

from deep4production.utils.general import get_func_from_string
from deep4production.utils.log import setup_logging
from deep4production.utils.paths import resolve_id_dir

logger = logging.getLogger(__name__)


def main() -> None:
    """
    Entry point of ``d4p-downscale``.

    Reads the recipe given as ``sys.argv[1]``, builds the downscaler and runs
    it. The run directory is ``id_dir = output_dir/run_ID``, the same as in
    training; ``model_file`` and a relative ``saving_info.file`` are resolved
    under its ``outputs/`` subtree (an absolute ``saving_info.file`` is used as
    it is).

    Returns
    -------
    None

    Notes
    -----
    Recipe keys:

    - Required: ``output_dir``, ``run_ID``, ``input_data``, ``ensemble_size``,
      ``model_file``, ``saving_info``.
    - Optional: ``forcing_data``, ``physical_bounds``, ``unit_conversion``,
      ``normalizer_x``, ``normalizer_y``, ``normalizer_f`` (default None),
      ``d4p_downscaler`` (``module``, ``name``
      and ``kwargs`` of a custom downscaler class; by default
      ``deep4production.core.downscalers.downscaler.downscaler``) and
      ``inference_params`` (keyword arguments of ``downscale()``, e.g.
      ``batch_size``).

    The process exits with status 1 if the command line is wrong or
    ``output_dir`` or ``run_ID`` is missing.
    """
    setup_logging(level=os.environ.get("D4P_LOG_LEVEL", "INFO"))

    if len(sys.argv) != 2:
        logger.error("Usage: d4p-downscale path/to/config.yaml")
        sys.exit(1)

    config = _read_config(sys.argv[1])

    logger.info("d4p downscale: starting")
    id_dir = _resolve_run_dir(config)
    downscaler_kwargs = _read_downscaler_kwargs(config, id_dir)
    downscaler_cls, extra_kwargs = _load_downscaler_class(config)
    # Defaults keep the eager-mode, batch-size-1 behaviour when the recipe has
    # no inference_params block.
    inference_params = config.get("inference_params", {}) or {}

    downscaler = downscaler_cls(**downscaler_kwargs, **extra_kwargs)
    downscaler.downscale(**inference_params)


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


def _read_downscaler_kwargs(config: dict, id_dir: str) -> dict:
    """
    Collect the keyword arguments of the downscaler from the recipe.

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
        ``model_file``, ``saving_info``, ``forcing_data``, ``physical_bounds``,
        ``unit_conversion``, ``normalizer_x``, ``normalizer_y`` and
        ``normalizer_f``.

    Raises
    ------
    ValueError
        If the recipe has a non-empty ``graph`` key (graph models were
        removed).

    Notes
    -----
    ``physical_bounds`` (e.g. ``{hurs: [0, 100]}``) clamps each variable in
    physical space at the end of postprocessing. ``unit_conversion`` (e.g.
    ``{pr: {name: mm_day_to_flux}}``) converts the predictions when they are
    written. The ``normalizer_*`` blocks have the same shape as in the training
    recipe and replace the normalizers stored in the checkpoint; they are
    needed for models trained on pooled sources, where the statistics depend on
    the simulation being downscaled.
    """
    if config.get("graph"):
        raise ValueError(
            "The 'graph' recipe key is no longer supported: graph models were "
            "removed from deep4production."
        )
    return {
        "id_dir": id_dir,
        "input_data": config["input_data"],
        "ensemble_size": config["ensemble_size"],
        "model_file": config["model_file"],
        "saving_info": config["saving_info"],
        "forcing_data": config.get("forcing_data", None),
        "physical_bounds": config.get("physical_bounds", None),
        "unit_conversion": config.get("unit_conversion", None),
        "normalizer_x": config.get("normalizer_x", None),
        "normalizer_y": config.get("normalizer_y", None),
        "normalizer_f": config.get("normalizer_f", None),
    }


def _load_downscaler_class(config: dict) -> tuple[type, dict]:
    """
    Import the downscaler class named in the recipe.

    Parameters
    ----------
    config : dict
        The recipe. Its optional ``d4p_downscaler`` block gives the ``module``,
        ``name`` and ``kwargs`` of the class.

    Returns
    -------
    type
        The downscaler class. By default
        ``deep4production.core.downscalers.downscaler.downscaler``.

    dict
        Extra keyword arguments of the class from ``d4p_downscaler.kwargs``
        (empty by default).
    """
    d4p = config.get("d4p_downscaler", None)
    if d4p is None:
        downscaler_cls = get_func_from_string(
            "deep4production.core.downscalers.downscaler", "Downscaler"
        )
        return downscaler_cls, {}

    downscaler_cls = get_func_from_string(d4p["module"], d4p["name"])
    return downscaler_cls, d4p.get("kwargs", {}) or {}
