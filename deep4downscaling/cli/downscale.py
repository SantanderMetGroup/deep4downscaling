# SPDX-License-Identifier: MIT

"""
Console script ``d4d-downscale``: downscale new input data with a trained model,
as described in a YAML recipe.

Usage: ``d4d-downscale path/to/recipe.yaml``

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
    Entry point of ``d4d-downscale``.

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
    - Optional: ``forcing_data``, ``physical_bounds``, ``normalizer_x``,
      ``normalizer_y``, ``normalizer_f`` (default None), ``d4d_downscaler``
      (``module``, ``name`` and ``kwargs`` of a custom downscaler class; by
      default
      ``deep4downscaling.core.downscalers.downscaler.Downscaler``) and
      ``inference_params`` (keyword arguments of ``downscale()``, e.g.
      ``batch_size``).

    The process exits with status 1 if the command line is wrong or
    ``output_dir`` or ``run_ID`` is missing. A recipe with a removed key
    (``graph`` or ``unit_conversion``) raises a ``ValueError``, see
    ``deep4downscaling.utils.general.check_removed_keys``.
    """
    setup_logging(level=os.environ.get("D4D_LOG_LEVEL", "INFO"))

    if len(sys.argv) != 2:
        logger.error("Usage: d4d-downscale path/to/config.yaml")
        sys.exit(1)

    config = _read_config(sys.argv[1])
    check_removed_keys(config)

    id_dir = _resolve_run_dir(config)
    start_run_log(id_dir, "downscale", sys.argv[1])
    logger.info("d4d downscale: starting")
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
        ``normalizer_x``, ``normalizer_y`` and ``normalizer_f``.

    Notes
    -----
    ``physical_bounds`` (e.g. ``{hurs: [0, 100]}``) clamps each variable in
    physical space at the end of postprocessing. The ``normalizer_*`` blocks
    have the same shape as in the training recipe and replace the normalizers
    stored in the checkpoint; they are needed for models trained on pooled
    sources, where the statistics depend on the simulation being downscaled.
    """
    return {
        "id_dir": id_dir,
        "input_data": config["input_data"],
        "ensemble_size": config["ensemble_size"],
        "model_file": config["model_file"],
        "saving_info": config["saving_info"],
        "forcing_data": config.get("forcing_data", None),
        "physical_bounds": config.get("physical_bounds", None),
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
        The recipe. Its optional ``d4d_downscaler`` block gives the ``module``,
        ``name`` and ``kwargs`` of the class.

    Returns
    -------
    type
        The downscaler class. By default
        ``deep4downscaling.core.downscalers.downscaler.Downscaler``.

    dict
        Extra keyword arguments of the class from ``d4d_downscaler.kwargs``
        (empty by default).
    """
    d4d = config.get("d4d_downscaler", None)
    if d4d is None:
        downscaler_cls = get_func_from_string(
            "deep4downscaling.core.downscalers.downscaler", "Downscaler"
        )
        return downscaler_cls, {}

    downscaler_cls = get_func_from_string(d4d["module"], d4d["name"])
    return downscaler_cls, d4d.get("kwargs", {}) or {}
