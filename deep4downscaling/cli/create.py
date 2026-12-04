# SPDX-License-Identifier: MIT

"""
Console script ``d4d-create``: build a d4d dataset (Zarr store) from a YAML
recipe.

Usage: ``d4d-create path/to/recipe.yaml``

Author: Jorge Baño-Medina
"""

import logging
import os
import sys

import yaml

from deep4downscaling.core.datasets.dataset import DatasetWriter
from deep4downscaling.utils.log import setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    """
    Entry point of ``d4d-create``.

    Reads the recipe given as ``sys.argv[1]`` and writes the dataset to
    ``output_path`` as a Zarr store. The recipe keys are ``date_init``,
    ``date_end``, ``freq`` and ``data`` (required) and ``output_path``
    (default ``"./"``) and ``overwrite`` (default False).

    Returns
    -------
    None

    Notes
    -----
    The dataset is built when the output store does not exist yet (a missing
    path or an empty directory) or when ``overwrite`` is True. Otherwise the
    existing store is kept.
    """
    setup_logging(level=os.environ.get("D4D_LOG_LEVEL", "INFO"))

    config = _read_config(sys.argv[1])

    date_init = config["date_init"]
    date_end = config["date_end"]
    freq = config["freq"]
    data = config["data"]
    output_path = config.get("output_path", "./")
    overwrite = config.get("overwrite", False)

    logger.info("d4d create: %s to %s @ %s", date_init, date_end, freq)
    logger.info("Output path: %s (overwrite=%s)", output_path, overwrite)

    if _store_exists(output_path) and not overwrite:
        logger.info("Dataset (.zarr) already exists at: %s", output_path)
        return

    os.makedirs(output_path, exist_ok=True)
    d = DatasetWriter(date_init, date_end, freq, data)
    d.to_disk(zarr_path=output_path)
    logger.info("Dataset (.zarr) created successfully.")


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


def _store_exists(path: str) -> bool:
    """
    Check whether a Zarr store already exists at a path.

    Parameters
    ----------
    path : str
        Path of the store.

    Returns
    -------
    bool
        True if the path is a non-empty directory or an existing file, False if
        it does not exist or is an empty directory.
    """
    if not os.path.exists(path):
        return False
    if not os.path.isdir(path):
        return True
    return len(os.listdir(path)) > 0
