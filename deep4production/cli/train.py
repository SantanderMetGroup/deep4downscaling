# SPDX-License-Identifier: MIT

"""
Command-line entry point ``d4p-train``: train a model from a YAML recipe.

Author: Jorge Baño-Medina
"""

import logging
import os
import re
import sys
from typing import Any

import yaml

from deep4production.utils.distributed import (
    barrier,
    cleanup_distributed,
    init_distributed,
    is_main_process,
    silence_non_main_ranks,
)
from deep4production.utils.general import get_func_from_string
from deep4production.utils.log import add_log_file, setup_logging
from deep4production.utils.paths import (
    aux_dir,
    models_dir,
    outputs_dir,
    predictions_dir,
    resolve_id_dir,
)

logger = logging.getLogger(__name__)

DEFAULT_TRAINER_MODULE = "deep4production.core.trainers.trainer"
DEFAULT_TRAINER_NAME = "Trainer"


def main() -> None:
    """
    Train a model as described in the recipe given as first command-line argument.

    Returns
    -------
    None
    """
    setup_logging(level=os.environ.get("D4P_LOG_LEVEL", "INFO"))

    if len(sys.argv) != 2:
        logger.error("Usage: d4p-train path/to/config.yaml")
        sys.exit(1)
    config = _read_config(sys.argv[1])
    _check_no_graph(config)

    # Starts the process group for multi-GPU runs; does nothing on one device.
    hardware = config.get("hardware", None)
    dist_info = init_distributed(hardware)
    silence_non_main_ranks()
    logger.info("d4p train: starting")
    if dist_info["distributed"]:
        logger.info(
            "Distributed training: rank=%d/%d local_rank=%d device=%s",
            dist_info["rank"],
            dist_info["world_size"],
            dist_info["local_rank"],
            dist_info["device"],
        )

    try:
        id_dir = _resolve_run_dir(config)
        _create_run_dirs(id_dir)
        _train(config, id_dir, hardware)
    finally:
        # Always release the process group so SLURM tasks do not hang.
        cleanup_distributed()


def _read_config(config_file: str) -> dict:
    """
    Read a YAML recipe.

    Parameters
    ----------
    config_file : str
        Path of the YAML recipe.

    Returns
    -------
    dict
        Content of the recipe.
    """
    with open(config_file, "r") as f:
        return yaml.safe_load(f)


def _resolve_run_dir(config: dict) -> str:
    """
    Get the run directory ``output_dir/run_ID`` from the recipe.

    Parameters
    ----------
    config : dict
        Content of the recipe. Both ``output_dir`` and ``run_ID`` are required.

    Returns
    -------
    str
        Absolute path of the run directory.
    """
    if config.get("Mlflow", None) is not None:
        logger.error(
            "The 'Mlflow' block is no longer supported. Use the 'tracker' block "
            "to monitor the training."
        )
        sys.exit(1)

    run_ID = config.get("run_ID", None)
    output_dir = config.get("output_dir", None)
    if not output_dir or not run_ID:
        missing = [
            key
            for key, value in (("output_dir", output_dir), ("run_ID", run_ID))
            if not value
        ]
        logger.error(
            "Both 'output_dir' and 'run_ID' are required in the recipe "
            "(id_dir = output_dir/run_ID). Missing: %s",
            ", ".join(missing),
        )
        sys.exit(1)
    return resolve_id_dir(output_dir, run_ID)


def _create_run_dirs(id_dir: str) -> None:
    """
    Create the output folders of the run and start the log file.

    Parameters
    ----------
    id_dir : str
        Run directory.

    Returns
    -------
    None

    Notes
    -----
    Only the main process creates the folders. The other ranks wait until they
    exist before reading from or writing to them.
    """
    if is_main_process():
        os.makedirs(models_dir(id_dir), exist_ok=True)
        os.makedirs(aux_dir(id_dir), exist_ok=True)
        os.makedirs(predictions_dir(id_dir), exist_ok=True)
        add_log_file(os.path.join(outputs_dir(id_dir), "logs", "train.log"))
    barrier()


def _build_trainer_kwargs(config: dict, id_dir: str, hardware: dict | None) -> dict[str, Any]:
    """
    Collect the arguments of the trainer from the recipe.

    Parameters
    ----------
    config : dict
        Content of the recipe.

    id_dir : str
        Run directory.

    hardware : dict or None
        The ``hardware`` block of the recipe.

    Returns
    -------
    dict[str, Any]
        Keyword arguments of the trainer class.
    """
    data = config["data"]
    forcings = data.get("forcings", None)
    trainer_kwargs = (config.get("d4p_trainer", None) or {}).get("kwargs", None) or {}

    return {
        **trainer_kwargs,
        "data": data,
        "dataloader": config["dataloader"],
        "id_dir": id_dir,
        "model_info": config["model_info"],
        "d4dpy": config.get("d4p_pydataset", {}),
        # Only the main process monitors the training.
        "tracker": config.get("tracker", None) if is_main_process() else None,
        "normalizer_info_x": data.get("predictors", {}).get("normalizer", None),
        "normalizer_info_y": data.get("predictands", {}).get("normalizer", None),
        "normalizer_info_f": forcings.get("normalizer", None) if forcings else None,
        "hardware": hardware,
    }


def _check_no_graph(config: dict) -> None:
    """
    Reject recipes that still configure a graph model.

    Parameters
    ----------
    config : dict
        Content of the recipe.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the ``graph`` key has a non-empty value. An absent or empty key
        (e.g. ``graph:`` with no value) is accepted.
    """
    if config.get("graph", None):
        raise ValueError(
            "The 'graph' recipe key is no longer supported: graph models were "
            "removed from deep4production."
        )


def _find_checkpoints(model_dir: str, model_save_name: str) -> list[str]:
    """
    List the checkpoints of a model written by the trainer.

    Parameters
    ----------
    model_dir : str
        Models folder of the run directory.

    model_save_name : str
        The ``saving_params.model_save_name`` of the recipe.

    Returns
    -------
    list[str]
        Sorted file names of the checkpoints found. Empty if the folder does not
        exist or holds no checkpoint of this model.

    Notes
    -----
    Only the names written by the trainer are matched:
    ``<model_save_name>_best.pt``, ``<model_save_name>_epoch<N>.pt`` and
    ``<model_save_name>_step<N>.pt``. Checkpoints of other models (for example
    ``FooBar_best.pt`` for ``Foo``) and the monitoring placeholder
    ``modelPlaceholder_monitor.pt`` are ignored.
    """
    if not os.path.isdir(model_dir):
        return []
    pattern = re.compile(rf"^{re.escape(model_save_name)}_(best|epoch\d+|step\d+)\.pt$")
    return sorted(name for name in os.listdir(model_dir) if pattern.match(name))


def _train(config: dict, id_dir: str, hardware: dict | None) -> None:
    """
    Build the trainer and train the model, unless it is already trained.

    Parameters
    ----------
    config : dict
        Content of the recipe.

    id_dir : str
        Run directory.

    hardware : dict or None
        The ``hardware`` block of the recipe.

    Returns
    -------
    None

    Notes
    -----
    The model counts as already trained when the models folder holds at least
    one checkpoint of ``model_save_name`` (see ``_find_checkpoints``). Training
    still runs when ``overwrite: true`` is set in the recipe, or when
    ``saving_params.resume_checkpoint`` is set (training is resumed).
    """
    saving_params = config["model_info"]["saving_params"]
    model_save_name = saving_params["model_save_name"]
    if (
        not config.get("overwrite", False)
        and saving_params.get("resume_checkpoint", None) is None
    ):
        checkpoints = _find_checkpoints(models_dir(id_dir), model_save_name)
        if checkpoints:
            logger.info(
                "Model %s already trained (checkpoints found in %s: %s). Set "
                "'overwrite: true' to train again or "
                "'saving_params.resume_checkpoint' to resume.",
                model_save_name,
                models_dir(id_dir),
                ", ".join(checkpoints),
            )
            return

    trainer_info = config.get("d4p_trainer", None) or {}
    trainer_class = get_func_from_string(
        trainer_info.get("module", DEFAULT_TRAINER_MODULE),
        trainer_info.get("name", DEFAULT_TRAINER_NAME),
    )
    trainer = trainer_class(**_build_trainer_kwargs(config, id_dir, hardware))
    train_dataset, valid_dataset = trainer.get_pydatasets()
    train_dataloader, valid_dataloader = trainer.get_dataloaders(train_dataset, valid_dataset)
    trainer.train(train_dataloader, valid_dataloader)
