# SPDX-License-Identifier: MIT

"""
Command-line entry point ``d4d-train``: train a model from a YAML recipe.

Author: Jorge Baño-Medina
"""

import logging
import os
import re
import sys
from typing import Any

import yaml

from deep4downscaling.utils.general import check_removed_keys, get_func_from_string
from deep4downscaling.utils.log import setup_logging, start_run_log
from deep4downscaling.utils.paths import (
    aux_dir,
    models_dir,
    predictions_dir,
    resolve_id_dir,
)

logger = logging.getLogger(__name__)

DEFAULT_TRAINER_MODULE = "deep4downscaling.core.trainers.trainer"
DEFAULT_TRAINER_NAME = "Trainer"


def main() -> None:
    """
    Train a model as described in the recipe given as first command-line argument.

    Returns
    -------
    None

    Notes
    -----
    A recipe with a removed key (``graph``, ``unit_conversion`` or
    ``hardware``) raises a ``ValueError``, see
    ``deep4downscaling.utils.general.check_removed_keys``. Training runs on one
    device, so the command stops when it is started as one of several parallel
    tasks (see ``_check_single_process``).
    """
    setup_logging(level=os.environ.get("D4D_LOG_LEVEL", "INFO"))

    if len(sys.argv) != 2:
        logger.error("Usage: d4d-train path/to/config.yaml")
        sys.exit(1)
    config = _read_config(sys.argv[1])
    check_removed_keys(config)

    _check_single_process()

    id_dir = _resolve_run_dir(config)
    _create_run_dirs(id_dir, sys.argv[1])
    logger.info("d4d train: starting")
    _train(config, id_dir)


def _check_single_process() -> None:
    """
    Stop when the command is one of several tasks of a parallel launch.

    Returns
    -------
    None

    Raises
    ------
    RuntimeError
        If the launcher gave this process a rank above 0 (``SLURM_PROCID`` of
        ``srun`` or ``RANK`` of ``torchrun``).

    Notes
    -----
    deep4downscaling trains on one device. Several tasks of the same recipe
    would be independent trainings writing to the same run directory, so only
    the first task is allowed to run.
    """
    for variable in ("SLURM_PROCID", "RANK"):
        if int(os.environ.get(variable, 0)) > 0:
            raise RuntimeError(
                "deep4downscaling trains on one GPU, but this process is task "
                f"{os.environ[variable]} of a parallel launch ({variable}). "
                "Launch d4d-train as a single task."
            )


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


def _create_run_dirs(id_dir: str, recipe_file: str) -> None:
    """
    Create the output folders of the run and start its log file
    ``outputs/logs/train_<YYYYmmdd-HHMMSS>.log``.

    Parameters
    ----------
    id_dir : str
        Run directory.

    recipe_file : str
        Path of the YAML recipe, written to the header of the log file.

    Returns
    -------
    None
    """
    os.makedirs(models_dir(id_dir), exist_ok=True)
    os.makedirs(aux_dir(id_dir), exist_ok=True)
    os.makedirs(predictions_dir(id_dir), exist_ok=True)
    start_run_log(id_dir, "train", recipe_file)


def _build_trainer_kwargs(config: dict, id_dir: str) -> dict[str, Any]:
    """
    Collect the arguments of the trainer from the recipe.

    Parameters
    ----------
    config : dict
        Content of the recipe.

    id_dir : str
        Run directory.

    Returns
    -------
    dict[str, Any]
        Keyword arguments of the trainer class.
    """
    data = config["data"]
    forcings = data.get("forcings", None)
    trainer_kwargs = (config.get("d4d_trainer", None) or {}).get("kwargs", None) or {}

    return {
        **trainer_kwargs,
        "data": data,
        "dataloader": config["dataloader"],
        "id_dir": id_dir,
        "model_info": config["model_info"],
        "d4dpy": config.get("d4d_pydataset", {}),
        "tracker": config.get("tracker", None),
        "normalizer_info_x": data.get("predictors", {}).get("normalizer", None),
        "normalizer_info_y": data.get("predictands", {}).get("normalizer", None),
        "normalizer_info_f": forcings.get("normalizer", None) if forcings else None,
    }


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
    ``<model_save_name>_last.pt``, ``<model_save_name>_best.pt``,
    ``<model_save_name>_epoch<N>.pt`` and ``<model_save_name>_step<N>.pt``.
    Checkpoints of other models (for example ``FooBar_best.pt`` for ``Foo``)
    and the monitoring placeholder ``modelPlaceholder_monitor.pt`` are ignored.
    """
    if not os.path.isdir(model_dir):
        return []
    pattern = re.compile(rf"^{re.escape(model_save_name)}_(last|best|epoch\d+|step\d+)\.pt$")
    return sorted(name for name in os.listdir(model_dir) if pattern.match(name))


def _train(config: dict, id_dir: str) -> None:
    """
    Build the trainer and train the model, unless it is already trained.

    Parameters
    ----------
    config : dict
        Content of the recipe.

    id_dir : str
        Run directory.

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

    trainer_info = config.get("d4d_trainer", None) or {}
    trainer_class = get_func_from_string(
        trainer_info.get("module", DEFAULT_TRAINER_MODULE),
        trainer_info.get("name", DEFAULT_TRAINER_NAME),
    )
    trainer = trainer_class(**_build_trainer_kwargs(config, id_dir))
    train_dataset, valid_dataset = trainer.get_pydatasets()
    train_dataloader, valid_dataloader = trainer.get_dataloaders(train_dataset, valid_dataset)
    trainer.train(train_dataloader, valid_dataloader)
