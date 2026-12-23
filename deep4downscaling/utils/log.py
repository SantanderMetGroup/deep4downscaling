# SPDX-License-Identifier: MIT

"""
Logging configuration of deep4downscaling.

The library uses the standard ``logging`` module. Every module creates its own
logger with ``logging.getLogger(__name__)`` and never configures handlers. The
command-line entry points call ``setup_logging`` once to send the records of the
``deep4downscaling`` logger to the terminal and, optionally, to a file.

Author: Jorge Baño-Medina
"""

import logging
import os
import socket
import sys
from datetime import datetime

from deep4downscaling.utils.paths import logs_dir

PACKAGE_LOGGER = "deep4downscaling"
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(level: str | int = "INFO", log_file: str | None = None) -> logging.Logger:
    """
    Configure the ``deep4downscaling`` logger. Calling it again replaces the
    handlers installed by a previous call, so it is safe to call more than once.

    Parameters
    ----------
    level : str or int, optional
        Minimum level of the records shown: ``"DEBUG"``, ``"INFO"``,
        ``"WARNING"`` or ``"ERROR"``. By default ``"INFO"``.

    log_file : str, optional
        Path of a file that also receives the records. Its folder is created if
        needed. By default None, which logs to the terminal only.

    Returns
    -------
    logging.Logger
        The configured ``deep4downscaling`` logger.
    """
    package_logger = logging.getLogger(PACKAGE_LOGGER)
    package_logger.setLevel(level)
    package_logger.propagate = False

    for handler in list(package_logger.handlers):
        package_logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=DATE_FORMAT)

    stream_handler = logging.StreamHandler(sys.stderr)
    stream_handler.setFormatter(formatter)
    package_logger.addHandler(stream_handler)

    if log_file is not None:
        add_log_file(log_file)

    return package_logger


def add_log_file(log_file: str) -> None:
    """
    Also write the records of the ``deep4downscaling`` logger to a file.

    Parameters
    ----------
    log_file : str
        Path of the log file. Its folder is created if needed and new records
        are appended to the file.

    Returns
    -------
    None
    """
    folder = os.path.dirname(os.path.abspath(log_file))
    os.makedirs(folder, exist_ok=True)

    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(logging.Formatter(fmt=LOG_FORMAT, datefmt=DATE_FORMAT))
    logging.getLogger(PACKAGE_LOGGER).addHandler(file_handler)


def start_run_log(id_dir: str, command: str, recipe_file: str) -> str:
    """
    Write the records of one command run to a new file of the run directory.

    The file is ``id_dir/outputs/logs/<command>_<YYYYmmdd-HHMMSS>.log``, named
    after the local time at which the run starts. If a file with that name
    already exists (two runs started in the same second), ``_2``, ``_3``, ...
    is added, so an earlier log is never added to or overwritten. The first
    records of the file say what produced it.

    Parameters
    ----------
    id_dir : str
        Run directory.

    command : str
        Name of the command, used as prefix of the file name: ``"train"``,
        ``"downscale"`` or ``"explain"``.

    recipe_file : str
        Path of the YAML recipe of the run, written to the header.

    Returns
    -------
    str
        Path of the new log file.
    """
    # Imported here: the package __init__ imports the utils subpackage.
    from deep4downscaling import __version__

    folder = logs_dir(id_dir)
    os.makedirs(folder, exist_ok=True)

    stem = f"{command}_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    log_file = os.path.join(folder, f"{stem}.log")
    suffix = 2
    while os.path.exists(log_file):
        log_file = os.path.join(folder, f"{stem}_{suffix}.log")
        suffix += 1

    add_log_file(log_file)

    logger = logging.getLogger(PACKAGE_LOGGER)
    logger.info("d4d %s: deep4downscaling %s", command, __version__)
    logger.info("Recipe: %s", os.path.abspath(recipe_file))
    logger.info("Host: %s", socket.gethostname())
    slurm_job_id = os.environ.get("SLURM_JOB_ID")
    if slurm_job_id:
        logger.info("SLURM job: %s", slurm_job_id)
    logger.info("Log file: %s", log_file)
    return log_file
