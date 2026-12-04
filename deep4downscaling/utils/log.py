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
import sys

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
