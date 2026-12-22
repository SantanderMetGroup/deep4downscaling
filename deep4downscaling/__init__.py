# SPDX-License-Identifier: MIT

"""
deep4downscaling: dataset creation, training and inference of deep learning models
for statistical downscaling, driven by YAML recipes.

Authors: Jorge Baño-Medina, Jesús Casado
"""

import logging
from importlib.metadata import PackageNotFoundError, version

from . import cli as cli, core as core, deep as deep, utils as utils, viz as viz
from .core import (
    datasets as datasets,
    downscalers as downscalers,
    pydatasets as pydatasets,
    trainers as trainers,
)
from .deep import models as models

try:
    __version__ = version("deep4downscaling")
except PackageNotFoundError:
    __version__ = "0+unknown"

# The library never configures logging; applications call utils.log.setup_logging.
logging.getLogger(__name__).addHandler(logging.NullHandler())
