# SPDX-License-Identifier: MIT

"""
Downscalers: inference with trained deep4downscaling models.

Each module provides a downscaler class that loads a checkpoint, predicts the
requested dates and writes the predictions. Recipes select them by module and
class name (``d4d_downscaler``).

Author: Jorge Baño-Medina
"""
