# SPDX-License-Identifier: MIT

"""
Diffusion model wrappers (EDM preconditioning) and patch-based diffusion utilities.

Recipes keep referencing the modules directly (for example
``module: deep4downscaling.deep.models.diffusion.edm_precond``,
``name: build_edm_model``).

Author: Jorge Baño-Medina
"""

from deep4downscaling.deep.models.diffusion.edm_precond import (
    EDMPrecond,
    build_edm_model,
)
from deep4downscaling.deep.models.diffusion.patching import (
    GridPatching2D,
    RandomPatching2D,
    assemble_cond_patches,
    build_grid_patcher,
    build_spatial_pe,
    build_train_patcher,
    run_regressor_patched,
    validate_patch_shape,
    validate_patched_cond_high,
)

__all__ = [
    "EDMPrecond",
    "build_edm_model",
    "GridPatching2D",
    "RandomPatching2D",
    "assemble_cond_patches",
    "build_grid_patcher",
    "build_spatial_pe",
    "build_train_patcher",
    "run_regressor_patched",
    "validate_patch_shape",
    "validate_patched_cond_high",
]
