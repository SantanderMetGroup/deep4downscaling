# SPDX-License-Identifier: MIT

"""
Plotting functions of deep4downscaling: maps of gridpoint fields and power
spectral density curves. They return matplotlib figures and are used by the
training tracker and the tutorials.

The functions are imported from their submodules on first access (PEP 562),
so that ``import deep4downscaling`` does not load matplotlib or cartopy.

Authors: Jorge Baño-Medina, Jesús Casado
"""

import importlib
from typing import Any

__all__ = [
    "plot_date_from_1D_spatial_field",
    "plot_date_multivar_from_1D_spatial_field",
    "plot_psd",
    "plot_psd_spatial",
    "plot_psd_temporal",
]

# Submodule that defines each public function.
_SUBMODULES = {
    "plot_date_from_1D_spatial_field": "deep4downscaling.viz.spatial",
    "plot_date_multivar_from_1D_spatial_field": "deep4downscaling.viz.spatial",
    "plot_psd": "deep4downscaling.viz.xyplots",
    "plot_psd_spatial": "deep4downscaling.viz.xyplots",
    "plot_psd_temporal": "deep4downscaling.viz.xyplots",
}


def __getattr__(name: str) -> Any:
    """
    Import a public plotting function from its submodule on first access.

    Parameters
    ----------
    name : str
        Attribute requested on the package.

    Returns
    -------
    Any
        The requested function. It is cached in the package namespace, so this
        hook only runs once per name.

    Raises
    ------
    AttributeError
        If ``name`` is not a public function of the package.
    """
    if name not in _SUBMODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(_SUBMODULES[name])
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """
    List the public names of the package.

    Returns
    -------
    list of str
        The names in ``__all__``.
    """
    return list(__all__)
