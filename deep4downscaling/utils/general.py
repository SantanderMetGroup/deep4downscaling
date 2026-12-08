# SPDX-License-Identifier: MIT

"""
General-purpose helpers: dynamic imports from strings, YAML reading, checks of
removed recipe keys and grid regularity detection.

Author: Jorge Baño-Medina
"""

import importlib
from typing import Any

import xarray as xr
import yaml

# Top-level recipe keys that are no longer supported (key -> error message).
_REMOVED_RECIPE_KEYS = {
    "graph": (
        "The 'graph' recipe key is no longer supported: graph models were "
        "removed from deep4downscaling."
    ),
    "unit_conversion": (
        "The 'unit_conversion' recipe key is no longer supported: "
        "deep4downscaling does not convert units."
    ),
    "hardware": (
        "The 'hardware' recipe key is no longer supported: deep4downscaling "
        "trains on one GPU."
    ),
}


def get_func_from_string(
    module_string: str, func_string: str, kwargs: dict | None = None
) -> Any:
    """
    Import a function or class from a module given their names as strings.

    Parameters
    ----------
    module_string : str
        Dotted module path (e.g. ``"numpy"``).

    func_string : str
        Name of the function or class inside the module.

    kwargs : dict, optional
        Keyword arguments to call the function or instantiate the class with.
        If not provided, the function or class itself is returned uncalled.

    Returns
    -------
    Any
        The function or class, or the result of calling it with ``kwargs``.
    """
    module = importlib.import_module(module_string)
    func = getattr(module, func_string)
    return func(**kwargs) if kwargs is not None else func


def read_metadata_from_yaml(yaml_path: str) -> dict:
    """
    Read a YAML file.

    Parameters
    ----------
    yaml_path : str
        Path to the YAML file.

    Returns
    -------
    dict
        Parsed content of the file (``yaml.safe_load``).
    """
    with open(f"{yaml_path}", "r") as f:
        metadata = yaml.safe_load(f)
    return metadata


def check_removed_keys(config: dict) -> None:
    """
    Reject recipes that still use a top-level key that is no longer supported.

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
        If a removed key (``graph``, ``unit_conversion`` or ``hardware``) has
        a non-empty value. The message says why the key was removed.

    Notes
    -----
    An absent or empty key (e.g. ``graph:`` with no value) is accepted, so
    recipes that only kept the key without a value still run. The commands
    ``d4d-train``, ``d4d-downscale`` and ``d4d-explain`` call this function
    right after reading the recipe.
    """
    for key, message in _REMOVED_RECIPE_KEYS.items():
        if config.get(key, None):
            raise ValueError(message)


def is_grid_regular(ds: xr.Dataset) -> bool:
    """
    Determine whether a dataset is defined on a regular grid.

    The dataset is considered regular when at least one data variable (with one
    or more dimensions) has two or more spatial dimensions (``lat``, ``lon``,
    ``x``, ``y``) that are dimensions of the dataset. Otherwise it is considered
    irregular (stations, unstructured grids, ...).

    Parameters
    ----------
    ds : xr.Dataset
        Dataset to check.

    Returns
    -------
    bool
        True if the grid is regular, False otherwise.
    """
    spatial_dims = [d for d in ds.dims if d in ("lat", "lon", "x", "y")]
    if not spatial_dims:
        return False
    data_vars = [v for v in ds.data_vars if ds[v].ndim > 0]
    if not data_vars:
        return False
    for var in data_vars:
        dims = ds[var].dims
        spatial_count = sum(d in spatial_dims for d in dims)
        if spatial_count >= 2:
            return True
    return False
