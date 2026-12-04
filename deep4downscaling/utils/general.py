# SPDX-License-Identifier: MIT

"""
General-purpose helpers: dynamic imports from strings, YAML reading, checks of
removed recipe keys and grid regularity detection.

Author: Jorge Baño-Medina
"""

import importlib
import warnings
from typing import Any

import xarray as xr
import yaml

_PKG = "deep4downscaling"
# Name of the package before it became deep4downscaling v2.
_OLD_PKG = "deep4production"

# Modules renamed in the clean-up of the public API (old path -> new path).
_LEGACY_MODULES = {
    f"{_PKG}.deep.models.cnn.DeepESD": f"{_PKG}.deep.models.cnn.deepesd",
    f"{_PKG}.deep.models.unet.abad_unet": f"{_PKG}.deep.models.unet.unet",
    f"{_PKG}.core.trainers.trainer_deepesd": f"{_PKG}.core.trainers.trainer_ensemble",
}

# Classes renamed in the clean-up of the public API ((old module, old name) -> new name).
_LEGACY_NAMES = {
    (f"{_PKG}.core.datasets.dataset", "dataset"): "DatasetWriter",
    (f"{_PKG}.core.pydatasets.pydataset", "pydataset"): "PyDataset",
    (f"{_PKG}.core.pydatasets.pydataset_resdiff", "pydataset_custom"): "ResDiffPyDataset",
    (f"{_PKG}.core.trainers.trainer", "trainer"): "Trainer",
    (f"{_PKG}.core.trainers.trainer_deepesd", "trainer_custom"): "EnsembleTrainer",
    (f"{_PKG}.core.trainers.trainer_deepesd", "DeepESDTrainer"): "EnsembleTrainer",
    (f"{_PKG}.core.trainers.trainer_song_unet_det", "trainer_custom"): "SongUNetDetTrainer",
    (f"{_PKG}.core.trainers.trainer_cpmgem", "trainer_custom"): "CPMGEMTrainer",
    (f"{_PKG}.core.trainers.trainer_resdiff", "trainer_custom"): "ResDiffTrainer",
    (f"{_PKG}.core.downscalers.downscaler", "downscaler"): "Downscaler",
    (f"{_PKG}.core.downscalers.downscaler_song_unet_det", "downscaler_custom"): "SongUNetDetDownscaler",
    (f"{_PKG}.core.downscalers.downscaler_cpmgem", "downscaler_custom"): "CPMGEMDownscaler",
    (f"{_PKG}.core.downscalers.downscaler_resdiff", "downscaler_custom"): "ResDiffDownscaler",
    (f"{_PKG}.deep.models.unet.abad_unet", "abad_unet"): "UNet",
}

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
}
# Recipe keys of deep4production: an old key would be ignored without notice
# (the recipe would run with the default class), so it is rejected instead.
_REMOVED_RECIPE_KEYS.update({
    f"d4p_{block}": f"The 'd4p_{block}' recipe key was renamed to 'd4d_{block}'."
    for block in ("trainer", "pydataset", "downscaler", "explainer")
})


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
    module_string, func_string = _resolve_legacy_name(module_string, func_string)
    module = importlib.import_module(module_string)
    func = getattr(module, func_string)
    return func(**kwargs) if kwargs is not None else func


def _resolve_legacy_name(module_string: str, func_string: str) -> tuple[str, str]:
    """
    Translate a module and name used before the renaming of the public API.

    Parameters
    ----------
    module_string : str
        Dotted module path, possibly an old one.

    func_string : str
        Name of the function or class, possibly an old one.

    Returns
    -------
    tuple[str, str]
        Current module path and name. Unknown names are returned unchanged.

    Notes
    -----
    Old names keep working so that existing recipes and checkpoints, which store
    the module and class of the model, can still be used. A ``FutureWarning``
    is raised when an old name is found. Module paths of the former package
    name (``deep4production``) are translated first.
    """
    new_module = module_string
    if new_module == _OLD_PKG or new_module.startswith(f"{_OLD_PKG}."):
        new_module = _PKG + new_module[len(_OLD_PKG):]
    new_name = _LEGACY_NAMES.get((new_module, func_string), func_string)
    new_module = _LEGACY_MODULES.get(new_module, new_module)
    if (new_module, new_name) != (module_string, func_string):
        warnings.warn(
            f"'{module_string}.{func_string}' was renamed to "
            f"'{new_module}.{new_name}'. Update your recipe; the old name will "
            "stop working in a future version.",
            FutureWarning,
            stacklevel=3,
        )
    return new_module, new_name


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
        If a removed key (``graph``, ``unit_conversion`` or one of the
        ``d4p_*`` keys of deep4production) has a non-empty value. The message
        says why the key was removed or what its new name is.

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
