# SPDX-License-Identifier: MIT

"""
Per-sample preprocessing shared by the PyTorch datasets and the downscalers:
resolution of the per-channel operator callables and reading of one sample
from the stores, with operators and optional reshape to 2D.

Normalization is not applied here; it runs on the device (trainer, downscaler)
or through the CPU-side normalizers of the datasets.

Author: Jorge Baño-Medina
"""

from collections.abc import Callable
from typing import Any

import numpy as np

from deep4downscaling.utils.general import get_func_from_string


def build_operator_pipeline(
    operator_info: dict | None, vars: list[str]
) -> list[Callable | None] | None:
    """
    Resolve the per-channel operator callables once.

    Parameters
    ----------
    operator_info : dict or None
        Operator configuration, ``{"module": ..., "operator_func_per_variable":
        {var: name or None}}``, as built by ``PyDataset.get_data_info`` and
        stored in the checkpoint metadata. None means no operators.

    vars : list of str
        Variables of the block, in channel order.

    Returns
    -------
    list of callable or None, or None
        One entry per channel (None for channels without operator), or None
        when ``operator_info`` is None.
    """
    if operator_info is None:
        return None
    ops = []
    for var in vars:
        name = operator_info["operator_func_per_variable"].get(var)
        if name is None:
            ops.append(None)
        else:
            ops.append(get_func_from_string(operator_info["module"], name))
    return ops


def read_sample(
    date: Any,
    data: list,
    idx_vars: list[int],
    sample_map: dict,
    ops: list[Callable | None] | None = None,
    transform_to_2D: bool | None = False,
    H: int | None = None,
    W: int | None = None,
) -> np.ndarray:
    """
    Read one sample, apply the per-channel operators and optionally reshape it
    to 2D.

    Parameters
    ----------
    date : Any
        Date key of the sample in ``sample_map``.

    data : list
        Per-store data of shape ``(T, C, G)`` (Zarr arrays or in-memory
        arrays).

    idx_vars : list of int
        Channel indices to extract.

    sample_map : dict
        Maps ``date`` to ``(store index, time index)``.

    ops : list of callable or None, optional
        Per-channel operators built by ``build_operator_pipeline``; None
        entries are skipped. By default None (no operators).

    transform_to_2D : bool, optional
        Whether to reshape from ``(C, H*W)`` to ``(C, H, W)``. By default
        False.

    H : int, optional
        Height of the grid, used when ``transform_to_2D`` is True. By default
        None.

    W : int, optional
        Width of the grid, used when ``transform_to_2D`` is True. By default
        None.

    Returns
    -------
    np.ndarray
        Sample of shape ``(C, G)`` or ``(C, H, W)``.

    Notes
    -----
    The operators are applied in place on ``data[i][j][idx_vars]``. Indexing
    with a list of channels returns a new array, so the stores are not
    modified. The dtype of the stores is kept.
    """
    i, j = sample_map[date]
    x = data[i][j][idx_vars]  # (C, G)
    if ops is not None:
        for c, fn in enumerate(ops):
            if fn is not None:
                x[c, :] = fn(x[c, :])
    if transform_to_2D:
        C, G = x.shape
        # (C, G) -> (C, H, W)
        x = x.reshape(C, H, W)
    return x
