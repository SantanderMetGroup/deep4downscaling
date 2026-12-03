# SPDX-License-Identifier: MIT

"""
Invertible element-wise operators applied to the data before normalization.

Each operator takes an array and a ``back`` flag: ``back=False`` applies the
forward transform and ``back=True`` its inverse. Operators are referenced by
name from the recipes (e.g. ``log1p``, ``cubic``, ``sqrt``).

Author: Jorge Baño-Medina
"""

import numpy as np


def log1p(array: np.ndarray, back: bool = False) -> np.ndarray:
    """
    Apply ``log(1 + x)`` or its inverse ``exp(x) - 1``.

    Parameters
    ----------
    array : np.ndarray
        Data to transform.

    back : bool, optional
        If True, apply the inverse transform ``exp(x) - 1``. By default False.

    Returns
    -------
    np.ndarray
        The transformed data.
    """
    return np.expm1(array) if back else np.log1p(array)


def cubic(array: np.ndarray, back: bool = False) -> np.ndarray:
    """
    Apply the cube ``x ** 3`` or its inverse, the cube root ``x ** (1 / 3)``.

    Parameters
    ----------
    array : np.ndarray
        Data to transform.

    back : bool, optional
        If True, apply the inverse transform ``x ** (1 / 3)``. By default False.

    Returns
    -------
    np.ndarray
        The transformed data.

    Notes
    -----
    The inverse uses ``x ** (1 / 3)``, which returns NaN for negative floating
    point values (it is not ``np.cbrt``).
    """
    return array ** (1 / 3) if back else array ** (3)


def sqrt(array: np.ndarray, back: bool = False) -> np.ndarray:
    """
    Apply the square root ``sqrt(x)`` or its inverse ``x ** 2``.

    Used e.g. for precipitation preprocessing in Addison et al. (2024): the square
    root reduces skewness. The inverse clips negatives to 0 before squaring, since
    a diffusion sampler can produce small negative values that would otherwise
    become spurious positive precipitation after squaring.

    Parameters
    ----------
    array : np.ndarray
        Data to transform.

    back : bool, optional
        If True, apply the inverse transform ``clip(x, 0, None) ** 2``. By default
        False.

    Returns
    -------
    np.ndarray
        The transformed data.
    """
    if back:
        return np.clip(array, 0.0, None) ** 2
    return np.sqrt(array)
