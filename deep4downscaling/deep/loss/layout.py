# SPDX-License-Identifier: MIT

"""
Check of the tensor layout that the loss functions receive.

Inside the library the predictand is always flat: ``(B, V, GP)``, with V
variables and GP gridpoints (GP = H * W for a gridded predictand).

Author: Jose González-Abad
"""

import torch


def check_layout(tensor: torch.Tensor, layout: str, name: str) -> None:
    """
    Check that a tensor has as many dimensions as a layout.

    Parameters
    ----------
    tensor : torch.Tensor
        Tensor to check.

    layout : str
        Expected layout, written as in the docstrings, e.g. ``"(B, V, GP)"``.

    name : str
        Name of the tensor in the error message, e.g. ``"target"``.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the number of dimensions of the tensor differs from the layout's.
    """
    num_dims = layout.count(",") + 1
    if tensor.ndim != num_dims:
        raise ValueError(
            f"The {name} must have layout {layout}, got shape {tuple(tensor.shape)}. "
            "Gridded fields are flattened to GP = H * W gridpoints."
        )
