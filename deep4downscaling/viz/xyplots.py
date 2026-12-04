# SPDX-License-Identifier: MIT

"""
Line plots of power spectral densities (PSD), temporal or spatial, of one or
more fields.

Author: Jorge Baño-Medina
"""

import matplotlib.pyplot as plt
import xarray as xr
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from deep4downscaling.utils.general import get_func_from_string


def plot_psd(
    data: list[xr.DataArray],
    compute_psd_func: str,
    compute_psd_kwargs: dict | None = None,
    loglog: bool = True,
    ax: Axes | None = None,
    title: str | None = None,
    labels: list[str] | None = None,
    colors: list[str] | None = None,
) -> Figure:
    """
    Plot the power spectral density of several fields in one figure.

    The PSD of each field is computed with a function of
    ``deep4downscaling.utils.diagnostics`` and averaged over every dimension
    other than ``freq`` or ``wavenumber`` before plotting.

    Parameters
    ----------
    data : list[xr.DataArray]
        Fields to compute the PSD on.

    compute_psd_func : str
        Name of the PSD function in ``deep4downscaling.utils.diagnostics``, e.g.
        ``"power_spectral_density"`` or
        ``"radially_averaged_power_spectral_density"``. It is called as
        ``func(da=field, **compute_psd_kwargs)`` and must return a DataArray
        with a ``freq`` or ``wavenumber`` dimension.

    compute_psd_kwargs : dict, optional
        Extra keyword arguments of the PSD function. By default None (no extra
        arguments).

    loglog : bool, optional
        If True, use logarithmic x and y axes. By default True.

    ax : matplotlib.axes.Axes, optional
        Axes to plot on. By default None, which creates a new figure of size
        ``(7, 4)``.

    title : str, optional
        Title of the plot. By default None (no title).

    labels : list[str], optional
        Legend label of each field. By default None, which uses ``["PSD"]``
        (enough for a single field only).

    colors : list[str], optional
        Line colour of each field. By default None, which uses ``["blue"]``
        (enough for a single field only).

    Returns
    -------
    matplotlib.figure.Figure
        The figure that holds the plot.
    """
    if compute_psd_kwargs is None:
        compute_psd_kwargs = {}
    if colors is None:
        colors = ["blue"]
    if labels is None:
        labels = ["PSD"]

    psd_func = get_func_from_string(
        module_string="deep4downscaling.utils.diagnostics", func_string=compute_psd_func
    )

    psd_list = []
    for da in data:
        aux = psd_func(da=da, **compute_psd_kwargs)
        dim_avg = [d for d in aux.dims if d not in ["freq", "wavenumber"]]
        if len(dim_avg) > 0:
            aux = aux.mean(dim=dim_avg)
        psd_list.append(aux)

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))

    for i, psd in enumerate(psd_list):
        if "freq" in psd.dims:
            x_vals = psd["freq"].values
            x_label = "Frequency"
        elif "wavenumber" in psd.dims:
            x_vals = psd["wavenumber"].values
            x_label = "Wavenumber"
        y = psd.values
        ax.plot(x_vals, y, label=labels[i], color=colors[i])

    if loglog:
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.set_xlabel(x_label)
    ax.set_ylabel("Power Spectral Density")
    if title is not None:
        ax.set_title(title)
    ax.grid(True, which="both", ls="--", alpha=0.5)
    ax.legend()

    return ax.figure


def plot_psd_spatial(
    data: list[xr.DataArray], reshape_spatial_dims: list[int] | tuple[int, int]
) -> Figure:
    """
    Plot the radially averaged spatial PSD of a target and a prediction.

    Parameters
    ----------
    data : list[xr.DataArray]
        Target and prediction, in this order.

    reshape_spatial_dims : list[int] or tuple[int, int]
        Grid shape ``(nx, ny)`` passed to
        ``radially_averaged_power_spectral_density`` in
        ``deep4downscaling.utils.diagnostics`` to reshape the gridpoint dimension
        into a 2D grid.

    Returns
    -------
    matplotlib.figure.Figure
        The figure with the two PSD curves on log-log axes.
    """
    return plot_psd(
        data=data,
        compute_psd_func="radially_averaged_power_spectral_density",
        compute_psd_kwargs={"reshape_spatial_dims": reshape_spatial_dims},
        loglog=True,
        ax=None,
        title=None,
        labels=["target", "prediction"],
        colors=["blue", "orange"],
    )


def plot_psd_temporal(data: list[xr.DataArray]) -> Figure:
    """
    Plot the temporal PSD of a target and a prediction.

    Parameters
    ----------
    data : list[xr.DataArray]
        Target and prediction, in this order.

    Returns
    -------
    matplotlib.figure.Figure
        The figure with the two PSD curves on log-log axes.
    """
    return plot_psd(
        data=data,
        compute_psd_func="power_spectral_density",
        loglog=True,
        ax=None,
        title=None,
        labels=["target", "prediction"],
        colors=["blue", "orange"],
    )
