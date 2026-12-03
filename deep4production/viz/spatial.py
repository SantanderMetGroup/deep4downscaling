# SPDX-License-Identifier: MIT

"""
Map plots of fields defined on a list of gridpoints (1D spatial dimension).

The fields are drawn as coloured scatter points on cartopy maps, optionally with
an extra panel that shows the difference between the second and the first field.

Author: Jorge Baño-Medina
"""

import math

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure


def plot_date_from_1D_spatial_field(
    data: list[xr.DataArray],
    set_extent: bool | list[float] | None,
    central_longitude: float = 0,
    date: str | np.datetime64 | None = None,
    time_index: int | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str = "YlGnBu",
    titles: list[str] | None = None,
    suptitle: str = "",
    figsize: tuple[float, float] = (10, 8),
    cbar_label: str = "Value",
    diff: bool = False,
    vminDiff: float | None = None,
    vmaxDiff: float | None = None,
    cmapDiff: str = "RdBu_r",
) -> Figure:
    """
    Plot several fields defined on gridpoints (lat/lon points) on maps, one panel
    per field, optionally followed by a panel with their difference.

    All fields are shown at the same time step and share one horizontal colour
    bar. Each panel is annotated with the spatial mean of the field shown.

    Parameters
    ----------
    data : list[xr.DataArray]
        Fields to plot. Each one has dimensions ``('time', 'point')`` (or only
        ``'point'``) and the coordinates ``lat`` and ``lon``.

    set_extent : bool or list[float] or None
        Currently not used.

    central_longitude : float, optional
        Currently not used. By default 0.

    date : str or np.datetime64, optional
        Date to plot, selected with ``.sel(time=date)``. Takes precedence over
        ``time_index``. By default None.

    time_index : int, optional
        Index of the time step to plot when ``date`` is not given. If neither
        ``date`` nor ``time_index`` is given, the first time step is plotted.
        By default None.

    vmin : float, optional
        Lower limit of the colour scale of the fields. By default None
        (matplotlib chooses it for each panel).

    vmax : float, optional
        Upper limit of the colour scale of the fields. By default None.

    cmap : str, optional
        Colour map of the fields. By default ``"YlGnBu"``.

    titles : list[str], optional
        Title of each field panel. By default None, which uses
        ``"Field 1"``, ``"Field 2"``, ...

    suptitle : str, optional
        Title of the figure. By default ``""``, which uses the plotted date
        (``YYYY-MM-DD``) when the fields have a ``time`` coordinate.

    figsize : tuple[float, float], optional
        Size of the figure in inches. By default ``(10, 8)``.

    cbar_label : str, optional
        Label of the shared colour bar. By default ``"Value"``.

    diff : bool, optional
        If True, add a panel with the difference ``data[1] - data[0]`` and its
        own colour bar. Requires at least two fields. By default False.

    vminDiff : float, optional
        Lower limit of the colour scale of the difference panel. By default
        None, which uses the 2nd percentile of the difference.

    vmaxDiff : float, optional
        Upper limit of the colour scale of the difference panel. By default
        None, which uses the 98th percentile of the difference.

    cmapDiff : str, optional
        Colour map of the difference panel. By default ``"RdBu_r"``.

    Returns
    -------
    matplotlib.figure.Figure
        The figure with the maps.

    Notes
    -----
    The panels are laid out in rows of at most three columns, plus one extra
    column when ``diff`` is True. The difference panel uses the coordinates of
    the last field in ``data``.
    """
    proj = ccrs.PlateCarree()
    n = len(data)
    ncols = min(n, 3)
    nrows = math.ceil(n / 3)
    extra_cols = 1 if diff else 0

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols + extra_cols,
        figsize=figsize,
        subplot_kw={"projection": proj},
        squeeze=False,
    )
    axes = axes.flatten()

    target_time = np.datetime64(date) if date is not None else None

    # The date of the plotted time step is the title unless the user gave one
    main_title = suptitle

    selected_fields = []
    for i, da in enumerate(data):
        da_sel, t_str = _select_time(da, target_time, time_index)
        if t_str is not None and main_title == "":
            main_title = t_str

        lat = da_sel["lat"].values
        lon = da_sel["lon"].values
        vals = da_sel.values
        selected_fields.append(vals)

        _draw_points_panel(
            ax=axes[i],
            lon=lon,
            lat=lat,
            values=vals,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            title=titles[i] if titles is not None else f"Field {i+1}",
        )

    cbar = fig.colorbar(
        axes[0].collections[0],
        ax=axes[:n],
        orientation="horizontal",
        fraction=0.03,
        pad=0.04,
    )
    cbar.set_label(cbar_label)

    if diff:
        _draw_difference_panel(
            fig=fig,
            ax=axes[n],
            n_fields=n,
            selected_fields=selected_fields,
            lon=da_sel["lon"].values,
            lat=da_sel["lat"].values,
            vmin=vminDiff,
            vmax=vmaxDiff,
            cmap=cmapDiff,
        )

    fig.suptitle(main_title, fontsize=15)

    return fig


def _select_time(
    da: xr.DataArray,
    target_time: np.datetime64 | None,
    time_index: int | None,
) -> tuple[xr.DataArray, str | None]:
    """
    Select one time step of a field.

    Parameters
    ----------
    da : xr.DataArray
        Field to select from.

    target_time : np.datetime64 or None
        Date to select with ``.sel``. Takes precedence over ``time_index``.

    time_index : int or None
        Index to select with ``.isel`` when ``target_time`` is None. If both are
        None, the first time step is selected.

    Returns
    -------
    xr.DataArray
        The selected field, or ``da`` unchanged if it has no ``time``
        coordinate.

    str or None
        The selected date as ``YYYY-MM-DD``, or None if ``da`` has no ``time``
        coordinate.
    """
    if "time" not in da.coords:
        return da, None

    if target_time is not None:
        da_sel = da.sel(time=target_time)
        t_str = str(da_sel.time.values)[:10]
    elif time_index is not None:
        da_sel = da.isel(time=time_index)
        t_str = str(da.time.values[time_index])[:10]
    else:
        da_sel = da.isel(time=0)
        t_str = str(da.time.values[0])[:10]

    return da_sel, t_str


def _draw_points_panel(
    ax: Axes,
    lon: np.ndarray,
    lat: np.ndarray,
    values: np.ndarray,
    cmap: str,
    vmin: float | None,
    vmax: float | None,
    title: str,
) -> PathCollection:
    """
    Draw a field as coloured points on a map panel, with coastlines, borders,
    a title and the spatial mean in the upper-left corner.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Cartopy axes to draw on.

    lon : np.ndarray
        Longitudes of the points.

    lat : np.ndarray
        Latitudes of the points.

    values : np.ndarray
        Values of the field at the points.

    cmap : str
        Colour map.

    vmin : float or None
        Lower limit of the colour scale.

    vmax : float or None
        Upper limit of the colour scale.

    title : str
        Title of the panel.

    Returns
    -------
    matplotlib.collections.PathCollection
        The scatter plot, to be used for a colour bar.
    """
    scatter = ax.scatter(
        lon,
        lat,
        c=values,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        s=12,
        transform=ccrs.PlateCarree(),
    )

    ax.coastlines(resolution="10m")
    ax.add_feature(cfeature.BORDERS, linestyle=":")
    ax.set_title(title)

    ax.text(
        0.02,
        0.95,
        f"Mean: {np.nanmean(values):.2f}",
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=dict(facecolor="white", alpha=0.7, edgecolor="black", boxstyle="round"),
    )

    return scatter


def _draw_difference_panel(
    fig: Figure,
    ax: Axes,
    n_fields: int,
    selected_fields: list[np.ndarray],
    lon: np.ndarray,
    lat: np.ndarray,
    vmin: float | None,
    vmax: float | None,
    cmap: str,
) -> None:
    """
    Draw the difference between the second and the first field, with its own
    horizontal colour bar.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure that holds ``ax``, used to add the colour bar.

    ax : matplotlib.axes.Axes
        Cartopy axes to draw on.

    n_fields : int
        Number of fields plotted. Must be at least 2.

    selected_fields : list[np.ndarray]
        Values of the plotted fields at the selected time step.

    lon : np.ndarray
        Longitudes of the points.

    lat : np.ndarray
        Latitudes of the points.

    vmin : float or None
        Lower limit of the colour scale. If None, the 2nd percentile of the
        difference is used.

    vmax : float or None
        Upper limit of the colour scale. If None, the 98th percentile of the
        difference is used.

    cmap : str
        Colour map.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If fewer than two fields were plotted.
    """
    if n_fields < 2:
        raise ValueError("diff=True but fewer than 2 fields were provided")

    vals_ref = selected_fields[0]
    vals_diff = selected_fields[1] - vals_ref

    if vmin is None:
        vmin = np.nanpercentile(vals_diff, 2)
    if vmax is None:
        vmax = np.nanpercentile(vals_diff, 98)

    scatter = _draw_points_panel(
        ax=ax,
        lon=lon,
        lat=lat,
        values=vals_diff,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        title="Difference: Field 2 - Field 1",
    )

    cbar = fig.colorbar(
        scatter, ax=ax, fraction=0.03, pad=0.04, orientation="horizontal"
    )
    cbar.set_label("Difference")
