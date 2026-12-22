# SPDX-License-Identifier: MIT

"""
Map plots of fields defined on a list of gridpoints (1D spatial dimension).

The fields are drawn as coloured scatter points on cartopy maps, optionally with
an extra panel that shows the difference between the second and the first field.
``plot_date_multivar_from_1D_spatial_field`` puts several variables in one
figure, one row each.

Authors: Jorge Baño-Medina, Jesús Casado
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
    figsize: tuple[float, float] | None = None,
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
        Lower limit of the colour scale of the fields. By default None, which
        uses the minimum over all fields, so every panel shares one scale.

    vmax : float, optional
        Upper limit of the colour scale of the fields. By default None, which
        uses the maximum over all fields.

    cmap : str, optional
        Colour map of the fields. By default ``"YlGnBu"``.

    titles : list[str], optional
        Title of each field panel. By default None, which uses
        ``"Field 1"``, ``"Field 2"``, ...

    suptitle : str, optional
        Title of the figure. By default ``""``, which uses the plotted date
        (``YYYY-MM-DD``) when the fields have a ``time`` coordinate.

    figsize : tuple[float, float], optional
        Size of the figure in inches. By default None, which sizes it from the
        lon/lat extent of the domain (about 5 inches wide per panel).

    cbar_label : str, optional
        Label of the shared colour bar. By default ``"Value"``.

    diff : bool, optional
        If True, add a panel with the difference ``data[1] - data[0]`` and its
        own colour bar. Requires at least two fields. By default False.

    vminDiff : float, optional
        Lower limit of the colour scale of the difference panel. By default
        None: if ``vmaxDiff`` is also None the scale is symmetric around 0,
        ``±max(|p2|, |p98|)`` of the difference; otherwise the 2nd percentile.

    vmaxDiff : float, optional
        Upper limit of the colour scale of the difference panel. By default
        None (see ``vminDiff``); otherwise the 98th percentile.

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
    the last field in ``data``. Points are drawn as squares sized to the mean
    grid spacing, so neighbouring points touch without overlapping much.
    """
    proj = ccrs.PlateCarree()
    n = len(data)
    ncols = min(n, 3)
    nrows = math.ceil(n / 3)
    extra_cols = 1 if diff else 0
    total_cols = ncols + extra_cols

    lon_ref = np.asarray(data[0]["lon"].values)
    lat_ref = np.asarray(data[0]["lat"].values)
    if figsize is None:
        figsize = _auto_figsize(lon_ref, lat_ref, nrows, total_cols)
    marker_size = _marker_size(lon_ref, lat_ref, figsize[0] / total_cols)

    # Constrained layout packs maps, colour bars and title without empty gaps
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=total_cols,
        figsize=figsize,
        subplot_kw={"projection": proj},
        squeeze=False,
        layout="constrained",
    )
    axes = axes.flatten()

    target_time = np.datetime64(date) if date is not None else None

    # The date of the plotted time step is the title unless the user gave one
    main_title = suptitle

    selected = []
    for da in data:
        da_sel, t_str = _select_time(da, target_time, time_index)
        if t_str is not None and main_title == "":
            main_title = t_str
        selected.append(da_sel)
    selected_fields = [da_sel.values for da_sel in selected]

    # One colour scale for all fields, so the shared colour bar is valid
    vmin, vmax = _shared_limits(selected_fields, vmin, vmax)

    for i, (da_sel, vals) in enumerate(zip(selected, selected_fields)):
        _draw_points_panel(
            ax=axes[i],
            lon=da_sel["lon"].values,
            lat=da_sel["lat"].values,
            values=vals,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            title=titles[i] if titles is not None else f"Field {i + 1}",
            marker_size=marker_size,
        )

    cbar = fig.colorbar(
        axes[0].collections[0],
        ax=axes[:n],
        orientation="horizontal",
        shrink=0.8,
        aspect=40,
    )
    cbar.set_label(cbar_label)

    if diff:
        diff_title = (
            f"{titles[1]} − {titles[0]}"
            if titles is not None and len(titles) >= 2
            else "Field 2 − Field 1"
        )
        _draw_difference_panel(
            fig=fig,
            ax=axes[n],
            n_fields=n,
            selected_fields=selected_fields,
            lon=selected[-1]["lon"].values,
            lat=selected[-1]["lat"].values,
            vmin=vminDiff,
            vmax=vmaxDiff,
            cmap=cmapDiff,
            marker_size=marker_size,
            title=diff_title,
        )

    fig.suptitle(main_title, fontsize=15)

    return fig


def plot_date_multivar_from_1D_spatial_field(
    target: xr.Dataset,
    prediction: xr.Dataset,
    variables: list[str],
    date: str | np.datetime64 | None = None,
    time_index: int | None = None,
    cmaps: dict[str, str] | None = None,
    titles: tuple[str, str] = ("Ground truth", "Prediction"),
    suptitle: str = "",
    diff: bool = True,
    cmap_diff: str = "RdBu_r",
    figsize: tuple[float, float] | None = None,
) -> Figure:
    """
    Plot target and prediction of several variables for one date, one row per
    variable, optionally with a third column showing their difference.

    In each row, target and prediction share one colour scale (min and max of
    both fields) and the difference scale is symmetric around 0. Each panel is
    annotated with the spatial mean of the field shown.

    Parameters
    ----------
    target : xr.Dataset
        Ground-truth fields. Each variable has dimensions ``('time', 'point')``
        (or only ``'point'``) and the coordinates ``lat`` and ``lon``.

    prediction : xr.Dataset
        Predicted fields, with the same layout as ``target``.

    variables : list[str]
        Variables to plot, one row each, in this order.

    date : str or np.datetime64, optional
        Date to plot, selected with ``.sel(time=date)``. Takes precedence over
        ``time_index``. By default None.

    time_index : int, optional
        Index of the time step to plot when ``date`` is not given. If neither
        is given, the first time step is plotted. By default None.

    cmaps : dict[str, str], optional
        Colour map of each variable. Variables not in the dict use
        ``"YlGnBu"``. By default None.

    titles : tuple[str, str], optional
        Column titles of target and prediction. By default
        ``("Ground truth", "Prediction")``.

    suptitle : str, optional
        Title of the figure. By default ``""``, which uses the plotted date
        (``YYYY-MM-DD``) when the fields have a ``time`` coordinate.

    diff : bool, optional
        If True, add a column with ``prediction - target``. By default True.

    cmap_diff : str, optional
        Colour map of the difference column. By default ``"RdBu_r"``.

    figsize : tuple[float, float], optional
        Size of the figure in inches. By default None, which sizes it from the
        lon/lat extent of the domain (about 5 inches wide per panel).

    Returns
    -------
    matplotlib.figure.Figure
        The figure with the maps.

    Notes
    -----
    Colour bar labels use the ``units`` attribute of the target variable when
    present. The difference uses the coordinates of the prediction.
    """
    cmaps = cmaps or {}
    nrows = len(variables)
    ncols = 3 if diff else 2
    cbar_width_in = 1.5  # room for the vertical colour bars

    lon_ref = np.asarray(target[variables[0]]["lon"].values)
    lat_ref = np.asarray(target[variables[0]]["lat"].values)
    if figsize is None:
        width, height = _auto_figsize(lon_ref, lat_ref, nrows, ncols)
        figsize = (width + cbar_width_in, height - 0.5)
    marker_size = _marker_size(lon_ref, lat_ref, (figsize[0] - cbar_width_in) / ncols)

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=figsize,
        subplot_kw={"projection": ccrs.PlateCarree()},
        squeeze=False,
        layout="constrained",
    )

    target_time = np.datetime64(date) if date is not None else None
    main_title = suptitle

    for row, var in enumerate(variables):
        tgt_sel, t_str = _select_time(target[var], target_time, time_index)
        prd_sel, _ = _select_time(prediction[var], target_time, time_index)
        if t_str is not None and main_title == "":
            main_title = t_str
        fields = [tgt_sel.values, prd_sel.values]
        vmin, vmax = _shared_limits(fields, None, None)
        units = target[var].attrs.get("units")
        label = f"{var} ({units})" if units else var

        for col, (da_sel, vals) in enumerate(zip([tgt_sel, prd_sel], fields)):
            scatter = _draw_points_panel(
                ax=axes[row, col],
                lon=da_sel["lon"].values,
                lat=da_sel["lat"].values,
                values=vals,
                cmap=cmaps.get(var, "YlGnBu"),
                vmin=vmin,
                vmax=vmax,
                title=f"{var} — {titles[col]}",
                marker_size=marker_size,
            )
        cbar = fig.colorbar(scatter, ax=axes[row, :2], shrink=0.9, aspect=25)
        cbar.set_label(label)

        if diff:
            _draw_difference_panel(
                fig=fig,
                ax=axes[row, 2],
                n_fields=2,
                selected_fields=fields,
                lon=prd_sel["lon"].values,
                lat=prd_sel["lat"].values,
                vmin=None,
                vmax=None,
                cmap=cmap_diff,
                marker_size=marker_size,
                title=f"{var} — {titles[1]} − {titles[0]}",
                cbar_orientation="vertical",
                cbar_label=f"Difference ({units})" if units else "Difference",
            )

    fig.suptitle(main_title, fontsize=15)

    return fig


def _shared_limits(
    fields: list[np.ndarray], vmin: float | None, vmax: float | None
) -> tuple[float | None, float | None]:
    """
    Fill missing colour limits with the minimum and maximum over all fields.

    Parameters
    ----------
    fields : list[np.ndarray]
        Fields that share the colour scale. NaN and infinite values are
        ignored.

    vmin : float | None
        Lower limit given by the user, or None to take the minimum.

    vmax : float | None
        Upper limit given by the user, or None to take the maximum.

    Returns
    -------
    float | None
        Lower colour limit.

    float | None
        Upper colour limit. Both are returned unchanged when no field has a
        finite value.
    """
    finite = [f[np.isfinite(f)] for f in fields]
    finite = [f for f in finite if f.size > 0]
    if not finite:
        return vmin, vmax
    if vmin is None:
        vmin = float(min(f.min() for f in finite))
    if vmax is None:
        vmax = float(max(f.max() for f in finite))
    return vmin, vmax


def _auto_figsize(
    lon: np.ndarray,
    lat: np.ndarray,
    nrows: int,
    ncols: int,
    panel_width_in: float = 5.0,
) -> tuple[float, float]:
    """
    Compute a figure size whose panels follow the lon/lat aspect of the domain.

    Parameters
    ----------
    lon : np.ndarray
        Longitudes of the gridpoints.

    lat : np.ndarray
        Latitudes of the gridpoints.

    nrows : int
        Number of panel rows.

    ncols : int
        Number of panel columns.

    panel_width_in : float, optional
        Width of one panel in inches. By default 5.0.

    Returns
    -------
    tuple[float, float]
        Figure width and height in inches. The height includes room for the
        titles and colour bars.

    Notes
    -----
    The aspect ratio of a panel is clipped to [0.3, 2.0], so very elongated
    domains still give readable panels.
    """
    lon_range = np.nanmax(lon) - np.nanmin(lon)
    lat_range = np.nanmax(lat) - np.nanmin(lat)
    aspect = lat_range / lon_range if lon_range > 0 else 1.0
    panel_height_in = panel_width_in * float(np.clip(aspect, 0.3, 2.0))
    return (ncols * panel_width_in, nrows * panel_height_in + 1.3)


def _marker_size(lon: np.ndarray, lat: np.ndarray, panel_width_in: float) -> float:
    """
    Compute the scatter marker area for squares about one grid spacing wide.

    Parameters
    ----------
    lon : np.ndarray
        Longitudes of the gridpoints.

    lat : np.ndarray
        Latitudes of the gridpoints.

    panel_width_in : float
        Width of the panel in inches.

    Returns
    -------
    float
        Marker area in points^2, as expected by ``Axes.scatter``. 12.0 when
        the points do not span an area.

    Notes
    -----
    The spacing is estimated from the lon/lat bounding box and the number of
    points, so it is approximate for rotated or irregular grids.
    """
    valid = np.isfinite(lon) & np.isfinite(lat)
    n_points = max(int(valid.sum()), 1)
    lon_range = np.ptp(lon[valid]) if n_points > 1 else 1.0
    lat_range = np.ptp(lat[valid]) if n_points > 1 else 1.0
    if lon_range <= 0 or lat_range <= 0:
        return 12.0
    spacing_deg = np.sqrt(lon_range * lat_range / n_points)
    side_pt = spacing_deg / lon_range * panel_width_in * 72
    # Slightly larger than the spacing to avoid white seams between squares
    return float((1.1 * side_pt) ** 2)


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
    marker_size: float = 12.0,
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

    marker_size : float, optional
        Area of the square markers in points^2. By default 12.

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
        s=marker_size,
        marker="s",
        linewidths=0,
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
    marker_size: float = 12.0,
    title: str = "Field 2 − Field 1",
    cbar_orientation: str = "horizontal",
    cbar_label: str = "Difference",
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
        Lower limit of the colour scale. If both limits are None, the scale is
        symmetric around 0, ``±max(|p2|, |p98|)`` of the difference; if only
        this one is None, the 2nd percentile is used.

    vmax : float or None
        Upper limit of the colour scale. If only this one is None, the 98th
        percentile of the difference is used.

    cmap : str
        Colour map.

    marker_size : float, optional
        Area of the square markers in points^2. By default 12.

    title : str, optional
        Title of the panel. By default ``"Field 2 − Field 1"``.

    cbar_orientation : str, optional
        Orientation of the colour bar. By default ``"horizontal"``.

    cbar_label : str, optional
        Label of the colour bar. By default ``"Difference"``.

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

    if vmin is None and vmax is None:
        # Symmetric scale so that 0 is always the neutral colour
        lim = float(np.nanmax(np.abs(np.nanpercentile(vals_diff, [2, 98]))))
        vmin, vmax = -lim, lim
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
        title=title,
        marker_size=marker_size,
    )

    shrink = 0.8 if cbar_orientation == "horizontal" else 0.9
    cbar = fig.colorbar(
        scatter, ax=ax, orientation=cbar_orientation, shrink=shrink, aspect=20
    )
    cbar.set_label(cbar_label)
