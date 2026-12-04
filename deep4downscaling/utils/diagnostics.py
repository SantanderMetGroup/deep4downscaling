# SPDX-License-Identifier: MIT

"""
Evaluation diagnostics computed on xarray DataArrays in physical units.

It provides climate indices (``Mean``, percentiles such as ``P98``, precipitation
indices such as ``R01`` or ``SDII``), accuracy scores comparing a target and a
prediction (``rmse``, ``bias``, ``relbias``, ...) and power spectral densities.
The functions are referenced by name from the recipes and resolved with
``deep4downscaling.utils.general.get_func_from_string``. When the data has a
``member`` dimension, most diagnostics use the ensemble mean.

Author: Jorge Baño-Medina
"""

import numpy as np
import xarray as xr
from numpy.fft import fft2, fftshift

from deep4downscaling.utils.general import get_func_from_string


def rmse(
    target: xr.DataArray, prediction: xr.DataArray, spatial: bool = False
) -> float | xr.DataArray:
    """
    Compute the Root Mean Square Error (RMSE) between a target and a prediction.

    The RMSE is computed over the time dimension. If ``prediction`` has a
    ``member`` dimension, the ensemble mean is used.

    Parameters
    ----------
    target : xr.DataArray
        Reference observations.

    prediction : xr.DataArray
        Model predictions, possibly with a ``member`` dimension.

    spatial : bool, optional
        If True, return the RMSE of each spatial point. If False, return a
        global scalar RMSE. By default False.

    Returns
    -------
    float or xr.DataArray
        The global RMSE, or the RMSE field if ``spatial`` is True.
    """
    t = target
    p = _mean_over_members(prediction)
    se = (t - p) ** 2
    if spatial:
        return np.sqrt(se.mean(dim="time"))
    return float(np.sqrt(se.mean().values))


def radially_averaged_power_spectral_density(
    da: xr.DataArray, reshape_spatial_dims: tuple[int, int]
) -> xr.DataArray:
    """
    Compute the radially averaged power spectral density of a 2D spatial field.

    The 2D FFT of each time step is computed (NaNs set to 0), its power is
    radially averaged and the result is averaged over time. If ``da`` has a
    ``member`` dimension, the ensemble mean is used.

    Parameters
    ----------
    da : xr.DataArray
        Input data with dimensions (time, point) or (time, y, x).

    reshape_spatial_dims : tuple[int, int]
        Grid size ``(nx, ny)`` used to reshape the ``point`` dimension into
        (ny, nx) when ``da`` has at most two dimensions.

    Returns
    -------
    xr.DataArray
        Power spectral density (named ``psd``) along the ``wavenumber``
        dimension.

    Raises
    ------
    ValueError
        If ``nx * ny`` does not match the size of the ``point`` dimension.
    """
    da = _mean_over_members(da)

    da_vals = da.values
    nt = da_vals.shape[0]
    if len(da.dims) <= 2:
        nt, ng = da_vals.shape
        nx, ny = reshape_spatial_dims
        if nx * ny != ng:
            raise ValueError(
                f"Cannot reshape: point dimension = {ng}, but nx*ny = {nx*ny}"
            )
        # (time, point) -> (time, ny, nx)
        da_vals = da_vals.reshape(nt, ny, nx)

    da_vals = np.nan_to_num(da_vals, nan=0.0)

    fft_da = fftshift(fft2(da_vals, axes=(-2, -1)), axes=(-2, -1))
    power = np.abs(fft_da) ** 2

    psd_list = [_radial_average(power[i]) for i in range(nt)]
    psd_mean = np.mean(psd_list, axis=0)

    num_bins = len(psd_list[0])
    wavenumbers = np.arange(num_bins)

    psd_da = xr.DataArray(
        psd_mean, dims=("wavenumber",), coords={"wavenumber": wavenumbers}, name="psd"
    )
    return psd_da


def power_spectral_density(da: xr.DataArray, dim: str = "time") -> xr.DataArray:
    """
    Compute the 1D Power Spectral Density (PSD) along a dimension.

    The PSD is computed with the real FFT (``|rfft|**2 / n``). If ``da`` has a
    ``member`` dimension, the ensemble mean is computed first. All the other
    dimensions are preserved.

    Parameters
    ----------
    da : xr.DataArray
        Input data. Must contain the dimension ``dim``.

    dim : str, optional
        Dimension along which to compute the PSD (usually ``"time"`` or a
        spatial dimension such as ``"point"``). By default "time".

    Returns
    -------
    xr.DataArray
        PSD with dimensions (freq, ...), where the remaining dimensions match
        those of ``da`` except ``dim``.

    Raises
    ------
    ValueError
        If ``dim`` is not a dimension of ``da``.
    """
    da = _mean_over_members(da)

    if dim not in da.dims:
        raise ValueError(f"Dimension '{dim}' not found in DataArray dims {da.dims}")

    # Move the FFT dimension to axis 0
    da_fft = da.transpose(dim, *[d for d in da.dims if d != dim])

    X = np.fft.rfft(da_fft.values, axis=0)
    psd_vals = (np.abs(X) ** 2) / da.sizes[dim]

    freqs = np.fft.rfftfreq(da.sizes[dim])

    out_dims = ("freq",) + tuple(d for d in da.dims if d != dim)
    out_coords = {"freq": freqs}
    for d in da.dims:
        if d != dim:
            out_coords[d] = da.coords[d]

    return xr.DataArray(psd_vals, dims=out_dims, coords=out_coords)


def lag1autocorr(da: xr.DataArray, spatial: bool = False) -> float | xr.DataArray:
    """
    Compute the lag-1 autocorrelation along the time dimension.

    If ``da`` has a ``member`` dimension, the ensemble mean is used.

    Parameters
    ----------
    da : xr.DataArray
        Time series with dimensions (time, ...).

    spatial : bool, optional
        If True, return the lag-1 autocorrelation of each spatial point. If
        False, return its spatial mean. By default False.

    Returns
    -------
    float or xr.DataArray
        The mean lag-1 autocorrelation, or its field if ``spatial`` is True.
    """
    da = _mean_over_members(da)
    ac = _lag1_autocorr(da)
    if spatial:
        return ac
    return float(ac.mean().values)


def Pxx(
    da: xr.DataArray, percentile: float, spatial: bool = False
) -> float | xr.DataArray:
    """
    Compute a percentile over the time dimension.

    If ``da`` has a ``member`` dimension, the ensemble mean is used.

    Parameters
    ----------
    da : xr.DataArray
        Data with dimensions (time, ...) or (member, time, ...).

    percentile : float
        Quantile to compute, in [0, 1] (e.g. 0.02, 0.5, 0.98).

    spatial : bool, optional
        If True, return the percentile of each spatial point. If False, return
        its spatial mean. By default False.

    Returns
    -------
    float or xr.DataArray
        The mean percentile, or its field if ``spatial`` is True.
    """
    da = _mean_over_members(da)
    q = da.quantile(percentile, dim="time", skipna=True)
    if spatial:
        return q
    return float(q.mean().values)


def P01(da: xr.DataArray, spatial: bool = False) -> float | xr.DataArray:
    """
    Compute the 1st percentile over time (see ``Pxx``).

    Parameters
    ----------
    da : xr.DataArray
        Data with dimensions (time, ...) or (member, time, ...).

    spatial : bool, optional
        If True, return the field; if False, its spatial mean. By default False.

    Returns
    -------
    float or xr.DataArray
        The mean percentile, or its field if ``spatial`` is True.
    """
    return Pxx(da, 0.01, spatial=spatial)


def P02(da: xr.DataArray, spatial: bool = False) -> float | xr.DataArray:
    """
    Compute the 2nd percentile over time (see ``Pxx``).

    Parameters
    ----------
    da : xr.DataArray
        Data with dimensions (time, ...) or (member, time, ...).

    spatial : bool, optional
        If True, return the field; if False, its spatial mean. By default False.

    Returns
    -------
    float or xr.DataArray
        The mean percentile, or its field if ``spatial`` is True.
    """
    return Pxx(da, 0.02, spatial=spatial)


def P98(da: xr.DataArray, spatial: bool = False) -> float | xr.DataArray:
    """
    Compute the 98th percentile over time (see ``Pxx``).

    Parameters
    ----------
    da : xr.DataArray
        Data with dimensions (time, ...) or (member, time, ...).

    spatial : bool, optional
        If True, return the field; if False, its spatial mean. By default False.

    Returns
    -------
    float or xr.DataArray
        The mean percentile, or its field if ``spatial`` is True.
    """
    return Pxx(da, 0.98, spatial=spatial)


def P99(da: xr.DataArray, spatial: bool = False) -> float | xr.DataArray:
    """
    Compute the 99th percentile over time (see ``Pxx``).

    Parameters
    ----------
    da : xr.DataArray
        Data with dimensions (time, ...) or (member, time, ...).

    spatial : bool, optional
        If True, return the field; if False, its spatial mean. By default False.

    Returns
    -------
    float or xr.DataArray
        The mean percentile, or its field if ``spatial`` is True.
    """
    return Pxx(da, 0.99, spatial=spatial)


def median(da: xr.DataArray, spatial: bool = False) -> float | xr.DataArray:
    """
    Compute the median over time (see ``Pxx``).

    Parameters
    ----------
    da : xr.DataArray
        Data with dimensions (time, ...) or (member, time, ...).

    spatial : bool, optional
        If True, return the field; if False, its spatial mean. By default False.

    Returns
    -------
    float or xr.DataArray
        The mean median, or its field if ``spatial`` is True.
    """
    return Pxx(da, 0.5, spatial=spatial)


def Mean(da: xr.DataArray, spatial: bool = False) -> np.ndarray | xr.DataArray:
    """
    Compute the mean.

    Parameters
    ----------
    da : xr.DataArray
        Data with dimensions (time, ...).

    spatial : bool, optional
        If True, return the mean over time of each spatial point. If False,
        return the mean over all dimensions. By default False.

    Returns
    -------
    np.ndarray or xr.DataArray
        The global mean as a 0-d array, or the field if ``spatial`` is True.

    Notes
    -----
    Unlike the other indices, the ``member`` dimension is not averaged first:
    with ``spatial=True`` it is kept in the output, and with ``spatial=False``
    it is included in the global mean.
    """
    return da.mean(dim="time") if spatial else da.mean().values


def R01(
    da: xr.DataArray,
    threshold: float = 1.0,
    percentage: bool = False,
    spatial: bool = False,
) -> float | xr.DataArray:
    """
    Count the wet days (precipitation >= threshold) over the period.

    If ``da`` has a ``member`` dimension, the ensemble mean is used.

    Parameters
    ----------
    da : xr.DataArray
        Daily precipitation with dimensions (time, ...) or (member, time, ...).

    threshold : float, optional
        Minimum precipitation of a wet day (mm). By default 1.0.

    percentage : bool, optional
        If True, return the percentage of wet days instead of their number.
        By default False.

    spatial : bool, optional
        If True, return the field; if False, its spatial mean. By default False.

    Returns
    -------
    float or xr.DataArray
        The mean count (or percentage), or its field if ``spatial`` is True.
    """
    da = _mean_over_members(da)
    wet = da >= threshold
    if percentage:
        r01 = wet.mean(dim="time", skipna=True) * 100
    else:
        r01 = wet.sum(dim="time", skipna=True)
    if spatial:
        return r01
    return float(r01.mean().values)


def R20(
    da: xr.DataArray, percentage: bool = False, spatial: bool = False
) -> float | xr.DataArray:
    """
    Count the very heavy precipitation days (precipitation >= 20 mm) over the
    period.

    If ``da`` has a ``member`` dimension, the ensemble mean is used.

    Parameters
    ----------
    da : xr.DataArray
        Daily precipitation with dimensions (time, ...) or (member, time, ...).

    percentage : bool, optional
        If True, return the percentage of days instead of their number.
        By default False.

    spatial : bool, optional
        If True, return the field; if False, its spatial mean. By default False.

    Returns
    -------
    float or xr.DataArray
        The mean count (or percentage), or its field if ``spatial`` is True.
    """
    threshold = 20.0
    da = _mean_over_members(da)
    wet = da >= threshold
    if percentage:
        r20 = wet.mean(dim="time", skipna=True) * 100
    else:
        r20 = wet.sum(dim="time", skipna=True)
    if spatial:
        return r20
    return float(r20.mean().values)


def Rx1day(
    da: xr.DataArray, threshold: float = 1.0, spatial: bool = False
) -> float | xr.DataArray:
    """
    Compute the maximum 1-day precipitation (Rx1day) over the period.

    Only wet days (precipitation >= threshold) are considered. If ``da`` has a
    ``member`` dimension, the ensemble mean is used.

    Parameters
    ----------
    da : xr.DataArray
        Daily precipitation with dimensions (time, ...) or (member, time, ...).

    threshold : float, optional
        Minimum precipitation of a wet day (mm). By default 1.0.

    spatial : bool, optional
        If True, return the field; if False, its spatial mean. By default False.

    Returns
    -------
    float or xr.DataArray
        The mean Rx1day, or its field if ``spatial`` is True.
    """
    da = _mean_over_members(da)
    wet = da.where(da >= threshold)
    rx1day = wet.max(dim="time", skipna=True)
    if spatial:
        return rx1day
    return float(rx1day.mean().values)


def SDII(
    da: xr.DataArray, threshold: float = 1.0, spatial: bool = False
) -> float | xr.DataArray:
    """
    Compute the Simple Daily Intensity Index: mean precipitation on wet days.

    If ``da`` has a ``member`` dimension, the ensemble mean is used.

    Parameters
    ----------
    da : xr.DataArray
        Daily precipitation with dimensions (time, ...) or (member, time, ...).

    threshold : float, optional
        Minimum precipitation of a wet day (mm). By default 1.0.

    spatial : bool, optional
        If True, return the field; if False, its spatial mean. By default False.

    Returns
    -------
    float or xr.DataArray
        The mean SDII, or its field if ``spatial`` is True.
    """
    da = _mean_over_members(da)
    wet = da.where(da >= threshold)
    sdii = wet.mean(dim="time", skipna=True)
    if spatial:
        return sdii
    return float(sdii.mean().values)


def P98Wet(
    da: xr.DataArray, threshold: float = 1.0, spatial: bool = False
) -> float | xr.DataArray:
    """
    Compute the 98th percentile of wet-day precipitation.

    If ``da`` has a ``member`` dimension, the ensemble mean is used.

    Parameters
    ----------
    da : xr.DataArray
        Daily precipitation with dimensions (time, ...) or (member, time, ...).

    threshold : float, optional
        Minimum precipitation of a wet day (mm). By default 1.0.

    spatial : bool, optional
        If True, return the field; if False, its spatial mean. By default False.

    Returns
    -------
    float or xr.DataArray
        The mean percentile, or its field if ``spatial`` is True.
    """
    da = _mean_over_members(da)
    wet = da.where(da >= threshold)
    p98 = wet.quantile(0.98, dim="time", skipna=True)
    if spatial:
        return p98
    return float(p98.mean().values)


def bias(
    target: xr.DataArray, prediction: xr.DataArray, index: str, spatial: bool = False
) -> np.ndarray | xr.DataArray:
    """
    Compute the bias of an index: ``index(prediction) - index(target)``.

    Parameters
    ----------
    target : xr.DataArray
        Reference observations.

    prediction : xr.DataArray
        Model predictions.

    index : str
        Name of an index function of this module (e.g. ``"Mean"``, ``"P98"``).

    spatial : bool, optional
        If True, return the bias field; if False, its spatial mean. By default
        False.

    Returns
    -------
    np.ndarray or xr.DataArray
        The mean bias as a 0-d array, or the field if ``spatial`` is True.
    """
    t, p = _index_fields(target, prediction, index)
    field = p - t
    if spatial:
        return field
    return field.mean().values


def biasAbs(
    target: xr.DataArray, prediction: xr.DataArray, index: str, spatial: bool = False
) -> np.ndarray | xr.DataArray:
    """
    Compute the absolute bias of an index: ``|index(prediction) - index(target)|``.

    Parameters
    ----------
    target : xr.DataArray
        Reference observations.

    prediction : xr.DataArray
        Model predictions.

    index : str
        Name of an index function of this module (e.g. ``"Mean"``, ``"P98"``).

    spatial : bool, optional
        If True, return the absolute bias field; if False, its spatial mean.
        By default False.

    Returns
    -------
    np.ndarray or xr.DataArray
        The mean absolute bias as a 0-d array, or the field if ``spatial`` is
        True.
    """
    t, p = _index_fields(target, prediction, index)
    field = abs(p - t)
    if spatial:
        return field
    return field.mean().values


def relbiasAbs(
    target: xr.DataArray, prediction: xr.DataArray, index: str, spatial: bool = False
) -> np.ndarray | xr.DataArray:
    """
    Compute the absolute relative bias (%) of an index:
    ``|index(prediction) - index(target)| / index(target) * 100``.

    Parameters
    ----------
    target : xr.DataArray
        Reference observations.

    prediction : xr.DataArray
        Model predictions.

    index : str
        Name of an index function of this module (e.g. ``"Mean"``, ``"P98"``).

    spatial : bool, optional
        If True, return the field; if False, its spatial mean. By default False.

    Returns
    -------
    np.ndarray or xr.DataArray
        The mean absolute relative bias as a 0-d array, or the field if
        ``spatial`` is True.

    Notes
    -----
    The result is infinite or NaN where the target index is 0, and its sign
    follows the sign of the target index.
    """
    t, p = _index_fields(target, prediction, index)
    field = abs(p - t) / t * 100
    if spatial:
        return field
    return field.mean().values


def relbias(
    target: xr.DataArray, prediction: xr.DataArray, index: str, spatial: bool = False
) -> np.ndarray | xr.DataArray:
    """
    Compute the relative bias (%) of an index:
    ``(index(prediction) - index(target)) / index(target) * 100``.

    Parameters
    ----------
    target : xr.DataArray
        Reference observations.

    prediction : xr.DataArray
        Model predictions.

    index : str
        Name of an index function of this module (e.g. ``"Mean"``, ``"P98"``).

    spatial : bool, optional
        If True, return the field; if False, its spatial mean. By default False.

    Returns
    -------
    np.ndarray or xr.DataArray
        The mean relative bias as a 0-d array, or the field if ``spatial`` is
        True.

    Notes
    -----
    The result is infinite or NaN where the target index is 0.
    """
    t, p = _index_fields(target, prediction, index)
    field = (p - t) / t * 100
    if spatial:
        return field
    return field.mean().values


def _mean_over_members(da: xr.DataArray) -> xr.DataArray:
    """
    Average over the ``member`` dimension, if present.

    Parameters
    ----------
    da : xr.DataArray
        Input data.

    Returns
    -------
    xr.DataArray
        The ensemble mean, or ``da`` unchanged if it has no ``member``
        dimension.
    """
    if "member" in da.dims:
        return da.mean(dim="member")
    return da


def _radial_average(array_2d: np.ndarray) -> np.ndarray:
    """
    Compute the radial average of a two-dimensional field.

    Parameters
    ----------
    array_2d : np.ndarray
        Two-dimensional array to average.

    Returns
    -------
    np.ndarray
        Radially averaged profile, one value per integer radius from the
        center of the array.
    """
    y, x = np.indices(array_2d.shape)
    center = np.array([(x.max() - x.min()) / 2.0, (y.max() - y.min()) / 2.0])
    r = np.hypot(x - center[0], y - center[1]).astype(np.int32)
    tbin = np.bincount(r.ravel(), array_2d.ravel())
    nr = np.bincount(r.ravel())
    return tbin / np.maximum(nr, 1)


def _lag1_autocorr(da: xr.DataArray) -> xr.DataArray:
    """
    Compute the lag-1 autocorrelation along time of each spatial point.

    Parameters
    ----------
    da : xr.DataArray
        Time series with dimensions (time, ...).

    Returns
    -------
    xr.DataArray
        Lag-1 autocorrelation with the time dimension removed.
    """
    x1 = da.isel(time=slice(0, -1))
    x2 = da.isel(time=slice(1, None))
    num = ((x1 - x1.mean("time")) * (x2 - x2.mean("time"))).mean("time")
    den = x1.std("time") * x2.std("time")
    return num / den


def _index_fields(
    target: xr.DataArray, prediction: xr.DataArray, index: str
) -> tuple[xr.DataArray, xr.DataArray]:
    """
    Compute the spatial field of an index for the target and the prediction.

    Parameters
    ----------
    target : xr.DataArray
        Reference observations.

    prediction : xr.DataArray
        Model predictions.

    index : str
        Name of an index function of this module.

    Returns
    -------
    xr.DataArray
        Index field of the target.

    xr.DataArray
        Index field of the prediction.
    """
    index_fn = get_func_from_string("deep4downscaling.utils.diagnostics", index)
    t = index_fn(target, spatial=True)
    p = index_fn(prediction, spatial=True)
    return t, p
