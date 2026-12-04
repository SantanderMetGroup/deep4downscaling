# SPDX-License-Identifier: MIT

"""
Functions to transform and manipulate xarray objects: data cleaning, alignment,
standardization, masks, conversions to and from numpy and bias correction.

Author: Jorge Baño-Medina
"""

import logging

import numpy as np
import xarray as xr

logger = logging.getLogger(__name__)


def from_xr_grid_to_vector(y: xr.DataArray) -> xr.DataArray:
    """
    Convert a 2D grid into a 1D vector by stacking its spatial dimensions into
    a ``gridpoint`` dimension.

    Parameters
    ----------
    y : xr.DataArray
        Input grid with dimensions (y, x) or (lat, lon), plus any others.

    Returns
    -------
    xr.DataArray
        The stacked data.

    Raises
    ------
    ValueError
        If the grid has ``x``/``y`` dimensions of size <= 1, or neither
        ``x``/``y`` nor ``lat``/``lon`` dimensions.

    Notes
    -----
    The final ``where(..., drop=True)`` compares the ``gridpoint`` coordinates
    of the data and of its valid mask, which are always equal, so no grid point
    is actually dropped.
    """
    y_mask = compute_valid_mask(y)

    if "x" in y.dims and "y" in y.dims:
        if y.sizes["x"] > 1 and y.sizes["y"] > 1:
            y_mask_stack = y_mask.stack(gridpoint=("y", "x"))
            y_stack = y.stack(gridpoint=("y", "x"))
        else:
            raise ValueError("x or y dimension has size <= 1; cannot stack.")

    elif "lat" in y.dims and "lon" in y.dims:
        y_mask_stack = y_mask.stack(gridpoint=("lat", "lon"))
        y_stack = y.stack(gridpoint=("lat", "lon"))

    else:
        raise ValueError("Cannot determine which dimensions to stack.")

    y_stack_filt = y_stack.where(
        y_stack["gridpoint"] == y_mask_stack["gridpoint"], drop=True
    )
    return y_stack_filt


def remove_days_with_nans(
    data: xr.Dataset, coord_names: dict | None = None
) -> xr.Dataset:
    """
    Remove the days with at least one NaN in the spatial domain of any variable.

    Parameters
    ----------
    data : xr.Dataset
        Input dataset.

    coord_names : dict, optional
        Mapping with the names of the ``lat`` and ``lon`` coordinates. By
        default ``{"lat": "lat", "lon": "lon"}``.

    Returns
    -------
    xr.Dataset
        The filtered dataset.
    """
    if coord_names is None:
        coord_names = {"lat": "lat", "lon": "lon"}

    nans_indices = data.isnull()
    nans_indices = (
        nans_indices.sum(dim=(coord_names["lat"], coord_names["lon"])).to_array().values
    )
    nans_indices = np.logical_or.reduce(nans_indices, axis=0)
    # True for the days without NaNs
    nans_indices = ~nans_indices

    data = data.sel(time=nans_indices)

    if np.sum(nans_indices) == len(nans_indices):
        logger.debug("No observations containing null values")
    else:
        logger.info(
            "Removing %d observations containing null values", int(np.sum(nans_indices))
        )

    return data


def align_datasets(
    data_1: xr.Dataset, data_2: xr.Dataset, coord: str
) -> tuple[xr.Dataset, xr.Dataset]:
    """
    Align two datasets with respect to a coordinate, keeping only the time
    steps whose ``coord`` value is present in both.

    Parameters
    ----------
    data_1 : xr.Dataset
        First dataset.

    data_2 : xr.Dataset
        Second dataset.

    coord : str
        Coordinate used to align both datasets.

    Returns
    -------
    tuple[xr.Dataset, xr.Dataset]
        The aligned datasets.
    """
    data_1 = data_1.sel(time=np.in1d(data_1[coord].values, data_2[coord].values))
    data_2 = data_2.sel(time=np.in1d(data_2[coord].values, data_1[coord].values))

    return data_1, data_2


def standardize(
    data: xr.Dataset,
    data_ref: xr.Dataset | None = None,
    path_mean: str | None = None,
    path_std: str | None = None,
    dims: str | list[str] = "time",
    return_params: bool = False,
) -> xr.Dataset | tuple[xr.Dataset, xr.Dataset, xr.Dataset]:
    """
    Standardize the data: x' = (x - mean) / std.

    Parameters
    ----------
    data : xr.Dataset
        Data to standardize.

    data_ref : xr.Dataset, optional
        Data used as reference to compute the mean and standard deviation. If
        not provided, they are read from ``path_mean`` and ``path_std``.

    path_mean : str, optional
        Path of a NetCDF file with the mean. Used when ``data_ref`` is None.

    path_std : str, optional
        Path of a NetCDF file with the standard deviation. Used when
        ``data_ref`` is None.

    dims : str or list[str], optional
        Dimensions over which to compute the mean and standard deviation from
        ``data_ref``. By default "time".

    return_params : bool, optional
        If True, also return the mean and standard deviation. By default False.

    Returns
    -------
    xr.Dataset or tuple[xr.Dataset, xr.Dataset, xr.Dataset]
        The standardized data, and optionally the mean and standard deviation.
    """
    if data_ref is not None:
        mean = data_ref.mean(dim=dims)
        std = data_ref.std(dim=dims)
    else:
        mean = xr.open_dataset(path_mean)
        std = xr.open_dataset(path_std)

    data_stand = (data - mean) / std

    if return_params:
        return data_stand, mean, std
    else:
        return data_stand


def undo_standardization(data_ref: xr.Dataset, data: xr.Dataset) -> xr.Dataset:
    """
    Undo the standardization with the mean and standard deviation over time of
    ``data_ref``: x = (x' * std) + mean.

    Parameters
    ----------
    data_ref : xr.Dataset
        Data used as reference to compute the mean and standard deviation.

    data : xr.Dataset
        Standardized data.

    Returns
    -------
    xr.Dataset
        The data in its original scale.
    """
    mean = data_ref.mean("time")
    std = data_ref.std("time")

    data_undo_stand = (data * std) + mean

    return data_undo_stand


def xarray_to_numpy(
    data: xr.Dataset, ignore_vars: list[str] | None = None
) -> np.ndarray:
    """
    Convert a dataset to a numpy array with ``to_numpy()``.

    Parameters
    ----------
    data : xr.Dataset
        Data to convert.

    ignore_vars : list[str], optional
        Variables to leave out of the returned array. By default no variable
        is ignored.

    Returns
    -------
    np.ndarray
        The data of the single variable, or the variables stacked along
        axis 1 when there are several.
    """
    final_data = []
    data_vars = [i for i in data.data_vars]
    if ignore_vars:
        data_vars = [i for i in data.data_vars if i not in ignore_vars]

    for var_convert in data_vars:
        final_data.append(data[var_convert].to_numpy())

    if len(data_vars) == 1:
        final_data = final_data[0]
    else:
        final_data = np.stack(final_data, axis=1)

    return final_data


def compute_valid_mask(data: xr.Dataset | xr.DataArray) -> xr.Dataset | xr.DataArray:
    """
    Compute a mask indicating, for each spatial point, whether there is any NaN
    (0) or not (1). The time dimension, if present, is collapsed.

    Parameters
    ----------
    data : xr.Dataset or xr.DataArray
        Data used to compute the mask.

    Returns
    -------
    xr.Dataset or xr.DataArray
        Mask with 1 for spatial locations without NaNs and 0 otherwise.
    """
    data_mask = data.isnull().astype("int")
    if "time" in data_mask.dims:  # templates may be a single snapshot with time dropped
        data_mask = data_mask.mean("time")
    data_mask = xr.where(data_mask == 0, 1, 0)

    return data_mask


def compute_valid_multivariate_mask(*data: xr.Dataset) -> xr.Dataset:
    """
    Compute a mask indicating, for each spatial point, whether there is any NaN
    (0) or not (1) across all the datasets provided. The time dimension is
    collapsed.

    Parameters
    ----------
    *data : xr.Dataset
        Datasets used to compute the mask. Only the first variable of each
        dataset is used.

    Returns
    -------
    xr.Dataset
        Mask (variable ``mask``) with 1 for spatial locations without NaNs and
        0 otherwise.

    Raises
    ------
    ValueError
        If a single dataset is provided (use ``compute_valid_mask``).
    """
    if len(data) == 1:
        raise ValueError("Use compute_valid_mask() instead.")

    for idx, x in enumerate(data):
        var_name = list(x.data_vars)[0]
        if idx == 0:
            data_mask = compute_valid_mask(x[var_name])
        else:
            data_mask = data_mask + compute_valid_mask(x[var_name])

    data_mask = xr.where(data_mask == len(data), 1, 0)
    data_mask = data_mask.to_dataset(name="mask")

    return data_mask


def split_data(
    *data: np.ndarray, split_percentage: float, shuffle: bool, seed: int | None = None
) -> tuple[np.ndarray, ...]:
    """
    Split the input arrays into two sets along their first dimension, which
    generally corresponds to time.

    Parameters
    ----------
    *data : np.ndarray
        Arrays to split. All of them must have the same first dimension.

    split_percentage : float
        Fraction of the data reserved for the second set (e.g. 0.1 for 10%).

    shuffle : bool
        Whether to shuffle the data before splitting.

    seed : int, optional
        Seed set with ``np.random.seed`` before shuffling. If not provided, the
        global numpy random state is used as is.

    Returns
    -------
    tuple[np.ndarray, ...]
        The first split of every array, followed by the second split of every
        array.

    Raises
    ------
    ValueError
        If the arrays do not have the same first dimension.

    Notes
    -----
    ``torch.utils.data.random_split`` does the same over ``torch.Dataset``
    objects.
    """
    if seed is not None:
        np.random.seed(seed)

    lens_data = [x.shape[0] for x in data]
    if len(set(lens_data)) != 1:
        error_msg = (
            "All data provided must have the same number of elements across "
            "the first dimension"
        )
        raise ValueError(error_msg)

    idxs = list(range(data[0].shape[0]))

    if shuffle:
        np.random.shuffle(idxs)

    # This copy is needed for the reordering to have effect
    data_copy = []
    for x in data:
        data_copy.append(np.array(x[idxs, :], copy=True))

    split_threshold = round((1 - split_percentage) * len(idxs))

    data_split_1 = []
    for x in data_copy:
        data_split_1.append(x[:split_threshold, :])

    data_split_2 = []
    for x in data_copy:
        data_split_2.append(x[split_threshold:, :])

    return (*data_split_1, *data_split_2)


def scaling_delta_correction(
    data: xr.Dataset, gcm_hist: xr.Dataset, obs_hist: xr.Dataset
) -> xr.Dataset:
    """
    Apply the scaling delta correction to bias-correct the mean and standard
    deviation of a GCM towards the observations used to train the model.

    The correction "takes" the GCM (in a historical or future scenario) closer to
    the distribution of the observations (``obs_hist``). When bias-correcting a
    future scenario, the climate change signal is not lost, since a delta
    between the future and historical climatology is added back to the
    bias-corrected data. The correction is performed month by month.

    Baño-Medina, J., Manzanas, R., Cimadevilla, E., Fernández, J., González-Abad,
    J., Cofiño, A. S., and Gutiérrez, J. M.: Downscaling multi-model climate projection
    ensembles with deep learning (DeepESD): contribution to CORDEX EUR-44, Geosci. Model
    Dev., 15, 6747–6758.

    González Abad, J. (2024). Towards explainable and physically-based deep learning
    statistical downscaling methods. PhD thesis, Universidad de Cantabria.

    Parameters
    ----------
    data : xr.Dataset
        Data to bias-correct: the GCM in any historical or future scenario.

    gcm_hist : xr.Dataset
        Historical period of the GCM taken as reference.

    obs_hist : xr.Dataset
        Observational period taken as reference.

    Returns
    -------
    xr.Dataset
        The bias-corrected data.
    """
    data_final = data.copy(deep=True)

    months = np.unique(data["time.month"].values)
    for month in months:
        data_month = data.sel(time=data.time.dt.month.isin(month))
        gcm_hist_month = gcm_hist.sel(time=gcm_hist.time.dt.month.isin(month))
        obs_hist_month = obs_hist.sel(time=obs_hist.time.dt.month.isin(month))

        data_corrected = _scaling_delta_correction_month(
            data=data_month, gcm_hist=gcm_hist_month, obs_hist=obs_hist_month
        )

        for var in data_final.keys():
            data_final[var][data_final.time.dt.month.isin(month)] = data_corrected[var]

    return data_final


def replicate_across_time(data: xr.Dataset, ref: xr.Dataset) -> xr.Dataset:
    """
    Replicate a dataset across the time dimension of a reference dataset.

    Parameters
    ----------
    data : xr.Dataset
        Dataset to replicate. Only its first variable is used. If it already
        has a time dimension, only its first time step is replicated.

    ref : xr.Dataset
        Dataset with the time dimension over which to replicate the data.

    Returns
    -------
    xr.Dataset
        The first variable of ``data`` repeated for every time of ``ref``.
    """
    data_final = data.copy(deep=True)

    if "time" in data_final.dims:
        data_final = data_final.sel(time=data_final["time"].values[0])
        data_final = data_final.drop_vars("time")

    var_name = list(data_final.data_vars)[0]
    time_values = ref["time"].values

    data_rep = xr.concat([data_final[var_name]] * len(time_values), dim="time")
    data_rep["time"] = time_values
    data_rep = data_rep.to_dataset(name=var_name)

    return data_rep


def from_pred_to_xarray(
    data_pred: np.ndarray,
    time_pred: str | np.ndarray | list,
    vars: list[str],
    lats: np.ndarray,
    lons: np.ndarray,
    template: xr.Dataset | None = None,
    H: int | None = None,
    W: int | None = None,
    precomputed_mask: xr.Dataset | None = None,
) -> xr.Dataset:
    """
    Convert numpy predictions into a dataset.

    The layout of the result is the first that applies:

    1. With ``template``: its spatial dimensions and coordinates.
    2. With ``H`` and ``W``: the grid rebuilt from ``lats`` and ``lons``
       (see :func:`grid_coords_from_points`).
    3. Otherwise: a ``point`` dimension with ``lat`` / ``lon`` coordinates.

    Parameters
    ----------
    data_pred : np.ndarray
        Predictions of shape (B, C, G) or (B, C, H, W).

    time_pred : str, np.ndarray or list
        Time stamps of the samples (length B).

    vars : list[str]
        Names of the output channels (length C).

    lats : np.ndarray
        Latitude of each gridpoint (length G, row-major), used when
        ``template`` is None.

    lons : np.ndarray
        Longitude of each gridpoint (length G, row-major), used when
        ``template`` is None.

    template : xr.Dataset, optional
        When provided, the spatial dimensions and coordinates are taken from
        it.

    H : int, optional
        Grid height. Reshapes (B, C, G) predictions; without a template, it
        also selects the grid layout.

    W : int, optional
        Grid width. Reshapes (B, C, G) predictions; without a template, it
        also selects the grid layout.

    precomputed_mask : xr.Dataset, optional
        Spatial NaN mask (output of ``compute_valid_mask(template)``). When
        given, the per-call mask computation is skipped. The downscaler caches
        it so repeated builds (one per member) reuse it.

    Returns
    -------
    xr.Dataset
        The predictions: float32 on the grid (layouts 1 and 2), or on a
        ``point`` dimension (layout 3).

    Raises
    ------
    ValueError
        If ``data_pred`` is not 3D or 4D.

    Notes
    -----
    No gridpoint is masked here: the template only lends its dimensions and
    coordinates. The downscaler sets the gridpoints without target data to NaN
    before calling this function (see :func:`invalid_gridpoints_of_template`).
    """
    # Normalise to datetime64[ns] so xarray/NetCDF always writes a typed time
    # axis, whether the caller passed a string, a numpy scalar or a list.
    time = np.atleast_1d(time_pred).astype("datetime64[ns]")
    if data_pred.ndim == 4:
        B, C, H, W = data_pred.shape
    elif data_pred.ndim == 3:
        B, C, G = data_pred.shape
    else:
        raise ValueError(
            f"data_pred must be (B,C,G) or (B,C,H,W). Got {data_pred.shape}"
        )

    if template is not None:
        if data_pred.ndim == 3:
            # (B, C, G) -> (B, C, H, W)
            data_pred = data_pred.reshape(B, C, H, W)
        mask = (
            precomputed_mask
            if precomputed_mask is not None
            else compute_valid_mask(template)
        )
        return _pred_to_xarray_on_template(data_pred, time, vars, mask)

    if H is not None and W is not None:
        # (B, C, G) -> (B, C, H, W)
        data_pred = data_pred.reshape(B, C, H, W)
        return _pred_to_xarray_on_grid(data_pred, time, vars, lats, lons)

    return _pred_to_xarray_on_points(data_pred, time, vars, lats, lons)


def grid_coords_from_points(
    lats: np.ndarray, lons: np.ndarray, H: int, W: int
) -> tuple[tuple[str, str], dict]:
    """
    Rebuild the dimensions and coordinates of a regular grid from the
    coordinates of its gridpoints.

    Parameters
    ----------
    lats : np.ndarray
        Latitude of each gridpoint, of length ``H * W`` in row-major order (as
        ``d4d-create`` writes it).

    lons : np.ndarray
        Longitude of each gridpoint, of length ``H * W`` in row-major order.

    H : int
        Grid height.

    W : int
        Grid width.

    Returns
    -------
    tuple[str, str]
        Names of the spatial dimensions: ``("lat", "lon")`` when every row has
        one latitude and every column one longitude, ``("y", "x")`` otherwise
        (rotated or projected grids).

    dict
        Coordinates for ``xr.DataArray``: 1D ``lat`` and ``lon`` for a
        latitude-longitude grid, 2D ``lat`` and ``lon`` on ``(y, x)``
        otherwise.

    Raises
    ------
    ValueError
        If ``lats`` or ``lons`` do not have ``H * W`` values.
    """
    lats = np.asarray(lats)
    lons = np.asarray(lons)
    if lats.size != H * W or lons.size != H * W:
        raise ValueError(
            f"Cannot rebuild a {H} x {W} grid from {lats.size} latitudes and "
            f"{lons.size} longitudes."
        )
    lats_2d = lats.reshape(H, W)
    lons_2d = lons.reshape(H, W)

    one_lat_per_row = np.array_equal(lats_2d, np.broadcast_to(lats_2d[:, :1], (H, W)))
    one_lon_per_column = np.array_equal(lons_2d, np.broadcast_to(lons_2d[:1, :], (H, W)))
    if one_lat_per_row and one_lon_per_column:
        return ("lat", "lon"), {"lat": lats_2d[:, 0], "lon": lons_2d[0, :]}
    return ("y", "x"), {"lat": (("y", "x"), lats_2d), "lon": (("y", "x"), lons_2d)}


def invalid_gridpoints_of_template(mask: xr.Dataset, vars: list[str]) -> np.ndarray:
    """
    Gridpoints where a template has no data, for each output variable.

    Parameters
    ----------
    mask : xr.Dataset
        Spatial mask of the template (``compute_valid_mask(template)``).

    vars : list[str]
        Names of the output variables (length C).

    Returns
    -------
    np.ndarray
        Boolean array of shape (C, G), in row-major order: True where the
        template variable has a NaN at any time.

    Notes
    -----
    Each output variable takes the mask variable that gives it its coordinates
    (see :func:`_template_mask_variable`).
    """
    invalid = []
    for position, var_name in enumerate(vars):
        valid = mask[_template_mask_variable(mask, var_name, position)].values
        invalid.append(valid.reshape(-1) == 0)
    return np.stack(invalid)


def _scaling_delta_correction_month(
    data: xr.Dataset, gcm_hist: xr.Dataset, obs_hist: xr.Dataset
) -> xr.Dataset:
    """
    Apply the scaling delta correction to the data of a single month.

    Parameters
    ----------
    data : xr.Dataset
        Data to bias-correct.

    gcm_hist : xr.Dataset
        Historical period of the GCM taken as reference.

    obs_hist : xr.Dataset
        Observational period taken as reference.

    Returns
    -------
    xr.Dataset
        The bias-corrected data.
    """
    data_final = data.copy(deep=True)

    data_mean = data.mean("time")
    gcm_hist_mean = gcm_hist.mean("time")
    obs_hist_mean = obs_hist.mean("time")

    gcm_hist_sd = gcm_hist.std("time")
    obs_hist_sd = obs_hist.std("time")

    delta = data_mean - gcm_hist_mean

    data_final = (
        (((data_final - delta - gcm_hist_mean) / gcm_hist_sd) * obs_hist_sd)
        + obs_hist_mean
        + delta
    )

    return data_final


def _pred_to_xarray_on_template(
    data_pred: np.ndarray, time: np.ndarray, vars: list[str], mask: xr.Dataset
) -> xr.Dataset:
    """
    Wrap (B, C, H, W) predictions with the dimensions and coordinates of a
    template mask.

    Parameters
    ----------
    data_pred : np.ndarray
        Predictions of shape (B, C, H, W).

    time : np.ndarray
        Time stamps of the samples (length B).

    vars : list[str]
        Names of the output channels (length C).

    mask : xr.Dataset
        Spatial mask of the template (``compute_valid_mask(template)``).

    Returns
    -------
    xr.Dataset
        One float32 variable per channel on the template grid.
    """
    ds_list = []
    for c, var_name in enumerate(vars):
        # The mask only lends dims and coords: wrap the prediction directly
        # instead of broadcasting an int mask over time and overwriting it,
        # which cost ~2x the output size per variable on long runs.
        spatial = mask[_template_mask_variable(mask, var_name, c)]
        ds_list.append(
            xr.DataArray(
                data_pred[:, c].astype("float32", copy=False),
                dims=("time",) + spatial.dims,
                coords={**spatial.coords, "time": time},
                name=var_name,
            )
        )
    return xr.Dataset({da.name: da for da in ds_list})


def _template_mask_variable(mask: xr.Dataset, var_name: str, position: int) -> str:
    """
    Name of the template variable that gives an output variable its grid.

    Parameters
    ----------
    mask : xr.Dataset
        Spatial mask of the template (``compute_valid_mask(template)``).

    var_name : str
        Name of the output variable.

    position : int
        Position of the output variable among the output variables.

    Returns
    -------
    str
        The first that applies:

        1. the variable with the same name, so multi-variable templates give
           each field its own grid and mask;
        2. the only variable of a single-variable template, used for every
           output variable;
        3. the variable at the same position, for a multi-variable template
           whose names do not match the output variables (the first variable
           when the template has fewer).
    """
    mask_vars = list(mask.data_vars)
    if var_name in mask.data_vars:
        return var_name
    if len(mask_vars) == 1:
        return mask_vars[0]
    return mask_vars[position] if position < len(mask_vars) else mask_vars[0]


def _pred_to_xarray_on_grid(
    data_pred: np.ndarray,
    time: np.ndarray,
    vars: list[str],
    lats: np.ndarray,
    lons: np.ndarray,
) -> xr.Dataset:
    """
    Wrap (B, C, H, W) predictions with the grid rebuilt from the coordinates
    of the gridpoints.

    Parameters
    ----------
    data_pred : np.ndarray
        Predictions of shape (B, C, H, W).

    time : np.ndarray
        Time stamps of the samples (length B).

    vars : list[str]
        Names of the output channels (length C).

    lats : np.ndarray
        Latitude of each gridpoint (length ``H * W``, row-major).

    lons : np.ndarray
        Longitude of each gridpoint (length ``H * W``, row-major).

    Returns
    -------
    xr.Dataset
        One float32 variable per channel with dimensions (time, lat, lon), or
        (time, y, x) with 2D ``lat`` / ``lon`` coordinates.
    """
    H, W = data_pred.shape[2:]
    dims, coords = grid_coords_from_points(lats, lons, H, W)
    ds = xr.Dataset()
    for c, var_name in enumerate(vars):
        ds[var_name] = xr.DataArray(
            data_pred[:, c].astype("float32", copy=False),
            dims=("time",) + dims,
            coords={**coords, "time": time},
        )
    return ds


def _pred_to_xarray_on_points(
    data_pred: np.ndarray,
    time: np.ndarray,
    vars: list[str],
    lats: np.ndarray,
    lons: np.ndarray,
) -> xr.Dataset:
    """
    Build a dataset with a ``point`` dimension from (B, C, G) predictions.

    Parameters
    ----------
    data_pred : np.ndarray
        Predictions of shape (B, C, G).

    time : np.ndarray
        Time stamps of the samples (length B).

    vars : list[str]
        Names of the output channels (length C).

    lats : np.ndarray
        Latitude of each point (length G).

    lons : np.ndarray
        Longitude of each point (length G).

    Returns
    -------
    xr.Dataset
        One variable per channel with dimensions (time, point).
    """
    ds = xr.Dataset()
    for c, var_name in enumerate(vars):
        ds[var_name] = xr.DataArray(
            data_pred[:, c, :],
            dims=("time", "point"),
            coords={
                "time": time,
                "point": np.arange(data_pred.shape[-1]),
                "lat": ("point", lats),
                "lon": ("point", lons),
            },
        )
    return ds
