# SPDX-License-Identifier: MIT

"""
Conversion of NetCDF climate data into the d4p Zarr v2 store.

The ``dataset`` class selects the requested variables and dates from one or more
NetCDF files, adds analytically computed forcings (sin/cos of the coordinates,
of the julian day and the top-of-atmosphere solar radiation), counts and
optionally imputes NaNs, and writes the data together with its per-channel
statistics to a Zarr v2 store read by the rest of the library.

Author: Jorge Baño-Medina
"""

import glob
import logging
import os

import cftime
import numcodecs
import numpy as np
import pandas as pd
import xarray as xr
import zarr
from torch.utils.data import Dataset

from deep4production.utils.forcings import (
    compute_julian_day,
    compute_sincos_coords,
    compute_toa_solar_radiation,
)
from deep4production.utils.general import is_grid_regular
from deep4production.utils.imputers import Imputers
from deep4production.utils.trans import xarray_to_numpy
from deep4production.utils.units import UnitConverter

logger = logging.getLogger(__name__)

# Variables that are always computed analytically from coordinates / date.
# constant_in_time=True: identical across all time steps (e.g. sin(lat)).
# constant_in_time=False: changes per time step but is never read from NetCDF.
_KNOWN_COMPUTED_FORCINGS = {
    "sin_lat": {"computed_forcing": True, "constant_in_time": True},
    "cos_lat": {"computed_forcing": True, "constant_in_time": True},
    "sin_lon": {"computed_forcing": True, "constant_in_time": True},
    "cos_lon": {"computed_forcing": True, "constant_in_time": True},
    "sin_julian_day": {"computed_forcing": True, "constant_in_time": False},
    "cos_julian_day": {"computed_forcing": True, "constant_in_time": False},
    "toa_solar_radiation": {"computed_forcing": True, "constant_in_time": False},
}


class DatasetWriter(Dataset):
    """
    Converter of NetCDF climate data into a d4p Zarr v2 store.

    Selects the requested variables and dates from the source NetCDF files,
    computes the analytical forcings, counts and optionally imputes NaNs and
    computes per-channel statistics. The store is written by ``to_disk``.

    Parameters
    ----------
    date_init : str
        First date of the requested period.

    date_end : str
        Last date of the requested period.

    freq : str
        Temporal frequency of the requested dates, as understood by
        ``pd.date_range`` (e.g. ``"D"``).

    data : dict
        Dataset configuration. Keys read: ``vars`` (list of variable names, in
        channel order), ``paths`` (list of NetCDF paths or glob patterns),
        ``imputer`` (optional, per-variable imputer configuration with a
        ``default`` entry) and ``unit_conversion`` (optional, per-variable unit
        conversion configuration).

    Notes
    -----
    The class subclasses ``torch.utils.data.Dataset`` but does not implement
    ``__len__`` or ``__getitem__``; it is only used to build the store.
    """

    def __init__(self, date_init: str, date_end: str, freq: str, data: dict) -> None:
        self.data = data
        self.variables = data["vars"]
        self.num_vars = len(self.variables)

        self.source_files = self._find_source_files(self.data["paths"])
        self.num_sources = len(self.source_files)
        logger.info("Found %d source NetCDF files.", self.num_sources)

        self._set_temporal_info(date_init, date_end, freq)
        self._set_spatial_info()

        self.imputer = data.get("imputer", None)
        self.unit_conversion = data.get("unit_conversion", None)

    def get_spatial_dims(self, dataset: xr.Dataset) -> tuple[list[str], bool]:
        """
        Determine the spatial dimensions and the grid regularity of a dataset.

        Parameters
        ----------
        dataset : xr.Dataset
            Dataset to inspect.

        Returns
        -------
        list of str
            Names of the spatial dimensions: ``["y", "x"]``, ``["lat", "lon"]``
            or ``["point"]`` for unstructured grids.

        bool
            Whether the grid is regular.
        """
        if {"x", "y"}.issubset(dataset.dims):
            spatial_dims = ["y", "x"]
        elif {"lat", "lon"}.issubset(dataset.dims):
            spatial_dims = ["lat", "lon"]
        else:
            spatial_dims = ["point"]
        grid_type = is_grid_regular(dataset)
        return spatial_dims, grid_type

    def get_available_dates_in_sources(self, paths: list[str]) -> np.ndarray:
        """
        Collect the dates available in a set of NetCDF files.

        Files that cannot be read are skipped with a warning.

        Parameters
        ----------
        paths : list of str
            Paths of the NetCDF files.

        Returns
        -------
        np.ndarray
            Concatenated dates of all readable files, as ``datetime64[ns]``.
        """
        available_dates = []
        for p in paths:
            try:
                with xr.open_dataset(p) as ds:
                    times = ds["time"].values
                    times_str = [str(t) for t in times]
                    available_dates.append(times_str)
            except Exception as e:
                logger.warning("Could not read %s: %s", p, e)
        return np.array(np.concatenate(available_dates), dtype="datetime64[ns]")

    def compute_stats_per_channel(
        self, zarr_group: zarr.Group
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute the NaN-aware mean, standard deviation, minimum and maximum of
        each channel of the ``data`` array in a single pass.

        Parameters
        ----------
        zarr_group : zarr.Group
            Opened Zarr v2 group holding a ``data`` array of shape (T, C, G).

        Returns
        -------
        np.ndarray
            Per-channel mean, float32 of shape (C,).

        np.ndarray
            Per-channel standard deviation (Bessel-corrected), float32 of shape (C,).

        np.ndarray
            Per-channel minimum, float32 of shape (C,).

        np.ndarray
            Per-channel maximum, float32 of shape (C,).

        Notes
        -----
        The variance is accumulated as sums of values and squares in float64
        (var = E[X^2] - E[X]^2), which is stable for climate magnitudes and
        needs one pass over the store instead of three.
        """
        z = zarr_group["data"]
        S, C, _ = z.shape
        n = np.zeros(C, dtype=np.int64)
        sum1 = np.zeros(C, dtype=np.float64)
        sum2 = np.zeros(C, dtype=np.float64)
        min_vals = np.full(C, np.inf, dtype=np.float32)
        max_vals = np.full(C, -np.inf, dtype=np.float32)
        for i in range(S):
            x = z[i]  # (C, G) float32
            nan_mask = np.isnan(x)
            valid = ~nan_mask
            x_safe = np.where(nan_mask, 0.0, x.astype(np.float64))
            sum1 += x_safe.sum(axis=1)
            sum2 += (x_safe * x_safe).sum(axis=1)
            n += valid.sum(axis=1)
            min_vals = np.minimum(min_vals, np.where(nan_mask, np.inf, x).min(axis=1))
            max_vals = np.maximum(max_vals, np.where(nan_mask, -np.inf, x).max(axis=1))
        n_safe = np.maximum(n, 1)
        mean = sum1 / n_safe
        var = (sum2 - n * mean**2) / np.maximum(n - 1, 1)
        std = np.sqrt(np.maximum(var, 0.0))
        return mean.astype(np.float32), std.astype(np.float32), min_vals, max_vals

    def count_nans(self, zarr_group: zarr.Group) -> tuple[dict, dict]:
        """
        Locate the NaNs of each channel of the ``data`` array.

        Parameters
        ----------
        zarr_group : zarr.Group
            Opened Zarr v2 group holding a ``data`` array of shape (T, C, G).

        Returns
        -------
        dict
            Fixed NaNs: for each channel index, the gridpoint indices that are
            NaN at every time step (``np.ndarray``).

        dict
            Dynamic NaNs: for each channel index, a list of ``[time_idx,
            gridpoint_idx]`` pairs of the NaNs not at fixed-NaN gridpoints.
        """
        z = zarr_group["data"]
        S, C, G = z.shape
        nan_count = np.zeros((C, G), dtype=np.int64)
        dynamic_nan = {c: [] for c in range(C)}
        for s in range(S):
            x = z[s]
            nan_mask = np.isnan(x)
            nan_count += nan_mask.astype(np.int64)
            for c in range(C):
                gp_idx = np.where(nan_mask[c])[0]
                for g in gp_idx:
                    dynamic_nan[c].append([s, int(g)])
        fixed_nan = {c: np.where(nan_count[c] == S)[0] for c in range(C)}
        for c in range(C):
            fixed_set = set(fixed_nan[c])
            dynamic_nan[c] = [
                pair for pair in dynamic_nan[c] if pair[1] not in fixed_set
            ]
        return fixed_nan, dynamic_nan

    def impute_nans(
        self,
        zarr_group: zarr.Group,
        zarr_attrs: dict,
        lats: np.ndarray,
        lons: np.ndarray,
    ) -> dict:
        """
        Impute the dynamic NaNs of the ``data`` array in place.

        The imputer of each variable is taken from ``self.imputer`` (its own
        entry or ``default``) and resolved against
        ``deep4production.utils.imputers.Imputers``. Each (time step,
        variable) row is read once, all its NaN gridpoints are imputed against
        that row, and the row is written back once.

        Parameters
        ----------
        zarr_group : zarr.Group
            Opened Zarr v2 group, modified in place.

        zarr_attrs : dict
            Dynamic NaN indices, ``{variable: [[time_idx, gridpoint_idx], ...]}``.
            Modified in place.

        lats : np.ndarray
            Latitudes of the gridpoints.

        lons : np.ndarray
            Longitudes of the gridpoints.

        Returns
        -------
        dict
            ``zarr_attrs`` with the entries of the imputed variables emptied.
        """
        variables_map = zarr_group.attrs["variables"]
        data_arr = zarr_group["data"]
        for var in self.variables:
            idx_var = variables_map[var]
            imputer_default = self.imputer.get("default")
            imputer_selected = self.imputer.get(var, imputer_default)
            imputer_name = imputer_selected["name"]
            kwargs_imputer = {k: v for k, v in imputer_selected.items() if k != "name"}
            dyn_list = zarr_attrs.get(var, [])
            if not dyn_list:
                logger.info("[%s] No dynamic NaNs found, skipping imputation.", var)
                continue

            logger.info(
                "[%s] Starting dynamic NaN imputation using '%s'", var, imputer_name
            )
            # Group gridpoints by timestep so each (t, idx_var) row is read once.
            gps_by_t = {}
            for t, gp in dyn_list:
                gps_by_t.setdefault(int(t), []).append(int(gp))

            for t, gps in gps_by_t.items():
                row = data_arr[t, idx_var, :]
                logger.debug(
                    "[%s] t=%d (%s): imputing %d gridpoint(s)",
                    var,
                    t,
                    self.dates[t],
                    len(gps),
                )
                for gp in gps:
                    imp = Imputers(
                        data=row,
                        lat_gp=lats[gp],
                        lon_gp=lons[gp],
                        lats_ref=lats,
                        lons_ref=lons,
                    )
                    row[gp] = getattr(imp, imputer_name)(**kwargs_imputer)
                data_arr[t, idx_var, :] = row
            zarr_attrs[var] = []
        return zarr_attrs

    def get_units(self, ds: xr.Dataset, var: str) -> str:
        """
        Read the ``units`` attribute of a variable.

        Parameters
        ----------
        ds : xr.Dataset
            Dataset holding the variable.

        var : str
            Variable name.

        Returns
        -------
        str
            Units of the variable, or ``"N/A"`` (with a warning) when the
            attribute is missing.
        """
        units = ds[var].attrs.get("units", "N/A")
        if units == "N/A":
            logger.warning("No units attribute found for variable '%s'", var)
        return units

    def convert_units(
        self, var: str, xdata: np.ndarray, source_units: str
    ) -> tuple[np.ndarray, str]:
        """
        Apply the unit conversion configured for a variable.

        Conversions are configured per variable under ``data["unit_conversion"]``
        and resolved against ``deep4production.utils.units.UnitConverter``. They are
        applied when the store is created, before the statistics are computed,
        and the returned units are recorded in the store's ``units`` attribute.

        Parameters
        ----------
        var : str
            Variable name.

        xdata : np.ndarray
            Raw values of the variable read from NetCDF.

        source_units : str
            Units found in the source NetCDF.

        Returns
        -------
        np.ndarray
            Converted values as float32, or ``xdata`` unchanged when no
            conversion is configured for ``var``.

        str
            Target units, or ``source_units`` when no conversion is configured.
        """
        if self.unit_conversion is None or var not in self.unit_conversion:
            return xdata, source_units

        conv = self.unit_conversion[var]
        conv_name = conv["name"]
        kwargs_conv = {k: v for k, v in conv.items() if k != "name"}
        converted, target_units = getattr(UnitConverter(xdata), conv_name)(**kwargs_conv)
        logger.info(
            "[%s] Unit conversion '%s': %s -> %s",
            var,
            conv_name,
            source_units,
            target_units,
        )
        return converted.astype(np.float32), target_units

    def to_disk(self, zarr_path: str) -> str:
        """
        Write the dataset to disk as a Zarr v2 store.

        Parameters
        ----------
        zarr_path : str
            Output path of the Zarr store. An existing store is overwritten.

        Returns
        -------
        str
            ``zarr_path``.

        Notes
        -----
        Store layout::

            data/        (T, C, G) float32, chunks (1, C, G)
            dates/       (T,)      datetime64[s]
            latitudes/   (G,)      float32
            longitudes/  (G,)      float32
            mean/        (C,)      float32, per-channel NaN-aware statistics
            std/         (C,)      float32
            min/         (C,)      float32
            max/         (C,)      float32

        Group attributes: ``format_version`` (2), ``variables`` ({name: idx}),
        ``units``, ``frequency``, ``shape`` ([T, C, G]), ``is_regular``, ``H``
        and ``W`` (regular grids only), ``constant_fields``,
        ``variables_metadata``, ``idx_fixed_nan``, ``idx_dynamic_nan``,
        ``date_init_yaml``, ``date_end_yaml``, ``num_samples``,
        ``num_samples_yaml`` and ``name_dims``.
        """
        blk = numcodecs.Blosc(cname="zstd", clevel=5)

        zarr_group = zarr.open_group(zarr_path, mode="w")
        data_arr = zarr_group.create_dataset(
            "data",
            shape=(self.num_samples, self.num_vars, self.number_gridpoints),
            chunks=(1, self.num_vars, self.number_gridpoints),
            dtype="float32",
            compressor=blk,
            fill_value=np.nan,
        )

        self._write_group_attributes(zarr_group)
        self._write_coordinates(zarr_group, blk)

        constant_vars, units_dict = self._write_source_variables(zarr_group, data_arr)
        zarr_group.attrs["units"] = units_dict

        constant_vars |= self._write_computed_forcings(zarr_group, data_arr)
        self._write_variables_metadata(zarr_group, constant_vars)

        self._write_nan_indices(zarr_group)
        self._write_statistics(zarr_group, blk)

        logger.info("Saved store at %s", zarr_path)
        return zarr_path

    def _find_source_files(self, raw_sources: list[str]) -> list[str]:
        """
        Expand the configured source paths into a list of existing files.

        Parameters
        ----------
        raw_sources : list of str
            NetCDF paths or glob patterns (containing ``*``).

        Returns
        -------
        list of str
            Existing files, in configuration order; glob matches are sorted.
            Patterns without matches and missing files are skipped with a warning.
        """
        source_files = []
        for source in raw_sources:
            if "*" in source:
                matched_files = sorted(glob.glob(source))
                if not matched_files:
                    logger.warning("No files matched pattern: %s", source)
                source_files.extend(matched_files)
            elif os.path.isfile(source):
                source_files.append(source)
            else:
                logger.warning("File not found: %s", source)
        return source_files

    def _set_temporal_info(self, date_init: str, date_end: str, freq: str) -> None:
        """
        Set the requested period and the dates of it present in the sources.

        Sets ``date_init``, ``date_end``, ``freq``, ``num_samples_yaml``,
        ``dates`` and ``num_samples``.

        Parameters
        ----------
        date_init : str
            First date of the requested period.

        date_end : str
            Last date of the requested period.

        freq : str
            Temporal frequency of the requested dates.
        """
        self.date_init = pd.to_datetime(date_init)
        self.date_end = pd.to_datetime(date_end)
        self.freq = freq
        dates_yaml = pd.date_range(
            start=self.date_init, end=self.date_end, freq=self.freq
        ).to_numpy()
        self.num_samples_yaml = len(dates_yaml)
        available_dates = self.get_available_dates_in_sources(self.source_files)
        self.dates = np.array([d for d in dates_yaml if d in available_dates])
        self.num_samples = len(self.dates)
        msg = (
            "Found %d of %d requested samples from the YAML period in the source "
            "NetCDF files."
        )
        if self.num_samples == self.num_samples_yaml:
            logger.info(msg, self.num_samples, self.num_samples_yaml)
        else:
            logger.warning(msg, self.num_samples, self.num_samples_yaml)

    def _set_spatial_info(self) -> None:
        """
        Read the grid of the first source file.

        Sets ``spatial_dims``, ``is_regular``, ``H`` and ``W`` (regular grids
        only), ``number_gridpoints``, ``lat`` and ``lon``. Regular grids are
        stacked into a single ``point`` dimension, so ``lat`` and ``lon`` hold
        one value per gridpoint.
        """
        with xr.open_dataset(self.source_files[0]) as temp:
            self.spatial_dims, self.is_regular = self.get_spatial_dims(temp)
            if self.is_regular:
                self.H = len(temp[self.spatial_dims[0]].values)
                self.W = len(temp[self.spatial_dims[1]].values)
                temp = temp.stack(point=self.spatial_dims)
            self.number_gridpoints = len(temp[self.spatial_dims[0]].values)
            self.lat = temp.lat.values
            self.lon = temp.lon.values
            del temp

    def _write_group_attributes(self, zarr_group: zarr.Group) -> None:
        """
        Write the general group attributes (period, sizes, variables, grid).

        Parameters
        ----------
        zarr_group : zarr.Group
            Store being written, modified in place.
        """
        zarr_group.attrs["format_version"] = 2
        zarr_group.attrs["date_init_yaml"] = str(self.date_init)
        zarr_group.attrs["date_end_yaml"] = str(self.date_end)
        zarr_group.attrs["num_samples"] = self.num_samples
        zarr_group.attrs["num_samples_yaml"] = self.num_samples_yaml
        zarr_group.attrs["frequency"] = self.freq
        zarr_group.attrs["variables"] = {
            var: idx for idx, var in enumerate(self.variables)
        }
        zarr_group.attrs["name_dims"] = ["time", "variable", "gridpoint"]
        zarr_group.attrs["shape"] = [
            self.num_samples,
            self.num_vars,
            self.number_gridpoints,
        ]
        zarr_group.attrs["is_regular"] = self.is_regular
        if self.is_regular:
            zarr_group.attrs["H"] = self.H
            zarr_group.attrs["W"] = self.W

    def _write_coordinates(
        self, zarr_group: zarr.Group, compressor: numcodecs.Blosc
    ) -> None:
        """
        Write the ``dates``, ``latitudes`` and ``longitudes`` arrays.

        Parameters
        ----------
        zarr_group : zarr.Group
            Store being written, modified in place.

        compressor : numcodecs.Blosc
            Compressor of the arrays.
        """
        dates_dt = np.array(self.dates, dtype="datetime64[s]")
        zarr_group.create_dataset(
            "dates",
            data=dates_dt,
            chunks=(len(dates_dt),),
            dtype="datetime64[s]",
            compressor=compressor,
        )
        zarr_group.create_dataset(
            "latitudes",
            data=self.lat.astype(np.float32),
            chunks=(len(self.lat),),
            dtype="float32",
            compressor=compressor,
        )
        zarr_group.create_dataset(
            "longitudes",
            data=self.lon.astype(np.float32),
            chunks=(len(self.lon),),
            dtype="float32",
            compressor=compressor,
        )

    def _write_source_variables(
        self, zarr_group: zarr.Group, data_arr: zarr.Array
    ) -> tuple[set[str], dict]:
        """
        Copy the requested variables from the NetCDF sources into ``data_arr``.

        Parameters
        ----------
        zarr_group : zarr.Group
            Store being written; its ``variables`` attribute gives the channels.

        data_arr : zarr.Array
            ``data`` array of the store, written in place.

        Returns
        -------
        set of str
            Variables without a time dimension (e.g. orography).

        dict
            Units of each written variable, after unit conversion.
        """
        constant_vars = set()
        units_dict = {}

        for source in self.source_files:
            x = xr.open_dataset(source)
            for var in x.data_vars:
                if var not in self.variables:
                    logger.debug(
                        "Skipping variable %s in %s, not in target variable list.",
                        var,
                        source,
                    )
                    continue

                logger.info(
                    "Variable %s from %s matches target variables.", var, source
                )
                idx_var = zarr_group.attrs["variables"][var]
                x_ = x[[var]]
                units_dict[var] = self.get_units(ds=x_, var=var)

                if "time" in x_.dims:
                    units_dict[var] = self._write_time_variable(
                        x_, var, idx_var, source, data_arr, units_dict[var]
                    )
                else:
                    constant_vars.add(var)
                    units_dict[var] = self._write_constant_variable(
                        x_, var, idx_var, data_arr, units_dict[var]
                    )

            x.close()
            del x

        return constant_vars, units_dict

    def _write_time_variable(
        self,
        x_: xr.Dataset,
        var: str,
        idx_var: int,
        source: str,
        data_arr: zarr.Array,
        units: str,
    ) -> str:
        """
        Write the requested dates of a time-dependent variable into ``data_arr``.

        Parameters
        ----------
        x_ : xr.Dataset
            Dataset holding only ``var``, read from ``source``.

        var : str
            Variable name.

        idx_var : int
            Channel index of ``var`` in the store.

        source : str
            Path of the source file, used for logging.

        data_arr : zarr.Array
            ``data`` array of the store, written in place.

        units : str
            Units of ``var`` in the source file.

        Returns
        -------
        str
            Units of the written values (``units`` when no conversion applies or
            when no date of ``source`` is requested).
        """
        avail_dates = x_.time.values.astype("datetime64[ns]")
        matching_dates = np.intersect1d(self.dates, avail_dates)
        if len(matching_dates) == 0:
            logger.warning(
                "No dates in %s match the requested period; skipping.",
                source,
            )
            return units
        idx_samples = [np.where(self.dates == t)[0][0] for t in matching_dates]
        if isinstance(x_.time.values[0], cftime.DatetimeNoLeap):
            x_ = x_.convert_calendar("standard")
        x_ = x_.sel(time=matching_dates)
        if self.is_regular:
            x_ = x_.stack(point=self.spatial_dims)
        xdata = xarray_to_numpy(x_).astype(np.float32)
        x_.close()
        del x_
        xdata, units = self.convert_units(var, xdata, units)
        for i, t_idx in enumerate(idx_samples):
            data_arr[t_idx, idx_var, :] = xdata[i]
        return units

    def _write_constant_variable(
        self,
        x_: xr.Dataset,
        var: str,
        idx_var: int,
        data_arr: zarr.Array,
        units: str,
    ) -> str:
        """
        Write a variable without time dimension, repeated at every time step.

        Parameters
        ----------
        x_ : xr.Dataset
            Dataset holding only ``var``.

        var : str
            Variable name.

        idx_var : int
            Channel index of ``var`` in the store.

        data_arr : zarr.Array
            ``data`` array of the store, written in place.

        units : str
            Units of ``var`` in the source file.

        Returns
        -------
        str
            Units of the written values.
        """
        if self.is_regular:
            x_ = x_.stack(point=self.spatial_dims)
        xdata = xarray_to_numpy(x_).astype(np.float32)
        x_.close()
        del x_
        xdata, units = self.convert_units(var, xdata, units)
        data_arr[:, idx_var, :] = np.tile(xdata, (self.num_samples, 1))
        return units

    def _write_computed_forcings(
        self, zarr_group: zarr.Group, data_arr: zarr.Array
    ) -> set[str]:
        """
        Compute the analytical forcings among the requested variables and write
        them into ``data_arr``.

        Parameters
        ----------
        zarr_group : zarr.Group
            Store being written; its ``variables`` attribute gives the channels.

        data_arr : zarr.Array
            ``data`` array of the store, written in place.

        Returns
        -------
        set of str
            Computed forcings that are constant in time (sin/cos of lat/lon).
        """
        constant_forcings = set()
        for var in self.variables:
            idx_var = zarr_group.attrs["variables"][var]
            if var in ("sin_lat", "cos_lat", "sin_lon", "cos_lon"):
                constant_forcings.add(var)
            out = self._compute_forcing(var)
            if out is not None:
                data_arr[:, idx_var, :] = out[:, 0, :]
                logger.info("Forcing %s ready.", var)
        return constant_forcings

    def _compute_forcing(self, var: str) -> np.ndarray | None:
        """
        Compute an analytical forcing over all dates and gridpoints.

        Parameters
        ----------
        var : str
            Variable name. Only the names of ``_KNOWN_COMPUTED_FORCINGS``
            produce a forcing.

        Returns
        -------
        np.ndarray or None
            Forcing of shape (T, 1, G), or None if ``var`` is not a computed
            forcing.
        """
        if var == "sin_lat":
            return compute_sincos_coords(self.lat, type="sin", samples=self.num_samples)
        if var == "cos_lat":
            return compute_sincos_coords(self.lat, type="cos", samples=self.num_samples)
        if var == "sin_lon":
            return compute_sincos_coords(self.lon, type="sin", samples=self.num_samples)
        if var == "cos_lon":
            return compute_sincos_coords(self.lon, type="cos", samples=self.num_samples)
        if var == "sin_julian_day":
            return compute_julian_day(
                dates=pd.to_datetime(self.dates),
                type="sin",
                points=self.number_gridpoints,
            )
        if var == "cos_julian_day":
            return compute_julian_day(
                dates=pd.to_datetime(self.dates),
                type="cos",
                points=self.number_gridpoints,
            )
        if var == "toa_solar_radiation":
            return compute_toa_solar_radiation(
                dates=pd.to_datetime(self.dates), lats=self.lat
            )
        return None

    def _write_variables_metadata(
        self, zarr_group: zarr.Group, constant_vars: set[str]
    ) -> None:
        """
        Write the ``variables_metadata`` and ``constant_fields`` attributes.

        Parameters
        ----------
        zarr_group : zarr.Group
            Store being written, modified in place.

        constant_vars : set of str
            Variables that are constant in time.
        """
        variables_metadata = {}
        for var in self.variables:
            if var in _KNOWN_COMPUTED_FORCINGS:
                variables_metadata[var] = _KNOWN_COMPUTED_FORCINGS[var].copy()
            elif var in constant_vars:
                variables_metadata[var] = {
                    "computed_forcing": False,
                    "constant_in_time": True,
                }
            else:
                variables_metadata[var] = {
                    "computed_forcing": False,
                    "constant_in_time": False,
                }

        zarr_group.attrs["variables_metadata"] = variables_metadata
        zarr_group.attrs["constant_fields"] = sorted(
            v for v, m in variables_metadata.items() if m["constant_in_time"]
        )

    def _write_nan_indices(self, zarr_group: zarr.Group) -> None:
        """
        Write the ``idx_fixed_nan`` and ``idx_dynamic_nan`` attributes, imputing
        the dynamic NaNs first when an imputer is configured.

        Parameters
        ----------
        zarr_group : zarr.Group
            Store being written, modified in place.
        """
        logger.info("Counting NaNs.")
        idx_fixed_nan, idx_dynamic_nan = self.count_nans(zarr_group)
        zarr_group.attrs["idx_fixed_nan"] = {
            var: idx_fixed_nan[c].tolist() for c, var in enumerate(self.variables)
        }
        zarr_group.attrs["idx_dynamic_nan"] = {
            var: idx_dynamic_nan[c] for c, var in enumerate(self.variables)
        }

        if self.imputer is not None:
            zarr_group.attrs["idx_dynamic_nan"] = self.impute_nans(
                zarr_group=zarr_group,
                zarr_attrs=zarr_group.attrs["idx_dynamic_nan"],
                lats=zarr_group["latitudes"][:],
                lons=zarr_group["longitudes"][:],
            )

    def _write_statistics(
        self, zarr_group: zarr.Group, compressor: numcodecs.Blosc
    ) -> None:
        """
        Compute the per-channel statistics and write the ``mean``, ``std``,
        ``min`` and ``max`` arrays.

        Parameters
        ----------
        zarr_group : zarr.Group
            Store being written, modified in place.

        compressor : numcodecs.Blosc
            Compressor of the arrays.
        """
        logger.info("Computing stats.")
        mean_arr, std_arr, min_arr, max_arr = self.compute_stats_per_channel(zarr_group)

        for name, values in (
            ("mean", mean_arr),
            ("std", std_arr),
            ("min", min_arr),
            ("max", max_arr),
        ):
            zarr_group.create_dataset(
                name,
                data=values,
                chunks=(self.num_vars,),
                dtype="float32",
                compressor=compressor,
            )
