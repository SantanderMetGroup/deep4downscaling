# SPDX-License-Identifier: MIT

"""
Zarr I/O for deep4downscaling.

Two store layouts are supported:

* **d4d** (native; written by ``DatasetWriter.to_disk`` in Zarr format 2 with
  ``format_version`` 3). Stores written by earlier versions
  of the library (``format_version`` 2) are still read.
* **anemoi-datasets** (read-only via :class:`AnemoiZarrStore`, exposing the
  d4d contract so the rest of the framework (pydataset, downscaler,
  zarr_inspect) stays format-agnostic).

The single entry point is :func:`open_zarr_store`. The module also defines
the parts of the store format shared by the writers and the readers: the
statistic names (:data:`STATISTICS`), the units of a variable without units
(:data:`MISSING_UNITS`), the layout version (:data:`FORMAT_VERSION`) and the
array helpers :func:`create_data_array` and :func:`write_array`.

Authors: Jorge Baño-Medina, Jesús Casado
"""

import functools
import importlib
import logging
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numcodecs
import numpy as np
import zarr

logger = logging.getLogger(__name__)

STATISTICS = ("mean", "std", "min", "max")
"""Names of the per-variable statistics arrays of a d4d store, shape (C,)."""

MISSING_UNITS = "NaN"
"""Value of the ``units`` attribute for a variable without units."""

FORMAT_VERSION = 3
"""Layout version written by this library (``format_version`` attribute).

Version 3 holds the statistics and the coordinates in float64 and ``"NaN"`` as
the units of a variable without units; version 2 held them in float32 and
``"N/A"``. Both are stored in Zarr format 2."""

# Anemoi uses "24h"/"6h"/"1d", d4d uses "1D"/"6H". The d4d loop (get_pairs /
# get_dates_from_yaml) only supports "1D" today, so anything that is not daily
# is passed through and trips the existing error downstream.
_FREQ_RE = re.compile(r"^\s*(\d+)\s*([hdmHDM])\s*$")

# d4d statistic names -> anemoi array names.
_ANEMOI_STATISTICS = dict(zip(STATISTICS, ("mean", "stdev", "minimum", "maximum")))

# Units written by format_version 2 stores for a variable without units.
_LEGACY_MISSING_UNITS = "N/A"

_COMPRESSOR = numcodecs.Blosc(cname="zstd", clevel=5)
_DATA_DIMENSION_NAMES = ("time", "variable", "gridpoint")
# Attribute where xarray reads the dimension names of a Zarr format 2 array.
_DIMENSIONS_ATTR = "_ARRAY_DIMENSIONS"

_SEPARATOR = "-" * 175


class _AnemoiDataView:
    """
    View of an anemoi ``(T, V, E, G)`` data array as ``(T, V, G)``.

    One ensemble member is selected. d4d code does ``data[i][j][idx_vars]``;
    this view returns the right shapes for both indexing styles and for
    ``np.array(view)`` materialisation in the load-in-memory path.

    Parameters
    ----------
    zarr_arr : zarr.Array
        Anemoi data array of shape ``(T, V, E, G)``.

    member : int, optional
        Ensemble member to expose. By default 0.

    Raises
    ------
    ValueError
        If ``zarr_arr`` is not 4D.
    """

    def __init__(self, zarr_arr: zarr.Array, member: int = 0) -> None:
        self._z = zarr_arr
        self._member = member
        if zarr_arr.ndim != 4:
            raise ValueError(
                "AnemoiZarrStore expects 4D data (T, V, E, G); "
                f"got ndim={zarr_arr.ndim}"
            )
        self.shape = (zarr_arr.shape[0], zarr_arr.shape[1], zarr_arr.shape[3])
        self.dtype = zarr_arr.dtype
        self.ndim = 3

    def __array__(self, dtype: Any = None) -> np.ndarray:
        """
        Read the whole selected member into memory.

        Parameters
        ----------
        dtype : Any, optional
            Target dtype. If not provided, the stored dtype is kept.

        Returns
        -------
        np.ndarray
            Array of shape ``(T, V, G)``.
        """
        out = self._z[:, :, self._member, :]
        return out.astype(dtype, copy=False) if dtype is not None else out

    def __getitem__(self, key: Any) -> np.ndarray:
        """
        Index the view as a ``(T, V, G)`` array.

        Parameters
        ----------
        key : Any
            Integer, slice, tuple of up to three integers/slices, or any NumPy
            index (fancy indexing, Ellipsis, boolean masks).

        Returns
        -------
        np.ndarray
            Selected data.

        Notes
        -----
        Integers, slices and basic tuples index zarr directly. Other keys go
        through :meth:`__array__`, which reads the whole store (108 GiB for a
        55-year 12 km one).
        """
        # Hot path: data[j] -> (V, G)
        if isinstance(key, (int, np.integer)):
            return self._z[key, :, self._member, :]
        basic = (int, np.integer, slice)
        if isinstance(key, slice):
            key = (key,)
        if (
            isinstance(key, tuple)
            and len(key) <= 3
            and all(isinstance(k, basic) for k in key)
        ):
            t, v, g = (*key, *([slice(None)] * (3 - len(key))))
            return self._z[t, v, self._member, g]
        return np.asarray(self.__array__())[key]

    def __len__(self) -> int:
        """
        Number of time steps.

        Returns
        -------
        int
            Size of the first axis.
        """
        return self.shape[0]


class AnemoiZarrStore:
    """
    Read-only adapter exposing an anemoi zarr store as a d4d store.

    Re-exposes ``obj["data"]``, ``["dates"]``, ``["latitudes"]``,
    ``["longitudes"]``, ``["mean"]`` and the renamed ``["std"]``, ``["min"]``,
    ``["max"]``, plus d4d attributes (``variables``, ``frequency``,
    ``shape``, ``is_regular``, ``H``/``W`` when ``field_shape`` is present,
    ``variables_metadata``, ``units``, ``constant_fields``,
    ``format_version`` = :data:`FORMAT_VERSION`, ...) and the anemoi
    ``allow_nans`` attribute when the store has it.

    anemoi stores have no NaN inventory, so ``idx_fixed_nan`` and
    ``idx_dynamic_nan`` are not exposed. :func:`count_nans` counts the NaNs
    by reading the data.

    Parameters
    ----------
    group : zarr.Group
        Zarr group produced by anemoi-datasets.

    member : int, optional
        Ensemble member to expose. By default 0.
    """

    def __init__(self, group: zarr.Group, member: int = 0) -> None:
        self._z = group
        self._member = member
        self._attrs = self._build_attrs()

    @property
    def attrs(self) -> dict:
        """
        d4d attributes of the store.

        Returns
        -------
        dict
            Translated attributes.
        """
        return self._attrs

    def __getitem__(self, key: str) -> Any:
        """
        Access a sub-array with its d4d name.

        Parameters
        ----------
        key : str
            d4d array name. Unknown keys are passed through to the anemoi
            group, so raw anemoi arrays can also be reached.

        Returns
        -------
        Any
            ``_AnemoiDataView`` for ``"data"``, the zarr array otherwise.
        """
        if key == "data":
            return _AnemoiDataView(self._z["data"], member=self._member)
        if key in _ANEMOI_STATISTICS:
            return self._z[_ANEMOI_STATISTICS[key]]
        return self._z[key]

    def __contains__(self, key: str) -> bool:
        """
        Whether a d4d or raw anemoi array name is available.

        Parameters
        ----------
        key : str
            Array name.

        Returns
        -------
        bool
            True if the key is a d4d array name or exists in the group.
        """
        if key in ("data", "dates", "latitudes", "longitudes"):
            return True
        if key in _ANEMOI_STATISTICS:
            return True
        return key in self._z

    def _build_attrs(self) -> dict:
        """
        Translate the anemoi attributes into d4d attributes.

        Returns
        -------
        dict
            d4d attributes.
        """
        z_attrs = dict(self._z.attrs)
        out = {"format_version": FORMAT_VERSION}
        name_to_index = _variables_name_to_index(z_attrs)
        out["variables"] = name_to_index
        out["frequency"] = _normalize_frequency(z_attrs.get("frequency"))
        out.update(_metadata_attrs(z_attrs.get("variables_metadata", {})))
        out.update(_grid_attrs(z_attrs.get("field_shape")))
        out.update(self._shape_and_date_attrs(z_attrs))

        for k in ("resolution", "uuid", "dataset", "allow_nans"):
            if k in z_attrs:
                out[k] = z_attrs[k]

        return out

    def _shape_and_date_attrs(self, z_attrs: dict) -> dict:
        """
        Shape, sample count and date attributes.

        Parameters
        ----------
        z_attrs : dict
            Anemoi attributes.

        Returns
        -------
        dict
            ``shape`` (``(T, V, G)``, dropping the ensemble axis),
            ``name_dims``, ``num_samples``, ``num_samples_yaml``,
            ``date_init_yaml``, ``date_end_yaml`` (first/last available date)
            and ``missing_dates``.

        Notes
        -----
        ``missing_dates`` are dates anemoi could not fill (a gap in the
        fixed-frequency axis, e.g. 29 February for noleap source data). They
        are physically present in ``data`` and entirely NaN, so consumers must
        skip them.
        """
        out = {}
        ds_shape = self._z["data"].shape
        out["shape"] = [ds_shape[0], ds_shape[1], ds_shape[3]]
        out["name_dims"] = ["time", "variable", "gridpoint"]
        out["num_samples"] = ds_shape[0]
        out["num_samples_yaml"] = ds_shape[0]

        dates = self._z["dates"][:]
        out["date_init_yaml"] = str(dates[0].astype("datetime64[D]"))
        out["date_end_yaml"] = str(dates[-1].astype("datetime64[D]"))
        out["missing_dates"] = sorted(
            str(np.datetime64(d, "D")) for d in z_attrs.get("missing_dates", [])
        )
        return out


def open_zarr_store(
    path: str, fmt: str = "auto", member: int = 0, cache_mb: int | None = None
) -> zarr.Group | AnemoiZarrStore:
    """
    Open a zarr store as a d4d store.

    Returns either the native zarr group (d4d) or an :class:`AnemoiZarrStore`
    (anemoi). Both expose the d4d contract.

    Parameters
    ----------
    path : str
        Path to the zarr store.

    fmt : str, optional
        ``"auto"``, ``"d4d"`` or ``"anemoi"``. ``"auto"`` (default) inspects
        the attributes to choose. Set it explicitly in the YAML for stricter
        checking.

    member : int, optional
        For anemoi stores with an ensemble dimension > 1, which member to
        expose. Ignored for d4d stores. By default 0.

    cache_mb : int, optional
        If set, wrap the underlying zarr store in a ``zarr.LRUStoreCache``
        with the given size budget in megabytes. Recently-accessed chunks
        stay in RAM; the least recently used ones are evicted. Useful for
        ``load_in_memory=False`` runs over slow / shared filesystems. If not
        provided, no cache is used.

    Returns
    -------
    zarr.Group | AnemoiZarrStore
        The opened store.

    Raises
    ------
    ValueError
        If ``fmt`` is not one of the supported formats.
    """
    if cache_mb is not None:
        # Mirrors anemoi-datasets/usage/store.py. Requires zarr-python 2
        # (zarr-python 3 removed LRUStoreCache).
        base = zarr.open(path, mode="r")
        cached_store = zarr.LRUStoreCache(
            base.store, max_size=int(cache_mb) * 1024 * 1024
        )
        group = zarr.open(cached_store, mode="r")
    else:
        group = zarr.open(path, mode="r")
    chosen = _detect_format(group) if fmt == "auto" else fmt
    if chosen == "anemoi":
        return AnemoiZarrStore(group, member=member)
    if chosen == "d4d":
        return group
    raise ValueError(f"Unknown zarr format: {fmt!r}")


def zarr_inspect(zarr_path: str, fmt: str = "auto", scan_nans: bool = False) -> str:
    """
    Build a report with the metadata and statistics of a zarr store.

    Works on both d4d stores and anemoi-datasets stores (via the adapter).

    Parameters
    ----------
    zarr_path : str
        Path to the zarr group.

    fmt : str, optional
        Format detection mode: ``"auto"``, ``"d4d"`` or ``"anemoi"``.
        By default ``"auto"``.

    scan_nans : bool, optional
        Whether to count the NaNs by reading the whole ``data`` array with
        :func:`count_nans`, instead of using the NaN inventory of the store.
        By default False.

    Returns
    -------
    str
        Multi-line report (no trailing newline). Nothing is printed.

    Notes
    -----
    Without ``scan_nans``, the NaN columns come from the ``idx_fixed_nan`` and
    ``idx_dynamic_nan`` attributes written by ``d4d-create``. Stores without
    them (anemoi-datasets stores) show ``n/a`` in those columns.
    """
    store = open_zarr_store(zarr_path, fmt=fmt)
    nan_counts = count_nans(store) if scan_nans else _recorded_nan_counts(store)
    lines = (
        _general_info_lines(store)
        + _nan_inventory_lines(store, scanned=scan_nans)
        + [""]
        + _variables_summary_lines(store, nan_counts)
    )
    return "\n".join(lines)


def count_nans(store: zarr.Group | AnemoiZarrStore) -> tuple[np.ndarray, np.ndarray]:
    """
    Count the NaNs of each variable of a store by reading its ``data`` array.

    Parameters
    ----------
    store : zarr.Group | AnemoiZarrStore
        Store opened with :func:`open_zarr_store`.

    Returns
    -------
    np.ndarray
        Per variable (channel order), the number of gridpoints that are NaN at
        every time step.

    np.ndarray
        Per variable, the number of NaN values at the other gridpoints, summed
        over time.

    Notes
    -----
    The time steps listed in the ``missing_dates`` attribute are skipped, as
    during training and inference. The array is read one time step at a time,
    so memory stays at a few (C, G) arrays, but the whole store is read.
    """
    data = store["data"]
    _, num_channels, num_gridpoints = data.shape
    steps = np.flatnonzero(_valid_time_steps(store))

    nan_count = np.zeros((num_channels, num_gridpoints), dtype=np.int64)
    for t in steps:
        nan_count += np.isnan(np.asarray(data[t]))
    fixed = nan_count == len(steps)
    num_fixed = fixed.sum(axis=1)
    num_dynamic = np.where(fixed, 0, nan_count).sum(axis=1)
    return num_fixed, num_dynamic


def read_statistics(
    store: zarr.Group | AnemoiZarrStore, variable: str
) -> dict[str, float]:
    """
    Read the statistics of one variable of a store.

    Parameters
    ----------
    store : zarr.Group | AnemoiZarrStore
        Store opened with :func:`open_zarr_store`.

    variable : str
        Variable name, a key of the ``variables`` attribute of the store.

    Returns
    -------
    dict
        ``{"mean": ..., "std": ..., "min": ..., "max": ...}`` (the names of
        :data:`STATISTICS`), as Python floats.

    Raises
    ------
    KeyError
        If ``variable`` is not a variable of the store.
    """
    idx = store.attrs["variables"][variable]
    return {name: float(store[name][idx]) for name in STATISTICS}


def compute_statistics(
    store: zarr.Group | AnemoiZarrStore,
    variable: str,
    operator: Callable[[np.ndarray], np.ndarray],
    block_size: int = 365,
) -> dict[str, float]:
    """
    Compute the statistics of one variable of a store after applying an operator.

    The statistics stored by ``d4d-create`` describe the raw data. A variable
    transformed by an operator (e.g. ``sqrt`` on ``pr``) needs the statistics
    of the transformed data instead: ``mean(sqrt(x)) != sqrt(mean(x))``.

    Parameters
    ----------
    store : zarr.Group | AnemoiZarrStore
        Store opened with :func:`open_zarr_store`, with a ``data`` array of
        shape (T, C, G).

    variable : str
        Variable name, a key of the ``variables`` attribute of the store.

    operator : Callable[[np.ndarray], np.ndarray]
        Forward operator, e.g. ``deep4downscaling.utils.operators.sqrt``.

    block_size : int, optional
        Number of time steps read at once. By default 365.

    Returns
    -------
    dict
        ``{"mean": ..., "std": ..., "min": ..., "max": ...}`` of the transformed
        data over the whole store, as Python floats.

    Raises
    ------
    ValueError
        If the store has no ``data`` array, or the variable has no finite value
        after the operator.

    Notes
    -----
    Same definition as the statistics written by ``d4d-create``: NaN-aware,
    accumulated in float64, Bessel-corrected standard deviation. NaNs created
    by the operator (e.g. ``sqrt`` of negative values) are excluded and logged
    as a warning. The time steps listed in the ``missing_dates`` attribute are
    skipped, as during training.
    """
    if "data" not in store:
        raise ValueError(
            f"Cannot compute the statistics of '{variable}' after an operator: the "
            "reference store has no 'data' array. `normalizer.path_reference` "
            "must be a data store (statistics-only stores are not supported)."
        )
    idx = store.attrs["variables"][variable]
    data = store["data"]
    n_steps = data.shape[0]
    valid_steps = _valid_time_steps(store)

    n = 0
    n_new_nan = 0
    sum1 = 0.0
    sum2 = 0.0
    min_val = np.inf
    max_val = -np.inf
    for t0 in range(0, n_steps, block_size):
        raw = np.asarray(data[t0 : t0 + block_size, idx, :], dtype=np.float64)  # (T, G)
        raw = raw[valid_steps[t0 : t0 + block_size]]
        with np.errstate(invalid="ignore", divide="ignore"):
            x = operator(raw)
        valid = np.isfinite(x)
        n_new_nan += int((~valid & np.isfinite(raw)).sum())
        x_valid = x[valid]
        if x_valid.size == 0:
            continue
        n += x_valid.size
        sum1 += x_valid.sum()
        sum2 += (x_valid * x_valid).sum()
        min_val = min(min_val, x_valid.min())
        max_val = max(max_val, x_valid.max())

    if n == 0:
        raise ValueError(f"'{variable}' has no finite value after the operator.")
    if n_new_nan:
        logger.warning(
            "%d values of '%s' are not finite after the operator and are excluded "
            "from its statistics.",
            n_new_nan,
            variable,
        )
    mean, std = _statistics_from_sums(n, sum1, sum2)
    return {
        "mean": float(mean),
        "std": float(std),
        "min": float(min_val),
        "max": float(max_val),
    }


def read_operator_statistics(
    path: str, variable: str, operator_module: str, operator_name: str
) -> dict[str, float]:
    """
    Compute the statistics of one variable after an operator, once per process.

    Parameters
    ----------
    path : str
        Path of the reference store (``normalizer.path_reference``).

    variable : str
        Variable name.

    operator_module : str
        Module holding the operator, e.g. ``deep4downscaling.utils.operators``.

    operator_name : str
        Name of the operator function, e.g. ``sqrt``.

    Returns
    -------
    dict
        ``{"mean": ..., "std": ..., "min": ..., "max": ...}`` in operator space.

    Notes
    -----
    The result is cached, because the trainer and the training and validation
    datasets resolve the same normalizer block.
    """
    return dict(
        _cached_operator_statistics(
            str(Path(path).resolve()), variable, operator_module, operator_name
        )
    )


def create_data_array(group: zarr.Group, shape: tuple[int, int, int]) -> zarr.Array:
    """
    Create the empty ``data`` array of a d4d store.

    Parameters
    ----------
    group : zarr.Group
        Store being written, modified in place.

    shape : tuple of int
        Shape (T, C, G) of the array.

    Returns
    -------
    zarr.Array
        float32 array filled with NaN, chunked by date (one (1, C, G) chunk
        per date) and compressed with Blosc (zstd, level 5).
    """
    _, num_channels, num_gridpoints = shape
    array = group.create_dataset(
        "data",
        shape=shape,
        dtype="float32",
        chunks=(1, num_channels, num_gridpoints),
        compressor=_COMPRESSOR,
        fill_value=np.nan,
    )
    array.attrs[_DIMENSIONS_ATTR] = list(_DATA_DIMENSION_NAMES)
    return array


def write_array(
    group: zarr.Group, name: str, values: np.ndarray, dimension_name: str
) -> None:
    """
    Write a 1D array of a d4d store (dates, coordinates or statistics).

    Parameters
    ----------
    group : zarr.Group
        Store being written, modified in place.

    name : str
        Name of the array.

    values : np.ndarray
        1D values to write. Their dtype is kept.

    dimension_name : str
        Name of the dimension of the array (``"time"``, ``"gridpoint"`` or
        ``"variable"``).

    Notes
    -----
    The array is written as a single chunk compressed with Blosc (zstd,
    level 5).
    """
    array = group.create_dataset(
        name,
        data=values,
        chunks=values.shape,
        dtype=values.dtype,
        compressor=_COMPRESSOR,
    )
    array.attrs[_DIMENSIONS_ATTR] = [dimension_name]


@functools.lru_cache(maxsize=None)
def _cached_operator_statistics(
    path: str, variable: str, operator_module: str, operator_name: str
) -> dict[str, float]:
    """
    Compute the statistics of one variable after an operator, cached by
    ``functools.lru_cache``.

    Parameters
    ----------
    path : str
        Absolute path of the reference store, so that two spellings of the same
        path share one cache entry.

    variable : str
        Variable name.

    operator_module : str
        Module holding the operator.

    operator_name : str
        Name of the operator function.

    Returns
    -------
    dict
        ``{"mean": ..., "std": ..., "min": ..., "max": ...}`` in operator space.
        The cached dict is shared between calls: :func:`read_operator_statistics`
        returns a copy.
    """
    operator = getattr(importlib.import_module(operator_module), operator_name)
    logger.info(
        "Computing %s-space statistics of '%s' from %s", operator_name, variable, path
    )
    stats = compute_statistics(open_zarr_store(path, fmt="auto"), variable, operator)
    logger.info("Statistics of %s(%s): %s", operator_name, variable, stats)
    return stats


def _valid_time_steps(store: zarr.Group | AnemoiZarrStore) -> np.ndarray:
    """
    Mask of the time steps of a store that are not missing dates.

    Parameters
    ----------
    store : zarr.Group | AnemoiZarrStore
        Store opened with :func:`open_zarr_store`, with a ``dates`` array.

    Returns
    -------
    np.ndarray
        Boolean array of shape (T,), False for the time steps whose day is
        listed in the ``missing_dates`` attribute.

    Notes
    -----
    anemoi stores list the dates they could not fill in ``missing_dates``, and
    training and inference skip them. d4d stores have no missing dates, so
    every step is valid.
    """
    missing = list(store.attrs.get("missing_dates", ()))
    days = store["dates"][:].astype("datetime64[D]").astype(str)
    return ~np.isin(days, missing)


def _statistics_from_sums(
    count: np.ndarray | int,
    sum_values: np.ndarray | float,
    sum_squares: np.ndarray | float,
) -> tuple[np.ndarray | float, np.ndarray | float]:
    """
    Compute the mean and the Bessel-corrected standard deviation from running
    sums.

    Parameters
    ----------
    count : np.ndarray or int
        Number of values, per channel or for one variable.

    sum_values : np.ndarray or float
        Sum of the values, accumulated in float64.

    sum_squares : np.ndarray or float
        Sum of the squared values, accumulated in float64.

    Returns
    -------
    np.ndarray or float
        Mean, ``sum_values / count`` (0 when ``count`` is 0).

    np.ndarray or float
        Standard deviation,
        ``sqrt((sum_squares - count * mean**2) / (count - 1))``, clamped at 0.

    Notes
    -----
    Shared by ``DatasetWriter.compute_stats_per_channel`` (the statistics
    written by ``d4d-create``) and :func:`compute_statistics`, so both follow
    one definition. The one-pass variance is stable for climate magnitudes in
    float64.
    """
    mean = sum_values / np.maximum(count, 1)
    variance = (sum_squares - count * mean**2) / np.maximum(count - 1, 1)
    std = np.sqrt(np.maximum(variance, 0.0))
    return mean, std


def _normalize_frequency(freq: Any) -> Any:
    """
    Normalize an anemoi frequency string to the d4d spelling.

    Parameters
    ----------
    freq : Any
        Frequency (e.g. ``"24h"``, ``"6h"``, ``"1d"``). ``None`` and
        non-string values are returned unchanged, as are strings that do not
        match ``<number><h|d|m>``.

    Returns
    -------
    Any
        ``"24h"`` -> ``"1D"``, ``"6h"`` -> ``"6H"``, ``"1d"`` -> ``"1D"``, etc.
    """
    if freq is None:
        return None
    if not isinstance(freq, str):
        return freq
    m = _FREQ_RE.match(freq)
    if not m:
        return freq
    n, unit = int(m.group(1)), m.group(2).lower()
    if unit == "h" and n == 24:
        return "1D"
    return f"{n}{unit.upper()}"


def _variables_name_to_index(z_attrs: dict) -> dict:
    """
    Variable-to-channel mapping of an anemoi store.

    Anemoi prefers ``attrs["variables"]`` (an ordered iterable of names) and
    falls back to ``attrs["name_to_index"]`` (a ``{name: idx}`` dict); this
    mirrors that order. The iterable may be a list, tuple or ndarray depending
    on the zarr serialiser, so anything iterable is accepted.

    Parameters
    ----------
    z_attrs : dict
        Anemoi attributes.

    Returns
    -------
    dict
        ``{name: channel_idx}``. Empty if ``variables`` is not iterable.
    """
    variables_seq = z_attrs.get("variables")
    if variables_seq is None:
        return dict(z_attrs.get("name_to_index", {}))
    try:
        return {str(n): i for i, n in enumerate(variables_seq)}
    except TypeError:
        return {}


def _metadata_attrs(vmeta: dict) -> dict:
    """
    Variable metadata, constant fields and units from anemoi metadata.

    Parameters
    ----------
    vmeta : dict
        Anemoi ``variables_metadata`` attribute (same structure as d4d).

    Returns
    -------
    dict
        ``variables_metadata``, ``constant_fields`` (sorted names flagged
        ``constant_in_time``) and ``units`` (from
        ``variables_metadata[var]["units"]``, :data:`MISSING_UNITS` when
        missing).
    """
    out = {}
    out["variables_metadata"] = vmeta
    out["constant_fields"] = sorted(
        v
        for v, m in vmeta.items()
        if isinstance(m, dict) and m.get("constant_in_time", False)
    )
    out["units"] = {
        v: (m.get("units") if isinstance(m, dict) else None) or MISSING_UNITS
        for v, m in vmeta.items()
    }
    return out


def _grid_attrs(field_shape: Any) -> dict:
    """
    Grid attributes from the anemoi ``field_shape``.

    Parameters
    ----------
    field_shape : Any
        Anemoi ``field_shape`` attribute, or None.

    Returns
    -------
    dict
        ``H``, ``W`` and ``is_regular=True`` for a 2-element ``field_shape``,
        ``is_regular=False`` otherwise.
    """
    if field_shape is not None and len(field_shape) == 2:
        return {"H": int(field_shape[0]), "W": int(field_shape[1]), "is_regular": True}
    return {"is_regular": False}


def _detect_format(group: zarr.Group) -> str:
    """
    Detect whether a zarr group is a d4d or an anemoi store.

    Parameters
    ----------
    group : zarr.Group
        Opened zarr group.

    Returns
    -------
    str
        ``"d4d"`` or ``"anemoi"``. Defaults to ``"d4d"`` when nothing
        identifies the layout, so downstream errors surface naturally.
    """
    a = group.attrs
    # Native d4d stores always stamp format_version (2 or 3).
    if "format_version" in a:
        return "d4d"
    if "name_to_index" in a:
        return "anemoi"
    # d4d also has attrs["variables"] but stores it as a {name: idx} dict,
    # while anemoi stores an ordered iterable of names.
    v = a.get("variables")
    if v is not None and not isinstance(v, dict):
        return "anemoi"
    if "stdev" in group or "minimum" in group:
        return "anemoi"
    if "data" in group and group["data"].ndim == 4:
        return "anemoi"
    return "d4d"


def _general_info_lines(store: zarr.Group | AnemoiZarrStore) -> list[str]:
    """
    Lines of the "General information" section of :func:`zarr_inspect`.

    Parameters
    ----------
    store : zarr.Group | AnemoiZarrStore
        Opened store.

    Returns
    -------
    list of str
        Report lines (dates, coordinates, dimensions, constant fields).
    """
    dates_raw = store["dates"][:]
    date_init = str(dates_raw[0].astype("datetime64[D]"))
    date_end = str(dates_raw[-1].astype("datetime64[D]"))
    lats = store["latitudes"][:]
    lons = store["longitudes"][:]
    attrs = store.attrs
    num_samples = attrs.get("num_samples", "Unknown")
    num_samples_yaml = attrs.get("num_samples_yaml", "Unknown")
    constant_fields = attrs.get("constant_fields", [])

    lines = [
        _SEPARATOR,
        "General information",
        _SEPARATOR,
        f"{'Date Init (first sample in store):':<40} {date_init}",
        f"{'Date End  (last  sample in store):':<40} {date_end}",
        f"{'Date Init (requested at creation):':<40} "
        f"{attrs.get('date_init_yaml', 'N/A')}",
        f"{'Date End  (requested at creation):':<40} "
        f"{attrs.get('date_end_yaml', 'N/A')}",
        f"Number of samples available: {num_samples}/{num_samples_yaml}",
    ]
    missing = attrs.get("missing_dates", [])
    if missing:
        shown = ", ".join(missing[:5]) + (", ..." if len(missing) > 5 else "")
        lines.append(
            "Missing dates (present but all-NaN, skipped when sampling): "
            f"{len(missing)} — {shown}"
        )
    lines += [
        "",
        f"Latitude  range: {np.min(lats):.4f} → {np.max(lats):.4f} degrees",
        f"Longitude range: {np.min(lons):.4f} → {np.max(lons):.4f} degrees",
        f"Regular grid: {attrs.get('is_regular', 'N/A')}",
        "",
        f"Dimension names : {attrs.get('name_dims', [])}",
        f"Shape           : {attrs.get('shape', [])}",
    ]
    if constant_fields:
        lines.append(f"Constant fields : {constant_fields}")
    return lines


def _recorded_nan_counts(
    store: zarr.Group | AnemoiZarrStore,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    NaN counts from the inventory written by ``d4d-create``.

    Parameters
    ----------
    store : zarr.Group | AnemoiZarrStore
        Opened store.

    Returns
    -------
    tuple of np.ndarray, or None
        Per variable (channel order), the number of fixed NaN gridpoints and of
        dynamic NaN values, as :func:`count_nans`; None when the store has no
        ``idx_fixed_nan`` attribute.
    """
    attrs = store.attrs
    if "idx_fixed_nan" not in attrs:
        return None
    idx_fixed_nan = attrs["idx_fixed_nan"]
    idx_dynamic_nan = attrs.get("idx_dynamic_nan", {})
    variables = sorted(attrs.get("variables", {}).items(), key=lambda kv: kv[1])
    num_fixed = np.array([len(idx_fixed_nan.get(v, [])) for v, _ in variables])
    num_dynamic = np.array([len(idx_dynamic_nan.get(v, [])) for v, _ in variables])
    return num_fixed, num_dynamic


def _nan_inventory_lines(
    store: zarr.Group | AnemoiZarrStore, scanned: bool
) -> list[str]:
    """
    Line saying where the NaN columns of :func:`zarr_inspect` come from.

    Parameters
    ----------
    store : zarr.Group | AnemoiZarrStore
        Opened store.

    scanned : bool
        Whether the NaNs were counted with :func:`count_nans`.

    Returns
    -------
    list of str
        One line, or none for a store with the inventory of ``d4d-create``
        that was not scanned.
    """
    attrs = store.attrs
    if scanned:
        return ["NaN counts: read from the data (--scan-nans; missing dates skipped)"]
    if "idx_fixed_nan" in attrs:
        return []
    allow_nans = attrs.get("allow_nans", "not stated")
    return [
        "NaN counts: not recorded in the store "
        f"(allow_nans: {allow_nans}); use --scan-nans to count them"
    ]


def _variables_summary_lines(
    store: zarr.Group | AnemoiZarrStore,
    nan_counts: tuple[np.ndarray, np.ndarray] | None,
) -> list[str]:
    """
    Lines of the "Variables summary" table of :func:`zarr_inspect`.

    Parameters
    ----------
    store : zarr.Group | AnemoiZarrStore
        Opened store.

    nan_counts : tuple of np.ndarray, or None
        Per variable (channel order), the number of fixed NaN gridpoints and of
        dynamic NaN values. None shows ``n/a`` in both columns.

    Returns
    -------
    list of str
        Section header, table header, one row per variable (in channel order)
        and closing separator.
    """
    attrs = store.attrs
    variables = attrs.get("variables", {})  # {name: channel_idx}
    units = attrs.get("units", {})
    variables_metadata = attrs.get("variables_metadata", {})
    statistics = {name: store[name][:] for name in STATISTICS}

    header = (
        f"{'Variable':22} | {'Mean':>10} | {'Std':>10} | {'Min':>10} | {'Max':>10} |"
        f" {'Constant':>8} | {'Fixed NaN pts':>14} |"
        f" {'Dyn NaN samples':>16} | {'Units':>10}"
    )
    lines = [_SEPARATOR, "Variables summary", _SEPARATOR, header, _SEPARATOR]
    for var, idx in sorted(variables.items(), key=lambda kv: kv[1]):
        stats = " | ".join(f"{statistics[name][idx]:>10.4f}" for name in STATISTICS)
        if nan_counts is None:
            nf = nd = "n/a"
        else:
            nf = f"{nan_counts[0][idx]:.0f}"
            nd = f"{nan_counts[1][idx]:.0f}"
        unts = _display_units(units.get(var))
        vm = variables_metadata.get(var, {})
        ct = "yes" if vm.get("constant_in_time", False) else "no"
        lines.append(f"{var:22} | {stats} | {ct:>8} | {nf:>14} | {nd:>16} | {unts:>10}")
    lines.append(_SEPARATOR)
    return lines


def _display_units(units: Any) -> str:
    """
    Units of a variable as shown by :func:`zarr_inspect`.

    Parameters
    ----------
    units : Any
        Value of the variable in the ``units`` attribute, or None when the
        variable is absent from it.

    Returns
    -------
    str
        ``units``, or :data:`MISSING_UNITS` when it is missing, empty or the
        ``"N/A"`` written by ``format_version`` 2 stores.
    """
    if units in (None, "", _LEGACY_MISSING_UNITS):
        return MISSING_UNITS
    return str(units)
