# SPDX-License-Identifier: MIT

"""
Zarr I/O for deep4production.

Two store layouts are supported:

* **d4p v2** (native; written by ``dataset.to_disk``).
* **anemoi-datasets** (read-only via :class:`AnemoiZarrStore`, exposing the
  d4p v2 contract so the rest of the framework (pydataset, downscaler,
  zarr_inspect) stays format-agnostic).

The single entry point is :func:`open_zarr_store`.

Author: Jorge Baño-Medina
"""

import re
from typing import Any

import numpy as np
import zarr

# Anemoi uses "24h"/"6h"/"1d", d4p uses "1D"/"6H". The d4p loop (get_pairs /
# get_dates_from_yaml) only supports "1D" today, so anything that is not daily
# is passed through and trips the existing error downstream.
_FREQ_RE = re.compile(r"^\s*(\d+)\s*([hdmHDM])\s*$")

# d4p v2 statistic names -> anemoi array names.
_STAT_KEY_MAP = {"std": "stdev", "min": "minimum", "max": "maximum"}

_SEPARATOR = "-" * 175


class _AnemoiDataView:
    """
    View of an anemoi ``(T, V, E, G)`` data array as ``(T, V, G)``.

    One ensemble member is selected. d4p code does ``data[i][j][idx_vars]``;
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
    Read-only adapter exposing an anemoi zarr store as a d4p v2 store.

    Re-exposes ``obj["data"]``, ``["dates"]``, ``["latitudes"]``,
    ``["longitudes"]``, ``["mean"]`` and the renamed ``["std"]``, ``["min"]``,
    ``["max"]``, plus d4p v2 attributes (``variables``, ``frequency``,
    ``shape``, ``is_regular``, ``H``/``W`` when ``field_shape`` is present,
    ``variables_metadata``, ``units``, ``constant_fields``,
    ``format_version=2``, ...).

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
        d4p v2 attributes of the store.

        Returns
        -------
        dict
            Translated attributes.
        """
        return self._attrs

    def __getitem__(self, key: str) -> Any:
        """
        Access a sub-array with its d4p v2 name.

        Parameters
        ----------
        key : str
            d4p v2 array name. Unknown keys are passed through to the anemoi
            group, so raw anemoi arrays can also be reached.

        Returns
        -------
        Any
            ``_AnemoiDataView`` for ``"data"``, the zarr array otherwise.
        """
        if key == "data":
            return _AnemoiDataView(self._z["data"], member=self._member)
        if key in ("dates", "latitudes", "longitudes", "mean"):
            return self._z[key]
        if key in _STAT_KEY_MAP:
            return self._z[_STAT_KEY_MAP[key]]
        return self._z[key]

    def __contains__(self, key: str) -> bool:
        """
        Whether a d4p v2 or raw anemoi array name is available.

        Parameters
        ----------
        key : str
            Array name.

        Returns
        -------
        bool
            True if the key is a d4p v2 array name or exists in the group.
        """
        if key in (
            "data",
            "dates",
            "latitudes",
            "longitudes",
            "mean",
            "std",
            "min",
            "max",
        ):
            return True
        return key in self._z

    def _build_attrs(self) -> dict:
        """
        Translate the anemoi attributes into d4p v2 attributes.

        Returns
        -------
        dict
            d4p v2 attributes.
        """
        z_attrs = dict(self._z.attrs)
        out = {"format_version": 2}
        name_to_index = _variables_name_to_index(z_attrs)
        out["variables"] = name_to_index
        out["frequency"] = _normalize_frequency(z_attrs.get("frequency"))
        out.update(_metadata_attrs(z_attrs.get("variables_metadata", {})))
        out.update(_grid_attrs(z_attrs.get("field_shape")))
        out.update(self._shape_and_date_attrs(z_attrs))

        # Anemoi has no per-variable NaN inventory; expose empties for
        # zarr_inspect.
        out["idx_fixed_nan"] = {v: [] for v in name_to_index}
        out["idx_dynamic_nan"] = {v: [] for v in name_to_index}

        for k in ("resolution", "uuid", "dataset"):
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
    Open a zarr store as a d4p v2 store.

    Returns either the native zarr group (d4p) or an :class:`AnemoiZarrStore`
    (anemoi). Both expose the d4p v2 contract.

    Parameters
    ----------
    path : str
        Path to the zarr store.

    fmt : str, optional
        ``"auto"``, ``"d4p"`` or ``"anemoi"``. ``"auto"`` (default) inspects
        the attributes to choose. Set it explicitly in the YAML for stricter
        checking.

    member : int, optional
        For anemoi stores with an ensemble dimension > 1, which member to
        expose. Ignored for d4p stores. By default 0.

    cache_mb : int, optional
        If set, wrap the underlying zarr store in a ``zarr.LRUStoreCache``
        with the given size budget in megabytes. Recently-accessed chunks
        stay in RAM; the rest is evicted. Useful for ``load_in_memory=False``
        runs over slow / shared filesystems. If not provided, no cache is used.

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
        # Mirrors anemoi-datasets/usage/store.py:92. Requires zarr<=2.18.7
        # (zarr v3 removed LRUStoreCache).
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
    if chosen == "d4p":
        return group
    raise ValueError(f"Unknown zarr format: {fmt!r}")


def zarr_inspect(zarr_path: str, fmt: str = "auto") -> str:
    """
    Build a report with the metadata and statistics of a zarr store.

    Works on both d4p v2 stores and anemoi-datasets stores (via the adapter).

    Parameters
    ----------
    zarr_path : str
        Path to the zarr group.

    fmt : str, optional
        Format detection mode: ``"auto"``, ``"d4p"`` or ``"anemoi"``.
        By default ``"auto"``.

    Returns
    -------
    str
        Multi-line report (no trailing newline). Nothing is printed.
    """
    store = open_zarr_store(zarr_path, fmt=fmt)
    lines = _general_info_lines(store) + [""] + _variables_summary_lines(store)
    return "\n".join(lines)


def _normalize_frequency(freq: Any) -> Any:
    """
    Normalize an anemoi frequency string to the d4p spelling.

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
        Anemoi ``variables_metadata`` attribute (same structure as d4p).

    Returns
    -------
    dict
        ``variables_metadata``, ``constant_fields`` (sorted names flagged
        ``constant_in_time``) and ``units`` (from
        ``variables_metadata[var]["units"]``, ``"N/A"`` when missing).
    """
    out = {}
    out["variables_metadata"] = vmeta
    out["constant_fields"] = sorted(
        v
        for v, m in vmeta.items()
        if isinstance(m, dict) and m.get("constant_in_time", False)
    )
    out["units"] = {
        v: (m.get("units") if isinstance(m, dict) else None) or "N/A"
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
    Detect whether a zarr group is a d4p v2 or an anemoi store.

    Parameters
    ----------
    group : zarr.Group
        Opened zarr group.

    Returns
    -------
    str
        ``"d4p"`` or ``"anemoi"``. Defaults to ``"d4p"`` when nothing
        identifies the layout, so downstream errors surface naturally.
    """
    a = group.attrs
    # d4p v2 native stores always stamp format_version=2
    if "format_version" in a:
        return "d4p"
    if "name_to_index" in a:
        return "anemoi"
    # d4p v2 also has attrs["variables"] but stores it as a {name: idx} dict,
    # while anemoi stores an ordered iterable of names.
    v = a.get("variables")
    if v is not None and not isinstance(v, dict):
        return "anemoi"
    if "stdev" in group or "minimum" in group:
        return "anemoi"
    if "data" in group and group["data"].ndim == 4:
        return "anemoi"
    return "d4p"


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


def _variables_summary_lines(store: zarr.Group | AnemoiZarrStore) -> list[str]:
    """
    Lines of the "Variables summary" table of :func:`zarr_inspect`.

    Parameters
    ----------
    store : zarr.Group | AnemoiZarrStore
        Opened store.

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
    idx_fixed_nan = attrs.get("idx_fixed_nan", {})
    idx_dynamic_nan = attrs.get("idx_dynamic_nan", {})
    means = store["mean"][:]
    stds = store["std"][:]
    mins = store["min"][:]
    maxs = store["max"][:]

    header = (
        f"{'Variable':22} | {'Mean':>10} | {'Std':>10} | {'Min':>10} | {'Max':>10} |"
        f" {'Constant':>8} | {'Computed':>8} | {'Fixed NaN pts':>14} |"
        f" {'Dyn NaN samples':>16} | {'Units':>10}"
    )
    lines = [_SEPARATOR, "Variables summary", _SEPARATOR, header, _SEPARATOR]
    for var, idx in sorted(variables.items(), key=lambda kv: kv[1]):
        m = f"{means[idx]:.4f}"
        s = f"{stds[idx]:.4f}"
        mn = f"{mins[idx]:.4f}"
        mx = f"{maxs[idx]:.4f}"
        nf = f"{len(idx_fixed_nan.get(var, [])):.0f}"
        nd = f"{len(idx_dynamic_nan.get(var, [])):.0f}"
        unts = units.get(var, "N/A")
        vm = variables_metadata.get(var, {})
        ct = "yes" if vm.get("constant_in_time", False) else "no"
        cf = "yes" if vm.get("computed_forcing", False) else "no"
        lines.append(
            f"{var:22} | {m:>10} | {s:>10} | {mn:>10} | {mx:>10} | {ct:>8} |"
            f" {cf:>8} | {nf:>14} | {nd:>16} | {unts:>10}"
        )
    lines.append(_SEPARATOR)
    return lines
