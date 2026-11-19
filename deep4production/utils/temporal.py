# SPDX-License-Identifier: MIT

"""
Temporal helpers: dates requested in the recipes, mapping of dates to zarr
store positions, lagged input pairs, partial in-memory loading and the CORDEX
temporal chunking of output files.

Only the daily frequency (``"1D"``) is supported.

Author: Jorge Baño-Medina
"""

import logging
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Frequency token used in output file names, keyed by the store's `frequency`
# attribute. CORDEX spells these 'day', 'mon', '3hr', '6hr', 'fx'.
_FREQ_TOKENS = {"1D": "day"}


def get_pairs(dates: Sequence[str], freq: str, num_lagged_x: int) -> dict:
    """
    Build, for each date, the list of dates of its lagged input window.

    Parameters
    ----------
    dates : Sequence[str]
        Available ``'YYYY-MM-DD'`` dates.

    freq : str
        Temporal frequency. Only ``"1D"`` is supported.

    num_lagged_x : int
        Number of lagged time steps before each date.

    Returns
    -------
    dict
        ``{date: [date - num_lagged_x, ..., date - 1, date]}`` (oldest first),
        restricted to the dates whose whole window is in ``dates``.

    Raises
    ------
    ValueError
        If ``freq`` is not ``"1D"`` and ``dates`` is not empty.
    """
    dates_set = set(dates)
    pairs = {}
    for date in dates:
        if freq == "1D":
            dates_pair = [
                str(np.datetime64(date) - lag * np.timedelta64(1, "D"))[:10]
                for lag in reversed(range(num_lagged_x + 1))
            ]
        else:
            raise ValueError(
                "Temporal frequency different from daily not implemented."
            )
        if all(dp in dates_set for dp in dates_pair):
            pairs[date] = dates_pair
    return pairs


def get_sample_map(
    dates_yaml: Sequence[str], data_zarrs: Sequence[Any]
) -> tuple[dict, list[str], dict]:
    """
    Map each requested date to its location in the provided zarr stores.

    First match wins: if the same date is present in multiple zarr stores, the
    lowest-indexed store is used.

    The YAML carries no time of day, so matching is done on the calendar day
    and the store's own timestamp is kept aside: stores may stamp a daily mean
    at midnight or at midday (12:00 is the CORDEX convention), and predictions
    have to be written back on the stamp their inputs came with, not on a
    midnight rebuilt from the date string.

    Parameters
    ----------
    dates_yaml : Sequence[str]
        Requested ``'YYYY-MM-DD'`` dates.

    data_zarrs : Sequence[Any]
        Opened zarr stores (zarr groups or ``AnemoiZarrStore``), each with a
        ``"dates"`` array and, optionally, a ``missing_dates`` attribute.

    Returns
    -------
    sample_map : dict
        ``{YYYY-MM-DD: [zarr_file_idx, time_idx]}``.

    found_dates : list of str
        The requested days that were found, in request order.

    stamps : dict
        ``{YYYY-MM-DD: np.datetime64}``, the store's full timestamp for that day.
    """
    luts = [_build_date_lookup(z) for z in data_zarrs]

    sample_map = {}
    found_dates = []
    stamps = {}
    # Misses are summarized, not logged one by one: a store that legitimately
    # covers less than the requested period (e.g. an ERA5-driven run inside a
    # multi-source recipe whose training_period spans the full GCM range) would
    # otherwise emit tens of thousands of lines per pydataset, per rank.
    missing_dates = []
    for date_yaml in dates_yaml:
        for i, lut in enumerate(luts):
            if date_yaml in lut:
                time_idx, stamp = lut[date_yaml]
                sample_map[date_yaml] = [i, time_idx]
                stamps[date_yaml] = stamp
                found_dates.append(date_yaml)
                break
        else:
            missing_dates.append(date_yaml)
    if missing_dates:
        logger.warning(
            "%d of %d requested date(s) not found in any input data (%s ... %s); "
            "skipped.",
            len(missing_dates),
            len(dates_yaml),
            missing_dates[0],
            missing_dates[-1],
        )
    return sample_map, found_dates, stamps


def load_dates(
    stores: Sequence[Any], sample_map: dict, dates: Iterable[str]
) -> tuple[list[np.ndarray], dict]:
    """
    Read only the requested dates of each store into RAM.

    Data are read with one slab per contiguous run of time indices, instead of
    reading the whole store.

    Parameters
    ----------
    stores : Sequence[Any]
        Opened zarr stores (zarr groups or ``AnemoiZarrStore``).

    sample_map : dict
        ``{YYYY-MM-DD: [zarr_file_idx, time_idx]}``, as returned by
        :func:`get_sample_map`.

    dates : Iterable[str]
        Dates to load; all of them must be keys of ``sample_map``.

    Returns
    -------
    arrays : list of np.ndarray
        One ``(n_i, C, G)`` array per store (all channels).

    sample_map : dict
        ``{YYYY-MM-DD: [zarr_file_idx, position in arrays[zarr_file_idx]]}``,
        restricted to ``dates``.
    """
    wanted = [[] for _ in stores]
    for d in dates:
        i, j = sample_map[d]
        wanted[i].append(j)
    arrays, pos = [], []
    for store, idx in zip(stores, wanted):
        idx = np.unique(np.asarray(idx, dtype=np.int64))
        data = store["data"]
        if idx.size == 0:
            arrays.append(np.empty((0, *data.shape[1:]), dtype=data.dtype))
        else:
            breaks = np.flatnonzero(np.diff(idx) != 1) + 1
            runs = [(r[0], r[-1] + 1) for r in np.split(idx, breaks)]
            arrays.append(np.concatenate([np.asarray(data[a:b]) for a, b in runs]))
        pos.append({j: k for k, j in enumerate(idx.tolist())})
        logger.info("Loaded %d of %d time steps into memory.", idx.size, data.shape[0])
    new_map = {
        d: [sample_map[d][0], pos[sample_map[d][0]][sample_map[d][1]]] for d in dates
    }
    return arrays, new_map


def freq_token(freq: str) -> str:
    """
    CORDEX file-name token for a store frequency (``'1D'`` -> ``'day'``).

    Parameters
    ----------
    freq : str
        Store frequency (e.g. ``"1D"``).

    Returns
    -------
    str
        CORDEX frequency token.

    Raises
    ------
    ValueError
        If the frequency has no known token. A wrong token would silently
        mislabel published files, so no guess is made.
    """
    try:
        return _FREQ_TOKENS[freq]
    except KeyError:
        raise ValueError(
            f"No CORDEX frequency token known for '{freq}'. "
            f"Known frequencies: {sorted(_FREQ_TOKENS)}."
        ) from None


def cordex_year_chunks(
    dates: Sequence[str], years_per_file: int = 5
) -> list[tuple[int, int]]:
    """
    Split an ordered date list onto the CORDEX file grid.

    Parameters
    ----------
    dates : Sequence[str]
        Chronologically ordered ``'YYYY-MM-DD'`` dates.

    years_per_file : int, optional
        Chunk length N: 5 for daily, 10 for monthly, 1 for sub-daily.
        By default 5.

    Returns
    -------
    list of (int, int)
        ``(i0, i1)`` half-open index slices into ``dates``, in chronological
        order, covering every date exactly once.

    Notes
    -----
    The CORDEX archive splits a run's time series over several files on a
    fixed, archive-wide grid rather than at arbitrary offsets (CORDEX Archive
    Design, section 5.4): daily data goes in files of 5 years or less that start
    on a year ending in '1' or '6' and end on a year ending in '5' or '0';
    monthly uses 10 years ('1' to '0'); 3/6-hourly uses one year. Ragged chunks
    appear only at the ends of an experiment, e.g. a run starting in 1950 gives
    1950, 1951-1955, 1956-1960, ...

    For N years per file the valid end years are exactly those with
    ``year % N == 0``, so grouping by ``(year - 1) // N`` reproduces the grid
    for every frequency, and the ragged ends follow because only the requested
    years land in a bucket.
    """
    if years_per_file < 1:
        raise ValueError(f"years_per_file must be >= 1, got {years_per_file}.")
    if len(dates) == 0:
        return []

    chunks = []
    i0 = 0
    key = (int(dates[0][:4]) - 1) // years_per_file
    for i, date in enumerate(dates):
        k = (int(date[:4]) - 1) // years_per_file
        if k != key:
            chunks.append((i0, i))
            i0 = i
            key = k
    chunks.append((i0, len(dates)))
    return chunks


def chunk_time_label(stamps: Sequence[Any]) -> str:
    """
    ``StartTime-EndTime`` token for a chunk, as ``YYYYMMDD-YYYYMMDD``.

    Built from the first and last stamp of the chunk (the specification allows
    using the first/last record values for averaged data), so the label matches
    the time axis actually written, including stores that date daily means at
    12:00.

    Parameters
    ----------
    stamps : Sequence[Any]
        Timestamps of the chunk (anything ``np.datetime64`` accepts).

    Returns
    -------
    str
        ``YYYYMMDD-YYYYMMDD`` label.
    """
    first = np.datetime64(stamps[0], "D").astype(str).replace("-", "")
    last = np.datetime64(stamps[-1], "D").astype(str).replace("-", "")
    return f"{first}-{last}"


def get_dates_from_yaml(years_yaml: Iterable[int | str], freq: str) -> list[str]:
    """
    List every date of the requested years.

    Parameters
    ----------
    years_yaml : Iterable[int | str]
        Years requested in the recipe.

    freq : str
        Temporal frequency. Only ``"1D"`` is supported.

    Returns
    -------
    list of str
        ``'YYYY-MM-DD'`` dates from 1 January to 31 December of each year, in
        the order of ``years_yaml``.

    Raises
    ------
    ValueError
        If ``freq`` is not ``"1D"``.
    """
    dates_yaml = []
    for year in years_yaml:
        if freq == "1D":
            time_delta = np.timedelta64(1, "D")
            start = np.datetime64(f"{year}-01-01")
            end = np.datetime64(f"{year}-12-31")
        else:
            raise ValueError(
                "Temporal frequency different from daily not implemented."
            )
        dates_yaml_year = np.arange(start, end + time_delta, time_delta)
        dates_yaml.append(dates_yaml_year)
    dates_yaml = np.concatenate(dates_yaml)
    return [str(d)[:10] for d in dates_yaml]


def _build_date_lookup(store: Any) -> dict:
    """
    Build the day lookup table of one store, excluding its missing dates.

    Dates the store declares missing occupy a slot on the fixed-frequency axis
    but hold no data (anemoi writes them all-NaN), so they must never become
    samples. If a day appears several times, the last time step wins.

    Parameters
    ----------
    store : Any
        Opened zarr store (zarr group or ``AnemoiZarrStore``).

    Returns
    -------
    dict
        ``{YYYY-MM-DD: (time_idx, stamp)}``.
    """
    raw = store["dates"][:]
    days = raw.astype("datetime64[D]").astype(str)
    missing = set(store.attrs.get("missing_dates", ()))
    kept = [(t, d) for t, d in enumerate(days) if d not in missing]
    lut = {d: (t, raw[t]) for t, d in kept}
    if missing:
        logger.warning(
            "Store declares %d missing date(s) (%s%s); excluded from sampling.",
            len(missing),
            ", ".join(sorted(missing)[:3]),
            ", ..." if len(missing) > 3 else "",
        )
    if len(lut) != len(kept):
        logger.warning(
            "Store has %d usable time steps but only %d distinct days; the "
            "last sample of each day is used.",
            len(kept),
            len(lut),
        )
    return lut
