# SPDX-License-Identifier: MIT

"""
Analytical forcings computed at dataset creation time: sine/cosine of the day
of the year, sine/cosine of the coordinates and daily mean top-of-atmosphere
(TOA) solar radiation.

Author: Jorge Baño-Medina
"""

import numpy as np
import pandas as pd


def compute_julian_day(
    dates: pd.DatetimeIndex, type: str, points: int | None = None
) -> np.ndarray:
    """
    Sine or cosine of the day of the year, ``f(2 * pi * dayofyear / 365)``.

    Parameters
    ----------
    dates : pd.DatetimeIndex
        Dates of the samples.

    type : str
        ``"sin"`` or ``"cos"``.

    points : int, optional
        Number of gridpoints. If provided, the values are repeated over a
        ``(time, 1, points)`` array. If not provided, a ``(time,)`` array is
        returned.

    Returns
    -------
    np.ndarray
        Forcing values, shape ``(time,)`` or ``(time, 1, points)``.
    """
    julian_day = dates.dayofyear.values
    theta = 2 * np.pi * julian_day / 365

    if type == "cos":
        out = np.cos(theta)
    elif type == "sin":
        out = np.sin(theta)
    else:
        raise ValueError(f"type must be 'sin' or 'cos', got {type!r}.")

    if points is not None:
        out = out[:, np.newaxis, np.newaxis]  # (time, 1, 1)
        out = np.tile(out, (1, 1, points))  # (time, 1, points)
    return out


def compute_sincos_coords(
    coords: np.ndarray, type: str, samples: int = 1
) -> np.ndarray:
    """
    Sine or cosine of a coordinate, repeated over the samples.

    Parameters
    ----------
    coords : np.ndarray
        Coordinate values per gridpoint (latitude or longitude), shape
        ``(points,)``, in degrees. They are converted to radians before
        applying ``np.sin``/``np.cos``.

    type : str
        ``"sin"`` or ``"cos"``.

    samples : int, optional
        Number of time samples. By default 1.

    Returns
    -------
    np.ndarray
        Forcing values, shape ``(samples, 1, points)``.
    """
    coords_rad = np.deg2rad(coords)
    if type == "cos":
        out = np.cos(coords_rad)
    elif type == "sin":
        out = np.sin(coords_rad)
    else:
        raise ValueError(f"type must be 'sin' or 'cos', got {type!r}.")
    out = out[np.newaxis, np.newaxis, :]  # (1, 1, points)
    out = np.tile(out, (samples, 1, 1))  # (samples, 1, points)
    return out


def compute_toa_solar_radiation(
    dates: pd.DatetimeIndex, lats: np.ndarray
) -> np.ndarray:
    """
    Daily mean TOA solar radiation for each date and latitude.

    Parameters
    ----------
    dates : pd.DatetimeIndex
        Dates of the samples.

    lats : np.ndarray
        Latitudes in degrees, shape ``(lat,)``.

    Returns
    -------
    np.ndarray
        TOA solar radiation in W/m^2, float32, shape ``(time, 1, lat)``.

    Notes
    -----
    Uses a solar constant of 1361 W/m^2, an Earth-Sun distance factor
    ``1 + 0.033 * cos(2 * pi * dayofyear / 365)`` and a solar declination
    ``0.409 * sin(2 * pi * (dayofyear - 80) / 365)``.
    """
    S0 = 1361.0  # Solar constant, W/m^2

    day_of_year = dates.dayofyear.values

    # Earth-Sun distance factor
    dr = 1 + 0.033 * np.cos(2 * np.pi * day_of_year / 365)

    # Solar declination
    delta = 0.409 * np.sin(2 * np.pi * (day_of_year - 80) / 365)

    toa = np.zeros((len(day_of_year), len(lats)), dtype=np.float32)

    for j, lat in enumerate(lats):
        phi = np.deg2rad(lat)

        # Sunset hour angle
        cosH0 = -np.tan(phi) * np.tan(delta)
        cosH0 = np.clip(cosH0, -1, 1)  # numerical safety
        H0 = np.arccos(cosH0)

        toa[:, j] = (
            S0
            / np.pi
            * dr
            * (
                H0 * np.sin(phi) * np.sin(delta)
                + np.cos(phi) * np.cos(delta) * np.sin(H0)
            )
        )

    toa = toa[:, np.newaxis, :]  # (time, 1, lat)

    return toa
