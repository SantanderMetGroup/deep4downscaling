# SPDX-License-Identifier: MIT

"""
Per-variable physical unit conversions applied when creating datasets and
when writing predictions.

Author: Jorge Baño-Medina
"""

import numpy as np


class UnitConverter:
    """
    Per-variable physical unit conversions applied at dataset-creation time
    (NetCDF -> Zarr), before per-channel statistics are computed.

    Each conversion is a named method that takes the raw variable array and
    returns ``(converted_array, target_units)``. The returned units string is
    written back into the store's ``units`` attribute so the metadata stays
    consistent with the stored values.

    Conversions are referenced from the create-config by name, mirroring the
    ``imputer`` pattern, e.g.::

        data:
          unit_conversion:
            pr:
              name: flux_to_mm_day
            tasmax:
              name: kelvin_to_celsius

    New conversions are added as methods of this class.

    Parameters
    ----------
    data : np.ndarray
        Raw variable array as read from the source NetCDF.

    Notes
    -----
    On precipitation: ``kg m-2 s-1 -> mm/day`` is *not* a pure dimensional
    conversion (mass/area vs length). It is only valid under the water-density
    assumption 1 kg m-2 == 1 mm of water. That assumption is baked explicitly
    into ``flux_to_mm_day`` rather than delegated to a generic units library,
    which would (correctly) refuse the conversion as dimensionally inconsistent.
    """

    def __init__(self, data: np.ndarray) -> None:
        self.data = data

    def affine(
        self, scale: float = 1.0, offset: float = 0.0, units: str = "N/A"
    ) -> tuple[np.ndarray, str]:
        """
        Generic linear conversion: ``out = data * scale + offset``.

        Use for one-off conversions not covered by a named method.

        Parameters
        ----------
        scale : float, optional
            Multiplicative factor. By default 1.0.

        offset : float, optional
            Additive offset, applied after scaling. By default 0.0.

        units : str, optional
            Target-unit string to record in the store metadata. By default "N/A".

        Returns
        -------
        np.ndarray
            The converted data.

        str
            The target units.
        """
        return self.data * scale + offset, units

    def kelvin_to_celsius(self) -> tuple[np.ndarray, str]:
        """
        Temperature: K -> degC.

        Returns
        -------
        np.ndarray
            The converted data.

        str
            The target units, ``"degC"``.
        """
        return self.data - 273.15, "degC"

    def celsius_to_kelvin(self) -> tuple[np.ndarray, str]:
        """
        Temperature: degC -> K.

        Returns
        -------
        np.ndarray
            The converted data.

        str
            The target units, ``"K"``.
        """
        return self.data + 273.15, "K"

    def flux_to_mm_day(self) -> tuple[np.ndarray, str]:
        """
        Precipitation flux -> daily accumulation: kg m-2 s-1 -> mm/day.

        Valid under the water-density assumption (1 kg m-2 == 1 mm); the
        86400 factor converts per-second to per-day.

        Returns
        -------
        np.ndarray
            The converted data.

        str
            The target units, ``"mm/day"``.
        """
        return self.data * 86400.0, "mm/day"

    def mm_day_to_flux(self) -> tuple[np.ndarray, str]:
        """
        Precipitation daily accumulation -> flux: mm/day -> kg m-2 s-1.

        Returns
        -------
        np.ndarray
            The converted data.

        str
            The target units, ``"kg m-2 s-1"``.
        """
        return self.data / 86400.0, "kg m-2 s-1"

    def pa_to_hpa(self) -> tuple[np.ndarray, str]:
        """
        Pressure: Pa -> hPa.

        Returns
        -------
        np.ndarray
            The converted data.

        str
            The target units, ``"hPa"``.
        """
        return self.data / 100.0, "hPa"

    def hpa_to_pa(self) -> tuple[np.ndarray, str]:
        """
        Pressure: hPa -> Pa.

        Returns
        -------
        np.ndarray
            The converted data.

        str
            The target units, ``"Pa"``.
        """
        return self.data * 100.0, "Pa"

    def m_to_mm(self) -> tuple[np.ndarray, str]:
        """
        Length / accumulation: m -> mm (e.g. precipitation accumulation).

        Returns
        -------
        np.ndarray
            The converted data.

        str
            The target units, ``"mm"``.
        """
        return self.data * 1000.0, "mm"
