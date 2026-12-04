# SPDX-License-Identifier: MIT

"""
Imputers that fill a missing value at one gridpoint of a spatial field.

The methods of :class:`Imputers` are selected by name from the dataset
recipes (e.g. ``constant``, ``nearest_spatial``).

Author: Jorge Baño-Medina
"""

import numpy as np

from deep4downscaling.utils.general import get_func_from_string


class Imputers:
    """
    Imputers for a single gridpoint of a spatial field.

    Each public method returns the value to assign to the gridpoint
    ``(lat_gp, lon_gp)``. New imputers are added as new methods.

    Parameters
    ----------
    data : np.ndarray
        Field values at all gridpoints, shape ``(G,)``.

    lat_gp : float
        Latitude of the gridpoint to impute, in degrees.

    lon_gp : float
        Longitude of the gridpoint to impute, in degrees.

    lats_ref : np.ndarray
        Latitudes of all gridpoints, shape ``(G,)``, in degrees.

    lons_ref : np.ndarray
        Longitudes of all gridpoints, shape ``(G,)``, in degrees.

    Notes
    -----
    The gridpoint must be present in ``lats_ref``/``lons_ref`` with exactly the
    same coordinates; its index is stored in ``self.idx``.
    """

    def __init__(
        self,
        data: np.ndarray,
        lat_gp: float,
        lon_gp: float,
        lats_ref: np.ndarray,
        lons_ref: np.ndarray,
    ) -> None:
        self.lat_gp = lat_gp
        self.lon_gp = lon_gp
        self.lats_ref = lats_ref
        self.lons_ref = lons_ref

        idx_lat_gp = np.where(np.array(lats_ref) == lat_gp)[0]
        idx_lon_gp = np.where(np.array(lons_ref) == lon_gp)[0]
        self.idx = np.intersect1d(idx_lat_gp, idx_lon_gp)[0]

        self.data = data

    def constant(self, value: float) -> float:
        """
        Impute a constant value.

        Parameters
        ----------
        value : float
            Value to assign to the gridpoint.

        Returns
        -------
        float
            ``value``, unchanged.
        """
        return value

    def nearest_spatial(
        self, num_nearest_neighbours: int, aggr_function: str = "mean"
    ) -> float:
        """
        Aggregate the values of the nearest non-NaN gridpoints.

        Distances are great-circle (haversine) distances from
        ``(lat_gp, lon_gp)`` to every gridpoint.

        Parameters
        ----------
        num_nearest_neighbours : int
            Number of nearest neighbours to aggregate.

        aggr_function : str, optional
            Name of the NumPy function used to aggregate the values (e.g.
            ``"mean"``, ``"median"``, ``"sum"``). By default ``"mean"``.

        Returns
        -------
        float
            Aggregated value over the selected neighbours.

        Raises
        ------
        ValueError
            If no gridpoint other than the imputed one holds a valid (non-NaN)
            value.

        Notes
        -----
        The gridpoint being imputed (``self.idx``) and the NaN gridpoints are
        discarded, and the ``num_nearest_neighbours`` closest remaining
        gridpoints are aggregated. If fewer valid gridpoints exist, all of them
        are used.
        """
        lat1 = np.radians(self.lat_gp)
        lon1 = np.radians(self.lon_gp)
        lat2 = np.radians(self.lats_ref)
        lon2 = np.radians(self.lons_ref)

        # Haversine formula; sin is periodic, so longitudes on both sides of the
        # antimeridian (e.g. -178 and 178 degrees) are handled correctly.
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
        c = 2 * np.arcsin(np.sqrt(a))
        R = 6371.0  # Earth radius in km
        distances = R * c

        sorted_idx = np.argsort(distances)
        sorted_idx = sorted_idx[sorted_idx != self.idx]
        valid_sorted_idx = sorted_idx[~np.isnan(self.data[sorted_idx])]
        if valid_sorted_idx.size == 0:
            raise ValueError(
                f"Cannot impute gridpoint {self.idx} (lat={self.lat_gp}, "
                f"lon={self.lon_gp}) with 'nearest_spatial': no other gridpoint "
                "has a valid (non-NaN) value."
            )
        nearest_idx = valid_sorted_idx[:num_nearest_neighbours]

        aggr_function = get_func_from_string("numpy", aggr_function)
        nearest_values = self.data[nearest_idx]
        aggregated_value = aggr_function(nearest_values)

        return aggregated_value
