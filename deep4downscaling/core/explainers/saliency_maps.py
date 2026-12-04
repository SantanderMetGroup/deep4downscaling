# SPDX-License-Identifier: MIT

"""
Building blocks of the aggregated saliency map (ASM) and the saliency
dispersion map (SDM) of González-Abad et al. (2023).

Both maps start from one saliency map per predictand gridpoint and date: the
gradient of the model output at that gridpoint with respect to the predictors.
``postprocess_saliency`` turns each map into weights that add up to 1, and
``haversine_distance`` gives the distance from every predictor gridpoint to a
predictand gridpoint, which the SDM uses to weight them. ``Explainer`` runs the
model and aggregates the maps.

González-Abad, J., Baño-Medina, J., & Gutiérrez, J. M. (2023). Using
explainability to inform statistical downscaling based on deep learning beyond
standard validation approaches. Journal of Advances in Modeling Earth Systems,
15(11), e2023MS003641.

Author: Jose González-Abad
"""

import torch

EARTH_RADIUS_KM = 6371.0


def postprocess_saliency(saliency: torch.Tensor, noise_threshold: float) -> torch.Tensor:
    """
    Turn saliency maps into weights of the predictors that add up to 1.

    Each map goes through four steps: absolute value, division by its maximum,
    values below ``noise_threshold`` set to 0, and division by its sum.

    Parameters
    ----------
    saliency : torch.Tensor
        ``(N, C, ...)`` saliency maps: one per row, over the predictor
        variables and gridpoints.

    noise_threshold : float
        Values below this share of the maximum of the map are set to 0. With 0
        nothing is filtered.

    Returns
    -------
    torch.Tensor
        ``(N, C, ...)`` maps, each adding up to 1. A map that is 0 everywhere
        (for example, of a gridpoint with a constant output) stays 0.
    """
    map_dims = tuple(range(1, saliency.dim()))
    saliency = saliency.abs()
    saliency = saliency / saliency.amax(dim=map_dims, keepdim=True)
    saliency = saliency.masked_fill(saliency < noise_threshold, 0.0)
    saliency = saliency / saliency.sum(dim=map_dims, keepdim=True)
    # 0 / 0 of the maps that are 0 everywhere.
    return torch.nan_to_num(saliency, nan=0.0)


def haversine_distance(
    lats: torch.Tensor,
    lons: torch.Tensor,
    target_lats: torch.Tensor,
    target_lons: torch.Tensor,
) -> torch.Tensor:
    """
    Great-circle distance from a set of points to each target point.

    Parameters
    ----------
    lats : torch.Tensor
        ``(P,)`` latitudes of the points, in degrees.

    lons : torch.Tensor
        ``(P,)`` longitudes of the points, in degrees.

    target_lats : torch.Tensor
        ``(N,)`` latitudes of the target points, in degrees.

    target_lons : torch.Tensor
        ``(N,)`` longitudes of the target points, in degrees.

    Returns
    -------
    torch.Tensor
        ``(N, P)`` distances in km, on a sphere of radius 6371 km.
    """
    lats = torch.deg2rad(lats)[None, :]  # (1, P)
    lons = torch.deg2rad(lons)[None, :]
    target_lats = torch.deg2rad(target_lats)[:, None]  # (N, 1)
    target_lons = torch.deg2rad(target_lons)[:, None]

    lat_term = torch.sin((lats - target_lats) / 2) ** 2
    lon_term = torch.sin((lons - target_lons) / 2) ** 2
    haversine = lat_term + torch.cos(target_lats) * torch.cos(lats) * lon_term
    # Rounding can leave the haversine of antipodal points just above 1.
    return 2 * EARTH_RADIUS_KM * torch.asin(torch.sqrt(haversine.clamp(max=1.0)))
