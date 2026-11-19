# SPDX-License-Identifier: MIT

"""
Asymmetric loss function for precipitation downscaling, which penalises the
underestimation of heavy events using Gamma distributions fitted per
gridpoint to a reference dataset.

Author: Jorge Baño-Medina
"""

import logging
import os
from typing import Any, Literal

import numpy as np
import scipy.stats
import torch
import torch.distributions as td
import torch.nn as nn
import xarray as xr

from deep4production.utils.zarr import open_zarr_store

logger = logging.getLogger(__name__)


class Asym(nn.Module):
    """
    Asymmetric loss for precipitation downscaling: MAE plus a term that
    penalises underestimation, weighted by the Gamma CDF of the target::

        loss = mean(|y - y_hat|)
               + asym_weight * mean(F(y)^cdf_pow * max(0, y - y_hat))

    where ``F`` is the CDF of a Gamma distribution fitted to the wet days of a
    reference dataset at each gridpoint. The Gamma parameters are fitted once
    and saved as ``.npy`` files in ``asym_path``; later instances load them
    from there.

    Parameters
    ----------
    ref_path : str
        Path to the reference data, a Zarr store (``.zarr``) or a NetCDF file
        (``.nc``). Only read if the Gamma parameters are not yet saved.

    var : str
        Name of the target variable in the reference data.

    ignore_nans : bool
        Whether to ignore the gridpoints where the target is NaN.

    asym_path : str
        Directory where the Gamma parameters are saved and loaded
        (``shape.npy``, ``scale.npy``, ``loc.npy``).

    type : {"per_year", "full"}, optional
        Fitting strategy: ``"full"`` fits one Gamma distribution per gridpoint
        to the whole period; ``"per_year"`` fits one per year and averages the
        parameters (ignoring NaNs). By default ``"full"``.

    asym_weight : float, optional
        Weight of the asymmetric term. Must be non-negative. By default 1.0.

    cdf_pow : float, optional
        Power applied to the CDF. Must be non-negative. By default 2.0.

    threshold : float, optional
        Minimum value of a wet day; only values >= threshold are used in the
        fit. By default 1.0.

    appendix : str or None, optional
        Suffix added to the parameter file names (``shape_<appendix>.npy``,
        ...). By default None (no suffix).

    *args : Any
        Ignored.

    **kwargs : Any
        Ignored.

    Raises
    ------
    ValueError
        If ``asym_weight`` or ``cdf_pow`` is not numeric or is negative, or if
        the reference data is needed and ``ref_path`` is neither ``.zarr``
        nor ``.nc``.

    Notes
    -----
    The Gamma parameters are kept as float64 tensors. They are created on the
    CPU and moved to the device of the input data the first time the loss is
    evaluated on a different device. Gridpoints where the fit failed get
    ``shape = scale = 1e-7`` and ``loc = 0``.
    """

    def __init__(
        self,
        ref_path: str,
        var: str,
        ignore_nans: bool,
        asym_path: str,
        type: Literal["per_year", "full"] = "full",
        asym_weight: float = 1.0,
        cdf_pow: float = 2.0,
        threshold: float = 1.0,
        appendix: str | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super(Asym, self).__init__()

        if not isinstance(asym_weight, (int, float)):
            raise ValueError("'asym_weight' must be a numeric value.")
        if not isinstance(cdf_pow, (int, float)):
            raise ValueError("'cdf_pow' must be a numeric value.")

        asym_weight = float(asym_weight)
        cdf_pow = float(cdf_pow)
        if asym_weight < 0 or cdf_pow < 0:
            raise ValueError("'asym_weight' and 'cdf_pow' must be positive.")

        self.ignore_nans = ignore_nans
        self.asym_weight = asym_weight
        self.cdf_pow = cdf_pow
        self.threshold = threshold

        # Paths of the saved Gamma parameters
        shape_file_name = "shape.npy"
        scale_file_name = "scale.npy"
        loc_file_name = "loc.npy"
        if appendix:
            shape_file_name = f"shape_{appendix}.npy"
            scale_file_name = f"scale_{appendix}.npy"
            loc_file_name = f"loc_{appendix}.npy"
        self.shape_path = f"{asym_path}/{shape_file_name}"
        self.scale_path = f"{asym_path}/{scale_file_name}"
        self.loc_path = f"{asym_path}/{loc_file_name}"

        if not self.parameters_exist():
            data, dates = self._load_reference_data(ref_path, var)
            logger.info("ASYM loss: estimating Gamma parameters")
            self.compute_parameters(data, dates, type=type)
            logger.info("ASYM loss: Gamma parameters saved at %s", asym_path)

        shape, scale, loc = self.load_parameters()
        logger.info("ASYM loss: Gamma parameters loaded from %s", asym_path)
        self.shape, self.scale, self.loc = self.prepare_parameters(shape, scale, loc)

    def parameters_exist(self) -> bool:
        """
        Check whether the Gamma parameter files exist.

        Returns
        -------
        bool
            True if the shape, scale and loc files all exist.
        """
        shape_exist = os.path.exists(self.shape_path)
        scale_exist = os.path.exists(self.scale_path)
        loc_exist = os.path.exists(self.loc_path)
        return shape_exist and scale_exist and loc_exist

    def load_parameters(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Load the Gamma parameters from their ``.npy`` files.

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray]
            Shape, scale and loc arrays, one value per gridpoint.
        """
        shape = np.load(self.shape_path)
        scale = np.load(self.scale_path)
        loc = np.load(self.loc_path)
        return shape, scale, loc

    def compute_parameters(
        self,
        data: np.ndarray,
        dates: list[str] | None = None,
        type: str = "full",
    ) -> None:
        """
        Fit a Gamma distribution at each gridpoint and save its parameters.

        Parameters
        ----------
        data : np.ndarray
            Reference data, shape (time, gridpoints).

        dates : list[str] or None, optional
            Year of each time step, used by the ``"per_year"`` fit. By
            default None.

        type : str, optional
            ``"full"`` (one fit over the whole period) or ``"per_year"`` (one
            fit per year, parameters averaged ignoring NaNs). By default
            ``"full"``.

        Raises
        ------
        ValueError
            If ``type`` is not ``"per_year"`` or ``"full"``.
        """
        if type == "per_year":
            years = np.unique(dates)
            gamma_params = []
            for year in years:
                idx = [i for i, y in enumerate(dates) if y == year]
                params_year = np.apply_along_axis(
                    self._compute_gamma_parameters,
                    axis=0,
                    arr=data[idx, :],
                    threshold=self.threshold,
                )
                gamma_params.append(params_year)
            gamma_params = np.nanmean(np.stack(gamma_params), axis=0)
        elif type == "full":
            gamma_params = np.apply_along_axis(
                self._compute_gamma_parameters,
                axis=0,
                arr=data,
                threshold=self.threshold,
            )
        else:
            raise ValueError(f"'type' must be 'per_year' or 'full', got {type!r}.")

        # gamma_params rows follow scipy's order: (shape, loc, scale)
        shape = gamma_params[0, :]
        scale = gamma_params[2, :]
        loc = gamma_params[1, :]

        np.save(file=self.shape_path, arr=shape)
        np.save(file=self.scale_path, arr=scale)
        np.save(file=self.loc_path, arr=loc)

    def prepare_parameters(
        self, shape: np.ndarray, scale: np.ndarray, loc: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Convert the Gamma parameters to tensors and replace NaNs.

        Parameters
        ----------
        shape : np.ndarray
            Gamma shape per gridpoint.

        scale : np.ndarray
            Gamma scale per gridpoint.

        loc : np.ndarray
            Gamma loc per gridpoint.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            Shape, scale and loc tensors on the CPU, with NaNs replaced by
            1e-7 (shape, scale) and 0 (loc).
        """
        shape = torch.tensor(shape)
        scale = torch.tensor(scale)
        loc = torch.tensor(loc)

        # Gridpoints where the Gamma fit failed
        epsilon = 0.0000001
        if torch.isnan(shape).any():
            shape[torch.isnan(shape)] = epsilon
        if torch.isnan(scale).any():
            scale[torch.isnan(scale)] = epsilon
        if torch.isnan(loc).any():
            loc[torch.isnan(loc)] = 0

        return shape, scale, loc

    def compute_cdf(self, data: torch.Tensor | np.ndarray) -> torch.Tensor | np.ndarray:
        """
        Compute the Gamma CDF of the data with the fitted parameters.

        Parameters
        ----------
        data : torch.Tensor or np.ndarray
            Data whose last dimension is the gridpoints. A tensor is evaluated
            with ``torch.distributions.Gamma`` on its own device; an array with
            ``scipy.stats.gamma``.

        Returns
        -------
        torch.Tensor or np.ndarray
            CDF values, same type as ``data``. NaNs in the tensor input give
            NaN CDFs.

        Raises
        ------
        ValueError
            If ``data`` is neither a tensor nor an array.
        """
        if isinstance(data, torch.Tensor):
            self._move_parameters_to(data.device)
            # scipy's loc shifts the distribution; values below it have CDF 0
            data = data - self.loc
            data[data < 0] = 0
            # validate_args=False skips the support check so NaNs pass through
            m = td.Gamma(
                concentration=self.shape, rate=1 / self.scale, validate_args=False
            )
            cdfs = m.cdf(data)

        elif isinstance(data, np.ndarray):
            cdfs = np.empty_like(data)
            cdfs = scipy.stats.gamma.cdf(
                data, a=self.shape, scale=self.scale, loc=self.loc
            )

        else:
            raise ValueError("Unsupported type for the data argument.")

        return cdfs

    def forward(self, target: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        """
        Compute the asymmetric loss between target and output.

        Parameters
        ----------
        target : torch.Tensor
            Univariate target data, shape (B, 1, H, W) or (B, 1, GP).

        output : torch.Tensor
            Model output, same shape as the target.

        Returns
        -------
        torch.Tensor
            Scalar loss value.

        Raises
        ------
        ValueError
            If the target has more than one channel.
        """
        if target.shape[1] != 1:
            raise ValueError(f"Expected univariate target (C=1), got {target.shape[1]}")

        if target.ndim > 3:
            B, C, H, W = target.shape
            # (B, 1, H, W) -> (B, H*W)
            target = target.reshape(B, -1)
        if output.ndim > 3:
            B, C, H, W = output.shape
            # (B, 1, H, W) -> (B, H*W)
            output = output.reshape(B, -1)

        cdfs = self.compute_cdf(data=target)
        cdfs = torch.nan_to_num(cdfs, nan=0.0)

        if self.ignore_nans:
            nans_idx = torch.isnan(target)
            output = output[~nans_idx]
            target = target[~nans_idx]
            cdfs = cdfs[~nans_idx]

        loss_mae = torch.mean(torch.abs(target - output))
        loss_asym = torch.mean(
            (cdfs**self.cdf_pow) * torch.max(torch.tensor(0.0), target - output)
        )
        loss = loss_mae + self.asym_weight * loss_asym
        return loss

    def _move_parameters_to(self, device: torch.device) -> None:
        """
        Move the Gamma parameter tensors to ``device`` if they are elsewhere.

        Parameters
        ----------
        device : torch.device
            Target device, usually that of the input data.
        """
        if self.loc.device == device:
            return
        self.shape = self.shape.to(device)
        self.scale = self.scale.to(device)
        self.loc = self.loc.to(device)

    @staticmethod
    def _load_reference_data(ref_path: str, var: str) -> tuple[np.ndarray, list[str]]:
        """
        Load the reference data used to fit the Gamma distributions.

        Parameters
        ----------
        ref_path : str
            Path to a Zarr store (``.zarr``) or a NetCDF file (``.nc``).

        var : str
            Name of the variable to load.

        Returns
        -------
        data : np.ndarray
            Reference data, shape (time, gridpoints).

        dates : list[str]
            Year of each time step.

        Raises
        ------
        ValueError
            If ``ref_path`` is neither ``.zarr`` nor ``.nc``.
        """
        if ref_path[-5:] == ".zarr":
            z = open_zarr_store(ref_path, fmt="auto")
            idx = z.attrs["variables"][var]
            # (B, C, GP) -> (B, GP)
            data = np.array(z["data"][:, idx, :]).squeeze()
            dates = z["dates"][:].astype("datetime64[Y]").astype(str).tolist()
        elif ref_path[-3:] == ".nc":
            z = xr.open_dataset(ref_path)[var]
            data = z.values
            dates = [str(date)[:4] for date in z.time.values]
            # (time, ...) -> (time, gridpoints)
            data = data.reshape(len(dates), -1)
        else:
            raise ValueError(
                f"'ref_path' must be a Zarr store (.zarr) or a NetCDF file (.nc), "
                f"got {ref_path}"
            )
        return data, dates

    def _compute_gamma_parameters(
        self, x: np.ndarray, threshold: float = 1.0
    ) -> tuple[float, float, float]:
        """
        Fit a Gamma distribution to the wet days of a 1-D series.

        Parameters
        ----------
        x : np.ndarray
            Precipitation series of one gridpoint.

        threshold : float, optional
            Minimum value of a wet day. By default 1.0.

        Returns
        -------
        tuple[float, float, float]
            Fitted (shape, loc, scale), in scipy's order. All NaN if the
            series is all NaN or the fit fails.
        """
        if np.sum(np.isnan(x)) == len(x):
            return np.nan, np.nan, np.nan

        x = x[~np.isnan(x)]
        x = x[x >= threshold]
        try:
            fit_shape, fit_loc, fit_scale = scipy.stats.gamma.fit(x)
        except Exception:
            fit_shape, fit_loc, fit_scale = np.nan, np.nan, np.nan
        return fit_shape, fit_loc, fit_scale
