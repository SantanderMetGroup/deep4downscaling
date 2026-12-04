# SPDX-License-Identifier: MIT

"""
Gradient-based input attribution (saliency) for trained downscalers.

The explainer differentiates a scalar summary ``S`` of the predictand (one target
variable reduced over a predictand box or gridpoint) with respect to the
network's predictor input. The resulting per-date, per-channel attribution maps
show which predictor channels a trained model relies on, e.g. to compare a
univariate with a multivariate emulator, or perfect (UPSRCM) with imperfect (GCM)
predictors.

Two more methods summarise the saliency maps of every predictand gridpoint
(González-Abad et al., 2023): the aggregated saliency map (``asm``), on the
predictor grid, and the saliency dispersion map (``sdm``), on the predictand
grid. See ``Explainer._explain_gridpoints``.

``Explainer`` subclasses ``downscaler`` and reuses its model, metadata,
normalizer, date and preprocessing machinery. Only the output location
(``{id_dir}/outputs/xai/``) and the forward call differ. Architectures with a
non-standard forward (e.g. the deterministic SongUNet) override
``_attribution_forward``, as the downscaler subclasses override ``downscale``.

Author: Jorge Baño-Medina
"""

import logging
import os
from typing import Any

import numpy as np
import torch
import xarray as xr

from deep4downscaling.core.downscalers.downscaler import Downscaler
from deep4downscaling.core.explainers.saliency_maps import (
    haversine_distance,
    postprocess_saliency,
)
from deep4downscaling.utils.paths import xai_dir
from deep4downscaling.utils.trans import from_pred_to_xarray, grid_coords_from_points

logger = logging.getLogger(__name__)


class Explainer(Downscaler):
    """
    Gradient-based input-attribution explainer.

    Inherits the full ``downscaler`` initialisation (model, metadata,
    normalizers, date pairing and batched preprocessing). Predictions are not
    written; instead ``explain`` writes an attribution Dataset to
    ``{id_dir}/outputs/xai/{saving_info['file']}``.

    Parameters
    ----------
    id_dir : str
        Run directory (``output_dir/run_ID``). The checkpoint is read from
        ``id_dir/outputs/models/`` and the attribution maps are written to
        ``id_dir/outputs/xai/``.

    input_data : dict
        Predictor configuration (``paths``, ``years`` and optional ``format``,
        ``zarr_cache_mb``, ``load_in_memory``), as for ``downscaler``.

    **kwargs : Any
        Forwarded to ``downscaler.__init__`` (``model_file``, ``saving_info``,
        ``ensemble_size``, ``forcing_data``, ...). When ``saving_info`` is
        given it must contain a ``file`` key.
    """

    def __init__(self, id_dir: str, input_data: dict, **kwargs: Any) -> None:
        """
        Initialise the downscaler machinery and redirect the output path.

        Parameters
        ----------
        id_dir : str
            Run directory (``output_dir/run_ID``).

        input_data : dict
            Predictor configuration, as for ``downscaler``.

        **kwargs : Any
            Forwarded to ``downscaler.__init__``.
        """
        super().__init__(id_dir=id_dir, input_data=input_data, **kwargs)
        self.id_dir = id_dir
        # Write to the run's outputs/xai/ dir instead of predictions/.
        if self.saving_info is not None:
            self.output_path = os.path.join(xai_dir(id_dir), self.saving_info["file"])
            logger.info("Attribution maps will be saved at: %s", self.output_path)
        logger.info("Gradient explainer ready")

    def explain(
        self,
        method: str = "gradient",
        target_var: str | None = None,
        reduction: str = "mean",
        target_region: dict | None = None,
        input_space: str = "normalized",
        target_space: str = "physical",
        percent: bool = True,
        time_reduction: str = "none",
        batch_size: int = 32,
        verbose: bool = True,
        noise_threshold: float = 0.1,
        gridpoint_batch_size: int = 256,
        **kwargs: Any,
    ) -> xr.Dataset:
        """
        Compute and save input-attribution maps.

        Parameters
        ----------
        method : str, optional
            ``"gradient"`` (aliases ``"grad"``, ``"saliency"``): saliency
            ``dS/dx`` of every date. ``"asm"``: aggregated saliency map.
            ``"sdm"``: saliency dispersion map. The last two use one saliency
            map per gridpoint of ``target_region`` and date, and read only
            ``target_var``, ``target_region``, ``input_space``, ``verbose``,
            ``noise_threshold`` and ``gridpoint_batch_size`` (see
            ``_explain_gridpoints``). ``"integrated-gradients"`` is recognised
            but not implemented. By default ``"gradient"``.

        target_var : str or None, optional
            Predictand whose response is differentiated. Required when the model
            has several predictands; by default the only predictand.

        reduction : {"mean", "sum"}, optional
            How the selected predictand region is reduced to the scalar ``S``.
            ``"mean"`` gives the per-gridpoint average sensitivity, ``"sum"`` the
            total. By default ``"mean"``.

        target_region : dict or None, optional
            Predictand box or gridpoint ``S`` is computed over (see
            ``_resolve_target_mask``). By default None, the whole valid domain.

        input_space : {"normalized", "raw"}, optional
            Predictor space the gradient is taken in. ``"normalized"`` gives
            ``dS/dx_norm`` (channels are unit-comparable). ``"raw"`` gives
            ``dS/dx_raw = dS/dx_norm / std`` in physical predictor units, keeping
            the normalizer in the graph. Both coincide without an x-normalizer.
            By default ``"normalized"``.

        target_space : {"physical", "model"}, optional
            Predictand space ``S`` is built in. ``"physical"`` applies the inverse
            y-normalizer so ``S`` is in physical units, which is required to
            compare models whose predictands are normalised differently.
            ``"model"`` uses the raw network output. By default ``"physical"``.

        percent : bool, optional
            Also emit the per-date relative views (``saliency_percent`` and
            ``channel_contribution_percent``), where each date's ``|saliency|``
            is normalised to sum to 100 % over all predictor pixels and
            variables. By default True.

        time_reduction : {"none", "mean_std"}, optional
            ``"none"`` writes the full per-date stack. ``"mean_std"`` accumulates
            the temporal statistics over the batch loop, without keeping the
            daily stack, and writes only their reductions (see
            ``_build_reduced_xai_dataset``). By default ``"none"``.

        batch_size : int, optional
            Dates per forward/backward pass. By default 32.

        verbose : bool, optional
            Log one line per batch (per date for ``asm`` and ``sdm``). By
            default True.

        noise_threshold : float, optional
            Only for ``asm`` and ``sdm``: values of a saliency map below this
            share of its maximum are set to 0. By default 0.1.

        gridpoint_batch_size : int, optional
            Only for ``asm`` and ``sdm``: gridpoints per forward/backward
            pass. By default 256.

        **kwargs : Any
            Accepted for recipe compatibility and ignored.

        Returns
        -------
        xr.Dataset
            The attribution Dataset, also written to ``self.output_path``.

        Raises
        ------
        ValueError
            If an argument has an invalid value, ``target_region`` selects no
            valid gridpoint, or the SDM has no coordinates to work with.
        NotImplementedError
            For lagged predictors, integrated gradients or distributional losses.

        Notes
        -----
        Samples are independent, so a single backward pass of the sum of the
        per-sample scalars yields correct per-sample gradients.

        If the target variable carries an operator (e.g. ``sqrt`` on ``pr``),
        the physical-space gradient stays in operator space.

        For ``input_space="raw"`` the percent views weight ``|saliency|`` by
        ``1 / mul_c`` per channel, so the cross-channel percentage is computed
        in normalized (scale-comparable) space and is not dominated by
        predictors of small physical magnitude (e.g. specific humidity). The
        signed saliency and ``channel_importance`` stay in raw units.
        """
        method = self._check_explain_args(
            method, input_space, target_space, time_reduction
        )
        self._check_deterministic_loss()

        c = self._resolve_target_channel(target_var)
        target_name = self.vars_y[c]
        region_mask = self._resolve_target_mask(target_region, target_name)
        n_region = int(region_mask.sum().item())
        if n_region == 0:
            raise ValueError("target_region selects no valid gridpoints.")
        if method in ("asm", "sdm"):
            ds = self._explain_gridpoints(
                method,
                c,
                region_mask,
                target_region,
                input_space,
                noise_threshold,
                gridpoint_batch_size,
                verbose,
            )
            return self._save_maps(ds)
        if reduction not in ("mean", "sum"):
            raise ValueError(f"reduction must be 'mean' or 'sum'; got {reduction!r}")
        logger.info(
            "Explaining '%s' (channel %d) over %d gridpoint(s), reduction=%s, "
            "method=%s",
            target_name,
            c,
            n_region,
            reduction,
            method,
        )

        self.model.eval()
        T = len(self.target_dates)
        n_batches = (T + batch_size - 1) // batch_size
        # "none" keeps every per-date map; "mean_std" only keeps running sums.
        reduce_time = time_reduction == "mean_std"
        sal_batches = []
        acc = None
        chan_weights = self._percent_channel_weights(input_space) if percent else None

        for b_idx in range(n_batches):
            i = b_idx * batch_size
            batch_dates = self.target_dates[i : i + batch_size]
            if verbose:
                logger.info(
                    "Batch %d/%d: %s to %s (%d dates)",
                    b_idx + 1,
                    n_batches,
                    batch_dates[0],
                    batch_dates[-1],
                    len(batch_dates),
                )

            g = self._batch_saliency(
                batch_dates,
                c,
                region_mask,
                n_region,
                reduction,
                input_space,
                target_space,
                target_name,
            )
            if reduce_time:
                acc = self._accumulate_reduction(
                    acc, g, percent=percent, chan_weights=chan_weights
                )
            else:
                sal_batches.append(g)

        if reduce_time:
            ds = self._build_reduced_xai_dataset(
                acc,
                method,
                target_name,
                reduction,
                target_region,
                input_space=input_space,
                target_space=target_space,
                percent=percent,
            )
        else:
            saliency = np.concatenate(sal_batches, axis=0)  # (T, C_x, *spatial_x)
            ds = self._build_xai_dataset(
                saliency,
                method,
                target_name,
                reduction,
                target_region,
                input_space=input_space,
                target_space=target_space,
                percent=percent,
                time_reduction=time_reduction,
                chan_weights=chan_weights,
            )

        return self._save_maps(ds)

    def _save_maps(self, ds: xr.Dataset) -> xr.Dataset:
        """
        Write an attribution Dataset to ``self.output_path``.

        Parameters
        ----------
        ds : xr.Dataset
            The attribution Dataset.

        Returns
        -------
        xr.Dataset
            ``ds``, unchanged.
        """
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        logger.info("Writing attribution Dataset to %s", self.output_path)
        ds.to_netcdf(self.output_path)
        return ds

    def _explain_gridpoints(
        self,
        method: str,
        c: int,
        region_mask: torch.Tensor,
        target_region: dict | None,
        input_space: str,
        noise_threshold: float,
        gridpoint_batch_size: int,
        verbose: bool,
    ) -> xr.Dataset:
        """
        Aggregated saliency map (ASM) or saliency dispersion map (SDM).

        For every date and every gridpoint of the region, the saliency map of
        that gridpoint (the gradient of its output with respect to the
        predictors) is turned into weights that add up to 1 (see
        ``postprocess_saliency``). Then:

        - ``"asm"``: the mean of the maps over gridpoints and dates. It shows
          where, and in which predictor variables, the model looks.
        - ``"sdm"``: for each gridpoint, the mean over dates of the distance
          (km) from the gridpoint to the predictors, weighted by its map. Low
          values mean that the gridpoint is explained by nearby predictors.

        Parameters
        ----------
        method : str
            ``"asm"`` or ``"sdm"``.

        c : int
            Index of the target variable in ``self.vars_y``.

        region_mask : torch.Tensor
            (G_y,) float mask of the gridpoints to explain.

        target_region : dict or None
            Target region, stored as a string attribute.

        input_space : str
            ``"normalized"`` or ``"raw"`` (see ``explain``).

        noise_threshold : float
            Share of the maximum of each map below which values are set to 0,
            between 0 and 1.

        gridpoint_batch_size : int
            Gridpoints per forward/backward pass.

        verbose : bool
            Log one line per date.

        Returns
        -------
        xr.Dataset
            ``asm`` on the predictor grid (see ``_build_asm_dataset``) or
            ``sdm`` on the predictand grid (see ``_build_sdm_dataset``).

        Raises
        ------
        ValueError
            If ``noise_threshold`` or ``gridpoint_batch_size`` is out of range,
            or the SDM lacks the coordinates of the predictors or predictands.

        Notes
        -----
        The cost is one forward and backward pass per gridpoint and date, in
        batches of ``gridpoint_batch_size`` gridpoints. Each map is divided by
        its own maximum, so the units of the target cancel out: the output of
        the model is differentiated as it is, without the inverse normalizer.
        """
        if not 0.0 <= noise_threshold <= 1.0:
            raise ValueError(
                f"noise_threshold must be between 0 and 1; got {noise_threshold!r}"
            )
        if gridpoint_batch_size < 1:
            raise ValueError(
                f"gridpoint_batch_size must be at least 1; got {gridpoint_batch_size!r}"
            )

        # Positions in the output of the model of the gridpoints to explain.
        gridpoints = torch.nonzero(region_mask).flatten()  # (N,)
        num_gridpoints = gridpoints.numel()
        num_dates = len(self.target_dates)
        logger.info(
            "Computing the %s of '%s': %d gridpoint(s), %d date(s)",
            method.upper(),
            self.vars_y[c],
            num_gridpoints,
            num_dates,
        )

        total = None
        if method == "sdm":
            lats_x, lons_x = self._predictor_point_coords()
            lats_y, lons_y = self._predictand_point_coords()
            total = torch.zeros(num_gridpoints, dtype=torch.float64, device=self.device)

        self.model.eval()
        for position, date in enumerate(self.target_dates):
            if verbose:
                logger.info("Date %d/%d: %s", position + 1, num_dates, date)
            inp = self._stack_to_device([self._preprocess_single_date(date)])  # (1, C_x, ...)

            for start in range(0, num_gridpoints, gridpoint_batch_size):
                batch = gridpoints[start : start + gridpoint_batch_size]  # (n,)
                maps = self._gridpoint_saliency(inp, date, c, batch, input_space)
                maps = postprocess_saliency(maps, noise_threshold)  # (n, C_x, ...)

                if method == "asm":
                    batch_sum = maps.sum(dim=0, dtype=torch.float64)  # (C_x, ...)
                    total = batch_sum if total is None else total + batch_sum
                else:
                    distances = haversine_distance(
                        lats_x, lons_x, lats_y[batch], lons_y[batch]
                    )  # (n, P)
                    # (n, C_x, ...) -> (n, P): weight of each predictor gridpoint
                    weights = maps.sum(dim=1).flatten(start_dim=1)
                    total[start : start + batch.numel()] += (weights * distances).sum(dim=1)

        attrs = {
            "method": method,
            "target_var": self.vars_y[c],
            "target_region": str(target_region),
            "input_space": input_space,
            "noise_threshold": float(noise_threshold),
            "n_dates": num_dates,
            "n_gridpoints": num_gridpoints,
            "id_dir": str(getattr(self, "id_dir", "")),
            "output_path": str(getattr(self, "output_path", "")),
        }
        if method == "asm":
            asm = total / (num_gridpoints * num_dates)
            return self._build_asm_dataset(asm.cpu().numpy(), attrs)
        sdm = total / num_dates
        return self._build_sdm_dataset(
            sdm.cpu().numpy(), gridpoints.cpu().numpy(), self.vars_y[c], attrs
        )

    def _gridpoint_saliency(
        self,
        inp: torch.Tensor,
        date: str,
        c: int,
        gridpoints: torch.Tensor,
        input_space: str,
    ) -> torch.Tensor:
        """
        Saliency maps of several gridpoints for one date.

        The predictors of the date are repeated once per gridpoint, so one
        backward pass of the sum of the selected outputs gives the gradient of
        each gridpoint in its own row.

        Parameters
        ----------
        inp : torch.Tensor
            (1, C_x, ...) preprocessed, unnormalised predictors of the date.

        date : str
            Target date, used to build the forcings if any.

        c : int
            Index of the target variable in ``self.vars_y``.

        gridpoints : torch.Tensor
            (n,) positions of the gridpoints in the output of the model.

        input_space : str
            ``"normalized"`` or ``"raw"`` (see ``explain``).

        Returns
        -------
        torch.Tensor
            (n, C_x, ...) signed gradients on ``self.device``.
        """
        num_gridpoints = gridpoints.numel()
        # A copy, not a view: the normalizer works in place.
        repeated = inp.repeat(num_gridpoints, *([1] * (inp.dim() - 1)))
        grad_leaf, x_model = self._select_gradient_leaf(repeated, input_space)

        out = self._attribution_forward(x_model, [date] * num_gridpoints)  # (n, C_y, G_y)
        rows = torch.arange(num_gridpoints, device=out.device)
        selected = out[rows, c, gridpoints]  # (n,)

        self.model.zero_grad(set_to_none=True)
        selected.sum().backward()
        return grad_leaf.grad.detach()

    def _predictor_point_coords(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Latitude and longitude of every predictor gridpoint.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            ``(lats, lons)``: float64 tensors of shape (P,) on ``self.device``,
            in the order of a flattened saliency map (row-major for 2D
            predictors).

        Raises
        ------
        ValueError
            If the coordinates are not available or do not match the predictor
            grid.
        """
        lat, lon = self._load_predictor_latlon()
        if lat is None or lon is None:
            raise ValueError(
                "The SDM needs the latitude and longitude of the predictors, and "
                "the predictor store has none: set saving_info.predictor_template."
            )
        on_grid = bool(self.transform_to_2D_x)
        num_points = self.H_x * self.W_x if on_grid else self.G_x
        one_per_axis = lat.ndim == 1 and lon.ndim == 1
        if on_grid and one_per_axis and (lat.size, lon.size) == (self.H_x, self.W_x):
            # One latitude per row and one longitude per column -> one per gridpoint.
            lat, lon = np.meshgrid(lat, lon, indexing="ij")
        if lat.size != num_points or lon.size != num_points:
            raise ValueError(
                f"The predictor coordinates (shapes {lat.shape} and {lon.shape}) do "
                f"not match the {num_points} predictor gridpoints."
            )
        return self._coords_to_device(lat), self._coords_to_device(lon)

    def _predictand_point_coords(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Latitude and longitude of every predictand gridpoint.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            ``(lats, lons)``: float64 tensors of shape (G_y,) on
            ``self.device``, in the order of the output of the model.

        Raises
        ------
        ValueError
            If the checkpoint does not hold one coordinate per gridpoint.
        """
        lat = np.asarray(self.metadata.get("lats_y"))
        lon = np.asarray(self.metadata.get("lons_y"))
        if lat.size != self.G_y or lon.size != self.G_y:
            raise ValueError(
                "The SDM needs the latitude and longitude of every predictand "
                f"gridpoint; the checkpoint has {lat.size} latitudes and {lon.size} "
                f"longitudes for {self.G_y} gridpoints."
            )
        return self._coords_to_device(lat), self._coords_to_device(lon)

    def _coords_to_device(self, coords: np.ndarray) -> torch.Tensor:
        """
        Flatten coordinates into a float64 tensor on ``self.device``.

        Parameters
        ----------
        coords : np.ndarray
            Latitudes or longitudes, of any shape.

        Returns
        -------
        torch.Tensor
            (P,) float64 tensor.
        """
        flat = np.asarray(coords, dtype=np.float64).reshape(-1)
        return torch.from_numpy(flat).to(self.device)

    def _build_asm_dataset(self, asm: np.ndarray, attrs: dict) -> xr.Dataset:
        """
        Wrap the aggregated saliency map into an ``xr.Dataset``.

        Parameters
        ----------
        asm : np.ndarray
            (C_x, *spatial_x) map.

        attrs : dict
            Global attributes.

        Returns
        -------
        xr.Dataset
            Dataset with ``asm`` on the predictor variables and grid, which
            adds up to 1 (less when some maps were 0 everywhere). Predictor
            lat/lon are attached when available.
        """
        dims, coords, _ = self._predictor_dims_coords()
        ds = xr.Dataset({"asm": (dims, asm.astype("float32"))}, coords=coords)
        ds.attrs.update(attrs)
        ds.attrs["description"] = (
            "Aggregated saliency map: mean, over the gridpoints of the target "
            "region and the dates, of the saliency map of each gridpoint (the "
            "absolute gradient of its output w.r.t. the predictors, divided by "
            "its maximum, filtered below noise_threshold and scaled to add up "
            "to 1)."
        )
        return self._attach_predictor_coords(ds)

    def _build_sdm_dataset(
        self, sdm: np.ndarray, gridpoints: np.ndarray, target_var: str, attrs: dict
    ) -> xr.Dataset:
        """
        Wrap the saliency dispersion map into an ``xr.Dataset``.

        Parameters
        ----------
        sdm : np.ndarray
            (N,) dispersion of the explained gridpoints, in km.

        gridpoints : np.ndarray
            (N,) positions of those gridpoints in the output of the model.

        target_var : str
            Target variable, used to pick its grid in a multi-variable
            template.

        attrs : dict
            Global attributes.

        Returns
        -------
        xr.Dataset
            Dataset with ``sdm`` in the layout of a prediction file without
            ``time`` and ``member`` (see ``Downscaler._setup_coordinates``).
            Gridpoints outside the target region or without data are NaN.
        """
        values = np.full((1, 1, self.G_y), np.nan, dtype=np.float32)
        values[0, 0, gridpoints] = sdm
        H, W = self._grid_shape
        ds = from_pred_to_xarray(
            values,
            self.target_stamps[:1],
            [target_var],
            self.lats,
            self.lons,
            self.template,
            H,
            W,
            precomputed_mask=self._template_mask,
        )
        ds = ds.isel(time=0, drop=True).rename({target_var: "sdm"})
        ds["sdm"].attrs["units"] = "km"
        ds.attrs.update(attrs)
        ds.attrs["description"] = (
            "Saliency dispersion map: for each gridpoint of the target region, "
            "the mean over the dates of the Haversine distance (km) from the "
            "gridpoint to the predictor gridpoints, weighted by its saliency map "
            "(the absolute gradient of its output w.r.t. the predictors, divided "
            "by its maximum, filtered below noise_threshold and scaled to add up "
            "to 1)."
        )
        return ds

    def _attribution_forward(
        self, inp_norm: torch.Tensor, batch_dates: list
    ) -> torch.Tensor:
        """
        Forward pass whose output stays attached to the autograd graph.

        Mirrors the base ``downscaler.downscale`` forward ``model(inp, f)`` but
        without ``inference_mode`` / ``no_grad``. Subclasses override it for
        other signatures (see ``ExplainerSongUNetDet``).

        Parameters
        ----------
        inp_norm : torch.Tensor
            (B, C_x, ...) normalised predictor tensor that requires grad (or
            depends on a leaf that does).

        batch_dates : list
            Target dates of this batch, used to build the forcings if any.

        Returns
        -------
        torch.Tensor
            (B, C_y, G_y) model output in normalised space.
        """
        f = self._stack_to_device(
            [self._preprocess_forcing_date(d) for d in batch_dates]
        )
        if self.forcing_data is not None and self.norm_f is not None:
            f = self.norm_f(f)
        return self.model(inp_norm, f)

    def _check_explain_args(
        self,
        method: str | None,
        input_space: str,
        target_space: str,
        time_reduction: str,
    ) -> str:
        """
        Validate the ``explain`` options and return the normalised method name.

        Parameters
        ----------
        method : str or None
            Attribution method; None means ``"gradient"``.

        input_space : str
            Must be ``"normalized"`` or ``"raw"``.

        target_space : str
            Must be ``"physical"`` or ``"model"``.

        time_reduction : str
            Must be ``"none"`` or ``"mean_std"``.

        Returns
        -------
        str
            The lower-cased method name.

        Raises
        ------
        ValueError
            If an option has an invalid value or the method is unknown.
        NotImplementedError
            For lagged predictors or integrated gradients.
        """
        if input_space not in ("normalized", "raw"):
            raise ValueError(
                f"input_space must be 'normalized' or 'raw'; got {input_space!r}"
            )
        if target_space not in ("physical", "model"):
            raise ValueError(
                f"target_space must be 'physical' or 'model'; got {target_space!r}"
            )
        if time_reduction not in ("none", "mean_std"):
            raise ValueError(
                f"time_reduction must be 'none' or 'mean_std'; got "
                f"{time_reduction!r}"
            )
        # num_lagged_x counts the previous steps: 1 already means two time
        # steps per sample, with an extra lag axis (L, C, ...).
        if (self.num_lagged_x or 0) > 0:
            raise NotImplementedError(
                "d4d-explain only supports single-step predictors "
                f"(num_lagged_x == 0); got num_lagged_x={self.num_lagged_x}."
            )
        method = (method or "gradient").lower()
        if method in ("integrated-gradients", "integrated_gradients", "ig"):
            raise NotImplementedError(
                "integrated-gradients is not yet implemented; use method: gradient."
            )
        if method not in ("gradient", "grad", "saliency", "asm", "sdm"):
            raise ValueError(
                f"Unknown attribution method: {method!r}. Use 'gradient', 'asm' "
                "or 'sdm'."
            )
        return method

    def _check_deterministic_loss(self) -> None:
        """
        Refuse checkpoints trained with a distributional loss.

        Attribution differentiates the model's direct output channels, which
        equal the predictands only for deterministic (e.g. MSE) regressors. For
        distributional losses the outputs are distribution parameters, so
        ``out[:, c]`` is not the variable.

        Raises
        ------
        NotImplementedError
            If the checkpoint's loss is ``NLLBerGammaLoss`` or
            ``NLLGaussianLoss``.
        """
        loss_name = (getattr(self, "loss_params", None) or {}).get("name", "")
        if loss_name in ("NLLBerGammaLoss", "NLLGaussianLoss"):
            raise NotImplementedError(
                f"Gradient attribution targets the model's direct output "
                f"channels, but loss '{loss_name}' emits distribution parameters "
                f"(not the predictand). Use a deterministic (MSE) checkpoint, or "
                f"extend the explainer to differentiate the post-processed "
                f"expectation."
            )

    def _batch_saliency(
        self,
        batch_dates: list,
        c: int,
        region_mask: torch.Tensor,
        n_region: int,
        reduction: str,
        input_space: str,
        target_space: str,
        target_name: str,
    ) -> np.ndarray:
        """
        Gradient of the reduced target response for one batch of dates.

        Parameters
        ----------
        batch_dates : list
            Target dates of the batch.

        c : int
            Index of the target variable in ``self.vars_y``.

        region_mask : torch.Tensor
            (G_y,) float mask of the gridpoints ``S`` is reduced over.

        n_region : int
            Number of gridpoints selected by ``region_mask``.

        reduction : str
            ``"mean"`` or ``"sum"``.

        input_space : str
            ``"normalized"`` or ``"raw"`` (see ``explain``).

        target_space : str
            ``"physical"`` or ``"model"`` (see ``explain``).

        target_name : str
            Name of the target variable, used in log messages.

        Returns
        -------
        np.ndarray
            (B, C_x, *spatial_x) gradient on the CPU.
        """
        inp = self._stack_to_device(
            [self._preprocess_single_date(d) for d in batch_dates]
        )  # (B, C_x, ...)
        grad_leaf, x_model = self._select_gradient_leaf(inp, input_space)

        out = self._attribution_forward(x_model, batch_dates)  # (B, C_y, G_y)

        # Physical units make models with different y-normalizers comparable.
        # inverse_transform is affine and out of place, so it stays differentiable.
        if target_space == "physical" and self.norm_y is not None:
            out = self.norm_y.inverse_transform(out, in_place=False)
            if self._ops_y is not None and self._ops_y[c] is not None:
                logger.warning(
                    "target_var '%s' carries an operator; physical-space "
                    "gradient is in operator space (operator inverse is not "
                    "applied differentiably).",
                    target_name,
                )

        sel = out[:, c]  # (B, G_y)
        masked = sel * region_mask
        per_sample = masked.flatten(start_dim=1).sum(dim=1)  # (B,)
        if reduction == "mean":
            per_sample = per_sample / n_region
        scalar = per_sample.sum()

        self.model.zero_grad(set_to_none=True)
        scalar.backward()
        return grad_leaf.grad.detach().to("cpu").numpy()

    def _select_gradient_leaf(
        self, inp: torch.Tensor, input_space: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Choose the leaf the gradient lands on and the tensor the model consumes.

        Parameters
        ----------
        inp : torch.Tensor
            (B, C_x, ...) preprocessed, unnormalised predictors.

        input_space : str
            ``"normalized"``: the leaf is the normalised input. ``"raw"``: the
            leaf is the raw (operator-space) predictor and the normalizer stays
            in the graph, so the gradient is in raw units.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            ``(grad_leaf, x_model)``. They are the same tensor unless
            ``input_space="raw"`` and an x-normalizer exists.
        """
        if self.norm_x is None:
            if input_space == "normalized":
                logger.warning(
                    "No norm_x in metadata: differentiating w.r.t. raw "
                    "inputs (raw == normalized here)."
                )
            grad_leaf = inp.detach().requires_grad_(True)
            return grad_leaf, grad_leaf
        if input_space == "raw":
            grad_leaf = inp.detach().requires_grad_(True)
            return grad_leaf, self._apply_norm_x(grad_leaf)
        x_model = self.norm_x(inp).detach().requires_grad_(True)
        return x_model, x_model

    def _apply_norm_x(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the x-normalizer out of place.

        The normalizer's ``forward`` works in place by default, which fails on a
        leaf tensor that requires grad.

        Parameters
        ----------
        x : torch.Tensor
            (B, C_x, ...) raw predictors.

        Returns
        -------
        torch.Tensor
            The normalised predictors, attached to the autograd graph.
        """
        if hasattr(self.norm_x, "transform"):
            return self.norm_x.transform(x, in_place=False)
        return self.norm_x(x)  # plain callable (e.g. test stub)

    def _resolve_target_channel(self, target_var: str | None) -> int:
        """
        Index of ``target_var`` within ``self.vars_y``.

        Parameters
        ----------
        target_var : str or None
            Predictand name. None is allowed only for single-predictand models.

        Returns
        -------
        int
            Channel index of the target variable.

        Raises
        ------
        ValueError
            If ``target_var`` is None for a multi-predictand model or is not a
            predictand.
        """
        if target_var is None:
            if len(self.vars_y) == 1:
                return 0
            raise ValueError(
                "target_var must be set when the model has multiple predictands: "
                f"{self.vars_y}"
            )
        if target_var not in self.vars_y:
            raise ValueError(
                f"target_var {target_var!r} not in predictands {self.vars_y}"
            )
        return self.vars_y.index(target_var)

    def _resolve_target_mask(
        self, target_region: dict | None, target_var: str
    ) -> torch.Tensor:
        """
        Float mask over the predictand grid marking the gridpoints ``S`` uses.

        Parameters
        ----------
        target_region : dict or None
            Region specification (all keys optional)::

                type: box | point | all   # None region means all
                # index-based, half-open [start, stop) like numpy slicing:
                i: [i0, i1]    # rows (H_y); int for a point
                j: [j0, j1]    # cols (W_y); int for a point
                # or geographic, inclusive nearest gridpoint (1D lats_y/lons_y):
                lat: [lo, hi]  # float for a point
                lon: [lo, hi]  # float for a point
                # flat (1D) predictand grids use the gridpoint index instead:
                g: [g0, g1]

        target_var : str
            Target variable, used to pick its gridpoints with data.

        Returns
        -------
        torch.Tensor
            (G_y,) float32 mask on ``self.device``, without the gridpoints
            that have no target data (see ``_valid_mask_for``).

        Notes
        -----
        The model output is flat, (B, C_y, G_y). For a gridded predictand the
        region is selected on the (H_y, W_y) grid and then flattened in
        row-major order, the order of the gridpoints in the output.
        """
        on_grid = self.H_y is not None and self.W_y is not None
        spatial = (self.H_y, self.W_y) if on_grid else (self.G_y,)
        valid = self._valid_mask_for(target_var, spatial)

        if target_region is None or target_region.get("type", "box") == "all":
            sel = np.ones(spatial, dtype=bool)
        elif on_grid:
            i0, i1, j0, j1 = self._region_to_indices_2d(target_region)
            sel = np.zeros(spatial, dtype=bool)
            sel[i0:i1, j0:j1] = True
        else:
            g0, g1 = self._region_to_indices_1d(target_region)
            sel = np.zeros(spatial, dtype=bool)
            sel[g0:g1] = True

        # (H_y, W_y) or (G_y,) -> (G_y,)
        region = (sel & valid).reshape(-1)
        return torch.from_numpy(region.astype(np.float32)).to(self.device)

    def _valid_mask_for(self, target_var: str, spatial: tuple[int, ...]) -> np.ndarray:
        """
        Boolean mask of the gridpoints that have target data.

        Parameters
        ----------
        target_var : str
            Predictand variable; the first one is used when it is not a
            predictand.

        spatial : tuple[int, ...]
            Shape of the predictand grid.

        Returns
        -------
        np.ndarray
            Boolean mask of shape ``spatial``: False where the downscaler
            writes NaN (NaN of the template, or gridpoints without target data
            in training). All True when there are none.
        """
        if self._invalid_y is None:
            return np.ones(spatial, dtype=bool)
        idx_var = self.vars_y.index(target_var) if target_var in self.vars_y else 0
        # (G_y,) -> (H_y, W_y) or (G_y,)
        return ~self._invalid_y[idx_var].reshape(spatial)

    def _region_to_indices_2d(self, region: dict) -> tuple[int, int, int, int]:
        """
        Half-open index ranges of a region on a 2D predictand grid.

        Parameters
        ----------
        region : dict
            Region with index keys ``i`` / ``j`` or geographic keys
            ``lat`` / ``lon`` (see ``_resolve_target_mask``).

        Returns
        -------
        tuple[int, int, int, int]
            ``(i0, i1, j0, j1)``.

        Raises
        ------
        ValueError
            If the region has no usable keys, or geographic keys are used
            without 1D ``lats_y`` / ``lons_y`` matching the grid.
        """
        rtype = region.get("type", "box")
        if "i" in region or "j" in region:
            i0, i1 = self._index_span(region.get("i"), self.H_y, rtype)
            j0, j1 = self._index_span(region.get("j"), self.W_y, rtype)
            return i0, i1, j0, j1
        if "lat" in region or "lon" in region:
            lats = np.asarray(self.metadata.get("lats_y"))
            lons = np.asarray(self.metadata.get("lons_y"))
            num_gridpoints = self.H_y * self.W_y
            if lats.size == num_gridpoints and lons.size == num_gridpoints:
                # One value per gridpoint, as d4d-create writes them: keep one
                # latitude per row and one longitude per column.
                dims, coords = grid_coords_from_points(lats, lons, self.H_y, self.W_y)
                if dims == ("lat", "lon"):
                    lats, lons = coords["lat"], coords["lon"]
            if (
                lats.ndim != 1
                or lons.ndim != 1
                or len(lats) != self.H_y
                or len(lons) != self.W_y
            ):
                raise ValueError(
                    "A geographic target_region needs a latitude-longitude grid "
                    "(one latitude per row and one longitude per column); use the "
                    "index keys i/j instead."
                )
            i0, i1 = self._geo_span(region.get("lat"), lats, rtype)
            j0, j1 = self._geo_span(region.get("lon"), lons, rtype)
            return i0, i1, j0, j1
        raise ValueError(
            "target_region of type box/point needs i/j (index) or lat/lon "
            "(geographic) keys."
        )

    def _region_to_indices_1d(self, region: dict) -> tuple[int, int]:
        """
        Half-open index range of a region on a flat (1D) predictand grid.

        Parameters
        ----------
        region : dict
            Region with a ``g`` gridpoint-index key.

        Returns
        -------
        tuple[int, int]
            ``(g0, g1)``.

        Raises
        ------
        ValueError
            If the region has no ``g`` key.
        """
        rtype = region.get("type", "box")
        if "g" in region:
            return self._index_span(region.get("g"), self.G_y, rtype)
        raise ValueError(
            "target_region on a 1D (non-2D) predictand grid needs a 'g' "
            "gridpoint-index key."
        )

    @staticmethod
    def _index_span(
        spec: int | list | tuple | None, n: int, rtype: str
    ) -> tuple[int, int]:
        """
        Half-open ``[start, stop)`` index range from an index specification.

        Parameters
        ----------
        spec : int, list, tuple or None
            An index (point) or ``[lo, hi]`` (box). None selects the full axis.

        n : int
            Length of the axis; the range is clipped to ``[0, n)``.

        rtype : str
            Region type; ``"point"`` uses only the first element of ``spec``.

        Returns
        -------
        tuple[int, int]
            ``(start, stop)``.
        """
        if spec is None:
            return 0, n
        if rtype == "point" or np.isscalar(spec):
            s = int(spec[0] if isinstance(spec, (list, tuple)) else spec)
            s = max(0, min(s, n - 1))
            return s, s + 1
        lo, hi = int(spec[0]), int(spec[1])
        lo, hi = sorted((lo, hi))
        return max(0, lo), min(hi, n)

    @staticmethod
    def _geo_span(
        spec: float | list | tuple | None, coord1d: np.ndarray, rtype: str
    ) -> tuple[int, int]:
        """
        Half-open index range from geographic coordinates, with inclusive ends.

        Parameters
        ----------
        spec : float, list, tuple or None
            A coordinate (point) or ``[lo, hi]`` (box), matched to the nearest
            gridpoint. None selects the full axis.

        coord1d : np.ndarray
            1D coordinate values of the axis.

        rtype : str
            Region type; ``"point"`` uses only the first element of ``spec``.

        Returns
        -------
        tuple[int, int]
            ``(start, stop)``; ``stop`` is one past the nearest index of the
            upper bound.
        """
        if spec is None:
            return 0, len(coord1d)

        def nearest(v: float) -> int:
            return int(np.argmin(np.abs(coord1d - float(v))))

        if rtype == "point" or np.isscalar(spec):
            s = nearest(spec[0] if isinstance(spec, (list, tuple)) else spec)
            return s, s + 1
        a, b = nearest(spec[0]), nearest(spec[1])
        a, b = sorted((a, b))
        return a, b + 1

    def _percent_channel_weights(self, input_space: str) -> np.ndarray | None:
        """
        Per-channel weights that put raw-space ``|saliency|`` into normalized space.

        Used for the relative (percent) views only. The affine normalizer maps
        ``x_norm = mul * x + add``, so ``dS/dx_norm = dS/dx_raw / mul`` and the
        weight is ``1 / mul_c`` (the predictor std for mean_std/std scaling).

        Parameters
        ----------
        input_space : str
            ``"normalized"`` or ``"raw"``.

        Returns
        -------
        np.ndarray or None
            (C_x,) float64 weights (0 where ``mul_c`` is 0) for
            ``input_space="raw"`` with an x-normalizer; None otherwise, since
            ``|saliency|`` is then already comparable across channels.
        """
        if input_space != "raw" or self.norm_x is None:
            return None
        mul = np.asarray(self.norm_x._norm_mul.detach().cpu(), dtype=np.float64)
        with np.errstate(divide="ignore"):
            w = np.where(mul != 0.0, 1.0 / mul, 0.0)
        return w

    @staticmethod
    def _apply_chan_weights(
        abs_arr: np.ndarray, chan_weights: np.ndarray | None
    ) -> np.ndarray:
        """
        Multiply ``|saliency|`` by per-channel weights along axis 1.

        Parameters
        ----------
        abs_arr : np.ndarray
            (N, C_x, *spatial) absolute saliency.

        chan_weights : np.ndarray or None
            (C_x,) weights; None returns ``abs_arr`` unchanged.

        Returns
        -------
        np.ndarray
            The weighted array.
        """
        if chan_weights is None:
            return abs_arr
        shape = [1] * abs_arr.ndim
        shape[1] = abs_arr.shape[1]
        return abs_arr * np.asarray(chan_weights).reshape(shape)

    def _build_xai_dataset(
        self,
        saliency: np.ndarray,
        method: str,
        target_var: str,
        reduction: str,
        region: dict | None,
        input_space: str = "normalized",
        target_space: str = "physical",
        percent: bool = True,
        time_reduction: str = "none",
        chan_weights: np.ndarray | None = None,
    ) -> xr.Dataset:
        """
        Wrap the per-date saliency into an ``xr.Dataset``.

        Parameters
        ----------
        saliency : np.ndarray
            (T, C_x, *spatial_x) signed gradient.

        method : str
            Attribution method, stored as attribute.

        target_var : str
            Target variable, stored as attribute.

        reduction : str
            Region reduction, stored as attribute.

        region : dict or None
            Target region, stored as a string attribute.

        input_space : str, optional
            Stored as attribute. By default ``"normalized"``.

        target_space : str, optional
            Stored as attribute. By default ``"physical"``.

        percent : bool, optional
            Also emit the percent views. By default True.

        time_reduction : str, optional
            Stored as attribute. By default ``"none"``.

        chan_weights : np.ndarray or None, optional
            Per-channel weights for the percent views (see
            ``_percent_channel_weights``). By default None.

        Returns
        -------
        xr.Dataset
            Dataset with ``saliency`` (signed gradient) and
            ``channel_importance`` (per-date mean ``|saliency|`` per channel)
            and, when ``percent``, ``saliency_percent`` (each pixel/variable's
            percentage of the date's total attribution) and
            ``channel_contribution_percent`` (its spatial sum, which adds up to
            100 % across variables per date). Predictor lat/lon are attached
            when available.
        """
        dims, coords, abs_axes = self._predictor_dims_coords(times=self.target_stamps)

        ds = xr.Dataset(
            {"saliency": (dims, saliency.astype("float32"))}, coords=coords
        )
        ds["channel_importance"] = np.abs(ds["saliency"]).mean(dim=abs_axes)

        if percent:
            absS = self._apply_chan_weights(np.abs(saliency), chan_weights)
            sum_axes = tuple(range(1, absS.ndim))  # var_x and all spatial dims
            total = absS.sum(axis=sum_axes, keepdims=True)
            total = np.where(total == 0, np.nan, total)  # avoid 0/0 on null dates
            pct = (absS / total * 100.0).astype("float32")
            ds["saliency_percent"] = (dims, pct)
            ds["channel_contribution_percent"] = ds["saliency_percent"].sum(
                dim=abs_axes
            )

        ds.attrs.update(
            {
                "method": method,
                "target_var": target_var,
                "reduction": reduction,
                "target_region": str(region),
                "input_space": input_space,
                "target_space": target_space,
                "time_reduction": time_reduction,
                "id_dir": str(getattr(self, "id_dir", "")),
                "output_path": str(getattr(self, "output_path", "")),
                "description": (
                    "Gradient of the reduced target-variable response (S) w.r.t. "
                    "the predictor input. 'channel_importance' ranks predictor "
                    "channels by mean |saliency| (raw units); 'saliency_percent' "
                    "gives each pixel/variable's % of the per-date total "
                    "attribution, computed in normalized (scale-comparable) space "
                    "for input_space=raw so the cross-channel % is not dominated "
                    "by small-magnitude predictors."
                ),
            }
        )
        return self._attach_predictor_coords(ds)

    def _build_reduced_xai_dataset(
        self,
        acc: dict,
        method: str,
        target_var: str,
        reduction: str,
        region: dict | None,
        input_space: str = "normalized",
        target_space: str = "physical",
        percent: bool = True,
    ) -> xr.Dataset:
        """
        Build the temporal-reduction Dataset (``time_reduction="mean_std"``).

        Parameters
        ----------
        acc : dict
            Accumulators filled by ``_accumulate_reduction``.

        method : str
            Attribution method, stored as attribute.

        target_var : str
            Target variable, stored as attribute.

        reduction : str
            Region reduction, stored as attribute.

        region : dict or None
            Target region, stored as a string attribute.

        input_space : str, optional
            Stored as attribute. By default ``"normalized"``.

        target_space : str, optional
            Stored as attribute. By default ``"physical"``.

        percent : bool, optional
            Also emit the percent views. By default True.

        Returns
        -------
        xr.Dataset
            Dataset without a ``time`` axis holding ``saliency_mean`` (signed
            temporal mean), ``saliency_std`` (population std),
            ``channel_importance_mean`` (temporal mean of the per-date mean
            ``|saliency|``) and, when ``percent``, ``saliency_percent_mean`` and
            ``channel_contribution_percent_mean``. Predictor lat/lon are attached
            when available.
        """
        dims, coords, _ = self._predictor_dims_coords()

        n = max(acc["n"], 1)
        mean = acc["sum_J"] / n
        # Population variance (ddof=0), as xarray's default .std("time"), clamped
        # at 0 against round-off.
        var = np.clip(acc["sum_J2"] / n - mean**2, 0.0, None)

        ds = xr.Dataset(
            {
                "saliency_mean": (dims, mean.astype("float32")),
                "saliency_std": (dims, np.sqrt(var).astype("float32")),
                "channel_importance_mean": (
                    ("var_x",),
                    (acc["sum_CI"] / n).astype("float32"),
                ),
            },
            coords=coords,
        )

        if percent:
            n_pct = max(acc["n_pct"], 1)
            ds["saliency_percent_mean"] = (
                dims,
                (acc["sum_pct"] / n_pct).astype("float32"),
            )
            ds["channel_contribution_percent_mean"] = (
                ("var_x",),
                (acc["sum_chan_pct"] / n).astype("float32"),
            )

        ds.attrs.update(
            {
                "method": method,
                "target_var": target_var,
                "reduction": reduction,
                "target_region": str(region),
                "input_space": input_space,
                "target_space": target_space,
                "time_reduction": "mean_std",
                "n_dates": int(acc["n"]),
                "id_dir": str(getattr(self, "id_dir", "")),
                "output_path": str(getattr(self, "output_path", "")),
                "description": (
                    "Temporal mean/std of the gradient attribution. "
                    "'saliency_mean' = E_t[dS/dx] (signed, raw units); "
                    "'channel_importance_mean' = E_t[mean_g|dS/dx|] (raw, |.| "
                    "before both reductions, robust to sign cancellation); "
                    "'*_percent_mean' = time-mean of the per-date relative "
                    "attribution, computed in normalized (scale-comparable) space "
                    "for input_space=raw so the cross-channel % is not dominated "
                    "by small-magnitude predictors."
                ),
            }
        )
        return self._attach_predictor_coords(ds)

    def _predictor_dims_coords(
        self, times: np.ndarray | None = None
    ) -> tuple[tuple[str, ...], dict, tuple[str, ...]]:
        """
        Dimension names and coordinates of the predictor-grid attribution maps.

        Parameters
        ----------
        times : np.ndarray or None, optional
            Time stamps. When given, a leading ``time`` dimension is added. By
            default None.

        Returns
        -------
        tuple[tuple[str, ...], dict, tuple[str, ...]]
            ``(dims, coords, spatial_dims)``: ``(time,) var_x, y_x, x_x`` for 2D
            predictors or ``(time,) var_x, gridpoint_x`` for flat ones, the
            matching coordinates, and the spatial dimension names.
        """
        dims = ()
        coords = {}
        if times is not None:
            dims = ("time",)
            coords["time"] = times
        coords["var_x"] = list(self.vars_x)

        if self.transform_to_2D_x:
            coords["y_x"] = np.arange(self.H_x)
            coords["x_x"] = np.arange(self.W_x)
            spatial_dims = ("y_x", "x_x")
        else:
            coords["gridpoint_x"] = np.arange(self.G_x)
            spatial_dims = ("gridpoint_x",)
        return dims + ("var_x",) + spatial_dims, coords, spatial_dims

    def _load_predictor_latlon(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """
        Latitude and longitude of the predictor grid.

        Read from ``saving_info['predictor_template']`` (a NetCDF with 1D lat/lon
        for a regular grid or 2D for a projected one) when set and readable,
        otherwise from the predictor store's ``latitudes`` / ``longitudes``.

        Returns
        -------
        tuple[np.ndarray or None, np.ndarray or None]
            ``(lat, lon)``, or ``(None, None)`` if unavailable.
        """
        tpl = (self.saving_info or {}).get("predictor_template")
        if tpl:
            try:
                t = xr.open_dataset(tpl)
                lat = next(
                    t[n] for n in ("lat", "latitude", "lats") if n in t.variables
                )
                lon = next(
                    t[n] for n in ("lon", "longitude", "lons") if n in t.variables
                )
                return np.asarray(lat.values), np.asarray(lon.values)
            except (OSError, StopIteration, KeyError) as e:
                logger.warning("Could not read predictor_template '%s' (%s).", tpl, e)
        try:
            return (
                np.asarray(self.x[0]["latitudes"][:]),
                np.asarray(self.x[0]["longitudes"][:]),
            )
        except (KeyError, IndexError, TypeError):
            return None, None

    def _attach_predictor_coords(self, ds: xr.Dataset) -> xr.Dataset:
        """
        Attach geographic ``lat`` / ``lon`` coordinates to an attribution Dataset.

        Lets the saliency maps be drawn on the predictor grid. Handles regular
        (1D lat/lon) and projected (2D lat/lon) grids.

        Parameters
        ----------
        ds : xr.Dataset
            Attribution Dataset on ``y_x`` / ``x_x`` or ``gridpoint_x`` dims.

        Returns
        -------
        xr.Dataset
            ``ds`` with ``lat`` / ``lon`` coordinates, or ``ds`` unchanged (with
            a warning) if no coordinates are available or their shapes do not
            match the grid.
        """
        lat, lon = self._load_predictor_latlon()
        if lat is None or lon is None:
            logger.warning(
                "No predictor lat/lon available (set saving_info.predictor_template); "
                "saliency written on index dims only."
            )
            return ds

        if "y_x" in ds.dims and "x_x" in ds.dims:
            H, W = ds.sizes["y_x"], ds.sizes["x_x"]
            if lat.ndim == 2 and lat.shape == (H, W) and lon.shape == (H, W):
                return ds.assign_coords(
                    lat=(("y_x", "x_x"), lat), lon=(("y_x", "x_x"), lon)
                )
            if lat.ndim == 1 and lat.size == H and lon.size == W:
                return ds.assign_coords(lat=(("y_x",), lat), lon=(("x_x",), lon))
        elif "gridpoint_x" in ds.dims:
            G = ds.sizes["gridpoint_x"]
            if lat.size == G and lon.size == G:
                return ds.assign_coords(
                    lat=(("gridpoint_x",), lat.ravel()),
                    lon=(("gridpoint_x",), lon.ravel()),
                )

        logger.warning(
            "Predictor lat/lon shapes (%s, %s) do not match the saliency grid "
            "%s; coordinates not attached.",
            lat.shape,
            lon.shape,
            dict(ds.sizes),
        )
        return ds

    def _accumulate_reduction(
        self,
        acc: dict | None,
        g: np.ndarray,
        percent: bool = True,
        chan_weights: np.ndarray | None = None,
    ) -> dict:
        """
        Add one batch of saliency to the temporal-statistics accumulators.

        Used for ``time_reduction="mean_std"``. Tracks running sums of the
        signed gradient, its square and the per-date channel importance
        (spatial mean of ``|J|``) and, when ``percent``, of the per-date relative
        attribution. All sums are float64 for stability over thousands of dates.

        Parameters
        ----------
        acc : dict or None
            Accumulators from the previous batch; None creates them.

        g : np.ndarray
            (B, C_x, *spatial_x) saliency of the batch.

        percent : bool, optional
            Also accumulate the percent views. By default True.

        chan_weights : np.ndarray or None, optional
            Per-channel weights applied to ``|J|`` for the percent views only
            (``sum_J``, ``sum_J2`` and ``sum_CI`` stay in raw units). By default
            None.

        Returns
        -------
        dict
            The updated accumulators (``acc`` is modified in place when given).
        """
        g = g.astype(np.float64)
        spatial_axes = tuple(range(2, g.ndim))
        absg = np.abs(g)

        if acc is None:
            acc = self._init_accumulators(g, percent)

        acc["sum_J"] += g.sum(axis=0)
        acc["sum_J2"] += np.square(g).sum(axis=0)
        acc["sum_CI"] += absg.mean(axis=spatial_axes).sum(axis=0)
        acc["n"] += g.shape[0]

        if percent:
            absg_w = self._apply_chan_weights(absg, chan_weights)
            # Null (all-zero) dates become NaN so they count neither in the sum
            # nor in n_pct, matching the skipna time mean of the per-date layout.
            sum_axes = tuple(range(1, g.ndim))
            total = absg_w.sum(axis=sum_axes, keepdims=True)  # (B, 1, ...)
            valid = total[(slice(None),) + (0,) * (g.ndim - 1)] > 0  # (B,)
            total = np.where(total == 0, np.nan, total)
            pct = absg_w / total * 100.0  # (B, C, *spatial); NaN on null dates
            acc["sum_pct"] += np.nansum(pct, axis=0)
            # A null date gives 0 here and is counted (denominator n), as
            # saliency_percent.sum(spatial) in the per-date layout.
            acc["sum_chan_pct"] += np.nansum(pct, axis=spatial_axes).sum(axis=0)
            acc["n_pct"] += int(valid.sum())

        return acc

    @staticmethod
    def _init_accumulators(g: np.ndarray, percent: bool) -> dict:
        """
        Zero-initialised accumulators for ``_accumulate_reduction``.

        Parameters
        ----------
        g : np.ndarray
            (B, C_x, *spatial_x) first batch, used for the shapes.

        percent : bool
            Also create the percent accumulators.

        Returns
        -------
        dict
            ``sum_J``, ``sum_J2`` (C_x, *spatial_x), ``sum_CI`` (C_x,), ``n``,
            ``percent`` and, when ``percent``, ``sum_pct``, ``sum_chan_pct`` and
            ``n_pct`` (number of non-null dates).
        """
        c_spatial = g.shape[1:]
        n_channels = g.shape[1]
        acc = {
            "sum_J": np.zeros(c_spatial, dtype=np.float64),
            "sum_J2": np.zeros(c_spatial, dtype=np.float64),
            "sum_CI": np.zeros(n_channels, dtype=np.float64),
            "n": 0,
            "percent": percent,
        }
        if percent:
            acc["sum_pct"] = np.zeros(c_spatial, dtype=np.float64)
            acc["sum_chan_pct"] = np.zeros(n_channels, dtype=np.float64)
            acc["n_pct"] = 0
        return acc
