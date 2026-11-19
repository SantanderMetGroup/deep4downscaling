# SPDX-License-Identifier: MIT

"""
PyTorch dataset for residual diffusion models (ResDiff / CorrDiff style).

``ResDiffPyDataset`` extends ``PyDataset``: a frozen deterministic regressor is
run once over every target date, and the residuals ``y - regressor(x)`` and the
regressor predictions (both in normalized space) are cached in a d4p Zarr v2
store. Samples are then served as ``(residual, c_low, c_high)`` tuples for the
training of the diffusion model.

Author: Jorge Baño-Medina
"""

import logging
import os
import time

import numcodecs
import numpy as np
import torch
import torch.nn.functional as F
import zarr
from torch import from_numpy

from deep4production.core.pydatasets.pydataset import PyDataset
from deep4production.deep.models.diffusion.patching import (
    build_grid_patcher,
    run_regressor_patched,
)
from deep4production.deep.models.unet.padding import build_padder
from deep4production.deep.utils import load_model
from deep4production.utils.distributed import barrier, is_main_process

logger = logging.getLogger(__name__)


class ResDiffPyDataset(PyDataset):
    """
    Dataset of regression residuals for residual diffusion models.

    The parent ``PyDataset`` loads predictors, predictands and forcings and
    builds the CPU-side normalizers, which are needed here because the
    regressor takes normalized inputs and predicts in normalized space, and the
    residual is computed against the normalized predictand. The residuals store
    is written once (by rank 0 under DDP) and reused if it is already complete.

    Parameters
    ----------
    predictors : dict
        Predictor block of the recipe (see ``PyDataset``).

    predictands : dict
        Predictand block of the recipe (see ``PyDataset``).

    temporal_period : list
        Years (or dates) of the requested period.

    dataset : str, optional
        ``"training"`` or ``"validation"``; names the residuals store. By
        default ``"training"``.

    path_regressor : str, optional
        Path of the pre-trained deterministic regressor checkpoint. Required.

    residuals : dict, optional
        Residuals configuration; ``path`` (ending in ``.zarr``) is the base
        path of the residuals store. Required.

    forcings : dict, optional
        Forcing block of the recipe. By default None (no forcings).

    load_in_memory : bool, optional
        Whether to load all data, residuals included, into memory. By default
        True.

    add_pred_mean : bool, optional
        Whether to return the regressor prediction as high-resolution context
        ``c_high``. By default True.

    add_context_lowres : bool, optional
        Whether to return the predictors as low-resolution context ``c_low``.
        By default True.

    standardize_residuals : bool, optional
        Whether to standardize each residual channel with its mean and std
        before serving it. By default False.

    normalizer_info_x : dict, optional
        Recipe ``normalizer`` block of the predictors. By default None.

    normalizer_info_y : dict, optional
        Recipe ``normalizer`` block of the predictands. By default None.

    normalizer_info_f : dict, optional
        Recipe ``normalizer`` block of the forcings. By default None.

    cache_mb : int, optional
        Size in megabytes of the LRU cache of each store. By default None.

    regressor_batch_size : int, optional
        Number of dates per regressor forward pass while computing the
        residuals. By default 32.

    normalize_on_cpu : bool, optional
        Set by the trainer for multi-source runs: ``c_low`` is then normalized
        here with the predictor statistics of this source. By default False.

    source_name : str, optional
        Multi-source runs only: suffix of the residuals store, so each source
        gets its own cache (``<path>_<source>_<dataset>.zarr``). By default None.

    Notes
    -----
    The residuals store is ``<path>[_<source_name>]_<dataset>.zarr``, with
    ``<path>`` the residuals path without its ``.zarr`` suffix. When the
    regressor was trained patched (CorrDiff) or with reflection padding, the
    same tiling or padding is used here, so that the cached residuals match
    inference.
    """

    def __init__(
        self,
        predictors: dict,
        predictands: dict,
        temporal_period: list,
        dataset: str = "training",
        path_regressor: str | None = None,
        residuals: dict | None = None,
        forcings: dict | None = None,
        load_in_memory: bool = True,
        add_pred_mean: bool = True,
        add_context_lowres: bool = True,
        standardize_residuals: bool = False,
        normalizer_info_x: dict | None = None,
        normalizer_info_y: dict | None = None,
        normalizer_info_f: dict | None = None,
        cache_mb: int | None = None,
        regressor_batch_size: int = 32,
        normalize_on_cpu: bool = False,
        source_name: str | None = None,
    ) -> None:
        super().__init__(
            predictors=predictors,
            predictands=predictands,
            forcings=forcings if forcings else {},
            temporal_period=temporal_period,
            load_in_memory=load_in_memory,
            cache_mb=cache_mb,
            normalizer_info_x=normalizer_info_x,
            normalizer_info_y=normalizer_info_y,
            normalizer_info_f=normalizer_info_f,
            normalize_on_cpu=normalize_on_cpu,
        )

        self.load_in_memory = load_in_memory
        self.add_pred_mean = add_pred_mean
        self.add_context_lowres = add_context_lowres
        self.standardize_residuals = standardize_residuals

        self._load_regressor(path_regressor)

        path_residuals_zarr = self._get_residuals_zarr_path(
            residuals, source_name, dataset
        )
        variables_residuals = [f"{v}_residual" for v in self.vars_y] + [
            f"{v}_normalized" for v in self.vars_y
        ]
        self._ensure_residuals_zarr(
            path_residuals_zarr, variables_residuals, regressor_batch_size
        )
        self._release_regressor()

        # The residuals store is written in target_dates order.
        self.sample_map_r = {
            date: [0, idx] for idx, date in enumerate(self.target_dates)
        }
        self._load_residuals(path_residuals_zarr, load_in_memory)

    def set_residual_norm(self, mean: np.ndarray, std: np.ndarray) -> None:
        """
        Set the per-channel mean and std used to standardize the served residual.

        Channels with std below 1e-8 get std 1. Sets ``residual_mean`` and
        ``residual_std`` and, with ``standardize_residuals``, their broadcastable
        tensors.

        Parameters
        ----------
        mean : np.ndarray
            Per-channel residual mean, length C_y.

        std : np.ndarray
            Per-channel residual std, length C_y.
        """
        n_y = len(self.vars_y)
        res_mean = np.asarray(mean, dtype=np.float32).reshape(n_y)
        res_std = np.asarray(std, dtype=np.float32).reshape(n_y)
        res_std = np.where(res_std < 1e-8, 1.0, res_std).astype(np.float32)
        self.residual_mean = res_mean
        self.residual_std = res_std
        if self.standardize_residuals:
            # (C, 1, 1) for 2D fields, (C, 1) for flattened grids.
            bshape = (n_y, 1, 1) if self.transform_to_2D_y else (n_y, 1)
            self._res_mean_t = from_numpy(res_mean.reshape(bshape))
            self._res_std_t = from_numpy(res_std.reshape(bshape))

    def get_residual_norm(self) -> dict:
        """
        Return the residual standardization statistics, for the trainer to save
        in the run metadata so that the downscaler can invert it.

        Returns
        -------
        dict
            ``standardize`` (bool), ``mean`` and ``std`` (lists of length C_y,
            residual channels only).
        """
        return {
            "standardize": bool(self.standardize_residuals),
            "mean": [float(m) for m in self.residual_mean],
            "std": [float(s) for s in self.residual_std],
        }

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """
        Return the (residual, c_low, c_high) sample of a target date.

        Parameters
        ----------
        idx : int
            Sample index.

        Returns
        -------
        torch.Tensor
            Regression residual, (C_y, H_y, W_y) or (C_y, G_y); standardized
            when ``standardize_residuals`` is set.

        torch.Tensor or None
            Low-resolution predictor context, (C_x, H_x, W_x) or (C_x, G_x), or
            None if ``add_context_lowres`` is False.

        torch.Tensor or None
            Regressor prediction, (C_y, H_y, W_y) or (C_y, G_y), or None if
            ``add_pred_mean`` is False.
        """
        target_date = self.target_dates[idx]
        num_vars = len(self.vars_y)

        i, j = self.sample_map_r[target_date]
        r_raw = from_numpy(self.data["r"][i][j].astype(np.float32))  # (2*C, G)

        residual = r_raw[:num_vars]
        if self.transform_to_2D_y:
            residual = residual.reshape(num_vars, self.H_y, self.W_y)

        # Unit variance for EDM sigma_data=1. Only the diffused residual is
        # standardized (inverted in downscaler_resdiff); c_high stays in the
        # normalized target space.
        if self.standardize_residuals:
            residual = (residual - self._res_mean_t) / self._res_std_t

        c_high = None
        if self.add_pred_mean:
            c_high = r_raw[num_vars:]
            if self.transform_to_2D_y:
                c_high = c_high.reshape(num_vars, self.H_y, self.W_y)

        # Normalized here for multi-source runs, otherwise by the trainer on GPU.
        c_low = None
        if self.add_context_lowres:
            c_low = self.preprocess(
                target_date,
                self.data["x"],
                self.idx_vars_x,
                self.sample_map_x,
                ops=self._ops_x,
                transform_to_2D=self.transform_to_2D_x,
                H=self.H_x,
                W=self.W_x,
            )
            if self.normalize_on_cpu and self._norm_x_cpu is not None:
                c_low = self._norm_x_cpu(c_low, channel_dim=0)

        return residual, c_low, c_high

    def _load_regressor(self, path_regressor: str) -> None:
        """
        Load the regressor and its patching and padding geometry.

        Sets ``regressor_model`` (moved to the current GPU when available),
        ``reg_patcher``, ``reg_K`` and ``reg_padder``.

        Parameters
        ----------
        path_regressor : str
            Path of the regressor checkpoint.
        """
        logger.info("Loading regressor model from %s", path_regressor)
        self.regressor_model, reg_meta = load_model(
            path=path_regressor, return_metadata=True
        )
        # load_model builds on CPU; run the cache forward on this rank's GPU.
        if torch.cuda.is_available():
            self.regressor_model.to(torch.device("cuda", torch.cuda.current_device()))

        # Replicate the tiled forward of a regressor trained CorrDiff-patched,
        # so the cached residuals match inference.
        self.reg_patcher = None
        self.reg_K = 0
        rcfg = reg_meta.get("patching")
        if rcfg and rcfg.get("enabled", False):
            self.reg_patcher, self.reg_K = build_grid_patcher(
                rcfg, (self.H_y, self.W_y)
            )
            logger.info(
                "Regressor is patched: tiling residual computation into %d patches.",
                self.reg_patcher.patch_num,
            )

        # Likewise for the reflection padding of the regressor.
        self.reg_padder = build_padder(reg_meta.get("padding"), (self.H_y, self.W_y))
        if self.reg_padder is not None:
            logger.info(
                "Regressor is padded: computing residuals on a %dx%d grid.",
                self.reg_padder.padded_H,
                self.reg_padder.padded_W,
            )

    @staticmethod
    def _get_residuals_zarr_path(
        residuals: dict, source_name: str | None, dataset: str
    ) -> str:
        """
        Build the path of the residuals store.

        Parameters
        ----------
        residuals : dict
            Residuals configuration; ``path`` ends in ``.zarr``.

        source_name : str or None
            Source name of multi-source runs.

        dataset : str
            ``"training"`` or ``"validation"``.

        Returns
        -------
        str
            ``<path without .zarr>[_<source_name>]_<dataset>.zarr``.
        """
        base = residuals["path"][:-5]
        if source_name:
            base = f"{base}_{source_name}"
        return f"{base}_{dataset}.zarr"

    def _ensure_residuals_zarr(
        self, path: str, variables_residuals: list[str], batch_size: int
    ) -> None:
        """
        Make sure a complete residuals store exists at ``path``.

        Under DDP only rank 0 writes the store (when missing or incomplete);
        the other ranks poll until it is complete. All ranks then meet at a
        barrier.

        Parameters
        ----------
        path : str
            Path of the residuals store.

        variables_residuals : list of str
            Channel names of the store.

        batch_size : int
            Number of dates per regressor forward pass.
        """
        if is_main_process():
            if not self._residuals_zarr_valid(path):
                if os.path.exists(path):
                    logger.warning(
                        "Residuals zarr at %s is invalid or incomplete (stale from a "
                        "previous failed run). Recomputing.",
                        path,
                    )
                self._write_residuals_zarr(
                    path,
                    variables_residuals,
                    batch_size=batch_size,
                )
            else:
                logger.info(
                    "Residuals zarr already available at %s, skipping computation.",
                    path,
                )
        else:
            # Poll instead of barrier(): the write outlasts NCCL's collective timeout.
            while not self._residuals_zarr_valid(path):
                time.sleep(30)
        barrier()

    def _release_regressor(self) -> None:
        """
        Drop the regressor once the residuals store exists.

        This frees GPU memory (one copy per source and split otherwise) and
        keeps the model out of the DataLoader workers.
        """
        self.regressor_model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _load_residuals(self, path: str, load_in_memory: bool) -> None:
        """
        Open the residuals store and set the residual standardization.

        Sets ``data["r"]``, ``residual_mean_raw``, ``residual_std_raw``,
        ``residual_count`` and, through ``set_residual_norm``, ``residual_mean``
        and ``residual_std``.

        Parameters
        ----------
        path : str
            Path of the residuals store.

        load_in_memory : bool
            Whether to load the residuals into memory.

        Notes
        -----
        The statistics set here are those of this store. The trainer overrides
        them with those of the training split (pooled over sources, if any)
        through ``set_residual_norm``, so every split and source is
        standardized with the statistics the downscaler will invert.
        """
        r_zarr = [zarr.open(path, mode="r")]
        if load_in_memory:
            logger.info("Loading residuals into memory.")
            self.data["r"] = [np.array(r["data"]) for r in r_zarr]
        else:
            self.data["r"] = [r["data"] for r in r_zarr]

        # The store statistics cover 2C channels; the first C are the residuals.
        n_y = len(self.vars_y)
        self.residual_mean_raw = np.asarray(r_zarr[0]["mean"], dtype=np.float64)[:n_y]
        self.residual_std_raw = np.asarray(r_zarr[0]["std"], dtype=np.float64)[:n_y]
        self.residual_count = len(self.target_dates) * self.G_y
        self.set_residual_norm(self.residual_mean_raw, self.residual_std_raw)

    @staticmethod
    def _residuals_zarr_valid(path: str) -> bool:
        """
        Check whether ``path`` holds a complete residuals store.

        Parameters
        ----------
        path : str
            Path of the residuals store.

        Returns
        -------
        bool
            True if the store is a Zarr group with ``data`` and ``mean`` arrays
            (``mean`` is written after all the data by ``_write_residuals_zarr``).
        """
        if not os.path.exists(path):
            return False
        try:
            store = zarr.open(path, mode="r")
            return (
                isinstance(store, zarr.hierarchy.Group)
                and "data" in store
                and "mean" in store
            )
        except Exception:
            return False

    def _write_residuals_zarr(
        self, path: str, variables_residuals: list, batch_size: int = 32
    ) -> None:
        """
        Run the regressor over all target dates in batches and write the
        residuals and normalized predictions to a d4p Zarr v2 store.

        Parameters
        ----------
        path : str
            Path of the residuals store. An existing store is overwritten.

        variables_residuals : list
            Channel names: ``<var>_residual`` for each predictand, then
            ``<var>_normalized``.

        batch_size : int, optional
            Number of dates per regressor forward pass. By default 32.

        Notes
        -----
        The ``data`` array has shape (T, 2 C_y, G_y): the residuals
        ``norm_y(y) - regressor(x)`` followed by the regressor predictions. The
        per-channel population statistics are accumulated during the write.
        """
        blk = numcodecs.Blosc(cname="zstd", clevel=5)
        device = next(self.regressor_model.parameters()).device
        num_y = len(self.vars_y)
        T = len(self.target_dates)
        G = self.G_y  # H_y * W_y for regular grids

        logger.info(
            "Writing residuals zarr at %s (%d dates, batch_size=%d).",
            path,
            T,
            batch_size,
        )

        zarr_group = zarr.open_group(path, mode="w")
        data_arr = zarr_group.create_dataset(
            "data",
            shape=(T, 2 * num_y, G),
            chunks=(1, 2 * num_y, G),
            dtype="float32",
            compressor=blk,
            fill_value=np.nan,
        )
        self._write_residuals_coordinates(zarr_group, blk)
        self._write_residuals_attributes(zarr_group, variables_residuals)

        n_ch = 2 * num_y
        sum1 = np.zeros(n_ch, dtype=np.float64)
        sum2 = np.zeros(n_ch, dtype=np.float64)
        min_vals = np.full(n_ch, np.inf, dtype=np.float64)
        max_vals = np.full(n_ch, -np.inf, dtype=np.float64)

        # Zero inputs for the noisy-input slot and the time embedding of the
        # deterministic regressor.
        x_in_shape = (
            self.reg_padder.padded_shape(batch_size, num_y)
            if self.reg_padder is not None
            else (batch_size, num_y, self.H_y, self.W_y)
        )
        x_in_buf = torch.zeros(x_in_shape, device=device)
        t_buf = torch.zeros(batch_size, device=device)

        self.regressor_model.eval()
        for start in range(0, T, batch_size):
            batch_dates = self.target_dates[start : start + batch_size]
            B = len(batch_dates)

            x_batch, y_batch, f_batch = self._prepare_regressor_batch(
                batch_dates, device
            )
            reg_out = self._forward_pass_regressor(
                x_batch, f_batch, x_in_buf[:B], t_buf[:B], num_y
            )

            # (B, C_y, H_y, W_y) -> (B, C_y, G)
            residuals_np = (y_batch - reg_out).numpy().reshape(B, num_y, G)
            preds_np = reg_out.numpy().reshape(B, num_y, G)

            batch_chunk = np.concatenate([residuals_np, preds_np], axis=1)  # (B, 2C, G)
            data_arr[start : start + B] = batch_chunk
            sum1 += batch_chunk.sum(axis=(0, 2))
            sum2 += (batch_chunk**2).sum(axis=(0, 2))
            min_vals = np.minimum(min_vals, batch_chunk.min(axis=(0, 2)))
            max_vals = np.maximum(max_vals, batch_chunk.max(axis=(0, 2)))

            logger.info("Residuals: %d / %d dates.", min(start + batch_size, T), T)

        self._write_residuals_statistics(
            zarr_group, blk, sum1, sum2, min_vals, max_vals, T * G
        )
        logger.info("Saved residuals store at %s", path)

    def _write_residuals_coordinates(
        self, zarr_group: zarr.Group, compressor: numcodecs.Blosc
    ) -> None:
        """
        Write the ``dates``, ``latitudes`` and ``longitudes`` arrays of the
        residuals store, taking the coordinates from the predictand store.

        Parameters
        ----------
        zarr_group : zarr.Group
            Residuals store being written, modified in place.

        compressor : numcodecs.Blosc
            Compressor of the arrays.
        """
        T = len(self.target_dates)
        lats = self.y[0]["latitudes"][:].astype(np.float32)
        lons = self.y[0]["longitudes"][:].astype(np.float32)
        dates_dt = np.array(self.target_dates, dtype="datetime64[ns]").astype(
            "datetime64[s]"
        )
        zarr_group.create_dataset(
            "dates",
            data=dates_dt,
            chunks=(T,),
            dtype="datetime64[s]",
            compressor=compressor,
        )
        zarr_group.create_dataset(
            "latitudes",
            data=lats,
            chunks=(len(lats),),
            dtype="float32",
            compressor=compressor,
        )
        zarr_group.create_dataset(
            "longitudes",
            data=lons,
            chunks=(len(lons),),
            dtype="float32",
            compressor=compressor,
        )

    def _write_residuals_attributes(
        self, zarr_group: zarr.Group, variables_residuals: list
    ) -> None:
        """
        Write the d4p v2 group attributes of the residuals store.

        Parameters
        ----------
        zarr_group : zarr.Group
            Residuals store being written, modified in place.

        variables_residuals : list
            Channel names of the store.
        """
        T = len(self.target_dates)
        num_y = len(self.vars_y)
        G = self.G_y
        freq = self.x[0].attrs.get("frequency")
        zarr_group.attrs["format_version"] = 2
        zarr_group.attrs["date_init_yaml"] = str(self.target_dates[0])
        zarr_group.attrs["date_end_yaml"] = str(self.target_dates[-1])
        zarr_group.attrs["num_samples"] = T
        zarr_group.attrs["num_samples_yaml"] = T
        zarr_group.attrs["frequency"] = freq
        zarr_group.attrs["variables"] = {
            v: i for i, v in enumerate(variables_residuals)
        }
        zarr_group.attrs["name_dims"] = ["time", "variable", "gridpoint"]
        zarr_group.attrs["shape"] = [T, 2 * num_y, G]
        zarr_group.attrs["is_regular"] = True
        zarr_group.attrs["H"] = self.H_y
        zarr_group.attrs["W"] = self.W_y
        zarr_group.attrs["units"] = {v: "N/A" for v in variables_residuals}
        zarr_group.attrs["variables_metadata"] = {
            v: {"computed_forcing": False, "constant_in_time": False}
            for v in variables_residuals
        }
        zarr_group.attrs["constant_fields"] = []
        zarr_group.attrs["idx_fixed_nan"] = {v: [] for v in variables_residuals}
        zarr_group.attrs["idx_dynamic_nan"] = {v: [] for v in variables_residuals}

    def _prepare_regressor_batch(
        self, batch_dates: list, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """
        Read and normalize the predictors, predictands and forcings of a batch.

        Parameters
        ----------
        batch_dates : list
            Target dates of the batch.

        device : torch.device
            Device of the regressor.

        Returns
        -------
        torch.Tensor
            Normalized predictors on ``device``, (B, C_x, H_x, W_x).

        torch.Tensor
            Normalized predictands on the CPU, (B, C_y, H_y, W_y).

        torch.Tensor or None
            Normalized forcings on ``device``, (B, C_f, H_y, W_y), or None when
            there is no forcing normalizer.

        Notes
        -----
        The forcings (e.g. orography) are read from the predictand store, as in
        ``pydataset.__getitem__``, and fed to the regressor as ``cond_high``.
        """
        x_list, y_list, f_list = [], [], []
        for date in batch_dates:
            x = self.preprocess(
                date,
                self.data["x"],
                self.idx_vars_x,
                self.sample_map_x,
                ops=self._ops_x,
                transform_to_2D=self.transform_to_2D_x,
                H=self.H_x,
                W=self.W_x,
            ).unsqueeze(0)
            if self._norm_x_cpu is not None:
                x = self._norm_x_cpu(x)
            x_list.append(x)

            y = self.preprocess(
                date,
                self.data["y"],
                self.idx_vars_y,
                self.sample_map_y,
                ops=self._ops_y,
                transform_to_2D=self.transform_to_2D_y,
                H=self.H_y,
                W=self.W_y,
            ).unsqueeze(0)
            if self._norm_y_cpu is not None:
                y = self._norm_y_cpu(y)
            y_list.append(y)

            if self._norm_f_cpu is not None:
                f = self.preprocess(
                    date,
                    self.data["y"],
                    self.idx_vars_f,
                    self.sample_map_y,
                    ops=self._ops_f,
                    transform_to_2D=self.transform_to_2D_y,
                    H=self.H_y,
                    W=self.W_y,
                ).unsqueeze(0)
                f = self._norm_f_cpu(f)
                f_list.append(f)

        x_batch = torch.cat(x_list, dim=0).to(device)
        y_batch = torch.cat(y_list, dim=0)
        f_batch = torch.cat(f_list, dim=0).to(device) if f_list else None
        return x_batch, y_batch, f_batch

    def _forward_pass_regressor(
        self,
        x_batch: torch.Tensor,
        f_batch: torch.Tensor | None,
        x_in: torch.Tensor,
        t: torch.Tensor,
        num_y: int,
    ) -> torch.Tensor:
        """
        Run the regressor on a batch, replicating its patching or padding.

        Parameters
        ----------
        x_batch : torch.Tensor
            Normalized predictors (``cond_low``), (B, C_x, H_x, W_x).

        f_batch : torch.Tensor or None
            Normalized forcings (``cond_high``), (B, C_f, H_y, W_y), or None.

        x_in : torch.Tensor
            Zeros for the noisy-input slot, (B, C_y, H, W) (padded size when
            the regressor is padded). Unused for patched regressors.

        t : torch.Tensor
            Zeros for the time embedding, (B,). Unused for patched regressors.

        num_y : int
            Number of predictand channels C_y.

        Returns
        -------
        torch.Tensor
            Regressor prediction on the CPU, (B, C_y, H_y, W_y).
        """
        with torch.no_grad():
            if self.reg_patcher is not None:
                # Upsample cond_low to the predictand grid, then apply, forward, fuse.
                x_hr = F.interpolate(
                    x_batch,
                    size=(self.H_y, self.W_y),
                    mode="bilinear",
                    align_corners=False,
                )
                return run_regressor_patched(
                    self.regressor_model,
                    x_hr,
                    f_batch,
                    self.reg_patcher,
                    self.reg_K,
                    num_y,
                ).cpu()
            if self.reg_padder is not None:
                # Padded forward, cropped back to the predictand grid.
                return self.reg_padder.crop(
                    self.regressor_model(
                        x=x_in,
                        t=t,
                        cond_low=self.reg_padder.apply_cond_low(x_batch),
                        cond_high=self.reg_padder.apply(f_batch),
                    )
                ).cpu()
            return self.regressor_model(
                x=x_in,
                t=t,
                cond_low=x_batch,
                cond_high=f_batch,
            ).cpu()

    def _write_residuals_statistics(
        self,
        zarr_group: zarr.Group,
        compressor: numcodecs.Blosc,
        sum1: np.ndarray,
        sum2: np.ndarray,
        min_vals: np.ndarray,
        max_vals: np.ndarray,
        N: int,
    ) -> None:
        """
        Write the per-channel ``mean``, ``std``, ``min`` and ``max`` arrays of
        the residuals store from the accumulated sums.

        Parameters
        ----------
        zarr_group : zarr.Group
            Residuals store being written, modified in place.

        compressor : numcodecs.Blosc
            Compressor of the arrays.

        sum1 : np.ndarray
            Per-channel sum of the values, float64 of shape (2 C_y,).

        sum2 : np.ndarray
            Per-channel sum of the squared values, float64 of shape (2 C_y,).

        min_vals : np.ndarray
            Per-channel minimum, float64 of shape (2 C_y,).

        max_vals : np.ndarray
            Per-channel maximum, float64 of shape (2 C_y,).

        N : int
            Number of values per channel (T * G).

        Notes
        -----
        The std is the population std (no Bessel correction). These arrays are
        written after all the data, so ``_residuals_zarr_valid`` uses the
        presence of ``mean`` as completion marker.
        """
        n_ch = len(sum1)
        mean_arr = (sum1 / N).astype(np.float32)
        std_arr = np.sqrt(np.maximum(sum2 / N - (sum1 / N) ** 2, 0)).astype(np.float32)
        min_arr = min_vals.astype(np.float32)
        max_arr = max_vals.astype(np.float32)
        for name, values in (
            ("mean", mean_arr),
            ("std", std_arr),
            ("min", min_arr),
            ("max", max_arr),
        ):
            zarr_group.create_dataset(
                name,
                data=values,
                chunks=(n_ch,),
                dtype="float32",
                compressor=compressor,
            )


def pool_residual_norm(
    datasets: list[ResDiffPyDataset],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Pool the per-channel residual mean and std of several residual datasets.

    Every store's (mean, std) is weighted by its sample count (dates x
    gridpoints), so the result equals the population statistics of all the
    residuals concatenated. Used for multi-source runs, where one diffusion
    model (and one inverse transform at inference) serves every source.

    Parameters
    ----------
    datasets : list of ResDiffPyDataset
        Residual datasets to pool.

    Returns
    -------
    np.ndarray
        Pooled mean, float64 of length C_y.

    np.ndarray
        Pooled std, float64 of length C_y.
    """
    counts = np.array([d.residual_count for d in datasets], dtype=np.float64)
    means = np.stack([d.residual_mean_raw for d in datasets])  # (S, C)
    stds = np.stack([d.residual_std_raw for d in datasets])
    w = (counts / counts.sum())[:, None]
    mean = (w * means).sum(axis=0)
    second = (w * (stds**2 + means**2)).sum(axis=0)
    std = np.sqrt(np.maximum(second - mean**2, 0.0))
    return mean, std
