# SPDX-License-Identifier: MIT

"""
PyTorch dataset over d4d Zarr stores, used for training.

``PyDataset`` reads predictors (x), predictands (y) and, optionally, forcings (f)
from d4d Zarr stores (or anemoi stores through the d4d adapter), aligns them
in time (with optional lagged predictors), applies the per-channel operators and
returns one (x, y, f) sample per target date. Normalization is normally applied
by the trainer on the GPU; it is applied here only for multi-source runs.

Authors: Jorge Baño-Medina, Jesús Casado
"""

import logging
from typing import Any, Callable

import numpy as np
import torch
import xarray as xr
from torch import from_numpy
from torch.utils.data import Dataset

from deep4downscaling.deep.preprocessing.normalizer import InputNormalizer
from deep4downscaling.utils.preprocess import build_operator_pipeline, read_sample
from deep4downscaling.utils.temporal import (
    get_dates_from_yaml,
    get_pairs,
    get_sample_map,
    load_dates,
)
from deep4downscaling.utils.trans import from_pred_to_xarray
from deep4downscaling.utils.zarr import (
    open_zarr_store,
    read_operator_statistics,
    read_statistics,
)

logger = logging.getLogger(__name__)


class PyDataset(Dataset):
    """
    PyTorch dataset of (predictor, predictand, forcing) samples read from d4d
    Zarr stores.

    Parameters
    ----------
    predictors : dict
        Predictor (x) block of the recipe. Keys read: ``paths`` (list of Zarr
        paths, concatenated along time), ``variables`` (optional, all if
        missing), ``operator`` (optional, per-variable operator names with a
        ``default``), ``transform_to_2D`` (default False), ``num_lagged``
        (default 0) and ``format`` (``"d4d"``, ``"anemoi"`` or ``"auto"``,
        default ``"auto"``).

    predictands : dict
        Predictand (y) block of the recipe, with the same keys as ``predictors``
        except ``transform_to_2D``: predictands are always flat, (V, GP).

    temporal_period : list
        Years (or dates) of the requested period, passed to
        ``get_dates_from_yaml``.

    load_in_memory : bool, optional
        Whether to load into memory the dates used by the samples (lags
        included). Otherwise the Zarr arrays are read lazily. By default True.

    forcings : dict, optional
        Forcing (f) block of the recipe. Keys read: ``variables``, ``operator``
        and ``format``. Forcings are read from the predictand stores. By
        default None, which means no forcings.

    cache_mb : int, optional
        Size in megabytes of an LRU cache wrapped around each store, forwarded
        to ``open_zarr_store``. Only useful with ``load_in_memory=False``. By
        default None (no cache).

    normalizer_info_x : dict, optional
        Recipe ``normalizer`` block of the predictors, used to build the
        CPU-side normalizer. By default None (no normalizer).

    normalizer_info_y : dict, optional
        Recipe ``normalizer`` block of the predictands. By default None.

    normalizer_info_f : dict, optional
        Recipe ``normalizer`` block of the forcings. By default None.

    normalize_on_cpu : bool, optional
        Whether ``__getitem__`` applies the CPU-side normalizers. Set by the
        trainer for multi-source runs, where each source carries its own
        statistics. By default False (the trainer normalizes on the GPU).

    Notes
    -----
    The CPU-side normalizers are built whenever the ``normalizer_info_*`` dicts
    are given, even if ``normalize_on_cpu`` is False: subclasses such as
    ``pydataset_resdiff.ResDiffPyDataset`` use them for their own purposes.
    """

    def __init__(
        self,
        predictors: dict,
        predictands: dict,
        temporal_period: list,
        load_in_memory: bool = True,
        forcings: dict | None = None,
        cache_mb: int | None = None,
        normalizer_info_x: dict | None = None,
        normalizer_info_y: dict | None = None,
        normalizer_info_f: dict | None = None,
        normalize_on_cpu: bool = False,
    ) -> None:
        if forcings is None:
            forcings = {}

        # Only the predictors can be images. Predictands and forcings are
        # always flat, (V, GP): models return (B, V, GP).
        if predictands.get("transform_to_2D", False):
            raise ValueError(
                "'predictands.transform_to_2D' is no longer supported: remove it "
                "from the recipe. Predictands are always (V, GP) inside the "
                "library, and prediction files are written on the original grid."
            )
        self.transform_to_2D_x = predictors.get("transform_to_2D", False)
        self.num_lagged_x, self.num_lagged_y = (
            predictors.get("num_lagged", 0),
            predictands.get("num_lagged", 0),
        )

        self.cache_mb = cache_mb
        self._load_metadata(predictors, predictands, forcings, cache_mb)
        self._set_temporal_info(temporal_period)
        self._load_data(load_in_memory)
        self._build_operator_pipelines(forcings)

        self.normalize_on_cpu = normalize_on_cpu
        self._build_cpu_normalizers(
            normalizer_info_x, normalizer_info_y, normalizer_info_f
        )

    def get_data_info(
        self,
        path_data: list[str],
        variables: list[str] | None,
        operator_info: dict | None,
        fmt: str = "auto",
        cache_mb: int | None = None,
    ) -> tuple[list, list[str], list[int], dict | None, int | None, int | None, int]:
        """
        Open the Zarr stores of a block and read its variables, operators and
        grid sizes.

        Parameters
        ----------
        path_data : list of str
            Paths of the Zarr stores.

        variables : list of str or None
            Variables to select. None selects every variable of the first store.

        operator_info : dict or None
            Recipe ``operator`` block: per-variable operator names and an
            optional ``default``. None means no operators.

        fmt : str, optional
            Store format, ``"d4d"``, ``"anemoi"`` or ``"auto"`` (see
            ``utils.zarr.open_zarr_store``). By default ``"auto"``.

        cache_mb : int, optional
            Size in megabytes of an LRU cache wrapped around each store. By
            default None (no cache).

        Returns
        -------
        list
            Opened stores.

        list of str
            Selected variable names.

        list of int
            Channel indices of the selected variables in the first store.
            Variables missing from the store are left out.

        dict or None
            Operator configuration, ``{"module": ..., "operator_func_per_variable":
            {var: name or None}}``, or None without operators.

        int or None
            Height ``H`` of the grid (None for irregular grids).

        int or None
            Width ``W`` of the grid (None for irregular grids).

        int
            Number of gridpoints ``G``.

        Notes
        -----
        Variable indices are taken from the first store, so every store of the
        block must share the same variable order.
        """
        files = [open_zarr_store(p, fmt=fmt, cache_mb=cache_mb) for p in path_data]
        logger.warning(
            "Variable subsetting assumes the same variable order across all zarr "
            "files (e.g. self.x[0] and self.x[1])."
        )
        if variables is None:
            vars = [var for var, idx in files[0].attrs["variables"].items()]
            idx_vars = [idx for var, idx in files[0].attrs["variables"].items()]
        else:
            vars = variables
            idx_vars = [
                files[0].attrs["variables"][var]
                for var in vars
                if var in files[0].attrs["variables"]
            ]

        operator = None
        if operator_info is not None:
            operator = {}
            operator_info_default = operator_info.get("default", None)
            operator["module"] = "deep4downscaling.utils.operators"
            operator["operator_func_per_variable"] = {
                var: (
                    operator_info[var]
                    if var in operator_info
                    else operator_info_default
                )
                for var in vars
            }
            logger.debug(
                "Operator for variables %s: %s",
                vars,
                operator["operator_func_per_variable"],
            )

        H, W = files[0].attrs.get("H", None), files[0].attrs.get("W", None)
        G = files[0].attrs.get("shape")[2]
        return files, vars, idx_vars, operator, H, W, G

    def get_forcings_info(
        self,
    ) -> tuple[list[str] | None, list[int] | None, None, dict | None]:
        """
        Return the forcing variables, their indices and their operators.

        Returns
        -------
        list of str or None
            Forcing variable names.

        list of int or None
            Channel indices of the forcings in the predictand stores.

        None
            Kept for backwards compatibility with callers expecting a 4-tuple;
            normalizer information is owned by the trainer.

        dict or None
            Operator configuration of the forcings.
        """
        return self.vars_f, self.idx_vars_f, None, self.operator_f

    def get_coords(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Return the coordinates of the predictand gridpoints.

        Returns
        -------
        np.ndarray
            Latitudes, float64 of shape (G_y,).

        np.ndarray
            Longitudes, float64 of shape (G_y,).

        Notes
        -----
        The values are kept in double precision, as the store holds them:
        prediction files rebuild their grid from these coordinates, and
        rounded coordinates would not align with the source data.
        """
        lats = np.array(self.y[0]["latitudes"][:], dtype=np.float64)
        lons = np.array(self.y[0]["longitudes"][:], dtype=np.float64)
        return lats, lons

    def get_fixed_nan(self) -> np.ndarray:
        """
        Return the predictand gridpoints that never have data.

        Returns
        -------
        np.ndarray
            Boolean array of shape (C_y, G_y): True where a predictand variable
            is NaN at every time step of every predictand store
            (``idx_fixed_nan`` of the stores).
        """
        fixed_nan = np.ones((len(self.vars_y), self.G_y), dtype=bool)
        for store in self.y:
            idx_fixed_nan = store.attrs.get("idx_fixed_nan", {})
            for c, var in enumerate(self.vars_y):
                in_store = np.zeros(self.G_y, dtype=bool)
                in_store[np.asarray(idx_fixed_nan.get(var, []), dtype=np.int64)] = True
                fixed_nan[c] &= in_store
        return fixed_nan

    def get_spatial_dims(self) -> tuple[int | None, int | None, int | None, int | None]:
        """
        Return the grid sizes of predictors and predictands.

        Returns
        -------
        tuple
            ``(H_x, W_x, H_y, W_y)``; None for irregular grids.
        """
        return self.H_x, self.W_x, self.H_y, self.W_y

    def get_vars(self) -> tuple[list[str], list[str]]:
        """
        Return the variable names of predictors and predictands.

        Returns
        -------
        tuple
            ``(vars_x, vars_y)``.
        """
        return self.vars_x, self.vars_y

    def get_num_gridpoints(self) -> tuple[int, int]:
        """
        Return the number of gridpoints of predictors and predictands.

        Returns
        -------
        tuple
            ``(G_x, G_y)``.
        """
        return self.G_x, self.G_y

    def get_transform2D(self) -> bool:
        """
        Return whether the predictors are reshaped to 2D.

        Returns
        -------
        bool
            ``transform_to_2D_x``. Predictands are never reshaped.
        """
        return self.transform_to_2D_x

    def get_lagged_info(self) -> tuple[int, int]:
        """
        Return the number of lagged time steps of predictors and predictands.

        Returns
        -------
        tuple
            ``(num_lagged_x, num_lagged_y)``.
        """
        return self.num_lagged_x, self.num_lagged_y

    def get_operator_info(self, predictands: bool = False) -> dict | None:
        """
        Return the operator configuration of predictors or predictands.

        Parameters
        ----------
        predictands : bool, optional
            Whether to return the predictand configuration instead of the
            predictor one. By default False.

        Returns
        -------
        dict or None
            Operator configuration, or None without operators.
        """
        if predictands:
            return self.operator_y
        else:
            return self.operator_x

    def get_target_samples(self) -> xr.Dataset:
        """
        Return the predictand of every sample as an xarray dataset.

        The values are read without operators or normalization.

        Returns
        -------
        xr.Dataset
            Predictands of all target dates, concatenated along ``time``.
        """
        target_samples = []
        for idx in range(len(self)):
            target_date = self.target_dates[idx]

            y = (
                self.preprocess(
                    target_date,
                    self.data["y"],
                    self.idx_vars_y,
                    self.sample_map_y,
                    ops=None,
                    transform_to_2D=None,
                    H=None,
                    W=None,
                )
                .unsqueeze(0)
                .cpu()
                .numpy()
            )  # (1, C, G)
            lats, lons = self.get_coords()
            ds = from_pred_to_xarray(
                data_pred=y,
                time_pred=np.datetime64(target_date),
                vars=self.vars_y,
                lats=lats,
                lons=lons,
            )
            target_samples.append(ds)
        target_samples = xr.concat(target_samples, dim="time")
        return target_samples

    def preprocess(
        self,
        date: Any,
        data: list,
        idx_vars: list[int],
        sample_map: dict,
        ops: list[Callable | None] | None = None,
        transform_to_2D: bool | None = False,
        H: int | None = None,
        W: int | None = None,
    ) -> torch.Tensor:
        """
        Read one sample and apply operator, reshape and tensor conversion.

        Parameters
        ----------
        date : Any
            Date key of the sample in ``sample_map``.

        data : list
            Per-store data (Zarr arrays or in-memory arrays).

        idx_vars : list of int
            Channel indices to extract.

        sample_map : dict
            Maps ``date`` to ``(store_idx, time_idx)``.

        ops : list of callable or None, optional
            Per-channel operators built by ``_build_operator_pipeline``; None
            entries are skipped. By default None (no operators).

        transform_to_2D : bool, optional
            Whether to reshape from (C, H*W) to (C, H, W). By default False.

        H : int, optional
            Height of the grid, used when ``transform_to_2D`` is True.

        W : int, optional
            Width of the grid, used when ``transform_to_2D`` is True.

        Returns
        -------
        torch.Tensor
            Sample of shape (C, G) or (C, H, W).

        Notes
        -----
        Normalization is not applied here. Operators are applied per sample on
        the CPU because they are non-linear and per channel; the GPU normalizer
        uses statistics computed after the same operators (see
        ``_resolve_normalizer_info``).
        """
        x = read_sample(
            date,
            data,
            idx_vars,
            sample_map,
            ops=ops,
            transform_to_2D=transform_to_2D,
            H=H,
            W=W,
        )
        return from_numpy(x)

    def __len__(self) -> int:
        """
        Return the number of samples.

        Returns
        -------
        int
            Number of target dates.
        """
        return self.num_samples

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | str]:
        """
        Return the (x, y, f) sample of a target date.

        Parameters
        ----------
        idx : int
            Sample index.

        Returns
        -------
        torch.Tensor
            Predictors, (C_x, ...) or (L, C_x, ...) with lagged predictors.

        torch.Tensor
            Predictands, (C_y, GP).

        torch.Tensor or str
            Forcings, (C_f, GP), or ``"N/A"`` without forcings.

        Notes
        -----
        With ``normalize_on_cpu`` the per-source normalization is applied here,
        before collation, so that sources with different statistics reach the
        model in a common standardized space. Otherwise the samples are
        returned unnormalized and the trainer normalizes each batch on the GPU.
        """
        target_date = self.target_dates[idx]
        dates = self.pairs[target_date]

        x = self._get_predictors(target_date, dates)
        y = self.preprocess(
            target_date,
            self.data["y"],
            self.idx_vars_y,
            self.sample_map_y,
            ops=self._ops_y,
        )
        f = self._get_forcings(target_date)

        if self.normalize_on_cpu:
            x, y, f = self._normalize_sample(x, y, f, lagged=len(dates) > 1)
        return x, y, f

    def _load_metadata(
        self,
        predictors: dict,
        predictands: dict,
        forcings: dict,
        cache_mb: int | None,
    ) -> None:
        """
        Open the stores and read variables, operators and grid sizes of every
        block.

        Sets ``x``, ``vars_x``, ``idx_vars_x``, ``operator_x``, ``H_x``,
        ``W_x``, ``G_x``, the same for ``y``, ``forcings``, ``vars_f``,
        ``idx_vars_f`` and ``operator_f``.

        Parameters
        ----------
        predictors : dict
            Predictor block of the recipe.

        predictands : dict
            Predictand block of the recipe.

        forcings : dict
            Forcing block of the recipe (empty without forcings). Forcings are
            read from the predictand stores.

        cache_mb : int or None
            Size of the LRU cache of each store.
        """
        path_predictors, path_predictands = predictors["paths"], predictands["paths"]
        fmt_x = predictors.get("format", "auto")
        fmt_y = predictands.get("format", "auto")
        fmt_f = forcings.get("format", "auto") if forcings else "auto"

        (
            self.x,
            self.vars_x,
            self.idx_vars_x,
            self.operator_x,
            self.H_x,
            self.W_x,
            self.G_x,
        ) = self.get_data_info(
            path_predictors,
            predictors.get("variables", None),
            predictors.get("operator", None),
            fmt=fmt_x,
            cache_mb=cache_mb,
        )
        (
            self.y,
            self.vars_y,
            self.idx_vars_y,
            self.operator_y,
            self.H_y,
            self.W_y,
            self.G_y,
        ) = self.get_data_info(
            path_predictands,
            predictands.get("variables", None),
            predictands.get("operator", None),
            fmt=fmt_y,
            cache_mb=cache_mb,
        )
        self.forcings = forcings
        if forcings:
            _, self.vars_f, self.idx_vars_f, self.operator_f, _, _, _ = (
                self.get_data_info(
                    path_predictands,
                    forcings.get("variables", None),
                    forcings.get("operator", None),
                    fmt=fmt_f,
                    cache_mb=cache_mb,
                )
            )
        else:
            self.vars_f = None
            self.idx_vars_f = None
            self.operator_f = None

    def _set_temporal_info(self, temporal_period: list) -> None:
        """
        Intersect the dates of predictors and predictands over the requested
        period and build the lagged input window of each target date.

        Sets ``sample_map_x``, ``sample_map_y``, ``pairs``, ``target_dates``
        and ``num_samples``.

        Parameters
        ----------
        temporal_period : list
            Years (or dates) of the requested period.

        Raises
        ------
        ValueError
            If predictors and predictands have no common date in the period.
        """
        freq = self.x[0].attrs.get("frequency")
        dates_yaml = get_dates_from_yaml(temporal_period, freq=freq)
        self.sample_map_x, dates_x, _ = get_sample_map(dates_yaml, self.x)
        self.sample_map_y, dates_y, _ = get_sample_map(dates_yaml, self.y)
        dates = sorted(set(dates_x) & set(dates_y))
        self.pairs = get_pairs(dates=dates, freq=freq, num_lagged_x=self.num_lagged_x)
        self.target_dates = list(self.pairs.keys())
        self.num_samples = len(self.pairs)
        logger.info("Number of samples: %d", self.num_samples)
        if self.num_samples == 0:
            raise ValueError(
                "There are no common dates between the predictor (X) and "
                "predictand (Y) datasets over the requested period "
                f"({temporal_period[0]}-{temporal_period[-1]}). Check the store "
                "paths and that both cover these years."
            )

    def _load_data(self, load_in_memory: bool) -> None:
        """
        Set ``data``, the per-store predictor and predictand data.

        Parameters
        ----------
        load_in_memory : bool
            Whether to load into memory the dates used by the samples (lags
            included, not the whole store), remapping ``sample_map_x`` and
            ``sample_map_y`` to the loaded arrays. Otherwise ``data`` holds the
            lazy Zarr arrays.
        """
        if load_in_memory:
            needed = {d for pair in self.pairs.values() for d in pair}
            x_data, self.sample_map_x = load_dates(self.x, self.sample_map_x, needed)
            y_data, self.sample_map_y = load_dates(self.y, self.sample_map_y, needed)
            self.data = {"x": x_data, "y": y_data}
            logger.info("Data loaded into memory.")
        else:
            self.data = {
                "x": [x["data"] for x in self.x],
                "y": [y["data"] for y in self.y],
            }

    def _build_operator_pipelines(self, forcings: dict) -> None:
        """
        Resolve the operator callables of every block once.

        Sets ``_ops_x``, ``_ops_y`` and ``_ops_f``. Resolving them here avoids
        an ``importlib`` lookup on every ``__getitem__`` call.

        Parameters
        ----------
        forcings : dict
            Forcing block of the recipe (empty without forcings).
        """
        self._ops_x = self._build_operator_pipeline(self.operator_x, self.vars_x)
        self._ops_y = self._build_operator_pipeline(self.operator_y, self.vars_y)
        if forcings:
            self._ops_f = self._build_operator_pipeline(self.operator_f, self.vars_f)
        else:
            self._ops_f = None

    def _build_cpu_normalizers(
        self,
        normalizer_info_x: dict | None,
        normalizer_info_y: dict | None,
        normalizer_info_f: dict | None,
    ) -> None:
        """
        Build the CPU-side normalizers of every block.

        Sets ``_norm_x_cpu``, ``_norm_y_cpu`` and ``_norm_f_cpu`` (None when the
        block has no normalizer, or no forcings). The operator configuration of
        each block is forwarded, as in the trainer, so that channels with an
        operator get their affine from operator-space statistics.

        Parameters
        ----------
        normalizer_info_x : dict or None
            Recipe ``normalizer`` block of the predictors.

        normalizer_info_y : dict or None
            Recipe ``normalizer`` block of the predictands.

        normalizer_info_f : dict or None
            Recipe ``normalizer`` block of the forcings.
        """
        self._norm_x_cpu = self._build_cpu_normalizer(
            normalizer_info_x, self.vars_x, self.operator_x, predictand=False
        )
        self._norm_y_cpu = self._build_cpu_normalizer(
            normalizer_info_y, self.vars_y, self.operator_y, predictand=True
        )
        self._norm_f_cpu = (
            self._build_cpu_normalizer(
                normalizer_info_f,
                self.vars_f,
                self.operator_f,
                predictand=False,
                forcing=True,
            )
            if self.vars_f is not None
            else None
        )

    @classmethod
    def _build_cpu_normalizer(
        cls,
        normalizer_info_recipe: dict | None,
        vars: list[str],
        operator_info: dict | None,
        predictand: bool = False,
        forcing: bool = False,
    ) -> InputNormalizer | None:
        """
        Build a CPU ``InputNormalizer`` from a recipe ``normalizer`` block.

        Parameters
        ----------
        normalizer_info_recipe : dict or None
            Recipe ``normalizer`` block.

        vars : list of str
            Variables of the block, in channel order.

        operator_info : dict or None
            Operator configuration of the same block.

        predictand : bool, optional
            Forwarded to ``_resolve_normalizer_info``. By default False.

        forcing : bool, optional
            Forwarded to ``_resolve_normalizer_info``. By default False.

        Returns
        -------
        InputNormalizer or None
            Normalizer with channel dimension 1, or None when no normalizer is
            configured.
        """
        if normalizer_info_recipe is None:
            return None
        resolved = cls._resolve_normalizer_info(
            normalizer_info_recipe,
            vars,
            predictand=predictand,
            forcing=forcing,
            operator_info=operator_info,
        )
        return InputNormalizer(resolved, vars, channel_dim=1)

    @staticmethod
    def _build_operator_pipeline(
        operator_info: dict | None, vars: list[str]
    ) -> list[Callable | None] | None:
        """
        Resolve the per-channel operator callables.

        Parameters
        ----------
        operator_info : dict or None
            Operator configuration built by ``get_data_info``.

        vars : list of str
            Variables of the block, in channel order.

        Returns
        -------
        list of callable or None, or None
            One entry per channel (None for channels without operator), or None
            when ``operator_info`` is None.

        Notes
        -----
        Delegates to ``deep4downscaling.utils.preprocess.build_operator_pipeline``.
        """
        return build_operator_pipeline(operator_info, vars)

    @staticmethod
    def _resolve_normalizer_info(
        normalizer_info_recipe: dict | None,
        vars: list[str],
        predictand: bool = False,
        forcing: bool = False,
        operator_info: dict | None = None,
    ) -> dict | None:
        """
        Resolve a recipe ``normalizer`` block into the dict expected by
        ``InputNormalizer``.

        Reads the mean, std, min and max of each variable from the statistics
        arrays of the reference store, resolves the normalization method of
        each variable from its own entry or ``default``, and copies
        ``fill_nan`` when the block has it. For a variable with an operator,
        the statistics are computed from the data of the reference store after
        applying the operator (see
        ``deep4downscaling.utils.zarr.read_operator_statistics``).

        Parameters
        ----------
        normalizer_info_recipe : dict or None
            Recipe ``normalizer`` block, with ``path_reference``, an optional
            ``default`` method, optional per-variable methods and an optional
            ``fill_nan`` value.

        vars : list of str
            Variables of the block, in channel order.

        predictand : bool, optional
            Whether the block normalizes the predictands, which refuse
            ``fill_nan``. By default False.

        forcing : bool, optional
            Unused. By default False.

        operator_info : dict, optional
            Operator configuration of the same block (``{"operator_func_per_variable":
            {var: name or None}}``). By default None (no operators).

        Returns
        -------
        dict or None
            ``{"dataset": path_reference, "kwargs": {var: {"mean", "std",
            "min", "max", "stats_transform", "stats_space"}},
            "normalizer_func_per_variable": {var: method}}``, plus
            ``"fill_nan"`` when the block has it, or None when
            ``normalizer_info_recipe`` is None. ``stats_space`` is the operator
            the statistics were computed with (None for raw statistics).
            ``stats_transform`` is always None here; it is kept for checkpoints
            written before the statistics were computed in operator space.

        Raises
        ------
        ValueError
            If a predictand block has ``fill_nan``.

        Notes
        -----
        This helper is also used by the trainer and the downscaler.

        The predictand NaNs mark gridpoints without target data, which the
        losses skip with ``ignore_nans``; filling them would train the model
        on invented targets.
        """
        if normalizer_info_recipe is None:
            return None
        if predictand and "fill_nan" in normalizer_info_recipe:
            raise ValueError(
                "'fill_nan' is not supported for the predictands: their NaNs are "
                "skipped by the loss (ignore_nans). Remove it from the "
                "predictands normalizer block."
            )
        path_reference = normalizer_info_recipe["path_reference"]
        method_default = normalizer_info_recipe.get("default", None)
        operator_func_per_variable = (
            operator_info.get("operator_func_per_variable", {})
            if operator_info is not None
            else {}
        )

        zarr_file = open_zarr_store(path_reference, fmt="auto")
        kwargs_per_var = {}
        for var in vars:
            op_name = operator_func_per_variable.get(var)
            if op_name is None:
                stats = read_statistics(zarr_file, var)
            else:
                stats = read_operator_statistics(
                    path_reference,
                    var,
                    operator_info.get("module", "deep4downscaling.utils.operators"),
                    op_name,
                )
            kwargs_per_var[var] = {
                **stats,
                "stats_transform": None,
                "stats_space": op_name,
            }

        normalizer_func_per_variable = {
            var: normalizer_info_recipe.get(var, method_default) for var in vars
        }

        resolved = {
            "dataset": path_reference,
            "kwargs": kwargs_per_var,
            "normalizer_func_per_variable": normalizer_func_per_variable,
        }
        if "fill_nan" in normalizer_info_recipe:
            resolved["fill_nan"] = normalizer_info_recipe["fill_nan"]
        return resolved

    def _get_predictors(self, target_date: Any, dates: list) -> torch.Tensor:
        """
        Read the predictors of a target date, stacking the lagged dates.

        Parameters
        ----------
        target_date : Any
            Target date of the sample.

        dates : list
            Input window of the sample (``pairs[target_date]``).

        Returns
        -------
        torch.Tensor
            (C_x, ...) for a single date, (L, C_x, ...) for a lagged window.
        """
        if len(dates) > 1:
            x = []
            for date in dates:
                x.append(
                    self.preprocess(
                        date,
                        self.data["x"],
                        self.idx_vars_x,
                        self.sample_map_x,
                        ops=self._ops_x,
                        transform_to_2D=self.transform_to_2D_x,
                        H=self.H_x,
                        W=self.W_x,
                    )
                )
            return torch.stack(x)
        return self.preprocess(
            target_date,
            self.data["x"],
            self.idx_vars_x,
            self.sample_map_x,
            ops=self._ops_x,
            transform_to_2D=self.transform_to_2D_x,
            H=self.H_x,
            W=self.W_x,
        )

    def _get_forcings(self, target_date: Any) -> torch.Tensor | str:
        """
        Read the forcings of a target date from the predictand stores.

        Parameters
        ----------
        target_date : Any
            Target date of the sample.

        Returns
        -------
        torch.Tensor or str
            Forcings, (C_f, GP), or ``"N/A"`` without forcings.
        """
        if not self.forcings:
            return "N/A"
        return self.preprocess(
            target_date,
            self.data["y"],
            self.idx_vars_f,
            self.sample_map_y,
            ops=self._ops_f,
        )

    def _normalize_sample(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        f: torch.Tensor | str,
        lagged: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | str]:
        """
        Apply the CPU-side normalizers to an unbatched sample.

        Parameters
        ----------
        x : torch.Tensor
            Predictors, (C_x, ...) or (L, C_x, ...) when ``lagged``.

        y : torch.Tensor
            Predictands, (C_y, GP).

        f : torch.Tensor or str
            Forcings, or ``"N/A"`` without forcings.

        lagged : bool
            Whether ``x`` holds a lagged window, so its channel axis is 1.

        Returns
        -------
        tuple
            Normalized ``(x, y, f)``; blocks without normalizer are unchanged.
        """
        if self._norm_x_cpu is not None:
            x = self._norm_x_cpu(x, channel_dim=1 if lagged else 0)
        if self._norm_y_cpu is not None:
            y = self._norm_y_cpu(y, channel_dim=0)
        if self.forcings and self._norm_f_cpu is not None:
            f = self._norm_f_cpu(f, channel_dim=0)
        return x, y, f
