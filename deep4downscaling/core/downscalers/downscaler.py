# SPDX-License-Identifier: MIT

"""
Base downscaler: applies a trained model to predictor data and writes the
predictions.

The ``downscaler`` class loads a checkpoint and its metadata, reads the
predictors (and optional forcings) from Zarr stores, preprocesses and
normalizes them, runs the model in batches of dates, maps the output back to
physical space and writes it to NetCDF (or returns it as an
``xarray.Dataset``). Model-specific downscalers subclass it and override the
prediction steps.

Author: Jorge Baño-Medina
"""

import logging
import os
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, nullcontext

import numpy as np
import torch
import xarray as xr
from torch import from_numpy

from deep4downscaling.core.pydatasets.pydataset import PyDataset
from deep4downscaling.deep.preprocessing.normalizer import InputNormalizer
from deep4downscaling.deep.utils import load_model
from deep4downscaling.utils.general import get_func_from_string
from deep4downscaling.utils.paths import models_dir, predictions_dir
from deep4downscaling.utils.preprocess import build_operator_pipeline, read_sample
from deep4downscaling.utils.temporal import (
    chunk_time_label,
    cordex_year_chunks,
    freq_token,
    get_dates_from_yaml,
    get_pairs,
    get_sample_map,
    load_dates,
)
from deep4downscaling.utils.trans import (
    compute_valid_mask,
    from_pred_to_xarray,
    invalid_gridpoints_of_template,
)
from deep4downscaling.utils.zarr import open_zarr_store

logger = logging.getLogger(__name__)


# YAML strings accepted for ``amp_dtype`` and the autocast dtype they select.
_AMP_DTYPES = {
    None: None,
    "": None,
    "none": None,
    "float32": torch.float32,
    "fp32": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "half": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
}


class Downscaler:
    """
    Apply a trained model to input data and generate predictions.

    Loads the model and its metadata from a checkpoint, preprocesses the
    predictors (and forcings), runs the model and saves or returns the
    predictions. This base implementation runs models called as
    ``model(x, f)``, either deterministic or distributional
    (``NLLBerGammaLoss`` / ``NLLGaussianLoss``, sampled once per ensemble
    member); subclasses override :meth:`_predict_batch` or
    :meth:`_predict_block` for other models.

    Parameters
    ----------
    id_dir : str
        Run directory (``output_dir/run_ID``). The checkpoint is read from its
        models folder and the predictions are written to its predictions folder.

    input_data : dict
        Predictor configuration: ``paths`` (list of Zarr stores), ``years``
        (dates to downscale) and, optionally, ``format`` (``"d4d"``,
        ``"anemoi"`` or ``"auto"``, default ``"auto"``), ``zarr_cache_mb`` and
        ``load_in_memory`` (default True: only the needed dates are loaded).

    model_file : str, optional
        Checkpoint filename inside the run's models folder. The checkpoint
        metadata is required by the rest of the constructor, so in practice it
        must be given. By default None.

    saving_info : dict, optional
        Output configuration. Either ``file`` (single NetCDF for the whole run)
        or ``prefix`` + ``split`` (CORDEX-style files, one per variable and
        time chunk). A relative ``file`` or ``prefix`` is resolved under the
        run's predictions folder and an absolute one is used as it is; a
        ``prefix`` may include a folder part. Missing folders are created.
        Optional keys: ``template`` (NetCDF whose dimensions, coordinates and
        NaN mask are used for the output) and ``formatting`` (``name`` and
        ``kwargs`` of a function in ``deep4downscaling.utils.formatting``).
        Without a template, a gridded predictand is written on the grid
        rebuilt from the coordinates of the checkpoint, with NaN at the
        gridpoints that had no target data (see :meth:`_setup_coordinates`).
        If ``saving_info`` is not provided, nothing is configured for writing
        and :meth:`downscale` returns the predictions on a ``point``
        dimension, without NaN. By default None.

    ensemble_size : int, optional
        Number of ensemble members. Deterministic models predict once and the
        field is replicated across members. Models trained with
        ``NLLBerGammaLoss`` or ``NLLGaussianLoss`` predict once and draw one
        independent sample per member from the predicted distribution. Models
        with a random forward pass (``stochastic_forward``, e.g.
        ``NoisyDeepESD``) run one forward pass per member (see
        :meth:`_predict_block`). By default 1.

    forcing_data : dict, optional
        Forcing configuration (``paths``, ``years`` and optionally ``format``
        and ``zarr_cache_mb``). By default None (no forcings).

    physical_bounds : dict, optional
        Per-variable clamp applied in final physical space (after the
        deoperator), e.g. ``{"hurs": [0, 100]}``. Either bound may be ``None``
        for a one-sided clamp. By default None (no clamp).

    normalizer_x : dict, optional
        Recipe ``normalizer`` block (``path_reference`` + ``default`` +
        per-variable overrides) that replaces the predictor normalizer stored
        in the checkpoint. By default None (use the checkpoint's).

    normalizer_y : dict, optional
        As ``normalizer_x``, for the predictand. By default None.

    normalizer_f : dict, optional
        As ``normalizer_x``, for the forcings. By default None.

    Notes
    -----
    The normalizer overrides are needed when the statistics to use at
    inference differ from the ones the run was trained with. The motivating
    case is a multi-source (``data.sources``) run: the model works in
    standardized anomalies, each source standardized by its own statistics,
    so the checkpoint's default (the reference source's) is only correct for
    that simulation. Downscaling another driver means standardizing its input
    with that driver's statistics; the two directions need not agree, since
    de-standardizing the output with a fixed reference re-expresses every
    prediction in that reference's climate.
    """

    def __init__(
        self,
        id_dir: str,
        input_data: dict,
        model_file: str | None = None,
        saving_info: dict | None = None,
        ensemble_size: int = 1,
        forcing_data: dict | None = None,
        physical_bounds: dict | None = None,
        normalizer_x: dict | None = None,
        normalizer_y: dict | None = None,
        normalizer_f: dict | None = None,
    ) -> None:
        """
        Initialize the downscaler. See the class docstring for the parameters.
        """
        logger.info("Starting d4d downscaler")
        self.ensemble_size = ensemble_size
        self.device = self._select_device()
        logger.debug("Device: %s", self.device)

        if model_file is not None:
            self._load_checkpoint(id_dir, model_file)

        self._setup_output_paths(id_dir, saving_info)

        self.update_self(
            input_data["paths"],
            fmt=input_data.get("format", "auto"),
            cache_mb=input_data.get("zarr_cache_mb", None),
        )
        self._setup_target_dates(input_data)
        self._load_predictor_data(input_data)

        self.forcing_data = forcing_data
        if self.forcing_data is not None:
            self._setup_forcings(forcing_data, input_data)

        self._setup_coordinates()
        self._setup_formatting()
        self._setup_postprocess_func()

        # Operators stay on the CPU because they are non-linear; normalization
        # runs on the device through the InputNormalizer modules below.
        self._ops_x = self._build_operator_pipeline(self.operator_x, self.vars_x)
        self._ops_y = self._build_operator_pipeline(self.operator_y, self.vars_y)

        # Applied at the end of _postprocess_numpy, after the deoperator.
        self._bounds_y = self._resolve_physical_bounds(physical_bounds)
        self._clip_stats = {}

        if forcing_data is not None:
            self._ops_f = self._build_operator_pipeline(self.operator_f, self.vars_f)
        else:
            self._ops_f = None

        self._setup_normalizers(forcing_data, normalizer_x, normalizer_y, normalizer_f)
        threshold = self.post_func_kwargs.get("threshold", None)
        if threshold is not None and self.norm_y is not None:
            logger.info(
                "Bernoulli-Gamma threshold %s is applied in the normalized space "
                "of the predictand (normalized units), as in training.",
                threshold,
            )

        # Generators of ensemble members 1..M-1 of distributional models,
        # created on first use by _member_generators.
        self._member_rngs = None

        # Runtime inference flags, set by downscale().
        self._amp_dtype = None
        self._is_compiled = False
        self._cuda = self.device == "cuda"

    def update_self(
        self, paths: list[str], fmt: str = "auto", cache_mb: int | None = None
    ) -> None:
        """
        Open the predictor stores and read the run configuration from the
        checkpoint metadata.

        Sets the predictor stores (``x``), the variables, the number of lagged
        predictors, the normalizer and operator dictionaries, the loss
        parameters and the spatial dimensions of the input and output.

        Parameters
        ----------
        paths : list[str]
            Paths of the predictor Zarr stores.

        fmt : str, optional
            Store format, ``"d4d"``, ``"anemoi"`` or ``"auto"``, passed to
            ``utils.zarr.open_zarr_store``. By default ``"auto"``.

        cache_mb : int, optional
            If given, each store is wrapped in an LRU cache of this size in
            megabytes. By default None (no cache).
        """
        self.x = [open_zarr_store(p, fmt=fmt, cache_mb=cache_mb) for p in paths]

        self.vars_y = self.metadata["vars_y"]
        self.vars_x = self.metadata["vars_x"]
        self.idx_vars_x = [self.x[0].attrs["variables"][var] for var in self.vars_x]
        self.num_lagged_x = self.metadata["num_lagged_x"]

        self.normalizer_x = self.metadata.get("normalizer_x", None)
        if self.normalizer_x is not None:
            logger.debug(
                "Normalizer (X): %s",
                self.normalizer_x.get("normalizer_func_per_variable"),
            )
        self.normalizer_y = self.metadata.get("normalizer_y", None)
        if self.normalizer_y is not None:
            logger.debug(
                "Denormalizer (Y): %s",
                self.normalizer_y.get("normalizer_func_per_variable"),
            )
        self.operator_x = self.metadata.get("operator_x", None)
        if self.operator_x is not None:
            logger.debug(
                "Operator (X): %s", self.operator_x.get("operator_func_per_variable")
            )
        self.operator_y = self.metadata.get("operator_y", None)
        if self.operator_y is not None:
            logger.debug(
                "Deoperator (Y): %s", self.operator_y.get("operator_func_per_variable")
            )

        self.loss_params = self.metadata.get("loss_params", None)
        self.transform_to_2D_x = self.metadata.get("transform_to_2D_x", False)
        self.H_x, self.W_x = (
            self.metadata.get("H_x", None),
            self.metadata.get("W_x", None),
        )
        self.H_y, self.W_y = (
            self.metadata.get("H_y", None),
            self.metadata.get("W_y", None),
        )
        self.G_x = self.metadata.get("G_x", None)
        self.G_y = self.metadata.get("G_y", None)

    def update_self_with_forcings(
        self, fpaths: list[str], fmt: str = "auto", cache_mb: int | None = None
    ) -> None:
        """
        Open the forcing stores and read the forcing configuration from the
        checkpoint metadata (variables, normalizer and operator).

        Parameters
        ----------
        fpaths : list[str]
            Paths of the forcing Zarr stores.

        fmt : str, optional
            Store format, ``"d4d"``, ``"anemoi"`` or ``"auto"``. By default
            ``"auto"``.

        cache_mb : int, optional
            If given, each store is wrapped in an LRU cache of this size in
            megabytes. By default None (no cache).
        """
        self.f = [open_zarr_store(p, fmt=fmt, cache_mb=cache_mb) for p in fpaths]
        self.vars_f = self.metadata["vars_f"]
        self.idx_vars_f = [self.f[0].attrs["variables"][var] for var in self.vars_f]
        self.normalizer_f = self.metadata.get("normalizer_f", None)
        if self.normalizer_f is not None:
            logger.debug(
                "Normalizer (F): %s",
                self.normalizer_f.get("normalizer_func_per_variable"),
            )
        self.operator_f = self.metadata.get("operator_f", None)
        if self.operator_f is not None:
            logger.debug(
                "Operator (F): %s", self.operator_f.get("operator_func_per_variable")
            )

    def preprocess(
        self,
        date: str,
        data: list,
        vars: list[str],
        idx_vars: list[int],
        sample_map: dict,
        operator: dict | None = None,
        transform_to_2D: bool = False,
        H: int | None = None,
        W: int | None = None,
        ops: list | None = None,
        to_device: bool = True,
    ) -> torch.Tensor:
        """
        Preprocess one sample: index, operator, reshape and conversion to tensor.

        Normalization is not applied here: the downscaler applies
        ``self.norm_x`` (and ``self.norm_f``) on the device after the transfer,
        as the trainer does.

        Parameters
        ----------
        date : str
            Date of the sample (``YYYY-MM-DD``).

        data : list
            One array of shape ``(T, C, G)`` per store.

        vars : list[str]
            Variable names, in channel order.

        idx_vars : list[int]
            Channel indices of ``vars`` in the store.

        sample_map : dict
            ``{date: [store index, time index]}``.

        operator : dict, optional
            Operator dictionary (``module`` and ``operator_func_per_variable``),
            resolved on the fly when ``ops`` is not given. By default None.

        transform_to_2D : bool, optional
            Whether to reshape ``(C, G)`` to ``(C, H, W)``. By default False.

        H : int, optional
            Height of the 2D grid. By default None.

        W : int, optional
            Width of the 2D grid. By default None.

        ops : list, optional
            Pre-resolved per-channel operator callables (``None`` for channels
            without operator). Takes precedence over ``operator``. By default
            None.

        to_device : bool, optional
            Whether to move the tensor to ``self.device``. By default True.

        Returns
        -------
        torch.Tensor
            ``(C, G)`` or ``(C, H, W)`` tensor on ``self.device`` or on the CPU.
        """
        if ops is None and operator is not None:
            ops = build_operator_pipeline(operator, vars)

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
        x = from_numpy(x.copy())
        return x.to(self.device) if to_device else x

    def postprocess(
        self,
        date: str,
        data: np.ndarray,
        vars: list[str],
        member: int,
        operator: dict | None = None,
        normalizer: dict | None = None,
        lats: np.ndarray | None = None,
        lons: np.ndarray | None = None,
        template: xr.Dataset | None = None,
        func: Callable | None = None,
        kwargs: dict | None = None,
    ) -> xr.Dataset:
        """
        Postprocess a model output and convert it to an ``xarray.Dataset``.

        Applies :meth:`_postprocess_numpy` (post function, deoperator and
        physical bounds) and builds the Dataset for one date and member.

        Parameters
        ----------
        date : str
            Date of the prediction.

        data : np.ndarray
            Prediction in operator space, ``(B, C, G)`` or ``(B, C, H, W)``.

        vars : list[str]
            Output variable names.

        member : int
            Ensemble member assigned to the ``member`` coordinate.

        operator : dict, optional
            Unused, kept for API compatibility.

        normalizer : dict, optional
            Unused, kept for API compatibility.

        lats : np.ndarray, optional
            Output latitudes, used when there is no template. By default None.

        lons : np.ndarray, optional
            Output longitudes, used when there is no template. By default None.

        template : xr.Dataset, optional
            Output template. By default None.

        func : Callable, optional
            Unused, kept for API compatibility.

        kwargs : dict, optional
            Unused, kept for API compatibility.

        Returns
        -------
        xr.Dataset
            The prediction with its ``member`` coordinate.

        Notes
        -----
        Kept for API compatibility; :meth:`downscale` does not use it. The
        pre-resolved callables built in ``__init__`` are used instead of
        ``operator``, ``normalizer``, ``func`` and ``kwargs``. For a
        distributional model, ``data`` holds the distribution parameters and a
        single sample is drawn from NumPy's global random state, whatever
        ``member`` is.
        """
        data = self._postprocess_numpy(data)
        # (B, C, H, W) -> (B, C, G)
        data = data.reshape(data.shape[0], data.shape[1], -1)
        self._mask_invalid(data)
        date = np.datetime64(date)
        H, W = self._grid_shape
        ds_pred = from_pred_to_xarray(data, date, vars, lats, lons, template, H, W)
        ds_pred = ds_pred.assign_coords({"member": member})
        return ds_pred

    def downscale(
        self,
        model: torch.nn.Module | None = None,
        return_pred: bool = False,
        verbose: bool = True,
        batch_size: int = 1,
        amp_dtype: str | torch.dtype | None = None,
        compile: bool = False,
    ) -> xr.Dataset | None:
        """
        Run the downscaling: predict all target dates and write or return them.

        The outer loop runs over output time chunks and the inner one over
        batches of dates (:meth:`_predict_block`, which subclasses override).
        With a ``split`` block in ``saving_info`` each chunk is written and
        freed before the next one is predicted, so peak memory is one chunk
        instead of the whole run; without it there is a single chunk.

        Parameters
        ----------
        model : torch.nn.Module, optional
            Model to run. By default None (the model loaded from the
            checkpoint).

        return_pred : bool, optional
            If True, return the predictions as a single formatted Dataset
            instead of writing them. By default False.

        verbose : bool, optional
            Whether to log the start and every batch. By default True.

        batch_size : int, optional
            Dates per forward pass. Larger values use the GPU better but need
            more memory. By default 1.

        amp_dtype : str or torch.dtype, optional
            ``"bfloat16"``, ``"float16"`` or None. Mixed-precision autocast for
            the forward pass (CUDA only). bf16 is the safe choice on Ampere and
            newer; fp16 may need care on older GPUs. By default None.

        compile : bool, optional
            If True, wrap the model in ``torch.compile(dynamic=True,
            mode="reduce-overhead")``: a one-off compilation cost on the first
            batch, then faster steady state. By default False.

        Returns
        -------
        xr.Dataset or None
            The predictions if ``return_pred`` is True, None otherwise.

        Raises
        ------
        ValueError
            If none of the requested dates was found in the input stores.
        """
        if verbose:
            logger.info("Starting downscaling process")
        if len(self.target_dates) == 0:
            raise ValueError(
                "No dates to downscale: none of the requested years were found "
                "in the input store(s). Check input_data.years against the data."
            )
        model = self._prepare_model(model, amp_dtype, compile)

        chunks = self._output_chunks(return_pred)
        if len(chunks) > 1:
            logger.info("Output will be written as %d time chunks.", len(chunks))

        ds_pred = None
        for n, (i0, i1) in enumerate(chunks):
            dates = self.target_dates[i0:i1]
            stamps = self.target_stamps[i0:i1]
            label = chunk_time_label(stamps)
            if len(chunks) > 1:
                logger.info(
                    "Chunk %d/%d: %s (%d dates)", n + 1, len(chunks), label, len(dates)
                )

            preds = self._predict_block(dates, model, batch_size, verbose)
            ds = self._build_dataset(preds, stamps)

            if return_pred:
                ds_pred = self._apply_formatting(ds)
            else:
                self._write_chunk(ds, label)
            # Free the chunk before the next one is predicted.
            del preds, ds

        self._log_clip_stats()
        return ds_pred

    @staticmethod
    def _select_device() -> str:
        """
        Select the inference device.

        Returns
        -------
        str
            ``"cuda"`` if CUDA is available, ``"cpu"`` otherwise.
        """
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _load_checkpoint(self, id_dir: str, model_file: str) -> None:
        """
        Load the model and its metadata and move the model to ``self.device``.

        Sets ``self.model`` and ``self.metadata``.

        Parameters
        ----------
        id_dir : str
            Run directory.

        model_file : str
            Checkpoint filename inside the run's models folder.
        """
        model_path = f"{models_dir(id_dir)}/{model_file}"
        self.model, self.metadata = load_model(
            path=model_path, map_location=self.device, return_metadata=True
        )
        self.model.to(self.device)
        logger.info("Model and metadata loaded from %s", model_path)

    def _setup_output_paths(self, id_dir: str, saving_info: dict | None) -> None:
        """
        Resolve where the predictions are written.

        Sets ``saving_info``, ``predictions_dir``, ``output_path`` (legacy
        single-file layout) and ``_split`` (CORDEX-style layout, one file per
        variable and time chunk, written as each chunk is produced).

        Parameters
        ----------
        id_dir : str
            Run directory.

        saving_info : dict or None
            Output configuration (see the class docstring).
        """
        self.saving_info = saving_info
        self.predictions_dir = predictions_dir(id_dir)
        self.output_path = None
        self._split = None
        if self.saving_info is None:
            return
        self._split = self._resolve_split(self.saving_info)
        if self._split is None:
            # A relative file goes under predictions_dir; an absolute one is kept.
            self.output_path = os.path.join(
                self.predictions_dir, self.saving_info["file"]
            )
            logger.info("Predictions will be saved at: %s", self.output_path)
        else:
            logger.info(
                "Predictions will be split into chunks of <=%d year(s)%s, under: %s",
                self._split["years_per_file"],
                ", one file per variable" if self._split["by_variable"] else "",
                self._split_dir_and_prefix()[0],
            )

    def _setup_target_dates(self, input_data: dict) -> None:
        """
        Resolve the dates to downscale and the predictor samples they need.

        Sets ``freq``, ``sample_map``, ``pairs`` (target date to the dates of
        its lagged predictors), ``target_dates`` and ``target_stamps``.

        Parameters
        ----------
        input_data : dict
            Predictor configuration (uses ``years``).

        Notes
        -----
        The output time axis uses the predictors' own timestamps, so a store
        that dates its daily means at 12:00 is not written back at 00:00.
        Days without a stamp fall back to midnight.
        """
        freq = self.freq = self.x[0].attrs["frequency"]
        dates_yaml = get_dates_from_yaml(input_data["years"], freq=freq)
        self.sample_map, dates, stamps = get_sample_map(dates_yaml, self.x)
        self.pairs = get_pairs(dates=dates, freq=freq, num_lagged_x=self.num_lagged_x)
        self.target_dates = list(self.pairs.keys())
        self.target_stamps = np.array(
            [stamps.get(d, np.datetime64(d)) for d in self.target_dates]
        )
        num_samples = len(self.pairs)
        logger.info("Number of initialization dates: %d", num_samples)

    def _load_predictor_data(self, input_data: dict) -> None:
        """
        Set ``self.data["x"]``, loading into memory only the dates the samples
        use (lags included) when ``input_data["load_in_memory"]`` is True
        (default). In that case ``self.sample_map`` is remapped to the loaded
        arrays.

        Parameters
        ----------
        input_data : dict
            Predictor configuration.
        """
        load_in_memory = input_data.get("load_in_memory", True)
        if load_in_memory:
            needed = {d for pair in self.pairs.values() for d in pair}
            x_data, self.sample_map = load_dates(self.x, self.sample_map, needed)
            self.data = {"x": x_data}
            logger.info("Predictor data loaded into memory.")
        else:
            self.data = {"x": [x["data"] for x in self.x]}

    def _setup_forcings(self, forcing_data: dict, input_data: dict) -> None:
        """
        Open the forcing stores, build their sample map and set
        ``self.data["f"]``.

        Parameters
        ----------
        forcing_data : dict
            Forcing configuration (``paths``, ``years``, optional ``format``
            and ``zarr_cache_mb``).

        input_data : dict
            Predictor configuration; its ``load_in_memory`` flag also decides
            whether the forcings are loaded into memory.

        Notes
        -----
        ``sample_map_f`` maps each date to its position in the forcing stores
        (``self.f``). When loaded into memory, the whole forcing stores are
        read.
        """
        self.update_self_with_forcings(
            forcing_data["paths"],
            fmt=forcing_data.get("format", "auto"),
            cache_mb=forcing_data.get("zarr_cache_mb", None),
        )
        freq = self.f[0].attrs["frequency"]
        dates_yaml = get_dates_from_yaml(forcing_data["years"], freq=freq)
        self.sample_map_f, _, _ = get_sample_map(dates_yaml, self.f)
        load_in_memory = input_data.get("load_in_memory", True)
        if load_in_memory:
            f_data = [np.array(f["data"]) for f in self.f]
            self.data.update({"f": f_data})
            logger.info("Forcing data loaded into memory.")
        else:
            self.data.update({"f": [f["data"] for f in self.f]})

    def _setup_coordinates(self) -> None:
        """
        Set the layout of the output and the gridpoints written as NaN.

        The layout is the first that applies:

        1. ``saving_info["template"]``: the dimensions and coordinates of the
           template. Gridpoints where the template is NaN are written as NaN.
        2. A ``saving_info`` and a gridded predictand: the grid rebuilt from
           the coordinates of the checkpoint, ``(lat, lon)`` or ``(y, x)`` with
           2D coordinates.
        3. Otherwise (station predictands, or no ``saving_info``): a ``point``
           dimension with ``lat`` / ``lon`` coordinates.

        In layouts 2 and 3, with a ``saving_info``, the gridpoints that had no
        target data in training (``fixed_nan_y`` of the checkpoint) are written
        as NaN. Without a ``saving_info`` nothing is masked: that is how the
        trainer uses the downscaler for the tracker diagnostics.

        Sets ``template``, ``lats``, ``lons``, ``_template_mask``,
        ``_grid_shape`` and ``_invalid_y``.

        Raises
        ------
        ValueError
            If the mask of the template or of the checkpoint does not have one
            value per predictand variable and gridpoint.
        """
        template_path = None
        if self.saving_info is not None:
            template_path = self.saving_info.get("template", None)

        self.template = None
        # Cached so from_pred_to_xarray does not recompute it for every member.
        self._template_mask = None
        self.lats = None
        self.lons = None
        # (H, W) given to from_pred_to_xarray; (None, None) keeps the points.
        self._grid_shape = (self.H_y, self.W_y)
        # (C_y, G_y) gridpoints written as NaN, or None when there are none.
        invalid = None

        if template_path is not None:
            self.template = xr.open_dataset(template_path)
            self._template_mask = compute_valid_mask(self.template)
            invalid = invalid_gridpoints_of_template(self._template_mask, self.vars_y)
            logger.info("Using the template for the output grid and its NaN mask.")
        else:
            self.lats = self.metadata["lats_y"]
            self.lons = self.metadata["lons_y"]
            if self.saving_info is None:
                self._grid_shape = (None, None)
            else:
                invalid = self.metadata.get("fixed_nan_y", None)
                if invalid is None:
                    logger.warning(
                        "The checkpoint does not list the gridpoints without "
                        "target data, so none is written as NaN. Give "
                        "saving_info.template to mask them."
                    )
                if self.H_y is not None and self.W_y is not None:
                    logger.info(
                        "No template provided; the output grid is rebuilt from "
                        "the coordinates of the checkpoint."
                    )
                else:
                    logger.info(
                        "No template provided; the output keeps the 'point' "
                        "dimension of the predictand."
                    )

        if invalid is not None:
            invalid = np.asarray(invalid, dtype=bool)
            expected_shape = (len(self.vars_y), self.G_y)
            if invalid.shape != expected_shape:
                raise ValueError(
                    "The mask of gridpoints without data has shape "
                    f"{invalid.shape}, expected {expected_shape} (predictand "
                    "variables, gridpoints). Check that saving_info.template is "
                    "on the grid of the predictand."
                )
            if not invalid.any():
                invalid = None
        self._invalid_y = invalid

    def _mask_invalid(self, preds: np.ndarray) -> None:
        """
        Set the gridpoints without target data to NaN, in place.

        Parameters
        ----------
        preds : np.ndarray
            Predictions in physical space, ``(..., C, G)``.

        Returns
        -------
        None
        """
        if self._invalid_y is not None:
            preds[..., self._invalid_y] = np.nan

    def _setup_formatting(self) -> None:
        """
        Resolve the optional output formatting function.

        Sets ``format_output`` and, when formatting is configured,
        ``formatting_func`` (from ``deep4downscaling.utils.formatting``) and
        ``formatting_kwargs``.
        """
        self.format_output = None
        if self.saving_info is None:
            return
        self.format_output = self.saving_info.get("formatting", None)
        if self.format_output is not None:
            formatting_module = "deep4downscaling.utils.formatting"
            formatting_name = self.saving_info["formatting"]["name"]
            self.formatting_func = get_func_from_string(
                formatting_module, formatting_name
            )
            self.formatting_kwargs = self.saving_info["formatting"].get("kwargs", None)

    def _setup_postprocess_func(self) -> None:
        """
        Select the function that turns the model output into the prediction,
        depending on the training loss.

        Sets ``post_func`` (from ``deep4downscaling.deep.postprocessors``),
        ``post_func_kwargs`` and ``_distributional`` (whether the model outputs
        distribution parameters, from which ``post_func`` samples).

        Notes
        -----
        For ``NLLBerGammaLoss`` the ``threshold`` of the loss kwargs is passed
        to ``from_bergamma_to_pred``; a loss without kwargs or without a
        threshold gives ``threshold=None`` (the sample is not shifted).
        """
        postprocess_module = "deep4downscaling.deep.postprocessors"
        self.post_func_kwargs = {}
        self._distributional = self.loss_params["name"] in (
            "NLLBerGammaLoss",
            "NLLGaussianLoss",
        )
        if self.loss_params["name"] == "NLLBerGammaLoss":
            postprocess_name = "from_bergamma_to_pred"
            loss_kwargs = self.loss_params.get("kwargs", None) or {}
            self.post_func_kwargs = {"threshold": loss_kwargs.get("threshold", None)}
        elif self.loss_params["name"] == "NLLGaussianLoss":
            postprocess_name = "from_gaussian_to_pred"
        else:
            postprocess_name = "standard"
        self.post_func = get_func_from_string(postprocess_module, postprocess_name)

    def _setup_normalizers(
        self,
        forcing_data: dict | None,
        normalizer_x: dict | None,
        normalizer_y: dict | None,
        normalizer_f: dict | None,
    ) -> None:
        """
        Apply the recipe normalizer overrides and build the normalizer modules.

        Sets ``norm_x``, ``norm_y`` and ``norm_f`` (``InputNormalizer`` on
        ``self.device``, or None). The overrides are applied first, so an
        override is indistinguishable downstream from a checkpoint normalizer.

        Parameters
        ----------
        forcing_data : dict or None
            Forcing configuration; ``norm_f`` is only built when it is given.

        normalizer_x : dict or None
            Predictor normalizer override.

        normalizer_y : dict or None
            Predictand normalizer override.

        normalizer_f : dict or None
            Forcing normalizer override.
        """
        self._apply_normalizer_overrides(normalizer_x, normalizer_y, normalizer_f)

        # The metadata dicts were resolved at training time by
        # PyDataset._resolve_normalizer_info; buffers travel with the modules.
        self.norm_x = self._build_input_normalizer(
            self.normalizer_x, self.vars_x, channel_dim=1
        )
        self.norm_y = self._build_input_normalizer(
            self.normalizer_y, self.vars_y, channel_dim=1
        )
        self.norm_f = (
            self._build_input_normalizer(self.normalizer_f, self.vars_f, channel_dim=1)
            if forcing_data is not None
            else None
        )
        if self.norm_x is not None:
            self.norm_x = self.norm_x.to(self.device)
        if self.norm_y is not None:
            self.norm_y = self.norm_y.to(self.device)
        if self.norm_f is not None:
            self.norm_f = self.norm_f.to(self.device)

    @staticmethod
    def _build_operator_pipeline(
        operator_info: dict | None, vars: list[str]
    ) -> list[Callable | None] | None:
        """
        Resolve the per-channel operator callables once.

        Parameters
        ----------
        operator_info : dict or None
            Operator dictionary (``module`` and ``operator_func_per_variable``).

        vars : list[str]
            Variable names, in channel order.

        Returns
        -------
        list or None
            One callable (or None, for channels without operator) per variable,
            or None when ``operator_info`` is None.

        Notes
        -----
        Delegates to ``deep4downscaling.utils.preprocess.build_operator_pipeline``,
        shared with ``PyDataset``.
        """
        return build_operator_pipeline(operator_info, vars)

    def _apply_normalizer_overrides(
        self,
        normalizer_x: dict | None,
        normalizer_y: dict | None,
        normalizer_f: dict | None,
    ) -> None:
        """
        Replace the checkpoint's normalizer dicts with ones built from recipe
        blocks given at inference time.

        Each override is resolved as at training time, through
        ``PyDataset._resolve_normalizer_info`` with this run's variable order
        and operator info, so the resulting affine matches what the trainer
        would have built from the same block. An override for a group of
        variables the run does not have is ignored with a warning.

        Parameters
        ----------
        normalizer_x : dict or None
            Predictor normalizer block.

        normalizer_y : dict or None
            Predictand normalizer block.

        normalizer_f : dict or None
            Forcing normalizer block.
        """
        overrides = (
            ("normalizer_x", normalizer_x, "vars_x", "operator_x", False, False),
            ("normalizer_y", normalizer_y, "vars_y", "operator_y", True, False),
            ("normalizer_f", normalizer_f, "vars_f", "operator_f", False, True),
        )
        for attr, block, vars_attr, op_attr, predictand, forcing in overrides:
            if block is None:
                continue
            vars = getattr(self, vars_attr, None)
            if vars is None:
                logger.warning(
                    "%s override given but this run has no %s; ignoring.",
                    attr,
                    vars_attr,
                )
                continue
            resolved = PyDataset._resolve_normalizer_info(
                block,
                vars,
                predictand=predictand,
                forcing=forcing,
                operator_info=getattr(self, op_attr, None),
            )
            setattr(self, attr, resolved)
            logger.info(
                "%s overridden by recipe: stats from %s",
                attr,
                block.get("path_reference"),
            )

    @staticmethod
    def _build_input_normalizer(
        normalizer_info: dict | None, vars: list[str], channel_dim: int = 1
    ) -> InputNormalizer | None:
        """
        Build an ``InputNormalizer`` from a resolved normalizer dict (as
        produced by ``PyDataset._resolve_normalizer_info`` and stored in the
        checkpoint metadata).

        Parameters
        ----------
        normalizer_info : dict or None
            Resolved normalizer dict.

        vars : list[str]
            Variable names, in channel order.

        channel_dim : int, optional
            Channel dimension of the tensors to normalize. By default 1.

        Returns
        -------
        InputNormalizer or None
            The normalizer, or None if ``normalizer_info`` is None.
        """
        if normalizer_info is None:
            return None
        return InputNormalizer(normalizer_info, vars, channel_dim=channel_dim)

    def _preprocess_single_date(self, target_date: str) -> torch.Tensor:
        """
        Preprocess the predictors of one target date as an unbatched CPU tensor.

        Parameters
        ----------
        target_date : str
            Target date.

        Returns
        -------
        torch.Tensor
            ``(C, H, W)`` (or ``(C, G)``) for single-step models, or
            ``(n_lag, C, H, W)`` for lagged ones. The caller stacks the batch
            and moves it to the device.
        """
        dates = self.pairs[target_date]
        if len(dates) > 1:
            return torch.stack(
                [self._preprocess_predictor_sample(date) for date in dates]
            )  # (n_lag, C, H, W)
        return self._preprocess_predictor_sample(target_date)

    def _preprocess_predictor_sample(self, date: str) -> torch.Tensor:
        """
        Preprocess the predictors of a single date as a CPU tensor.

        Parameters
        ----------
        date : str
            Date of the sample.

        Returns
        -------
        torch.Tensor
            ``(C, H, W)`` or ``(C, G)`` tensor on the CPU.
        """
        return self.preprocess(
            date,
            self.data["x"],
            self.vars_x,
            self.idx_vars_x,
            self.sample_map,
            ops=self._ops_x,
            transform_to_2D=self.transform_to_2D_x,
            H=self.H_x,
            W=self.W_x,
            to_device=False,
        )

    def _preprocess_forcing_date(self, target_date: str) -> torch.Tensor:
        """
        Preprocess the forcings of one date as an unbatched CPU tensor.

        Parameters
        ----------
        target_date : str
            Target date.

        Returns
        -------
        torch.Tensor
            ``(C_f, G_y)`` forcings, or a zeros tensor of shape ``(C_y, G_y)``
            when no forcing data is configured. The caller moves it to the device.
        """
        if self.forcing_data is not None:
            return self.preprocess(
                target_date,
                self.data["f"],
                self.vars_f,
                self.idx_vars_f,
                self.sample_map_f,
                ops=self._ops_f,
                to_device=False,
            )
        Cy = len(self.vars_y)
        return torch.zeros(Cy, self.G_y)

    def _stack_to_device(self, tensors_cpu: list[torch.Tensor]) -> torch.Tensor:
        """
        Stack CPU tensors and move the batch to the device in one asynchronous
        transfer (pinned memory). On CPU-only runs it only stacks.

        Parameters
        ----------
        tensors_cpu : list[torch.Tensor]
            Unbatched CPU tensors of equal shape.

        Returns
        -------
        torch.Tensor
            Batch on ``self.device``.
        """
        batch_cpu = torch.stack(tensors_cpu)
        if not self._cuda:
            return batch_cpu
        batch_cpu = batch_cpu.pin_memory()
        return batch_cpu.to(self.device, non_blocking=True)

    def _prepare_predictors(self, batch_dates: list[str]) -> torch.Tensor:
        """
        Preprocess the predictors of a batch of dates, move them to the device
        and normalize them with ``norm_x`` (if any).

        Parameters
        ----------
        batch_dates : list[str]
            Target dates of the batch.

        Returns
        -------
        torch.Tensor
            ``(B, C_x, H_x, W_x)`` (or lagged / 1D equivalent) on the device.
        """
        inp = self._stack_to_device(
            [self._preprocess_single_date(d) for d in batch_dates]
        )
        if self.norm_x is not None:
            # Lagged predictors are (B, n_lag, C, ...): their channels are at dim 2.
            channel_dim = 2 if self.num_lagged_x > 0 else 1
            inp = self.norm_x(inp, channel_dim=channel_dim)
        return inp

    def _prepare_forcings(self, batch_dates: list[str]) -> torch.Tensor | None:
        """
        Preprocess the forcings of a batch of dates, move them to the device
        and normalize them with ``norm_f`` (if any).

        Used as high-resolution conditioning (``cond_high``) by the SongUNet
        based subclasses.

        Parameters
        ----------
        batch_dates : list[str]
            Target dates of the batch.

        Returns
        -------
        torch.Tensor or None
            ``(B, C_f, H_y, W_y)`` on the device (these models are image
            backbones), or None when no forcing data is configured.
        """
        if self.forcing_data is None:
            return None
        f = self._stack_to_device(
            [self._preprocess_forcing_date(d) for d in batch_dates]
        )
        if self.norm_f is not None:
            f = self.norm_f(f)
        # (B, C_f, G_y) -> (B, C_f, H_y, W_y)
        return f.unflatten(dim=-1, sizes=(self.H_y, self.W_y))

    def _require_predictand_grid(self) -> None:
        """
        Check that the predictand is on a regular grid, as the downscalers of
        image backbones (SongUNet, CPMGEM, ResDiff) need.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If the model was trained on a predictand without a regular grid.
        """
        if self.H_y is None or self.W_y is None:
            raise ValueError(
                f"{type(self).__name__} needs a predictand on a regular grid: "
                "the model is an image backbone."
            )

    @staticmethod
    def _parse_amp_dtype(amp_dtype: str | torch.dtype | None) -> torch.dtype | None:
        """
        Convert the ``amp_dtype`` option into an autocast dtype.

        Parameters
        ----------
        amp_dtype : str, torch.dtype or None
            Name (see ``_AMP_DTYPES``, case-insensitive) or dtype.

        Returns
        -------
        torch.dtype or None
            Autocast dtype, or None for full precision (also for float32 and
            unknown names).

        Raises
        ------
        TypeError
            If ``amp_dtype`` is not a string, a dtype or None.
        """
        if amp_dtype is None:
            return None
        if isinstance(amp_dtype, torch.dtype):
            return amp_dtype if amp_dtype != torch.float32 else None
        if isinstance(amp_dtype, str):
            return _AMP_DTYPES.get(amp_dtype.lower(), None)
        raise TypeError(
            f"amp_dtype must be str, None, or torch.dtype; got {type(amp_dtype)}"
        )

    def _amp_ctx(self) -> AbstractContextManager:
        """
        Autocast context for mixed-precision inference.

        Returns
        -------
        AbstractContextManager
            ``torch.autocast`` on CUDA when an AMP dtype is set, otherwise a
            ``nullcontext``.
        """
        if self._amp_dtype is None or not self._cuda:
            return nullcontext()
        return torch.autocast(device_type=self.device, dtype=self._amp_dtype)

    def _maybe_compile(
        self, model: torch.nn.Module, compile_flag: bool
    ) -> torch.nn.Module:
        """
        Wrap the model with ``torch.compile`` the first time it is requested.

        Uses ``dynamic=True`` so the last (smaller) batch does not trigger a
        recompilation. If compilation fails, the eager model is used and a
        warning is logged.

        Parameters
        ----------
        model : torch.nn.Module
            Model to compile.

        compile_flag : bool
            Whether compilation is requested.

        Returns
        -------
        torch.nn.Module
            The compiled model, or ``model`` unchanged.
        """
        if not compile_flag or self._is_compiled:
            return model
        try:
            compiled = torch.compile(model, dynamic=True, mode="reduce-overhead")
            self._is_compiled = True
            logger.info("Model compiled (torch.compile, dynamic=True, reduce-overhead)")
            return compiled
        except Exception as e:
            logger.warning("torch.compile failed (%s); falling back to eager mode.", e)
            return model

    def _async_d2h(self, t_gpu: torch.Tensor) -> torch.Tensor:
        """
        Start an asynchronous device-to-host copy into a new pinned buffer.

        The caller must call ``torch.cuda.synchronize()`` (see
        :meth:`_collect_prediction`) before reading the result as numpy.

        Parameters
        ----------
        t_gpu : torch.Tensor
            Tensor on the device.

        Returns
        -------
        torch.Tensor
            CPU tensor (``t_gpu`` itself on CPU-only runs).
        """
        if not self._cuda:
            return t_gpu
        out_cpu = torch.empty(
            t_gpu.shape, dtype=t_gpu.dtype, device="cpu", pin_memory=True
        )
        out_cpu.copy_(t_gpu, non_blocking=True)
        return out_cpu

    def _denormalize_prediction(self, p_torch: torch.Tensor) -> torch.Tensor:
        """
        Map a model output from normalized space back to operator space (e.g.
        ``sqrt(pr)``) with ``norm_y`` on the device. The operator inverse runs
        later on the CPU, in :meth:`_postprocess_numpy`.

        Parameters
        ----------
        p_torch : torch.Tensor
            Model output.

        Returns
        -------
        torch.Tensor
            Denormalized output (float32), or ``p_torch`` unchanged when there
            is no predictand normalizer or the model outputs distribution
            parameters.

        Notes
        -----
        The output of a distributional model (Bernoulli-Gamma or Gaussian NLL)
        holds distribution parameters, not values of the predictand, so it is
        not denormalized here: :meth:`_postprocess_numpy` samples from it in
        normalized space and denormalizes the sample.
        """
        if self.norm_y is not None and not self._distributional:
            p_torch = self.norm_y.inverse_transform(p_torch.float())
        return p_torch

    def _collect_prediction(self, pending_cpu: torch.Tensor) -> np.ndarray:
        """
        Wait for a pending device-to-host copy and postprocess it.

        Parameters
        ----------
        pending_cpu : torch.Tensor
            CPU buffer returned by :meth:`_async_d2h`.

        Returns
        -------
        np.ndarray
            ``(B, C, G)`` prediction in physical space.
        """
        if self._cuda:
            torch.cuda.synchronize()
        return self._postprocess_numpy(pending_cpu.numpy())

    def _collect_forward_members(self, pending_cpu: torch.Tensor) -> np.ndarray:
        """
        Wait for a pending device-to-host copy of one forward pass per member
        and postprocess it.

        Parameters
        ----------
        pending_cpu : torch.Tensor
            CPU buffer returned by :meth:`_async_d2h`, holding the
            ``(M * B, C, G)`` output of :meth:`_predict_batch_members`.

        Returns
        -------
        np.ndarray
            ``(M, B, C, G)`` prediction in physical space, with M
            ``ensemble_size``.
        """
        preds = self._collect_prediction(pending_cpu)
        return preds.reshape(self.ensemble_size, -1, *preds.shape[1:])

    def _collect_members(self, pending_cpu: torch.Tensor) -> np.ndarray:
        """
        Wait for a pending device-to-host copy of distribution parameters and
        draw one postprocessed sample per ensemble member.

        Parameters
        ----------
        pending_cpu : torch.Tensor
            CPU buffer returned by :meth:`_async_d2h`, holding the distribution
            parameters of a batch in normalized space.

        Returns
        -------
        np.ndarray
            ``(M, B, C, G)`` samples in physical space, with M
            ``ensemble_size``.

        Notes
        -----
        Member 0 is sampled from NumPy's global random state, from the buffer
        itself, exactly as :meth:`_collect_prediction` does. Members 1 to M-1
        are sampled from the same parameters with their own generators (see
        :meth:`_member_generators`), each from a fresh copy of the parameters
        taken before member 0 is postprocessed. Every sample then goes through
        the same postprocessing (denormalization, deoperator and physical
        bounds).
        """
        rngs = self._member_generators()
        if self._cuda:
            torch.cuda.synchronize()
        params = pending_cpu.numpy()
        params_ref = params.copy()

        samples = [self._postprocess_numpy(params)]
        for rng in rngs:
            samples.append(self._postprocess_numpy(params_ref.copy(), rng=rng))
        return np.stack(samples)

    def _member_generators(self) -> list[np.random.Generator]:
        """
        Random generators of ensemble members 1 to ``ensemble_size - 1``.

        They are created on the first call (before the first batch is
        sampled) and reused afterwards, so each member draws from one stream
        across all batches and chunks of the run, and across later calls to
        :meth:`downscale` on the same object.

        Returns
        -------
        list[np.random.Generator]
            One generator per member after the first.

        Notes
        -----
        The generators are seeded from the current state of NumPy's global
        random state, read with ``np.random.get_state`` without drawing from
        it: its key words and position are the entropy of a
        ``np.random.SeedSequence`` with ``spawn_key=(m,)`` for member m. A run
        whose global state is seeded beforehand (``np.random.seed``) is
        therefore reproducible, and the global stream used by member 0 is not
        changed.
        """
        if self._member_rngs is None:
            _, keys, pos, _, _ = np.random.get_state()
            entropy = [int(word) for word in keys] + [int(pos)]
            self._member_rngs = [
                np.random.default_rng(np.random.SeedSequence(entropy, spawn_key=(m,)))
                for m in range(1, self.ensemble_size)
            ]
        return self._member_rngs

    def _prediction_to_numpy(self, p_torch: torch.Tensor) -> np.ndarray:
        """
        Denormalize a model output, copy it to the host and postprocess it,
        synchronously.

        Parameters
        ----------
        p_torch : torch.Tensor
            Model output in normalized space, on the device.

        Returns
        -------
        np.ndarray
            ``(B, C, G)`` prediction in physical space.
        """
        p_torch = self._denormalize_prediction(p_torch)
        return self._collect_prediction(self._async_d2h(p_torch.float()))

    def _denormalize_sample(self, data: np.ndarray) -> np.ndarray:
        """
        Denormalize a sample drawn from the output of a distributional model.

        Parameters
        ----------
        data : np.ndarray
            ``(B, C, G)`` sample in normalized space.

        Returns
        -------
        np.ndarray
            ``(B, C, G)`` sample in operator space (float32).
        """
        sample = torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32))
        sample = self.norm_y.inverse_transform(sample.to(self.device))
        return sample.cpu().numpy()

    def _postprocess_numpy(
        self, data: np.ndarray, rng: np.random.Generator | None = None
    ) -> np.ndarray:
        """
        Apply the post function, the deoperator and the physical bounds to a
        batch of predictions.

        Parameters
        ----------
        data : np.ndarray
            ``(B, C, G)`` prediction in operator space
            (already denormalized with ``norm_y`` on the device). For a
            distributional model, the distribution parameters in normalized
            space: ``(B, 1, 3, G)`` (Bernoulli-Gamma) or ``(B, C, 2, G)``
            (Gaussian).

        rng : np.random.Generator, optional
            Generator the post function of a distributional model samples
            from. By default None (NumPy's global random state).

        Returns
        -------
        np.ndarray
            ``(B, C, G)`` prediction in physical space, ready for conversion
            to xarray.

        Raises
        ------
        ValueError
            If ``rng`` is given for a model that is not distributional.

        Notes
        -----
        A deterministic prediction is modified in place by the deoperator and
        the physical bounds. The parameters of a
        distributional model are only read: those steps act on the sample.
        """
        if rng is not None and not self._distributional:
            raise ValueError(
                "rng is only used to sample from the output of a distributional "
                "model (NLLBerGammaLoss or NLLGaussianLoss)."
            )
        if rng is None:
            data = self.post_func(data, **self.post_func_kwargs)
        else:
            data = self.post_func(data, rng=rng, **self.post_func_kwargs)
        if self._distributional and self.norm_y is not None:
            data = self._denormalize_sample(data)
        if self._ops_y is not None:
            for c, fn in enumerate(self._ops_y):
                if fn is not None:
                    data[:, c, :] = fn(data[:, c, :], back=True)
        if self._bounds_y is not None:
            self._apply_physical_bounds(data)
        return data

    def _resolve_physical_bounds(
        self, physical_bounds: dict | None
    ) -> dict[int, tuple[float, float, str]] | None:
        """
        Resolve a ``{var: [lo, hi]}`` config against ``self.vars_y``.

        A ``None`` bound becomes ``-inf`` / ``+inf`` (one-sided clamp).
        Variables not in ``vars_y`` are skipped with a warning.

        Parameters
        ----------
        physical_bounds : dict or None
            Bounds per variable.

        Returns
        -------
        dict or None
            ``{channel: (lo, hi, var)}``, or None when nothing usable is
            configured (the clamp is then a no-op).
        """
        if not physical_bounds:
            return None
        resolved = {}
        for var, bounds in physical_bounds.items():
            if var not in self.vars_y:
                logger.warning(
                    "physical_bounds: '%s' is not an output variable (vars_y=%s); "
                    "skipping.",
                    var,
                    self.vars_y,
                )
                continue
            lo, hi = bounds
            lo = -np.inf if lo is None else float(lo)
            hi = np.inf if hi is None else float(hi)
            c = self.vars_y.index(var)
            resolved[c] = (lo, hi, var)
            logger.info("physical_bounds: clamping '%s' to [%s, %s].", var, lo, hi)
        return resolved or None

    def _apply_physical_bounds(self, data: np.ndarray) -> None:
        """
        Clamp the bounded channels of ``data`` in place and accumulate the
        per-variable violation statistics in ``self._clip_stats`` (logged by
        :meth:`_log_clip_stats`).

        Parameters
        ----------
        data : np.ndarray
            ``(B, C, G)`` prediction in physical space, modified in place.
        """
        for c, (lo, hi, var) in self._bounds_y.items():
            ch = data[:, c, :]
            st = self._clip_stats.setdefault(
                var, {"clipped": 0, "total": 0, "min": np.inf, "max": -np.inf}
            )
            st["clipped"] += int(np.count_nonzero((ch < lo) | (ch > hi)))
            st["total"] += ch.size
            st["min"] = min(st["min"], float(ch.min()))
            st["max"] = max(st["max"], float(ch.max()))
            data[:, c, :] = np.clip(ch, lo, hi)

    def _log_clip_stats(self) -> None:
        """
        Log one line per variable summarizing the physical-bounds clamping, then
        reset the accumulator.
        """
        for var, st in self._clip_stats.items():
            pct = 100.0 * st["clipped"] / max(st["total"], 1)
            if st["clipped"] > 0:
                logger.warning(
                    "physical_bounds — %s: %.3f%% cells clamped "
                    "(raw min=%.4g, max=%.4g).",
                    var,
                    pct,
                    st["min"],
                    st["max"],
                )
            else:
                logger.info(
                    "physical_bounds — %s: no violations (raw min=%.4g, max=%.4g).",
                    var,
                    st["min"],
                    st["max"],
                )
        self._clip_stats = {}

    @staticmethod
    def _resolve_split(saving_info: dict) -> dict | None:
        """
        Resolve the optional ``split`` block of ``saving_info``.

        The presence of the key is what enables splitting, so a bare
        ``split:`` (YAML ``None``) or ``split: {}`` splits with the defaults.

        Parameters
        ----------
        saving_info : dict
            Output configuration.

        Returns
        -------
        dict or None
            ``{"prefix", "by_variable", "years_per_file"}``, or None for the
            legacy single-file output.

        Raises
        ------
        ValueError
            If ``split`` is set without ``prefix``, or if ``prefix`` ends with
            a folder separator.
        """
        if "split" not in saving_info:
            return None
        split = saving_info["split"] or {}
        prefix = saving_info.get("prefix", None)
        if not prefix:
            raise ValueError(
                "saving_info.split requires saving_info.prefix, the stem used "
                "to build '<var>_<prefix>_<freq>_<start>-<end>.nc'."
            )
        if not os.path.basename(prefix):
            raise ValueError(
                f"saving_info.prefix ({prefix!r}) must end with a file stem, "
                "not a folder separator (e.g. 'folder/stem')."
            )
        if saving_info.get("file", None) is not None:
            logger.warning(
                "saving_info: 'file' (%s) and 'split' are both set; 'split' wins "
                "and 'file' is ignored.",
                saving_info["file"],
            )
        return {
            "prefix": prefix,
            "by_variable": split.get("by_variable", True),
            "years_per_file": int(split.get("years_per_file", 5)),
        }

    def _prepare_model(
        self,
        model: torch.nn.Module | None,
        amp_dtype: str | torch.dtype | None,
        compile: bool,
    ) -> torch.nn.Module:
        """
        Per-run model setup: resolve the AMP dtype, optionally compile and
        switch to eval mode.

        Parameters
        ----------
        model : torch.nn.Module or None
            Model to run, or None for ``self.model``.

        amp_dtype : str, torch.dtype or None
            Mixed-precision option (see :meth:`downscale`).

        compile : bool
            Whether to compile the model.

        Returns
        -------
        torch.nn.Module
            The model to run inference with.
        """
        if model is None:
            model = self.model
        self._amp_dtype = self._parse_amp_dtype(amp_dtype)
        model = self._maybe_compile(model, compile)
        model.eval()
        return model

    def _output_chunks(self, return_pred: bool) -> list[tuple[int, int]]:
        """
        Index ranges of ``self.target_dates`` that each become one output file
        set.

        Parameters
        ----------
        return_pred : bool
            Whether the predictions are returned in memory.

        Returns
        -------
        list[tuple[int, int]]
            ``(start, end)`` ranges. Without splitting, or when the predictions
            are returned in memory, a single range covers the whole run.
        """
        if self._split is None or return_pred:
            return [(0, len(self.target_dates))]
        return cordex_year_chunks(self.target_dates, self._split["years_per_file"])

    def _iter_date_batches(
        self,
        dates: list[str],
        batch_size: int,
        verbose: bool,
        n_members: int | None = None,
    ) -> Iterator[tuple[int, list[str]]]:
        """
        Iterate over consecutive batches of dates, logging each batch.

        Parameters
        ----------
        dates : list[str]
            Dates to split into batches.

        batch_size : int
            Dates per batch (the last batch may be smaller).

        verbose : bool
            Whether to log each batch.

        n_members : int, optional
            Number of ensemble members, added to the log message when given.
            By default None.

        Yields
        ------
        tuple[int, list[str]]
            Index of the first date of the batch in ``dates`` and the batch.
        """
        n_batches = (len(dates) + batch_size - 1) // batch_size
        for b_idx in range(n_batches):
            i = b_idx * batch_size
            batch_dates = dates[i : i + batch_size]
            if verbose and n_members is None:
                logger.info(
                    "Batch %d/%d: %s → %s (%d dates)",
                    b_idx + 1,
                    n_batches,
                    batch_dates[0],
                    batch_dates[-1],
                    len(batch_dates),
                )
            elif verbose:
                logger.info(
                    "Batch %d/%d: %s → %s (%d dates) x %d member(s)",
                    b_idx + 1,
                    n_batches,
                    batch_dates[0],
                    batch_dates[-1],
                    len(batch_dates),
                    n_members,
                )
            yield i, batch_dates

    def _predict_block(
        self,
        dates: list[str],
        model: torch.nn.Module,
        batch_size: int = 1,
        verbose: bool = True,
    ) -> np.ndarray:
        """
        Run the model over ``dates``, once per batch of dates.

        Calling a deterministic model ``ensemble_size`` times would give the
        same field, so it predicts once and returns a single member; the
        broadcast to the ``member`` coordinate is done by
        :meth:`_build_dataset`. A distributional model (``NLLBerGammaLoss`` or
        ``NLLGaussianLoss``) also runs once per batch; with
        ``ensemble_size > 1`` one sample per member is drawn from its output
        (:meth:`_collect_members`), otherwise a single sample. A model with a
        random forward pass (attribute ``stochastic_forward``) runs
        ``ensemble_size`` forward passes per batch, one per member, with the
        inputs prepared once (:meth:`_predict_batch_members`). The diffusion
        subclasses override this method.

        Parameters
        ----------
        dates : list[str]
            Target dates.

        model : torch.nn.Module
            Model to run.

        batch_size : int, optional
            Dates per forward pass. By default 1.

        verbose : bool, optional
            Whether to log every batch. By default True.

        Returns
        -------
        np.ndarray
            ``(M, T, C, G)`` prediction in physical space, with M
            ``ensemble_size`` for a distributional model or a model with a
            random forward pass when ``ensemble_size > 1``, and M = 1
            otherwise.

        Notes
        -----
        The device-to-host copy of each batch overlaps with the preprocessing
        and forward pass of the next one; the copy is only waited for when its
        values are needed for postprocessing.
        """
        sample_members = self._distributional and self.ensemble_size > 1
        # One forward pass per member, unless the members are sampled from a
        # predicted distribution.
        forward_members = (
            not sample_members
            and self.ensemble_size > 1
            and getattr(model, "stochastic_forward", False)
        )
        if sample_members:
            collect = self._collect_members
            n_members = self.ensemble_size
        elif forward_members:
            collect = self._collect_forward_members
            n_members = self.ensemble_size
        else:
            collect = self._collect_prediction
            n_members = None

        all_preds = []
        pending_cpu = None
        for _, batch_dates in self._iter_date_batches(
            dates, batch_size, verbose, n_members=n_members
        ):
            if forward_members:
                p_torch = self._predict_batch_members(batch_dates, model)
            else:
                p_torch = self._predict_batch(batch_dates, model)
            p_torch = self._denormalize_prediction(p_torch)

            if pending_cpu is not None:
                all_preds.append(collect(pending_cpu))
            # Cast to float32 for the numpy postprocessing.
            pending_cpu = self._async_d2h(p_torch.float())
            del p_torch

        if pending_cpu is not None:
            all_preds.append(collect(pending_cpu))

        if sample_members or forward_members:
            return np.concatenate(all_preds, axis=1)  # (M, T, C, G)
        return np.concatenate(all_preds, axis=0)[None]  # (1, T, C, G)

    def _predict_batch(
        self, batch_dates: list[str], model: torch.nn.Module
    ) -> torch.Tensor:
        """
        Preprocess a batch of dates and run the model on it.

        This is the step deterministic subclasses override for models with a
        different call signature. The base version calls ``model(x, f)``, with
        ``f`` the forcings (zeros when no forcing data is configured).

        Parameters
        ----------
        batch_dates : list[str]
            Target dates of the batch.

        model : torch.nn.Module
            Model to run.

        Returns
        -------
        torch.Tensor
            Model output in normalized space, on the device.
        """
        inp, f = self._prepare_model_inputs(batch_dates)
        with torch.inference_mode(), self._amp_ctx():
            return model(inp, f)

    def _predict_batch_members(
        self, batch_dates: list[str], model: torch.nn.Module
    ) -> torch.Tensor:
        """
        Preprocess a batch of dates once and run one forward pass per ensemble
        member on it, for models that draw new noise in every pass.

        Parameters
        ----------
        batch_dates : list[str]
            Target dates of the batch.

        model : torch.nn.Module
            Model to run, called as ``model(x, f)``.

        Returns
        -------
        torch.Tensor
            ``(M * B, C, G)`` model outputs in normalized space, on the device:
            the B dates of member 0, then those of member 1, and so on, with M
            ``ensemble_size``.
        """
        inp, f = self._prepare_model_inputs(batch_dates)
        with torch.inference_mode(), self._amp_ctx():
            return torch.cat([model(inp, f) for _ in range(self.ensemble_size)])

    def _prepare_model_inputs(
        self, batch_dates: list[str]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Preprocess the predictors and forcings of a batch of dates and
        normalize them on the device.

        Parameters
        ----------
        batch_dates : list[str]
            Target dates of the batch.

        Returns
        -------
        torch.Tensor
            Normalized predictors, ``(B, ..., H, W)``.

        torch.Tensor
            Forcings, ``(B, C_f, ...)`` (zeros when no forcing data is
            configured).
        """
        inp = self._stack_to_device(
            [self._preprocess_single_date(d) for d in batch_dates]
        )  # (B, ..., H, W)
        f = self._stack_to_device(
            [self._preprocess_forcing_date(d) for d in batch_dates]
        )  # (B, C_f, ...)

        if self.norm_x is not None:
            # Lagged predictors are (B, n_lag, C, ...): their channels are at dim 2.
            channel_dim = 2 if self.num_lagged_x > 0 else 1
            inp = self.norm_x(inp, channel_dim=channel_dim)
        if self.forcing_data is not None and self.norm_f is not None:
            f = self.norm_f(f)
        return inp, f

    def _build_dataset(self, preds: np.ndarray, stamps: np.ndarray) -> xr.Dataset:
        """
        Build the output Dataset of one chunk.

        Stochastic subclasses and models, and distributional models with
        ``ensemble_size > 1``, pass one entry per ensemble member.
        Deterministic models pass a single entry, which is replicated across
        ``ensemble_size`` members.

        Parameters
        ----------
        preds : np.ndarray
            ``(M, T, C, G)`` predictions in physical space.

        stamps : np.ndarray
            ``(T,)`` timestamps of the predictions.

        Returns
        -------
        xr.Dataset
            Predictions with a ``member`` dimension, in the layout chosen by
            :meth:`_setup_coordinates`.

        Notes
        -----
        ``preds`` is modified in place: the gridpoints without target data
        are set to NaN.
        """
        self._mask_invalid(preds)
        H, W = self._grid_shape
        members = [
            from_pred_to_xarray(
                preds[m],
                stamps,
                self.vars_y,
                self.lats,
                self.lons,
                self.template,
                H,
                W,
                precomputed_mask=self._template_mask,
            )
            for m in range(preds.shape[0])
        ]
        if len(members) == 1:
            n = self.ensemble_size if self.ensemble_size > 1 else 1
            ds = members[0].expand_dims(member=np.arange(n))
        else:
            ds = xr.concat(
                [d.assign_coords({"member": m}) for m, d in enumerate(members)],
                dim="member",
            )
        return ds

    def _chunk_paths(
        self, ds: xr.Dataset, label: str | None
    ) -> list[tuple[str, xr.Dataset]]:
        """
        Output paths of one chunk.

        The legacy layout gives the single configured ``output_path``. The
        split layout gives one CORDEX-style name per variable, variable first
        so that a ``pr_*.nc`` glob selects a whole time series:
        ``<var>_<prefix>_<freq>_<StartTime>-<EndTime>.nc`` (or a single
        ``<prefix>_<freq>_<StartTime>-<EndTime>.nc`` when ``by_variable`` is
        False), in the folder given by :meth:`_split_dir_and_prefix`.

        Parameters
        ----------
        ds : xr.Dataset
            Output Dataset of the chunk.

        label : str or None
            Time label of the chunk (split layout only).

        Returns
        -------
        list[tuple[str, xr.Dataset]]
            ``(path, Dataset)`` pairs to write.
        """
        if self._split is None:
            return [(self.output_path, ds)]
        out_dir, prefix = self._split_dir_and_prefix()
        stem = f"{prefix}_{freq_token(self.freq)}_{label}"
        if not self._split["by_variable"]:
            return [(os.path.join(out_dir, f"{stem}.nc"), ds)]
        return [
            (os.path.join(out_dir, f"{var}_{stem}.nc"), ds[[var]])
            for var in self.vars_y
            if var in ds.data_vars
        ]

    def _split_dir_and_prefix(self) -> tuple[str, str]:
        """
        Folder and file stem of the split layout.

        The folder part of ``saving_info.prefix`` is resolved under
        ``predictions_dir`` when relative and used as it is when absolute.

        Returns
        -------
        str
            Output folder.

        str
            The prefix without its folder part (the file stem).
        """
        prefix_path = os.path.join(self.predictions_dir, self._split["prefix"])
        return os.path.split(prefix_path)

    def _apply_formatting(self, ds: xr.Dataset) -> xr.Dataset:
        """
        Apply the configured output formatting function (if any).

        Parameters
        ----------
        ds : xr.Dataset
            Output Dataset.

        Returns
        -------
        xr.Dataset
            The formatted Dataset, or ``ds`` when no formatting is configured.
        """
        if self.format_output:
            ds = self.formatting_func(ds, **self.formatting_kwargs)
        return ds

    def _write_chunk(self, ds: xr.Dataset, label: str | None = None) -> None:
        """
        Format and write one chunk to disk.

        Writes a single file in the legacy layout, or one file per variable in
        the split layout, where fields are stored as deflated float32 (CORDEX).
        The legacy layout keeps xarray's default encoding.

        Parameters
        ----------
        ds : xr.Dataset
            Output Dataset of the chunk.

        label : str, optional
            Time label of the chunk (split layout only). By default None.
        """
        ds = self._apply_formatting(ds)
        for path, ds_out in self._chunk_paths(ds, label):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            encoding = (
                None
                if self._split is None
                else {
                    v: {"zlib": True, "complevel": 4, "dtype": "float32"}
                    for v in ds_out.data_vars
                }
            )
            logger.info("Writing %s", path)
            logger.debug("Prediction xarray\n%s", ds_out)
            ds_out.to_netcdf(path, encoding=encoding)
