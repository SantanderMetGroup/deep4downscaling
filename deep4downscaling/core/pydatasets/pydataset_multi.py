# SPDX-License-Identifier: MIT

"""
Pooling of several independent simulations into one training set.

The ``predictors.paths`` / ``predictands.paths`` lists of a recipe are
concatenated along time: ``utils.temporal.get_sample_map`` keys every sample by
calendar date and takes the first store that has it. That suits a run split
over several files (historical plus scenario, one file per decade), but it
cannot pool simulations: two simulations of the same period resolve every date
to the first store, so the second one silently contributes nothing.

This module pools instead. One ``PyDataset`` is built per source and the samples
are concatenated, so N simulations of the same years give N times the samples.
Each source is a self-contained dataset, so its predictors and predictands are
paired within that source by construction.

Each source also normalizes with its own statistics on the CPU
(``PyDataset(normalize_on_cpu=True)``), so that simulations with different mean
states reach the model in a common standardized space. A single GPU-side
normalizer, as used for single-source runs, cannot express that.

Author: Jorge Baño-Medina
"""

import logging

import numpy as np
import xarray as xr
from torch.utils.data import ConcatDataset

from deep4downscaling.core.pydatasets.pydataset import PyDataset

logger = logging.getLogger(__name__)


# Attributes that must agree across sources for the pooled samples to be
# collatable into one batch and for the metadata taken from sources[0] to
# describe all of them.
_MUST_MATCH = (
    "vars_x",
    "vars_y",
    "vars_f",
    "H_x",
    "W_x",
    "H_y",
    "W_y",
    "G_x",
    "G_y",
    "transform_to_2D_x",
    "num_lagged_x",
    "num_lagged_y",
)


def merge_source_block(shared_block: dict | None, source_block: dict | None) -> dict:
    """
    Combine a shared ``predictors`` / ``predictands`` / ``forcings`` block with
    the overrides of one source into the dict ``PyDataset`` expects.

    Parameters
    ----------
    shared_block : dict or None
        Block shared by every source: what must be identical across sources
        for the pool to be collatable (``variables``, ``operator``,
        ``transform_to_2D``, ``num_lagged`` and the normalizer ``default`` and
        per-variable methods).

    source_block : dict or None
        Per-source overrides: ``paths`` and the normalizer ``path_reference``.

    Returns
    -------
    dict
        Merged block. The inputs are not modified.

    Notes
    -----
    The merge is shallow, except for ``normalizer``, which is merged one level
    deeper so that a source adds ``path_reference`` without dropping the shared
    ``default`` and per-variable methods. Keeping the channel configuration in
    the shared block means a source cannot be given a different channel order.
    """
    merged = dict(shared_block or {})
    source_block = dict(source_block or {})
    source_norm = source_block.pop("normalizer", None)
    merged.update(source_block)
    if source_norm is not None:
        merged["normalizer"] = {**(merged.get("normalizer") or {}), **source_norm}
    return merged


class MultiSourceDataset(ConcatDataset):
    """
    Concatenation of one ``PyDataset`` per source, exposing the ``PyDataset``
    metadata API the trainer expects.

    The metadata methods are delegated to the first source, which
    ``_check_consistency`` guarantees is representative of all of them.

    Parameters
    ----------
    datasets : list
        One already-built ``PyDataset`` per source, in recipe order.

    names : list of str, optional
        Source names, used for logging and error messages. By default
        ``source_0``, ``source_1``, ...
    """

    def __init__(self, datasets: list, names: list[str] | None = None) -> None:
        if not datasets:
            raise ValueError("MultiSourceDataset requires at least one source.")
        self.names = (
            list(names) if names else [f"source_{i}" for i in range(len(datasets))]
        )
        if len(self.names) != len(datasets):
            raise ValueError(
                f"Got {len(datasets)} sources but {len(self.names)} names."
            )
        self._check_consistency(datasets, self.names)
        super().__init__(datasets)

        # The per-source split is invisible in the loss curve and expensive to
        # get wrong, so it is logged up front.
        logger.info(
            "Pooled %d sources, %d samples total: %s",
            len(datasets),
            len(self),
            ", ".join(f"{n}={len(d)}" for n, d in zip(self.names, datasets)),
        )

    @property
    def reference(self) -> PyDataset:
        """
        The source whose metadata describes the pool.

        Returns
        -------
        pydataset
            The first source.
        """
        return self.datasets[0]

    def get_vars(self) -> tuple[list[str], list[str]]:
        """
        Return the variable names of predictors and predictands.

        Returns
        -------
        tuple
            ``(vars_x, vars_y)`` of the reference source.
        """
        return self.reference.get_vars()

    def get_lagged_info(self) -> tuple[int, int]:
        """
        Return the number of lagged time steps of predictors and predictands.

        Returns
        -------
        tuple
            ``(num_lagged_x, num_lagged_y)`` of the reference source.
        """
        return self.reference.get_lagged_info()

    def get_coords(self) -> tuple:
        """
        Return the coordinates of the predictand gridpoints.

        Returns
        -------
        tuple
            ``(lats, lons)`` of the reference source.
        """
        return self.reference.get_coords()

    def get_fixed_nan(self) -> np.ndarray:
        """
        Return the predictand gridpoints that never have data.

        Returns
        -------
        np.ndarray
            Boolean array of shape (C_y, G_y): True where a predictand variable
            is NaN at every time step of every source.
        """
        return np.logical_and.reduce([d.get_fixed_nan() for d in self.datasets])

    def get_transform2D(self) -> bool:
        """
        Return whether the predictors are reshaped to 2D.

        Returns
        -------
        bool
            ``transform_to_2D_x`` of the reference source.
        """
        return self.reference.get_transform2D()

    def get_spatial_dims(self) -> tuple:
        """
        Return the grid sizes of predictors and predictands.

        Returns
        -------
        tuple
            ``(H_x, W_x, H_y, W_y)`` of the reference source.
        """
        return self.reference.get_spatial_dims()

    def get_num_gridpoints(self) -> tuple[int, int]:
        """
        Return the number of gridpoints of predictors and predictands.

        Returns
        -------
        tuple
            ``(G_x, G_y)`` of the reference source.
        """
        return self.reference.get_num_gridpoints()

    def get_operator_info(self, predictands: bool = False) -> dict | None:
        """
        Return the operator configuration of predictors or predictands.

        Parameters
        ----------
        predictands : bool, optional
            Whether to return the predictand configuration. By default False.

        Returns
        -------
        dict or None
            Operator configuration of the reference source.
        """
        return self.reference.get_operator_info(predictands=predictands)

    def get_forcings_info(self) -> tuple:
        """
        Return the forcing variables, their indices and their operators.

        Returns
        -------
        tuple
            ``(vars_f, idx_vars_f, None, operator_f)`` of the reference source.
        """
        return self.reference.get_forcings_info()

    def get_target_samples(self) -> xr.Dataset:
        """
        Return the predictands of the reference source, used as ground truth
        for the monitoring diagnostics.

        Returns
        -------
        xr.Dataset
            Predictands of all target dates of the reference source.

        Notes
        -----
        Only the reference source is used: the monitoring predictions come
        from a downscaler pointed at a single predictor store
        (``trainer._setup_monitor_inputs``), so pooled targets would include
        simulations the prediction never saw.
        """
        return self.reference.get_target_samples()

    @staticmethod
    def _check_consistency(datasets: list, names: list[str]) -> None:
        """
        Refuse to pool sources that disagree on grid, channels or lags.

        Parameters
        ----------
        datasets : list
            One ``PyDataset`` per source.

        names : list of str
            Source names, aligned with ``datasets``.

        Raises
        ------
        ValueError
            If an attribute of ``_MUST_MATCH`` differs from the first source.

        Notes
        -----
        The metadata (and therefore the input shape of the model, the output
        coordinates and the checkpoint) is taken from the first source, so a
        mismatch would either fail later with an opaque shape error or, for a
        different variable order with matching shapes, train on scrambled
        channels.
        """
        ref = datasets[0]
        for name, ds in zip(names[1:], datasets[1:]):
            for attr in _MUST_MATCH:
                got, expected = getattr(ds, attr, None), getattr(ref, attr, None)
                if got != expected:
                    raise ValueError(
                        f"Source '{name}' disagrees with '{names[0]}' on "
                        f"{attr}: {got!r} vs {expected!r}. Every pooled source "
                        "must share the same grid, variables (in the same "
                        "order) and lag configuration."
                    )

    @staticmethod
    def _resolve_normalizer_info(*args, **kwargs) -> dict | None:
        """
        Forward to ``PyDataset._resolve_normalizer_info``, which the trainer
        calls on the dataset object.

        Parameters
        ----------
        *args
            Positional arguments of ``PyDataset._resolve_normalizer_info``.

        **kwargs
            Keyword arguments of ``PyDataset._resolve_normalizer_info``.

        Returns
        -------
        dict or None
            Resolved normalizer information.
        """
        return PyDataset._resolve_normalizer_info(*args, **kwargs)
