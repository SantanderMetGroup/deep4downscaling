# SPDX-License-Identifier: MIT

"""
Output formatting functions applied to the predictions before saving them.

They are referenced by name from the inference recipes
(``saving_info.formatting.name``, e.g. ``cordex_ml``).

Author: Jorge Baño-Medina
"""

import xarray as xr


def cordex_ml(ds: xr.Dataset, attributes_dict: dict) -> xr.Dataset:
    """
    Set the CORDEX ESD global attributes on a dataset.

    The attributes follow the CORDEX experiment design for statistical
    downscaling of CMIP6:
    https://cordex.org/wp-content/uploads/2024/04/Second-order-draft-CORDEX-experiment-design-for-statistical-downscaling-of-CMIP6.pdf

    All existing global attributes are removed and replaced by the ones in
    ``attributes_dict``.

    Parameters
    ----------
    ds : xr.Dataset
        The dataset to format. It is not modified (a copy is returned).

    attributes_dict : dict
        Attributes to set. Expected keys:

        - ``project_id``: should be ``"CORDEX"``.
        - ``activity_id``: should be ``"ML-Benchmark"``.
        - ``source_type``: should be ``"ESD-Combined"``.
        - ``esd_method_id``: short identifier of the ESD method.
        - ``esd_method_version``: version of the ESD method.
        - ``esd_method_description``: free text describing the ESD method.
        - ``training_methodology``: free text describing the training
          methodology and data.
        - ``training_methodology_id``: short identifier of the training
          configuration (no dashes).
        - ``training_experiment``: experiment used to train the model.
        - ``evaluation_experiment``: experiment used to evaluate the model.
        - ``probabilistic_output``: ``"yes"`` for probabilistic methods. A
          boolean is converted to its string representation.
        - ``realization_generation_id``: ``"rM"`` for a single realization
          (e.g. ``"r1"``) or ``"ensemble"`` for an ensemble of realizations.
        - ``institution_id``: institution identifier.
        - ``further_info_url``: URL for further information (e.g. publication
          or repository).
        - ``source_id``: full source identifier
          (``esd_method_id-esd_version-training_methodology_id-realization_generation_id``).

    Returns
    -------
    xr.Dataset
        Copy of ``ds`` with the new global attributes.

    Notes
    -----
    If ``source_id`` is missing and ``esd_method_id``, ``training_methodology_id``
    and ``esd_version`` are present, ``source_id`` is built from them and
    ``realization_generation_id``. A boolean ``probabilistic_output`` is
    converted in place in ``attributes_dict``.
    """
    if isinstance(attributes_dict.get("probabilistic_output"), bool):
        attributes_dict["probabilistic_output"] = str(
            attributes_dict["probabilistic_output"]
        )

    ds_copy = ds.copy()
    ds_copy.attrs.clear()
    for key, value in attributes_dict.items():
        ds_copy.attrs[key] = value

    if (
        "source_id" not in attributes_dict
        and "esd_method_id" in attributes_dict
        and "training_methodology_id" in attributes_dict
        and "esd_version" in attributes_dict
    ):
        ds_copy.attrs["source_id"] = (
            f"{attributes_dict['esd_method_id']}-{attributes_dict['esd_version']}-{attributes_dict['training_methodology_id']}-{attributes_dict['realization_generation_id']}"
        )

    return ds_copy
