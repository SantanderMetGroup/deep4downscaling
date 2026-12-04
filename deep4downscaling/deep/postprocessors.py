# SPDX-License-Identifier: MIT

"""
Postprocessing functions that turn the raw model output into predictions.

The downscaler selects one of them from the loss used in training: Bernoulli-Gamma
and Gaussian NLL models output distribution parameters, from which a prediction is
sampled (NumPy arrays, on the CPU); other models output the prediction directly.
``expected_value`` maps the output of a distributional model to the mean of the
predicted distribution, on torch tensors, for use during training.

Author: Jorge Baño-Medina
"""

import numpy as np
import torch


def standard(array: np.ndarray) -> np.ndarray:
    """
    Return the model output unchanged.

    Parameters
    ----------
    array : np.ndarray
        Model output.

    Returns
    -------
    np.ndarray
        The same array.
    """
    return array


def from_bergamma_to_pred(
    array: np.ndarray,
    threshold: float | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Sample precipitation from the output of a Bernoulli-Gamma model.

    Occurrence is sampled from a Bernoulli distribution with probability ``p``
    and the amount from a Gamma distribution, shifted by ``threshold``.

    Parameters
    ----------
    array : np.ndarray
        Model output of shape ``(B, 1, 3, GP)`` holding, along axis 2, ``p``,
        ``log(shape)`` and ``log(scale)``.

    threshold : float, optional
        Wet-day threshold added to the sampled amount, the ``threshold`` of the
        ``NLLBerGammaLoss`` the model was trained with. By default None (no
        shift, as the loss does not shift the target without a threshold).

    rng : np.random.Generator, optional
        Generator to draw the random numbers from. By default None (NumPy's
        global random state).

    Returns
    -------
    np.ndarray
        Sampled precipitation of shape ``(B, 1, GP)``: occurrence times amount,
        with the channel axis of the single predictand.

    Raises
    ------
    ValueError
        If axis 2 of ``array`` does not hold the three parameters.

    Notes
    -----
    The uniform numbers for the occurrence are drawn before the Gamma amounts,
    with the same shapes whether ``rng`` is given or not.
    """
    if array.ndim != 4 or array.shape[2] != 3:
        raise ValueError(
            "Expected the Bernoulli-Gamma parameters (p, log_shape, log_scale) "
            f"along axis 2 of (B, 1, 3, GP), got an array of shape {array.shape}."
        )
    # np.random exposes the global state with the same methods as a Generator.
    random_source = np.random if rng is None else rng

    # Each parameter: (B, 1, 3, GP) -> (B, 1, GP)
    p = array[:, :, 0, :]
    shape = np.exp(array[:, :, 1, :])
    scale = np.exp(array[:, :, 2, :])

    p_random = random_source.uniform(0, 1, p.shape)
    ocurrence = (p >= p_random) * 1

    amount = random_source.gamma(shape=shape, scale=scale)
    if threshold is not None:
        amount = amount + threshold

    return ocurrence * amount


def from_gaussian_to_pred(
    array: np.ndarray, rng: np.random.Generator | None = None
) -> np.ndarray:
    """
    Sample from the output of a Gaussian model.

    Parameters
    ----------
    array : np.ndarray
        Model output of shape ``(B, V, 2, GP)`` holding, along axis 2, the mean
        and the log-variance of each predictand (the layout of the models and of
        ``NLLGaussianLoss``).

    rng : np.random.Generator, optional
        Generator to draw the random numbers from. By default None (NumPy's
        global random state).

    Returns
    -------
    np.ndarray
        Sample of shape ``(B, V, GP)``.

    Raises
    ------
    ValueError
        If axis 2 of ``array`` does not hold the two parameters.
    """
    if array.ndim < 3 or array.shape[2] != 2:
        raise ValueError(
            "Expected the Gaussian parameters (mean, log_var) along axis 2, "
            f"got an array of shape {array.shape}."
        )
    # np.random exposes the global state with the same methods as a Generator.
    random_source = np.random if rng is None else rng

    mean = array[:, :, 0, ...]
    log_var = array[:, :, 1, ...]
    s_dev = np.exp(log_var) ** (1 / 2)

    return random_source.normal(loc=mean, scale=s_dev)


def expected_value(
    output: torch.Tensor, loss_name: str | None, threshold: float | None = None
) -> torch.Tensor:
    """
    Mean of the distribution predicted by a distributional model.

    For models trained with ``NLLGaussianLoss`` or ``NLLBerGammaLoss`` the
    output holds distribution parameters; this function returns the expected
    value of the predictand under them, in the space the model was trained in
    (normalized, when there is a predictand normalizer). The output of any
    other model is returned unchanged.

    Parameters
    ----------
    output : torch.Tensor
        Model output. For ``NLLGaussianLoss``, ``(B, V, 2, GP)`` with the mean
        and the log-variance along axis 2. For ``NLLBerGammaLoss``,
        ``(B, 1, 3, GP)`` with ``p`` (a probability, after the sigmoid of the
        model), ``log(shape)`` and ``log(scale)`` along axis 2.

    loss_name : str or None
        Name of the training loss (``loss_params["name"]``).

    threshold : float, optional
        Wet-day threshold of ``NLLBerGammaLoss``, added to the mean amount of
        wet days. Ignored for other losses. By default None (no shift).

    Returns
    -------
    torch.Tensor
        ``(B, V, GP)`` mean for ``NLLGaussianLoss``; ``(B, 1, GP)``
        ``p * (shape * scale + threshold)`` for ``NLLBerGammaLoss``; ``output``
        itself for any other loss.

    Raises
    ------
    ValueError
        If ``output`` does not have the parameter layout of the given loss.

    Notes
    -----
    It works on the device and keeps the graph, so it can be used inside the
    training loop. For ``NLLBerGammaLoss`` the parameters are cast to float32
    with ``.float()`` before ``exp``, so the result is float32 also under
    autocast; the Gaussian mean keeps the dtype of ``output``. Dry days
    contribute zero, so the mean is the probability of a wet day times the
    mean wet amount (the Gamma mean, ``shape * scale``, shifted by the
    threshold).
    """
    if loss_name == "NLLGaussianLoss":
        if output.ndim < 3 or output.shape[2] != 2:
            raise ValueError(
                "Expected the Gaussian parameters (mean, log_var) along axis 2, "
                f"got a tensor of shape {tuple(output.shape)}."
            )
        # (B, V, 2, GP) -> (B, V, GP)
        return output[:, :, 0]

    if loss_name == "NLLBerGammaLoss":
        if output.ndim != 4 or output.shape[2] != 3:
            raise ValueError(
                "Expected the Bernoulli-Gamma parameters (p, log_shape, log_scale) "
                f"along axis 2 of (B, 1, 3, GP), got a tensor of shape {tuple(output.shape)}."
            )
        # Each parameter: (B, 1, 3, GP) -> (B, 1, GP)
        p = output[:, :, 0].float()
        shape = torch.exp(output[:, :, 1].float())
        scale = torch.exp(output[:, :, 2].float())

        amount = shape * scale
        if threshold is not None:
            amount = amount + threshold

        return p * amount

    return output
