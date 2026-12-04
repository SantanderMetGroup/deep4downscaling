# SPDX-License-Identifier: MIT

"""
Training-time metrics, configured in ``model_info.training_params.metrics``.

Unlike ``utils/diagnostics.py`` (xarray, physical units, post-hoc), these are
torch streaming metrics computed every epoch in the model's normalized space,
from eval-mode passes over the validation set and/or a fixed training subset.
They are logged and can constrain which epoch becomes ``<name>_best.pt``::

    metrics:
      monitor:                         # registry name -> kwargs
        residual_gap: {variables: [tasmax, pr]}
      constraints:                     # "<metric>_<var>" -> {min, max}
        residual_gap_pr: {max: 1.25}
      constraint_patience: 5           # stop after N consecutive violating epochs
      train_subset_size: null          # null = number of validation samples

Adding a metric = one ``StreamingMetric`` subclass + one ``METRICS`` entry.

Author: Jorge Baño-Medina
"""

import torch

from deep4downscaling.utils.distributed import all_reduce_sum


class StreamingMetric:
    """
    Base class of the streaming metrics: accumulate over eval batches
    (``update``), then reduce (``compute``).

    Parameters
    ----------
    vars_y : list[str]
        Names of the predictand variables, in channel order.

    variables : list[str], optional
        Subset of ``vars_y`` to evaluate. If not provided, all the predictands
        are evaluated.

    Raises
    ------
    ValueError
        If any of ``variables`` is not in ``vars_y``.
    """

    # Eval passes the metric needs: "train" (fixed training subset) and/or "validation".
    splits = ("validation",)

    def __init__(self, vars_y: list[str], variables: list[str] | None = None) -> None:
        unknown = [v for v in (variables or []) if v not in vars_y]
        if unknown:
            raise ValueError(
                f"[metrics] {type(self).__name__}: unknown variables {unknown} "
                f"(predictands: {vars_y})"
            )
        self.variables = list(variables or vars_y)
        self.channels = [vars_y.index(v) for v in self.variables]

    def reset(self) -> None:
        """Clear the accumulated state before a new epoch."""
        raise NotImplementedError

    def update(
        self, split: str, prediction: torch.Tensor, target: torch.Tensor
    ) -> None:
        """
        Accumulate one batch.

        Parameters
        ----------
        split : str
            Eval pass the batch comes from (``"train"`` or ``"validation"``).

        prediction : torch.Tensor
            Normalized prediction of shape (B, C, H, W).

        target : torch.Tensor
            Normalized target of shape (B, C, H, W).
        """
        raise NotImplementedError

    def compute(self) -> dict[str, float]:
        """
        Reduce the accumulated state across DDP ranks.

        Returns
        -------
        dict[str, float]
            Metric values by name.
        """
        raise NotImplementedError

    def summary(self, values: dict[str, float]) -> str:
        """
        Short text for the per-epoch log line.

        Parameters
        ----------
        values : dict[str, float]
            Metric values, as returned by ``compute``.

        Returns
        -------
        str
            The summary text. Empty by default.
        """
        return ""


class ResidualGap(StreamingMetric):
    """
    std(target - prediction) on validation / on the training subset, per variable.

    Pooled over samples and grid points, as the ``std`` of the ResDiff residual
    cache: a gap g means a ResDiff trained on this regressor's in-sample residuals
    generates ~1/g of the residual amplitude unseen data needs.

    Parameters
    ----------
    vars_y : list[str]
        Names of the predictand variables, in channel order.

    variables : list[str], optional
        Subset of ``vars_y`` to evaluate. If not provided, all the predictands
        are evaluated.
    """

    splits = ("train", "validation")

    def reset(self) -> None:
        """Clear the accumulated sums of every split."""
        self._acc = {}

    def update(
        self, split: str, prediction: torch.Tensor, target: torch.Tensor
    ) -> None:
        """
        Accumulate the sum, the sum of squares and the count of the finite
        residuals of one batch, per variable.

        Parameters
        ----------
        split : str
            Eval pass the batch comes from (``"train"`` or ``"validation"``).

        prediction : torch.Tensor
            Normalized prediction of shape (B, C, H, W).

        target : torch.Tensor
            Normalized target of shape (B, C, H, W).
        """
        r = (target - prediction).float()[:, self.channels]
        # (B, C, H, W) -> (C, B * H * W)
        r = r.transpose(0, 1).reshape(len(self.channels), -1)
        mask = torch.isfinite(r)
        r = torch.where(mask, r, torch.zeros_like(r))
        stats = torch.stack([r.sum(1), (r * r).sum(1), mask.sum(1).to(r.dtype)])
        stats = stats.double()
        self._acc[split] = self._acc[split] + stats if split in self._acc else stats

    def compute(self) -> dict[str, float]:
        """
        Compute the residual std of each split and the gap (validation std over
        train std) per variable, reduced across DDP ranks.

        Returns
        -------
        dict[str, float]
            ``res_std_train_<var>``, ``res_std_val_<var>`` and
            ``residual_gap_<var>`` for every variable. The gap is ``inf`` when
            the train std is 0.

        Raises
        ------
        RuntimeError
            If a split received no batches.
        """
        std = {}
        for split in self.splits:
            if split not in self._acc:
                raise RuntimeError(
                    f"[metrics] residual_gap: no batches for split '{split}'"
                )
            s, ss, n = all_reduce_sum(self._acc[split].clone())
            std[split] = torch.sqrt(torch.clamp(ss / n - (s / n) ** 2, min=0.0))
        out = {}
        for i, v in enumerate(self.variables):
            tr, va = float(std["train"][i]), float(std["validation"][i])
            out[f"res_std_train_{v}"] = tr
            out[f"res_std_val_{v}"] = va
            out[f"residual_gap_{v}"] = va / tr if tr > 0 else float("inf")
        return out

    def summary(self, values: dict[str, float]) -> str:
        """
        Gap per variable for the per-epoch log line.

        Parameters
        ----------
        values : dict[str, float]
            Metric values, as returned by ``compute``.

        Returns
        -------
        str
            Text such as ``"gap tasmax 1.02 pr 1.31"``.
        """
        return "gap " + " ".join(
            f"{v} {values[f'residual_gap_{v}']:.2f}" for v in self.variables
        )


METRICS = {
    "residual_gap": ResidualGap,
}


def build_metrics(monitor_cfg: dict | None, vars_y: list[str]) -> list[StreamingMetric]:
    """
    Instantiate the metrics listed in ``metrics.monitor``.

    Parameters
    ----------
    monitor_cfg : dict or None
        Mapping from metric name (a key of ``METRICS``) to its keyword
        arguments (or None). If None, no metric is built.

    vars_y : list[str]
        Names of the predictand variables, in channel order.

    Returns
    -------
    list[StreamingMetric]
        The instantiated metrics.

    Raises
    ------
    ValueError
        If a metric name is not in ``METRICS``.
    """
    built = []
    for name, kwargs in (monitor_cfg or {}).items():
        if name not in METRICS:
            raise ValueError(
                f"[metrics] unknown metric '{name}'; available: {sorted(METRICS)}"
            )
        built.append(METRICS[name](vars_y, **(kwargs or {})))
    return built


def summarize(metrics: list[StreamingMetric], values: dict[str, float]) -> str:
    """
    Join the log-line summaries of the metrics.

    Parameters
    ----------
    metrics : list[StreamingMetric]
        The monitored metrics.

    values : dict[str, float]
        Metric values of all the metrics.

    Returns
    -------
    str
        The non-empty summaries joined by ``" | "``.
    """
    return " | ".join(s for s in (m.summary(values) for m in metrics) if s)


def check_constraints(
    values: dict[str, float], constraints: dict | None
) -> tuple[bool, list[str]]:
    """
    Check the metric values against their configured bounds.

    Parameters
    ----------
    values : dict[str, float]
        Metric values of all the monitored metrics.

    constraints : dict or None
        Mapping ``{"<key>": {"min": a, "max": b}}``. Either bound may be
        omitted. If None, there are no constraints.

    Returns
    -------
    bool
        True if no constraint is violated.

    list[str]
        Keys of the violated constraints.

    Raises
    ------
    KeyError
        If a constrained key is not produced by any monitored metric.
    """
    violated = []
    for key, bounds in (constraints or {}).items():
        if key not in values:
            raise KeyError(
                f"[metrics] constraint '{key}' is not produced by any monitored "
                f"metric ({sorted(values)})"
            )
        v = values[key]
        lo, hi = (bounds or {}).get("min"), (bounds or {}).get("max")
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            violated.append(key)
    return not violated, violated
