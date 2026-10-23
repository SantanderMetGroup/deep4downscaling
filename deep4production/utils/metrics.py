"""
Training-time metrics, configured in ``model_info.training_params.metrics``.

Unlike ``utils/diagnostics.py`` (xarray, physical units, post-hoc), these are
torch streaming metrics computed every epoch in the model's NORMALIZED space,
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
"""

import torch

from deep4production.utils.distributed import all_reduce_sum


# =========================================================================
class StreamingMetric:
    """Accumulate over eval batches (``update``), then reduce (``compute``)."""

    # Eval passes the metric needs: "train" (fixed training subset) and/or "validation".
    splits = ("validation",)

    def __init__(self, vars_y, variables=None):
        unknown = [v for v in (variables or []) if v not in vars_y]
        if unknown:
            raise ValueError(f"[metrics] {type(self).__name__}: unknown variables {unknown} (predictands: {vars_y})")
        self.variables = list(variables or vars_y)
        self.channels = [vars_y.index(v) for v in self.variables]

    def reset(self):
        raise NotImplementedError

    def update(self, split, prediction, target):
        """``prediction`` / ``target``: normalized (B, C, H, W) tensors."""
        raise NotImplementedError

    def compute(self):
        """Return ``{name: float}``, reduced across DDP ranks."""
        raise NotImplementedError

    def summary(self, values):
        """Short text for the per-epoch log line."""
        return ""


# =========================================================================
class ResidualGap(StreamingMetric):
    """
    std(target - prediction) on validation / on the training subset, per variable.

    Pooled over samples and grid points, as the ``std`` of the ResDiff residual
    cache: a gap g means a ResDiff trained on this regressor's in-sample residuals
    generates ~1/g of the residual amplitude unseen data needs.
    """

    splits = ("train", "validation")

    def reset(self):
        self._acc = {}

    def update(self, split, prediction, target):
        r = (target - prediction).float()[:, self.channels]
        r = r.transpose(0, 1).reshape(len(self.channels), -1)
        mask = torch.isfinite(r)
        r = torch.where(mask, r, torch.zeros_like(r))
        stats = torch.stack([r.sum(1), (r * r).sum(1), mask.sum(1).to(r.dtype)])
        stats = stats.double()
        self._acc[split] = self._acc[split] + stats if split in self._acc else stats

    def compute(self):
        std = {}
        for split in self.splits:
            if split not in self._acc:
                raise RuntimeError(f"[metrics] residual_gap: no batches for split '{split}'")
            s, ss, n = all_reduce_sum(self._acc[split].clone())
            std[split] = torch.sqrt(torch.clamp(ss / n - (s / n) ** 2, min=0.0))
        out = {}
        for i, v in enumerate(self.variables):
            tr, va = float(std["train"][i]), float(std["validation"][i])
            out[f"res_std_train_{v}"] = tr
            out[f"res_std_val_{v}"] = va
            out[f"residual_gap_{v}"] = va / tr if tr > 0 else float("inf")
        return out

    def summary(self, values):
        return "gap " + " ".join(f"{v} {values[f'residual_gap_{v}']:.2f}" for v in self.variables)


# =========================================================================
METRICS = {
    "residual_gap": ResidualGap,
}


def build_metrics(monitor_cfg, vars_y):
    """Instantiate the metrics listed in ``metrics.monitor`` (name -> kwargs)."""
    built = []
    for name, kwargs in (monitor_cfg or {}).items():
        if name not in METRICS:
            raise ValueError(f"[metrics] unknown metric '{name}'; available: {sorted(METRICS)}")
        built.append(METRICS[name](vars_y, **(kwargs or {})))
    return built


def summarize(metrics, values):
    """Join the metrics' log-line summaries."""
    return " | ".join(s for s in (m.summary(values) for m in metrics) if s)


def check_constraints(values, constraints):
    """
    ``(ok, violated)`` for ``constraints`` = {"<key>": {"min": a, "max": b}}.
    Raises if a constrained key is not produced by any monitored metric.
    """
    violated = []
    for key, bounds in (constraints or {}).items():
        if key not in values:
            raise KeyError(f"[metrics] constraint '{key}' is not produced by any monitored metric ({sorted(values)})")
        v = values[key]
        lo, hi = (bounds or {}).get("min"), (bounds or {}).get("max")
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            violated.append(key)
    return not violated, violated
