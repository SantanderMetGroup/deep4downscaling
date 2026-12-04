# SPDX-License-Identifier: MIT

"""
Learning-rate lambdas for ``torch.optim.lr_scheduler.LambdaLR``.

The trainer (``deep4downscaling.core.trainers.trainer``) reads the
``model_info.training_params.scheduler_params`` block of the recipe:

- ``type``: name of the scheduler class in ``torch.optim.lr_scheduler``
  (the module is fixed).
- ``kwargs``: keyword arguments. For ``LambdaLR`` they are frozen into the
  lambda with ``functools.partial``; for any other scheduler they are passed to
  its constructor.
- ``lr_lambda``: only for ``type: LambdaLR`` (required there), name of a function
  in this module.

Example::

    model_info:
      training_params:
        scheduler_params:
          type: LambdaLR
          lr_lambda: rampup_expdecay
          kwargs:
            base_lr: 0.0002   # same value as optimizer_params.lr
            rampup_steps: 5000
            decay_rate: 1.0
            decay_interval: 1
            terminal_value: 1.0e-6

The trainer calls ``scheduler.step()`` after every optimizer step, so the lambdas
receive the number of optimizer steps taken.

Author: Jorge Baño-Medina
"""


def rampup_expdecay(
    step: int,
    base_lr: float = 1e-3,
    rampup_steps: int = 1000,
    decay_rate: float = 0.999,
    decay_interval: int = 50,
    terminal_value: float = 1e-6,
) -> float:
    """
    Learning-rate multiplier with a linear ramp-up followed by exponential decay.

    During the first ``rampup_steps`` steps the learning rate grows linearly from 0
    to ``base_lr``. Afterwards it is
    ``base_lr * decay_rate ** ((step - rampup_steps) / decay_interval)``, with a
    lower bound of ``terminal_value``. The function returns that learning rate
    divided by ``base_lr``, as ``LambdaLR`` expects a multiplier.

    Parameters
    ----------
    step : int
        Current step, passed by ``LambdaLR``.

    base_lr : float, optional
        Peak learning rate. It should equal the learning rate of the optimizer,
        since ``LambdaLR`` multiplies the optimizer's initial learning rate by the
        returned value. By default 1e-3.

    rampup_steps : int, optional
        Number of steps of the linear ramp-up. By default 1000.

    decay_rate : float, optional
        Decay factor applied every ``decay_interval`` steps (continuously). 1.0
        keeps the learning rate constant after the ramp-up. By default 0.999.

    decay_interval : int, optional
        Number of steps over which the learning rate is multiplied by
        ``decay_rate``. Values below 1 are treated as 1. By default 50.

    terminal_value : float, optional
        Minimum learning rate (absolute, not relative to ``base_lr``) after the
        ramp-up. By default 1e-6.

    Returns
    -------
    float
        Multiplier of the optimizer's initial learning rate.
    """
    if step < rampup_steps:
        lr = base_lr * (step / rampup_steps)
    else:
        decay_progress = (step - rampup_steps) / max(1, decay_interval)
        lr = base_lr * (decay_rate**decay_progress)
        lr = max(lr, float(terminal_value))
    return lr / base_lr
