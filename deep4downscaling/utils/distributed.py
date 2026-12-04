# SPDX-License-Identifier: MIT

"""
SLURM-aware DistributedDataParallel (DDP) helpers for deep4downscaling.

Reads launcher env vars (SLURM first, torchrun fallback) and initializes
``torch.distributed``. Provides small helpers for rank queries, all-reduce
of loss tensors, and unwrapping ``DistributedDataParallel`` modules.

Typical recipe ``hardware`` block::

    hardware:
      num_nodes: 4
      gpus_per_node: 4

Launch (SLURM)::

    srun --nodes=4 --ntasks-per-node=4 --gres=gpu:4 d4d-train recipe.yaml

When ``num_nodes * gpus_per_node <= 1`` initialization is skipped and the
trainer runs in plain single-process mode (CPU or single GPU).

Author: Jorge Baño-Medina
"""

import logging
import os
import socket
import subprocess

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


def init_distributed(hardware: dict | None = None) -> dict:
    """
    Initialize ``torch.distributed`` based on the recipe ``hardware`` block.

    Parameters
    ----------
    hardware : dict, optional
        ``{"num_nodes": int, "gpus_per_node": int, "master_port": int}``.
        Missing keys default to 1 (no DDP) and 29500 respectively.

    Returns
    -------
    dict
        ``{rank, local_rank, world_size, device, distributed, num_nodes,
        gpus_per_node}``, usable by the trainer regardless of whether DDP
        was actually started.

    Raises
    ------
    RuntimeError
        If several workers are requested but no launcher env vars are set, if
        CUDA is not available, or if ``local_rank`` exceeds the visible devices.
    """
    hardware = hardware or {}
    num_nodes = int(hardware.get("num_nodes", 1))
    gpus_per_node = int(hardware.get("gpus_per_node", 1))
    world_expected = max(1, num_nodes * gpus_per_node)

    if world_expected <= 1:
        return {
            "rank": 0,
            "local_rank": 0,
            "world_size": 1,
            "device": _single_process_device(),
            "distributed": False,
            "num_nodes": num_nodes,
            "gpus_per_node": gpus_per_node,
        }

    rank, local_rank, world_size = _read_launcher_env(
        hardware, world_expected, num_nodes, gpus_per_node
    )

    if world_size != world_expected:
        logger.warning(
            "Launcher world_size=%d differs from recipe hardware "
            "(num_nodes=%d x gpus_per_node=%d = %d). Using launcher value.",
            world_size,
            num_nodes,
            gpus_per_node,
            world_expected,
        )

    _bind_local_gpu(local_rank)
    backend = "nccl"
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)

    if rank == 0:
        logger.info(
            "DDP initialized: backend=%s world_size=%d (num_nodes=%d x "
            "gpus_per_node=%d) MASTER_ADDR=%s MASTER_PORT=%s",
            backend,
            world_size,
            num_nodes,
            gpus_per_node,
            os.environ.get("MASTER_ADDR"),
            os.environ.get("MASTER_PORT"),
        )

    return {
        "rank": rank,
        "local_rank": local_rank,
        "world_size": world_size,
        "device": _rank_device(local_rank),
        "distributed": True,
        "num_nodes": num_nodes,
        "gpus_per_node": gpus_per_node,
    }


def cleanup_distributed() -> None:
    """Destroy the process group if one was created. Idempotent."""
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def is_distributed() -> bool:
    """
    Whether a ``torch.distributed`` process group is active.

    Returns
    -------
    bool
        True if ``torch.distributed`` is available and initialized.
    """
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    """
    Global rank of the current process.

    Returns
    -------
    int
        Rank of the process, or 0 outside DDP.
    """
    return dist.get_rank() if is_distributed() else 0


def get_world_size() -> int:
    """
    Number of processes in the process group.

    Returns
    -------
    int
        World size, or 1 outside DDP.
    """
    return dist.get_world_size() if is_distributed() else 1


def is_main_process() -> bool:
    """
    Whether the current process is rank 0.

    Returns
    -------
    bool
        True on rank 0 (always True outside DDP).
    """
    return get_rank() == 0


def barrier() -> None:
    """Block until all ranks arrive. No-op outside DDP."""
    if is_distributed():
        dist.barrier()


def all_reduce_mean(tensor: torch.Tensor) -> torch.Tensor:
    """
    All-reduce a scalar/loss tensor across ranks and divide by the world size.

    Parameters
    ----------
    tensor : torch.Tensor
        Tensor to reduce. It is modified in place.

    Returns
    -------
    torch.Tensor
        The same tensor, averaged over ranks. Unchanged outside DDP.
    """
    if not is_distributed():
        return tensor
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    tensor /= dist.get_world_size()
    return tensor


def all_reduce_sum(tensor: torch.Tensor) -> torch.Tensor:
    """
    All-reduce a tensor across ranks by summation (e.g. metric accumulators).

    Parameters
    ----------
    tensor : torch.Tensor
        Tensor to reduce. It is modified in place.

    Returns
    -------
    torch.Tensor
        The same tensor, summed over ranks. Unchanged outside DDP.
    """
    if not is_distributed():
        return tensor
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """
    Remove the ``torch.compile`` and/or DDP wrappers of a model.

    Parameters
    ----------
    model : torch.nn.Module
        Possibly wrapped model.

    Returns
    -------
    torch.nn.Module
        The underlying module (or the model itself if it is not wrapped).
    """
    while True:
        if isinstance(model, torch.nn.parallel.DistributedDataParallel):
            model = model.module
        elif hasattr(model, "_orig_mod"):  # torch.compile OptimizedModule
            model = model._orig_mod
        else:
            return model


def silence_non_main_ranks() -> None:
    """
    Set the ``deep4downscaling`` logger to ERROR on non-zero ranks.

    Keeps SLURM logs readable. Call once after :func:`init_distributed`.
    """
    if is_distributed() and not is_main_process():
        logging.getLogger("deep4downscaling").setLevel(logging.ERROR)


def _single_process_device() -> str:
    """
    Device of a single-process (non-DDP) run.

    Returns
    -------
    str
        ``"cuda"`` if CUDA is available, ``"cpu"`` otherwise.
    """
    return "cuda" if torch.cuda.is_available() else "cpu"


def _rank_device(local_rank: int) -> str:
    """
    CUDA device bound to a DDP rank.

    Parameters
    ----------
    local_rank : int
        Rank of the process within its node.

    Returns
    -------
    str
        ``"cuda:<local_rank>"``.
    """
    return f"cuda:{local_rank}"


def _read_launcher_env(
    hardware: dict, world_expected: int, num_nodes: int, gpus_per_node: int
) -> tuple[int, int, int]:
    """
    Read rank, local rank and world size from the launcher env vars.

    SLURM variables are used first, then torchrun ones. Under SLURM,
    ``MASTER_ADDR`` and ``MASTER_PORT`` are set if missing.

    Parameters
    ----------
    hardware : dict
        Recipe ``hardware`` block (``master_port`` is read from it).

    world_expected : int
        World size requested by the recipe, used when ``SLURM_NTASKS`` is unset.

    num_nodes : int
        Number of nodes requested by the recipe (for the error message).

    gpus_per_node : int
        GPUs per node requested by the recipe (for the error message).

    Returns
    -------
    tuple[int, int, int]
        ``(rank, local_rank, world_size)``.

    Raises
    ------
    RuntimeError
        If neither SLURM nor torchrun env vars are set.
    """
    if "SLURM_PROCID" in os.environ:
        rank = int(os.environ["SLURM_PROCID"])
        local_rank = int(os.environ.get("SLURM_LOCALID", 0))
        world_size = int(os.environ.get("SLURM_NTASKS", world_expected))
        if "MASTER_ADDR" not in os.environ:
            os.environ["MASTER_ADDR"] = _resolve_master_addr_from_slurm()
        os.environ.setdefault("MASTER_PORT", str(hardware.get("master_port", 29500)))
        return rank, local_rank, world_size
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        world_size = int(os.environ["WORLD_SIZE"])
        return rank, local_rank, world_size
    raise RuntimeError(
        f"hardware requested {world_expected} workers "
        f"(num_nodes={num_nodes} x gpus_per_node={gpus_per_node}) but no "
        "launcher env vars are set. Launch via `srun` (SLURM) or "
        "`torchrun` so SLURM_PROCID or RANK is defined."
    )


def _bind_local_gpu(local_rank: int) -> None:
    """
    Bind the current process to its local CUDA device.

    Parameters
    ----------
    local_rank : int
        Rank of the process within its node.

    Raises
    ------
    RuntimeError
        If CUDA is not available or ``local_rank`` exceeds the visible devices.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("DDP requires CUDA but torch.cuda.is_available() is False.")
    if local_rank >= torch.cuda.device_count():
        raise RuntimeError(
            f"local_rank={local_rank} but only "
            f"{torch.cuda.device_count()} CUDA devices visible on this node."
        )
    torch.cuda.set_device(local_rank)


def _resolve_master_addr_from_slurm() -> str:
    """
    Pick the first host in ``SLURM_NODELIST`` as the rendezvous address.

    Returns
    -------
    str
        First hostname expanded by ``scontrol show hostnames``, or the local
        hostname if the node list is empty or ``scontrol`` fails.
    """
    nodelist = os.environ.get("SLURM_NODELIST", "")
    if not nodelist:
        return socket.gethostname()
    try:
        hostnames = subprocess.check_output(
            ["scontrol", "show", "hostnames", nodelist], text=True
        ).splitlines()
        return hostnames[0] if hostnames else socket.gethostname()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return socket.gethostname()
