import logging
import os
import atexit

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler

log = logging.getLogger(__name__)


def _get_cfg_value(cfg, name, default=None):
    return getattr(cfg, name, default) if cfg is not None else default


def _as_bool(value, default=False):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def init_distributed(distributed_cfg=None):
    """Initialize torch.distributed from torchrun environment variables."""
    enabled = _as_bool(_get_cfg_value(distributed_cfg, "enabled", False))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    if not enabled and world_size <= 1:
        return {
            "enabled": False,
            "rank": 0,
            "local_rank": 0,
            "world_size": 1,
            "device": _get_cfg_value(distributed_cfg, "device", None),
        }

    if not dist.is_available():
        raise RuntimeError("torch.distributed is not available in this PyTorch build.")
    if not torch.cuda.is_available():
        raise RuntimeError("DDP is enabled but CUDA is not available.")

    backend = _get_cfg_value(distributed_cfg, "backend", "nccl")
    init_method = _get_cfg_value(distributed_cfg, "init_method", "env://")
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    visible_devices = torch.cuda.device_count()

    if local_rank >= visible_devices:
        cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")
        raise RuntimeError(
            "DDP local_rank is larger than the number of visible CUDA devices. "
            f"local_rank={local_rank}, visible CUDA devices={visible_devices}, "
            f"world_size={world_size}, CUDA_VISIBLE_DEVICES={cuda_visible_devices}. "
            "Make sure Slurm reserves at least as many GPUs as torchrun "
            "--nproc_per_node, or reduce --nproc_per_node."
        )

    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group(
            backend=backend,
            init_method=init_method,
            rank=rank,
            world_size=world_size,
        )
        atexit.register(cleanup_distributed)

    log.info(
        "[DDP] Initialized rank=%s local_rank=%s world_size=%s backend=%s",
        rank,
        local_rank,
        world_size,
        backend,
    )

    return {
        "enabled": True,
        "rank": rank,
        "local_rank": local_rank,
        "world_size": world_size,
        "device": torch.device(f"cuda:{local_rank}"),
    }


def cleanup_distributed():
    if is_distributed():
        dist.destroy_process_group()


def is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if is_distributed() else 0


def get_world_size() -> int:
    return dist.get_world_size() if is_distributed() else 1


def is_main_process() -> bool:
    return get_rank() == 0


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if isinstance(model, DistributedDataParallel) else model


def is_ddp_model(model: torch.nn.Module) -> bool:
    return isinstance(model, DistributedDataParallel)


def wrap_ddp(model: torch.nn.Module, distributed_cfg=None):
    if not is_distributed():
        return model

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device(f"cuda:{local_rank}")
    model = model.to(device)
    return DistributedDataParallel(
        model,
        device_ids=[local_rank],
        output_device=local_rank,
        find_unused_parameters=_as_bool(
            _get_cfg_value(distributed_cfg, "find_unused_parameters", False)
        ),
        broadcast_buffers=_as_bool(
            _get_cfg_value(distributed_cfg, "broadcast_buffers", True), default=True
        ),
    )


def make_distributed_sampler(dataset, shuffle: bool, drop_last: bool = False):
    if not is_distributed():
        return None
    return DistributedSampler(
        dataset,
        num_replicas=get_world_size(),
        rank=get_rank(),
        shuffle=shuffle,
        drop_last=drop_last,
    )


def reduce_mean(value: torch.Tensor) -> torch.Tensor:
    if not is_distributed():
        return value
    reduced = value.detach().clone()
    dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
    reduced /= get_world_size()
    return reduced
