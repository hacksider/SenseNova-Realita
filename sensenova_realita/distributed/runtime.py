from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard


@dataclass
class DistributedRuntime:
    initialized: bool = False
    rank: int = 0
    world_size: int = 1
    sp_size: int = 1
    sp_rank: int = 0
    device: torch.device = torch.device("cpu")
    mesh: DeviceMesh | None = None
    group: dist.ProcessGroup | None = None

    @property
    def sequence_parallel(self) -> bool:
        return self.sp_size > 1

    @property
    def is_main(self) -> bool:
        return self.rank == 0


RUNTIME = DistributedRuntime()


def initialize(sp_size: int, *, local: bool = False) -> DistributedRuntime:
    if not torch.cuda.is_available():
        raise RuntimeError("SenseNova-Realita inference requires CUDA")
    if local:
        if sp_size != 1 or int(os.environ.get("WORLD_SIZE", "1")) != 1:
            raise ValueError("local FP8 inference requires one process and sp_size=1")
        RUNTIME.device = torch.device("cuda", torch.cuda.current_device())
        RUNTIME.initialized = True
        return RUNTIME
    if not dist.is_initialized():
        dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    if world_size != sp_size:
        raise ValueError(
            "this minimal runtime uses one sequence-parallel group; "
            f"world_size ({world_size}) must equal sp_size ({sp_size})"
        )
    try:
        local_rank = int(os.environ["LOCAL_RANK"])
    except (KeyError, ValueError) as error:
        raise RuntimeError("torchrun must provide a valid LOCAL_RANK") from error
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    mesh = init_device_mesh("cuda", (world_size,), mesh_dim_names=("sp",))
    RUNTIME.initialized = True
    RUNTIME.rank = rank
    RUNTIME.world_size = world_size
    RUNTIME.sp_size = sp_size
    RUNTIME.sp_rank = rank
    RUNTIME.device = device
    RUNTIME.mesh = mesh
    RUNTIME.group = mesh.get_group()
    return RUNTIME


def shard_module(
    model: nn.Module,
    *,
    dtype: torch.dtype,
    reduce_dtype: torch.dtype | None = None,
) -> nn.Module:
    if RUNTIME.mesh is None:
        raise RuntimeError("distributed runtime is not initialized")
    policy = MixedPrecisionPolicy(
        param_dtype=dtype,
        reduce_dtype=reduce_dtype,
        cast_forward_inputs=False,
    )
    kwargs = {
        "mesh": RUNTIME.mesh,
        "reshard_after_forward": True,
        "mp_policy": policy,
    }
    for block in model.get_fsdp_wrap_module_list():  # type: ignore[attr-defined]
        fully_shard(block, **kwargs)
    fully_shard(model, **kwargs)
    return model
