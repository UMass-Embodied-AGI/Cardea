import os
import random
import numpy as np
import torch
import gc
from typing import Union, Optional, Callable
from omegaconf import DictConfig
from loguru import logger


def flatten_dict(d, parent_key='', sep='.'):
    flattened = {}
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, (dict, DictConfig)):
            flattened.update(flatten_dict(v, new_key, sep=sep))
        else:
            flattened[new_key] = v
    return flattened


def reset_memory(device: Union[str, torch.device]) -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.reset_accumulated_memory_stats(device)


def print_memory(device: Union[str, torch.device]) -> None:
    memory_allocated = torch.cuda.memory_allocated(device) / 1024**3
    max_memory_allocated = torch.cuda.max_memory_allocated(device) / 1024**3
    max_memory_reserved = torch.cuda.max_memory_reserved(device) / 1024**3
    logger.info(f"{memory_allocated=:.3f} GB")
    logger.info(f"{max_memory_allocated=:.3f} GB")
    logger.info(f"{max_memory_reserved=:.3f} GB")


def get_gradient_norm(parameters):
    norm = 0
    for param in parameters:
        if param.grad is None:
            continue
        local_norm = param.grad.detach().data.norm(2)
        norm += local_norm.item() ** 2
    norm = norm**0.5
    return norm


def dict_apply(
        x: dict[str, torch.Tensor],
        func: Callable[[torch.Tensor], torch.Tensor]
        ) -> dict[str, torch.Tensor]:
    result = dict()
    for key, value in x.items():
        if isinstance(value, dict):
            result[key] = dict_apply(value, func)
        else:
            result[key] = func(value)
    return result


def _resolve_global_rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return int(torch.distributed.get_rank())
    return int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", os.environ.get("LOCAL_RANK", "0"))))


def set_global_seed(seed: int, get_worker_init_fn: bool = False) -> Optional[Callable[[int], None]]:
    assert np.iinfo(np.uint32).min < seed < np.iinfo(np.uint32).max, "Seed outside the np.uint32 bounds!"

    os.environ["EXPERIMENT_GLOBAL_SEED"] = str(seed)

    global_rank = _resolve_global_rank()
    process_seed = seed + global_rank

    random.seed(process_seed)
    np.random.seed(process_seed)
    torch.manual_seed(process_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(process_seed)

    return worker_init_function if get_worker_init_fn else None


def worker_init_function(worker_id: int) -> None:
    process_seed = torch.initial_seed()
    global_rank = _resolve_global_rank()

    base_seed = process_seed - worker_id

    seed_seq = np.random.SeedSequence([base_seed, worker_id, global_rank])

    np.random.seed(seed_seq.generate_state(4))

    torch_seed_seq, random_seed_seq, tf_seed_seq = seed_seq.spawn(3)

    torch.manual_seed(torch_seed_seq.generate_state(1, dtype=np.uint64)[0])

    random_seed = (random_seed_seq.generate_state(2, dtype=np.uint64).astype(list) * [1 << 64, 1]).sum()
    random.seed(random_seed)
