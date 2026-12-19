from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import hydra
import torch
from accelerate import PartialState
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[2]
FASTWAM_SRC = REPO_ROOT / "thirdparty" / "fastwam" / "src"
if str(FASTWAM_SRC) not in sys.path:
    sys.path.insert(0, str(FASTWAM_SRC))

from thirdparty.fastwam.src.fastwam.models.wan22.helpers.loader import (
    _load_registered_model,
    _resolve_configs,
)
from thirdparty.fastwam.src.fastwam.models.wan22.wan_video_vae import (
    WanVideoVAE38,
)

from cardea.dataset.lerobot.video_latent_cache import (
    VideoLatentCacheReader,
    VideoLatentCacheWriter,
    load_manifest,
    metadata_key,
    to_plain_dict,
    validate_manifest,
    write_manifest,
)


OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("max", lambda x: max(x), replace=True)

WAN_VAE_DTYPE = torch.bfloat16
GPU_MEMORY_LOG_INTERVAL = 50


def _print_gpu_memory(device: torch.device, rank: int) -> None:
    if device.type != "cuda":
        return
    bytes_per_gb = 1024**3
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    used_gb = (total_bytes - free_bytes) / bytes_per_gb
    total_gb = total_bytes / bytes_per_gb
    allocated_gb = torch.cuda.memory_allocated(device) / bytes_per_gb
    reserved_gb = torch.cuda.memory_reserved(device) / bytes_per_gb
    print(
        f"[rank {rank}] GPU memory: used={used_gb:.2f}/{total_gb:.2f} GB, "
        f"process allocated={allocated_gb:.2f} GB, reserved={reserved_gb:.2f} GB",
        flush=True,
    )


def _latent_shape(config: DictConfig) -> tuple[int, int, int, int]:
    vae_cfg = config.model.vae
    dataset_cfg = config.dataset.train
    video_frames = (
        (int(dataset_cfg.num_frames) - 1)
        // int(dataset_cfg.action_video_freq_ratio)
        + 1
    )
    latent_frames = (video_frames - 1) // int(vae_cfg.vae_stride[0]) + 1
    latent_h = int(dataset_cfg.video_size[0]) // int(vae_cfg.vae_downsample_rate)
    latent_w = int(dataset_cfg.video_size[1]) // int(vae_cfg.vae_downsample_rate)
    return int(vae_cfg.vae_latent_dim), latent_frames, latent_h, latent_w


def _make_dataset(config: DictConfig, cache_dir: Path, *, load_processor: bool):
    dataset_cfg = OmegaConf.create(
        OmegaConf.to_container(config.dataset.train, resolve=True)
    )
    dataset_cfg.video_latent_cache.enabled = False
    dataset_cfg.load_text_embeds = False
    dataset_cfg.strict_getitem = True
    if not load_processor:
        dataset_cfg.processor = None
    output_dir = cache_dir / "_precompute_dataset"
    output_dir.mkdir(parents=True, exist_ok=True)
    return instantiate(dataset_cfg, output_dir=output_dir.as_posix())


def _build_vae(config: DictConfig, device: torch.device) -> WanVideoVAE38:
    model_cfg = config.model
    _, _, vae_model_config, _ = _resolve_configs(
        model_id=str(model_cfg.model_id),
        tokenizer_model_id=str(model_cfg.tokenizer_model_id),
        redirect_common_files=bool(model_cfg.redirect_common_files),
    )
    vae_model_config.download_if_necessary()
    vae = _load_registered_model(
        vae_model_config.path,
        "wan_video_vae",
        torch_dtype=WAN_VAE_DTYPE,
        device=str(device),
    )
    if not isinstance(vae, WanVideoVAE38):
        raise TypeError(f"Expected WanVideoVAE38, got {type(vae).__name__}.")

    vae_cfg = model_cfg.vae
    expected_latent_dim = int(vae_cfg.vae_latent_dim)
    expected_temporal_factor = int(vae_cfg.vae_stride[0])
    expected_spatial_factor = int(vae_cfg.vae_downsample_rate)
    if int(vae.z_dim) != expected_latent_dim:
        raise ValueError(
            "Wan VAE latent channel mismatch: "
            f"config={expected_latent_dim}, loaded_vae={vae.z_dim}."
        )
    if int(vae.temporal_downsample_factor) != expected_temporal_factor:
        raise ValueError(
            "Wan VAE temporal downsample mismatch: "
            f"config={expected_temporal_factor}, "
            f"loaded_vae={vae.temporal_downsample_factor}."
        )
    if int(vae.upsampling_factor) != expected_spatial_factor:
        raise ValueError(
            "Wan VAE spatial downsample mismatch: "
            f"config={expected_spatial_factor}, loaded_vae={vae.upsampling_factor}."
        )
    vae.eval().requires_grad_(False)
    return vae


def _shard_complete(
    writer: VideoLatentCacheWriter,
    shard_idx: int,
    metadata_key_value: str,
) -> bool:
    shard_path = writer.shard_path(shard_idx)
    done_path = writer.done_path(shard_idx)
    if not shard_path.is_file() or not done_path.is_file():
        return False
    if shard_path.stat().st_size != writer._expected_shard_bytes(shard_idx):
        return False
    try:
        done_metadata_key = json.loads(done_path.read_text(encoding="utf-8"))[
            "metadata_key"
        ]
    except (json.JSONDecodeError, KeyError):
        return False
    return done_metadata_key == metadata_key_value


@torch.no_grad()
def _precompute_shard(
    *,
    shard_idx: int,
    dataset,
    vae: WanVideoVAE38,
    writer: VideoLatentCacheWriter,
    metadata_key_value: str,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    show_progress: bool,
    progress_position: int,
    rank: int,
) -> None:
    start, end = writer.shard_bounds(shard_idx)
    indices = range(start, end)
    loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "drop_last": False,
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = 2
        loader_kwargs["persistent_workers"] = True
    dataloader = DataLoader(Subset(dataset, indices), **loader_kwargs)

    progress = tqdm(
        dataloader,
        desc=f"rank {rank} shard {shard_idx:06d}",
        disable=not show_progress,
        dynamic_ncols=True,
        position=progress_position,
        leave=False,
    )
    next_expected_idx = start
    for batch_idx, batch in enumerate(progress):
        videos = batch["video"].to(
            device=device,
            dtype=WAN_VAE_DTYPE,
            non_blocking=True,
        )
        latents = vae.encode(
            videos,
            device=device,
            tiled=False,
            tile_size=(30, 52),
            tile_stride=(15, 26),
        )
        sample_indices = batch["idx"].tolist()
        expected_indices = list(
            range(next_expected_idx, next_expected_idx + len(sample_indices))
        )
        if sample_indices != expected_indices:
            raise RuntimeError(
                "Dataset returned sample indices that do not match the requested shard order. "
                "This usually means the underlying dataset retried a failed sample with a random index, "
                "which would corrupt the latent cache. "
                f"shard={shard_idx}, expected={expected_indices}, got={sample_indices}"
            )
        for sample_idx, latent in zip(sample_indices, latents):
            writer.write(int(sample_idx), latent)
        next_expected_idx += len(sample_indices)
        if batch_idx == 0 or (batch_idx + 1) % GPU_MEMORY_LOG_INTERVAL == 0:
            _print_gpu_memory(device, rank)

    writer.mark_shard_done(
        shard_idx,
        metadata_key_value=metadata_key_value,
    )


@hydra.main(
    version_base="1.3",
    config_path="../../configs",
    config_name="wan22_robotwin_joint_3cam384_1e-4.yaml",
)
def main(config: DictConfig) -> None:
    state = PartialState()
    cache_cfg = config.dataset.train.video_latent_cache
    filesystem = str(cache_cfg.filesystem)
    if filesystem not in {"posix", "hdfs"}:
        raise ValueError(
            "`dataset.train.video_latent_cache.filesystem` must be 'posix' or "
            f"'hdfs', got {filesystem}."
        )
    cache_dir = Path(str(cache_cfg.cache_dir).strip().lower()).expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    hf_cache_dir = cache_dir / "_hf_datasets_cache"
    hf_cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_DATASETS_CACHE"] = hf_cache_dir.as_posix()
    if "datasets" in sys.modules:
        sys.modules["datasets"].config.HF_DATASETS_CACHE = hf_cache_dir.as_posix()

    expected_metadata = to_plain_dict(cache_cfg.expected_metadata)
    expected_key = metadata_key(expected_metadata)
    latent_shape = _latent_shape(config)

    if state.is_main_process:
        _make_dataset(config, cache_dir, load_processor=False)
    state.wait_for_everyone()
    dataset = _make_dataset(config, cache_dir, load_processor=True)
    num_samples = len(dataset)
    shard_size = int(cache_cfg.shard_size)
    if shard_size <= 0:
        raise ValueError(
            "`dataset.train.video_latent_cache.shard_size` must be > 0, "
            f"got {shard_size}."
        )
    cache_dtype = str(cache_cfg.dtype)
    if cache_dtype not in {"bf16", "fp32"}:
        raise ValueError(
            "`dataset.train.video_latent_cache.dtype` must be 'bf16' or "
            f"'fp32', got {cache_dtype}."
        )

    if state.is_main_process:
        manifest_path = cache_dir / "manifest.json"
        if manifest_path.exists():
            manifest = load_manifest(cache_dir)
            validate_manifest(manifest, expected_metadata=expected_metadata)
            if int(manifest["num_samples"]) != num_samples:
                raise ValueError(
                    f"manifest num_samples mismatch: {manifest['num_samples']} "
                    f"vs {num_samples}"
                )
            if tuple(manifest["latent_shape"]) != latent_shape:
                raise ValueError(
                    f"manifest latent_shape mismatch: {manifest['latent_shape']} "
                    f"vs {latent_shape}"
                )
            if str(manifest["dtype"]) != cache_dtype:
                raise ValueError(
                    f"manifest dtype mismatch: {manifest['dtype']} vs {cache_dtype}"
                )
        else:
            write_manifest(
                cache_dir,
                metadata=expected_metadata,
                num_samples=num_samples,
                latent_shape=latent_shape,
                shard_size=shard_size,
                dtype=cache_dtype,
            )
        print(f"latent cache dir: {cache_dir.resolve().as_posix()}")
        print(f"filesystem: {filesystem}")
        print(f"HF_DATASETS_CACHE: {hf_cache_dir.resolve().as_posix()}")
        print(f"metadata_key: {expected_key}")
        print(
            f"num_samples={num_samples}, latent_shape={latent_shape}, "
            f"dtype={cache_dtype}, shard_size={shard_size}"
        )

    state.wait_for_everyone()

    writer = VideoLatentCacheWriter(
        cache_dir,
        num_samples=num_samples,
        latent_shape=latent_shape,
        shard_size=shard_size,
        dtype=cache_dtype,
        filesystem=filesystem,
    )
    vae = _build_vae(config, state.device)

    num_shards = int(math.ceil(num_samples / shard_size))
    rank_shards = [
        shard_idx
        for shard_idx in range(num_shards)
        if shard_idx % state.num_processes == state.process_index
    ]
    batch_size = int(cache_cfg.precompute_batch_size)
    if batch_size <= 0:
        raise ValueError(
            "`dataset.train.video_latent_cache.precompute_batch_size` must be > 0, "
            f"got {batch_size}."
        )
    num_workers = int(cache_cfg.precompute_num_workers)
    if num_workers < 0:
        raise ValueError(
            "`dataset.train.video_latent_cache.precompute_num_workers` must be >= 0, "
            f"got {num_workers}."
        )

    completed_shards = [
        shard_idx
        for shard_idx in range(num_shards)
        if _shard_complete(writer, shard_idx, expected_key)
    ]
    completed_samples = sum(
        writer.shard_bounds(shard_idx)[1] - writer.shard_bounds(shard_idx)[0]
        for shard_idx in completed_shards
    )
    if state.is_main_process:
        print(
            "resume status: "
            f"{len(completed_shards)}/{num_shards} shards complete, "
            f"{completed_samples}/{num_samples} samples complete, "
            f"{num_shards - len(completed_shards)} shards remaining"
        )
        print(
            "resume policy: complete shard = shard file has expected size "
            "and .done.json metadata_key matches; incomplete shards are recomputed"
        )
    print(
        "rank assignment: "
        f"rank={state.process_index}/{state.num_processes}, "
        f"assigned_shards={len(rank_shards)}",
        flush=True,
    )

    total_progress = tqdm(
        total=num_shards,
        initial=len(completed_shards),
        desc="total shards",
        disable=not state.is_main_process,
        dynamic_ncols=True,
        position=0,
    )
    if state.is_main_process:
        total_progress.set_postfix(samples=f"{completed_samples}/{num_samples}")

    max_rank_shards = int(math.ceil(num_shards / state.num_processes))
    for shard_round in range(max_rank_shards):
        shard_idx = (
            rank_shards[shard_round]
            if shard_round < len(rank_shards)
            else None
        )
        if shard_idx is not None:
            if _shard_complete(writer, shard_idx, expected_key):
                print(
                    f"[rank {state.process_index}] skip complete shard "
                    f"{shard_idx:06d}",
                    flush=True,
                )
            else:
                start, end = writer.shard_bounds(shard_idx)
                print(
                    f"[rank {state.process_index}] start shard {shard_idx:06d} "
                    f"samples=[{start}, {end})",
                    flush=True,
                )
                _precompute_shard(
                    shard_idx=shard_idx,
                    dataset=dataset,
                    vae=vae,
                    writer=writer,
                    metadata_key_value=expected_key,
                    batch_size=batch_size,
                    num_workers=num_workers,
                    device=state.device,
                    show_progress=True,
                    progress_position=state.process_index + 1,
                    rank=state.process_index,
                )
                print(
                    f"[rank {state.process_index}] done shard {shard_idx:06d}",
                    flush=True,
                )
        if state.is_main_process:
            new_completed_shards = [
                idx
                for idx in range(num_shards)
                if _shard_complete(writer, idx, expected_key)
            ]
            new_completed_samples = sum(
                writer.shard_bounds(idx)[1] - writer.shard_bounds(idx)[0]
                for idx in new_completed_shards
            )
            total_progress.update(len(new_completed_shards) - total_progress.n)
            total_progress.set_postfix(
                samples=f"{new_completed_samples}/{num_samples}"
            )

    writer.close()

    if state.is_main_process:
        while True:
            new_completed_shards = [
                idx
                for idx in range(num_shards)
                if _shard_complete(writer, idx, expected_key)
            ]
            new_completed_samples = sum(
                writer.shard_bounds(idx)[1] - writer.shard_bounds(idx)[0]
                for idx in new_completed_shards
            )
            total_progress.update(len(new_completed_shards) - total_progress.n)
            total_progress.set_postfix(
                samples=f"{new_completed_samples}/{num_samples}"
            )
            if len(new_completed_shards) == num_shards:
                break
            print(
                "waiting for remaining shards: "
                f"{len(new_completed_shards)}/{num_shards} complete",
                flush=True,
            )
            time.sleep(10)
        total_progress.close()
        VideoLatentCacheReader(
            cache_dir,
            expected_metadata=expected_metadata,
            verify_complete=True,
            filesystem=filesystem,
        ).close()
        print("latent cache complete")
    else:
        total_progress.close()


if __name__ == "__main__":
    main()
