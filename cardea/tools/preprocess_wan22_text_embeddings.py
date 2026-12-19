from __future__ import annotations

import hashlib
import json
import os
import sys
import uuid
from pathlib import Path

import hydra
import torch
from accelerate import PartialState
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[2]
FASTWAM_SRC = REPO_ROOT / "thirdparty" / "fastwam" / "src"
if str(FASTWAM_SRC) not in sys.path:
    sys.path.insert(0, str(FASTWAM_SRC))

from thirdparty.fastwam.src.fastwam.models.wan22.helpers.loader import (
    _load_registered_model,
    _resolve_configs,
)
from thirdparty.fastwam.src.fastwam.models.wan22.wan_video_text_encoder import (
    HuggingfaceTokenizer,
)

from cardea.dataset.lerobot.robot_video_dataset import DEFAULT_PROMPT
from cardea.model.uwm_wan22 import DEFAULT_NEGATIVE_PROMPT


OmegaConf.register_new_resolver("eval", eval, replace=True)

DEFAULT_MODEL_ID = "Wan-AI/Wan2.2-TI2V-5B"
DEFAULT_TOKENIZER_MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B"
DEFAULT_CONTEXT_LEN = 128
DEFAULT_TEXT_DIM = 4096
DEFAULT_BATCH_SIZE = 16


def _cache_path(cache_dir: Path, prompt: str, context_len: int, cache_tag: str) -> Path:
    hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    return cache_dir / f"{hashed}.text_len{context_len}.{cache_tag}.pt"


def _atomic_torch_save(payload: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.parent / f".{output_path.name}.tmp.{uuid.uuid4().hex}"
    torch.save(payload, tmp_path.as_posix())
    os.replace(tmp_path, output_path)


def _read_unique_prompts(data_cfg: DictConfig) -> list[str]:
    drop_high_level_prob = float(data_cfg.processor.get("drop_high_level_prob", 1.0))
    if drop_high_level_prob != 1.0:
        raise ValueError(
            "Wan text caching requires `drop_high_level_prob=1.0` so every sample has "
            f"a deterministic prompt, got {drop_high_level_prob}."
        )
    use_zh_instruction = bool(data_cfg.processor.get("use_zh_instruction", False))

    override_instruction = data_cfg.get("override_instruction")
    if override_instruction is not None:
        return [DEFAULT_PROMPT.format(task=str(override_instruction))]

    prompts: list[str] = []
    seen: set[str] = set()
    for ds_dir in data_cfg.dataset_dirs:
        tasks_path = Path(str(ds_dir)).expanduser() / "meta" / "tasks.jsonl"
        if not tasks_path.is_file():
            raise FileNotFoundError(f"Missing tasks file: {tasks_path}")
        with tasks_path.open("r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if "task" not in record:
                    raise KeyError(f"Missing `task` at {tasks_path}:{line_idx}")
                task = str(record["task"])
                if "@" in task:
                    zh_task, en_task = task.split("@", maxsplit=1)
                    task = zh_task if use_zh_instruction else en_task
                prompt = DEFAULT_PROMPT.format(task=task)
                if prompt not in seen:
                    seen.add(prompt)
                    prompts.append(prompt)
    return prompts


def _is_valid_cache(path: Path, context_len: int, text_dim: int) -> bool:
    try:
        payload = torch.load(path, map_location="cpu")
        context = payload["context"]
        mask = payload["mask"]
    except Exception:
        return False
    return (
        isinstance(context, torch.Tensor)
        and isinstance(mask, torch.Tensor)
        and tuple(context.shape) == (context_len, text_dim)
        and tuple(mask.shape) == (context_len,)
        and context.dtype == torch.bfloat16
        and mask.dtype == torch.bool
    )


def _filter_prompts_to_encode(
    prompts: list[str],
    cache_dir: Path,
    context_len: int,
    text_dim: int,
    cache_tag: str,
    overwrite: bool,
) -> tuple[list[str], int, int]:
    if overwrite:
        return prompts, 0, 0

    prompts_to_encode: list[str] = []
    skipped = 0
    repaired = 0
    for prompt in prompts:
        path = _cache_path(cache_dir, prompt, context_len, cache_tag)
        if path.is_file() and _is_valid_cache(path, context_len, text_dim):
            skipped += 1
            continue
        if path.exists():
            repaired += 1
        prompts_to_encode.append(prompt)
    return prompts_to_encode, skipped, repaired


def _encode_and_save(
    *,
    prompts: list[str],
    desc: str,
    text_encoder,
    tokenizer: HuggingfaceTokenizer,
    device: torch.device,
    batch_size: int,
    cache_dir: Path,
    context_len: int,
    text_dim: int,
    cache_tag: str,
    state: PartialState,
) -> None:
    progress = tqdm(
        range(0, len(prompts), batch_size),
        desc=desc,
        disable=not state.is_main_process,
        dynamic_ncols=True,
    )
    with torch.no_grad():
        for start in progress:
            batch_prompts = prompts[start : start + batch_size]
            ids, mask = tokenizer(batch_prompts, return_mask=True, add_special_tokens=True)
            ids = ids.to(device)
            mask = mask.to(device=device, dtype=torch.bool)
            context = text_encoder(ids, mask)
            if tuple(context.shape[1:]) != (context_len, text_dim):
                raise ValueError(
                    "Encoded context shape mismatch: "
                    f"got {tuple(context.shape)}, expected [B,{context_len},{text_dim}]."
                )

            for idx, prompt in enumerate(batch_prompts):
                _atomic_torch_save(
                    {
                        "context": context[idx].detach().to(
                            device="cpu", dtype=torch.bfloat16
                        ).contiguous(),
                        "mask": mask[idx].detach().to(
                            device="cpu", dtype=torch.bool
                        ).contiguous(),
                    },
                    _cache_path(cache_dir, prompt, context_len, cache_tag),
                )


@hydra.main(
    version_base="1.3",
    config_path="../../configs",
    config_name="wan22_robotwin_joint_3cam384_1e-4.yaml",
)
def main(config: DictConfig) -> None:
    state = PartialState()

    data_cfg = config.dataset.train
    model_cfg = config.model
    text_cfg = model_cfg.text_encoder

    encoder_name = str(text_cfg.text_encoder_name)
    if encoder_name != "wan22_t5":
        raise ValueError(f"Wan text cache requires `wan22_t5`, got {encoder_name}.")

    model_id = str(model_cfg.model_id)
    tokenizer_model_id = str(model_cfg.tokenizer_model_id)
    if model_id != DEFAULT_MODEL_ID:
        raise ValueError(f"Expected model_id={DEFAULT_MODEL_ID}, got {model_id}.")
    if tokenizer_model_id != DEFAULT_TOKENIZER_MODEL_ID:
        raise ValueError(
            f"Expected tokenizer_model_id={DEFAULT_TOKENIZER_MODEL_ID}, got {tokenizer_model_id}."
        )

    context_len = int(data_cfg.context_len)
    tokenizer_max_len = int(model_cfg.tokenizer_max_len)
    model_max_length = int(text_cfg.model_max_length)
    if not (context_len == tokenizer_max_len == model_max_length == DEFAULT_CONTEXT_LEN):
        raise ValueError(
            "Wan/FastWAM text lengths must all be 128, got "
            f"dataset={context_len}, tokenizer={tokenizer_max_len}, text_encoder={model_max_length}."
        )

    text_dim = int(text_cfg.caption_channels)
    video_text_dim = int(model_cfg.video_dit.text_dim)
    if text_dim != DEFAULT_TEXT_DIM or video_text_dim != DEFAULT_TEXT_DIM:
        raise ValueError(
            "Wan/FastWAM text dimensions must be 4096, got "
            f"text_encoder={text_dim}, video_dit={video_text_dim}."
        )

    cache_tag = str(data_cfg.text_embedding_cache_tag)
    cache_dir = Path(str(data_cfg.text_embedding_cache_dir)).expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)
    overwrite = bool(config.get("text_embedding_overwrite", False))
    batch_size = int(config.get("text_embedding_precompute_batch_size", DEFAULT_BATCH_SIZE))
    if batch_size <= 0:
        raise ValueError(f"`text_embedding_precompute_batch_size` must be > 0, got {batch_size}.")

    task_prompts = _read_unique_prompts(data_cfg)
    if not task_prompts:
        raise RuntimeError("No prompts found in the configured datasets.")

    local_task_prompts = task_prompts[state.process_index :: state.num_processes]
    task_prompts_to_encode, task_skipped, task_repaired = _filter_prompts_to_encode(
        local_task_prompts,
        cache_dir,
        context_len,
        text_dim,
        cache_tag,
        overwrite,
    )

    local_negative_prompts = [DEFAULT_NEGATIVE_PROMPT] if state.is_main_process else []
    negative_prompts_to_encode, negative_skipped, negative_repaired = _filter_prompts_to_encode(
        local_negative_prompts,
        cache_dir,
        context_len,
        text_dim,
        cache_tag,
        overwrite,
    )

    print(
        f"[rank {state.process_index}/{state.num_processes}] "
        f"tasks={len(local_task_prompts)} encode={len(task_prompts_to_encode)} "
        f"skip={task_skipped} repair={task_repaired} "
        f"negative_encode={len(negative_prompts_to_encode)} "
        f"negative_skip={negative_skipped} negative_repair={negative_repaired}",
        flush=True,
    )

    _, text_config, _, tokenizer_config = _resolve_configs(
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        redirect_common_files=bool(model_cfg.redirect_common_files),
    )
    with state.main_process_first():
        text_config.download_if_necessary()
        tokenizer_config.download_if_necessary()

    prompts_to_encode = task_prompts_to_encode + negative_prompts_to_encode
    if prompts_to_encode:
        text_encoder = _load_registered_model(
            text_config.path,
            "wan_video_text_encoder",
            torch_dtype=torch.bfloat16,
            device=str(state.device),
        ).eval()
        text_encoder.requires_grad_(False)
        tokenizer = HuggingfaceTokenizer(
            name=tokenizer_config.path,
            seq_len=context_len,
            clean="whitespace",
        )

        _encode_and_save(
            prompts=task_prompts_to_encode,
            desc=f"rank {state.process_index} Wan task embeds",
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            device=state.device,
            batch_size=batch_size,
            cache_dir=cache_dir,
            context_len=context_len,
            text_dim=text_dim,
            cache_tag=cache_tag,
            state=state,
        )
        _encode_and_save(
            prompts=negative_prompts_to_encode,
            desc=f"rank {state.process_index} Wan negative embed",
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            device=state.device,
            batch_size=batch_size,
            cache_dir=cache_dir,
            context_len=context_len,
            text_dim=text_dim,
            cache_tag=cache_tag,
            state=state,
        )

    state.wait_for_everyone()

    if state.is_main_process:
        all_prompts = task_prompts + [DEFAULT_NEGATIVE_PROMPT]
        missing = [
            _cache_path(cache_dir, prompt, context_len, cache_tag).as_posix()
            for prompt in all_prompts
            if not _cache_path(cache_dir, prompt, context_len, cache_tag).is_file()
        ]
        if missing:
            raise RuntimeError(f"Wan text embedding cache incomplete; first missing file: {missing[0]}")

        manifest_path = cache_dir / f"manifest.text_len{context_len}.{cache_tag}.jsonl"
        with manifest_path.open("w", encoding="utf-8") as f:
            for prompt in all_prompts:
                f.write(
                    json.dumps(
                        {
                            "text": prompt,
                            "file_name": _cache_path(
                                cache_dir, prompt, context_len, cache_tag
                            ).name,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        print(
            "Wan text embedding cache ready: "
            f"task_prompts={len(task_prompts)} negative_prompts=1 "
            f"dir={cache_dir.resolve().as_posix()} tag={cache_tag} "
            f"manifest={manifest_path.name}",
            flush=True,
        )


if __name__ == "__main__":
    main()
