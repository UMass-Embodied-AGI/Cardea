from __future__ import annotations

import json
import os
import re
import shutil
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf
from safetensors import safe_open


_STEP_RE = re.compile(r"^step_(\d+)$")


def _expand_path(path: str | os.PathLike[str]) -> Path:
    expanded = Path(os.path.expanduser(os.path.expandvars(str(path))))
    if expanded.is_absolute():
        return expanded
    return (Path.cwd() / expanded).absolute()


def _parse_step(path: Path) -> int | None:
    match = _STEP_RE.match(path.name)
    return None if match is None else int(match.group(1))


HF_PREFIX = "hf://"


def _download_hf_checkpoint(reference: str) -> Path:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    repo_id = reference[len(HF_PREFIX):].strip("/")
    if not repo_id:
        raise ValueError(f"Malformed Hugging Face reference: {reference!r}")
    try:
        return Path(
            snapshot_download(
                repo_id=repo_id,
                allow_patterns=["checkpoints/**", "dataset_stats.json"],
            )
        )
    except LocalEntryNotFoundError as error:
        raise FileNotFoundError(
            f"{repo_id} is not in the Hugging Face cache and the node cannot reach the "
            "Hub. Prefetch it where there is network, with the same HF_HOME this job "
            f"uses: python -c \"from huggingface_hub import snapshot_download; "
            f"snapshot_download(repo_id='{repo_id}')\""
        ) from error


def resolve_checkpoint_dir(ckpt: str | os.PathLike[str]) -> Path:
    if str(ckpt).startswith(HF_PREFIX):
        path = _download_hf_checkpoint(str(ckpt))
    else:
        path = _expand_path(ckpt)
    if path.is_file() and path.name == "model.safetensors":
        path = path.parent

    if path.is_dir() and (path / "model.safetensors").is_file():
        return path

    checkpoint_root = path / "checkpoints" if path.is_dir() else path
    if path.name == "checkpoints" and path.is_dir():
        checkpoint_root = path
    if not checkpoint_root.is_dir():
        raise FileNotFoundError(
            f"Cannot resolve checkpoint directory from {path}. Expected a run dir, "
            "a checkpoints dir, a step_* dir, or model.safetensors."
        )

    candidates = [
        candidate
        for candidate in checkpoint_root.iterdir()
        if candidate.is_dir() and (candidate / "model.safetensors").is_file()
    ]
    if not candidates:
        raise FileNotFoundError(f"No step_* checkpoints with model.safetensors found under {checkpoint_root}.")

    return max(candidates, key=lambda p: (_parse_step(p) if _parse_step(p) is not None else -1, p.stat().st_mtime))


def resolve_run_root(ckpt_dir: Path) -> Path:
    if ckpt_dir.parent.name == "checkpoints":
        return ckpt_dir.parent.parent
    if ckpt_dir.name == "checkpoints":
        return ckpt_dir.parent
    if (ckpt_dir / "checkpoints").is_dir():
        return ckpt_dir
    return ckpt_dir.parent


def checkpoint_has_proprio_encoder(ckpt_dir: Path) -> bool:
    checkpoint_file = ckpt_dir / "model.safetensors"
    with safe_open(str(checkpoint_file), framework="pt", device="cpu") as handle:
        return any(key.startswith("proprio_encoder.") for key in handle.keys())


def build_checkpoint_info(input_ckpt: str | os.PathLike[str], ckpt_dir: Path) -> dict[str, Any]:
    ckpt_dir = _expand_path(ckpt_dir)
    run_root = resolve_run_root(ckpt_dir)
    checkpoint_file = ckpt_dir / "model.safetensors"
    stat = checkpoint_file.stat()
    step = _parse_step(ckpt_dir)
    training_config = run_root / "checkpoints" / "config.yaml"
    dataset_stats = run_root / "dataset_stats.json"
    return {
        "input_ckpt": str(input_ckpt),
        "resolved_ckpt_dir": ckpt_dir.as_posix(),
        "resolved_step": step,
        "run_root": run_root.as_posix(),
        "checkpoint_file": checkpoint_file.as_posix(),
        "checkpoint_size_bytes": int(stat.st_size),
        "checkpoint_mtime": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
        "has_proprio_encoder": checkpoint_has_proprio_encoder(ckpt_dir),
        "training_config_path": training_config.as_posix() if training_config.is_file() else None,
        "dataset_stats_path": dataset_stats.as_posix() if dataset_stats.is_file() else None,
    }


def resolve_dataset_stats_path(cfg: DictConfig, ckpt_info: dict[str, Any]) -> Path:
    explicit = OmegaConf.select(cfg, "EVALUATION.dataset_stats_path")
    candidates: list[Path] = []

    if explicit is not None:
        candidates.append(Path(os.path.expanduser(os.path.expandvars(str(explicit)))))

    ckpt = Path(str(ckpt_info["resolved_ckpt_dir"]))
    run_stats = ckpt_info.get("dataset_stats_path")
    if run_stats is not None:
        candidates.append(Path(str(run_stats)))
    for parent in list(ckpt.parents)[:4]:
        candidates.append(parent / "dataset_stats.json")

    seen = set()
    for path in candidates:
        resolved = path if path.is_absolute() else (Path.cwd() / path).absolute()
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.exists():
            return resolved

    raise FileNotFoundError(
        "Failed to locate dataset_stats.json. Tried explicit "
        "EVALUATION.dataset_stats_path and checkpoint parent directories. "
        "Please pass EVALUATION.dataset_stats_path=/path/to/dataset_stats.json."
    )


def validate_checkpoint_mot_mode(cfg: DictConfig, ckpt_info: dict[str, Any]) -> None:
    eval_mode = OmegaConf.select(cfg, "model.mot_mode")
    if eval_mode is None:
        raise ValueError("Evaluation config is missing required `model.mot_mode`.")
    eval_mode = str(eval_mode)

    training_config_value = ckpt_info.get("training_config_path")
    if not training_config_value:
        warnings.warn(
            "Cannot validate checkpoint `model.mot_mode`: the checkpoint run has no "
            "`checkpoints/config.yaml`. Evaluation will continue with "
            f"model.mot_mode={eval_mode!r}.",
            RuntimeWarning,
            stacklevel=2,
        )
        return

    training_config_path = Path(str(training_config_value))
    if not training_config_path.is_file():
        warnings.warn(
            "Cannot validate checkpoint `model.mot_mode`: training config does not exist at "
            f"{training_config_path}. Evaluation will continue with model.mot_mode={eval_mode!r}.",
            RuntimeWarning,
            stacklevel=2,
        )
        return

    training_cfg = OmegaConf.load(training_config_path)
    checkpoint_mode = OmegaConf.select(training_cfg, "model.mot_mode")
    if checkpoint_mode is None:
        warnings.warn(
            "Cannot validate checkpoint `model.mot_mode`: the saved training config predates "
            f"this field ({training_config_path}). Evaluation will continue with model.mot_mode={eval_mode!r}.",
            RuntimeWarning,
            stacklevel=2,
        )
        return

    checkpoint_mode = str(checkpoint_mode)
    if checkpoint_mode != eval_mode:
        checkpoint_path = ckpt_info.get("resolved_ckpt_dir", ckpt_info.get("checkpoint_file", "<unknown>"))
        raise ValueError(
            "Checkpoint/evaluation MoT mode mismatch: "
            f"checkpoint model.mot_mode={checkpoint_mode!r}, "
            f"evaluation model.mot_mode={eval_mode!r}, checkpoint={checkpoint_path}, "
            f"training_config={training_config_path}."
        )


def _hardlink_or_validate(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if not dst.is_file() or dst.stat().st_size != src.stat().st_size:
            raise FileExistsError(f"Staged checkpoint file already exists with unexpected size: {dst}")
        return
    try:
        os.link(src, dst)
    except OSError as exc:
        print(
            "[eval] Failed to hardlink checkpoint into the evaluation output directory; "
            f"copying it instead. source={src}, destination={dst}, error={exc}",
            flush=True,
        )
        tmp_dst = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
        if tmp_dst.exists():
            tmp_dst.unlink()
        try:
            shutil.copy2(src, tmp_dst)
            tmp_dst.replace(dst)
        finally:
            if tmp_dst.exists():
                tmp_dst.unlink()


def stage_checkpoint_dir(ckpt_dir: Path, output_dir: Path) -> Path:
    ckpt_dir = _expand_path(ckpt_dir)
    output_dir = _expand_path(output_dir)
    checkpoint_file = ckpt_dir / "model.safetensors"
    if not checkpoint_file.is_file():
        raise FileNotFoundError(f"Checkpoint file does not exist: {checkpoint_file}")

    step_name = ckpt_dir.name if _parse_step(ckpt_dir) is not None else "checkpoint"
    staged_ckpt_dir = output_dir / "checkpoints" / step_name
    _hardlink_or_validate(checkpoint_file, staged_ckpt_dir / "model.safetensors")

    source_run_root = resolve_run_root(ckpt_dir)
    source_training_config = source_run_root / "checkpoints" / "config.yaml"
    if source_training_config.is_file():
        staged_training_config = output_dir / "checkpoints" / "config.yaml"
        staged_training_config.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_training_config, staged_training_config)

    source_dataset_stats = source_run_root / "dataset_stats.json"
    if source_dataset_stats.is_file():
        shutil.copy2(source_dataset_stats, output_dir / "dataset_stats.json")

    return staged_ckpt_dir


def write_repro_snapshot(
    cfg: DictConfig,
    output_dir: Path,
    ckpt_info: dict[str, Any],
    *,
    config_filename: str = "resolved_eval_config.yaml",
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / config_filename
    config_tmp = output_dir / f".{config_filename}.tmp.{os.getpid()}"
    OmegaConf.save(config=cfg, f=str(config_tmp))
    config_tmp.replace(config_path)

    ckpt_info_path = output_dir / "ckpt_info.json"
    ckpt_info_tmp = output_dir / f".ckpt_info.json.tmp.{os.getpid()}"
    ckpt_info_tmp.write_text(
        json.dumps(ckpt_info, ensure_ascii=True, indent=2) + "\n",
        encoding="utf-8",
    )
    ckpt_info_tmp.replace(ckpt_info_path)

    training_config = ckpt_info.get("training_config_path")
    if training_config:
        src = Path(str(training_config))
        if src.is_file():
            snapshot_path = output_dir / "training_config_snapshot.yaml"
            snapshot_tmp = output_dir / f".training_config_snapshot.yaml.tmp.{os.getpid()}"
            snapshot_tmp.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
            snapshot_tmp.replace(snapshot_path)
