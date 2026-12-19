from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import yaml


_AVG_LEN_PATH = Path(__file__).with_name("task_average_len.yml")
_TASK_TABLES: dict[Path, dict[str, int]] = {}


def eval_gate_seed(scene_seed: int, replan_index: int = 0) -> int:
    return 11_000_000 + int(scene_seed) * 193 + int(replan_index)


def task_avg_len(task_name: str, path: str | Path | None = None) -> int:
    source = Path(path) if path is not None else _AVG_LEN_PATH
    if source not in _TASK_TABLES:
        with source.open(encoding="utf-8") as file:
            table = yaml.safe_load(file)
        _TASK_TABLES[source] = {str(key): int(value) for key, value in table.items()}
    try:
        return _TASK_TABLES[source][str(task_name)]
    except KeyError as exc:
        raise KeyError(f"No average episode length for task={task_name!r} in {source}.") from exc


def shaped_reward(success: bool, steps: int, average_steps: int) -> float:
    if not success or int(steps) <= 0:
        return 0.0
    ratio = int(average_steps) / float(steps)
    if ratio <= 1.0:
        return 0.9 + 0.1 * ratio
    return float(min(1.1, 1.0 + 0.1 * (ratio - 1.0)))


def task_rollout_chunks(task_name: str, replan_steps: int, configured: int) -> int:
    if int(replan_steps) <= 0 or int(configured) < 0:
        raise ValueError("Replan steps must be positive and configured chunks non-negative.")
    if int(configured) > 0:
        return int(configured)
    return math.ceil(
        max(384, task_avg_len(task_name) + int(replan_steps)) / int(replan_steps)
    )


def group_is_mixed(rewards: Sequence[float] | torch.Tensor) -> bool:
    values = rewards.detach().cpu().tolist() if torch.is_tensor(rewards) else list(rewards)
    return len(set(float(value) for value in values)) > 1


def compute_group_advantages(
    rewards: torch.Tensor,
    *,
    num_generations: int | None = None,
    eps: float = 1.0e-8,
) -> torch.Tensor:
    rewards = rewards.float().reshape(-1)
    group_size = rewards.numel() if num_generations is None else int(num_generations)
    if group_size < 2:
        raise ValueError("GRPO requires at least two generations per scene.")
    if rewards.numel() % group_size:
        raise ValueError(
            f"len(rewards)={rewards.numel()} is not divisible by num_generations={group_size}."
        )

    advantages = torch.zeros_like(rewards)
    for start in range(0, rewards.numel(), group_size):
        group = rewards[start : start + group_size]
        if not group_is_mixed(group):
            continue
        advantages[start : start + group_size] = (
            group - group.mean()
        ) / (group.std(unbiased=True) + float(eps))
    return advantages


@dataclass
class GateChunk:
    video_latents: torch.Tensor
    video_timesteps: torch.Tensor
    pre_squash_actions: torch.Tensor
    old_log_probs: torch.Tensor
    gates: torch.Tensor
    denoise_steps: torch.Tensor

    def __post_init__(self) -> None:
        if self.video_latents.ndim != 5:
            raise ValueError(
                "`video_latents` must be [T,C,F,H,W], got "
                f"{tuple(self.video_latents.shape)}."
            )
        decisions = int(self.video_latents.shape[0])
        if decisions <= 0:
            raise ValueError("A sampled gate chunk must contain at least one decision.")
        for name in (
            "video_timesteps",
            "pre_squash_actions",
            "old_log_probs",
            "gates",
            "denoise_steps",
        ):
            value = getattr(self, name)
            if value.ndim != 1 or value.shape[0] != decisions:
                raise ValueError(
                    f"`{name}` must be [T] with T={decisions}, got {tuple(value.shape)}."
                )
        if self.old_log_probs.dtype != torch.float32:
            raise TypeError("Stored behavior-policy log probabilities must be FP32.")

    @property
    def num_decisions(self) -> int:
        return int(self.video_latents.shape[0])


@dataclass
class GatePatternSample:
    pre_squash_actions: torch.Tensor
    old_log_probs: torch.Tensor

    def __post_init__(self) -> None:
        if self.pre_squash_actions.ndim != 1 or self.pre_squash_actions.numel() == 0:
            raise ValueError("A gate pattern must contain a non-empty executed prefix.")
        if self.old_log_probs.shape != self.pre_squash_actions.shape:
            raise ValueError("Gate actions and old log probabilities must have equal shapes.")

        for value in (self.pre_squash_actions, self.old_log_probs):
            if value.dtype != torch.float32 or value.device.type != "cpu" or value.requires_grad:
                raise ValueError("Gate pattern samples must be detached CPU FP32 tensors.")
            if not torch.isfinite(value).all():
                raise ValueError("Gate pattern samples must be finite.")


@dataclass
class GateTrajectory:
    chunks: list[GateChunk]
    reward: float
    metadata: dict[str, Any]

    pattern_sample: GatePatternSample | None = None

    episode_offset: torch.Tensor | None = None
    episode_old_log_prob: torch.Tensor | None = None

    @property
    def num_decisions(self) -> int:
        if self.pattern_sample is not None:
            return self.pattern_sample.pre_squash_actions.numel()
        return sum(chunk.num_decisions for chunk in self.chunks)


def even_split(sequence: Sequence[int], parts: int) -> list[list[int]]:
    if parts <= 0:
        raise ValueError("`parts` must be positive.")
    quotient, remainder = divmod(len(sequence), parts)
    result: list[list[int]] = []
    offset = 0
    for index in range(parts):
        size = quotient + int(index < remainder)
        result.append(list(sequence[offset : offset + size]))
        offset += size
    return result


def build_sampling_microbatches(
    trajectories: Sequence[GateTrajectory],
    *,
    num_generations: int,
    max_batch_size: int,
    rollout_wave: int = 0,
) -> list[tuple[int, list[int], list[GateChunk]]]:
    generations = int(num_generations)
    max_batch = int(max_batch_size)
    if generations <= 0 or max_batch <= 0:
        raise ValueError("Generation and microbatch sizes must be positive.")
    if len(trajectories) % generations:
        raise ValueError(
            f"{len(trajectories)} trajectories cannot form groups of {generations}."
        )
    wave = min(int(rollout_wave) or generations, generations)
    result: list[tuple[int, list[int], list[GateChunk]]] = []
    for scene_start in range(0, len(trajectories), generations):
        scene = trajectories[scene_start : scene_start + generations]
        max_chunks = max((len(trajectory.chunks) for trajectory in scene), default=0)
        for chunk_index in range(max_chunks):
            for wave_start in range(0, generations, wave):
                active = [
                    member
                    for member in range(wave_start, min(wave_start + wave, generations))
                    if len(scene[member].chunks) > chunk_index
                ]
                for batch_start in range(0, len(active), max_batch):
                    members = active[batch_start : batch_start + max_batch]
                    indices = [scene_start + member for member in members]
                    result.append(
                        (
                            chunk_index,
                            indices,
                            [trajectories[index].chunks[chunk_index] for index in indices],
                        )
                    )
    return result


def clipped_grpo_objective(
    *,
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    reference_log_probs: torch.Tensor | None,
    advantages: torch.Tensor,
    clip_range: float,
    kl_coefficient: float,
    advantage_clip: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    tensors = (new_log_probs, old_log_probs, advantages)
    if any(tensor.dtype != torch.float32 for tensor in tensors):
        raise TypeError("GRPO log probabilities and advantages must be FP32.")
    if reference_log_probs is not None and reference_log_probs.dtype != torch.float32:
        raise TypeError("GRPO reference log probabilities must be FP32.")
    if not 0.0 < float(clip_range) < 1.0:
        raise ValueError(f"`clip_range` must be in (0,1), got {clip_range}.")

    advantage = advantages.clamp(-float(advantage_clip), float(advantage_clip))
    log_ratio = new_log_probs - old_log_probs
    ratio = torch.exp(log_ratio)
    policy_loss = torch.maximum(
        -advantage * ratio,
        -advantage
        * torch.clamp(ratio, 1.0 - float(clip_range), 1.0 + float(clip_range)),
    )

    if reference_log_probs is None:
        reference_kl = torch.zeros_like(new_log_probs)
        objective = policy_loss
    else:
        reference_ratio = reference_log_probs - new_log_probs
        reference_kl = torch.exp(reference_ratio) - reference_ratio - 1.0
        objective = policy_loss + float(kl_coefficient) * reference_kl
    return objective, {
        "policy_loss": policy_loss.detach(),
        "reference_kl": reference_kl.detach(),
        "ratio": ratio.detach(),
        "clip_fraction": (
            (ratio < 1.0 - float(clip_range)) | (ratio > 1.0 + float(clip_range))
        )
        .float()
        .detach(),
    }
