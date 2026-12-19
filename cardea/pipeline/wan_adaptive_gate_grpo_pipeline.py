from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import shutil
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.distributed as dist
import wandb
from hydra.utils import instantiate
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from cardea.dataset.lerobot.processors.fastwam_processor import FastWAMProcessor
from cardea.dataset.lerobot.utils.normalizer import load_dataset_stats_from_json
from cardea.experiments.robotwin.eval_runtime import (
    build_checkpoint_info,
    resolve_checkpoint_dir,
    resolve_dataset_stats_path,
    validate_checkpoint_mot_mode,
)
from cardea.model.adaptive_gate_policy import (
    GRPOAdaptiveGatePolicy,
    GRPOChunkGatePolicy,
)
from cardea.model.rl.grpo import (
    GateChunk,
    GateTrajectory,
    build_sampling_microbatches,
    clipped_grpo_objective,
    compute_group_advantages,
    even_split,
    group_is_mixed,
    task_rollout_chunks,
)
from cardea.model.rl.robotwin_env import load_slow_scenes
from cardea.model.rl.robotwin_rollout import RoboTwinAdaptiveGateRollout
from cardea.model.uwm_wan22 import WAMWanVideo
from cardea.utils import set_global_seed

_STATE_GATE_VERSION = 4


class WAN22AdaptiveGateGRPOPipeline:
    _GATE_SEED_OFFSET = 10_000_019

    _EPISODE_SEED_OFFSET = 900_000_000

    _PREFERENCE_DECAY = 0.97
    _PREFERENCE_MIN_SCENES = 8

    def __init__(
        self,
        config: DictConfig,
        transformer_model: WAMWanVideo,
        processor: FastWAMProcessor,
        checkpoint_info: dict[str, Any],
    ) -> None:
        self.config = config
        self.model = transformer_model
        self.processor = processor
        self.checkpoint_info = checkpoint_info
        self.rank = int(os.environ.get("RANK", "0"))
        self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        self.world_size = int(os.environ.get("WORLD_SIZE", "1"))
        self.device = torch.device("cuda", 0)
        self.is_main_process = self.rank == 0
        self.output_dir = Path(str(config.output_dir))
        self.slow_scenes: frozenset[int] = frozenset()
        self.wandb_run = None
        self.gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0")

    @classmethod
    def from_config(
        cls,
        *,
        config: DictConfig,
        model_cls: type[WAMWanVideo] = WAMWanVideo,
    ) -> "WAN22AdaptiveGateGRPOPipeline":
        cls._validate_chunk_policy_config(config)
        cls._validate_gate_config(config)
        if str(config.dataset.environment).strip().lower() != "robotwin":
            raise ValueError("Golden adaptive-gate GRPO supports RoboTwin only.")
        if str(config.model.mot_mode).strip().lower() != "joint":
            raise ValueError("Adaptive visual-gate GRPO requires model.mot_mode='joint'.")
        if not torch.cuda.is_available():
            raise RuntimeError("Wan22 GRPO training requires CUDA.")
        torch.cuda.set_device(0)
        device = torch.device("cuda", 0)
        rank = int(os.environ.get("RANK", "0"))
        output_dir = Path(str(config.output_dir))
        output_dir.mkdir(parents=True, exist_ok=True)
        cls._configure_logging(config, output_dir, rank == 0)

        set_global_seed(int(config.train.seed), get_worker_init_fn=False)
        backbone = config.train.get("backbone_checkpoint", None)
        if backbone is None:
            raise ValueError("`train.backbone_checkpoint` is required for GRPO.")
        checkpoint_dir = resolve_checkpoint_dir(str(backbone))
        checkpoint_info = build_checkpoint_info(str(backbone), checkpoint_dir)
        validate_checkpoint_mot_mode(config, checkpoint_info)
        if str(config.grpo.backbone_dtype).lower() != "bf16":
            raise ValueError("The frozen Wan22 backbone must use BF16.")

        model_config = config.model
        configured_proprio_dim = OmegaConf.select(model_config, "proprio_dim")
        proprio_dim = (
            int(configured_proprio_dim)
            if bool(checkpoint_info["has_proprio_encoder"])
            else None
        )
        if bool(checkpoint_info["has_proprio_encoder"]) and proprio_dim is None:
            raise ValueError("The RoboTwin checkpoint requires `model.proprio_dim`.")

        action_dit_path = OmegaConf.select(model_config, "action_dit_pretrained_path")
        if action_dit_path is not None and str(action_dit_path).lower() not in {"", "none", "null"}:
            action_dit_path = Path(str(action_dit_path))
            if not action_dit_path.is_absolute():
                action_dit_path = Path(__file__).resolve().parents[2] / action_dit_path
            action_dit_path = action_dit_path.resolve()
            if not action_dit_path.is_file():
                raise FileNotFoundError(f"ActionDiT checkpoint not found: {action_dit_path}")
            action_dit_path = action_dit_path.as_posix()
        else:
            action_dit_path = None

        model = model_cls.from_wan22_pretrained(
            device=str(device),
            torch_dtype=torch.bfloat16,
            model_id=str(model_config.model_id),
            tokenizer_model_id=str(model_config.tokenizer_model_id),
            tokenizer_max_len=int(model_config.tokenizer_max_len),
            load_text_encoder=bool(model_config.load_text_encoder),
            proprio_dim=proprio_dim,
            redirect_common_files=bool(model_config.redirect_common_files),
            video_dit_config=model_config.video_dit,
            vae_config=model_config.vae,
            action_dit_config=model_config.action_dit,
            action_dit_pretrained_path=action_dit_path,
            skip_dit_load_from_pretrain=bool(model_config.skip_dit_load_from_pretrain),
            mot_checkpoint_mixed_attn=bool(model_config.mot_checkpoint_mixed_attn),
            video_train_shift=float(model_config.video_scheduler.flow_shift),
            video_infer_shift=float(model_config.video_scheduler.inference_flow_shift),
            video_num_train_timesteps=int(model_config.video_scheduler.train_sampling_steps),
            action_train_shift=float(model_config.action_scheduler.flow_shift),
            action_infer_shift=float(model_config.action_scheduler.inference_flow_shift),
            action_num_train_timesteps=int(model_config.action_scheduler.train_sampling_steps),
            loss_lambda_video=float(model_config.loss.lambda_video),
            loss_lambda_action=float(model_config.loss.lambda_action),
            adaptive_gate_policy_config=OmegaConf.to_container(
                model_config.adaptive_gate_policy, resolve=True
            ),
            mot_mode=str(model_config.mot_mode),
        )
        model.load_checkpoint(checkpoint_dir, load_adaptive_gate_policy=False)
        model = model.to(device).eval()

        dataset_stats_path = resolve_dataset_stats_path(config, checkpoint_info)
        dataset_stats = load_dataset_stats_from_json(str(dataset_stats_path))
        processor: FastWAMProcessor = instantiate(config.dataset.train.processor).eval()
        processor.set_normalizer_from_stats(dataset_stats)
        if rank == 0:
            logger.info(f"[GRPO] Backbone checkpoint: {checkpoint_dir}")
            logger.info(f"[GRPO] Dataset statistics: {dataset_stats_path}")
        return cls(config, model, processor, checkpoint_info)

    @staticmethod
    def _configure_logging(config: DictConfig, output_dir: Path, main: bool) -> None:
        if not main:
            logger.remove()
            return
        logger.add(
            output_dir / str(config.logging.log_file),
            level=str(config.logging.file_level),
            enqueue=False,
        )

    def _task_spec(self) -> list[tuple[str, int]]:
        text = str(self.config.rollout.robotwin_tasks).replace(",", " ").replace("+", " ")
        result: list[tuple[str, int]] = []
        for token in text.split():
            name, _, weight_text = token.partition(":")
            weight = int(weight_text) if weight_text else 1
            if not name or weight <= 0:
                raise ValueError(f"Invalid RoboTwin task specification: {token!r}.")
            result.append((name, weight))
        if not result:
            raise ValueError("`rollout.robotwin_tasks` cannot be empty.")
        return result

    def _task_slots(self) -> list[str]:
        return [name for name, weight in self.task_spec for _ in range(weight)]

    def _task_of_rank(self, rank: int) -> str:
        slots = self._task_slots()
        return slots[int(rank) % len(slots)]

    def _task_group(self, task: str | None = None) -> tuple[int, int]:
        task = self.task_name if task is None else task
        peers = [rank for rank in range(self.world_size) if self._task_of_rank(rank) == task]
        return peers.index(self.rank), len(peers)

    @staticmethod
    def _parse_seed_file(path: Path) -> list[int]:
        body = " ".join(line.split("#", 1)[0] for line in path.read_text().splitlines())
        return [int(value) for value in body.replace(",", " ").split()]

    def _load_eval_seeds(self) -> tuple[list[int], frozenset[int], list[int]]:
        total = int(self.config.evaluation.num_seeds)
        if total == 0:
            return [], frozenset(), []
        tasks = [task for task, _ in self.task_spec]
        if total % len(tasks):
            raise ValueError(f"evaluation.num_seeds={total} must divide {len(tasks)} tasks.")
        per_task = total // len(tasks)
        seed_dir = Path(str(self.config.evaluation.seed_dir)).expanduser()
        if not seed_dir.is_absolute():
            seed_dir = Path(__file__).resolve().parents[2] / seed_dir
        by_task: dict[str, list[int]] = {}
        spare_by_task: dict[str, list[int]] = {}
        for task in tasks:
            path = seed_dir / (
                f"eval_seeds_{task}_{self.config.rollout.task_config}_"
                f"{int(self.config.evaluation.seed_base)}.txt"
            )
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing fixed expert-filtered RoboTwin eval seeds: {path}."
                )
            seeds = [
                seed
                for seed in self._parse_seed_file(path)
                if seed not in self.slow_scenes
            ]
            if len(seeds) < per_task:
                raise ValueError(f"{path} has {len(seeds)} seeds, need {per_task}.")
            by_task[task] = seeds[:per_task]
            spare_by_task[task] = seeds[per_task:]
        blacklist = frozenset(seed for seeds in by_task.values() for seed in seeds)
        return by_task[self.task_name], blacklist, spare_by_task[self.task_name]

    def _bump_past_eval(self, seed: int) -> int:
        result = int(seed)
        while (
            result in self.eval_seed_blacklist
            or result in self.slow_scenes
        ):
            result += 1
        return result

    def _scene_pool(self, size: int, offset: int = 0) -> list[int]:
        pool: list[int] = []
        seed = int(self.config.rollout.env_seed)
        while len(pool) < int(size) + int(offset):
            seed = self._bump_past_eval(seed)
            pool.append(seed)
            seed += 1
        return pool[offset:]

    def _scene_seeds(self, step: int) -> Iterator[tuple[int | None, int]]:
        count = int(self.config.grpo.num_env_seeds)
        peer, peers = self._task_group()
        drawn = int(step) * peers * count
        pool_size = int(self.config.rollout.scene_pool)
        if pool_size > 0:
            visits = int(self.config.rollout.scene_pool_visits)
            offset = drawn // visits if visits > 0 else 0
            pool = (
                self.train_scene_pool
                if self._scene_pool_is_adaptive()
                else self._scene_pool(pool_size, offset)
            )
            for index in range(count):
                slot = (drawn + peer * count + index - offset) % pool_size
                yield slot, pool[slot]
            return
        seed = int(self.config.rollout.env_seed) + drawn + peer * count * 17
        while True:
            seed = self._bump_past_eval(seed)
            yield None, seed
            seed += 1

    @classmethod
    def _gate_noise_base(
        cls,
        *,
        train_seed: int,
        attempt_id: int,
        num_generations: int,
        chunk_stride: int,
    ) -> int:
        if attempt_id < 0 or num_generations <= 0 or chunk_stride <= 0:
            raise ValueError("Gate seed dimensions must be positive.")
        return (
            int(train_seed)
            + cls._GATE_SEED_OFFSET
            + int(attempt_id) * int(num_generations) * int(chunk_stride)
        )

    @classmethod
    def _episode_noise_base(
        cls,
        *,
        train_seed: int,
        attempt_id: int,
        num_generations: int,
    ) -> int:
        if attempt_id < 0 or num_generations <= 0:
            raise ValueError("Episode seed dimensions must be positive.")
        return (
            int(train_seed)
            + cls._EPISODE_SEED_OFFSET
            + int(attempt_id) * int(num_generations)
        )

    def _scene_pool_is_adaptive(self) -> bool:
        mode = str(
            OmegaConf.select(self.config, "rollout.scene_pool_mode", default="static")
        ).strip().lower()
        if mode not in {"static", "adaptive"}:
            raise ValueError("`rollout.scene_pool_mode` must be 'static' or 'adaptive'.")
        return mode == "adaptive"

    def _scene_vet_bounds(self) -> tuple[int, int]:
        generations = int(self.config.grpo.num_generations)
        low = int(
            OmegaConf.select(self.config, "rollout.scene_pool_min_successes", default=2)
        )
        high = int(
            OmegaConf.select(
                self.config, "rollout.scene_pool_max_successes", default=generations - 2
            )
        )
        if not 1 <= low <= high <= generations - 1:
            raise ValueError(
                "`rollout.scene_pool_min_successes`/`_max_successes` must satisfy "
                f"1 <= min <= max <= {generations - 1}, got {low} and {high}."
            )
        return low, high

    def _scene_pool_provenance(self) -> dict[str, Any]:
        low, high = self._scene_vet_bounds()
        composition = str(
            OmegaConf.select(
                self.config,
                "model.adaptive_gate_policy.grpo.composition",
                default="additive",
            )
        )
        return {
            "task": self.task_name,
            "task_config": str(self.config.rollout.task_config),
            "instruction_type": str(self.config.rollout.instruction_type),
            "pool_size": int(self.config.rollout.scene_pool),
            "env_seed": int(self.config.rollout.env_seed),
            "group_size": int(self.config.grpo.num_generations),
            "min_successes": low,
            "max_successes": high,
            "action_horizon": int(self.config.rollout.action_horizon),
            "num_chunks": int(self.rollout.num_chunks),
            "backbone_checkpoint": str(self.config.train.backbone_checkpoint),
            "exploration": {
                "initial_log_std": float(
                    OmegaConf.select(
                        self.config,
                        "model.adaptive_gate_policy.grpo.initial_log_std",
                        default=0.0,
                    )
                ),
                "episode_offset_enabled": bool(self.episode_offset_enabled),
                "episode_initial_log_std": (
                    float(
                        OmegaConf.select(
                            self.config,
                            "model.adaptive_gate_policy.grpo.episode_initial_log_std",
                            default=0.0,
                        )
                    )
                    if self.episode_offset_enabled
                    else None
                ),
                **(
                    {
                        "composition": composition,
                        "state_scale": float(
                            OmegaConf.select(
                                self.config,
                                "model.adaptive_gate_policy.grpo.state_scale",
                                default=0.6,
                            )
                        ),
                        "gate_floor": float(
                            OmegaConf.select(
                                self.config,
                                "model.adaptive_gate_policy.grpo.gate_floor",
                                default=0.0,
                            )
                        ),
                    }
                    if composition != "additive"
                    else {}
                ),
            },
        }

    def _vetted_pool_path(self) -> Path:
        directory = Path(
            str(
                OmegaConf.select(
                    self.config,
                    "rollout.scene_pool_dir",
                    default="cardea/model/rl/train_scene_pools",
                )
            )
        ).expanduser()
        if not directory.is_absolute():
            directory = Path(__file__).resolve().parents[2] / directory
        low, high = self._scene_vet_bounds()
        return directory / (
            f"scene_pool_{self.task_name}_{self.config.rollout.task_config}"
            f"_p{int(self.config.rollout.scene_pool)}_k{low}-{high}.json"
        )

    def _init_scene_pool(self) -> None:
        pool_size = int(self.config.rollout.scene_pool)
        self.train_scene_pool = self._scene_pool(pool_size) if pool_size > 0 else []
        self.scene_vetted = [True] * len(self.train_scene_pool)
        self.scene_pool_frozen = True
        self.scene_candidate = 0
        self.scene_reports: list[tuple[int, int, int]] = []
        self.scene_in_band: float | None = None
        if not self._scene_pool_is_adaptive():
            return

        self.scene_candidate = self._scene_pool(pool_size + 1)[-1]
        if self._resume_scene_pool is not None:
            self._restore_scene_pool_state(self._resume_scene_pool)
            return
        if self._resuming:
            raise ValueError(
                "Resumed checkpoint carries no adaptive scene pool. It predates this "
                "feature or was written with `rollout.scene_pool_mode=static`; resuming "
                "it here would silently restart vetting midway through training."
            )
        vetted = self._load_vetted_pool()
        if vetted is not None:
            self.train_scene_pool = vetted
            logger.info(f"[GRPO] Loaded vetted training scenes from {self._vetted_pool_path()}.")
        self.scene_vetted = [False] * pool_size
        self.scene_pool_frozen = False

    def _load_vetted_pool(self) -> list[int] | None:
        path = self._vetted_pool_path()
        if not path.is_file():
            return None
        record = json.loads(path.read_text(encoding="utf-8"))
        expected = self._scene_pool_provenance()
        differing = {
            key: (value, record.get(key))
            for key, value in expected.items()
            if record.get(key) != value
        }
        if differing:
            logger.warning(
                f"[GRPO] Vetted scene pool {path} was built for a different setup "
                f"(expected, found): {differing}. Using its seeds anyway; their "
                "contrast was not verified under this configuration."
            )
        seeds = [int(seed) for seed in record["seeds"]]
        if len(seeds) != expected["pool_size"] or len(set(seeds)) != len(seeds):
            raise ValueError(
                f"Vetted scene pool {path} must list {expected['pool_size']} unique seeds."
            )
        overlap = sorted(set(seeds) & self.eval_seed_blacklist)
        if overlap:
            raise AssertionError(f"Vetted training scenes overlap held-out eval: {overlap}.")
        slow = sorted(set(seeds) & self.slow_scenes)
        if slow:
            raise AssertionError(
                f"Vetted pool {path} lists scenes since recorded as pathologically "
                f"slow: {slow}. Delete it so vetting rebuilds the pool without them."
            )
        return seeds

    def _save_vetted_pool(self, step: int) -> None:
        if not self.is_main_process:
            return
        path = self._vetted_pool_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        record = dict(self._scene_pool_provenance())
        record.update(
            {
                "schema_version": 1,
                "seeds": list(self.train_scene_pool),
                "seeds_screened": int(self.scene_candidate - self._scene_pool(1)[0]),
                "completed_at_step": int(step),
                "created_at": datetime.now().astimezone().isoformat(),
            }
        )
        temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
        temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, path)
        logger.info(f"[GRPO] Scene pool vetted at step {step}; wrote {path}.")

    def _next_scene_candidate(self) -> int:
        in_pool = set(self.train_scene_pool)
        seed = int(self.scene_candidate)
        while (
            seed in self.eval_seed_blacklist
            or seed in in_pool
        ):
            seed += 1
        self.scene_candidate = seed + 1
        return seed

    def _vet_scene_pool(self, step: int, reports: list[tuple[int, int, int]]) -> None:
        if not self._scene_pool_is_adaptive() or self.scene_pool_frozen:
            return
        self.scene_reports.extend(reports)
        interval = int(
            OmegaConf.select(self.config, "rollout.scene_pool_vet_step", default=1)
        )
        if interval <= 0:
            raise ValueError("`rollout.scene_pool_vet_step` must be positive.")
        if (step + 1) % interval:
            return

        observed, self.scene_reports = self.scene_reports, []
        if self.world_size > 1:
            shards: list[list[tuple[int, int, int]] | None] = [None] * self.world_size
            dist.all_gather_object(shards, observed)
            observed = [row for shard in shards if shard for row in shard]
        observed.sort()

        low, high = self._scene_vet_bounds()
        fresh = [
            (slot, seed, successes)
            for slot, seed, successes in observed
            if slot < len(self.train_scene_pool) and self.train_scene_pool[slot] == seed
        ]
        if fresh:
            self.scene_in_band = sum(
                1 for _, _, successes in fresh if low <= successes <= high
            ) / len(fresh)
        if self.scene_pool_frozen:
            return

        events: list[dict[str, Any]] = []
        for slot, seed, successes in observed:
            if self.scene_vetted[slot] or self.train_scene_pool[slot] != seed:
                continue
            if low <= successes <= high:
                self.scene_vetted[slot] = True
                verdict, replacement = "vetted", None
            else:
                replacement = self._next_scene_candidate()
                self.train_scene_pool[slot] = replacement
                verdict = "unusable" if successes < 0 else "evicted"
            events.append(
                {
                    "slot": slot,
                    "seed": seed,
                    "successes": successes,
                    "verdict": verdict,
                    "replacement": replacement,
                }
            )
        self.scene_pool_frozen = all(self.scene_vetted)

        if self.world_size > 1:
            state = (self.train_scene_pool, self.scene_vetted, self.scene_candidate)
            peers: list[tuple[list[int], list[bool], int] | None] = [None] * self.world_size
            dist.all_gather_object(peers, state)
            if any(peer != state for peer in peers):
                raise RuntimeError(f"Ranks disagree on the training scene pool: {peers}.")
        self._log_scene_pool(step, events)
        if self.scene_pool_frozen:
            self._save_vetted_pool(step)

    def _log_scene_pool(self, step: int, events: list[dict[str, Any]]) -> None:
        if not self.is_main_process:
            return
        record = {
            "step": step + 1,
            "seeds": list(self.train_scene_pool),
            "vetted": list(self.scene_vetted),
            "vetted_count": sum(self.scene_vetted),
            "events": events,
            "next_candidate": int(self.scene_candidate),
            "frozen": self.scene_pool_frozen,
        }
        with (self.output_dir / "scene_pool_history.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")

    def _scene_pool_state(self) -> dict[str, Any]:
        return {
            "seeds": list(self.train_scene_pool),
            "vetted": list(self.scene_vetted),
            "next_candidate": int(self.scene_candidate),
            "frozen": bool(self.scene_pool_frozen),
            "provenance": self._scene_pool_provenance(),
        }

    def _restore_scene_pool_state(self, state: dict[str, Any]) -> None:
        if state.get("provenance") != self._scene_pool_provenance():
            logger.warning(
                "[GRPO] Resumed scene pool was vetted for a different setup; keeping "
                "its seeds. Their contrast was not verified under this configuration."
            )
        seeds = [int(seed) for seed in state["seeds"]]
        self.train_scene_pool = seeds
        self.scene_vetted = [bool(flag) for flag in state["vetted"]]
        self.scene_candidate = int(state["next_candidate"])
        self.scene_pool_frozen = bool(state["frozen"])

    @torch.no_grad()
    def _synchronize_policy_from_rank0(self) -> None:
        if self.world_size == 1:
            return
        if not dist.is_initialized():
            raise RuntimeError("Policy synchronization requires an initialized process group.")
        for parameter in self.policy.parameters():
            dist.broadcast(parameter, src=0)
        for buffer in self.policy.buffers():
            dist.broadcast(buffer, src=0)

    def _policy_digest(self) -> str:
        digest = hashlib.sha256()
        for name, tensor in sorted(self.policy.state_dict().items()):
            value = tensor.detach().cpu().contiguous()
            digest.update(name.encode("utf-8"))
            digest.update(str(value.dtype).encode("ascii"))
            digest.update(str(tuple(value.shape)).encode("ascii"))
            digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
        return digest.hexdigest()

    def _assert_policy_synchronized(self) -> None:
        if self.world_size == 1:
            return
        local_digest = self._policy_digest()
        digests: list[str | None] = [None] * self.world_size
        dist.all_gather_object(digests, local_digest)
        if any(digest != local_digest for digest in digests):
            raise RuntimeError(f"Adaptive gate policy differs across ranks: {digests}")
        if self.is_main_process:
            logger.info(
                f"[GRPO] Policy synchronized across {self.world_size} ranks "
                f"(sha256={local_digest[:12]})."
            )

    @staticmethod
    def _validate_chunk_policy_config(config: DictConfig) -> None:
        if OmegaConf.select(config, "model.adaptive_gate_policy.policy_type") != "grpo_chunk":
            return

        checks = {
            "positive, matching chunk count": (
                int(config.rollout.num_chunks) > 0
                and int(config.model.adaptive_gate_policy.grpo_chunk.num_chunks)
                == int(config.rollout.num_chunks)
            ),
            "identical train/eval replan interval": (
                int(config.evaluation.replan_steps) == int(config.rollout.action_horizon)
            ),
            "grad_accum=0 (full batch)": int(config.grpo.grad_accum) == 0,
            "timestep_fraction=1": float(config.grpo.timestep_fraction) == 1.0,
            "use_reference_policy=false": not bool(config.grpo.use_reference_policy),
            "reward_type=binary": config.grpo.get("reward_type", "shaped") == "binary",
        }
        for requirement, valid in checks.items():
            if not valid:
                raise ValueError(f"grpo_chunk requires {requirement}.")

    @staticmethod
    def _validate_gate_config(config: DictConfig) -> None:
        if OmegaConf.select(
            config, "model.adaptive_gate_policy.grpo.chunk_state_enabled", default=True
        ):
            dropout = float(
                OmegaConf.select(config, "model.adaptive_gate_policy.dropout", default=0.0)
                or 0.0
            )
            if dropout != 0.0:
                raise ValueError(
                    "The state-conditioned gate requires "
                    f"`model.adaptive_gate_policy.dropout=0`, got {dropout}."
                )
        if not OmegaConf.select(
            config, "model.adaptive_gate_policy.grpo.episode_offset_enabled", default=False
        ):
            return
        if OmegaConf.select(config, "model.adaptive_gate_policy.policy_type") != "grpo":
            raise ValueError("`episode_offset_enabled` requires `policy_type=grpo`.")
        if int(config.grpo.grad_accum) != 0:
            raise ValueError(
                "`episode_offset_enabled` requires `grpo.grad_accum=0` "
                "(one full-batch optimizer step per epoch)."
            )

    def _decision_interval(self) -> int:
        return int(getattr(self.policy, "decision_interval", 1))

    def _decisions_per_rollout(self) -> int:
        interval = self._decision_interval()
        denoise = int(self.config.rollout.num_inference_steps)
        per_chunk = 1 if interval <= 0 else math.ceil(denoise / interval)
        return int(self.rollout.num_chunks) * per_chunk

    def _parameter_groups(self) -> list[dict[str, Any]]:
        learning_rate = float(self.config.grpo.learning_rate)
        encoder_rate = float(
            OmegaConf.select(
                self.config, "grpo.encoder_learning_rate", default=learning_rate
            )
        )
        head_rate = float(
            OmegaConf.select(self.config, "grpo.head_learning_rate", default=encoder_rate)
        )
        if min(learning_rate, encoder_rate, head_rate) <= 0.0:
            raise ValueError("GRPO learning rates must be positive.")
        default_decay = float(self.config.grpo.weight_decay)
        head_decay = float(
            OmegaConf.select(
                self.config, "grpo.head_weight_decay", default=default_decay
            )
        )
        encoder_decay = float(
            OmegaConf.select(
                self.config, "grpo.encoder_weight_decay", default=default_decay
            )
        )
        if min(head_decay, encoder_decay) < 0.0:
            raise ValueError("GRPO weight decays must be non-negative.")

        offset: list[torch.nn.Parameter] = [self.policy.log_std]
        if isinstance(self.policy, GRPOAdaptiveGatePolicy):
            if self.policy.episode_offset_enabled:
                offset.append(self.policy.episode_offset_mean)
                offset.append(self.policy.episode_log_std)
            if self.policy.mean_head[-1].bias.requires_grad:
                offset.append(self.policy.mean_head[-1].bias)
        else:
            offset.append(self.policy.mean_logits)
        offset_ids = {id(parameter) for parameter in offset}

        head: list[torch.nn.Parameter] = []
        if isinstance(self.policy, GRPOAdaptiveGatePolicy):
            head = [
                parameter
                for parameter in self.policy.mean_head.parameters()
                if id(parameter) not in offset_ids and parameter.requires_grad
            ]
        head_ids = {id(parameter) for parameter in head}

        encoder = [
            parameter
            for parameter in self.policy.parameters()
            if id(parameter) not in offset_ids
            and id(parameter) not in head_ids
            and parameter.requires_grad
        ]

        groups: list[dict[str, Any]] = [
            {"params": offset, "lr": learning_rate, "weight_decay": 0.0}
        ]
        names = ["offset"]
        if head:
            groups.append(
                {"params": head, "lr": head_rate, "weight_decay": head_decay}
            )
            names.append("head")
        if encoder:
            groups.append(
                {"params": encoder, "lr": encoder_rate, "weight_decay": encoder_decay}
            )
            names.append("encoder")
        self._gate_parameter_group_names = names
        return groups

    def _setup_train(self) -> None:
        if self.world_size > 1 and not dist.is_initialized():
            dist.init_process_group(
                backend="nccl",
                timeout=timedelta(seconds=int(self.config.nccl_timeout)),
                device_id=self.device,
            )
        if str(self.config.dataset.environment).lower() != "robotwin":
            raise ValueError("Golden adaptive-gate GRPO supports RoboTwin only.")

        self.task_spec = self._task_spec()
        self._validate_chunk_policy_config(self.config)
        self._validate_gate_config(self.config)

        if (
            isinstance(self.model.adaptive_gate_policy, GRPOChunkGatePolicy)
            and len(self.task_spec) != 1
        ):
            raise ValueError("grpo_chunk supports exactly one task.")

        slots = self._task_slots()
        if self.world_size % len(slots):
            raise ValueError(
                f"WORLD_SIZE={self.world_size} must divide task weight sum={len(slots)}."
            )
        if {self._task_of_rank(rank) for rank in range(self.world_size)} != {
            task for task, _ in self.task_spec
        }:
            raise ValueError("Every configured task must own at least one rank.")
        self.task_name = self._task_of_rank(self.rank)
        configured_chunks = int(self.config.rollout.num_chunks)
        if configured_chunks < 0:
            raise ValueError("`rollout.num_chunks` cannot be negative.")
        self.chunks_by_task = {
            task: task_rollout_chunks(
                task,
                int(self.config.rollout.action_horizon),
                configured_chunks,
            )
            for task, _ in self.task_spec
        }

        generations = int(self.config.grpo.num_generations)
        env_seeds = int(self.config.grpo.num_env_seeds)
        if generations < 2 or env_seeds <= 0:
            raise ValueError("GRPO needs num_generations>=2 and num_env_seeds>0.")
        if int(self.config.rollout.action_horizon) != int(self.config.dataset.train.num_frames) - 1:
            raise ValueError("Golden training executes the complete predicted action horizon.")
        if int(self.config.grpo.ppo_epochs) <= 0:
            raise ValueError("`grpo.ppo_epochs` must be positive.")
        if int(self.config.grpo.grad_accum) < 0:
            raise ValueError("`grpo.grad_accum` cannot be negative.")
        if int(self.config.grpo.checkpointing_steps) <= 0:
            raise ValueError("`grpo.checkpointing_steps` must be positive.")
        if int(OmegaConf.select(self.config, "evaluation.top_k_checkpoints", default=3)) < 0:
            raise ValueError("`evaluation.top_k_checkpoints` cannot be negative.")
        if float(self.config.model.adaptive_gate_policy.dropout) != 0.0:
            raise ValueError("GRPO likelihood replay requires adaptive-gate dropout=0.")
        if int(self.config.evaluation.num_seeds) > 0 and int(
            self.config.evaluation.interval
        ) <= 0:
            raise ValueError("`evaluation.interval` must be positive when eval is enabled.")
        self.eval_protocol = str(
            OmegaConf.select(
                self.config, "evaluation.protocol", default="grpo"
            )
        ).strip()
        if not self.eval_protocol:
            raise ValueError("`evaluation.protocol` cannot be empty.")

        modes = OmegaConf.select(
            self.config, "evaluation.modes", default=["deterministic", "stochastic"]
        )
        modes = [str(mode).strip() for mode in modes]
        if "deterministic" not in modes:
            raise ValueError("`evaluation.modes` must contain 'deterministic'.")
        if any(mode not in {"deterministic", "stochastic"} for mode in modes):
            raise ValueError("`evaluation.modes` accepts deterministic and stochastic only.")
        if len(set(modes)) != len(modes):
            raise ValueError("`evaluation.modes` must not repeat a mode.")
        self.eval_modes = tuple(modes)

        self.policy = self.model.adaptive_gate_policy
        if not isinstance(self.policy, (GRPOAdaptiveGatePolicy, GRPOChunkGatePolicy)):
            raise TypeError("GRPO requires policy_type=grpo or grpo_chunk.")
        self.episode_offset_enabled = bool(
            isinstance(self.policy, GRPOAdaptiveGatePolicy)
            and self.policy.episode_offset_enabled
        )
        interval = self._decision_interval()
        if interval > int(self.config.rollout.num_inference_steps):
            raise ValueError(
                "`adaptive_gate_policy.grpo.decision_interval` exceeds the denoising "
                "budget; use <=0 for a single gate decision per replan."
            )
        if interval <= 0 and float(self.config.grpo.timestep_fraction) != 1.0:
            raise ValueError(
                "A per-replan gate has one decision per chunk; "
                "`grpo.timestep_fraction` must be 1.0."
            )
        self.policy.float()
        policy_checkpoint = self.config.train.get("policy_checkpoint", None)
        if policy_checkpoint is not None:
            self.model.load_adaptive_gate_policy(str(policy_checkpoint))
        self._synchronize_policy_from_rank0()

        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        for parameter in self.policy.parameters():
            parameter.requires_grad_(True)

        if self.episode_offset_enabled and self.policy.freeze_mean_bias:
            self.policy.mean_head[-1].bias.requires_grad_(False)

        self.model.eval()
        self.policy.eval()

        self.use_reference_policy = bool(
            OmegaConf.select(self.config, "grpo.use_reference_policy", default=True)
        )
        self.reference_policy = None
        if self.use_reference_policy:
            self.reference_policy = copy.deepcopy(self.policy).to(self.device).eval()
            for parameter in self.reference_policy.parameters():
                parameter.requires_grad_(False)
        self.optimizer = torch.optim.AdamW(
            self._parameter_groups(),
            weight_decay=float(self.config.grpo.weight_decay),
            foreach=False,
        )
        self.start_step = 0
        self._resuming = False
        self._resume_scene_pool: dict[str, Any] | None = None
        if self.is_main_process:
            for root in (self._checkpoint_root(), self._checkpoint_root() / "top_eval"):
                for stale in root.glob(".step_*.tmp.*"):
                    shutil.rmtree(stale)
            for stale in self.output_dir.glob(".best_policy.tmp.*"):
                shutil.rmtree(stale)
        self._load_resume_if_needed()
        self._assert_policy_synchronized()
        self.best_eval = self._existing_best_eval()
        if (
            self.is_main_process
            and self.start_step == 0
            and self.config.train.get("resume", None) is None
            and any(self._checkpoint_root().glob("step_*"))
        ):
            logger.warning(
                "[GRPO] Existing checkpoints are ignored because train.resume is null; "
                "use a fresh output_dir or train.resume=latest."
            )

        self.rollout = RoboTwinAdaptiveGateRollout(
            cfg=self.config,
            model=self.model,
            processor=self.processor,
            task_name=self.task_name,
            device_id=0,
            num_chunks=self.chunks_by_task[self.task_name],
            gate_chunk_stride=max(self.chunks_by_task.values()),
        )
        self.slow_scenes = load_slow_scenes(
            self.task_name, str(self.config.rollout.task_config)
        )
        if self.slow_scenes and self.is_main_process:
            logger.info(
                f"[GRPO] Skipping {len(self.slow_scenes)} slow scene(s): "
                f"{sorted(self.slow_scenes)}"
            )
        self.eval_seeds, self.eval_seed_blacklist, eval_spares = self._load_eval_seeds()
        peer, peers = self._task_group()
        self.rank_eval_seeds = self.eval_seeds[peer::peers]
        self.rank_eval_spares = eval_spares[peer::peers]
        self._validate_scene_pool()
        self._init_scene_pool()
        self._preference = torch.zeros(
            len(self.train_scene_pool), 2, dtype=torch.float64, device=self.device
        )
        self._preference_seeds = list(self.train_scene_pool)
        self._chunk_preference = torch.zeros(
            len(self.train_scene_pool),
            int(self.config.rollout.num_chunks),
            3,
            dtype=torch.float64,
        )
        self._chunk_preference_seeds = list(self.train_scene_pool)
        pool_size = int(self.config.rollout.scene_pool)
        draws = int(self.config.grpo.num_env_seeds) * peers
        self._state_cycle = max(1, pool_size // draws) if pool_size > 0 else 1
        self._state_inputs: dict[
            tuple[int, int], tuple[int, torch.Tensor, torch.Tensor]
        ] = {}
        self._state_outputs: dict[tuple[int, int], float] = {}
        self._restore_rank_state()

        if self.is_main_process:
            OmegaConf.save(self.config, self.output_dir / "resolved_config.yaml", resolve=True)
            trainable = sum(parameter.numel() for parameter in self.policy.parameters())
            logger.info(
                "[GRPO] Golden RoboTwin setup | "
                f"task={self.task_name} trainable={trainable:,} world={self.world_size} "
                f"scenes/rank={env_seeds} G={generations} "
                f"denoise_B={self.rollout.max_denoise_batch} "
                f"workers={self.rollout.rollout_wave or 1} "
                f"horizon={self.rollout.num_chunks}x{self.config.rollout.action_horizon} "
                f"gate_decisions={self._decisions_per_rollout()} "
                f"(decision_interval={self._decision_interval()}) "
                f"lr={[group['lr'] for group in self.optimizer.param_groups]} "
                f"eval_modes={list(self.eval_modes)} "
                f"reference_policy={'on' if self.use_reference_policy else 'off'}"
            )
        self._setup_wandb()

    def _validate_scene_pool(self) -> None:
        pool = int(self.config.rollout.scene_pool)
        visits = int(self.config.rollout.scene_pool_visits)
        _, peers = self._task_group()
        draws = int(self.config.grpo.num_env_seeds) * peers
        if 0 < pool * visits < draws:
            raise ValueError("Scene-pool window would retire scenes before every rank draws them.")
        if not self._scene_pool_is_adaptive():
            return
        if pool <= 0:
            raise ValueError("`rollout.scene_pool_mode=adaptive` needs a positive `scene_pool`.")
        if visits:
            raise ValueError("Adaptive scene pools are incompatible with `scene_pool_visits`.")
        if pool % draws:
            raise ValueError(
                f"Adaptive `scene_pool`={pool} must be a multiple of the {draws} scenes drawn "
                "per step, so every slot is visited exactly once per cycle."
            )
        self._scene_vet_bounds()

    def _checkpoint_root(self) -> Path:
        return self.output_dir / "checkpoints"

    def _resolve_resume_checkpoint(self) -> Path | None:
        resume = self.config.train.get("resume", None)
        if resume is None or str(resume).strip().lower() in {"", "none", "null"}:
            return None
        if str(resume).strip().lower() == "latest":
            candidates = sorted(self._checkpoint_root().glob("step_*"))
            return candidates[-1] if candidates else None
        path = Path(str(resume)).expanduser()
        if (path / "policy.safetensors").is_file():
            return path
        raise FileNotFoundError(f"Invalid GRPO resume checkpoint: {path}.")

    def _load_resume_if_needed(self) -> None:
        path = self._resolve_resume_checkpoint()
        if path is None:
            return
        optimizer_path = path / "optimizer.pt"
        state_path = path / "trainer_state.json"
        if not optimizer_path.is_file() or not state_path.is_file():
            raise FileNotFoundError(f"Incomplete GRPO checkpoint: {path}.")

        state = json.loads(state_path.read_text())
        if isinstance(self.policy, GRPOChunkGatePolicy):
            if state.get("chunk_policy") != self._chunk_policy_spec():
                raise ValueError("Chunk-policy checkpoint has an incompatible task or rollout protocol.")

        saved_interval = int(state.get("decision_interval", 1))
        if saved_interval != self._decision_interval():
            raise ValueError(
                f"Resume checkpoint uses decision_interval={saved_interval}, but this "
                f"run uses {self._decision_interval()}; the gate action space differs."
            )
        if isinstance(self.policy, GRPOAdaptiveGatePolicy) and int(
            state.get("state_gate_version", 1)
        ) != _STATE_GATE_VERSION:
            raise ValueError(
                f"Resume checkpoint uses gate parameterisation "
                f"{state.get('state_gate_version', 1)}, but this run uses "
                f"{_STATE_GATE_VERSION}; start a fresh run."
            )
        if isinstance(self.policy, GRPOAdaptiveGatePolicy):
            saved = str(state.get("composition", "additive"))
            if saved != self.policy.composition:
                raise ValueError(
                    f"Resume checkpoint was trained with composition={saved!r}, but "
                    f"this run uses {self.policy.composition!r}; start a fresh run."
                )

        self.model.load_adaptive_gate_policy(path)
        self.optimizer.load_state_dict(
            torch.load(optimizer_path, map_location=self.device, weights_only=True)
        )
        self.start_step = int(state["step"])
        self._resuming = True
        self._resume_scene_pool = state.get("scene_pool")
        self._resume_rank_state = path / f"rank_state_{self.rank}.pt"
        logger.info(f"[GRPO] Resumed {path} at completed step {self.start_step}.")

    def _chunk_policy_spec(self) -> dict[str, Any]:
        return {
            "task": self.task_name,
            "num_chunks": self.policy.num_chunks,
            "action_horizon": int(self.config.rollout.action_horizon),
            "denoise_steps": int(self.config.rollout.num_inference_steps),
            "min_log_std": self.policy.min_log_std,
            "max_log_std": self.policy.max_log_std,
        }

    def _save_checkpoint(self, step: int, metrics: dict[str, Any]) -> None:
        root = self._checkpoint_root()
        target = root / f"step_{step:06d}"
        if self.is_main_process:
            self._write_checkpoint(target, step, metrics)
        if self.world_size > 1:
            dist.barrier(device_ids=[self.device.index or 0])
        if target.is_dir():
            self._write_rank_state(target, step)
        if not self.is_main_process:
            return

        limit = int(self.config.grpo.checkpoints_total_limit)
        if limit > 0:
            checkpoints = sorted(root.glob("step_*"))
            for old in checkpoints[:-limit]:
                shutil.rmtree(old)
        logger.info(f"[GRPO] Saved {target}.")

    @torch.no_grad()
    def _write_rank_state(self, target: Path, step: int) -> None:
        payload = {
            "step": int(step),
            "world_size": int(self.world_size),
            "inputs": [
                (int(seed), int(index), int(entry[0]), entry[1], entry[2])
                for (seed, index), entry in self._state_inputs.items()
            ],
            "preference_seeds": [int(seed) for seed in self._preference_seeds],
            "preference": self._preference.cpu(),
            "chunk_preference_seeds": [int(seed) for seed in self._chunk_preference_seeds],
            "chunk_preference": self._chunk_preference.cpu(),
        }
        path = target / f"rank_state_{self.rank}.pt"
        temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
        torch.save(payload, temporary)
        os.replace(temporary, path)

    @torch.no_grad()
    def _restore_rank_state(self) -> None:
        path = getattr(self, "_resume_rank_state", None)
        if path is None or not path.is_file():
            return
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if int(payload["world_size"]) != self.world_size:
            return
        saved = int(payload["step"])
        for seed, index, step, latents, timesteps in payload["inputs"]:
            if int(step) <= saved:
                self._state_inputs[(int(seed), int(index))] = (int(step), latents, timesteps)
        for key, seeds, target in (
            ("preference", self._preference_seeds, self._preference),
            ("chunk_preference", self._chunk_preference_seeds, self._chunk_preference),
        ):
            saved_seeds = payload.get(f"{key}_seeds")
            values = payload.get(key)
            if saved_seeds is None or values is None or values.shape[1:] != target.shape[1:]:
                continue
            slots = {int(seed): index for index, seed in enumerate(saved_seeds)}
            values = values.to(target)
            for index, seed in enumerate(seeds):
                source = slots.get(int(seed))
                if source is not None:
                    target[index] = values[source]

    def _write_checkpoint(self, target: Path, step: int, metrics: dict[str, Any]) -> None:
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite existing checkpoint: {target}.")
        temporary = target.parent / f".{target.name}.tmp.{os.getpid()}"
        if temporary.exists():
            shutil.rmtree(temporary)
        temporary.mkdir(parents=True)
        self.model.save_adaptive_gate_policy(temporary)
        torch.save(self.optimizer.state_dict(), temporary / "optimizer.pt")
        (temporary / "metrics.json").write_text(
            json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
        )

        state = {"step": int(step), "decision_interval": self._decision_interval()}
        if isinstance(self.policy, GRPOAdaptiveGatePolicy):
            state["state_gate_version"] = _STATE_GATE_VERSION
            if self.policy.composition != "additive":
                state["composition"] = self.policy.composition
        if self._scene_pool_is_adaptive():
            state["scene_pool"] = self._scene_pool_state()
        if isinstance(self.policy, GRPOChunkGatePolicy):
            state["chunk_policy"] = self._chunk_policy_spec()
        (temporary / "trainer_state.json").write_text(
            json.dumps(state, indent=2) + "\n", encoding="utf-8"
        )

        os.replace(temporary, target)

    def _save_top_eval_checkpoint(
        self, step: int, results: dict[str, dict[str, Any]]
    ) -> None:
        limit = int(OmegaConf.select(self.config, "evaluation.top_k_checkpoints", default=3))
        if not self.is_main_process or limit == 0:
            return
        evaluation = results["deterministic"]
        score = float(evaluation["success_rate"])
        if not math.isfinite(score):
            logger.warning(f"[GRPO] Skipping top-eval checkpoint at step {step}: non-finite success.")
            return

        root = self._checkpoint_root() / "top_eval"
        target = root / f"step_{step:06d}"
        ranked = []
        for path in root.glob("step_*"):
            metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
            ranked.append((-float(metrics["success_rate"]), int(metrics["step"]), path))
        if not target.exists():
            ranked.append((-score, int(step), target))
        ranked.sort()

        if any(path == target for _, _, path in ranked[:limit]) and not target.exists():
            self._write_checkpoint(
                target,
                step,
                {
                    "step": int(step),
                    "mode": "deterministic",
                    "protocol": self.eval_protocol,
                    "success_rate": score,
                    "mean_reward": float(evaluation["mean_reward"]),
                },
            )
            logger.info(f"[GRPO] Saved top-eval checkpoint step={step} success={score:.4f}.")
        for _, _, path in ranked[limit:]:
            if path.exists():
                shutil.rmtree(path)

    def _existing_best_eval(self) -> float:
        path = self.output_dir / "eval.jsonl"
        if not path.is_file():
            return -1.0
        best = -1.0
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if str(row.get("protocol", "grpo")) == self.eval_protocol:
                    best = max(best, float(row["success_rate"]))
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                logger.warning(f"[GRPO] Ignoring malformed eval row in {path}.")
        return best

    def _save_best_policy(
        self,
        *,
        step: int,
        success_rate: float,
        mean_reward: float,
    ) -> None:
        if not self.is_main_process:
            return
        temporary = self.output_dir / f".best_policy.tmp.{os.getpid()}"
        if temporary.exists():
            shutil.rmtree(temporary)
        temporary.mkdir(parents=True)
        policy_path = self.model.save_adaptive_gate_policy(temporary)
        metadata_path = temporary / "best_policy.json"
        metadata_path.write_text(
            json.dumps(
                {
                    "step": int(step),
                    "success_rate": float(success_rate),
                    "mean_reward": float(mean_reward),
                    "protocol": self.eval_protocol,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        os.replace(policy_path, self.output_dir / "best_policy.safetensors")
        os.replace(metadata_path, self.output_dir / "best_policy.json")
        temporary.rmdir()
        logger.info(
            f"[GRPO] Saved best_policy.safetensors "
            f"(success={success_rate:.4f}, step={step})."
        )

    def _score_chunks(
        self,
        policy: GRPOAdaptiveGatePolicy,
        chunks: list[GateChunk],
        timestep_index: int,
        episode_offset: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        video_latents = torch.stack(
            [chunk.video_latents[timestep_index] for chunk in chunks], dim=0
        ).to(self.device, dtype=torch.float32, non_blocking=True)
        video_timesteps = torch.stack(
            [chunk.video_timesteps[timestep_index] for chunk in chunks], dim=0
        ).to(self.device, dtype=torch.float32, non_blocking=True)
        actions = torch.stack(
            [chunk.pre_squash_actions[timestep_index] for chunk in chunks], dim=0
        ).to(self.device, dtype=torch.float32, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=False):
            scored, raw = policy.log_prob(
                video_latents=video_latents,
                video_timestep=video_timesteps,
                pre_squash_action=actions,
                episode_offset=episode_offset,
                return_raw=True,
            )
            return scored.float(), raw.float()

    @torch.no_grad()
    def _reduce_gradients(self) -> None:
        for parameter in self.policy.parameters():
            if not parameter.requires_grad:
                continue
            gradient = (
                torch.zeros_like(parameter, dtype=torch.float32)
                if parameter.grad is None
                else parameter.grad.float()
            )
            if self.world_size > 1:
                dist.all_reduce(gradient, op=dist.ReduceOp.SUM)
            parameter.grad = gradient

    def _clip_gradients(self, *, error_if_nonfinite: bool = False) -> dict[str, float]:
        budget = float(self.config.grpo.max_grad_norm)
        return {
            name: float(
                torch.nn.utils.clip_grad_norm_(
                    group["params"], budget, error_if_nonfinite=error_if_nonfinite
                )
            )
            for name, group in zip(
                self._gate_parameter_group_names,
                self.optimizer.param_groups,
                strict=True,
            )
        }

    def _optimize_policy(
        self,
        trajectories: list[GateTrajectory],
        advantages: torch.Tensor,
        *,
        step: int,
    ) -> dict[str, float]:
        if isinstance(self.policy, GRPOChunkGatePolicy):
            return self._optimize_chunk_policy(trajectories, advantages)

        generations = int(self.config.grpo.num_generations)
        microbatches = build_sampling_microbatches(
            trajectories,
            num_generations=generations,
            max_batch_size=self.rollout.max_denoise_batch,
            rollout_wave=self.rollout.rollout_wave,
        )
        n_chunks = [len(trajectory.chunks) for trajectory in trajectories]
        valid_rollouts = float(
            sum(
                int(chunks > 0 and float(advantage) != 0.0)
                for chunks, advantage in zip(n_chunks, advantages)
            )
        )
        valid_tensor = torch.tensor(valid_rollouts, device=self.device)
        if self.world_size > 1:
            dist.all_reduce(valid_tensor, op=dist.ReduceOp.SUM)
        global_rollouts = max(1.0, float(valid_tensor))

        fraction = float(self.config.grpo.timestep_fraction)
        if not 0.0 < fraction <= 1.0:
            raise ValueError("`grpo.timestep_fraction` must be in (0,1].")
        planner = random.Random(int(self.config.train.seed) + step * 10007 + self.rank * 13)
        timestep_plan: dict[int, list[int]] = {}
        for index, (_, _, chunks) in enumerate(microbatches):
            decision_counts = {chunk.num_decisions for chunk in chunks}
            if len(decision_counts) != 1:
                raise ValueError(
                    "A replay microbatch contains different gate-decision counts: "
                    f"{sorted(decision_counts)}."
                )
            available = list(range(chunks[0].num_decisions))
            count = max(1, int(len(available) * fraction))
            timestep_plan[index] = planner.sample(available, k=count)

        def offsets_for(trajectory_indices: list[int]) -> torch.Tensor | None:
            if not self.episode_offset_enabled:
                return None
            return torch.tensor(
                [float(trajectories[value].episode_offset) for value in trajectory_indices],
                device=self.device,
                dtype=torch.float32,
            )

        reference_log_probs: dict[tuple[int, int], torch.Tensor] = {}
        if self.reference_policy is not None:
            with torch.no_grad():
                reference_log_probs = {
                    (index, timestep): self._score_chunks(
                        self.reference_policy,
                        microbatches[index][2],
                        timestep,
                        episode_offset=offsets_for(microbatches[index][1]),
                    )[0]
                    for index, timesteps in timestep_plan.items()
                    for timestep in timesteps
                }

        nominal_work = int(self.config.grpo.num_env_seeds) * max(
            self.chunks_by_task.values()
        )
        accumulation = int(self.config.grpo.grad_accum) or nominal_work
        optimizer_steps = max(1, math.ceil(nominal_work / accumulation))
        epochs = int(self.config.grpo.ppo_epochs)
        metric_sums = torch.zeros(6, dtype=torch.float64, device=self.device)
        head_l2 = float(
            OmegaConf.select(self.config, "grpo.head_l2_coefficient", default=0.0)
        )
        if head_l2 < 0.0:
            raise ValueError("`grpo.head_l2_coefficient` must be non-negative.")
        grad_norm_value = 0.0
        group_norm_values: dict[str, float] = {}
        local_decision_updates = 0
        self.policy.train()
        self.optimizer.zero_grad(set_to_none=True)

        def prepare_microbatch(index: int):
            _, trajectory_indices, chunks = microbatches[index]
            timesteps = timestep_plan[index]
            scale = torch.tensor(
                [
                    0.0
                    if float(advantages[value]) == 0.0
                    else 1.0 / (global_rollouts * n_chunks[value] * len(timesteps))
                    for value in trajectory_indices
                ],
                device=self.device,
                dtype=torch.float32,
            )
            if float(scale.abs().sum()) == 0.0:
                return None
            advantage_vector = torch.tensor(
                [float(advantages[value]) for value in trajectory_indices],
                device=self.device,
                dtype=torch.float32,
            )
            return (
                scale,
                advantage_vector,
                chunks,
                timesteps,
                offsets_for(trajectory_indices),
            )

        @torch.no_grad()
        def population_moment(group: list[int]) -> tuple[float, float]:
            square = torch.zeros((), device=self.device, dtype=torch.float64)
            weight = torch.zeros((), device=self.device, dtype=torch.float64)
            for index in group:
                prepared = prepare_microbatch(index)
                if prepared is None:
                    continue
                scale, _, chunks, timesteps, episode_offset = prepared
                for timestep in timesteps:
                    _, raw_state = self._score_chunks(
                        self.policy, chunks, timestep, episode_offset=episode_offset
                    )
                    square += (raw_state.pow(2) * scale).sum().double()
                    weight += scale.sum().double()
            if self.world_size > 1:
                reduced = torch.stack([square, weight])
                dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
                square, weight = reduced[0], reduced[1]
            return float(square), float(weight)

        def backward_microbatch(index: int, l2_weight: float | None = None) -> None:
            nonlocal local_decision_updates
            prepared = prepare_microbatch(index)
            if prepared is None:
                return
            scale, advantage_vector, chunks, timesteps, episode_offset = prepared
            for timestep in timesteps:
                new_log_prob, raw_state = self._score_chunks(
                    self.policy, chunks, timestep, episode_offset=episode_offset
                )
                old_log_prob = torch.stack(
                    [chunk.old_log_probs[timestep] for chunk in chunks]
                ).to(self.device, dtype=torch.float32)
                objective, diagnostics = clipped_grpo_objective(
                    new_log_probs=new_log_prob,
                    old_log_probs=old_log_prob,
                    reference_log_probs=reference_log_probs.get((index, timestep)),
                    advantages=advantage_vector,
                    clip_range=float(self.config.grpo.clip_range),
                    kl_coefficient=float(self.config.grpo.kl_coefficient),
                    advantage_clip=float(self.config.grpo.advantage_clip),
                )
                total = (objective * scale).sum()
                if l2_weight is not None:
                    total = total + head_l2 * (raw_state.pow(2) * scale).sum() / l2_weight
                total.backward()
                metric_sums[0] += diagnostics["policy_loss"].sum().double()
                metric_sums[1] += diagnostics["reference_kl"].sum().double()
                metric_sums[2] += diagnostics["ratio"].sum().double()
                metric_sums[3] += diagnostics["clip_fraction"].sum().double()
                metric_sums[4] += len(chunks)
                local_decision_updates += len(chunks)

        episode_metrics: dict[str, float] = {}
        for epoch in range(epochs):
            order = list(range(len(microbatches)))
            random.Random(
                int(self.config.train.seed) + step * 20011 + epoch * 97 + self.rank
            ).shuffle(order)
            for optimizer_group in even_split(order, optimizer_steps):
                l2_weight: float | None = None
                if head_l2 > 0.0:
                    square, weight = population_moment(optimizer_group)
                    budget = float(self.policy.state_scale)
                    excess = square / max(weight, 1e-12) - budget * budget
                    if excess > 0.0:
                        l2_weight = weight
                        if self.rank == 0:
                            metric_sums[5] += head_l2 * excess
                for microbatch_index in optimizer_group:
                    backward_microbatch(microbatch_index, l2_weight)
                if self.episode_offset_enabled:
                    episode_metrics = self._episode_offset_backward(
                        trajectories, advantages, global_rollouts
                    )
                self._reduce_gradients()
                group_norms = self._clip_gradients()
                for name, value in group_norms.items():
                    group_norm_values[name] = max(group_norm_values.get(name, 0.0), value)
                grad_norm_value = max(grad_norm_value, max(group_norms.values()))
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)

        if self.world_size > 1:
            dist.all_reduce(metric_sums, op=dist.ReduceOp.SUM)
        count = max(1.0, float(metric_sums[4]))
        self.policy.eval()
        state_norm_metrics = self._refresh_state_norm(trajectories, step)
        return {
            "policy_loss": float(metric_sums[0] / count),
            "reference_kl": float(metric_sums[1] / count),
            "ratio": float(metric_sums[2] / count),
            "clip_fraction": float(metric_sums[3] / count),
            "head/l2_penalty": float(metric_sums[5]),
            "grad_norm": grad_norm_value,
            **{f"grad_norm/{name}": value for name, value in group_norm_values.items()},
            "optimizer_steps": epochs * optimizer_steps,
            "local_decision_updates": local_decision_updates,
            "global_valid_rollouts": global_rollouts,
            **episode_metrics,
            **state_norm_metrics,
        }

    @torch.no_grad()
    def _refresh_state_norm(
        self, trajectories: list[GateTrajectory], step: int
    ) -> dict[str, float]:
        norm = self.policy.state_norm_chunk
        if norm is None:
            return {}
        members: dict[int, GateTrajectory] = {}
        for trajectory in trajectories:
            seed = trajectory.metadata.get("env_seed")
            if seed is not None and trajectory.chunks:
                members.setdefault(int(seed), trajectory)
        for seed, trajectory in members.items():
            for index, chunk in enumerate(trajectory.chunks):
                self._state_inputs[(seed, index)] = (
                    step,
                    chunk.video_latents[0].clone(),
                    chunk.video_timesteps[0].clone(),
                )
        self._state_inputs = {
            key: entry
            for key, entry in self._state_inputs.items()
            if step - entry[0] < self._state_cycle
        }
        bucket = [(key, entry[1], entry[2]) for key, entry in self._state_inputs.items()]

        dim = int(self.policy.encoder.output_dim)
        window_size = max(
            1, int(OmegaConf.select(self.config, "grpo.state_encode_batch", default=8))
        )
        features: torch.Tensor | None = None
        stats = torch.zeros(2 + 2 * dim, dtype=torch.float64, device=self.device)
        stats[1] = float(
            len({entry[0] for entry in self._state_inputs.values()}) < self._state_cycle
        )
        with torch.autocast(device_type="cuda", enabled=False):
            if bucket:
                features = torch.cat(
                    [
                        self.policy.encoder(
                            video_latents=torch.stack(
                                [
                                    latents
                                    for _, latents, _ in bucket[start : start + window_size]
                                ]
                            ).to(self.device, dtype=torch.float32, non_blocking=True),
                            video_timestep=torch.stack(
                                [
                                    times
                                    for _, _, times in bucket[start : start + window_size]
                                ]
                            ).to(self.device, dtype=torch.float32, non_blocking=True),
                        ).float()
                        for start in range(0, len(bucket), window_size)
                    ]
                )
                doubled = features.double()
                stats[0] = float(doubled.shape[0])
                stats[2 : 2 + dim] = doubled.sum(dim=0)
                stats[2 + dim :] = doubled.square().sum(dim=0)
        if self.world_size > 1:
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            dist.broadcast(stats, src=0)

        metrics: dict[str, float] = {}
        count = float(stats[0])
        install = count >= 2.0 and not (float(stats[1]) > 0.0 and bool(norm.initialized))
        if install:
            mean = stats[2 : 2 + dim] / count
            variance = (stats[2 + dim :] / count - mean.square()).clamp_min(0.0)
            variance = variance * (count / (count - 1.0))
            if bool(norm.initialized):
                scale = float(norm.running_var.mean().clamp_min(1e-12).sqrt())
                shift = float((mean.float() - norm.running_mean).pow(2).mean().sqrt())
                metrics["head/chunk_norm_drift"] = shift / scale
            norm.update(mean.float(), variance.float())

        levels = torch.zeros(3, dtype=torch.float64, device=self.device)
        raw: torch.Tensor | None = None
        with torch.autocast(device_type="cuda", enabled=False):
            if install and features is not None:
                raw = self.policy.mean_head(norm(features)).squeeze(-1).double()
                levels[0] = float(raw.numel())
                levels[1] = raw.sum()
                levels[2] = raw.square().sum()
        if self.world_size > 1:
            dist.all_reduce(levels, op=dist.ReduceOp.SUM)
            dist.broadcast(levels, src=0)
        profile = self._chunk_profile()

        pool = float(levels[0])
        if pool < 2.0:
            return metrics
        level = levels[1] / pool
        spread = (levels[2] / pool - level.square()).clamp_min(0.0)
        deviation = float((spread * pool / (pool - 1.0)).sqrt())
        budget = float(self.policy.state_scale)
        scale = min(1.0, budget / max(deviation, 1.0e-6))
        metrics["head/chunk_level"] = float(level)
        metrics["head/chunk_sd"] = deviation
        metrics["head/chunk_scale"] = scale
        metrics["head/chunk_eff_sd"] = deviation * scale
        previous, self._state_outputs = self._state_outputs, {}
        if raw is not None:
            keys = [key for key, _, _ in bucket]
            executed = ((raw - level) * scale).tolist()
            metrics.update(self._track_state_output(executed, keys, previous))
            metrics.update(self._state_term_spread(executed, keys))
            metrics.update(self._chunk_profile_metrics(profile, executed, keys))
            metrics.update(self._ceiling_dead_fraction(executed))
            metrics["episode/state_sd"] = deviation * scale
            metrics["episode/state_mean"] = 0.0
        self.policy.set_state_transform(level=level.float(), scale=scale)
        return metrics

    @staticmethod
    def _state_term_spread(
        executed: list[float], keys: list[tuple[int, int]]
    ) -> dict[str, float]:
        by_chunk: dict[int, list[float]] = {}
        for (_, index), value in zip(keys, executed):
            by_chunk.setdefault(int(index), []).append(value)
        if len(by_chunk) < 2:
            return {}
        means = {index: sum(values) / len(values) for index, values in by_chunk.items()}
        centre = sum(means.values()) / len(means)
        between = math.sqrt(
            sum((value - centre) ** 2 for value in means.values()) / len(means)
        )
        residuals = [value - means[int(index)] for (_, index), value in zip(keys, executed)]
        within = math.sqrt(sum(value * value for value in residuals) / len(residuals))
        return {"head/chunk_sd_between": between, "head/chunk_sd_within": within}

    def _ceiling_dead_fraction(self, executed: list[float]) -> dict[str, float]:
        if self.policy.composition != "log_multiplicative" or not executed:
            return {}
        sigma = float(
            self.policy.log_std.detach()
            .clamp(self.policy.min_log_std, self.policy.max_log_std)
            .exp()
            .mean()
        )
        spread = sigma * math.sqrt(2.0)
        at_mean = sum(1.0 for value in executed if value >= 0.0) / len(executed)
        sampled = sum(0.5 * math.erfc(-value / spread) for value in executed) / len(
            executed
        )
        return {"head/chunk_dead_mean": at_mean, "head/chunk_dead_sampled": sampled}

    def _track_state_output(
        self,
        executed: list[float],
        keys: list[tuple[int, int]],
        previous: dict[tuple[int, int], float],
    ) -> dict[str, float]:
        moved = [
            value - previous[key] for key, value in zip(keys, executed) if key in previous
        ]
        self._state_outputs.update(zip(keys, executed))
        if not moved:
            return {}
        return {
            "head/chunk_out_drift": math.sqrt(
                sum(value * value for value in moved) / len(moved)
            )
        }

    @torch.no_grad()
    def _accumulate_preference(
        self, picked: list[tuple[GateTrajectory, float]]
    ) -> None:
        if self._preference.numel() == 0:
            return
        for slot, seed in enumerate(self.train_scene_pool):
            if self._preference_seeds[slot] != seed:
                self._preference_seeds[slot] = seed
                self._preference[slot] = 0.0
        self._preference *= self._PREFERENCE_DECAY
        if not picked:
            return

        slots = {seed: slot for slot, seed in enumerate(self._preference_seeds)}
        members: dict[int, list[int]] = {}
        for index, (trajectory, _) in enumerate(picked):
            seed = trajectory.metadata.get("env_seed")
            if seed is not None:
                members.setdefault(int(seed), []).append(index)
        for seed, rows in members.items():
            slot = slots.get(seed)
            if slot is None or len(rows) < 4:
                continue
            offsets = torch.tensor(
                [float(picked[i][0].episode_offset) for i in rows], dtype=torch.float64
            )
            rewards = torch.tensor(
                [float(picked[i][0].reward) for i in rows], dtype=torch.float64
            )
            centered = offsets - offsets.mean()
            denominator = float(centered.dot(centered))
            if denominator <= 0.0 or float(rewards.std()) == 0.0:
                continue
            self._preference[slot, 0] += float(centered.dot(rewards - rewards.mean()))
            self._preference[slot, 1] += denominator

    def _preference_metrics(self) -> dict[str, float]:
        if self._preference.numel() == 0:
            return {}
        stats = self._preference.clone()
        if self.world_size > 1:
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        live = stats[:, 1] > 0.0
        if int(live.sum()) < self._PREFERENCE_MIN_SCENES:
            return {}
        preference = stats[live, 0] / stats[live, 1]
        return {
            "head/pref_sd": float(preference.std()),
            "head/pref_scenes": float(int(live.sum())),
        }

    @torch.no_grad()
    def _accumulate_chunk_preference(
        self, picked: list[tuple[GateTrajectory, float]]
    ) -> None:
        if self._chunk_preference.numel() == 0:
            return
        for slot, seed in enumerate(self.train_scene_pool):
            if self._chunk_preference_seeds[slot] != seed:
                self._chunk_preference_seeds[slot] = seed
                self._chunk_preference[slot] = 0.0
        self._chunk_preference *= self._PREFERENCE_DECAY
        if not picked or self._decision_interval() > 0:
            return

        horizon = self._chunk_preference.shape[1]
        slots = {seed: slot for slot, seed in enumerate(self._chunk_preference_seeds)}
        members: dict[int, list[int]] = {}
        for index, (trajectory, _) in enumerate(picked):
            seed = trajectory.metadata.get("env_seed")
            if seed is not None:
                members.setdefault(int(seed), []).append(index)
        for seed, rows in members.items():
            slot = slots.get(seed)
            if slot is None or len(rows) < 2:
                continue
            rewards = torch.tensor(
                [float(picked[i][0].reward) for i in rows], dtype=torch.float64
            )
            if float(rewards.std()) == 0.0:
                continue
            rewards = rewards - rewards.mean()
            shapes = []
            for i in rows:
                gates = torch.tensor(
                    [float(chunk.gates.mean()) for chunk in picked[i][0].chunks[:horizon]],
                    dtype=torch.float64,
                )
                shapes.append(gates - gates.mean() if gates.numel() else gates)
            for index in range(horizon):
                present = [row for row, shape in enumerate(shapes) if index < shape.numel()]
                if len(present) < 2:
                    continue
                values = torch.stack([shapes[row][index] for row in present])
                values = values - values.mean()
                deviation = rewards[present]
                self._chunk_preference[slot, index, 0] += float(values.dot(deviation))
                self._chunk_preference[slot, index, 1] += float(values.dot(values))
                self._chunk_preference[slot, index, 2] += float(len(present))

    def _chunk_profile(self) -> tuple[torch.Tensor, torch.Tensor, float] | None:
        if self._chunk_preference.numel() == 0:
            return None
        stats = self._chunk_preference
        if self.world_size > 1:
            stats = stats.to(self.device)
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            stats = stats.cpu()
        pooled = stats.sum(dim=0)
        support = pooled[:, 2]
        if float(support.max()) <= 0.0:
            return None
        seen = support > 0.0
        profile = torch.where(
            seen, pooled[:, 0] / pooled[:, 1].clamp_min(1.0e-12), torch.zeros_like(support)
        )
        variance = float((profile.square() * pooled[:, 1]).sum() / support.max())
        if variance <= 0.0:
            return None
        return profile, support, math.sqrt(variance)

    def _chunk_profile_metrics(
        self,
        profile: tuple[torch.Tensor, torch.Tensor, float] | None,
        executed: list[float],
        keys: list[tuple[int, int]],
    ) -> dict[str, float]:
        if profile is None:
            return {}
        profile, support, projection_sd = profile
        horizon = profile.numel()
        level = (
            float(self.policy.episode_offset_mean)
            if self.policy.episode_offset_enabled
            else 0.0
        )
        totals = torch.zeros(horizon, dtype=torch.float64)
        counts = torch.zeros(horizon, dtype=torch.float64)
        for (_, index), value in zip(keys, executed):
            if index < horizon:
                totals[index] += 1.0 / (1.0 + math.exp(-(level + value)))
                counts[index] += 1.0
        seen = counts > 0.0
        if int(seen.sum()) < 2:
            return {}
        policy = torch.zeros(horizon, dtype=torch.float64)
        policy[seen] = totals[seen] / counts[seen]
        policy[seen] -= policy[seen].mean()
        metrics = {
            "head/chunk_proj": float(policy.dot(profile)) / projection_sd,
            "head/chunk_proj_sd": projection_sd,
            "head/chunk_support": float(support.min() / support.max()),
        }
        measured = profile[seen] - profile[seen].mean()
        carried = policy[seen]
        norm = float(measured.norm() * carried.norm())
        if norm > 0.0:
            metrics["head/chunk_align"] = float(measured.dot(carried)) / norm
        return metrics

    def _episode_offset_backward(
        self,
        trajectories: list[GateTrajectory],
        advantages: torch.Tensor,
        global_rollouts: float,
    ) -> dict[str, float]:
        picked = [
            (trajectory, float(advantage))
            for trajectory, advantage in zip(trajectories, advantages)
            if trajectory.episode_offset is not None
            and float(advantage) != 0.0
            and trajectory.chunks
        ]
        totals = torch.zeros(3, dtype=torch.float64, device=self.device)
        if picked and global_rollouts > 0.0:
            offsets = torch.tensor(
                [float(trajectory.episode_offset) for trajectory, _ in picked],
                device=self.device,
                dtype=torch.float32,
            )
            old_log_probs = torch.tensor(
                [float(trajectory.episode_old_log_prob) for trajectory, _ in picked],
                device=self.device,
                dtype=torch.float32,
            )
            advantage = torch.tensor(
                [value for _, value in picked], device=self.device, dtype=torch.float32
            )
            decisions = torch.tensor(
                [max(1.0, float(trajectory.num_decisions)) for trajectory, _ in picked],
                device=self.device,
                dtype=torch.float32,
            )
            objective, diagnostics = clipped_grpo_objective(
                new_log_probs=self.policy.episode_log_prob(offsets),
                old_log_probs=old_log_probs,
                reference_log_probs=None,
                advantages=advantage,
                clip_range=float(self.config.grpo.clip_range),
                kl_coefficient=0.0,
                advantage_clip=float(self.config.grpo.advantage_clip),
            )
            ((objective / decisions).sum() / global_rollouts).backward()
            totals[0] += diagnostics["ratio"].sum().double()
            totals[1] += diagnostics["clip_fraction"].sum().double()
            totals[2] += float(len(picked))
        self._accumulate_preference(picked)
        self._accumulate_chunk_preference(picked)

        if self.world_size > 1:
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        count = float(totals[2])
        if count <= 0.0:
            return {}
        return {
            "episode/ratio": float(totals[0] / count),
            "episode/clip_fraction": float(totals[1] / count),
            "episode/local_count": float(len(picked)),
            **self._preference_metrics(),
        }

    def _optimize_chunk_policy(
        self, trajectories: list[GateTrajectory], advantages: torch.Tensor
    ) -> dict[str, float]:
        if advantages.ndim != 1 or len(trajectories) != advantages.numel():
            raise ValueError("Each chunk-policy trajectory needs exactly one advantage.")

        samples, active_advantages = [], []
        for trajectory, advantage in zip(trajectories, advantages):
            if trajectory.pattern_sample is None:
                if not trajectory.metadata.get("padded", False):
                    raise ValueError("Chunk-policy rollout is missing its sampled schedule.")
                continue
            if trajectory.chunks:
                raise ValueError("Chunk-policy trajectories must not contain latent chunks.")
            if float(advantage) != 0.0:
                samples.append(trajectory.pattern_sample)
                active_advantages.append(float(advantage))

        valid = torch.tensor(float(len(samples)), device=self.device)
        if self.world_size > 1:
            dist.all_reduce(valid, op=dist.ReduceOp.SUM)
        global_count = float(valid)
        metrics = {
            "policy_loss": 0.0,
            "reference_kl": 0.0,
            "ratio": 1.0,
            "clip_fraction": 0.0,
            "grad_norm": 0.0,
            "optimizer_steps": 0,
            "local_decision_updates": 0,
            "global_valid_rollouts": global_count,
        }
        self.optimizer.zero_grad(set_to_none=True)

        if global_count == 0:
            return metrics

        actions = [sample.pre_squash_actions.to(self.device) for sample in samples]
        old = torch.tensor(
            [float(sample.old_log_probs.sum()) for sample in samples],
            device=self.device,
            dtype=torch.float32,
        )
        advantage = torch.tensor(active_advantages, device=self.device, dtype=torch.float32)
        totals = torch.zeros(4, device=self.device, dtype=torch.float64)
        epochs = int(self.config.grpo.ppo_epochs)
        self.policy.train()

        for _ in range(epochs):
            if actions:
                new = torch.stack([self.policy.log_prob(action).sum() for action in actions])
                objective, diagnostics = clipped_grpo_objective(
                    new_log_probs=new,
                    old_log_probs=old,
                    reference_log_probs=None,
                    advantages=advantage,
                    clip_range=float(self.config.grpo.clip_range),
                    kl_coefficient=0.0,
                    advantage_clip=float(self.config.grpo.advantage_clip),
                )
                (objective.sum() / global_count).backward()
                for index, key in enumerate(("policy_loss", "reference_kl", "ratio", "clip_fraction")):
                    totals[index] += diagnostics[key].sum().double()

            self._reduce_gradients()
            group_norms = self._clip_gradients(error_if_nonfinite=True)
            for name, value in group_norms.items():
                key = f"grad_norm/{name}"
                metrics[key] = max(metrics.get(key, 0.0), value)
            metrics["grad_norm"] = max(metrics["grad_norm"], max(group_norms.values()))
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)

        if self.world_size > 1:
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        for index, key in enumerate(("policy_loss", "reference_kl", "ratio", "clip_fraction")):
            metrics[key] = float(totals[index] / (global_count * epochs))
        metrics["optimizer_steps"] = epochs
        metrics["local_decision_updates"] = sum(action.numel() for action in actions) * epochs
        self.policy.eval()
        return metrics

    def _gather_eval_gate_records(
        self,
        episodes: list[tuple[int, float, str]],
        gate_traces: list[list[list[float]]],
        *,
        mode: str,
    ) -> list[dict[str, Any]]:
        if len(episodes) != len(gate_traces):
            raise ValueError("Eval episodes and gate traces are not aligned.")
        if mode not in {"deterministic", "stochastic"}:
            raise ValueError(f"Unknown eval mode: {mode!r}.")
        seed_indices = {seed: index for index, seed in enumerate(self.eval_seeds)}
        local_records = [
            {
                "mode": mode,
                "task": self.task_name,
                "scene_index": seed_indices[seed],
                "seed": seed,
                "reward": reward,
                "instruction": instruction,
                "gpu": self.gpu,
                "gates": gates,
            }
            for (seed, reward, instruction), gates in zip(episodes, gate_traces)
        ]
        if any(not record["gates"] for record in local_records):
            raise RuntimeError("Every eval scene must contain at least one gate-policy forward.")
        if self.world_size > 1:
            gathered: list[list[dict[str, Any]] | None] = [None] * self.world_size
            dist.all_gather_object(gathered, local_records)
            records = [record for shard in gathered if shard is not None for record in shard]
        else:
            records = local_records
        expected = int(self.config.evaluation.num_seeds)
        identities = {(record["task"], record["seed"]) for record in records}
        if len(records) != expected or len(identities) != expected:
            raise RuntimeError(
                f"Expected {expected} unique eval scene traces, got "
                f"{len(records)} rows/{len(identities)} unique scenes."
            )
        task_order = {task: index for index, (task, _) in enumerate(self.task_spec)}
        records.sort(key=lambda row: (task_order[row["task"]], row["scene_index"]))
        return records

    def _collect_step(self, step: int):
        generations = int(self.config.grpo.num_generations)
        needed_scenes = int(self.config.grpo.num_env_seeds)
        retries_allowed = int(self.config.rollout.mix_retry_give_up)
        scenes = self._scene_seeds(step)
        trajectories: list[GateTrajectory] = []
        rewards: list[float] = []
        scene_reports: list[tuple[int, int, int]] = []
        used_scenes = retries = preparation_failures = degenerate = 0
        attempted_successes = attempted_rollouts = 0
        max_preparation_failures = max(needed_scenes * 20, 20)
        derived_width = max(
            task_rollout_chunks(
                task,
                int(self.config.rollout.action_horizon),
                0,
            )
            for task, _ in self.task_spec
        )
        seed_span = 17 * generations + max(
            [int(self.config.rollout.num_chunks), derived_width]
        )
        attempts_per_step = needed_scenes + retries_allowed
        instruction_override = self.config.rollout.get("instruction", None)
        save_videos = (
            int(self.config.rollout.video_every) > 0
            and int(self.config.rollout.video_samples) > 0
            and (step + 1) % int(self.config.rollout.video_every) == 0
        )
        videos_left = (
            min(int(self.config.rollout.video_samples), generations)
            if save_videos and self.rank < 2
            else 0
        )
        video_dir = self.output_dir / "videos" / f"step_{step + 1:06d}"
        if videos_left:
            video_dir.mkdir(parents=True, exist_ok=True)

        while (
            used_scenes < needed_scenes
            and retries < retries_allowed
            and preparation_failures < max_preparation_failures
        ):
            drawn_scene = next(scenes, None)
            if drawn_scene is None:
                break
            slot, env_seed = drawn_scene
            try:
                instruction = self.rollout.prepare_seed(
                    env_seed,
                    instruction=None if instruction_override is None else str(instruction_override),
                    keep_alive=True,
                )
            except Exception as exc:
                preparation_failures += 1
                if slot is not None:
                    scene_reports.append((slot, env_seed, -1))
                logger.warning(f"[GRPO] Skip unstable seed {env_seed}: {exc}")
                continue
            if env_seed in self.eval_seed_blacklist:
                raise AssertionError(f"Training seed {env_seed} overlaps held-out eval.")
            attempt_id = (
                (step * self.world_size + self.rank) * attempts_per_step
                + used_scenes
                + retries
            )
            diffusion_noise_base = (
                int(self.config.train.seed) + attempt_id * seed_span
            )
            gate_noise_base = self._gate_noise_base(
                train_seed=int(self.config.train.seed),
                attempt_id=attempt_id,
                num_generations=generations,
                chunk_stride=max(self.chunks_by_task.values()),
            )
            episode_noise_base = self._episode_noise_base(
                train_seed=int(self.config.train.seed),
                attempt_id=attempt_id,
                num_generations=generations,
            )
            record_members = set(range(videos_left))
            videos_left = 0
            try:
                scene_trajectories, scene_rewards = self.rollout.collect_group(
                    env_seed=env_seed,
                    instruction=instruction,
                    diffusion_noise_base=diffusion_noise_base,
                    gate_noise_base=gate_noise_base,
                    episode_noise_base=episode_noise_base,
                    record_members=record_members,
                    video_dir=video_dir if record_members else None,
                )
            except Exception as exc:
                preparation_failures += 1
                if slot is not None:
                    scene_reports.append((slot, env_seed, -1))
                logger.warning(
                    f"[GRPO] Drop seed {env_seed} mid-rollout "
                    f"({type(exc).__name__}): {exc}"
                )
                continue
            scene_successes = sum(reward > 0.5 for reward in scene_rewards)
            if slot is not None:
                scene_reports.append((slot, env_seed, int(scene_successes)))
            attempted_successes += scene_successes
            attempted_rollouts += len(scene_rewards)
            mixed = group_is_mixed(scene_rewards)
            if not mixed:
                degenerate += 1
            accepted = mixed or int(self.config.rollout.scene_pool) > 0
            if accepted:
                trajectories.extend(scene_trajectories)
                rewards.extend(scene_rewards)
                used_scenes += 1
            else:
                retries += 1
                outcome = (
                    "all_failed"
                    if scene_successes == 0
                    else (
                        "all_succeeded"
                        if scene_successes == len(scene_rewards)
                        else "uniform_reward"
                    )
                )
                logger.info(
                    f"[GRPO] seed={env_seed} flat group ({outcome}, "
                    f"successes={scene_successes}/{len(scene_rewards)}, "
                    f"reward={scene_rewards[0]:.4f}); "
                    f"retry {retries}/{retries_allowed}."
                )

        while used_scenes < needed_scenes:
            for member in range(generations):
                trajectories.append(
                    GateTrajectory(
                        chunks=[],
                        reward=0.0,
                        metadata={
                            "task_name": self.task_name,
                            "member_index": member,
                            "success": False,
                            "sim_steps": 0,
                            "num_replans": 0,
                            "padded": True,
                        },
                    )
                )
                rewards.append(0.0)
            used_scenes += 1

        self._vet_scene_pool(step, scene_reports)
        return (
            trajectories,
            rewards,
            {
                "degenerate_groups": degenerate,
                "scene_retries": retries,
                "preparation_failures": preparation_failures,
                "attempted_successes": attempted_successes,
                "attempted_rollouts": attempted_rollouts,
                "mixed_groups": used_scenes,
                **(
                    {}
                    if self.scene_in_band is None
                    else {"scene/in_band": float(self.scene_in_band)}
                ),
            },
        )

    def _summarize_eval_episodes(
        self, episodes: list[tuple[int, float, str]]
    ) -> dict[str, Any]:
        tasks = [task for task, _ in self.task_spec]
        stats = torch.zeros(3 * len(tasks), dtype=torch.float64, device=self.device)
        task_index = tasks.index(self.task_name)
        rewards = [reward for _, reward, _ in episodes]
        stats[3 * task_index : 3 * task_index + 3] = torch.tensor(
            [sum(value > 0.5 for value in rewards), sum(rewards), len(rewards)],
            device=self.device,
            dtype=torch.float64,
        )
        if self.world_size > 1:
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        values = stats.tolist()
        per_task = {
            task: (
                {
                    "success_rate": values[3 * index] / values[3 * index + 2],
                    "mean_reward": values[3 * index + 1] / values[3 * index + 2],
                }
                if values[3 * index + 2]
                else None
            )
            for index, task in enumerate(tasks)
        }
        count = max(1.0, sum(values[2::3]))
        return {
            "success_rate": sum(values[0::3]) / count,
            "mean_reward": sum(values[1::3]) / count,
            "per_task": per_task,
        }

    def _evaluate_fixed_gate_baselines(self) -> None:
        gates = [
            float(value)
            for value in OmegaConf.select(
                self.config, "evaluation.fixed_gate_baselines", default=[]
            )
            or []
        ]
        if not gates:
            return
        target = OmegaConf.select(self.config, "evaluation.baseline_target_run", default=None)
        target_dir = Path(str(target)).expanduser() if target else self.output_dir
        if not target_dir.is_dir():
            raise FileNotFoundError(f"Baseline target run directory not found: {target_dir}.")
        if not self.eval_seeds:
            raise ValueError("Fixed-gate baselines need `evaluation.num_seeds > 0`.")

        rows: list[dict[str, Any]] = []
        for gate in gates:
            started = time.perf_counter()
            finish: list[tuple[int, int] | None] = []
            episodes, _ = self.rollout.evaluate_seeds(
                self.rank_eval_seeds,
                eval_replan_steps=int(self.config.evaluation.replan_steps),
                instruction=self.config.rollout.get("instruction", None),
                fixed_gate=gate,
                finish_out=finish,
                spare_seeds=self.rank_eval_spares,
            )
            summary = self._summarize_eval_episodes(episodes)
            if len(finish) != len(episodes):
                raise RuntimeError(
                    f"Episode/finish length mismatch: {len(episodes)} vs {len(finish)}."
                )
            local = {
                int(seed): (int(reward > 0.5), *(ended or (None, None)))
                for (seed, reward, _), ended in zip(episodes, finish)
            }
            if self.world_size > 1:
                gathered: list[dict[int, tuple] | None] = [None] * self.world_size
                dist.all_gather_object(gathered, local)
                scenes = {k: v for part in gathered if part for k, v in part.items()}
            else:
                scenes = local
            if len(scenes) != len(self.eval_seeds):
                raise RuntimeError(
                    f"Fixed-gate baseline covered {len(scenes)} scenes, "
                    f"expected {len(self.eval_seeds)}."
                )
            rows.append(
                {
                    "gate": gate,
                    "scenes": {
                        str(seed): value[0] for seed, value in sorted(scenes.items())
                    },
                    "scene_finish": {
                        str(seed): {"chunk": value[1], "sim_steps": value[2]}
                        for seed, value in sorted(scenes.items())
                    },
                    "protocol": self.eval_protocol,
                    "replan_steps": int(self.config.evaluation.replan_steps),
                    "action_budget": self.rollout.eval_step_limit,
                    "max_denoise_batch": self.rollout.max_denoise_batch,
                    "success_rate": summary["success_rate"],
                    "mean_reward": summary["mean_reward"],
                    "per_task": summary["per_task"],
                    "task": self.task_name,
                    "run_dir": str(target_dir),
                    "eval_seeds": list(self.eval_seeds),
                    "seconds": time.perf_counter() - started,
                }
            )
            if self.is_main_process:
                logger.info(
                    f"[baseline gate={gate:g}] success={summary['success_rate']:.4f} "
                    f"over {len(self.eval_seeds)} held-out scenes "
                    f"({rows[-1]['seconds']:.0f}s)"
                )

        if self.is_main_process:
            path = target_dir / "eval_baselines.jsonl"
            with path.open("w", encoding="utf-8") as file:
                for row in rows:
                    file.write(json.dumps(row) + "\n")
            logger.info(f"[baseline] wrote {len(rows)} rows to {path}")

    def _eval_gate_metrics(self, gate_records: list[dict[str, Any]]) -> dict[str, float]:
        result = self._chunk_profile()
        deterministic = [row for row in gate_records if row["mode"] == "deterministic"]
        if not deterministic:
            return {}
        horizon = 0 if result is None else result[0].numel()
        totals = torch.zeros(horizon, dtype=torch.float64)
        counts = torch.zeros(horizon, dtype=torch.float64)
        extreme = seen = 0
        for row in deterministic:
            gates = [sum(step) / len(step) for step in row["gates"] if step]
            for step in row["gates"]:
                extreme += sum(1 for value in step if not 0.2 <= value <= 0.8)
                seen += len(step)
            if not gates:
                continue
            level = sum(gates) / len(gates)
            for index, value in enumerate(gates[:horizon]):
                totals[index] += value - level
                counts[index] += 1.0
        metrics = {"gate/frac_extreme": extreme / seen if seen else 0.0}
        visible = counts > 0.0
        if result is None or int(visible.sum()) < 2:
            return metrics
        profile, _, projection_sd = result
        policy = torch.zeros(horizon, dtype=torch.float64)
        policy[visible] = totals[visible] / counts[visible]
        policy[visible] -= policy[visible].mean()
        metrics["head/chunk_proj_eval"] = float(policy.dot(profile)) / projection_sd
        measured = profile[visible] - profile[visible].mean()
        carried = policy[visible]
        norm = float(measured.norm() * carried.norm())
        if norm > 0.0:
            metrics["head/chunk_align_eval"] = float(measured.dot(carried)) / norm
        return metrics

    def _evaluate_seeds_for_mode(
        self, seeds: list[int], *, mode: str
    ) -> tuple[list[tuple[int, float, str]], list[list[list[float]]]]:
        stochastic = mode == "stochastic"
        replan_steps = int(self.config.evaluation.replan_steps)
        instruction = self.config.rollout.get("instruction", None)

        return self.rollout.evaluate_seeds(
            seeds,
            eval_replan_steps=replan_steps,
            instruction=instruction,
            stochastic_gate=stochastic,
            spare_seeds=self.rank_eval_spares,
        )

    def _gate_direction_metrics(self, records: list[dict[str, Any]]) -> dict[str, float]:
        labels = OmegaConf.select(self.config, "evaluation.gate_direction_labels", default=None)
        if not labels or not self.is_main_process:
            return {}
        path = Path(str(labels)).expanduser()
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[2] / path
        if not path.is_file():
            raise FileNotFoundError(
                f"`evaluation.gate_direction_labels` points at {path}, which is missing. "
                "Write it with a fixed-gate baseline run first."
            )
        by_gate: dict[float, dict[int, int]] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if "scenes" in row:
                by_gate[float(row["gate"])] = {int(k): int(v) for k, v in row["scenes"].items()}
        if not {0.0, 1.0} <= set(by_gate):
            raise ValueError(f"{path} needs per-scene rows for both gamma 0 and gamma 1.")

        gate = {}
        for record in records:
            if record["mode"] != "deterministic":
                continue
            per_replan = [float(entry[0]) for entry in record["gates"] if entry]
            if per_replan:
                gate[int(record["seed"])] = sum(per_replan) / len(per_replan)
        wants = {
            seed: by_gate[0.0][seed] - by_gate[1.0][seed]
            for seed in gate
            if seed in by_gate[0.0] and seed in by_gate[1.0]
        }
        decidable = [seed for seed, value in wants.items() if value != 0]
        needs_future = [seed for seed in decidable if wants[seed] < 0]
        if len(decidable) < 4 or not needs_future or len(gate) < 8:
            return {}

        import statistics

        order = sorted(gate, key=lambda seed: gate[seed])
        low = set(order[: len(order) // 2])
        observed = sum(1 for seed in needs_future if seed in low)
        generator = random.Random(0)
        pool = list(gate)
        draws = []
        for _ in range(4000):
            picked = set(generator.sample(pool, len(low)))
            draws.append(sum(1 for seed in needs_future if seed in picked))
        return {
            "direction/needs_future_gated_low": float(observed),
            "direction/needs_future_total": float(len(needs_future)),
            "direction/expected_at_random": float(statistics.mean(draws)),
            "direction/p_value": float(sum(1 for value in draws if value <= observed) / len(draws)),
            "direction/wants_off_gated_low": float(
                sum(1 for seed in decidable if wants[seed] > 0 and seed in low)
            ),
            "direction/wants_off_total": float(len(decidable) - len(needs_future)),
            "direction/gate_sd": float(statistics.pstdev(gate.values())),
        }

    def _evaluate(
        self, step: int
    ) -> dict[str, dict[str, Any]]:
        results: dict[str, dict[str, Any]] = {}
        gate_records: list[dict[str, Any]] = []
        for mode in self.eval_modes:
            episodes, gate_traces = self._evaluate_seeds_for_mode(self.rank_eval_seeds, mode=mode)
            gate_records.extend(
                self._gather_eval_gate_records(
                    episodes,
                    gate_traces,
                    mode=mode,
                )
            )
            results[mode] = self._summarize_eval_episodes(episodes)

        gate_metrics = self._eval_gate_metrics(gate_records)
        gate_metrics.update(self._gate_direction_metrics(gate_records))
        if self.is_main_process:
            deterministic = results["deterministic"]
            with (self.output_dir / "eval.jsonl").open("a", encoding="utf-8") as file:
                file.write(
                    json.dumps(
                        {
                            "step": step,
                            "protocol": self.eval_protocol,
                            "replan_steps": int(self.config.evaluation.replan_steps),
                            "action_budget": self.rollout.eval_step_limit,
                            "max_denoise_batch": self.rollout.max_denoise_batch,
                            "success_rate": deterministic["success_rate"],
                            "mean_reward": deterministic["mean_reward"],
                            "per_task": deterministic["per_task"],
                            "stochastic": results.get("stochastic"),
                            "gate": gate_metrics,
                        }
                    )
                    + "\n"
                )
        results["deterministic"].update(gate_metrics)
        return results

    def _setup_wandb(self) -> None:
        enabled = bool(OmegaConf.select(self.config, "wandb.enabled", default=False))
        if not self.is_main_process or not enabled:
            return
        cfg = self.config.wandb
        kwargs = {
            "project": str(cfg.project),
            "name": str(cfg.name),
            "mode": str(cfg.mode),
            "dir": self.output_dir.as_posix(),
            "config": OmegaConf.to_container(self.config, resolve=True),
        }
        if cfg.workspace is not None:
            kwargs["entity"] = str(cfg.workspace)
        marker = self.output_dir / "wandb_run_id.txt"
        previous = marker.read_text(encoding="utf-8").strip() if marker.is_file() else ""
        if previous:
            kwargs["id"] = previous
            kwargs["resume"] = "allow"
        try:
            self.wandb_run = wandb.init(**kwargs)
            marker.write_text(f"{self.wandb_run.id}\n", encoding="utf-8")
            self.wandb_run.define_metric("train/step", hidden=True)
            self.wandb_run.define_metric("train/*", step_metric="train/step")
            self.wandb_run.define_metric("eval/step", hidden=True)
            self.wandb_run.define_metric("eval/*", step_metric="eval/step")
        except Exception as exc:
            self.wandb_run = None
            logger.error(
                f"[GRPO] wandb init failed ({type(exc).__name__}): {exc}. "
                "Continuing without wandb."
            )

    def _log_metrics(self, metrics: dict[str, Any], step: int) -> None:
        if self.is_main_process:
            with (self.output_dir / "metrics.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(metrics) + "\n")
            logger.info(
                f"[GRPO step {step}] success={metrics['success_rate']:.3f} "
                f"reward={metrics['mean_reward']:.3f} loss={metrics['policy_loss']:.5f} "
                f"ref_kl={metrics['reference_kl']:.5f} opt_steps={metrics['optimizer_steps']}"
            )
            if self.wandb_run is not None:
                flat = {
                    f"train/{key}": value
                    for key, value in metrics.items()
                    if isinstance(value, (int, float))
                }
                self.wandb_run.log(flat)

    def train(self) -> None:
        self._setup_train()
        if OmegaConf.select(self.config, "evaluation.fixed_gate_baselines", default=None):
            self._evaluate_fixed_gate_baselines()
            return

        max_steps = int(self.config.grpo.max_train_steps)
        eval_interval = int(self.config.evaluation.interval)
        checkpoint_interval = int(self.config.grpo.checkpointing_steps)
        try:
            for step in range(self.start_step, max_steps):
                if int(self.config.evaluation.num_seeds) > 0 and (
                    step == self.start_step or step % eval_interval == 0
                ):
                    eval_start = time.perf_counter()
                    eval_results = self._evaluate(step)
                    if self.is_main_process:
                        self._save_top_eval_checkpoint(step, eval_results)
                        deterministic = eval_results["deterministic"]
                        stochastic = eval_results.get("stochastic")
                        logger.info(
                            f"[GRPO eval {step}] "
                            f"deterministic success={deterministic['success_rate']:.3f} "
                            f"reward={deterministic['mean_reward']:.3f}"
                            + (
                                ""
                                if stochastic is None
                                else (
                                    f" | stochastic success={stochastic['success_rate']:.3f} "
                                    f"reward={stochastic['mean_reward']:.3f}"
                                )
                            )
                            + f" replan={self.config.evaluation.replan_steps} "
                            f"seconds={time.perf_counter() - eval_start:.1f}"
                        )
                        if self.wandb_run is not None:
                            eval_metrics: dict[str, Any] = {
                                "eval/step": step,
                                "eval/success_rate": deterministic["success_rate"],
                                "eval/mean_reward": deterministic["mean_reward"],
                            }
                            if stochastic is not None:
                                eval_metrics.update(
                                    {
                                        "eval/stochastic_success_rate": stochastic["success_rate"],
                                        "eval/stochastic_mean_reward": stochastic["mean_reward"],
                                    }
                                )
                            eval_metrics.update(
                                {
                                    f"eval/{name}": value
                                    for name, value in deterministic.items()
                                    if name.startswith(("head/", "gate/"))
                                }
                            )
                            self.wandb_run.log(eval_metrics)
                        if bool(
                            OmegaConf.select(
                                self.config,
                                "evaluation.keep_best_checkpoint",
                                default=False,
                            )
                        ) and deterministic["success_rate"] > self.best_eval:
                            self.best_eval = deterministic["success_rate"]
                            self._save_best_policy(
                                step=step,
                                success_rate=deterministic["success_rate"],
                                mean_reward=deterministic["mean_reward"],
                            )
                step_start = time.perf_counter()
                (
                    trajectories,
                    reward_values,
                    collection_metrics,
                ) = self._collect_step(step)
                rollout_seconds = time.perf_counter() - step_start
                reward_tensor = torch.tensor(
                    reward_values, device=self.device, dtype=torch.float32
                )
                advantages = compute_group_advantages(
                    reward_tensor,
                    num_generations=int(self.config.grpo.num_generations),
                )

                gathered_advantages = [
                    torch.zeros_like(advantages) for _ in range(self.world_size)
                ]
                if self.world_size > 1:
                    dist.all_gather(gathered_advantages, advantages)
                    all_advantages = torch.cat(gathered_advantages)
                else:
                    all_advantages = advantages
                nonzero_advantages = all_advantages[all_advantages != 0]
                advantage_metrics: dict[str, float] = {}
                if nonzero_advantages.numel():
                    advantage_metrics = {
                        "adv/rms": float(nonzero_advantages.square().mean().sqrt()),
                        "adv/abs_max": float(nonzero_advantages.abs().max()),
                        "adv/clipped_frac": float(
                            (
                                nonzero_advantages.abs()
                                > float(self.config.grpo.advantage_clip)
                            )
                            .double()
                            .mean()
                        ),
                        "adv/trained_frac": float(
                            nonzero_advantages.numel() / all_advantages.numel()
                        ),
                    }
                if bool(self.config.debug) and float(advantages.abs().sum()) == 0.0:
                    advantages = torch.tensor(
                        [1.0 if index % 2 == 0 else -1.0 for index in range(len(advantages))],
                        device=self.device,
                        dtype=torch.float32,
                    )
                generations = int(self.config.grpo.num_generations)
                skipped_groups = sum(
                    not group_is_mixed(reward_values[start : start + generations])
                    for start in range(0, len(reward_values), generations)
                )
                optimization_start = time.perf_counter()
                optimization_metrics = self._optimize_policy(
                    trajectories, advantages, step=step
                )
                optimization_seconds = time.perf_counter() - optimization_start

                gathered_rewards = [torch.zeros_like(reward_tensor) for _ in range(self.world_size)]
                if self.world_size > 1:
                    dist.all_gather(gathered_rewards, reward_tensor)
                    all_rewards = torch.cat(gathered_rewards)
                else:
                    all_rewards = reward_tensor
                attempt = torch.tensor(
                    [
                        collection_metrics["attempted_successes"],
                        collection_metrics["attempted_rollouts"],
                    ],
                    device=self.device,
                    dtype=torch.float64,
                )
                if self.world_size > 1:
                    dist.all_reduce(attempt, op=dist.ReduceOp.SUM)
                gate_values = [
                    float(chunk.gates.mean())
                    for trajectory in trajectories
                    for chunk in trajectory.chunks
                ]

                if isinstance(self.policy, GRPOChunkGatePolicy):
                    gate_values = [
                        float(trajectory.pattern_sample.pre_squash_actions.sigmoid().mean())
                        for trajectory in trajectories if trajectory.pattern_sample is not None
                    ]

                metrics = {
                    "step": step + 1,
                    "task": self.task_name,
                    "success_rate": float((all_rewards > 0.5).float().mean()),
                    "attempted_success_rate": float(attempt[0] / attempt[1].clamp_min(1)),
                    "mean_reward": float(all_rewards.mean()),
                    "reward_std": float(all_rewards.std(unbiased=False)),
                    "gate_mean_local": sum(gate_values) / max(1, len(gate_values)),
                    "policy_log_std": float(
                        self.policy.log_std.detach().clamp(
                            self.policy.min_log_std, self.policy.max_log_std
                        ).mean()
                    ),
                    "skipped_groups": skipped_groups,
                    "rollout_seconds": rollout_seconds,
                    "optimization_seconds": optimization_seconds,
                    "step_seconds": time.perf_counter() - step_start,
                    **collection_metrics,
                    **advantage_metrics,
                    **optimization_metrics,
                }

                if self.episode_offset_enabled:
                    offset = float(self.policy.episode_offset_mean.detach())
                    bias = float(self.policy.mean_head[-1].bias.detach())
                    level = float(metrics.get("episode/state_mean", bias)) + offset
                    metrics["gate_level"] = 1.0 / (
                        1.0 + math.exp(-max(-60.0, min(60.0, level)))
                    )
                    metrics["gate_scene_sd"] = float(metrics.get("episode/state_sd", 0.0))
                    metrics["gate_head_bias"] = bias
                    metrics["episode_offset_mean"] = offset
                    metrics["episode_log_std"] = float(
                        self.policy.episode_log_std.detach().clamp(
                            self.policy.episode_min_log_std,
                            self.policy.episode_max_log_std,
                        )
                    )

                if isinstance(self.policy, GRPOChunkGatePolicy):
                    metrics["gate_pattern"] = (
                        self.policy.mean_logits.detach().sigmoid().cpu().tolist()
                    )
                    metrics["policy_std"] = (
                        self.policy.log_std.detach()
                        .clamp(self.policy.min_log_std, self.policy.max_log_std)
                        .exp().cpu().tolist()
                    )

                self._log_metrics(metrics, step + 1)

                save = (step + 1) % checkpoint_interval == 0 or step + 1 == max_steps
                if save:
                    self._save_checkpoint(step + 1, metrics)
                if self.world_size > 1:
                    dist.barrier(device_ids=[self.device.index or 0])
        finally:
            self.rollout.close()
            if self.wandb_run is not None:
                self.wandb_run.finish()
            if self.world_size > 1 and dist.is_initialized():
                dist.destroy_process_group()
