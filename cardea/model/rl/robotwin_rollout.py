from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Sequence

import torch

from loguru import logger

from cardea.model.adaptive_gate_policy import GRPOAdaptiveGatePolicy, GRPOChunkGatePolicy
from cardea.model.gate_cfg import GateCfgArm, member_records
from cardea.model.rl.grpo import (
    GatePatternSample,
    GateTrajectory,
    eval_gate_seed,
    shaped_reward,
    task_avg_len,
)
from cardea.model.rl.robotwin_env import official_step_limit
from cardea.model.rl.robotwin_io import RoboTwinModelIO
from cardea.model.rl.robotwin_parallel import (
    ParallelRoboTwin,
    WorkerTimeout,
    make_robotwin_env,
)


class RoboTwinAdaptiveGateRollout:
    def __init__(
        self,
        *,
        cfg,
        model,
        processor,
        task_name: str,
        device_id: int,
        num_chunks: int,
        gate_chunk_stride: int,
    ) -> None:
        self.cfg = cfg
        self.task_name = str(task_name)
        self.task_suite_name = "robotwin"
        self.average_steps = task_avg_len(self.task_name)
        self.num_generations = int(cfg.grpo.num_generations)
        self.num_chunks = int(num_chunks)
        self.gate_chunk_stride = int(gate_chunk_stride)
        if self.gate_chunk_stride < self.num_chunks:
            raise ValueError("Gate seed stride must cover every rollout chunk.")
        self.replan_steps = int(cfg.rollout.action_horizon)
        self.max_denoise_batch = max(1, int(cfg.rollout.max_denoise_batch))
        workers = int(cfg.rollout.rollout_workers) or self.num_generations
        workers = max(1, min(workers, self.num_generations))
        self.parallel = bool(cfg.rollout.parallel) and workers > 1
        self.rollout_wave = workers if self.parallel else 0
        self.shared_init_noise = bool(cfg.rollout.shared_init_noise)
        self.io = RoboTwinModelIO(processor=processor, model=model, config=cfg)
        self._retired: set[int] = set()

        self.chunk_policy = (
            model.adaptive_gate_policy
            if isinstance(model.adaptive_gate_policy, GRPOChunkGatePolicy) else None
        )

        self.gate_policy = (
            model.adaptive_gate_policy
            if isinstance(model.adaptive_gate_policy, GRPOAdaptiveGatePolicy) else None
        )
        self.episode_offset_enabled = bool(
            self.gate_policy is not None and self.gate_policy.episode_offset_enabled
        )

        self.reward_type = str(cfg.grpo.get("reward_type", "shaped"))
        if self.reward_type not in {"shaped", "binary"}:
            raise ValueError("grpo.reward_type must be shaped or binary.")

        robotwin_root = Path(str(cfg.rollout.robotwin_root)).expanduser()
        if not robotwin_root.is_absolute():
            robotwin_root = Path(__file__).resolve().parents[3] / robotwin_root
        self.eval_step_limit = official_step_limit(robotwin_root, self.task_name)
        self.env = make_robotwin_env(
            parallel=workers if self.parallel else 1,
            robotwin_root=robotwin_root.resolve(),
            task_name=self.task_name,
            task_config=str(cfg.rollout.task_config),
            instruction_type=str(cfg.rollout.instruction_type),
            action_type="qpos",
            device_id=int(device_id),
        )

    def _reward(self, success: bool, steps: int) -> float:
        if self.reward_type == "binary":
            return float(success)
        return shaped_reward(success, steps, self.average_steps)

    def prepare_seed(
        self,
        seed: int,
        *,
        instruction: str | None = None,
        keep_alive: bool = True,
        pin_instruction: bool = False,
    ) -> str:
        return self.env.prepare_seed(
            int(seed),
            instruction=instruction,
            keep_alive=keep_alive,
            pin_instruction=pin_instruction,
        )

    def _diffusion_seeds(
        self,
        noise_base: int,
        chunk_index: int,
        members: Sequence[int],
    ) -> list[int]:
        stride = 0 if self.shared_init_noise else 17
        return [int(noise_base) + int(member) * stride + int(chunk_index) for member in members]

    def _gate_seeds(
        self,
        noise_base: int,
        chunk_index: int,
        members: Sequence[int],
    ) -> list[int]:
        return [
            int(noise_base)
            + int(member) * self.gate_chunk_stride
            + int(chunk_index)
            for member in members
        ]

    def _episode_gate_seeds(self, noise_base: int, members: Sequence[int]) -> list[int]:
        return [int(noise_base) + int(member) for member in members]

    def _infer_capped(
        self,
        observations,
        instructions,
        diffusion_seeds,
        gate_seeds,
        *,
        stochastic_gate: bool,
        collect_gate_chunks: bool = True,
        chunk_gate_logits: torch.Tensor | None = None,
        episode_gate_offset: torch.Tensor | None = None,
        fixed_gate: float | None = None,
        gate_cfg: GateCfgArm | None = None,
        gate_cfg_baseline: Sequence[float] | None = None,
        gate_cfg_out: list | None = None,
    ):
        if gate_cfg is not None and (fixed_gate is not None):
            raise ValueError("`gate_cfg` excludes `fixed_gate` and imagined-future capture.")
        if gate_cfg_baseline is not None and len(gate_cfg_baseline) != len(observations):
            raise ValueError("`gate_cfg_baseline` must hold one entry per observation.")

        actions, chunks, gate_traces = [], [], []
        for start in range(0, len(observations), self.max_denoise_batch):
            end = min(start + self.max_denoise_batch, len(observations))
            instruction_slice = (
                instructions
                if isinstance(instructions, str)
                else instructions[start:end]
            )

            if fixed_gate is not None:
                fixed_out = self.io.infer_fixed_batch(
                    observations[start:end],
                    instruction_slice,
                    diffusion_seeds=diffusion_seeds[start:end],
                    visual_gate=float(fixed_gate),
                )
                action_batch = fixed_out
                actions.extend(action_batch)
                gate_traces.extend(
                    [[float(fixed_gate)] * int(self.io.num_inference_steps)] * len(action_batch)
                )
                continue

            if gate_cfg is not None:
                records: list = []
                action_batch = self.io.infer_cfg_batch(
                    observations[start:end],
                    instruction_slice,
                    diffusion_seeds=diffusion_seeds[start:end],
                    gate_cfg_scale=gate_cfg.weight_rule(
                        None if gate_cfg_baseline is None else gate_cfg_baseline[start:end]
                    ),
                    gate_cfg_out=records,
                )
                actions.extend(action_batch)
                members = member_records(records, len(action_batch))
                if gate_cfg_out is not None:
                    gate_cfg_out.extend(members)
                gate_traces.extend(
                    [weight] * int(self.io.num_inference_steps) for _, weight in members
                )
                continue

            action_batch, chunk_batch, gate_batch = self.io.infer_batch(
                observations[start:end],
                instruction_slice,
                diffusion_seeds=diffusion_seeds[start:end],
                gate_seeds=None if gate_seeds is None else gate_seeds[start:end],
                stochastic_gate=stochastic_gate,
                collect_gate_chunks=collect_gate_chunks,
                chunk_gate_logits=(
                    None if chunk_gate_logits is None else chunk_gate_logits[start:end]
                ),
                episode_gate_offset=(
                    None if episode_gate_offset is None else episode_gate_offset[start:end]
                ),
            )

            actions.extend(action_batch)
            if chunk_batch is not None:
                chunks.extend(chunk_batch)
            if gate_batch is not None:
                gate_traces.extend(gate_batch)

        return actions, chunks or None, gate_traces or None

    def collect_group(
        self,
        *,
        env_seed: int,
        instruction: str,
        diffusion_noise_base: int,
        gate_noise_base: int,
        episode_noise_base: int | None = None,
        record_members: set[int] | None = None,
        video_dir: Path | None = None,
    ) -> tuple[list[GateTrajectory], list[float]]:
        schedule = old_log_probs = None
        if self.chunk_policy is not None:
            schedule, old_log_probs = self.chunk_policy.sample(
                self._gate_seeds(gate_noise_base, 0, range(self.num_generations))
            )

        episode_offset = episode_old_log_prob = None
        if self.episode_offset_enabled:
            if episode_noise_base is None:
                raise ValueError("Episode-offset sampling needs a dedicated noise base.")
            episode_offset, episode_old_log_prob = self.gate_policy.sample_episode_offset(
                self._episode_gate_seeds(episode_noise_base, range(self.num_generations))
            )

        collect = self._collect_group_parallel if self.parallel else self._collect_group_serial
        trajectories, rewards = collect(
            env_seed=env_seed,
            instruction=instruction,
            diffusion_noise_base=diffusion_noise_base,
            gate_noise_base=gate_noise_base,
            record_members=record_members,
            video_dir=video_dir,
            schedule=schedule,
            episode_offset=episode_offset,
        )

        if episode_offset is not None:
            for member, trajectory in enumerate(trajectories):
                trajectory.episode_offset = (
                    episode_offset[member].detach().float().cpu().clone()
                )
                trajectory.episode_old_log_prob = (
                    episode_old_log_prob[member].detach().float().cpu().clone()
                )

        if schedule is not None:
            for member, trajectory in enumerate(trajectories):
                count = trajectory.metadata["num_replans"]
                trajectory.pattern_sample = GatePatternSample(
                    schedule[member, :count].detach().float().cpu().clone(),
                    old_log_probs[member, :count].detach().float().cpu().clone(),
                )

        return trajectories, rewards

    def _collect_group_parallel(
        self,
        *,
        env_seed: int,
        instruction: str,
        diffusion_noise_base: int,
        gate_noise_base: int,
        record_members: set[int] | None,
        video_dir: Path | None,
        schedule: torch.Tensor | None = None,
        episode_offset: torch.Tensor | None = None,
    ):
        assert isinstance(self.env, ParallelRoboTwin)
        generations = self.num_generations
        width = min(self.env.num_envs, generations)
        record_members = set(record_members or ())
        chunks_by_member: list[list] = [[] for _ in range(generations)]
        rewards = [0.0] * generations
        steps = [0] * generations
        replans = [0] * generations
        instruction = self.env.prepare_seed(
            env_seed, instruction=instruction, keep_alive=True
        )

        for wave_start in range(0, generations, width):
            wave = list(range(wave_start, min(wave_start + width, generations)))
            slots = [member - wave_start for member in wave]
            resets = self.env.reset_many(
                slots,
                [env_seed] * len(wave),
                [instruction] * len(wave),
            )
            observations = {member: copy.deepcopy(obs) for member, (obs, _) in zip(wave, resets)}
            for member in sorted(record_members.intersection(wave)):
                if video_dir is not None:
                    self.env.start_video(
                        member - wave_start,
                        video_dir / f"seed{env_seed}_g{member}.mp4",
                        fps=int(self.cfg.rollout.video_fps),
                        dense=bool(self.cfg.rollout.video_dense),
                        dense_every=int(self.cfg.rollout.video_dense_every),
                    )
            active = list(wave)
            for chunk_index in range(self.num_chunks):
                if not active:
                    break

                action_batch, chunk_batch, _ = self._infer_capped(
                    [observations[member] for member in active],
                    instruction,
                    self._diffusion_seeds(diffusion_noise_base, chunk_index, active),
                    self._gate_seeds(gate_noise_base, chunk_index, active),
                    stochastic_gate=True,
                    collect_gate_chunks=schedule is None,
                    chunk_gate_logits=(
                        None if schedule is None else schedule[active, chunk_index]
                    ),
                    episode_gate_offset=(
                        None if episode_offset is None else episode_offset[active]
                    ),
                )
                if schedule is None:
                    assert chunk_batch is not None

                active_slots = [member - wave_start for member in active]
                next_observations = self.env.step_chunk_many(
                    active_slots,
                    [actions[: self.replan_steps] for actions in action_batch],
                )
                successes = self.env.is_success_many(active_slots)
                step_counts = self.env.num_steps_many(active_slots)
                still_active: list[int] = []
                for batch_index, (member, obs, success, step_count) in enumerate(
                    zip(active, next_observations, successes, step_counts)
                ):
                    if chunk_batch is not None:
                        chunks_by_member[member].append(chunk_batch[batch_index])

                    replans[member] += 1
                    steps[member] = int(step_count)
                    if success:
                        rewards[member] = self._reward(True, int(step_count))
                    else:
                        observations[member] = copy.deepcopy(obs)
                        still_active.append(member)
                active = still_active

            for member in sorted(record_members.intersection(wave)):
                video_path = self.env.stop_video(member - wave_start)
                if video_path is not None:
                    video_path.rename(
                        video_path.with_name(
                            f"seed{env_seed}_g{member}_r{rewards[member]:.2f}_"
                            f"succ{int(rewards[member] > 0.5)}_steps{steps[member]}.mp4"
                        )
                    )

        trajectories = [
            GateTrajectory(
                chunks=chunks_by_member[member],
                reward=float(rewards[member]),
                metadata={
                    "task_name": self.task_name,
                    "env_seed": int(env_seed),
                    "member_index": member,
                    "success": bool(rewards[member] > 0.5),
                    "sim_steps": int(steps[member]),
                    "num_replans": replans[member],
                },
            )
            for member in range(generations)
        ]
        return trajectories, rewards

    def _collect_group_serial(
        self,
        *,
        env_seed: int,
        instruction: str,
        diffusion_noise_base: int,
        gate_noise_base: int,
        record_members: set[int] | None,
        video_dir: Path | None,
        schedule: torch.Tensor | None = None,
        episode_offset: torch.Tensor | None = None,
    ):
        generations = self.num_generations
        record_members = set(record_members or ())
        first_obs, instruction = self.env.reset(env_seed, instruction=instruction)
        self.env.close(clear_cache=False)
        chunks_by_member: list[list] = [[] for _ in range(generations)]
        action_history: list[list] = [[] for _ in range(generations)]
        rewards = [0.0] * generations
        steps = [0] * generations
        observations = [copy.deepcopy(first_obs) for _ in range(generations)]
        active = list(range(generations))

        for chunk_index in range(self.num_chunks):
            if not active:
                break

            action_batch, chunk_batch, _ = self._infer_capped(
                [observations[member] for member in active],
                instruction,
                self._diffusion_seeds(diffusion_noise_base, chunk_index, active),
                self._gate_seeds(gate_noise_base, chunk_index, active),
                stochastic_gate=True,
                collect_gate_chunks=schedule is None,
                chunk_gate_logits=(
                    None if schedule is None else schedule[active, chunk_index]
                ),
                episode_gate_offset=(
                    None if episode_offset is None else episode_offset[active]
                ),
            )
            if schedule is None:
                assert chunk_batch is not None

            still_active: list[int] = []
            for batch_index, (member, actions) in enumerate(zip(active, action_batch)):
                self.env.reset(env_seed, instruction=instruction)
                for previous in action_history[member]:
                    self.env.step_chunk(previous)
                executed = actions[: self.replan_steps]
                self.env.step_chunk(executed)
                action_history[member].append(executed)

                if chunk_batch is not None:
                    chunks_by_member[member].append(chunk_batch[batch_index])

                steps[member] = int(self.env.num_steps())
                if self.env.is_success():
                    rewards[member] = self._reward(True, steps[member])
                else:
                    observations[member] = copy.deepcopy(self.env.get_obs())
                    still_active.append(member)
                self.env.close(clear_cache=False)
            active = still_active

        for member in sorted(record_members):
            if member >= generations or not action_history[member] or video_dir is None:
                continue
            self.env.reset(env_seed, instruction=instruction)
            output_path = self.env.start_video(
                video_dir / f"seed{env_seed}_g{member}.mp4",
                fps=int(self.cfg.rollout.video_fps),
                dense=bool(self.cfg.rollout.video_dense),
                dense_every=int(self.cfg.rollout.video_dense_every),
            )
            try:
                for actions in action_history[member]:
                    self.env.step_chunk(actions)
            finally:
                video_path = self.env.stop_video()
                self.env.close(clear_cache=False)
            if video_path is not None:
                video_path.rename(
                    output_path.with_name(
                        f"seed{env_seed}_g{member}_r{rewards[member]:.2f}_"
                        f"succ{int(rewards[member] > 0.5)}_steps{steps[member]}.mp4"
                    )
                )
        self.env.close(clear_cache=True)

        trajectories = [
            GateTrajectory(
                chunks=chunks_by_member[member],
                reward=float(rewards[member]),
                metadata={
                    "task_name": self.task_name,
                    "env_seed": int(env_seed),
                    "member_index": member,
                    "success": bool(rewards[member] > 0.5),
                    "sim_steps": int(steps[member]),
                    "num_replans": len(action_history[member]),
                },
            )
            for member in range(generations)
        ]
        return trajectories, rewards

    @staticmethod
    def _eval_noise_base(seed: int, offset: int = 0) -> int:
        return 7_000_000 + int(seed) * 97 + int(offset) * 1_000_003

    def evaluate_seeds(
        self,
        seeds: Sequence[int],
        *,
        eval_replan_steps: int,
        instruction: str | None = None,
        stochastic_gate: bool = False,
        fixed_gate: float | None = None,
        gate_schedule: Sequence[float] | None = None,
        gate_cfg: GateCfgArm | None = None,
        diffusion_seed_offset: int = 0,
        finish_out: list[tuple[int, int] | None] | None = None,
        spare_seeds: Sequence[int] | None = None,
    ) -> tuple[list[tuple[int, float, str]], list[list[list[float]]]]:
        if not seeds:
            return [], []
        if int(diffusion_seed_offset) < 0:
            raise ValueError(f"`diffusion_seed_offset` must be non-negative, got {diffusion_seed_offset}.")
        if fixed_gate is not None:
            if stochastic_gate:
                raise ValueError("`fixed_gate` and `stochastic_gate` are exclusive.")
            if not 0.0 <= float(fixed_gate) <= 1.0:
                raise ValueError(f"`fixed_gate` must be in [0, 1], got {fixed_gate}.")
        if gate_schedule is not None:
            if fixed_gate is not None or stochastic_gate:
                raise ValueError("`gate_schedule` excludes `fixed_gate` and `stochastic_gate`.")
            if self.chunk_policy is not None:
                raise ValueError("`gate_schedule` and a chunk policy both supply gates.")
            if any(not 0.0 <= float(value) <= 1.0 for value in gate_schedule):
                raise ValueError("Every `gate_schedule` entry must be a gamma in [0, 1].")
        if gate_cfg is not None:
            if fixed_gate is not None or gate_schedule is not None or stochastic_gate:
                raise ValueError("`gate_cfg` excludes every gamma arm.")
        if not self.parallel:
            raise RuntimeError("Golden held-out evaluation requires parallel RoboTwin workers.")
        assert isinstance(self.env, ParallelRoboTwin)
        eval_chunks = max(1, math.ceil(self.eval_step_limit / int(eval_replan_steps)))
        if self.chunk_policy is not None and int(eval_replan_steps) != self.replan_steps:
            raise ValueError("Chunk-policy evaluation must use the training replan interval.")
        if stochastic_gate and self.episode_offset_enabled:
            raise NotImplementedError(
                "Stochastic evaluation does not yet sample the episode gate offset."
            )

        if gate_schedule is not None and len(gate_schedule) < eval_chunks:
            raise ValueError(
                f"`gate_schedule` covers {len(gate_schedule)} replans, fewer than the {eval_chunks} "
                "this budget executes."
            )
        if (
            self.chunk_policy is not None
            and fixed_gate is None
            and gate_cfg is None
            and self.chunk_policy.num_chunks < eval_chunks
        ):
            raise ValueError(
                f"The chunk policy covers {self.chunk_policy.num_chunks} replans, fewer than the "
                f"{eval_chunks} this budget executes."
            )

        episodes: list[tuple[int, float, str]] = []
        episode_gate_traces: list[list[list[float]]] = []

        pending = [seed for seed in seeds if seed not in self._retired]
        if len(pending) != len(seeds):
            logger.info(
                f"[rollout] eval skipping {len(seeds) - len(pending)} scene(s) this "
                f"run already retired"
            )
        spares = [
            seed
            for seed in (spare_seeds or ())
            if seed not in set(seeds) and seed not in self._retired
        ]
        budget = len(seeds) + 2 * self.env.num_envs
        while pending:
            batch = pending[: self.env.num_envs]
            try:
                schedule = None
                if (
                    self.chunk_policy is not None
                    and fixed_gate is None
                    and gate_schedule is None
                    and gate_cfg is None
                ):
                    if stochastic_gate:
                        schedule, _ = self.chunk_policy.sample(
                            [eval_gate_seed(seed) for seed in batch]
                        )
                    else:
                        schedule = self.chunk_policy.mean_logits.detach().expand(len(batch), -1)

                slots = list(range(len(batch)))
                instructions = self.env.prepare_seed_many(
                    slots,
                    batch,
                    instruction=instruction,
                    keep_alive=True,
                    pin_instruction=True,
                )
                resets = self.env.reset_many(slots, batch, instructions)
                observations = [copy.deepcopy(obs) for obs, _ in resets]
                rewards = [0.0] * len(batch)
                finish: list[tuple[int, int] | None] = [None] * len(batch)
                gate_traces: list[list[list[float]]] = [[] for _ in batch]
                tr_baseline: dict[int, float] = {}
                active = list(slots)

                for chunk_index in range(eval_chunks):
                    if not active:
                        break

                    active_obs = [observations[index] for index in active]
                    active_instructions = [instructions[index] for index in active]
                    active_seeds = [
                        self._eval_noise_base(batch[index], diffusion_seed_offset) + chunk_index
                        for index in active
                    ]

                    padding = -len(active) % self.max_denoise_batch
                    padded_obs = active_obs + active_obs[:1] * padding
                    padded_instructions = active_instructions + active_instructions[:1] * padding
                    padded_seeds = active_seeds + active_seeds[:1] * padding

                    gate_seeds = (
                        [
                            eval_gate_seed(batch[index], chunk_index)
                            for index in active
                        ]
                        if stochastic_gate
                        else None
                    )
                    padded_gate_seeds = (
                        gate_seeds + gate_seeds[:1] * padding if gate_seeds is not None else None
                    )

                    padded_members = active + active[:1] * padding
                    chunk_logits = None
                    if schedule is not None:
                        chunk_logits = schedule[padded_members, chunk_index]

                    cfg_baseline = cfg_out = None
                    if gate_cfg is not None:
                        cfg_out = []
                        member_seeds = [batch[index] for index in padded_members]
                        if all(seed in tr_baseline for seed in member_seeds):
                            cfg_baseline = [tr_baseline[seed] for seed in member_seeds]

                    chunk_fixed = fixed_gate
                    if gate_schedule is not None:
                        chunk_fixed = float(gate_schedule[chunk_index])

                    action_batch, _, gate_batch = self._infer_capped(
                        padded_obs,
                        padded_instructions,
                        padded_seeds,
                        padded_gate_seeds,
                        stochastic_gate=stochastic_gate,
                        collect_gate_chunks=False,
                        chunk_gate_logits=chunk_logits,
                        fixed_gate=chunk_fixed,
                        gate_cfg=gate_cfg,
                        gate_cfg_baseline=cfg_baseline,
                        gate_cfg_out=cfg_out,
                    )

                    if gate_cfg is not None:
                        for index, (ratio, _) in zip(padded_members, cfg_out):
                            tr_baseline.setdefault(batch[index], ratio)

                    action_batch = action_batch[: len(active)]
                    if gate_batch is None:
                        raise RuntimeError("Adaptive-gate eval returned no gate traces.")
                    gate_batch = gate_batch[: len(active)]

                    executed_batch = [actions[:eval_replan_steps] for actions in action_batch]
                    next_observations = self.env.step_chunk_many(active, executed_batch)
                    successes = self.env.is_success_many(active)
                    step_counts = self.env.num_steps_many(active)
                    still_active: list[int] = []
                    for index, obs, success, step_count, gates in zip(
                        active, next_observations, successes, step_counts, gate_batch
                    ):
                        gate_traces[index].append(gates)
                        if success:
                            rewards[index] = self._reward(True, int(step_count))
                            finish[index] = (chunk_index + 1, int(step_count))
                        else:
                            observations[index] = copy.deepcopy(obs)
                            still_active.append(index)
                    active = still_active

                episodes.extend(zip(batch, rewards, instructions))
                episode_gate_traces.extend(gate_traces)
                if finish_out is not None:
                    finish_out.extend(finish)
            except WorkerTimeout as exc:
                budget -= 1
                if budget <= 0:
                    raise
                bad = exc.seed
                if bad is not None:
                    self._retired.add(bad)
                if bad is None or bad not in pending:
                    logger.warning(f"[rollout] eval gave up on {batch}: {exc}")
                    pending = pending[len(batch) :]
                    continue
                spare = spares.pop(0) if spares else None
                if spare is None:
                    pending.pop(pending.index(bad))
                    logger.warning(f"[rollout] eval retired {bad}, no spare left: {exc}")
                else:
                    pending[pending.index(bad)] = spare
                    logger.warning(f"[rollout] eval retired {bad} for {spare}: {exc}")
                continue
            pending = pending[len(batch) :]

        return episodes, episode_gate_traces

    def close(self) -> None:
        self.env.restore_cwd()
        if isinstance(self.env, ParallelRoboTwin):
            self.env.shutdown()
        else:
            self.env.close(clear_cache=True)
