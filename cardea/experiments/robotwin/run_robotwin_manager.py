from __future__ import annotations

import csv
import filecmp
import hashlib
import json
import os
import signal
import shlex
import shutil
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import hydra
import yaml
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SINGLE_ENTRY = Path(__file__).resolve().parent / "eval_robotwin_single.py"
POLL_INTERVAL_SECONDS = 2.0
TERMINATE_TIMEOUT_SECONDS = 10.0
SUPPORTED_DOMAINS = ("clean", "randomized")

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cardea.experiments.robotwin.eval_runtime import (
    build_checkpoint_info,
    resolve_checkpoint_dir,
    resolve_dataset_stats_path,
    stage_checkpoint_dir,
    validate_checkpoint_mot_mode,
    write_repro_snapshot,
)
from cardea.experiments.robotwin.eval_robotwin_single import (
    DOMAIN_TO_TASK_CONFIG,
    configure_episode_instruction,
)


@dataclass
class RunningJob:
    task_name: str
    domain_index: int
    gpu_token: str
    process: subprocess.Popen[str]
    stall_retries: int
    last_activity_monotonic: float
    activity_marker: tuple[tuple[str, int, int], ...]


def _resolve_path(value: Any, *, base: Path = PROJECT_ROOT) -> Path:
    path = Path(os.path.expanduser(os.path.expandvars(str(value))))
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def _domain_sequence(value: Any) -> tuple[str, ...]:
    domain = str(value).strip().lower()
    if domain == "both":
        return SUPPORTED_DOMAINS
    if domain in SUPPORTED_DOMAINS:
        return (domain,)
    raise ValueError(
        f"EVALUATION.domain must be one of ['clean', 'randomized', 'both'], got {value!r}."
    )


def _load_tasks(cfg: DictConfig, robotwin_root: Path) -> list[str]:
    task_name = cfg.EVALUATION.task_name
    task_file = cfg.MULTIRUN.task_file
    if task_name is not None and str(task_name).strip():
        if task_file is not None and str(task_file).strip():
            raise ValueError("Set either EVALUATION.task_name or MULTIRUN.task_file, not both.")
        tasks = [str(task_name).strip()]
    elif task_file is not None and str(task_file).strip():
        task_file_path = _resolve_path(task_file)
        if not task_file_path.is_file():
            raise FileNotFoundError(f"RoboTwin task file not found: {task_file_path}")
        tasks = [
            line.strip()
            for line in task_file_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
    else:
        step_limit_file = robotwin_root / "task_config" / "_eval_step_limit.yml"
        if not step_limit_file.is_file():
            raise FileNotFoundError(
                f"RoboTwin task list is missing: {step_limit_file}. "
                "Complete the official RoboTwin task_config setup first."
            )
        with step_limit_file.open("r", encoding="utf-8") as handle:
            step_limits = yaml.safe_load(handle)
        if not isinstance(step_limits, dict) or not step_limits:
            raise ValueError(f"Invalid RoboTwin task list: {step_limit_file}")
        tasks = [str(task) for task in step_limits]

    if not tasks:
        raise ValueError("The RoboTwin evaluation task list is empty.")
    if len(tasks) != len(set(tasks)):
        raise ValueError("The RoboTwin evaluation task list contains duplicate names.")
    invalid = [task for task in tasks if not task or "/" in task or "\\" in task]
    if invalid:
        raise ValueError(f"Invalid RoboTwin task names: {invalid}")
    missing_modules = [task for task in tasks if not (robotwin_root / "envs" / f"{task}.py").is_file()]
    if missing_modules:
        raise FileNotFoundError(
            "RoboTwin task modules are missing for: " + ", ".join(missing_modules)
        )
    return tasks


def _worker_config_name() -> str:
    config_name = HydraConfig.get().job.config_name
    if config_name is None or not str(config_name).strip():
        raise ValueError("Hydra did not expose the active simulation config name.")
    return Path(str(config_name)).stem


def _is_blocked_worker_override(raw_override: str) -> bool:
    key = raw_override.split("=", 1)[0].lstrip("+~")
    blocked = {
        "ckpt",
        "resume",
        "gpu_id",
        "EVALUATION.domain",
        "EVALUATION.task_name",
        "EVALUATION.output_dir",
        "EVALUATION.dataset_stats_path",
        "EVALUATION.visual_gate_mode",
        "EVALUATION.visual_gate",
        "EVALUATION.policy_checkpoint",
        "EVALUATION.sample_adaptive_gate",
        "EVALUATION.match_eval_in_train_instruction",
        "EVALUATION.episode_instruction",
        "EVALUATION.instruction_type",
        "model.adaptive_gate_policy.grpo.decision_interval",
    }
    return key in blocked or key.startswith("MULTIRUN.") or key.startswith("hydra.")


def _gate_evaluation(cfg: DictConfig) -> tuple[str, float | None, Path | None]:
    mode = str(
        OmegaConf.select(cfg, "EVALUATION.visual_gate_mode", default="fixed")
    ).strip().lower()
    if mode not in {"fixed", "policy"}:
        raise ValueError("EVALUATION.visual_gate_mode must be 'fixed' or 'policy'.")
    sample_adaptive_gate = OmegaConf.select(cfg, "EVALUATION.sample_adaptive_gate", default=False)
    if not isinstance(sample_adaptive_gate, bool):
        raise ValueError("EVALUATION.sample_adaptive_gate must be true or false.")
    if sample_adaptive_gate:
        policy_type = OmegaConf.select(cfg, "model.adaptive_gate_policy.policy_type")
        if mode != "policy" or policy_type != "grpo":
            raise ValueError("Stochastic gate evaluation requires visual_gate_mode=policy and policy_type=grpo.")
    if mode == "fixed":
        value = OmegaConf.select(cfg, "EVALUATION.visual_gate", default=None)
        if value is None:
            raise ValueError("Fixed-gate evaluation requires EVALUATION.visual_gate.")
        gate = float(value)
        if not 0.0 <= gate <= 1.0:
            raise ValueError(f"EVALUATION.visual_gate must be in [0,1], got {gate}.")
        return mode, gate, None

    value = OmegaConf.select(cfg, "EVALUATION.policy_checkpoint", default=None)
    if value is None or str(value).strip().lower() in {"", "none", "null"}:
        raise ValueError("Adaptive-gate evaluation requires EVALUATION.policy_checkpoint.")
    policy_checkpoint = _resolve_path(value)
    if not (policy_checkpoint / "policy.safetensors").is_file():
        raise FileNotFoundError(
            "Adaptive gate checkpoint is missing policy.safetensors: "
            f"{policy_checkpoint}"
        )
    return mode, None, policy_checkpoint


def _gate_tag(cfg: DictConfig) -> str:
    mode, gate, policy_checkpoint = _gate_evaluation(cfg)
    if mode == "fixed":
        value = f"{gate:.6g}"
        return f"gate-{value if '.' in value else value + '.0'}"
    assert policy_checkpoint is not None
    checkpoint_tag = "".join(
        char if char.isalnum() or char in {"-", "_"} else "-"
        for char in policy_checkpoint.name
    )
    source_tag = hashlib.sha1(policy_checkpoint.as_posix().encode("utf-8")).hexdigest()[:8]
    sampling_tag = (
        "-stochastic"
        if OmegaConf.select(cfg, "EVALUATION.sample_adaptive_gate", default=False)
        else ""
    )
    instruction_tag = (
        "-episode-instruction"
        if OmegaConf.select(cfg, "EVALUATION.match_eval_in_train_instruction", default=False)
        else ""
    )
    return f"gate-policy-{checkpoint_tag}-{source_tag}{sampling_tag}{instruction_tag}"


def _apply_trained_gate_cadence(cfg, source_policy_checkpoint: Path | None) -> int | None:
    if source_policy_checkpoint is None:
        return None
    state_path = source_policy_checkpoint / "trainer_state.json"
    if not state_path.is_file():
        raise FileNotFoundError(
            "Gate policy checkpoint is missing trainer_state.json, so its "
            f"decision_interval cannot be reproduced: {source_policy_checkpoint}"
        )
    trained = json.loads(state_path.read_text(encoding="utf-8")).get("decision_interval")
    if trained is None:
        return None
    trained = int(trained)
    key = "model.adaptive_gate_policy.grpo.decision_interval"
    configured = OmegaConf.select(cfg, key, default=None)
    if configured is None:
        return None
    if int(configured) != trained:
        print(
            f"Gate cadence: checkpoint was trained with decision_interval={trained}, "
            f"config said {int(configured)}; using the trained value.",
            flush=True,
        )
    OmegaConf.update(cfg, key, trained, merge=False)
    return trained


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, dict):
        return {
            key: item
            for name, child in value.items()
            for key, item in _flatten(child, f"{prefix}{name}.").items()
        }
    return {prefix[:-1]: value}


def _check_gate_policy_run(
    cfg: DictConfig,
    source_policy_checkpoint: Path | None,
    *,
    tasks: list[str],
    domains: list[str],
    backbone_dir: Path,
) -> None:
    if source_policy_checkpoint is None:
        return
    training_config = next(
        (
            parent / "resolved_config.yaml"
            for parent in source_policy_checkpoint.parents
            if (parent / "resolved_config.yaml").is_file()
        ),
        None,
    )
    if training_config is None:
        raise FileNotFoundError(
            f"Gate checkpoint has no parent training resolved_config.yaml: {source_policy_checkpoint}"
        )
    training = OmegaConf.load(training_config)
    deployed = hydra.compose(config_name=HydraConfig.get().job.config_name)

    def gate_settings(config: DictConfig) -> dict[str, Any]:
        settings = _flatten(OmegaConf.to_container(config.model.adaptive_gate_policy, resolve=True))
        settings.pop("grpo.decision_interval", None)
        return settings

    deployed_gate = gate_settings(deployed)
    trained_gate = gate_settings(training)
    mismatches = [
        f"model.adaptive_gate_policy.{key}: eval={deployed_gate.get(key)!r}, "
        f"trained={trained_gate.get(key)!r}"
        for key in sorted(set(deployed_gate) | set(trained_gate))
        if deployed_gate.get(key) != trained_gate.get(key)
    ]
    action_horizon = OmegaConf.select(cfg, "EVALUATION.action_horizon")
    if action_horizon is None:
        action_horizon = int(deployed.dataset.train.num_frames) - 1
    settings = {
        "action_horizon": (action_horizon, training.rollout.action_horizon),
        "replan_steps": (cfg.EVALUATION.replan_steps, training.evaluation.replan_steps),
        "num_inference_steps": (
            cfg.EVALUATION.num_inference_steps,
            training.rollout.num_inference_steps,
        ),
        "text_cfg_scale": (cfg.EVALUATION.text_cfg_scale, training.rollout.text_cfg_scale),
        "negative_prompt": (cfg.EVALUATION.negative_prompt, training.rollout.negative_prompt),
        "sigma_shift": (cfg.EVALUATION.sigma_shift, training.rollout.sigma_shift),
        "tiled": (cfg.EVALUATION.tiled, training.rollout.tiled),
        "instruction_type": (cfg.EVALUATION.instruction_type, training.rollout.instruction_type),
    }
    mismatches += [
        f"{key}: eval={evaluated!r}, trained={trained!r}"
        for key, (evaluated, trained) in settings.items()
        if evaluated != trained
    ]
    task_spec = str(training.rollout.robotwin_tasks).replace(",", " ").replace("+", " ")
    training_tasks = {token.split(":", 1)[0] for token in task_spec.split()}
    if not set(tasks).issubset(training_tasks):
        mismatches.append(f"tasks: eval={tasks}, trained={sorted(training_tasks)}")
    if any(DOMAIN_TO_TASK_CONFIG[domain] != training.rollout.task_config for domain in domains):
        mismatches.append(
            f"domain: eval={domains}, trained task_config={training.rollout.task_config!r}"
        )
    backbone = str(training.train.backbone_checkpoint)
    if str(cfg.ckpt) != backbone:
        try:
            trained_file = resolve_checkpoint_dir(backbone) / "model.safetensors"
        except FileNotFoundError:
            trained_file = None
        if trained_file is None or not filecmp.cmp(
            trained_file, backbone_dir / "model.safetensors", shallow=False
        ):
            mismatches.append(f"ckpt: eval={cfg.ckpt}, trained backbone={backbone}")
    if mismatches:
        raise ValueError(
            f"Gate-policy evaluation differs from the RL run in {training_config}:\n  "
            + "\n  ".join(mismatches)
        )


def _resolve_output_dir(
    cfg: DictConfig,
    checkpoint_info: dict[str, Any],
    *,
    domains: tuple[str, ...],
) -> Path:
    explicit_output = cfg.EVALUATION.output_dir
    resume = cfg.resume
    resume_requested = resume is not None and str(resume).strip().lower() not in {
        "",
        "none",
        "null",
    }
    if not resume_requested:
        if explicit_output not in (None, "", "none", "null", "None", False):
            output_dir = _resolve_path(explicit_output)
            if (output_dir / "manager_config.yaml").exists():
                raise FileExistsError(
                    f"Evaluation output already contains a run: {output_dir}. "
                    "Use resume=latest or choose another EVALUATION.output_dir."
                )
            return output_dir

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        step = checkpoint_info.get("resolved_step")
        checkpoint_tag = (
            f"step_{int(step):06d}"
            if step is not None
            else Path(str(checkpoint_info["resolved_ckpt_dir"])).name
        )
        domain_tag = "both" if len(domains) == 2 else domains[0]
        gate_tag = _gate_tag(cfg)
        return (
            Path(str(checkpoint_info["run_root"]))
            / "policy_eval"
            / f"{checkpoint_tag}_{timestamp}_domain-{domain_tag}_{gate_tag}"
        )

    if str(resume).strip().lower() != "latest":
        raise ValueError("`resume` must be null or 'latest'.")
    if explicit_output not in (None, "", "none", "null", "None", False):
        raise ValueError("resume=latest cannot be combined with EVALUATION.output_dir.")
    step = checkpoint_info.get("resolved_step")
    if step is None:
        raise ValueError("resume=latest requires a checkpoint directory named step_<number>.")

    domain_tag = "both" if len(domains) == 2 else domains[0]
    gate_tag = _gate_tag(cfg)
    eval_root = Path(str(checkpoint_info["run_root"])) / "policy_eval"
    pattern = f"step_{int(step):06d}_*_domain-{domain_tag}_{gate_tag}"
    candidates = sorted(
        path
        for path in eval_root.glob(pattern)
        if path.is_dir() and (path / "manager_config.yaml").is_file()
    )
    if not candidates:
        raise FileNotFoundError(
            f"No resumable RoboTwin run matching {pattern!r} exists under {eval_root}."
        )
    output_dir = candidates[-1]

    previous_cfg = OmegaConf.load(output_dir / "manager_config.yaml")
    compatibility_keys = (
        "model_backend",
        "model.mot_mode",
        "seed",
        "train.mixed_precision",
        "dataset.train.num_frames",
        "dataset.train.action_video_freq_ratio",
        "dataset.train.video_size",
        "EVALUATION.domain",
        "EVALUATION.instruction_type",
        "EVALUATION.eval_num_episodes",
        "EVALUATION.action_horizon",
        "EVALUATION.replan_steps",
        "EVALUATION.num_inference_steps",
        "EVALUATION.sigma_shift",
        "EVALUATION.text_cfg_scale",
        "EVALUATION.negative_prompt",
        "EVALUATION.rand_device",
        "EVALUATION.tiled",
        "EVALUATION.skip_get_obs_within_replan",
        "EVALUATION.visual_gate_mode",
        "EVALUATION.visual_gate",
        "model.adaptive_gate_policy",
        "EVALUATION.sample_adaptive_gate",
        "EVALUATION.match_eval_in_train_instruction",
        "EVALUATION.episode_instruction",
    )
    mismatches = []
    for key in compatibility_keys:
        old_value = OmegaConf.select(previous_cfg, key, default=None)
        new_value = OmegaConf.select(cfg, key, default=None)
        if OmegaConf.is_config(old_value):
            old_value = OmegaConf.to_container(old_value, resolve=True)
        if OmegaConf.is_config(new_value):
            new_value = OmegaConf.to_container(new_value, resolve=True)
        if key == "EVALUATION.visual_gate_mode" and old_value is None:
            old_value = "fixed"
        if key in {"EVALUATION.sample_adaptive_gate", "EVALUATION.match_eval_in_train_instruction"}:
            old_value = False if old_value is None else old_value
            new_value = False if new_value is None else new_value
        if old_value != new_value:
            mismatches.append(f"{key}: previous={old_value!r}, current={new_value!r}")
    if mismatches:
        raise ValueError(
            f"Latest RoboTwin evaluation is incompatible: {output_dir}\n"
            + "\n".join(mismatches)
        )

    previous_info_path = output_dir / "ckpt_info.json"
    if previous_info_path.is_file():
        previous_info = json.loads(previous_info_path.read_text(encoding="utf-8"))
        previous_source = previous_info.get("source_ckpt_dir")
        if previous_source and Path(str(previous_source)).resolve() != Path(
            str(checkpoint_info["resolved_ckpt_dir"])
        ).resolve():
            raise ValueError(
                "Latest RoboTwin evaluation uses another source checkpoint: "
                f"previous={previous_source}, current={checkpoint_info['resolved_ckpt_dir']}."
            )
    print(f"Resuming RoboTwin evaluation: {output_dir}", flush=True)
    return output_dir


def _visible_gpu_tokens(num_gpus: int) -> list[str]:
    if num_gpus <= 0:
        raise ValueError("MULTIRUN.num_gpus must be positive.")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return [str(index) for index in range(num_gpus)]

    tokens = [token.strip() for token in visible.split(",") if token.strip()]
    if num_gpus > len(tokens):
        raise ValueError(
            f"MULTIRUN.num_gpus={num_gpus}, but CUDA_VISIBLE_DEVICES exposes only {tokens}."
        )
    return tokens[:num_gpus]


@hydra.main(
    version_base="1.3",
    config_path="../../../configs",
    config_name="wan22_sim_robotwin",
)
def main(cfg: DictConfig) -> None:
    if cfg.ckpt is None:
        raise ValueError("`ckpt` is required.")
    if not SINGLE_ENTRY.is_file():
        raise FileNotFoundError(f"Single-task RoboTwin entrypoint not found: {SINGLE_ENTRY}")
    if str(cfg.EVALUATION.policy_name) != "fastwam_policy":
        raise ValueError("Only EVALUATION.policy_name='fastwam_policy' is supported.")
    gate_mode, gate, source_policy_checkpoint = _gate_evaluation(cfg)
    gate_decision_interval = _apply_trained_gate_cadence(cfg, source_policy_checkpoint)
    num_episodes = int(cfg.EVALUATION.eval_num_episodes)
    if num_episodes <= 0:
        raise ValueError("EVALUATION.eval_num_episodes must be positive.")

    robotwin_root = _resolve_path(cfg.EVALUATION.robotwin_root)
    if not robotwin_root.is_dir():
        raise FileNotFoundError(f"RoboTwin root not found: {robotwin_root}")
    domains = _domain_sequence(cfg.EVALUATION.domain)
    tasks = _load_tasks(cfg, robotwin_root)

    source_checkpoint_dir = resolve_checkpoint_dir(str(cfg.ckpt))
    source_checkpoint_info = build_checkpoint_info(str(cfg.ckpt), source_checkpoint_dir)
    validate_checkpoint_mot_mode(cfg, source_checkpoint_info)
    if not bool(source_checkpoint_info["has_proprio_encoder"]):
        raise ValueError(
            f"RoboTwin checkpoint has no proprio_encoder.* tensors: {source_checkpoint_dir}"
        )
    source_stats_path = resolve_dataset_stats_path(cfg, source_checkpoint_info)

    match_eval_in_train_instruction = configure_episode_instruction(
        cfg, source_policy_checkpoint, tasks=tasks, domains=domains
    )
    episode_instruction = (
        cfg.EVALUATION.get("episode_instruction") if match_eval_in_train_instruction else None
    )
    instruction_type = str(cfg.EVALUATION.instruction_type).strip().lower()
    if instruction_type not in {"seen", "unseen"}:
        raise ValueError(
            f"EVALUATION.instruction_type must be 'seen' or 'unseen', got {instruction_type!r}."
        )
    _check_gate_policy_run(
        cfg,
        source_policy_checkpoint,
        tasks=tasks,
        domains=domains,
        backbone_dir=source_checkpoint_dir,
    )

    output_dir = _resolve_output_dir(cfg, source_checkpoint_info, domains=domains)
    resuming_existing_run = (output_dir / "manager_config.yaml").is_file()
    output_dir.mkdir(parents=True, exist_ok=True)
    previous_tasks_path = output_dir / "tasks.txt"
    if previous_tasks_path.is_file():
        previous_tasks = [
            line.strip()
            for line in previous_tasks_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if previous_tasks != tasks:
            raise ValueError(
                f"Resume task list mismatch in {previous_tasks_path}: "
                f"previous={previous_tasks}, current={tasks}."
            )

    staged_checkpoint_dir = stage_checkpoint_dir(source_checkpoint_dir, output_dir)
    staged_stats_path = output_dir / "dataset_stats.json"
    if staged_stats_path.is_file() and staged_stats_path.read_bytes() != source_stats_path.read_bytes():
        if resuming_existing_run:
            raise ValueError(
                "The dataset statistics selected for resume differ from the existing "
                f"snapshot: source={source_stats_path}, snapshot={staged_stats_path}."
            )
        shutil.copy2(source_stats_path, staged_stats_path)
    elif not staged_stats_path.is_file():
        shutil.copy2(source_stats_path, staged_stats_path)

    staged_policy_checkpoint: Path | None = None
    if source_policy_checkpoint is not None:
        staged_policy_checkpoint = output_dir / "gate_policy"
        staged_policy_checkpoint.mkdir(parents=True, exist_ok=True)
        source_policy_file = source_policy_checkpoint / "policy.safetensors"
        staged_policy_file = staged_policy_checkpoint / "policy.safetensors"
        if staged_policy_file.is_file():
            if not filecmp.cmp(staged_policy_file, source_policy_file, shallow=False):
                raise ValueError(
                    "The adaptive gate policy selected for resume differs from the "
                    f"existing snapshot: {source_policy_checkpoint}."
                )
        else:
            shutil.copy2(source_policy_file, staged_policy_file)

        source_state_file = source_policy_checkpoint / "trainer_state.json"
        staged_state_file = staged_policy_checkpoint / "trainer_state.json"
        if not source_state_file.is_file():
            raise FileNotFoundError(
                "Gate policy checkpoint is missing trainer_state.json, so its "
                f"decision_interval cannot be reproduced: {source_policy_checkpoint}"
            )
        if staged_state_file.is_file():
            if not filecmp.cmp(staged_state_file, source_state_file, shallow=False):
                raise ValueError(
                    "The adaptive gate policy selected for resume differs from the "
                    f"existing snapshot: {source_policy_checkpoint}."
                )
        else:
            shutil.copy2(source_state_file, staged_state_file)

    checkpoint_info = build_checkpoint_info(str(cfg.ckpt), staged_checkpoint_dir)
    checkpoint_info.update(
        {
            "source_ckpt_dir": source_checkpoint_dir.as_posix(),
            "source_checkpoint_file": (source_checkpoint_dir / "model.safetensors").as_posix(),
            "source_dataset_stats_path": source_stats_path.as_posix(),
            "gate_policy_mode": gate_mode,
            "source_gate_policy_checkpoint": (
                None
                if source_policy_checkpoint is None
                else source_policy_checkpoint.as_posix()
            ),
            "staged_gate_policy_checkpoint": (
                None
                if staged_policy_checkpoint is None
                else staged_policy_checkpoint.as_posix()
            ),
        }
    )
    cfg.ckpt = staged_checkpoint_dir.as_posix()
    cfg.EVALUATION.output_dir = output_dir.as_posix()
    cfg.EVALUATION.dataset_stats_path = staged_stats_path.as_posix()
    cfg.EVALUATION.visual_gate_mode = gate_mode
    cfg.EVALUATION.visual_gate = gate
    sample_adaptive_gate = bool(OmegaConf.select(cfg, "EVALUATION.sample_adaptive_gate", default=False))
    cfg.EVALUATION.policy_checkpoint = (
        None
        if staged_policy_checkpoint is None
        else staged_policy_checkpoint.as_posix()
    )

    previous_tasks_path.write_text("".join(f"{task}\n" for task in tasks), encoding="utf-8")
    OmegaConf.save(config=cfg, f=str(output_dir / "manager_config.yaml"))
    write_repro_snapshot(cfg, output_dir, checkpoint_info)

    if bool(cfg.MULTIRUN.create_only):
        print(f"Created RoboTwin evaluation snapshot only: {output_dir}", flush=True)
        return

    num_gpus = int(cfg.MULTIRUN.num_gpus)
    max_tasks_per_gpu = int(cfg.MULTIRUN.max_tasks_per_gpu)
    if max_tasks_per_gpu <= 0:
        raise ValueError("MULTIRUN.max_tasks_per_gpu must be positive.")
    worker_stall_timeout = float(cfg.MULTIRUN.worker_stall_timeout_seconds)
    if worker_stall_timeout <= 0:
        raise ValueError("MULTIRUN.worker_stall_timeout_seconds must be positive.")
    max_stall_retries = int(cfg.MULTIRUN.max_stall_retries)
    if max_stall_retries < 0:
        raise ValueError("MULTIRUN.max_stall_retries must be non-negative.")
    gpu_tokens = _visible_gpu_tokens(num_gpus)
    fail_fast = bool(cfg.MULTIRUN.fail_fast)
    config_name = _worker_config_name()
    extra_overrides = [
        override
        for override in HydraConfig.get().overrides.task
        if not _is_blocked_worker_override(override)
    ]

    manager_log = output_dir / "manager.log"
    failed_tasks_file = output_dir / "failed_tasks.txt"
    summary_csv = output_dir / "summary.csv"
    summary_json = output_dir / "summary.json"
    infrastructure_ledger = output_dir / "infrastructure_events.jsonl"
    task_results: dict[str, dict[str, dict[str, Any]]] = {task: {} for task in tasks}
    failures: list[dict[str, Any]] = []
    infrastructure_events: list[dict[str, Any]] = []

    if infrastructure_ledger.is_file():
        for line_number, line in enumerate(
            infrastructure_ledger.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Malformed infrastructure ledger {infrastructure_ledger}:{line_number}."
                ) from exc
            if not isinstance(event, dict):
                raise ValueError(
                    f"Infrastructure ledger entry must be an object: "
                    f"{infrastructure_ledger}:{line_number}."
                )
            infrastructure_events.append(event)

    def log(message: str) -> None:
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}"
        print(line, flush=True)
        with manager_log.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def append_infrastructure_event(event: dict[str, Any]) -> None:
        infrastructure_events.append(event)
        with infrastructure_ledger.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def load_result(task_name: str, domain: str) -> dict[str, Any] | None:
        result_path = output_dir / domain / task_name / "task_result.json"
        if not result_path.is_file():
            return None
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        expected = {
            "task_name": task_name,
            "domain": domain,
            "num_episodes": num_episodes,
            "visual_gate": gate,
            "checkpoint_dir": staged_checkpoint_dir.as_posix(),
            "dataset_stats_path": staged_stats_path.as_posix(),
            "instruction_type": instruction_type,
            "match_eval_in_train_instruction": match_eval_in_train_instruction,
            "episode_instruction": episode_instruction,
        }
        if gate_mode == "policy":
            expected.update(
                visual_gate_mode="policy",
                policy_checkpoint=staged_policy_checkpoint.as_posix(),
                sample_adaptive_gate=sample_adaptive_gate,
            )
        mismatches = [
            f"{key}: stored={payload.get(key)!r}, expected={value!r}"
            for key, value in expected.items()
            if payload.get(key, False if key in {"sample_adaptive_gate", "match_eval_in_train_instruction"} else None) != value
        ]
        if mismatches:
            raise ValueError(
                f"Incompatible task result: {result_path}\n" + "\n".join(mismatches)
            )
        successes = int(payload["successes"])
        rate = float(payload["success_rate"])
        if not 0 <= successes <= num_episodes or abs(rate - successes / num_episodes) > 1e-8:
            raise ValueError(f"Corrupt task result counts in {result_path}.")
        return payload

    for task in tasks:
        for domain in domains:
            result = load_result(task, domain)
            if result is not None:
                task_results[task][domain] = result

    def write_summaries() -> None:
        domain_summary: dict[str, dict[str, Any]] = {}
        for domain in domains:
            completed = [task_results[task][domain] for task in tasks if domain in task_results[task]]
            successes = sum(int(result["successes"]) for result in completed)
            episodes = sum(int(result["num_episodes"]) for result in completed)
            rate = successes / episodes if episodes else None
            domain_summary[domain] = {
                "expected_tasks": len(tasks),
                "completed_tasks": len(completed),
                "successes": successes,
                "episodes": episodes,
                "success_rate": rate,
                "success_rate_percent": None if rate is None else rate * 100.0,
            }

        csv_tmp = summary_csv.with_name(f".{summary_csv.name}.tmp.{os.getpid()}")
        with csv_tmp.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "task_name",
                    "clean_successes",
                    "clean_episodes",
                    "clean_success_rate_percent",
                    "randomized_successes",
                    "randomized_episodes",
                    "randomized_success_rate_percent",
                ]
            )
            for task in tasks:
                clean = task_results[task].get("clean")
                randomized = task_results[task].get("randomized")
                writer.writerow(
                    [
                        task,
                        "" if clean is None else clean["successes"],
                        "" if clean is None else clean["num_episodes"],
                        "" if clean is None else float(clean["success_rate"]) * 100.0,
                        "" if randomized is None else randomized["successes"],
                        "" if randomized is None else randomized["num_episodes"],
                        "" if randomized is None else float(randomized["success_rate"]) * 100.0,
                    ]
                )
            clean_summary = domain_summary.get("clean")
            randomized_summary = domain_summary.get("randomized")
            writer.writerow(
                [
                    "__overall__",
                    "" if clean_summary is None else clean_summary["successes"],
                    "" if clean_summary is None else clean_summary["episodes"],
                    "" if clean_summary is None else clean_summary["success_rate_percent"],
                    "" if randomized_summary is None else randomized_summary["successes"],
                    "" if randomized_summary is None else randomized_summary["episodes"],
                    "" if randomized_summary is None else randomized_summary["success_rate_percent"],
                ]
            )
        csv_tmp.replace(summary_csv)

        summary_payload = {
            "checkpoint": checkpoint_info,
            "output_dir": output_dir.as_posix(),
            "domains": list(domains),
            "instruction_type": instruction_type,
            "match_eval_in_train_instruction": match_eval_in_train_instruction,
            "episode_instruction": episode_instruction,
            "visual_gate_mode": gate_mode,
            "visual_gate": gate,
            "sample_adaptive_gate": sample_adaptive_gate,
            "policy_checkpoint": (
                None
                if staged_policy_checkpoint is None
                else staged_policy_checkpoint.as_posix()
            ),
            "episodes_per_task": num_episodes,
            "tasks": tasks,
            "per_task": task_results,
            "overall": domain_summary,
            "infrastructure_reliability": {
                "policy": "restart_from_atomic_progress_then_abort_without_score",
                "worker_stall_timeout_seconds": worker_stall_timeout,
                "max_stall_retries": max_stall_retries,
                "events_file": infrastructure_ledger.as_posix(),
                "event_count": len(infrastructure_events),
            },
            "failures": failures,
        }
        json_tmp = summary_json.with_name(f".{summary_json.name}.tmp.{os.getpid()}")
        json_tmp.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
        json_tmp.replace(summary_json)

        failed_tmp = failed_tasks_file.with_name(f".{failed_tasks_file.name}.tmp.{os.getpid()}")
        failed_tmp.write_text(
            "".join(
                f"{failure['task_name']},{failure['domain']},gpu={failure['gpu_token']},"
                f"return_code={failure['return_code']},reason={failure['reason']}\n"
                for failure in failures
            ),
            encoding="utf-8",
        )
        failed_tmp.replace(failed_tasks_file)

    pending: deque[tuple[str, int]] = deque()
    for task in tasks:
        first_missing = next(
            (index for index, domain in enumerate(domains) if domain not in task_results[task]),
            None,
        )
        if first_missing is not None:
            pending.append((task, first_missing))

    running: list[RunningJob] = []
    stall_retries_by_job: dict[tuple[str, str], int] = {}
    for event in infrastructure_events:
        if event.get("action") not in {
            "retry_same_seed",
            "restart_from_atomic_progress",
        }:
            continue
        key = (str(event.get("task_name")), str(event.get("domain")))
        stall_retries_by_job[key] = max(
            stall_retries_by_job.get(key, 0), int(event.get("retry_number", 0))
        )

    def running_count(gpu_token: str) -> int:
        return sum(job.gpu_token == gpu_token and job.process.poll() is None for job in running)

    def activity_marker(task_name: str, domain: str) -> tuple[tuple[str, int, int], ...]:
        task_dir = output_dir / domain / task_name
        marker = []
        for filename in ("worker.log", "worker_status.json", "episode_progress.json"):
            path = task_dir / filename
            try:
                stat = path.stat()
                marker.append((filename, stat.st_mtime_ns, stat.st_size))
            except FileNotFoundError:
                marker.append((filename, -1, -1))
        return tuple(marker)

    def worker_status(task_name: str, domain: str) -> dict[str, Any] | None:
        status_path = output_dir / domain / task_name / "worker_status.json"
        if not status_path.is_file():
            return None
        try:
            payload = json.loads(status_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"stage": "unreadable_worker_status", "path": status_path.as_posix()}
        return payload if isinstance(payload, dict) else {"stage": "invalid_worker_status"}

    def episode_progress(task_name: str, domain: str) -> dict[str, Any] | None:
        progress_path = output_dir / domain / task_name / "episode_progress.json"
        if not progress_path.is_file():
            return None
        try:
            payload = json.loads(progress_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"status": "unreadable_episode_progress", "path": progress_path.as_posix()}
        return payload if isinstance(payload, dict) else {"status": "invalid_episode_progress"}

    def launch(
        task_name: str,
        domain_index: int,
        gpu_token: str,
        *,
        stall_retries: int | None = None,
    ) -> RunningJob:
        domain = domains[domain_index]
        if stall_retries is None:
            stall_retries = stall_retries_by_job.get((task_name, domain), 0)
        command = [
            sys.executable,
            str(SINGLE_ENTRY),
            "--config-dir",
            "configs",
            "--config-name",
            config_name,
            f"ckpt={staged_checkpoint_dir.as_posix()}",
            "gpu_id=null",
            f"EVALUATION.task_name={task_name}",
            f"EVALUATION.domain={domain}",
            f"EVALUATION.output_dir={output_dir.as_posix()}",
            f"EVALUATION.dataset_stats_path={staged_stats_path.as_posix()}",
            f"EVALUATION.visual_gate_mode={gate_mode}",
            f"EVALUATION.visual_gate={gate}",
            f"EVALUATION.sample_adaptive_gate={str(sample_adaptive_gate).lower()}",
            f"EVALUATION.match_eval_in_train_instruction={str(match_eval_in_train_instruction).lower()}",
            f"EVALUATION.instruction_type={instruction_type}",
            "EVALUATION.policy_checkpoint="
            + (
                "null"
                if staged_policy_checkpoint is None
                else staged_policy_checkpoint.as_posix()
            ),
            *(
                []
                if gate_decision_interval is None
                else [
                    "model.adaptive_gate_policy.grpo.decision_interval="
                    f"{gate_decision_interval}"
                ]
            ),
            *extra_overrides,
        ]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_token
        env["PYTHONUNBUFFERED"] = "1"
        log(
            f"launch task={task_name} domain={domain} gpu={gpu_token} "
            f"attempt={stall_retries + 1}/{max_stall_retries + 1} "
            f"command={shlex.join(command)}"
        )
        process = subprocess.Popen(
            command,
            cwd=str(PROJECT_ROOT),
            env=env,
            text=True,
            start_new_session=True,
        )
        return RunningJob(
            task_name=task_name,
            domain_index=domain_index,
            gpu_token=gpu_token,
            process=process,
            stall_retries=stall_retries,
            last_activity_monotonic=time.monotonic(),
            activity_marker=activity_marker(task_name, domain),
        )

    def fill_gpu(gpu_token: str) -> None:
        while pending and running_count(gpu_token) < max_tasks_per_gpu:
            task_name, domain_index = pending.popleft()
            running.append(launch(task_name, domain_index, gpu_token))

    def terminate_job_process_group(job: RunningJob) -> None:
        if job.process.poll() is not None:
            return
        try:
            os.killpg(job.process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            job.process.wait(timeout=TERMINATE_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(job.process.pid, 0)
        except ProcessLookupError:
            return
        try:
            os.killpg(job.process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        if job.process.poll() is None:
            job.process.wait()

    def terminate_running() -> None:
        alive = [job for job in running if job.process.poll() is None]
        for job in alive:
            log(
                f"terminate task={job.task_name} domain={domains[job.domain_index]} "
                f"gpu={job.gpu_token}"
            )
            terminate_job_process_group(job)

    write_summaries()
    log(
        f"manager start tasks={len(tasks)} domains={list(domains)} episodes={num_episodes} "
        f"gpus={gpu_tokens} max_tasks_per_gpu={max_tasks_per_gpu} "
        f"stall_timeout={worker_stall_timeout:.0f}s max_stall_retries={max_stall_retries} "
        f"output={output_dir}"
    )
    fatal_error: str | None = None
    try:
        for token in gpu_tokens:
            fill_gpu(token)

        while running:
            progressed = False
            for job in list(running):
                return_code = job.process.poll()
                if return_code is None:
                    domain = domains[job.domain_index]
                    marker = activity_marker(job.task_name, domain)
                    if marker != job.activity_marker:
                        job.activity_marker = marker
                        job.last_activity_monotonic = time.monotonic()
                        continue

                    stalled_seconds = time.monotonic() - job.last_activity_monotonic
                    if stalled_seconds < worker_stall_timeout:
                        continue

                    progressed = True
                    running.remove(job)
                    status_snapshot = worker_status(job.task_name, domain)
                    progress_snapshot = episode_progress(job.task_name, domain)
                    candidate_seed = 100000 * (1 + int(cfg.seed))
                    if progress_snapshot is not None and "next_seed" in progress_snapshot:
                        candidate_seed = int(progress_snapshot["next_seed"])
                    elif status_snapshot is not None and "seed" in status_snapshot:
                        candidate_seed = int(status_snapshot["seed"])
                    progress_audit = None
                    if progress_snapshot is not None:
                        progress_audit = {
                            key: progress_snapshot.get(key)
                            for key in (
                                "status",
                                "completed_episodes",
                                "successes",
                                "next_seed",
                                "updated_at",
                            )
                        }
                    log(
                        f"watchdog timeout task={job.task_name} domain={domain} "
                        f"gpu={job.gpu_token} stalled_seconds={stalled_seconds:.1f} "
                        f"candidate_seed={candidate_seed} status={status_snapshot}"
                    )
                    terminate_job_process_group(job)

                    retry_number = job.stall_retries + 1
                    should_retry = retry_number <= max_stall_retries
                    event = {
                        "timestamp": datetime.now().astimezone().isoformat(),
                        "task_name": job.task_name,
                        "domain": domain,
                        "gpu_token": job.gpu_token,
                        "reason": "worker_stall_timeout",
                        "stalled_seconds": stalled_seconds,
                        "timeout_seconds": worker_stall_timeout,
                        "retry_number": retry_number,
                        "max_stall_retries": max_stall_retries,
                        "candidate_seed": candidate_seed,
                        "worker_status": status_snapshot,
                        "episode_progress": progress_audit,
                        "action": (
                            "restart_from_atomic_progress"
                            if should_retry
                            else "abort_without_score"
                        ),
                    }
                    append_infrastructure_event(event)

                    if should_retry:
                        stall_retries_by_job[(job.task_name, domain)] = retry_number
                        log(
                            f"restart from progress task={job.task_name} domain={domain} "
                            f"next_seed={candidate_seed} "
                            f"gpu={job.gpu_token} retry={retry_number}/{max_stall_retries}"
                        )
                        running.append(
                            launch(
                                job.task_name,
                                job.domain_index,
                                job.gpu_token,
                                stall_retries=retry_number,
                            )
                        )
                        write_summaries()
                        continue

                    failure = {
                        "task_name": job.task_name,
                        "domain": domain,
                        "gpu_token": job.gpu_token,
                        "return_code": -1,
                        "reason": "worker_stall_timeout_exhausted",
                    }
                    failures.append(failure)
                    log(
                        f"failed task={job.task_name} domain={domain} gpu={job.gpu_token} "
                        "reason=worker_stall_timeout_exhausted; no score was recorded"
                    )
                    write_summaries()
                    if fail_fast:
                        fatal_error = (
                            "RoboTwin infrastructure retries were exhausted without "
                            f"a valid score: task={job.task_name}, domain={domain}, "
                            f"gpu={job.gpu_token}."
                        )
                        terminate_running()
                        running.clear()
                        break

                    next_index = job.domain_index + 1
                    if next_index < len(domains):
                        running.append(launch(job.task_name, next_index, job.gpu_token))
                    fill_gpu(job.gpu_token)
                    continue
                progressed = True
                running.remove(job)
                domain = domains[job.domain_index]

                if return_code == 0:
                    result = load_result(job.task_name, domain)
                    if result is None:
                        return_code = -1
                        reason = "worker_succeeded_without_task_result"
                    else:
                        task_results[job.task_name][domain] = result
                        log(
                            f"done task={job.task_name} domain={domain} gpu={job.gpu_token} "
                            f"success={result['successes']}/{result['num_episodes']}"
                        )
                        next_index = next(
                            (
                                index
                                for index in range(job.domain_index + 1, len(domains))
                                if domains[index] not in task_results[job.task_name]
                            ),
                            None,
                        )
                        if next_index is not None:
                            running.append(launch(job.task_name, next_index, job.gpu_token))
                        fill_gpu(job.gpu_token)
                        write_summaries()
                        continue
                else:
                    reason = "worker_process_failed"

                failure = {
                    "task_name": job.task_name,
                    "domain": domain,
                    "gpu_token": job.gpu_token,
                    "return_code": return_code,
                    "reason": reason,
                }
                failures.append(failure)
                log(
                    f"failed task={job.task_name} domain={domain} gpu={job.gpu_token} "
                    f"return_code={return_code} reason={reason}"
                )
                write_summaries()
                if fail_fast:
                    fatal_error = (
                        f"RoboTwin worker failed: task={job.task_name}, domain={domain}, "
                        f"gpu={job.gpu_token}, return_code={return_code}."
                    )
                    terminate_running()
                    running.clear()
                    break

                next_index = job.domain_index + 1
                if next_index < len(domains):
                    running.append(launch(job.task_name, next_index, job.gpu_token))
                fill_gpu(job.gpu_token)

            if fatal_error is not None:
                break
            if not progressed:
                time.sleep(POLL_INTERVAL_SECONDS)
    except BaseException:
        terminate_running()
        raise

    if fatal_error is not None:
        failed_keys = {(failure["task_name"], failure["domain"]) for failure in failures}
        for task_name in tasks:
            for domain in domains:
                key = (task_name, domain)
                if domain not in task_results[task_name] and key not in failed_keys:
                    failures.append(
                        {
                            "task_name": task_name,
                            "domain": domain,
                            "gpu_token": "not_completed",
                            "return_code": -1,
                            "reason": "aborted_after_fail_fast",
                        }
                    )
        write_summaries()
        raise RuntimeError(fatal_error)

    write_summaries()
    completed_jobs = sum(len(result_by_domain) for result_by_domain in task_results.values())
    expected_jobs = len(tasks) * len(domains)
    if completed_jobs != expected_jobs:
        raise RuntimeError(
            f"RoboTwin evaluation ended incomplete: completed {completed_jobs}/{expected_jobs} jobs. "
            f"See {failed_tasks_file}."
        )
    log(f"manager finished successfully; summary={summary_json}")


if __name__ == "__main__":
    main()
