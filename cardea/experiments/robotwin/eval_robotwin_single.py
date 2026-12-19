from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import hydra
import yaml
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf


PROJECT_ROOT = Path(__file__).resolve().parents[3]
POLICY_NAME = "fastwam_policy"
POLICY_SOURCE = Path(__file__).resolve().parent / POLICY_NAME
DOMAIN_TO_TASK_CONFIG = {
    "clean": "demo_clean",
    "randomized": "demo_randomized",
}

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cardea.experiments.robotwin.eval_runtime import (
    build_checkpoint_info,
    resolve_checkpoint_dir,
    resolve_dataset_stats_path,
    validate_checkpoint_mot_mode,
)


def _resolve_path(value: Any, *, base: Path = PROJECT_ROOT) -> Path:
    path = Path(os.path.expanduser(os.path.expandvars(str(value))))
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def configure_episode_instruction(
    cfg: DictConfig,
    policy_checkpoint: Path | None,
    *,
    tasks: list[str],
    domains: tuple[str, ...],
) -> bool:
    enabled = OmegaConf.select(cfg, "EVALUATION.match_eval_in_train_instruction", default=False)
    if not isinstance(enabled, bool):
        raise ValueError("EVALUATION.match_eval_in_train_instruction must be true or false.")
    if not enabled:
        return False
    if policy_checkpoint is None:
        raise ValueError("Episode instructions require a trained gate policy checkpoint.")

    policy_checkpoint = policy_checkpoint.resolve()
    manager_config = policy_checkpoint.parent / "manager_config.yaml"
    if policy_checkpoint.name == "gate_policy" and manager_config.is_file():
        saved = OmegaConf.load(manager_config)
        if OmegaConf.select(saved, "EVALUATION.match_eval_in_train_instruction") is not True:
            raise ValueError("Staged evaluation does not use episode instructions.")
        saved_tasks = (policy_checkpoint.parent / "tasks.txt").read_text().splitlines()
        if not set(tasks).issubset(saved_tasks) or any(
            domain != saved.EVALUATION.domain for domain in domains
        ):
            raise ValueError("Episode-instruction task/domain differs from the staged evaluation.")
        cfg.EVALUATION.instruction_type = saved.EVALUATION.instruction_type
        cfg.EVALUATION.episode_instruction = saved.EVALUATION.episode_instruction
        return True

    training_config = next(
        (
            parent / "resolved_config.yaml"
            for parent in policy_checkpoint.parents
            if (parent / "resolved_config.yaml").is_file()
        ),
        None,
    )
    if training_config is None:
        raise FileNotFoundError("Gate checkpoint has no parent training resolved_config.yaml.")
    training = OmegaConf.load(training_config)
    if OmegaConf.select(training, "train.stage") != "adaptive_gate_grpo":
        raise ValueError("Episode instructions require an adaptive_gate_grpo training config.")
    task_spec = str(training.rollout.robotwin_tasks).replace(",", " ").replace("+", " ")
    training_tasks = {token.split(":", 1)[0] for token in task_spec.split()}
    if not set(tasks).issubset(training_tasks):
        raise ValueError("Episode-instruction tasks must match the gate training tasks.")
    if any(DOMAIN_TO_TASK_CONFIG[domain] != training.rollout.task_config for domain in domains):
        raise ValueError("Episode-instruction task_config must match the gate training config.")

    instruction_type = str(training.rollout.instruction_type)
    fixed_instruction = training.rollout.get("instruction", None)
    if instruction_type not in {"seen", "unseen"}:
        raise ValueError("Training instruction_type must be seen or unseen.")
    cfg.EVALUATION.instruction_type = instruction_type
    cfg.EVALUATION.episode_instruction = (
        None if fixed_instruction is None else str(fixed_instruction)
    )
    return True


def _ensure_policy_symlink(robotwin_root: Path) -> Path:
    policy_root = robotwin_root / "policy"
    policy_target = policy_root / POLICY_NAME
    source = POLICY_SOURCE.resolve()

    if not policy_root.is_dir():
        raise FileNotFoundError(f"RoboTwin policy directory not found: {policy_root}")
    if not source.is_dir():
        raise FileNotFoundError(f"RoboTwin policy adapter not found: {source}")

    if not policy_target.exists() and not policy_target.is_symlink():
        try:
            policy_target.symlink_to(source, target_is_directory=True)
        except FileExistsError:
            pass
        else:
            print(f"Created RoboTwin policy symlink: {policy_target} -> {source}", flush=True)
            return policy_target

    if policy_target.is_symlink():
        resolved_target = policy_target.resolve()
        if resolved_target == source:
            return policy_target
        raise RuntimeError(
            f"RoboTwin policy symlink conflict: {policy_target} -> {resolved_target}; "
            f"expected {source}."
        )

    raise RuntimeError(
        f"RoboTwin policy path already exists and is not a symlink: {policy_target}. "
        "It was left untouched."
    )


def _preflight_robotwin(robotwin_root: Path, *, task_name: str, task_config: str) -> None:
    required_files = [
        robotwin_root / "script" / "eval_policy.py",
        robotwin_root / "script" / "test_render.py",
        robotwin_root / "task_config" / "_camera_config.yml",
        robotwin_root / "task_config" / "_embodiment_config.yml",
        robotwin_root / "task_config" / "_eval_step_limit.yml",
        robotwin_root / "task_config" / f"{task_config}.yml",
        robotwin_root / "envs" / f"{task_name}.py",
        robotwin_root / "description" / "task_instruction" / f"{task_name}.json",
    ]
    required_dirs = [
        robotwin_root / "assets" / "embodiments",
        robotwin_root / "assets" / "objects",
        robotwin_root / "policy",
    ]
    missing = [path for path in required_files if not path.is_file()]
    missing.extend(path for path in required_dirs if not path.is_dir())
    if missing:
        formatted = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(
            "RoboTwin evaluation checkout/assets are incomplete. Missing:\n"
            f"{formatted}\n"
            "Complete the official RoboTwin environment and asset setup under "
            f"{robotwin_root} before evaluation."
        )

    task_config_path = robotwin_root / "task_config" / f"{task_config}.yml"
    with task_config_path.open("r", encoding="utf-8") as handle:
        task_args = yaml.safe_load(handle)
    if not isinstance(task_args, dict):
        raise ValueError(f"RoboTwin task config must be a mapping: {task_config_path}")

    camera_args = task_args.get("camera", {})
    data_type_args = task_args.get("data_type", {})
    required_true_fields = {
        "camera.collect_head_camera": camera_args.get("collect_head_camera"),
        "camera.collect_wrist_camera": camera_args.get("collect_wrist_camera"),
        "data_type.rgb": data_type_args.get("rgb"),
        "data_type.qpos": data_type_args.get("qpos"),
    }
    disabled_fields = [key for key, value in required_true_fields.items() if value is not True]
    if disabled_fields:
        raise ValueError(
            f"RoboTwin task config {task_config_path} must enable: "
            + ", ".join(disabled_fields)
        )

    randomization = task_args.get("domain_randomization", {})
    if randomization.get("random_background") is True:
        texture_dir = robotwin_root / "assets" / "background_texture"
        if not texture_dir.is_dir():
            raise FileNotFoundError(
                f"Randomized RoboTwin evaluation requires background textures: {texture_dir}"
            )
    if task_args.get("eval_video_log") is True and shutil.which("ffmpeg") is None:
        raise FileNotFoundError(
            "RoboTwin task config enables eval_video_log, but `ffmpeg` is not on PATH."
        )


def _format_override(value: Any) -> str:
    if isinstance(value, bool):
        return "True" if value else "False"
    if value is None:
        return "None"
    if isinstance(value, (int, float)):
        return str(value)
    return repr(str(value))


def _atomic_write_json(
    path: Path, payload: dict[str, Any], *, durable: bool = False
) -> None:
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
            handle.flush()
            if durable:
                os.fsync(handle.fileno())
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _parse_result(result_file: Path, num_episodes: int) -> tuple[float, int]:
    if not result_file.is_file():
        raise FileNotFoundError(f"RoboTwin result file was not produced: {result_file}")

    success_rate = None
    for line in result_file.read_text(encoding="utf-8").splitlines():
        try:
            success_rate = float(line.strip())
        except ValueError:
            continue
    if success_rate is None or not 0.0 <= success_rate <= 1.0:
        raise ValueError(f"Invalid success rate in {result_file}: {success_rate!r}")

    successes = round(success_rate * num_episodes)
    reconstructed = successes / num_episodes
    if abs(reconstructed - success_rate) > 1e-8:
        raise ValueError(
            f"Success rate {success_rate} is inconsistent with {num_episodes} episodes in {result_file}."
        )
    return success_rate, successes


@hydra.main(
    version_base="1.3",
    config_path="../../../configs",
    config_name="wan22_sim_robotwin",
)
def main(cfg: DictConfig) -> None:
    if cfg.ckpt is None:
        raise ValueError("`ckpt` is required.")
    if cfg.EVALUATION.task_name is None:
        raise ValueError("`EVALUATION.task_name` is required for a single-task worker.")
    if cfg.EVALUATION.output_dir is None:
        raise ValueError("`EVALUATION.output_dir` is required for a single-task worker.")
    if str(cfg.EVALUATION.policy_name) != POLICY_NAME:
        raise ValueError(f"Only EVALUATION.policy_name={POLICY_NAME!r} is supported.")

    domain = str(cfg.EVALUATION.domain).strip().lower()
    if domain not in DOMAIN_TO_TASK_CONFIG:
        raise ValueError(
            "A single-task worker requires EVALUATION.domain=clean or randomized, "
            f"got {domain!r}."
        )
    task_name = str(cfg.EVALUATION.task_name).strip()
    if not task_name or "/" in task_name or "\\" in task_name:
        raise ValueError(f"Invalid RoboTwin task name: {task_name!r}")
    num_episodes = int(cfg.EVALUATION.eval_num_episodes)
    if num_episodes <= 0:
        raise ValueError("`EVALUATION.eval_num_episodes` must be positive.")

    checkpoint_dir = resolve_checkpoint_dir(str(cfg.ckpt))
    checkpoint_info = build_checkpoint_info(str(cfg.ckpt), checkpoint_dir)
    validate_checkpoint_mot_mode(cfg, checkpoint_info)
    if not bool(checkpoint_info["has_proprio_encoder"]):
        raise ValueError(
            f"RoboTwin checkpoint has no proprio_encoder.* tensors: {checkpoint_dir}"
        )
    dataset_stats_path = resolve_dataset_stats_path(cfg, checkpoint_info)
    visual_gate_mode = str(
        OmegaConf.select(cfg, "EVALUATION.visual_gate_mode", default="fixed")
    ).strip().lower()
    if visual_gate_mode not in {"fixed", "policy"}:
        raise ValueError("EVALUATION.visual_gate_mode must be 'fixed' or 'policy'.")
    sample_adaptive_gate = OmegaConf.select(cfg, "EVALUATION.sample_adaptive_gate", default=False)
    if not isinstance(sample_adaptive_gate, bool):
        raise ValueError("EVALUATION.sample_adaptive_gate must be true or false.")
    if sample_adaptive_gate and (
        visual_gate_mode != "policy"
        or OmegaConf.select(cfg, "model.adaptive_gate_policy.policy_type") != "grpo"
    ):
        raise ValueError("Stochastic gate evaluation requires visual_gate_mode=policy and policy_type=grpo.")
    policy_checkpoint = None
    visual_gate = None
    if visual_gate_mode == "policy":
        policy_value = OmegaConf.select(cfg, "EVALUATION.policy_checkpoint", default=None)
        if policy_value is None:
            raise ValueError("Adaptive gate evaluation requires EVALUATION.policy_checkpoint.")
        policy_checkpoint = _resolve_path(policy_value)
        if not (policy_checkpoint / "policy.safetensors").is_file():
            raise FileNotFoundError(
                f"Gate policy checkpoint is missing policy.safetensors: {policy_checkpoint}"
            )
    else:
        visual_gate = float(cfg.EVALUATION.visual_gate)

    match_eval_in_train_instruction = configure_episode_instruction(
        cfg, policy_checkpoint, tasks=[task_name], domains=(domain,)
    )
    episode_instruction = (
        cfg.EVALUATION.get("episode_instruction") if match_eval_in_train_instruction else None
    )
    instruction_type = str(cfg.EVALUATION.instruction_type).strip().lower()
    if instruction_type not in {"seen", "unseen"}:
        raise ValueError(
            f"EVALUATION.instruction_type must be 'seen' or 'unseen', got {instruction_type!r}."
        )

    robotwin_root = _resolve_path(cfg.EVALUATION.robotwin_root)
    task_config = DOMAIN_TO_TASK_CONFIG[domain]
    _preflight_robotwin(robotwin_root, task_name=task_name, task_config=task_config)
    _ensure_policy_symlink(robotwin_root)

    output_root = _resolve_path(cfg.EVALUATION.output_dir)
    task_output_dir = output_root / domain / task_name
    task_output_dir.mkdir(parents=True, exist_ok=True)
    worker_log = task_output_dir / "worker.log"
    worker_config = task_output_dir / "worker_config.yaml"
    worker_status_path = task_output_dir / "worker_status.json"
    episode_progress_path = task_output_dir / "episode_progress.json"
    task_result_path = task_output_dir / "task_result.json"
    OmegaConf.save(config=cfg, f=str(worker_config))

    config_name = HydraConfig.get().job.config_name
    if config_name is None or not str(config_name).strip():
        raise ValueError("Hydra did not expose the active simulation config name.")
    sim_cfg_path = PROJECT_ROOT / "configs" / Path(str(config_name)).with_suffix(".yaml")
    if not sim_cfg_path.is_file():
        raise FileNotFoundError(f"Active simulation config not found: {sim_cfg_path}")

    runtime_values = {
        "task_name": task_name,
        "task_config": task_config,
        "ckpt_setting": checkpoint_dir.as_posix(),
        "seed": int(cfg.seed),
        "policy_name": POLICY_NAME,
        "instruction_type": instruction_type,
        "match_eval_in_train_instruction": match_eval_in_train_instruction,
        "episode_instruction": episode_instruction,
        "eval_num_episodes": num_episodes,
        "eval_output_dir": task_output_dir.as_posix(),
        "sim_cfg_path": sim_cfg_path.as_posix(),
        "mixed_precision": str(cfg.train.mixed_precision),
        "device": str(cfg.EVALUATION.device),
        "dataset_stats_path": dataset_stats_path.as_posix(),
        "action_horizon": cfg.EVALUATION.action_horizon,
        "replan_steps": int(cfg.EVALUATION.replan_steps),
        "num_inference_steps": int(cfg.EVALUATION.num_inference_steps),
        "sigma_shift": cfg.EVALUATION.sigma_shift,
        "text_cfg_scale": float(cfg.EVALUATION.text_cfg_scale),
        "negative_prompt": str(cfg.EVALUATION.negative_prompt),
        "rand_device": str(cfg.EVALUATION.rand_device),
        "tiled": bool(cfg.EVALUATION.tiled),
        "timing_enabled": bool(cfg.EVALUATION.timing_enabled),
        "skip_get_obs_within_replan": bool(cfg.EVALUATION.skip_get_obs_within_replan),
        "visual_gate_mode": visual_gate_mode,
        "visual_gate": visual_gate,
        "sample_adaptive_gate": sample_adaptive_gate,
        "policy_checkpoint": (
            None if policy_checkpoint is None else policy_checkpoint.as_posix()
        ),
        "episode_progress_path": episode_progress_path.as_posix(),
        "worker_status_path": worker_status_path.as_posix(),
    }
    overrides: list[str] = []
    for key, value in runtime_values.items():
        overrides.extend([f"--{key}", _format_override(value)])

    command = [
        sys.executable,
        "-u",
        "script/eval_policy.py",
        "--config",
        f"policy/{POLICY_NAME}/deploy_policy.yml",
        "--overrides",
        *overrides,
    ]
    env = os.environ.copy()
    if cfg.gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cfg.gpu_id)
    python_path = [PROJECT_ROOT.as_posix()]
    if env.get("PYTHONPATH"):
        python_path.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(python_path)
    env["PYTHONUNBUFFERED"] = "1"

    print(
        f"Starting RoboTwin task={task_name} domain={domain} episodes={num_episodes} "
        f"checkpoint={checkpoint_dir}",
        flush=True,
    )
    started_at = time.time()
    with worker_log.open("a", encoding="utf-8") as log_handle:
        log_handle.write(
            "\n"
            f"===== evaluator attempt started {datetime.now().astimezone().isoformat()} "
            f"pid={os.getpid()} =====\n"
        )
        log_handle.flush()
        process = subprocess.Popen(
            command,
            cwd=str(robotwin_root),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_handle.write(line)
            log_handle.flush()
        return_code = process.wait()
    duration_seconds = time.time() - started_at
    if return_code != 0:
        raise RuntimeError(
            f"RoboTwin worker failed with return code {return_code}. See {worker_log}."
        )

    result_name = "_result_clean.txt" if domain == "clean" else "_result_random.txt"
    result_file = task_output_dir / result_name
    success_rate, successes = _parse_result(result_file, num_episodes)
    if not episode_progress_path.is_file():
        raise FileNotFoundError(
            f"RoboTwin evaluator did not produce episode progress: {episode_progress_path}"
        )
    progress = json.loads(episode_progress_path.read_text(encoding="utf-8"))
    progress_mismatches = {
        "status": (progress.get("status"), "complete"),
        "completed_episodes": (progress.get("completed_episodes"), num_episodes),
        "successes": (progress.get("successes"), successes),
        "task_name": (progress.get("task_name"), task_name),
        "task_config": (progress.get("task_config"), task_config),
        "checkpoint_dir": (progress.get("checkpoint_dir"), checkpoint_dir.as_posix()),
        "match_eval_in_train_instruction": (progress.get("match_eval_in_train_instruction", False), match_eval_in_train_instruction),
    }
    if match_eval_in_train_instruction:
        progress_mismatches["episode_instruction"] = (
            progress.get("episode_instruction"), episode_instruction
        )
    if visual_gate_mode == "policy":
        progress_mismatches.update(
            visual_gate_mode=(progress.get("visual_gate_mode"), "policy"),
            sample_adaptive_gate=(progress.get("sample_adaptive_gate", False), sample_adaptive_gate),
            policy_checkpoint=(
                progress.get("policy_checkpoint"),
                policy_checkpoint.as_posix(),
            ),
        )
    invalid_progress = [
        f"{key}: stored={stored!r}, expected={expected!r}"
        for key, (stored, expected) in progress_mismatches.items()
        if stored != expected
    ]
    if invalid_progress:
        raise ValueError(
            f"RoboTwin result/progress mismatch in {episode_progress_path}:\n"
            + "\n".join(invalid_progress)
        )
    payload = {
        "task_name": task_name,
        "domain": domain,
        "task_config": task_config,
        "instruction_type": instruction_type,
        "match_eval_in_train_instruction": match_eval_in_train_instruction,
        "episode_instruction": episode_instruction,
        "checkpoint_dir": checkpoint_dir.as_posix(),
        "dataset_stats_path": dataset_stats_path.as_posix(),
        "visual_gate_mode": visual_gate_mode,
        "visual_gate": visual_gate,
        "sample_adaptive_gate": sample_adaptive_gate,
        "policy_checkpoint": (
            None if policy_checkpoint is None else policy_checkpoint.as_posix()
        ),
        "num_episodes": num_episodes,
        "successes": successes,
        "success_rate": success_rate,
        "success_rate_percent": success_rate * 100.0,
        "duration_seconds": duration_seconds,
        "result_file": result_file.as_posix(),
        "worker_log": worker_log.as_posix(),
        "episode_progress": episode_progress_path.as_posix(),
        "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES"),
    }
    _atomic_write_json(task_result_path, payload, durable=True)

    print(
        f"Finished RoboTwin task={task_name} domain={domain}: "
        f"{successes}/{num_episodes} ({success_rate * 100.0:.2f}%). Results: {task_output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
