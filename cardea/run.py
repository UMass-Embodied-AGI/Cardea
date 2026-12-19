import os
import sys


def _isolate_local_gpu() -> None:
    if "LOCAL_RANK" not in os.environ:
        return
    local_rank = int(os.environ["LOCAL_RANK"])
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if visible.strip():
        parts = [part.strip() for part in visible.split(",") if part.strip()]
        if len(parts) > 1:
            os.environ["CUDA_VISIBLE_DEVICES"] = parts[min(local_rank, len(parts) - 1)]
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(local_rank)


if os.environ.get("WAN22_ADAPTIVE_GATE_GRPO_ISOLATE_GPU") == "1":
    _isolate_local_gpu()

import hydra
import pathlib
import wandb
import time
from datetime import datetime
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

OmegaConf.register_new_resolver('eval', eval, replace=True)


if 'WANDB_API_KEY' in os.environ:
    wandb.login(key=os.environ['WANDB_API_KEY'])


_RUN_MODE = "train"


def _config_stem() -> str:
    config_name = HydraConfig.get().job.config_name
    return pathlib.Path(str(config_name)).stem


def _latest_run_with_checkpoint(experiment_dir: pathlib.Path) -> pathlib.Path | None:
    if not experiment_dir.exists():
        return None
    run_dirs = sorted(path for path in experiment_dir.iterdir() if path.is_dir())
    for run_dir in reversed(run_dirs):
        checkpoint_root = run_dir / "checkpoints"
        if any(
            (path / "trainer_state.json").exists()
            for pattern in ("step_*", "update_*")
            for path in checkpoint_root.glob(pattern)
        ):
            return run_dir
    return None


def _run_dir_from_resume_path(resume_path: pathlib.Path) -> pathlib.Path | None:
    if not resume_path.is_dir():
        return None
    if (resume_path / "trainer_state.json").exists():
        if resume_path.parent.name == "checkpoints":
            return resume_path.parent.parent
        return resume_path
    if resume_path.name == "checkpoints":
        return resume_path.parent
    if (resume_path / "checkpoints").is_dir():
        return resume_path
    return None


def _distributed_rank_info() -> tuple[int, int]:
    try:
        rank = int(os.getenv("RANK", "0"))
    except ValueError:
        rank = 0
    try:
        world_size = int(os.getenv("WORLD_SIZE", "1"))
    except ValueError:
        world_size = 1
    return rank, world_size


def _distributed_launch_token() -> str:
    run_id = os.getenv("TORCHELASTIC_RUN_ID")
    if run_id and run_id.lower() not in {"none", "null"}:
        token = run_id
    else:
        token = "_".join(
            [
                os.getenv("MASTER_ADDR", "local"),
                os.getenv("MASTER_PORT", "none"),
                os.getenv("WORLD_SIZE", "1"),
                f"ppid{os.getppid()}",
            ]
        )
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in token)


def _new_run_dir(experiment_dir: pathlib.Path) -> pathlib.Path:
    rank, world_size = _distributed_rank_info()
    if world_size <= 1:
        return experiment_dir / datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    rendezvous_dir = experiment_dir / ".run_dir_rendezvous"
    rendezvous_dir.mkdir(parents=True, exist_ok=True)
    run_dir_file = rendezvous_dir / f"{_distributed_launch_token()}.txt"

    if rank == 0:
        run_dir = experiment_dir / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        run_dir.mkdir(parents=True, exist_ok=True)
        tmp_file = run_dir_file.with_suffix(f".rank{rank}.tmp")
        tmp_file.write_text(run_dir.resolve().as_posix() + "\n", encoding="utf-8")
        tmp_file.replace(run_dir_file)
        return run_dir

    deadline = time.time() + 120.0
    while time.time() < deadline:
        if run_dir_file.exists():
            run_dir = pathlib.Path(run_dir_file.read_text(encoding="utf-8").strip())
            if run_dir.as_posix():
                return run_dir
        time.sleep(0.1)

    raise TimeoutError(f"Timed out waiting for shared run dir file: {run_dir_file}")


def _configure_run_dir(config: OmegaConf) -> None:
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    debug = bool(config.get("debug", False)) or bool(int(os.getenv("DEBUG", 0)))
    run_root = repo_root / "runs" / ("debugging" if debug else "train")
    experiment_dir = run_root / _config_stem()
    experiment_dir.mkdir(parents=True, exist_ok=True)

    resume = config.train.get("resume")
    resume_is_null = resume in (None, "", "null", "None", False)

    if resume_is_null:
        run_dir = _new_run_dir(experiment_dir)
    elif str(resume).strip().lower() == "latest":
        run_dir = _latest_run_with_checkpoint(experiment_dir)
        if run_dir is None:
            run_dir = _new_run_dir(experiment_dir)
            config.train.resume = None
    else:
        resume_path = pathlib.Path(os.path.expandvars(str(resume).strip())).expanduser()
        run_dir = _run_dir_from_resume_path(resume_path) or _new_run_dir(experiment_dir)

    config.output_dir = run_dir.resolve().as_posix()


def _extract_run_mode(argv: list[str]) -> tuple[str, list[str]]:
    mode = "train"
    cleaned = [argv[0]]
    idx = 1
    while idx < len(argv):
        arg = argv[idx]
        if arg == "--mode":
            if idx + 1 >= len(argv):
                raise ValueError("`--mode` requires one of: train, eval")
            mode = argv[idx + 1]
            idx += 2
            continue
        if arg.startswith("--mode="):
            mode = arg.split("=", 1)[1]
            idx += 1
            continue
        if arg == "--eval":
            mode = "eval"
            idx += 1
            continue
        if arg == "--train":
            mode = "train"
            idx += 1
            continue
        cleaned.append(arg)
        idx += 1

    mode = str(mode).strip().lower()
    if mode not in {"train", "eval"}:
        raise ValueError(f"Unsupported --mode={mode!r}. Expected one of: train, eval.")
    return mode, cleaned


@hydra.main(
    version_base=None,
    config_path=str(
        pathlib.Path(__file__).parents[1].joinpath('configs')
    ),
    config_name='_base.yaml',
)
def main(config: OmegaConf):
    OmegaConf.resolve(config)
    if _RUN_MODE == "train":
        _configure_run_dir(config)

    if config.debug or int(os.getenv('DEBUG', 0)):
        config.batch_size = 8
        config.scheduler.save_every = 50
        config.scheduler.eval_every = 10
        config.report_to = None

    train_stage = str(
        OmegaConf.select(config, "train.stage", default="backbone")
    ).strip().lower()

    if train_stage == "adaptive_gate_grpo":
        if _RUN_MODE != "train":
            raise ValueError("Adaptive-gate GRPO supports training mode only.")
        if str(config.dataset.environment).strip().lower() != "robotwin":
            raise ValueError("Adaptive-gate GRPO uses the golden RoboTwin runner only.")
        from cardea.pipeline.wan_adaptive_gate_grpo_pipeline import (
            WAN22AdaptiveGateGRPOPipeline,
        )

        print(f"Using pipeline: {WAN22AdaptiveGateGRPOPipeline.__name__}")
        pipeline = WAN22AdaptiveGateGRPOPipeline.from_config(config=config)
        pipeline.train()
        return

    from cardea.pipeline.wan_pipeline_action import WAN22Pipeline

    PIPELINE = WAN22Pipeline
    print(f"Using pipeline: {PIPELINE.__name__}")

    pipeline = PIPELINE.from_config(
        config=config,
        mode=_RUN_MODE,
    )

    if _RUN_MODE == "train":
        pipeline.train()
    else:
        pipeline.eval()


if __name__ == '__main__':
    _RUN_MODE, sys.argv = _extract_run_mode(sys.argv)
    sys.argv = [arg for arg in sys.argv if 'local_rank' not in arg]
    print(sys.argv)
    main()
