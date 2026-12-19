from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path


def _isolate_local_gpu() -> None:
    if "LOCAL_RANK" not in os.environ:
        return
    local_rank = int(os.environ["LOCAL_RANK"])
    visible = [part.strip() for part in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if part.strip()]
    os.environ["CUDA_VISIBLE_DEVICES"] = (
        visible[min(local_rank, len(visible) - 1)] if len(visible) > 1 else str(local_rank)
    )


_isolate_local_gpu()

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch.distributed as dist
from omegaconf import OmegaConf

from cardea.model.rl.robotwin_env import official_step_limit

LEDGER_NAME = "eval_extra.jsonl"
PROTOCOL_NAME = "eval_extra_protocol.json"
WORK_DIRNAME = "extra_eval_work"


def parse_seed_file(path: Path) -> list[int]:
    body = " ".join(line.split("#", 1)[0] for line in path.read_text().splitlines())
    return [int(value) for value in body.replace(",", " ").split()]


def load_ledger(path: Path) -> set[tuple]:
    if not path.is_file():
        return set()
    done = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        done.add(job_key(row["kind"], row.get("step", row.get("gate")), row["scene_seed"]))
    return done


def job_key(kind: str, marker, scene_seed: int) -> tuple:
    return (str(kind), float(marker), int(scene_seed))


def checkpoints_up_to(run_dir: Path, limit: int | None) -> list[tuple[int, Path]]:
    found = []
    for path in sorted((run_dir / "checkpoints").glob("step_*")):
        step = int(path.name.removeprefix("step_"))
        if 0 < step and (limit is None or step <= limit) and (path / "policy.safetensors").is_file():
            found.append((step, path))
    return found


def top_eval_checkpoints(run_dir: Path, count: int) -> list[tuple[int, Path]]:
    root = run_dir / "checkpoints" / "top_eval"
    if not root.is_dir():
        raise SystemExit(f"No top_eval snapshots under {root}.")
    ranked = []
    for path in sorted(root.glob("step_*")):
        if not (path / "policy.safetensors").is_file():
            continue
        metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
        ranked.append((-float(metrics["success_rate"]), int(metrics["step"]), path))
    if len(ranked) < count:
        raise SystemExit(f"{root} holds {len(ranked)} usable snapshots, asked for {count}.")
    ranked.sort()
    return [(step, path) for _, step, path in ranked[:count]]


def write_protocol(
    path: Path,
    *,
    task: str,
    stored,
    policies: list[tuple[int, Path]],
    gates: list[float],
    scenes: list[int],
    seed_base: int,
) -> None:
    select = lambda key, default=None: OmegaConf.select(stored, key, default=default)
    num_chunks = int(select("rollout.num_chunks"))
    action_horizon = int(select("rollout.action_horizon"))
    path.write_text(
        json.dumps(
            {
                "task": task,
                "task_config": str(select("rollout.task_config")),
                "replan_steps": int(select("evaluation.replan_steps")),
                "num_chunks": num_chunks,
                "action_horizon": action_horizon,
                "action_budget": official_step_limit(
                    REPO_ROOT / Path(str(select("rollout.robotwin_root"))).expanduser(), task
                ),
                "instruction_type": str(select("rollout.instruction_type")),
                "instruction": select("rollout.instruction"),
                "env_seed": select("rollout.env_seed"),
                "seed_base": seed_base,
                "num_inference_steps": select("rollout.num_inference_steps"),
                "shared_init_noise": select("rollout.shared_init_noise"),
                "eval_modes": OmegaConf.to_container(select("evaluation.modes", [])),
                "policy_arms": [
                    {"step": step, "checkpoint": str(checkpoint)}
                    for step, checkpoint in policies
                ],
                "fixed_arms": list(gates),
                "scenes": list(scenes),
                "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )


def build_pipeline(run_dir: Path):
    config = OmegaConf.load(run_dir / "resolved_config.yaml")
    config.output_dir = str(run_dir / WORK_DIRNAME)
    config.wandb.enabled = False
    config.train.resume = None

    from cardea.pipeline.wan_adaptive_gate_grpo_pipeline import WAN22AdaptiveGateGRPOPipeline

    pipeline = WAN22AdaptiveGateGRPOPipeline.from_config(config=config)
    pipeline._setup_train()
    return pipeline


def score(pipeline, seeds: list[int], *, checkpoint: Path | None, gate: float | None):
    if checkpoint is not None:
        pipeline.model.load_adaptive_gate_policy(str(checkpoint))

    mine = seeds[pipeline.rank :: pipeline.world_size]
    episodes, traces = pipeline.rollout.evaluate_seeds(
        mine,
        eval_replan_steps=int(pipeline.config.evaluation.replan_steps),
        instruction=pipeline.config.rollout.get("instruction", None),
        fixed_gate=gate,
    )
    rows = [
        {
            "scene_seed": int(seed),
            "reward": float(reward),
            "success": int(reward > 0.5),
            "gates": [[round(float(value), 6) for value in replan] for replan in episode_trace],
        }
        for (seed, reward, _), episode_trace in zip(episodes, traces, strict=True)
    ]
    if pipeline.world_size == 1:
        return rows
    gathered: list = [None] * pipeline.world_size
    dist.all_gather_object(gathered, rows)
    return [row for part in gathered for row in part]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Finished run directory.")
    parser.add_argument("--extra-scenes", type=int, default=64, help="Scenes to add past the run's own.")
    parser.add_argument("--scene-start", type=int, default=None,
                        help="First seed index to score; defaults to just past the run's own scenes.")
    parser.add_argument("--seed-base", type=int, default=None,
                        help="Seed file to score; defaults to the run's own evaluation.seed_base.")
    parser.add_argument("--only", choices=("policy", "fixed"), default=None,
                        help="Score only the checkpoints, or only the fixed gates.")
    parser.add_argument("--top-k", type=int, default=None,
                        help="Score the best K top_eval snapshots instead of every checkpoint.")
    parser.add_argument("--gates", type=str, default=None,
                        help="Comma-separated fixed gammas, e.g. 0,0.5,1.")
    parser.add_argument("--scene-batch", type=int, default=32, help="Scenes held in flight per job.")
    parser.add_argument("--step-limit", type=int, default=None, help="Score checkpoints up to this step; defaults to every checkpoint.")
    parser.add_argument("--dry-run", action="store_true", help="Report the plan without loading a model.")
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    stored = OmegaConf.load(run_dir / "resolved_config.yaml")
    task = str(stored.rollout.robotwin_tasks)
    limit = args.step_limit

    if args.gates is None:
        gates = []
    else:
        gates = sorted({float(token) for token in args.gates.replace(",", " ").split()})
        if not gates or any(not 0.0 <= gate <= 1.0 for gate in gates):
            raise SystemExit("--gates takes at least one gamma, each in [0, 1].")
    if args.top_k is not None:
        if args.top_k < 1:
            raise SystemExit("--top-k must be at least 1.")
        policies = top_eval_checkpoints(run_dir, args.top_k)
    else:
        policies = checkpoints_up_to(run_dir, limit)

    own_seed_base = int(stored.evaluation.seed_base)
    seed_base = own_seed_base if args.seed_base is None else args.seed_base
    seed_file = REPO_ROOT / "cardea/model/rl/eval_seeds" / (
        f"eval_seeds_{task}_{stored.rollout.task_config}"
        f"_{seed_base}.txt"
    )
    scored = int(stored.evaluation.num_seeds)
    if args.scene_start is not None:
        start = args.scene_start
    else:
        start = scored if seed_base == own_seed_base else 0
    scenes = parse_seed_file(seed_file)[start : start + args.extra_scenes]
    if not scenes:
        raise SystemExit(f"{seed_file} holds no seeds past the {scored} the run already scored.")

    ledger_path = run_dir / LEDGER_NAME
    done = load_ledger(ledger_path)
    jobs: list[tuple[str, float, Path | None]] = []
    if args.only != "fixed":
        jobs += [("policy", float(step), path) for step, path in policies]
    if args.only != "policy":
        jobs += [("fixed", float(gate), None) for gate in gates]
    outstanding = sum(
        1 for scene in scenes for kind, marker, _ in jobs if job_key(kind, marker, scene) not in done
    )

    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        arms = ", ".join(
            [f"step {step}" for step, _ in policies] + [f"gate {gate:g}" for gate in gates]
        )
        scope = f"top-{args.top_k}" if args.top_k is not None else f"limit={limit}"
        print(f"[extra] task={task} {scope} arms=[{arms}]")
        print(f"[extra] scenes[{start}:{start + len(scenes)}] {scenes[0]}..{scenes[-1]} ({len(scenes)}), "
              f"{len(done)} rows already on file")
        print(f"[extra] {outstanding} scene-evaluations outstanding")
        if not args.dry_run:
            protocol_path = run_dir / PROTOCOL_NAME
            write_protocol(
                protocol_path,
                task=task,
                stored=stored,
                policies=policies,
                gates=gates,
                scenes=scenes,
                seed_base=seed_base,
            )
            print(f"[extra] protocol -> {protocol_path}")
    if args.dry_run or not outstanding:
        return

    pipeline = build_pipeline(run_dir)
    written = 0
    for start in range(0, len(scenes), args.scene_batch):
        batch = scenes[start : start + args.scene_batch]
        for kind, marker, checkpoint in jobs:
            todo = [seed for seed in batch if job_key(kind, marker, seed) not in done]
            if not todo:
                continue
            rows = score(
                pipeline, todo,
                checkpoint=checkpoint,
                gate=None if kind == "policy" else marker,
            )
            if pipeline.is_main_process:
                stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
                with ledger_path.open("a", encoding="utf-8") as ledger:
                    for row in rows:
                        ledger.write(json.dumps({
                            "task": task, "kind": kind,
                            **({"step": int(marker)} if kind == "policy" else {"gate": marker}),
                            **row, "written_at": stamp,
                        }) + "\n")
                    ledger.flush()
                    os.fsync(ledger.fileno())
                written += len(rows)
                label = f"step {int(marker)}" if kind == "policy" else f"gate {marker:g}"
                rate = sum(row["success"] for row in rows) / max(1, len(rows))
                print(f"[extra] {label:>10s} on {len(rows):3d} scenes -> {rate:.3f} ({written}/{outstanding})")
            for seed in todo:
                done.add(job_key(kind, marker, seed))

    if pipeline.is_main_process:
        print(f"[extra] wrote {written} rows to {ledger_path}")


if __name__ == "__main__":
    main()
