from __future__ import annotations

import multiprocessing as mp
import os
import subprocess
import tempfile
import traceback
from pathlib import Path
from typing import Any, Optional, Sequence, Union

from loguru import logger

from cardea.model.rl.robotwin_env import RoboTwinEnv, record_slow_scene

_MP = mp.get_context("spawn")

WORKER_TIMEOUT_SECONDS: dict[str, float] = {
    "prepare_seed": 600.0,
    "reset": 300.0,
    "step_chunk": 180.0,
}
WORKER_TIMEOUT_DEFAULT = 120.0


class WorkerTimeout(RuntimeError):
    def __init__(self, message: str, *, slot: int, seed: Optional[int]) -> None:
        super().__init__(message)
        self.slot = slot
        self.seed = seed


def _worker_timeout(attr: str) -> float:
    scale = float(os.environ.get("ROBOTWIN_WORKER_TIMEOUT_SCALE", 1.0))
    return scale * WORKER_TIMEOUT_SECONDS.get(attr, WORKER_TIMEOUT_DEFAULT)

EnvLike = Union["RoboTwinEnv", "ParallelRoboTwin"]


def make_robotwin_env(parallel: int = 1, **kwargs) -> EnvLike:
    if int(parallel) <= 1:
        return RoboTwinEnv(**kwargs)
    return ParallelRoboTwin(int(parallel), **kwargs)


def _serve(conn, env_kwargs: dict, slot: int) -> None:
    base = os.environ.get("WARP_CACHE_PATH", f"{tempfile.gettempdir()}/warp")
    os.environ["WARP_CACHE_PATH"] = f"{base}/{os.environ.get('RANK', '0')}_{slot}"
    try:
        env = RoboTwinEnv(**env_kwargs)
    except Exception:
        conn.send((False, traceback.format_exc()))
        return
    conn.send((True, None))

    while True:
        request = conn.recv()
        if request is None:
            break
        attr, args, kwargs = request
        try:
            member = getattr(env, attr)
            conn.send((True, member(*args, **kwargs) if callable(member) else member))
        except Exception:
            conn.send((False, traceback.format_exc()))

    env.close(clear_cache=True)
    conn.close()


class ParallelRoboTwin:
    def __init__(self, num_envs: int, **env_kwargs: Any) -> None:
        if num_envs < 2:
            raise ValueError(f"ParallelRoboTwin expects num_envs>=2, got {num_envs}")
        self.num_envs = int(num_envs)
        self._kwargs = dict(env_kwargs)
        self._conns: list[Optional[Any]] = [None] * self.num_envs
        self._procs: list[Optional[Any]] = [None] * self.num_envs
        self._timeouts = 0
        self._slot_seed: list[Optional[int]] = [None] * self.num_envs

    @property
    def action_type(self) -> str:
        return self._call(0, "action_type")

    def prepare_seed(
        self,
        seed: int,
        instruction: Optional[str] = None,
        *,
        keep_alive: bool = False,
        pin_instruction: bool = False,
    ) -> str:
        return self._call(
            0, "prepare_seed", seed, instruction=instruction, keep_alive=keep_alive,
            pin_instruction=pin_instruction,
        )

    def prepare_seed_many(
        self,
        indices: Sequence[int],
        seeds: Sequence[int],
        instruction: Optional[str] = None,
        *,
        keep_alive: bool = False,
        pin_instruction: bool = False,
    ) -> list[str]:
        self._track_seeds(indices, seeds)
        return self._call_many(
            indices, "prepare_seed", per_env=[(s,) for s in seeds],
            instruction=instruction, keep_alive=keep_alive, pin_instruction=pin_instruction,
        )

    def reset_many(
        self,
        indices: Sequence[int],
        seeds: Sequence[int],
        instructions: Sequence[str],
        episode_ids: Optional[Sequence[int]] = None,
    ) -> list[tuple[dict, str]]:
        if episode_ids is None:
            per_env = list(zip(seeds, instructions))
        else:
            if len(episode_ids) != len(indices):
                raise ValueError(
                    f"episode_ids length {len(episode_ids)} != {len(indices)} workers"
                )
            per_env = list(zip(seeds, instructions, episode_ids))
        self._track_seeds(indices, seeds)
        return self._call_many(indices, "reset", per_env=per_env)

    def step_chunk_many(self, indices: Sequence[int], actions: Sequence[Any]) -> list[dict]:
        return self._call_many(indices, "step_chunk", per_env=[(a,) for a in actions])

    def is_success_many(self, indices: Sequence[int]) -> list[float]:
        return self._call_many(indices, "is_success")

    def num_steps_many(self, indices: Sequence[int]) -> list[int]:
        return self._call_many(indices, "num_steps")


    def start_video(self, i: int, path: str | Path, fps: int = 10, **kwargs) -> Path:
        return self._call(i, "start_video", str(path), fps=fps, **kwargs)

    def stop_video(self, i: int) -> Optional[Path]:
        return self._call(i, "stop_video")

    def restore_cwd(self) -> None:
        pass

    def shutdown(self) -> None:
        for i, (conn, proc) in enumerate(zip(self._conns, self._procs)):
            if conn is None:
                continue
            try:
                conn.send(None)
                proc.join(timeout=30)
            except Exception:
                pass
            if proc.is_alive():
                proc.terminate()
            self._conns[i] = self._procs[i] = None

    def _ready(self, indices: Sequence[int]) -> None:
        pending = [i for i in indices if self._conns[i] is None]
        for i in pending:
            parent, child = _MP.Pipe()
            proc = _MP.Process(target=_serve, args=(child, self._kwargs, i), daemon=True)
            proc.start()
            child.close()
            self._conns[i], self._procs[i] = parent, proc
        for i in pending:
            self._result(i, "prepare_seed")

    def _call(self, i: int, attr: str, *args, **kwargs):
        self._ready([i])
        self._conns[i].send((attr, args, kwargs))
        return self._result(i, attr)

    def _call_many(
        self,
        indices: Sequence[int],
        attr: str,
        *args,
        per_env: Optional[Sequence[tuple]] = None,
        **kwargs,
    ) -> list:
        if per_env is not None and len(per_env) != len(indices):
            raise ValueError(f"per_env length {len(per_env)} != {len(indices)} workers")
        self._ready(indices)
        indices = list(indices)
        per_env = per_env if per_env is not None else [args] * len(indices)
        for i, env_args in zip(indices, per_env):
            self._conns[i].send((attr, env_args, kwargs))
        results: list = []
        try:
            for i in indices:
                results.append(self._result(i, attr))
        except Exception:
            for later in indices[len(results) + 1 :]:
                self._discard(later)
            raise
        return results

    def _result(self, i: int, attr: str = "prepare_seed"):
        conn, budget = self._conns[i], _worker_timeout(attr)
        if budget > 0 and not conn.poll(budget):
            self._timeouts += 1
            logger.warning(
                f"[robotwin] worker {i} silent in {attr} for {budget:.0f}s on "
                f"scene {self._slot_seed[i]}; rebuilding it "
                f"(timeout #{self._timeouts} on this rank)."
            )
            self._dump_worker_stack(i)
            self._discard(i)
            seed = self._slot_seed[i]
            if seed is not None:
                record_slow_scene(
                    str(self._kwargs["task_name"]),
                    str(self._kwargs["task_config"]),
                    seed,
                    f"stalled {attr} for {budget:.0f}s",
                )
            raise WorkerTimeout(
                f"worker {i} silent in {attr} for {budget:.0f}s on scene {seed}",
                slot=i,
                seed=seed,
            )
        try:
            ok, payload = conn.recv()
        except (EOFError, OSError) as exc:
            self._timeouts += 1
            logger.warning(
                f"[robotwin] worker {i} died in {attr} ({type(exc).__name__}); "
                f"rebuilding it (timeout #{self._timeouts} on this rank)."
            )
            self._discard(i)
            raise WorkerTimeout(
                f"worker {i} died in {attr}: {exc}",
                slot=i,
                seed=self._slot_seed[i],
            ) from exc
        if not ok:
            raise RuntimeError(f"robotwin worker {i} failed:\n{payload}")
        return payload

    def _track_seeds(self, indices: Sequence[int], seeds: Sequence[int]) -> None:
        for i, seed in zip(indices, seeds):
            self._slot_seed[i] = int(seed)

    def _dump_worker_stack(self, i: int) -> None:
        pid = getattr(self._procs[i], "pid", None)
        if pid is None:
            return
        try:
            done = subprocess.run(
                ["py-spy", "dump", "--nonblocking", "--pid", str(pid)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            text = (done.stdout or done.stderr or "").strip()
        except Exception as exc:
            text = f"py-spy unavailable: {type(exc).__name__}: {exc}"
        logger.warning(f"[robotwin] worker {i} stack while silent:\n{text}")

    def _discard(self, i: int) -> None:
        conn, proc = self._conns[i], self._procs[i]
        self._conns[i] = self._procs[i] = None
        for release in (conn.close, proc.kill, lambda: proc.join(5)):
            try:
                release()
            except Exception:
                pass
