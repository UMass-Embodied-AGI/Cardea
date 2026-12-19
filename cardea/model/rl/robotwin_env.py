from __future__ import annotations

import importlib
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml


@contextmanager
def _pinned_rng(seed: Optional[int]):
    if seed is None:
        yield
        return
    py_state, np_state = random.getstate(), np.random.get_state()
    random.seed(seed)
    np.random.seed(seed)
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


def select_episode_instruction(
    task_name: str,
    episode_info: dict[str, str],
    instruction_type: str,
    *,
    pin_seed: Optional[int] = None,
) -> str:
    from generate_episode_instructions import generate_episode_descriptions

    with _pinned_rng(pin_seed):
        descriptions = generate_episode_descriptions(task_name, [episode_info], 1)
        return str(np.random.choice(descriptions[0][instruction_type]))


def _ensure_robotwin_paths(robotwin_root: Path) -> None:
    for path in (robotwin_root, robotwin_root / "policy", robotwin_root / "description" / "utils"):
        p = str(path.resolve())
        if p not in sys.path:
            sys.path.insert(0, p)


def official_step_limit(robotwin_root: Path, task_name: str) -> int:
    path = Path(robotwin_root) / "task_config" / "_eval_step_limit.yml"
    with path.open(encoding="utf-8") as handle:
        return int(yaml.safe_load(handle).get(task_name, 1000))


SLOW_SCENE_DIR = Path(__file__).resolve().parent / "slow_scenes"
SLOW_SETUP_FACTOR = float(os.environ.get("ROBOTWIN_SLOW_SETUP_FACTOR", "5"))
SLOW_SETUP_FLOOR_SECONDS = float(os.environ.get("ROBOTWIN_SLOW_SETUP_FLOOR", "2"))
SLOW_SETUP_WARMUP = int(os.environ.get("ROBOTWIN_SLOW_SETUP_WARMUP", "8"))


class SlowSceneError(RuntimeError):
    pass


def slow_scene_path(task_name: str, task_config: str) -> Path:
    return SLOW_SCENE_DIR / f"slow_scenes_{task_name}_{task_config}.txt"


def load_slow_scenes(task_name: str, task_config: str) -> frozenset[int]:
    path = slow_scene_path(task_name, task_config)
    if not path.is_file():
        return frozenset()
    return frozenset(
        int(field)
        for line in path.read_text(encoding="utf-8").splitlines()
        for field in line.split("#", 1)[0].split()
    )


def record_slow_scene(task_name: str, task_config: str, seed: int, reason: str) -> None:
    path = slow_scene_path(task_name, task_config)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as sink:
        sink.write(f"{int(seed)}  # {reason}\n")


class RoboTwinEnv:
    def __init__(
        self,
        robotwin_root: str | Path,
        task_name: str,
        task_config: str = "demo_clean",
        instruction_type: str = "seen",
        *,
        action_type: str = "ee",
        eval_mode: bool = True,
        render_freq: int = 0,
        device_id: Optional[int] = None,
    ) -> None:
        if action_type not in {"ee", "qpos"}:
            raise ValueError(f"action_type must be 'ee' or 'qpos', got {action_type}")

        self.robotwin_root = Path(robotwin_root).expanduser().resolve()
        self.task_name = task_name
        self.task_config = task_config
        self.instruction_type = instruction_type
        self.action_type = action_type
        self.device_id = 0 if device_id is None else int(device_id)
        self._cwd = os.getcwd()
        self._ep_id = 0
        self._seed_cache: dict[int, str] = {}
        self._video_path: Optional[Path] = None
        self._video_tmp: Optional[Path] = None
        self._video_orig_scene_step = None
        self._video_substep = 0
        self._video_dense_every = 10
        self._warm_seed: Optional[int] = None
        self._scene_live = False
        self.last_setup_seconds = 0.0
        self._healthy_setup_total = 0.0
        self._healthy_setups = 0

        self._bind_device()
        _ensure_robotwin_paths(self.robotwin_root)
        os.chdir(self.robotwin_root)

        from envs import CONFIGS_PATH
        from envs.utils.create_actor import UnStableError

        self._UnStableError = UnStableError
        self.args = _load_task_args(
            self.robotwin_root, CONFIGS_PATH, task_name, task_config, eval_mode, render_freq
        )
        self._clear_cache_freq = 0
        self._scenes_since_clear = 0
        self._last_loaded_seed: Optional[int] = None
        self._sapien_clear_cache = None
        if "randomized" in str(task_config):
            self._clear_cache_freq = max(int(os.environ.get(
                "ROBOTWIN_CLEAR_CACHE_FREQ",
                self.args.get("clear_cache_freq", 0) or 0,
            )), 0)
            if self._clear_cache_freq > 0:
                from sapien.render import clear_cache as sapien_clear_cache

                self._sapien_clear_cache = sapien_clear_cache
        env_cls = getattr(importlib.import_module(f"envs.{task_name}"), task_name)
        self.env = env_cls()

    def _bind_device(self) -> None:
        import torch

        if torch.cuda.is_available():
            torch.cuda.set_device(self.device_id)

    def _cache_clear_due(self, seed: int) -> bool:
        if self._clear_cache_freq <= 0:
            return False
        if seed == self._last_loaded_seed:
            return False
        self._last_loaded_seed = seed
        self._scenes_since_clear += 1
        if self._scenes_since_clear < self._clear_cache_freq:
            return False
        self._scenes_since_clear = 0
        return True

    def _close_scene(self, clear_cache: bool = False) -> None:
        if not self._scene_live:
            return
        self.env.close_env(clear_cache=clear_cache)
        self._scene_live = False
        self._warm_seed = None

    def _slow_setup_reason(self, seconds: float) -> Optional[str]:
        if self._healthy_setups < SLOW_SETUP_WARMUP:
            return None
        mean = self._healthy_setup_total / self._healthy_setups
        if seconds <= SLOW_SETUP_FLOOR_SECONDS or seconds <= SLOW_SETUP_FACTOR * mean:
            return None
        return (
            f"setup {seconds:.1f}s is {seconds / mean:.0f}x the {mean:.2f}s mean "
            f"of {self._healthy_setups} healthy scenes"
        )

    def _setup_scene(self, seed: int) -> None:
        self._bind_device()
        self._close_scene()
        if self._cache_clear_due(seed):
            self._sapien_clear_cache()
        started = time.perf_counter()
        self.env.setup_demo(now_ep_num=self._ep_id, seed=seed, is_test=True, **self.args)
        self.last_setup_seconds = time.perf_counter() - started
        self._scene_live = True
        reason = self._slow_setup_reason(self.last_setup_seconds)
        if reason is None:
            self._healthy_setup_total += self.last_setup_seconds
            self._healthy_setups += 1
            return
        record_slow_scene(self.task_name, self.task_config, seed, reason)
        self._close_scene()
        raise SlowSceneError(f"scene {seed} of {self.task_name}: {reason}")

    def prepare_seed(
        self,
        seed: int,
        instruction: Optional[str] = None,
        *,
        keep_alive: bool = False,
        pin_instruction: bool = False,
    ) -> str:
        if instruction is not None:
            self._seed_cache[seed] = instruction
            return instruction
        if seed in self._seed_cache:
            return self._seed_cache[seed]

        used_expert = False
        try:
            self._setup_scene(seed)
            info = _episode_info_fast(self.env, self.task_name)
            if info is None:
                used_expert = True
                info = self.env.play_once()["info"]
        except self._UnStableError as exc:
            self._close_scene()
            raise RuntimeError(f"Unstable seed {seed}") from exc
        except Exception:
            self._close_scene()
            raise

        chosen = select_episode_instruction(
            self.task_name,
            info,
            self.instruction_type,
            pin_seed=seed if pin_instruction else None,
        )
        self._seed_cache[seed] = chosen

        if keep_alive and not used_expert:
            self._warm_seed = seed
        else:
            self._close_scene()
        return chosen

    def reset(
        self,
        seed: int,
        instruction: Optional[str] = None,
        episode_id: Optional[int] = None,
    ) -> tuple[dict, str]:
        if instruction is not None:
            self._seed_cache[seed] = instruction
        if seed not in self._seed_cache:
            self.prepare_seed(seed, keep_alive=True)

        if episode_id is not None:
            self._ep_id = int(episode_id)

        if self._warm_seed == seed:
            self._warm_seed = None
        else:
            self._setup_scene(seed)
        instr = self._seed_cache[seed]
        self.env.set_instruction(instruction=instr)
        self._ep_id += 1
        return self.env.get_obs(), instr

    def get_obs(self) -> dict:
        return self.env.get_obs()

    def step_chunk(self, actions: np.ndarray) -> dict:
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim == 1:
            actions = actions[None]
        self._bind_device()
        refresh_obs = self._video_path is not None
        for action in actions:
            if self.env.eval_success or self.env.take_action_cnt >= self.env.step_lim:
                break
            self.env.take_action(action, action_type=self.action_type)
            if refresh_obs:
                self.env.get_obs()
        if self.env.eval_success or self.env.take_action_cnt >= self.env.step_lim:
            return self.env.now_obs
        return self.env.get_obs()

    def is_success(self) -> float:
        return float(bool(self.env.eval_success))

    def num_steps(self) -> int:
        return int(self.env.take_action_cnt)


    def start_video(
        self,
        path: str | Path,
        fps: int = 10,
        *,
        dense: bool = False,
        dense_every: int = 10,
    ) -> Path:
        if self._video_path is not None:
            self.stop_video()
        path = Path(path).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        if not self.env.now_obs:
            self.env.get_obs()
        frame = self.env._get_eval_video_frame()
        h, w = int(frame.shape[0]), int(frame.shape[1])
        self._video_tmp = Path(tempfile.mkdtemp(prefix="robotwin-video-")) / path.name
        ffmpeg = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                f"{w}x{h}",
                "-framerate",
                str(int(fps)),
                "-i",
                "-",
                "-pix_fmt",
                "yuv420p",
                "-vcodec",
                "libx264",
                "-crf",
                "23",
                str(self._video_tmp),
            ],
            stdin=subprocess.PIPE,
        )
        self.env.eval_video_path = str(path.parent)
        self.env._set_eval_video_ffmpeg(ffmpeg)
        self._video_path = path
        self._video_substep = 0
        self._video_dense_every = max(1, int(dense_every))
        self._video_orig_scene_step = None
        if dense:
            scene = self.env.scene
            self._video_orig_scene_step = scene.step

            def _step_and_frame(*args, **kwargs):
                out = self._video_orig_scene_step(*args, **kwargs)
                self._video_substep += 1
                pipe = getattr(self.env, "eval_video_ffmpeg", None)
                if (
                    pipe is not None
                    and getattr(pipe, "stdin", None) is not None
                    and self._video_substep % self._video_dense_every == 0
                ):
                    try:
                        fr = self.env._get_eval_video_frame()
                        pipe.stdin.write(fr.tobytes())
                    except Exception:
                        pass
                return out

            scene.step = _step_and_frame
        return path

    def stop_video(self) -> Optional[Path]:
        path = self._video_path
        if path is None:
            return None
        if self._video_orig_scene_step is not None:
            try:
                self.env.scene.step = self._video_orig_scene_step
            except Exception:
                pass
            self._video_orig_scene_step = None
        self.env._del_eval_video_ffmpeg()
        self.env.eval_video_path = None
        self._video_path = None
        tmp, self._video_tmp = self._video_tmp, None
        if tmp is not None:
            try:
                if tmp.exists():
                    shutil.copyfile(tmp, path)
            finally:
                shutil.rmtree(tmp.parent, ignore_errors=True)
        return path if path.exists() else None

    def close(self, clear_cache: bool = False) -> None:
        self.stop_video()
        self._close_scene(clear_cache=clear_cache)

    def restore_cwd(self) -> None:
        os.chdir(self._cwd)


_EPISODE_INFO = {
    "hanging_mug": lambda e: {
        "{A}": f"039_mug/base{int(e.mug_id)}",
        "{B}": "040_rack/base0",
    },
    "pick_diverse_bottles": lambda e: {
        "{A}": f"001_bottle/base{int(e.bottle1_id)}",
        "{B}": f"001_bottle/base{int(e.bottle2_id)}",
    },
    "move_stapler_pad": lambda e: {
        "{A}": f"048_stapler/base{int(e.stapler_id)}",
        "{B}": str(e.color_name),
        "{a}": "right" if float(e.stapler.get_pose().p[0]) > 0 else "left",
    },
    "open_microwave": lambda e: {
        "{A}": f"{e.model_name}/base{int(e.model_id)}",
        "{a}": "left",
    },
    "turn_switch": lambda e: {
        "{A}": f"056_switch/base{int(e.model_id)}",
        "{a}": "right" if -e.switch.get_pose().to_transformation_matrix()[0, 0] > 0 else "left",
    },
    "place_can_basket": lambda e: {
        "{A}": f"{e.can_name}/base{int(e.can_id)}",
        "{B}": f"{e.basket_name}/base{int(e.basket_id)}",
        "{a}": str(e.arm_tag),
    },
    "move_can_pot": lambda e: {
        "{A}": f"060_kitchenpot/base{int(e.pot_id)}",
        "{B}": f"105_sauce-can/base{int(e.can_id)}",
        "{a}": str(e.arm_tag),
    },
    "place_bread_skillet": lambda e: {
        "{A}": f"106_skillet/base{int(e.skillet_id)}",
        "{B}": f"075_bread/base{int(e.bread_id)}",
        "{a}": "right" if float(e.skillet.get_pose().p[0]) > 0 else "left",
    },
    "place_object_basket": lambda e: {
        "{A}": f"{e.object_name}/base{int(e.object_id)}",
        "{B}": f"{e.basket_name}/base{int(e.basket_id)}",
        "{a}": str(e.arm_tag),
        "{b}": str(e.arm_tag.opposite),
    },
    "place_mouse_pad": lambda e: {
        "{A}": f"047_mouse/base{int(e.mouse_id)}",
        "{B}": str(e.color_name),
        "{a}": "right" if float(e.mouse.get_pose().p[0]) > 0 else "left",
    },
    "stamp_seal": lambda e: {
        "{A}": f"100_seal/base{int(e.seal_id)}",
        "{B}": str(e.color_name),
        "{a}": "right" if float(e.seal.get_pose().p[0]) > 0 else "left",
    },
    "scan_object": lambda e: {
        "{A}": f"112_tea-box/base{int(e.object_id)}",
        "{B}": f"024_scanner/base{int(e.scanner_id)}",
        "{a}": "right" if float(e.scanner.get_pose().p[0]) < 0 else "left",
        "{b}": "left" if float(e.scanner.get_pose().p[0]) < 0 else "right",
    },
}


def _episode_info_fast(env: Any, task_name: str = "") -> Optional[dict[str, str]]:
    builder = _EPISODE_INFO.get(task_name)
    if builder is not None:
        try:
            return builder(env)
        except Exception:
            return None

    model_name = getattr(env, "model_name", None)
    model_id = getattr(env, "model_id", None)
    if model_name is None or model_id is None:
        return None

    actor = None
    for attr in ("switch", "actor", "object", "block", "bottle", "cup", "hammer", "microwave"):
        actor = getattr(env, attr, None)
        if actor is not None and hasattr(actor, "get_pose"):
            break
    if actor is None:
        return {"{A}": f"{model_name}/base{model_id}", "{a}": "right"}

    try:
        face_dir = -actor.get_pose().to_transformation_matrix()[:3, 0]
        arm = "right" if float(face_dir[0]) > 0 else "left"
    except Exception:
        arm = "right"
    return {"{A}": f"{model_name}/base{model_id}", "{a}": arm}


def _load_task_args(
    robotwin_root: Path,
    configs_path: str,
    task_name: str,
    task_config: str,
    eval_mode: bool,
    render_freq: int,
) -> dict[str, Any]:
    with (robotwin_root / "task_config" / f"{task_config}.yml").open(encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)

    args.update(
        task_name=task_name,
        task_config=task_config,
        eval_mode=eval_mode,
        render_freq=render_freq,
        eval_video_log=False,
        eval_video_path=None,
    )
    args.setdefault("data_type", {})
    args["data_type"].update(rgb=True, endpose=True, qpos=True)

    with open(os.path.join(configs_path, "_embodiment_config.yml"), encoding="utf-8") as f:
        embodiments = yaml.load(f.read(), Loader=yaml.FullLoader)

    def emb_file(name: str) -> str:
        path = embodiments[name]["file_path"]
        if not path:
            raise ValueError(f"No embodiment file for {name}")
        return path

    emb = args["embodiment"]
    if len(emb) == 1:
        args["left_robot_file"] = args["right_robot_file"] = emb_file(emb[0])
        args["dual_arm_embodied"] = True
    elif len(emb) == 3:
        args["left_robot_file"] = emb_file(emb[0])
        args["right_robot_file"] = emb_file(emb[1])
        args["embodiment_dis"] = emb[2]
        args["dual_arm_embodied"] = False
    else:
        raise ValueError("embodiment items should be 1 or 3")

    for side in ("left", "right"):
        with open(os.path.join(args[f"{side}_robot_file"], "config.yml"), encoding="utf-8") as f:
            args[f"{side}_embodiment_config"] = yaml.load(f.read(), Loader=yaml.FullLoader)

    with open(os.path.join(configs_path, "_camera_config.yml"), encoding="utf-8") as f:
        cams = yaml.load(f.read(), Loader=yaml.FullLoader)
    head = args["camera"]["head_camera_type"]
    args["head_camera_h"], args["head_camera_w"] = cams[head]["h"], cams[head]["w"]
    return args
