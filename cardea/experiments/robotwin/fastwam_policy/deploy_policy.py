from __future__ import annotations

import logging
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cardea.dataset.lerobot.processors.fastwam_processor import FastWAMProcessor
from cardea.dataset.lerobot.robot_video_dataset import DEFAULT_PROMPT
from cardea.dataset.lerobot.utils.normalizer import load_dataset_stats_from_json
from cardea.model.rl.grpo import eval_gate_seed
from cardea.model.uwm_wan22 import WAMWanVideo


LOGGER = logging.getLogger(__name__)


def _is_none_like(value: Any) -> bool:
    return value is None or (
        isinstance(value, str) and value.strip().lower() in {"", "none", "null"}
    )


def _optional_int(value: Any) -> int | None:
    return None if _is_none_like(value) else int(value)


def _optional_float(value: Any) -> float | None:
    return None if _is_none_like(value) else float(value)


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y"}:
            return True
        if lowered in {"0", "false", "no", "n"}:
            return False
    raise ValueError(f"Cannot parse boolean value: {value!r}")


def _model_dtype(mixed_precision: str) -> torch.dtype:
    precision = str(mixed_precision).strip().lower()
    dtype_by_precision = {
        "no": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }
    if precision not in dtype_by_precision:
        raise ValueError(
            f"Unsupported mixed_precision={mixed_precision!r}; expected one of {sorted(dtype_by_precision)}."
        )
    return dtype_by_precision[precision]


def _compose_sim_config(sim_cfg_path: Any) -> DictConfig:
    if _is_none_like(sim_cfg_path):
        raise ValueError("`sim_cfg_path` is required for the RoboTwin policy adapter.")

    configs_root = (PROJECT_ROOT / "configs").resolve()
    config_path = Path(str(sim_cfg_path)).expanduser().resolve()
    try:
        config_name = config_path.relative_to(configs_root).with_suffix("").as_posix()
    except ValueError as exc:
        raise ValueError(
            f"`sim_cfg_path` must be a YAML file under {configs_root}, got {config_path}."
        ) from exc
    if not config_path.is_file():
        raise FileNotFoundError(f"Simulation config does not exist: {config_path}")

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=str(configs_root)):
        return compose(config_name=config_name)


def _optional_checkpoint_path(value: Any) -> str | None:
    return None if _is_none_like(value) else str(value)


def _build_wan22_model(
    cfg: DictConfig,
    *,
    device: str,
    dtype: torch.dtype,
    adaptive_gate_policy_config: Any = None,
) -> WAMWanVideo:
    model_cfg = cfg.model
    return WAMWanVideo.from_wan22_pretrained(
        device=device,
        torch_dtype=dtype,
        model_id=str(model_cfg.model_id),
        tokenizer_model_id=str(model_cfg.tokenizer_model_id),
        tokenizer_max_len=int(model_cfg.tokenizer_max_len),
        load_text_encoder=True,
        proprio_dim=int(model_cfg.proprio_dim),
        redirect_common_files=bool(model_cfg.redirect_common_files),
        video_dit_config=model_cfg.video_dit,
        vae_config=model_cfg.vae,
        action_dit_config=model_cfg.action_dit,
        action_dit_pretrained_path=_optional_checkpoint_path(
            model_cfg.action_dit_pretrained_path
        ),
        skip_dit_load_from_pretrain=bool(model_cfg.skip_dit_load_from_pretrain),
        mot_checkpoint_mixed_attn=bool(model_cfg.mot_checkpoint_mixed_attn),
        video_train_shift=float(model_cfg.video_scheduler.flow_shift),
        video_infer_shift=float(model_cfg.video_scheduler.inference_flow_shift),
        video_num_train_timesteps=int(model_cfg.video_scheduler.train_sampling_steps),
        action_train_shift=float(model_cfg.action_scheduler.flow_shift),
        action_infer_shift=float(model_cfg.action_scheduler.inference_flow_shift),
        action_num_train_timesteps=int(model_cfg.action_scheduler.train_sampling_steps),
        loss_lambda_video=float(model_cfg.loss.lambda_video),
        loss_lambda_action=float(model_cfg.loss.lambda_action),
        adaptive_gate_policy_config=adaptive_gate_policy_config,
        mot_mode=str(model_cfg.mot_mode),
    )


def _resize_rgb(image: Any, size_wh: tuple[int, int], *, camera_name: str) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(
            f"RoboTwin {camera_name} RGB must have shape [H,W,3], got {array.shape}."
        )
    if array.dtype != np.uint8:
        raise TypeError(
            f"RoboTwin {camera_name} RGB must be uint8, got dtype={array.dtype}."
        )
    resized = Image.fromarray(np.ascontiguousarray(array), mode="RGB").resize(
        size_wh,
        resample=Image.Resampling.BILINEAR,
    )
    return np.asarray(resized, dtype=np.uint8)


class Wan22RoboTwinPolicy:
    def __init__(
        self,
        *,
        cfg: DictConfig,
        checkpoint_path: Path,
        dataset_stats_path: Path,
        device: str,
        dtype: torch.dtype,
        action_horizon: int,
        replan_steps: int,
        num_video_frames: int,
        num_inference_steps: int,
        sigma_shift: float | None,
        seed: int | None,
        text_cfg_scale: float,
        negative_prompt: str,
        rand_device: str,
        tiled: bool,
        timing_enabled: bool,
        visual_gate: float | None,
        use_adaptive_gate_policy: bool,
        policy_checkpoint_path: Path | None,
        sample_adaptive_gate: bool = False,
    ) -> None:
        if str(cfg.model.mot_mode) != "joint":
            raise ValueError(
                "Visual-gate RoboTwin evaluation requires "
                f"model.mot_mode='joint', got {cfg.model.mot_mode!r}."
            )
        if visual_gate is not None and not 0.0 <= visual_gate <= 1.0:
            raise ValueError(f"`visual_gate` must be in [0,1], got {visual_gate}.")
        if bool(use_adaptive_gate_policy) == (visual_gate is not None):
            raise ValueError("Select exactly one of fixed or adaptive visual gate.")
        if use_adaptive_gate_policy and policy_checkpoint_path is None:
            raise ValueError("Adaptive gate evaluation requires a policy checkpoint.")
        if sample_adaptive_gate and (
            not use_adaptive_gate_policy or cfg.model.adaptive_gate_policy.policy_type != "grpo"
        ):
            raise ValueError("Stochastic evaluation requires a state-conditioned GRPO gate policy.")
        if action_horizon <= 0 or num_video_frames <= 1 or num_inference_steps <= 0:
            raise ValueError(
                "action_horizon, num_video_frames, and num_inference_steps must all be positive."
            )
        if replan_steps <= 0 or replan_steps > action_horizon:
            raise ValueError(
                f"replan_steps must be in [1, {action_horizon}], got {replan_steps}."
            )

        self.processor: FastWAMProcessor = instantiate(cfg.dataset.train.processor).eval()
        dataset_stats = load_dataset_stats_from_json(str(dataset_stats_path))
        self.processor.set_normalizer_from_stats(dataset_stats)

        adaptive_config = cfg.model.adaptive_gate_policy if use_adaptive_gate_policy else None
        self.model = _build_wan22_model(
            cfg,
            device=device,
            dtype=dtype,
            adaptive_gate_policy_config=adaptive_config,
        )
        self.model.load_checkpoint(
            checkpoint_path,
            load_adaptive_gate_policy=not use_adaptive_gate_policy,
        )
        if use_adaptive_gate_policy:
            self.model.load_adaptive_gate_policy(policy_checkpoint_path)
        self.model.to(device).eval()

        self.action_horizon = action_horizon
        self.replan_steps = replan_steps
        self.num_video_frames = num_video_frames
        self.num_inference_steps = num_inference_steps
        self.sigma_shift = sigma_shift
        self.seed = seed
        self.text_cfg_scale = text_cfg_scale
        self.negative_prompt = negative_prompt
        self.rand_device = rand_device
        self.tiled = tiled
        self.timing_enabled = timing_enabled
        self.visual_gate = visual_gate
        self.use_adaptive_gate_policy = bool(use_adaptive_gate_policy)
        self.sample_adaptive_gate = bool(sample_adaptive_gate)

        self.pending_actions: deque[np.ndarray] = deque()

        self.scene_seed: int | None = None
        self.replan_index = 0

        self._timing = {"inference_seconds": 0.0, "simulation_seconds": 0.0}

        LOGGER.info(
            "Wan22 RoboTwin policy ready: checkpoint=%s stats=%s horizon=%d replan=%d gate=%s stochastic=%s",
            checkpoint_path,
            dataset_stats_path,
            self.action_horizon,
            self.replan_steps,
            "adaptive" if self.use_adaptive_gate_policy else f"{self.visual_gate:.3f}",
            self.sample_adaptive_gate,
        )

    def _normalize_state(self, state: np.ndarray) -> torch.Tensor:
        state_meta = self.processor.shape_meta["state"]
        if len(state_meta) != 1:
            raise ValueError("RoboTwin evaluation requires exactly one merged state key.")
        state_key = state_meta[0]["key"]
        expected_dim = int(state_meta[0]["raw_shape"])
        if state.shape != (expected_dim,):
            raise ValueError(
                f"RoboTwin joint state must have shape ({expected_dim},), got {state.shape}."
            )
        if not np.isfinite(state).all():
            raise FloatingPointError("RoboTwin observation contains a non-finite joint state.")

        batch = {
            "state": {
                state_key: torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
            }
        }
        batch = self.processor.action_state_transform(batch)
        batch = self.processor.normalizer.forward(batch)
        return batch["state"][state_key]

    def _denormalize_action(self, action: torch.Tensor) -> np.ndarray:
        if action.ndim == 2:
            action = action.unsqueeze(0)
        if action.ndim != 3 or action.shape[0] != 1:
            raise ValueError(
                f"Wan2.2 action output must have shape [1,T,D] or [T,D], got {tuple(action.shape)}."
            )

        action_meta = self.processor.shape_meta["action"]
        if len(action_meta) != 1:
            raise ValueError("RoboTwin evaluation requires exactly one merged action key.")
        action_key = action_meta[0]["key"]
        expected_dim = int(action_meta[0]["shape"])
        if action.shape[-1] != expected_dim:
            raise ValueError(
                f"Wan2.2 action dimension must be {expected_dim}, got {action.shape[-1]}."
            )

        normalizer = self.processor.normalizer.normalizers["action"][action_key]
        denormalized = normalizer.backward(action.detach().to(device="cpu", dtype=torch.float32))
        result = denormalized.numpy()
        if not np.isfinite(result).all():
            raise FloatingPointError("Wan2.2 produced a non-finite RoboTwin action.")
        return result

    def _build_model_rgb(self, observation: dict[str, Any]) -> np.ndarray:
        try:
            cameras = observation["observation"]
            head_rgb = cameras["head_camera"]["rgb"]
            left_rgb = cameras["left_camera"]["rgb"]
            right_rgb = cameras["right_camera"]["rgb"]
        except KeyError as exc:
            raise KeyError(f"RoboTwin observation is missing camera field: {exc}") from exc

        head = _resize_rgb(head_rgb, (320, 256), camera_name="head_camera")
        left = _resize_rgb(left_rgb, (160, 128), camera_name="left_camera")
        right = _resize_rgb(right_rgb, (160, 128), camera_name="right_camera")
        image = np.concatenate([head, np.concatenate([left, right], axis=1)], axis=0)
        if image.shape != (384, 320, 3):
            raise AssertionError(f"Unexpected assembled RoboTwin image shape: {image.shape}")
        return image

    def _build_image_tensor(self, image: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(image.copy()).permute(2, 0, 1).unsqueeze(0)
        tensor = tensor.to(device=self.model.device, dtype=self.model.torch_dtype)
        return tensor.mul_(2.0 / 255.0).sub_(1.0)

    def _infer_action_chunk(
        self,
        observation: dict[str, Any],
        instruction: str,
    ) -> np.ndarray:
        try:
            state = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
        except KeyError as exc:
            raise KeyError(f"RoboTwin observation is missing joint state field: {exc}") from exc

        input_rgb = self._build_model_rgb(observation)
        image = self._build_image_tensor(input_rgb)
        proprio = self._normalize_state(state)
        prompt = DEFAULT_PROMPT.format(task=str(instruction))

        gate_seed = None
        if self.sample_adaptive_gate:
            if self.scene_seed is None:
                raise RuntimeError("Stochastic gate evaluation requires on_episode_start(scene_seed).")
            gate_seed = eval_gate_seed(self.scene_seed, self.replan_index)

        start = time.perf_counter()
        with torch.no_grad():
            prediction = self.model.infer_joint(
                prompt=prompt,
                input_image=image,
                num_video_frames=self.num_video_frames,
                action_horizon=self.action_horizon,
                proprio=proprio,
                negative_prompt=self.negative_prompt,
                text_cfg_scale=self.text_cfg_scale,
                num_inference_steps=self.num_inference_steps,
                sigma_shift=self.sigma_shift,
                seed=self.seed,
                rand_device=self.rand_device,
                tiled=self.tiled,
                return_video=False,
                visual_gate=self.visual_gate,
                use_adaptive_gate_policy=self.use_adaptive_gate_policy,
                sample_adaptive_gate=self.sample_adaptive_gate,
                adaptive_gate_seed=gate_seed,
                show_progress=False,
            )
        if self.timing_enabled:
            self._timing["inference_seconds"] += time.perf_counter() - start

        action = prediction["action"]
        if isinstance(action, list):
            if len(action) != 1:
                raise ValueError(
                    f"Wan2.2 returned {len(action)} action tensors; RoboTwin expects batch size one."
                )
            action = action[0]
        if not torch.is_tensor(action):
            raise TypeError(f"Wan2.2 action output must be a tensor, got {type(action)!r}.")

        action_chunk = self._denormalize_action(action)[0]
        if action_chunk.shape[0] < self.replan_steps:
            raise ValueError(
                f"Action chunk has only {action_chunk.shape[0]} steps, "
                f"below replan_steps={self.replan_steps}."
            )

        self.replan_index += 1
        return action_chunk

    def should_request_observation(self) -> bool:
        return not self.pending_actions

    def step(self, task_env: Any, observation: dict[str, Any] | None) -> None:
        if not self.pending_actions:
            if observation is None:
                raise ValueError("A RoboTwin observation is required at every replan boundary.")

            instruction = task_env.get_instruction()
            action_chunk = self._infer_action_chunk(
                observation,
                instruction=instruction,
            )
            for action in action_chunk[: self.replan_steps]:
                self.pending_actions.append(np.asarray(action, dtype=np.float32))

        action = self.pending_actions.popleft()
        start = time.perf_counter()
        task_env.take_action(action, action_type="qpos")
        if self.timing_enabled:
            self._timing["simulation_seconds"] += time.perf_counter() - start

    def reset(self) -> None:
        self.pending_actions.clear()
        self.scene_seed = None
        self.replan_index = 0
        self._timing = {"inference_seconds": 0.0, "simulation_seconds": 0.0}

    def on_episode_start(self, *, scene_seed: int) -> None:
        self.scene_seed = int(scene_seed)


def get_model(usr_args: dict[str, Any]) -> Wan22RoboTwinPolicy:
    cfg = _compose_sim_config(usr_args.get("sim_cfg_path"))
    if str(OmegaConf.select(cfg, "model_backend", default="wan22")).lower() != "wan22":
        raise ValueError("This RoboTwin adapter supports only model_backend=wan22.")

    checkpoint_value = usr_args.get("ckpt_setting")
    stats_value = usr_args.get("dataset_stats_path")
    if _is_none_like(checkpoint_value) or _is_none_like(stats_value):
        raise ValueError("Both `ckpt_setting` and `dataset_stats_path` are required.")
    checkpoint_path = Path(str(checkpoint_value)).expanduser().resolve()
    dataset_stats_path = Path(str(stats_value)).expanduser().resolve()
    if not (checkpoint_path / "model.safetensors").is_file():
        raise FileNotFoundError(f"Checkpoint is missing model.safetensors: {checkpoint_path}")
    if not dataset_stats_path.is_file():
        raise FileNotFoundError(f"Dataset statistics file not found: {dataset_stats_path}")

    device = str(usr_args.get("device") or cfg.EVALUATION.device)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("RoboTwin Wan2.2 evaluation requested CUDA, but CUDA is unavailable.")

    num_frames = int(cfg.dataset.train.num_frames)
    action_video_ratio = int(cfg.dataset.train.action_video_freq_ratio)
    if (num_frames - 1) % action_video_ratio != 0:
        raise ValueError(
            "dataset.train.num_frames - 1 must be divisible by action_video_freq_ratio."
        )
    num_video_frames = (num_frames - 1) // action_video_ratio + 1

    action_horizon = _optional_int(usr_args.get("action_horizon"))
    if action_horizon is None:
        action_horizon = num_frames - 1
    replan_steps = _optional_int(usr_args.get("replan_steps"))
    if replan_steps is None:
        replan_steps = 32
    num_inference_steps = _optional_int(usr_args.get("num_inference_steps"))
    if num_inference_steps is None:
        num_inference_steps = int(cfg.scheduler.eval_num_inference_steps)
    visual_gate_mode = str(usr_args.get("visual_gate_mode", "fixed")).strip().lower()
    if visual_gate_mode not in {"fixed", "policy"}:
        raise ValueError("`visual_gate_mode` must be 'fixed' or 'policy'.")
    use_adaptive_gate_policy = visual_gate_mode == "policy"
    visual_gate = None if use_adaptive_gate_policy else _optional_float(
        usr_args.get("visual_gate")
    )
    if not use_adaptive_gate_policy and visual_gate is None:
        raise ValueError("Fixed-gate RoboTwin evaluation requires a numeric `visual_gate`.")
    policy_checkpoint_value = usr_args.get("policy_checkpoint")
    policy_checkpoint_path = (
        None
        if _is_none_like(policy_checkpoint_value)
        else Path(str(policy_checkpoint_value)).expanduser().resolve()
    )
    if use_adaptive_gate_policy and (
        policy_checkpoint_path is None
        or not (policy_checkpoint_path / "policy.safetensors").is_file()
    ):
        raise FileNotFoundError(
            f"Adaptive gate checkpoint is missing policy.safetensors: {policy_checkpoint_path}"
        )

    return Wan22RoboTwinPolicy(
        cfg=cfg,
        checkpoint_path=checkpoint_path,
        dataset_stats_path=dataset_stats_path,
        device=device,
        dtype=_model_dtype(str(usr_args.get("mixed_precision") or cfg.train.mixed_precision)),
        action_horizon=action_horizon,
        replan_steps=replan_steps,
        num_video_frames=num_video_frames,
        num_inference_steps=num_inference_steps,
        sigma_shift=_optional_float(usr_args.get("sigma_shift")),
        seed=_optional_int(usr_args.get("seed")),
        text_cfg_scale=float(usr_args.get("text_cfg_scale", 1.0)),
        negative_prompt=str(usr_args.get("negative_prompt", "")),
        rand_device=str(usr_args.get("rand_device", "cpu")),
        tiled=_parse_bool(usr_args.get("tiled", False)),
        timing_enabled=_parse_bool(usr_args.get("timing_enabled", False)),
        visual_gate=visual_gate,
        use_adaptive_gate_policy=use_adaptive_gate_policy,
        policy_checkpoint_path=policy_checkpoint_path,
        sample_adaptive_gate=_parse_bool(usr_args.get("sample_adaptive_gate", False)),
    )


def eval(task_env: Any, model: Wan22RoboTwinPolicy, observation: dict[str, Any] | None) -> None:
    model.step(task_env, observation)


def reset_model(model: Wan22RoboTwinPolicy) -> None:
    model.reset()
