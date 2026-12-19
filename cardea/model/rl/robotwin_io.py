from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
import torch
from PIL import Image

from cardea.dataset.lerobot.robot_video_dataset import DEFAULT_PROMPT
from cardea.model.rl.grpo import GateChunk


def _resize_rgb(image: Any, size_wh: tuple[int, int], *, camera_name: str) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(
            f"RoboTwin {camera_name} RGB must be [H,W,3], got {array.shape}."
        )
    if array.dtype != np.uint8:
        raise TypeError(f"RoboTwin {camera_name} RGB must be uint8, got {array.dtype}.")
    resized = Image.fromarray(np.ascontiguousarray(array), mode="RGB").resize(
        size_wh,
        resample=Image.Resampling.BILINEAR,
    )
    return np.asarray(resized, dtype=np.uint8)


class RoboTwinModelIO:
    def __init__(self, *, processor, model, config) -> None:
        self.processor = processor
        self.model = model
        self.config = config
        self.action_horizon = int(config.rollout.action_horizon)
        self.num_inference_steps = int(config.rollout.num_inference_steps)
        self.sigma_shift = config.rollout.get("sigma_shift", None)
        self.text_cfg_scale = float(config.rollout.text_cfg_scale)
        self.negative_prompt = str(config.rollout.negative_prompt)
        self.rand_device = str(config.rollout.rand_device)
        self.tiled = bool(config.rollout.tiled)
        ratio = int(config.dataset.train.action_video_freq_ratio)
        frames = int(config.dataset.train.num_frames)
        if (frames - 1) % ratio:
            raise ValueError("RoboTwin num_frames must align with action_video_freq_ratio.")
        self.num_video_frames = (frames - 1) // ratio + 1


    def build_model_rgb(self, observation: dict[str, Any]) -> np.ndarray:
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
            raise AssertionError(f"Unexpected RoboTwin image shape: {image.shape}.")
        return image

    def _normalize_state(self, observation: dict[str, Any]) -> torch.Tensor:
        try:
            state = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
        except KeyError as exc:
            raise KeyError(f"RoboTwin observation is missing joint state: {exc}") from exc
        state_meta = self.processor.shape_meta["state"]
        if len(state_meta) != 1:
            raise ValueError("RoboTwin requires exactly one merged state key.")
        key = state_meta[0]["key"]
        expected = int(state_meta[0]["raw_shape"])
        if state.shape != (expected,) or not np.isfinite(state).all():
            raise ValueError(f"RoboTwin state must be finite shape ({expected},), got {state.shape}.")
        batch = {"state": {key: torch.from_numpy(state).unsqueeze(0)}}
        batch = self.processor.action_state_transform(batch)
        batch = self.processor.normalizer.forward(batch)
        return batch["state"][key][0]

    def _denormalize_actions(self, actions: torch.Tensor) -> np.ndarray:
        if actions.ndim != 3:
            raise ValueError(f"Wan2.2 actions must be [B,T,D], got {tuple(actions.shape)}.")
        action_meta = self.processor.shape_meta["action"]
        if len(action_meta) != 1:
            raise ValueError("RoboTwin requires exactly one merged action key.")
        key = action_meta[0]["key"]
        expected = int(action_meta[0]["shape"])
        if actions.shape[-1] != expected:
            raise ValueError(f"Expected {expected}D qpos actions, got {actions.shape[-1]}.")
        normalizer = self.processor.normalizer.normalizers["action"][key]
        result = normalizer.backward(actions.detach().cpu().float()).numpy()
        if not np.isfinite(result).all():
            raise FloatingPointError("Wan2.2 produced non-finite RoboTwin actions.")
        return result

    def _model_inputs(
        self,
        observations: Sequence[dict[str, Any]],
        instructions: str | Sequence[str],
    ) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
        if not observations:
            raise ValueError("Cannot infer an empty RoboTwin batch.")
        if isinstance(instructions, str):
            instruction_batch = [instructions] * len(observations)
        else:
            instruction_batch = [str(value) for value in instructions]
            if len(instruction_batch) != len(observations):
                raise ValueError("Instruction and observation batch lengths differ.")

        images = np.stack([self.build_model_rgb(obs) for obs in observations], axis=0)
        image_tensor = torch.from_numpy(images.copy()).permute(0, 3, 1, 2)
        image_tensor = image_tensor.to(
            device=self.model.device,
            dtype=self.model.torch_dtype,
        )
        image_tensor = image_tensor.mul(2.0 / 255.0).sub(1.0)
        proprio = torch.stack([self._normalize_state(obs) for obs in observations], dim=0)
        prompts = [DEFAULT_PROMPT.format(task=instruction) for instruction in instruction_batch]
        return image_tensor, proprio, prompts

    @staticmethod
    def _split_trace(
        trace: Sequence[dict[str, torch.Tensor | int]],
        batch_size: int,
    ) -> list[GateChunk]:
        if not trace:
            raise RuntimeError("Wan2.2 returned no stochastic gate trace.")
        chunks: list[GateChunk] = []
        for member in range(batch_size):
            chunks.append(
                GateChunk(
                    video_latents=torch.stack(
                        [step["video_latents"][member] for step in trace], dim=0
                    ).contiguous(),
                    video_timesteps=torch.stack(
                        [step["video_timestep"][member] for step in trace]
                    ).float(),
                    pre_squash_actions=torch.stack(
                        [step["pre_squash_action"][member] for step in trace]
                    ).float(),
                    old_log_probs=torch.stack(
                        [step["old_log_prob"][member] for step in trace]
                    ).float(),
                    gates=torch.stack([step["gate"][member] for step in trace]).float(),
                    denoise_steps=torch.as_tensor(
                        [int(step["denoise_step"]) for step in trace], dtype=torch.long
                    ),
                )
            )
        return chunks

    def infer_batch(
        self,
        observations: Sequence[dict[str, Any]],
        instructions: str | Sequence[str],
        *,
        diffusion_seeds: Sequence[int],
        gate_seeds: Sequence[int] | None,
        stochastic_gate: bool,
        collect_gate_chunks: bool = True,
        chunk_gate_logits: torch.Tensor | None = None,
        episode_gate_offset: torch.Tensor | None = None,
    ) -> tuple[list[np.ndarray], list[GateChunk] | None, list[list[float]] | None]:
        batch_size = len(observations)
        if len(diffusion_seeds) != batch_size:
            raise ValueError("Diffusion seed and observation batch lengths differ.")

        internal_gate = chunk_gate_logits is None
        if (
            internal_gate
            and stochastic_gate
            and (gate_seeds is None or len(gate_seeds) != batch_size)
        ):
            raise ValueError("Stochastic gate inference needs one gate seed per member.")

        images, proprio, prompts = self._model_inputs(observations, instructions)
        prediction = self.model.infer_joint(
            prompt=prompts,
            input_image=images,
            num_video_frames=self.num_video_frames,
            action_horizon=self.action_horizon,
            proprio=proprio,
            negative_prompt=self.negative_prompt,
            text_cfg_scale=self.text_cfg_scale,
            num_inference_steps=self.num_inference_steps,
            sigma_shift=self.config.rollout.get("sigma_shift", None),
            seed=list(diffusion_seeds),
            rand_device=self.rand_device,
            tiled=self.tiled,
            return_video=False,
            use_adaptive_gate_policy=internal_gate,
            sample_adaptive_gate=internal_gate and stochastic_gate,
            adaptive_gate_seed=(
                list(gate_seeds) if internal_gate and gate_seeds is not None else None
            ),
            collect_adaptive_gate_trace=internal_gate and stochastic_gate and collect_gate_chunks,
            chunk_gate_logits=chunk_gate_logits,
            episode_gate_offset=episode_gate_offset if internal_gate else None,
            show_progress=False,
        )

        raw_actions = prediction["action"]
        if not isinstance(raw_actions, list) or len(raw_actions) != batch_size:
            raise ValueError("Wan2.2 batched action output does not match input batch.")
        actions = self._denormalize_actions(torch.stack(raw_actions, dim=0))
        action_list = [actions[index] for index in range(batch_size)]

        if internal_gate and stochastic_gate and collect_gate_chunks:
            chunks = self._split_trace(
                prediction.get("adaptive_gate_trace", []), batch_size
            )
            return action_list, chunks, None

        gate_trajectory = prediction.get("adaptive_gate_trajectory")
        if not torch.is_tensor(gate_trajectory) or gate_trajectory.ndim != 2:
            raise RuntimeError("Adaptive-gate inference returned no gate trajectory.")
        if gate_trajectory.shape[1] != batch_size:
            raise ValueError("Adaptive gate trajectory batch size does not match input.")
        gate_traces = gate_trajectory.float().transpose(0, 1).tolist()
        return action_list, None, gate_traces

    def infer_fixed_batch(
        self,
        observations: Sequence[dict[str, Any]],
        instructions: str | Sequence[str],
        *,
        diffusion_seeds: Sequence[int],
        visual_gate: float,
    ) -> list[np.ndarray]:
        batch_size = len(observations)
        if len(diffusion_seeds) != batch_size:
            raise ValueError("Diffusion seed and observation batch lengths differ.")
        gate = float(visual_gate)
        if not 0.0 <= gate <= 1.0:
            raise ValueError(f"visual_gate must be in [0, 1], got {visual_gate}.")

        images, proprio, prompts = self._model_inputs(observations, instructions)
        prediction = self.model.infer_joint(
            prompt=prompts,
            input_image=images,
            num_video_frames=self.num_video_frames,
            action_horizon=self.action_horizon,
            proprio=proprio,
            negative_prompt=self.negative_prompt,
            text_cfg_scale=self.text_cfg_scale,
            num_inference_steps=self.num_inference_steps,
            sigma_shift=self.sigma_shift,
            seed=list(diffusion_seeds),
            rand_device=self.rand_device,
            tiled=self.tiled,
            return_video=False,
            visual_gate=gate,
            use_adaptive_gate_policy=False,
            show_progress=False,
        )
        raw_actions = prediction["action"]
        if not isinstance(raw_actions, list) or len(raw_actions) != batch_size:
            raise ValueError("Wan2.2 batched action output does not match input batch.")
        actions = self._denormalize_actions(torch.stack(raw_actions, dim=0))
        batched = [actions[index] for index in range(batch_size)]
        return batched

    def infer_cfg_batch(
        self,
        observations: Sequence[dict[str, Any]],
        instructions: str | Sequence[str],
        *,
        diffusion_seeds: Sequence[int],
        gate_cfg_scale: float | Callable[[torch.Tensor], torch.Tensor],
        gate_cfg_out: list | None = None,
    ) -> list[np.ndarray]:
        batch_size = len(observations)
        if len(diffusion_seeds) != batch_size:
            raise ValueError("Diffusion seed and observation batch lengths differ.")

        images, proprio, prompts = self._model_inputs(observations, instructions)
        prediction = self.model.infer_joint(
            prompt=prompts,
            input_image=images,
            num_video_frames=self.num_video_frames,
            action_horizon=self.action_horizon,
            proprio=proprio,
            negative_prompt=self.negative_prompt,
            text_cfg_scale=self.text_cfg_scale,
            num_inference_steps=self.num_inference_steps,
            sigma_shift=self.sigma_shift,
            seed=list(diffusion_seeds),
            rand_device=self.rand_device,
            tiled=self.tiled,
            return_video=False,
            use_adaptive_gate_policy=False,
            gate_cfg_scale=gate_cfg_scale,
            gate_cfg_out=gate_cfg_out,
            show_progress=False,
        )
        raw_actions = prediction["action"]
        if not isinstance(raw_actions, list) or len(raw_actions) != batch_size:
            raise ValueError("Wan2.2 batched action output does not match input batch.")
        actions = self._denormalize_actions(torch.stack(raw_actions, dim=0))
        return [actions[index] for index in range(batch_size)]
