from __future__ import annotations

import torch, os
import numpy as np

from loguru import logger
from omegaconf import OmegaConf
from PIL import Image
from omegaconf import DictConfig
from typing import Any, Optional, Tuple
from typing_extensions import Self
from pathlib import Path

from cardea.experiments.robotwin.eval_runtime import resolve_checkpoint_dir
from cardea.model.negative_prompt import DEFAULT_NEGATIVE_PROMPT
from cardea.pipeline.visual_gate import VisualGateSampler

from cardea.utils import (set_global_seed)

torch.autograd.set_detect_anomaly(False)


os.umask(0o000)

from cardea.model.uwm_wan22 import WAMWanVideo
from cardea.pipeline.base_pipeline import BasePipeline, configure_logging


class WAN22Pipeline(BasePipeline):
    checkpoint_model_cls = WAMWanVideo
    loads_init_checkpoint = True

    transformer_model: WAMWanVideo

    def __init__(
        self,
        config: DictConfig,
        transformer_model: WAMWanVideo,
        eval_runtime: Optional[dict[str, Any]] = None,
    ) -> None:
        self._config = config
        self._transformer_model = transformer_model
        self._eval_runtime = eval_runtime or {}

        self._worker_init_fn = set_global_seed(config.seed, get_worker_init_fn=True)
        self.seed = int(config.seed)
        self.batch_size = int(config.batch_size)
        self.num_workers = int(config.num_workers)
        self._visual_gate_sampler = VisualGateSampler.from_config(
            config.train.visual_gate,
            mot_mode=str(config.model.mot_mode),
        )
        if self._visual_gate_sampler.enabled:
            sampler = self._visual_gate_sampler
            detail = (
                "gamma ~ U[0, 1)"
                if sampler.distribution == "uniform"
                else f"P(gamma=1)={sampler.probability_gamma_one:.3f}, "
                     f"P(gamma=0)={1.0 - sampler.probability_gamma_one:.3f}"
            )
            logger.info(f"[Pipeline] Per-sample training visual gate enabled: {detail}.")

        self.learning_rate = float(config.scheduler.learning_rate)
        self.num_train_epochs = int(config.scheduler.num_epochs)
        self.max_train_steps = (
            int(config.scheduler.max_steps)
            if config.scheduler.get("max_steps") is not None
            else None
        )
        self.gradient_accumulation_steps = int(
            config.train.gradient_accumulation_steps
        )

        Path(config.output_dir).mkdir(parents=True, exist_ok=True)
        self.experiment_dir = Path(config.output_dir)
        logger.info(f"[Pipeline] Using experiment_dir: {self.experiment_dir.resolve().as_posix()}")

    @torch.no_grad()
    def _decode_video_latents_for_visualization(self, video_latents: torch.Tensor) -> torch.Tensor:
        if video_latents.ndim == 4:
            video_latents = video_latents.unsqueeze(0)
        if video_latents.ndim != 5:
            raise ValueError("`video_latents` must be [B,C,F,H,W] or [C,F,H,W], got {tuple(video_latents.shape)}")
        if video_latents.shape[0] != 1:
            raise ValueError(f"Expected one latent video for visualization, got batch size {video_latents.shape[0]}.")

        model = self.transformer_model
        vae = model.vae
        latents = video_latents.to(device="cpu", dtype=model.torch_dtype)
        decoded_videos = vae.decode(
            latents,
            device=self.device,
            tiled=False,
            tile_size=(30, 52),
            tile_stride=(15, 26),
        )
        decoded = decoded_videos[0].detach().float().clamp(-1, 1).cpu()

        if decoded.ndim != 4 or decoded.shape[0] != 3:
            raise ValueError(f"Decoded video must be [3,T,H,W], got {tuple(decoded.shape)}")
        return decoded

    @torch.no_grad()
    def infer_joint(self, step: Optional[int] = None) -> None:
        if not self.accelerator.is_main_process:
            return

        batch = self._get_train_infer_batch()

        for sample_position in range(3):
            self._infer_joint_sample(
                batch=batch,
                sample_position=sample_position,
                step=step,
            )

    def _infer_joint_sample(
        self,
        *,
        batch: dict[str, Any],
        sample_position: int,
        step: Optional[int],
    ) -> None:
        def _normalized_video_to_pil(video: torch.Tensor) -> list[Image.Image]:
            if video.ndim != 4 or video.shape[0] != 3:
                raise ValueError(f"`video` must be [3,T,H,W], got {tuple(video.shape)}")
            video = video.detach().float().clamp(-1, 1).cpu()
            frames = []
            for frame_idx in range(video.shape[1]):
                frame = ((video[:, frame_idx] + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8)
                frames.append(Image.fromarray(frame.permute(1, 2, 0).numpy()))
            return frames

        def _save_gif(frames: list[Image.Image], path: Path) -> None:
            if not frames:
                raise ValueError(f"Cannot save empty GIF to {path}.")
            frames[0].save(path, save_all=True, append_images=frames[1:], duration=100, loop=0)

        def _make_comparison_frames(
            pred_frames: list[Image.Image],
            gt_frames: list[Image.Image],
        ) -> list[Image.Image]:
            comparison_frames = []
            for pred_frame, gt_frame in zip(pred_frames, gt_frames):
                pred_frame = pred_frame.convert("RGB")
                gt_frame = gt_frame.convert("RGB")
                if pred_frame.size != gt_frame.size:
                    raise ValueError(f"Pred/GT frame size mismatch: {pred_frame.size} vs {gt_frame.size}.")
                canvas = Image.new("RGB", (pred_frame.width * 2, pred_frame.height))
                canvas.paste(pred_frame, (0, 0))
                canvas.paste(gt_frame, (pred_frame.width, 0))
                comparison_frames.append(canvas)
            return comparison_frames

        def _action_output_to_tensor(action_output: Any) -> torch.Tensor:
            if isinstance(action_output, torch.Tensor):
                action_tensor = action_output
            elif isinstance(action_output, (list, tuple)):
                if len(action_output) != 1:
                    raise ValueError(f"`output['action']` must contain one sample, got {len(action_output)}.")
                action_tensor = action_output[0]
            else:
                raise TypeError(f"Unsupported `output['action']` type: {type(action_output)!r}")

            if action_tensor.ndim == 3 and action_tensor.shape[0] == 1:
                action_tensor = action_tensor[0]
            if action_tensor.ndim != 2:
                raise ValueError(f"`output['action']` must be [T,A] or [1,T,A], got {tuple(action_tensor.shape)}")
            return action_tensor.detach().float().cpu()

        def _save_action_arrays(action_dir: Path, action_payload: dict[str, np.ndarray]) -> None:
            action_dir.mkdir(parents=True, exist_ok=True)
            for name, array in action_payload.items():
                np.save(action_dir / f"{name}.npy", array)

        step_name = "initial" if step is None else f"step_{int(step):06d}"
        output_dir = self.experiment_dir / "infer_joint" / step_name
        output_dir.mkdir(parents=True, exist_ok=True)

        video = batch.get("video")
        video_latents = batch.get("video_latents")
        has_video = isinstance(video, torch.Tensor)
        has_video_latents = isinstance(video_latents, torch.Tensor)
        if has_video == has_video_latents:
            raise ValueError("Joint inference requires exactly one of `batch['video']` or `batch['video_latents']`.")

        if has_video:
            if video.ndim != 5 or video.shape[1] != 3:
                raise ValueError(f"`batch['video']` must be [B,3,T,H,W], got {tuple(video.shape)}")
            batch_size = int(video.shape[0])
            input_source = "video"
            input_shape = tuple(video.shape)
        else:
            if video_latents.ndim != 5:
                raise ValueError(f"`batch['video_latents']` must be [B,C,F,H,W], got {tuple(video_latents.shape)}")
            expected_channels = int(self.transformer_model.vae_config.vae_latent_dim)
            if video_latents.shape[1] != expected_channels:
                raise ValueError(
                    "`batch['video_latents']` channel dimension mismatch: "
                    f"expected {expected_channels}, got {video_latents.shape[1]}."
                )
            batch_size = int(video_latents.shape[0])
            input_source = "video_latents"
            input_shape = tuple(video_latents.shape)

        action = batch.get("action")
        if not isinstance(action, torch.Tensor):
            raise ValueError("`batch['action']` must be provided for joint inference.")
        if action.ndim != 3:
            raise ValueError(f"`batch['action']` must be [B,T,A], got {tuple(action.shape)}")
        if action.shape[0] != batch_size:
            raise ValueError(
                f"`batch['action']` batch size must match input batch size, got {action.shape[0]} vs {batch_size}."
            )
        sample_idx_value = batch.get("idx")
        if not isinstance(sample_idx_value, torch.Tensor) or sample_idx_value.ndim != 1:
            raise ValueError("Fixed training inference batch must provide `idx` as [B].")
        dataset_sample_idx = int(sample_idx_value[sample_position].item())
        sample_name = f"sample_{dataset_sample_idx:08d}"

        sample_video = None
        sample_video_latents = None
        input_image = None
        first_frame_latents = None
        if has_video:
            sample_video = video[sample_position : sample_position + 1]
            input_image = sample_video[:, :, 0]
            num_video_frames = int(sample_video.shape[2])
            input_shape = tuple(sample_video.shape)
        else:
            sample_video_latents = video_latents[sample_position : sample_position + 1]
            first_frame_latents = sample_video_latents[:, :, 0:1]
            temporal_factor = int(self.transformer_model.vae_config.vae_stride[0])
            num_video_frames = (int(sample_video_latents.shape[2]) - 1) * temporal_factor + 1
            input_shape = tuple(sample_video_latents.shape)
        sample_action = action[sample_position : sample_position + 1]
        action_horizon = int(sample_action.shape[1])

        prompt_data = batch.get("prompt")
        if isinstance(prompt_data, (list, tuple)):
            prompt = str(prompt_data[sample_position])
        elif isinstance(prompt_data, str):
            prompt = prompt_data
        else:
            prompt = None

        context = batch.get("context")
        context_mask = batch.get("context_mask")
        if isinstance(context, torch.Tensor) and isinstance(context_mask, torch.Tensor):
            context = context[sample_position : sample_position + 1]
            context_mask = context_mask[sample_position : sample_position + 1]
            infer_prompt = None
        elif context is not None or context_mask is not None:
            raise ValueError("`context` and `context_mask` must be provided together.")
        else:
            context = None
            context_mask = None
            infer_prompt = prompt

        negative_context = None
        negative_context_mask = None
        if getattr(self.transformer_model, "text_encoder", None) is None:
            negative_context, negative_context_mask = self.train_dataset._get_cached_text_context(DEFAULT_NEGATIVE_PROMPT)

        action_is_pad = batch.get("action_is_pad")
        sample_action_is_pad = None
        if isinstance(action_is_pad, torch.Tensor):
            if action_is_pad.ndim != 2:
                raise ValueError(f"`batch['action_is_pad']` must be [B,T], got {tuple(action_is_pad.shape)}")
            sample_action_is_pad = action_is_pad[sample_position : sample_position + 1]

        proprio = None
        if getattr(self.transformer_model, "proprio_encoder", None) is not None:
            sample_proprio = batch.get("proprio")
            if not isinstance(sample_proprio, torch.Tensor):
                raise ValueError("`batch['proprio']` is required because the model has a proprio encoder.")
            if sample_proprio.ndim != 3:
                raise ValueError(f"`batch['proprio']` must be [B,T,D], got {tuple(sample_proprio.shape)}")
            if sample_proprio.shape[0] != batch_size:
                raise ValueError(
                    f"`batch['proprio']` batch size must match input batch size, got {sample_proprio.shape[0]} vs {batch_size}."
                )
            proprio = sample_proprio[sample_position, 0]

        num_inference_steps = int(self._config.scheduler.get("eval_num_inference_steps", 50))
        eval_visual_gate_mode = str(
            OmegaConf.select(self._config, "eval.visual_gate_mode", default="fixed")
        ).strip().lower()
        if eval_visual_gate_mode not in {"fixed", "policy"}:
            raise ValueError(
                "`eval.visual_gate_mode` must be one of ['fixed', 'policy'], "
                f"got {eval_visual_gate_mode!r}."
            )
        eval_visual_gate = OmegaConf.select(self._config, "eval.visual_gate", default=None)
        use_adaptive_gate_policy = eval_visual_gate_mode == "policy"
        if use_adaptive_gate_policy and eval_visual_gate is not None:
            raise ValueError("Policy gate inference requires `eval.visual_gate=null`.")

        logger.info(
            f"[infer_joint] Running joint inference at {step_name} with "
            f"dataset_sample_idx={dataset_sample_idx}, "
            f"input_source={input_source}, input_shape={input_shape}, action_shape={tuple(sample_action.shape)}, "
            f"num_inference_steps={num_inference_steps}."
        )
        output = self.transformer_model.infer_joint(
            prompt=infer_prompt,
            input_image=input_image,
            num_video_frames=num_video_frames,
            action_horizon=action_horizon,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            negative_prompt=DEFAULT_NEGATIVE_PROMPT,
            negative_context=negative_context,
            negative_context_mask=negative_context_mask,
            text_cfg_scale=1.,
            num_inference_steps=num_inference_steps,
            seed=self.seed,
            rand_device="cpu",
            first_frame_latents=first_frame_latents,
            visual_gate=eval_visual_gate,
            use_adaptive_gate_policy=use_adaptive_gate_policy,
        )

        pred_frames = output["video"]
        if sample_video is not None:
            gt_frames = _normalized_video_to_pil(sample_video[0])
        else:
            gt_video = self._decode_video_latents_for_visualization(sample_video_latents)
            gt_frames = _normalized_video_to_pil(gt_video)
        comparison_frames = _make_comparison_frames(pred_frames, gt_frames)

        pred_action = _action_output_to_tensor(output["action"])
        gt_action = sample_action[0].detach().float().cpu()
        action_payload = {
            "pred_action": pred_action.numpy().astype(np.float32),
            "gt_action": gt_action.numpy().astype(np.float32),
        }
        if sample_action_is_pad is not None:
            action_payload["action_is_pad"] = sample_action_is_pad[0].detach().cpu().numpy().astype(bool)

        action_mae = action_mse = action_max_abs = None
        if tuple(pred_action.shape) == tuple(gt_action.shape):
            action_error = pred_action - gt_action
            action_payload["action_abs_error"] = action_error.abs().numpy().astype(np.float32)
            action_mae = float(action_error.abs().mean().item())
            action_mse = float((action_error ** 2).mean().item())
            action_max_abs = float(action_error.abs().max().item())
        else:
            logger.warning(
                f"[infer_joint] Pred/GT action shape mismatch: {tuple(pred_action.shape)} vs {tuple(gt_action.shape)}."
            )

        first_frame_path = output_dir / f"{sample_name}_first_frame.png"
        pred_path = output_dir / f"{sample_name}_pred.gif"
        gt_path = output_dir / f"{sample_name}_gt.gif"
        compare_path = output_dir / f"{sample_name}_pred_gt.gif"
        action_path = output_dir / f"{sample_name}_actions"
        metadata_path = output_dir / f"{sample_name}_metadata.txt"

        gt_frames[0].save(first_frame_path)
        _save_gif(pred_frames, pred_path)
        _save_gif(gt_frames, gt_path)
        _save_gif(comparison_frames, compare_path)
        _save_action_arrays(action_path, action_payload)

        gate_trajectory_path = None
        if "adaptive_gate_trajectory" in output:
            gate_trajectory_path = output_dir / f"{sample_name}_adaptive_gate.npy"
            np.save(
                gate_trajectory_path,
                output["adaptive_gate_trajectory"].numpy().astype(np.float32),
            )

        metadata_lines = [
            f"step: {step_name}",
            f"dataset_sample_idx: {dataset_sample_idx}",
            f"sample_position: {sample_position}",
            f"input_source: {input_source}",
            f"input_shape: {input_shape}",
            f"video_shape: {tuple(sample_video.shape) if sample_video is not None else ''}",
            f"video_latents_shape: {tuple(sample_video_latents.shape) if sample_video_latents is not None else ''}",
            f"action_shape: {tuple(sample_action.shape)}",
            f"pred_action_shape: {tuple(pred_action.shape)}",
            f"action_path: {action_path.as_posix()}",
            f"num_video_frames: {num_video_frames}",
            f"action_horizon: {action_horizon}",
            f"num_inference_steps: {num_inference_steps}",
            f"seed: {self.seed}",
            f"prompt: {prompt or ''}",
            f"visual_gate_mode: {eval_visual_gate_mode}",
            f"adaptive_gate_trajectory_path: {gate_trajectory_path.as_posix() if gate_trajectory_path else ''}",
        ]
        if action_mae is not None:
            metadata_lines.extend(
                [
                    f"action_mae: {action_mae:.8f}",
                    f"action_mse: {action_mse:.8f}",
                    f"action_max_abs: {action_max_abs:.8f}",
                ]
            )
        metadata_path.write_text("\n".join(metadata_lines) + "\n", encoding="utf-8")
        logger.info(f"[infer_joint] Saved outputs to {output_dir.resolve().as_posix()}")

    @classmethod
    def from_config(cls, config: DictConfig, **kwargs) -> Self:
        mode = str(kwargs.get("mode", "train")).strip().lower()
        if mode not in {"train", "eval"}:
            raise ValueError(f"Unsupported pipeline mode: {mode}. Expected one of: train, eval.")
        eval_runtime = cls._configure_eval_runtime(config) if mode == "eval" else None

        def _resolve_device() -> str:
            if not torch.cuda.is_available():
                return "cpu", True

            device_count = torch.cuda.device_count()
            if device_count <= 1:
                torch.cuda.set_device(0)
                return "cuda:0", True

            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            if local_rank < 0 or local_rank >= device_count:
                local_rank = 0

            torch.cuda.set_device(local_rank)
            return f"cuda:{local_rank}", local_rank == 0

        device, is_local_main_process = _resolve_device()

        model_config = config.model
        dataset_config = config.dataset

        log_file = None
        log_link = None
        if config.logging.log_file is not None:
            configured_log_file = Path(config.logging.log_file)
            if configured_log_file.is_absolute():
                log_file = configured_log_file
            else:
                output_dir = Path(config.output_dir)
                log_link = output_dir / configured_log_file
                log_file = (
                    Path(__file__).resolve().parents[2]
                    / "pipeline_logs"
                    / output_dir.parent.name
                    / output_dir.name
                    / configured_log_file
                )

        configure_logging(
            logging_cfg=config.logging,
            log_file=log_file,
            log_link=log_link,
            is_local_main_process=is_local_main_process,
        )
        logger.info(f"HF_HOME: {os.environ['HF_HOME']}")
        logger.info(f"[Pipeline] pretrained model id: {model_config.model_id}")

        video_dit_config = model_config.video_dit
        action_dit_config = model_config.action_dit
        vae_config = model_config.vae
        text_encoder_config = model_config.text_encoder
        video_scheduler_config = model_config.video_scheduler
        action_scheduler_config = model_config.action_scheduler

        is_pipeline_eval = eval_runtime is not None
        eval_checkpoint_dir = eval_runtime["checkpoint_dir"] if eval_runtime is not None else None

        configured_proprio_dim = OmegaConf.select(model_config, "proprio_dim")
        if configured_proprio_dim is not None:
            configured_proprio_dim = int(configured_proprio_dim)
        proprio_dim = configured_proprio_dim
        proprio_pre_add = bool(OmegaConf.select(model_config, "proprio_pre_add", default=False))

        if is_pipeline_eval:
            checkpoint_path = Path(eval_checkpoint_dir) / "model.safetensors"
            has_proprio_encoder = False
            if checkpoint_path.is_file():
                try:
                    from safetensors import safe_open

                    with safe_open(checkpoint_path.as_posix(), framework="pt", device="cpu") as handle:
                        has_proprio_encoder = any(key.startswith("proprio_encoder.") for key in handle.keys())
                except Exception as exc:
                    logger.warning(f"Could not inspect checkpoint proprio keys in {checkpoint_path}: {exc}")
                    has_proprio_encoder = True
            if has_proprio_encoder:
                if configured_proprio_dim is None:
                    raise ValueError(
                        "Checkpoint has `proprio_encoder.*` tensors but `model.proprio_dim` is not configured."
                    )
                proprio_dim = configured_proprio_dim
            elif configured_proprio_dim is not None:
                logger.warning(
                    "[Pipeline] Eval checkpoint has no `proprio_encoder.*`; disabling proprio encoder for eval."
                )
                proprio_dim = None

        action_dit_pretrained_path = OmegaConf.select(model_config, "action_dit_pretrained_path")
        if action_dit_pretrained_path:
            action_dit_path = Path(str(action_dit_pretrained_path))
            if not action_dit_path.is_absolute():
                action_dit_path = Path(__file__).resolve().parents[2] / action_dit_path
            if not action_dit_path.is_file():
                raise FileNotFoundError(
                    f"[Pipeline] ActionDiT init checkpoint not found: {action_dit_path}"
                )
            action_dit_pretrained_path = action_dit_path.resolve().as_posix()

        wam = WAMWanVideo.from_wan22_pretrained(
            device=device,
            torch_dtype=torch.bfloat16,
            model_id=model_config.model_id,
            tokenizer_model_id=model_config.tokenizer_model_id,
            tokenizer_max_len=int(model_config.tokenizer_max_len),
            load_text_encoder=bool(True if is_pipeline_eval else not dataset_config.train.load_text_embeds),
            proprio_dim=(None if proprio_dim is None else int(proprio_dim)),
            redirect_common_files=bool(model_config.redirect_common_files),
            video_dit_config=video_dit_config,
            vae_config=vae_config,
            action_dit_config=action_dit_config,
            action_dit_pretrained_path=action_dit_pretrained_path,
            skip_dit_load_from_pretrain=bool(model_config.skip_dit_load_from_pretrain),
            mot_checkpoint_mixed_attn=bool(model_config.mot_checkpoint_mixed_attn),
            video_train_shift=float(video_scheduler_config.flow_shift),
            video_infer_shift=float(video_scheduler_config.inference_flow_shift),
            video_num_train_timesteps=int(video_scheduler_config.train_sampling_steps),
            action_train_shift=float(action_scheduler_config.flow_shift),
            action_infer_shift=float(action_scheduler_config.inference_flow_shift),
            action_num_train_timesteps=int(action_scheduler_config.train_sampling_steps),
            loss_lambda_video=float(model_config.loss.lambda_video),
            loss_lambda_action=float(model_config.loss.lambda_action),
            adaptive_gate_policy_config=OmegaConf.select(
                model_config,
                "adaptive_gate_policy",
                default=None,
            ),
            mot_mode=str(model_config.mot_mode),
        )
        logger.info(f"[Pipeline] Loaded WAMWanVideo model on {device}")

        pipeline = cls(
            config=config,
            transformer_model=wam,
            eval_runtime=eval_runtime,
        )

        init_checkpoint = config.train.get("init_checkpoint")
        if (
            cls.loads_init_checkpoint
            and mode == "train"
            and init_checkpoint not in (None, "", "null", "None", False)
        ):
            if config.train.get("resume") not in (None, "", "null", "None", False):
                raise ValueError("`train.init_checkpoint` and `train.resume` are exclusive.")
            checkpoint_dir = resolve_checkpoint_dir(str(init_checkpoint))
            wam.load_checkpoint(checkpoint_dir)
            logger.info(
                "[Pipeline] Initialized weights from checkpoint: "
                f"{Path(checkpoint_dir).resolve().as_posix()}"
            )

        return pipeline

    def _train_step(
        self,
        sample: dict[str, Any],
        batch_idx: int,
        step_idx: int = -1,
        epoch_idx: int = -1,
        loss_config: DictConfig = None,
    ) -> Tuple[torch.Tensor, dict[str, float]]:
        visual_gate = self._visual_gate_sampler.sample(
            batch_size=int(sample["action"].shape[0]),
            rank=int(self.accelerator.process_index),
            epoch=epoch_idx,
            batch_idx=batch_idx,
        )

        step_loss, loss_dict = self._transformer_model(
            sample=sample,
            visual_gate=visual_gate,
        )

        if visual_gate is not None:
            action_loss_per_sample = loss_dict.pop("_loss_action_per_sample")
            if self._visual_gate_sampler.distribution == "uniform":
                gamma = visual_gate.to(
                    device=self.accelerator.device,
                    dtype=torch.float32,
                )
                gamma_one = gamma >= 0.5
                group_keys = ("loss_action_gamma_low", "loss_action_gamma_high")
            else:
                gamma_one = visual_gate.to(
                    device=self.accelerator.device,
                    dtype=torch.bool,
                )
                gamma = gamma_one.to(dtype=torch.float32)
                group_keys = ("loss_action_gamma_zero", "loss_action_gamma_one")
            action_loss_per_sample = action_loss_per_sample.to(
                device=self.accelerator.device,
                dtype=torch.float32,
            )
            local_stats = torch.stack(
                [
                    (~gamma_one).sum(dtype=torch.float32),
                    action_loss_per_sample[~gamma_one].sum(),
                    gamma_one.sum(dtype=torch.float32),
                    action_loss_per_sample[gamma_one].sum(),
                    gamma.sum(),
                ]
            )
            count_zero, loss_zero, count_one, loss_one, gamma_sum = self.accelerator.reduce(
                local_stats,
                reduction="sum",
            )
            sample_count = count_zero + count_one
            loss_dict["loss_action"] = float(((loss_zero + loss_one) / sample_count).item())
            loss_dict["visual_gate_one_fraction"] = float((count_one / sample_count).item())
            loss_dict["visual_gate_mean"] = float((gamma_sum / sample_count).item())
            if bool((count_one > 0).item()):
                loss_dict[group_keys[1]] = float((loss_one / count_one).item())
            if bool((count_zero > 0).item()):
                loss_dict[group_keys[0]] = float((loss_zero / count_zero).item())

        return step_loss, loss_dict
