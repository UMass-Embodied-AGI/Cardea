from __future__ import annotations

import json
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from PIL import Image
from loguru import logger
from typing import Any, Optional, Callable, Sequence, Union
from pathlib import Path
from tqdm import tqdm

from diffusers.models.modeling_outputs import Transformer2DModelOutput
from safetensors.torch import load as load_safetensors_bytes
from safetensors.torch import save as save_safetensors_bytes

from cardea.model.adaptive_gate_policy import (
    FFDAdaptiveGatePolicy,
    GRPOAdaptiveGatePolicy,
    GRPOChunkGatePolicy,
)
from cardea.model.mot import MoT, normalize_visual_gate

FASTWAM_SRC = Path(__file__).resolve().parents[2] / "thirdparty" / "fastwam" / "src"
if str(FASTWAM_SRC) not in sys.path:
    sys.path.insert(0, str(FASTWAM_SRC))

from thirdparty.fastwam.src.fastwam.models.wan22.wan_video_dit import WanVideoDiT
from thirdparty.fastwam.src.fastwam.models.wan22.action_dit import ActionDiT
from thirdparty.fastwam.src.fastwam.models.wan22.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
from thirdparty.fastwam.src.fastwam.models.wan22.helpers.loader import load_wan22_ti2v_5b_components


DEFAULT_NEGATIVE_PROMPT = (
    "A chaotic sequence with misshapen, deformed limbs in heavy motion blur, sudden disappearance, "
    "jump cuts, jerky movements, rapid shot changes, frames out of sync, inconsistent character shapes, "
    "temporal artifacts, jitter, and ghosting effects, creating a disorienting visual experience."
)


class WAMWanVideo(torch.nn.Module):
    def __init__(
        self,
        video_expert: WanVideoDiT,
        action_expert: ActionDiT,
        mot: MoT,
        vae,
        vae_config: DictConfig,
        text_encoder = None,
        tokenizer = None,
        text_dim: Optional[int] = None,
        proprio_dim: Optional[int] = None,
        device: str = "cpu",
        torch_dtype: torch.dtype = torch.float32,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
        adaptive_gate_policy: Optional[nn.Module] = None,
        mot_mode: str = "joint",
        infer_dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.video_expert = video_expert
        self.action_expert = action_expert
        self.mot = mot
        self.dit = self.mot

        self.vae = vae
        self.vae_config = vae_config
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer

        expected_latent_dim = int(self.vae_config.vae_latent_dim)
        expected_temporal_factor = int(self.vae_config.vae_stride[0])
        expected_spatial_factor = int(self.vae_config.vae_downsample_rate)
        if int(self.vae.z_dim) != expected_latent_dim:
            raise ValueError(
                "Wan VAE latent channel mismatch: "
                f"config={expected_latent_dim}, loaded_vae={self.vae.z_dim}."
            )
        if int(self.vae.temporal_downsample_factor) != expected_temporal_factor:
            raise ValueError(
                "Wan VAE temporal downsample mismatch: "
                f"config={expected_temporal_factor}, "
                f"loaded_vae={self.vae.temporal_downsample_factor}."
            )
        if int(self.vae.upsampling_factor) != expected_spatial_factor:
            raise ValueError(
                "Wan VAE spatial downsample mismatch: "
                f"config={expected_spatial_factor}, loaded_vae={self.vae.upsampling_factor}."
            )

        self.mot_mode = str(mot_mode)
        if self.mot_mode not in {"joint", "action"}:
            raise ValueError(
                f"`model.mot_mode` must be one of ['action', 'joint'], got {self.mot_mode!r}."
            )

        if text_dim is None:
            if self.text_encoder is None:
                raise ValueError("`text_dim` is required when `text_encoder` is not loaded.")
            text_dim = int(self.text_encoder.dim)
        self.text_dim = int(text_dim)
        self.proprio_dim = None if proprio_dim is None else int(proprio_dim)
        if self.proprio_dim is not None:
            self.proprio_encoder = nn.Linear(self.proprio_dim, self.text_dim).to(torch_dtype)
        else:
            self.proprio_encoder = None

        self.train_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=video_num_train_timesteps,
            shift=video_train_shift,
        )
        self.infer_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=video_num_train_timesteps,
            shift=video_infer_shift,
        )
        self.train_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps,
            shift=action_train_shift,
        )
        self.infer_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps,
            shift=action_infer_shift,
        )
        self.train_scheduler = self.train_video_scheduler
        self.infer_scheduler = self.infer_video_scheduler

        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        self.infer_dtype = infer_dtype
        self.loss_lambda_video = float(loss_lambda_video)
        self.loss_lambda_action = float(loss_lambda_action)
        self.adaptive_gate_policy = adaptive_gate_policy

        self.to(self.device)

    @classmethod
    def from_wan22_pretrained(
        cls,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        model_id: str = "Wan-AI/Wan2.2-TI2V-5B",
        tokenizer_model_id: str = "Wan-AI/Wan2.1-T2V-1.3B",
        tokenizer_max_len: int = 512,
        load_text_encoder: bool = True,
        proprio_dim: Optional[int] = None,
        redirect_common_files: bool = True,
        video_dit_config: dict[str, Any] | None = None,
        vae_config: DictConfig | None = None,
        action_dit_config: dict[str, Any] | None = None,
        action_dit_pretrained_path: str | None = None,
        skip_dit_load_from_pretrain: bool = False,
        mot_checkpoint_mixed_attn: bool = True,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
        adaptive_gate_policy_config: DictConfig | dict[str, Any] | None = None,
        infer_dtype: torch.dtype = torch.float32,
        mot_mode: str | None = None,
    ) -> "WAMWanVideo":
        if video_dit_config is None:
            raise ValueError("`video_dit_config` is required for WAMWanVideo.from_wan22_pretrained().")
        if vae_config is None:
            raise ValueError("`vae_config` is required for WAMWanVideo.from_wan22_pretrained().")

        components = load_wan22_ti2v_5b_components(
            device=device,
            torch_dtype=torch_dtype,
            model_id=model_id,
            tokenizer_model_id=tokenizer_model_id,
            tokenizer_max_len=tokenizer_max_len,
            redirect_common_files=redirect_common_files,
            dit_config=OmegaConf.to_container(video_dit_config, resolve=True),
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            load_text_encoder=load_text_encoder,
        )

        video_expert = components.dit
        video_expert.use_gradient_checkpointing = bool(mot_checkpoint_mixed_attn)
        init_action_from_video = bool(action_dit_config.get("init_with_pretrained_params", False))
        action_expert = ActionDiT.from_pretrained(
            action_dit_config=action_dit_config,
            action_dit_pretrained_path=action_dit_pretrained_path,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            device=device,
            torch_dtype=torch_dtype,
        )

        if int(action_expert.num_heads) != int(video_expert.num_heads):
            raise ValueError("ActionDiT `num_heads` must match video expert for MoT mixed attention.")
        if int(action_expert.attn_head_dim) != int(video_expert.attn_head_dim):
            raise ValueError("ActionDiT `attn_head_dim` must match video expert for MoT mixed attention.")
        if int(len(action_expert.blocks)) != int(len(video_expert.blocks)):
            raise ValueError("ActionDiT `num_layers` must match video expert.")

        mot = MoT(
            mixtures={"video": video_expert, "action": action_expert},
            mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        )

        adaptive_gate_policy = None
        if adaptive_gate_policy_config is not None:
            policy_config = OmegaConf.to_container(
                OmegaConf.create(adaptive_gate_policy_config),
                resolve=True,
            )
            if not isinstance(policy_config, dict):
                raise TypeError("`adaptive_gate_policy_config` must resolve to a mapping.")
            policy_enabled = bool(policy_config.pop("enabled", False))
            if policy_enabled:
                policy_type = str(policy_config.pop("policy_type", "ffd")).strip().lower()
                policy_classes = {
                    "ffd": FFDAdaptiveGatePolicy,
                    "grpo": GRPOAdaptiveGatePolicy,
                    "grpo_chunk": GRPOChunkGatePolicy,
                }
                if policy_type not in policy_classes:
                    raise ValueError(
                        "`adaptive_gate_policy.policy_type` must be one of "
                        f"{sorted(policy_classes)}, got {policy_type!r}."
                    )
                policy_kwargs = policy_config.pop(policy_type)
                for unused_policy_type in policy_classes:
                    policy_config.pop(unused_policy_type, None)

                if policy_type == "grpo_chunk":
                    adaptive_gate_policy = GRPOChunkGatePolicy(**policy_kwargs)
                else:
                    adaptive_gate_policy = policy_classes[policy_type](
                        latent_channels=int(vae_config.vae_latent_dim),
                        **policy_config,
                        **policy_kwargs,
                    )

        model = cls(
            video_expert=video_expert,
            action_expert=action_expert,
            mot=mot,
            vae=components.vae,
            vae_config=vae_config,
            text_encoder=components.text_encoder,
            tokenizer=components.tokenizer,
            text_dim=int(video_dit_config.text_dim),
            proprio_dim=proprio_dim,
            device=device,
            torch_dtype=torch_dtype,
            video_train_shift=video_train_shift,
            video_infer_shift=video_infer_shift,
            video_num_train_timesteps=video_num_train_timesteps,
            action_train_shift=action_train_shift,
            action_infer_shift=action_infer_shift,
            action_num_train_timesteps=action_num_train_timesteps,
            loss_lambda_video=loss_lambda_video,
            loss_lambda_action=loss_lambda_action,
            adaptive_gate_policy=adaptive_gate_policy,
            mot_mode=mot_mode,
            infer_dtype=infer_dtype,
        )
        model.model_paths = {
            "video_dit": components.dit_path,
            "vae": components.vae_path,
            "text_encoder": components.text_encoder_path,
            "tokenizer": components.tokenizer_path,
            "action_dit_backbone": (
                action_dit_pretrained_path
                if action_dit_pretrained_path
                else ("VIDEO_EXPERT_INIT" if init_action_from_video else "RANDOM_INIT")
            ),
        }
        return model

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        if self.text_encoder is not None:
            self.text_encoder.to(*args, **kwargs)
        self.vae.to(*args, **kwargs)
        return self

    @staticmethod
    def _check_resize_height_width(height, width, num_frames):
        if height % 16 != 0:
            height = (height + 15) // 16 * 16
        if width % 16 != 0:
            width = (width + 15) // 16 * 16
        if num_frames % 4 != 1:
            num_frames = (num_frames + 3) // 4 * 4 + 1
        return height, width, num_frames

    @torch.no_grad()
    def encode_prompt(self, prompt: Union[str, Sequence[str]]):
        if self.text_encoder is None or self.tokenizer is None:
            raise ValueError(
                "Prompt encoding requires loaded text encoder/tokenizer. "
                "Set `load_text_encoder=true` or provide precomputed `context/context_mask`."
            )
        ids, mask = self.tokenizer(prompt, return_mask=True, add_special_tokens=True)
        ids = ids.to(self.device)
        mask = mask.to(self.device, dtype=torch.bool)
        prompt_emb = self.text_encoder(ids, mask)
        seq_lens = mask.gt(0).sum(dim=1).long()
        for i, v in enumerate(seq_lens):
            prompt_emb[i, v:] = 0
        mask = torch.ones_like(mask)
        return prompt_emb.to(device=self.device), mask

    def _append_proprio_to_context(
        self,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        proprio: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.proprio_encoder is None or proprio is None:
            return context, context_mask
        if proprio.ndim != 2:
            raise ValueError(f"`proprio` must be 2D [B, D], got shape {tuple(proprio.shape)}")
        if self.proprio_dim is None or proprio.shape[1] != self.proprio_dim:
            raise ValueError(
                f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}"
            )
        proprio_token = self.proprio_encoder(
            proprio.to(device=self.device, dtype=context.dtype).unsqueeze(1)
        ).to(dtype=context.dtype)
        proprio_mask = torch.ones((context_mask.shape[0], 1), dtype=torch.bool, device=context_mask.device)
        return (
            torch.cat([context, proprio_token], dim=1),
            torch.cat([context_mask, proprio_mask], dim=1),
        )

    @torch.no_grad()
    def _encode_video_latents(self, video_tensor, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        z = self.vae.encode(
            video_tensor,
            device=self.device,
            tiled=tiled,
            tile_size=tile_size,
            tile_stride=tile_stride,
        )
        return z

    @torch.no_grad()
    def _encode_input_image_latents_tensor(self, input_image: torch.Tensor, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] < 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [B,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        images = [sample.unsqueeze(1) for sample in input_image.to(device=self.device)]
        z = self.vae.encode(images, device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        if isinstance(z, list):
            z = torch.stack(z, dim=0)
        return z

    def _decode_latents(self, latents, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)) -> list[Image.Image]:
        video_tensor = self.vae.decode(latents, device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        video_tensor = video_tensor.squeeze(0).detach().float().clamp(-1, 1)
        video_tensor = ((video_tensor + 1.0) * 127.5).to(torch.uint8).cpu()
        frames = []
        for t in range(video_tensor.shape[1]):
            frame = video_tensor[:, t].permute(1, 2, 0).numpy()
            frames.append(Image.fromarray(frame))
        return frames

    def build_inputs(self, sample, tiled: bool = False):
        video = sample.get("video")
        video_latents = sample.get("video_latents")
        if (video is None) == (video_latents is None):
            raise ValueError("Exactly one of `sample['video']` or `sample['video_latents']` must be provided.")

        if "context" not in sample or "context_mask" not in sample:
            raise ValueError(
                "FastWAM training requires `sample['context']` and `sample['context_mask']`."
            )
        context = sample["context"]
        context_mask = sample["context_mask"]
        proprio = sample.get("proprio", None)
        if video_latents is not None:
            if video_latents.ndim != 5:
                raise ValueError(
                    "`sample['video_latents']` must be 5D [B, C, F, H, W], "
                    f"got shape {tuple(video_latents.shape)}"
                )
            batch_size, latent_channels, latent_frames, latent_h, latent_w = video_latents.shape
            expected_channels = int(self.vae_config.vae_latent_dim)
            if latent_channels != expected_channels:
                raise ValueError(
                    f"`sample['video_latents']` channel dimension must be {expected_channels}, "
                    f"got {latent_channels}"
                )
            temporal_factor = int(self.vae_config.vae_stride[0])
            spatial_factor = int(self.vae_config.vae_downsample_rate)
            num_frames = (int(latent_frames) - 1) * temporal_factor + 1
            height = int(latent_h) * spatial_factor
            width = int(latent_w) * spatial_factor
        else:
            if video.ndim != 5:
                raise ValueError(f"`sample['video']` must be 5D [B, 3, T, H, W], got shape {tuple(video.shape)}")
            if video.shape[1] != 3:
                raise ValueError(f"`sample['video']` channel dimension must be 3, got shape {tuple(video.shape)}")

            batch_size, _, num_frames, height, width = video.shape
            if height % 16 != 0 or width % 16 != 0:
                raise ValueError(
                    f"Video spatial dims must be multiples of 16, got H={height}, W={width}"
                )
            if num_frames % 4 != 1:
                raise ValueError(f"Video T must satisfy T % 4 == 1, got T={num_frames}")
            if num_frames <= 1:
                raise ValueError(f"Video T must be > 1 for action-conditioned training, got T={num_frames}")

        if "action" not in sample:
            raise ValueError("`sample['action']` is required for FastWAM training.")

        action = sample["action"]
        if action.ndim != 3:
            raise ValueError(f"`sample['action']` must be 3D [B, T, a_dim], got shape {tuple(action.shape)}")
        action_horizon = int(action.shape[1])
        if action_horizon % (num_frames - 1) != 0:
            raise ValueError(
                f"`sample['action']` temporal dimension must be divisible by video transitions ({num_frames - 1}), got {action_horizon}"
            )

        action_is_pad = sample.get("action_is_pad", None)
        if action_is_pad is not None:
            if action_is_pad.ndim != 2:
                raise ValueError(
                    f"`sample['action_is_pad']` must be 2D [B, T], got shape {tuple(action_is_pad.shape)}"
                )
            if action_is_pad.shape[0] != batch_size or action_is_pad.shape[1] != action_horizon:
                raise ValueError(
                    "`sample['action_is_pad']` shape mismatch: "
                    f"got {tuple(action_is_pad.shape)} vs expected ({batch_size}, {action_horizon})"
                )

        image_is_pad = sample.get("image_is_pad", None)
        if image_is_pad is not None:
            if image_is_pad.ndim != 2:
                raise ValueError(
                    f"`sample['image_is_pad']` must be 2D [B, T], got shape {tuple(image_is_pad.shape)}"
                )
            if image_is_pad.shape[0] != batch_size or image_is_pad.shape[1] != num_frames:
                raise ValueError(
                    "`sample['image_is_pad']` shape mismatch: "
                    f"got {tuple(image_is_pad.shape)} vs expected ({batch_size}, {num_frames})"
                )

        if video_latents is not None:
            input_latents = video_latents.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        else:
            input_video = video.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            input_latents = self._encode_video_latents(input_video, tiled=tiled)

        first_frame_latents = None
        fuse_flag = False
        if getattr(self.video_expert, "fuse_vae_embedding_in_latents", False):
            first_frame_latents = input_latents[:, :, 0:1].clone()
            fuse_flag = True

        if context.ndim != 3 or context_mask.ndim != 2:
            raise ValueError(
                f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
            )
        context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if self.proprio_encoder is not None:
            if proprio is None:
                raise ValueError("`sample['proprio']` is required when `proprio_dim` is enabled.")
            if proprio.ndim != 3:
                raise ValueError(f"`sample['proprio']` must be 3D [B, T, d], got shape {tuple(proprio.shape)}")
            if proprio.shape[2] != self.proprio_dim:
                raise ValueError(
                    f"`sample['proprio']` last dim must be {self.proprio_dim}, got {proprio.shape[2]}"
                )
            proprio = proprio[:, 0, :]
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio.to(device=self.device, dtype=self.torch_dtype),
            )
        action = action.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)

        if action_is_pad is not None:
            action_is_pad = action_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if image_is_pad is not None:
            image_is_pad = image_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)

        return {
            "context": context,
            "context_mask": context_mask,
            "input_latents": input_latents,
            "first_frame_latents": first_frame_latents,
            "fuse_vae_embedding_in_latents": fuse_flag,
            "proprio": proprio,
            "action": action,
            "action_is_pad": action_is_pad,
            "image_is_pad": image_is_pad,
        }

    @torch.no_grad()
    def _build_mot_attention_mask(
        self,
        video_seq_len: int,
        action_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
        visual_gate: float | torch.Tensor | None = None,
    ) -> torch.Tensor:
        visual_gate = (
            visual_gate
            if torch.is_tensor(visual_gate)
            else normalize_visual_gate(visual_gate)
        )
        if visual_gate is not None and self.mot_mode != "joint":
            raise ValueError("`visual_gate` is only supported when `model.mot_mode='joint'`.")
        total_seq_len = video_seq_len + action_seq_len
        mask = torch.zeros((total_seq_len, total_seq_len), dtype=torch.bool, device=device)

        if self.video_expert.video_attention_mask_mode == "bidirectional":
            video_to_video_mask = torch.ones((video_seq_len, video_seq_len), dtype=torch.bool, device=device)
        elif self.video_expert.video_attention_mask_mode == "per_frame_causal":
            if video_seq_len % video_tokens_per_frame != 0:
                raise ValueError(
                    "`video_seq_len` must be divisible by `video_tokens_per_frame` in `per_frame_causal` mode, "
                    f"got {video_seq_len} and {video_tokens_per_frame}"
                )
            num_video_frames = video_seq_len // video_tokens_per_frame
            frame_causal = torch.tril(
                torch.ones((num_video_frames, num_video_frames), dtype=torch.bool, device=device)
            )
            video_to_video_mask = (
                frame_causal
                .repeat_interleave(video_tokens_per_frame, dim=0)
                .repeat_interleave(video_tokens_per_frame, dim=1)
            )
        elif self.video_expert.video_attention_mask_mode == "first_frame_causal":
            video_to_video_mask = torch.ones((video_seq_len, video_seq_len), dtype=torch.bool, device=device)
            first_frame_tokens = min(video_tokens_per_frame, video_seq_len)
            video_to_video_mask[:first_frame_tokens, first_frame_tokens:] = False
        else:
            raise ValueError(f"Unsupported video attention mask mode: {self.video_expert.video_attention_mask_mode}")

        mask[:video_seq_len, :video_seq_len] = video_to_video_mask

        mask[video_seq_len:, video_seq_len:] = True

        if self.mot_mode == "joint":
            mask[video_seq_len:, :video_seq_len] = True
        elif self.mot_mode == "action":
            history_video_tokens = min(video_tokens_per_frame, video_seq_len)
            mask[video_seq_len:, :history_video_tokens] = True

        return mask

    def _predict_adaptive_gate(
        self,
        *,
        video_latents: torch.Tensor,
        timestep_video: torch.Tensor,
        timestep_action: torch.Tensor,
        episode_offset: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.adaptive_gate_policy is None:
            raise RuntimeError(
                "Adaptive gate inference requires `model.adaptive_gate_policy.enabled=true`."
            )

        scoped = (
            {"episode_offset": episode_offset}
            if isinstance(self.adaptive_gate_policy, GRPOAdaptiveGatePolicy)
            else {}
        )
        with torch.autocast(device_type=self.device.type, enabled=False):
            gate_logit = self.adaptive_gate_policy(
                video_latents=video_latents.float(),
                video_timestep=timestep_video.float(),
                action_timestep=timestep_action.float(),
                **scoped,
            )
            if isinstance(self.adaptive_gate_policy, GRPOAdaptiveGatePolicy):
                visual_gate, visual_gate_log_bias = self.adaptive_gate_policy.compose(
                    gate_logit, episode_offset
                )
            else:
                visual_gate = torch.sigmoid(gate_logit)
                visual_gate_log_bias = F.logsigmoid(gate_logit)
        return gate_logit, visual_gate, visual_gate_log_bias

    def _sample_adaptive_gate(
        self,
        *,
        video_latents: torch.Tensor,
        timestep_video: torch.Tensor,
        generator: torch.Generator | None = None,
        noise: torch.Tensor | None = None,
        episode_offset: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if not isinstance(self.adaptive_gate_policy, GRPOAdaptiveGatePolicy):
            raise TypeError(
                "Stochastic adaptive-gate inference requires "
                "`adaptive_gate_policy.policy_type=grpo`."
            )

        with torch.autocast(device_type=self.device.type, enabled=False):
            return self.adaptive_gate_policy.sample(
                video_latents=video_latents.float(),
                video_timestep=timestep_video.float(),
                generator=generator,
                noise=noise,
                episode_offset=episode_offset,
            )

    def _run_joint_mot(
        self,
        *,
        video_pre: dict[str, Any],
        action_pre: dict[str, Any],
        visual_gate: float | torch.Tensor | None = None,
        visual_gate_log_bias: torch.Tensor | None = None,
        action_layer_hook: Callable | None = None,
    ) -> dict[str, torch.Tensor]:
        video_tokens = video_pre["tokens"]
        action_tokens = action_pre["tokens"]
        video_tokens_per_frame = int(video_pre["meta"]["tokens_per_frame"])

        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_tokens.shape[1],
            action_seq_len=action_tokens.shape[1],
            video_tokens_per_frame=video_tokens_per_frame,
            device=video_tokens.device,
            visual_gate=visual_gate,
        )

        return self.mot(
            embeds_all={
                "video": video_tokens,
                "action": action_tokens,
            },
            attention_mask=attention_mask,
            freqs_all={
                "video": video_pre["freqs"],
                "action": action_pre["freqs"],
            },
            context_all={
                "video": {
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                "action": {
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
            },
            t_mod_all={
                "video": video_pre["t_mod"],
                "action": action_pre["t_mod"],
            },
            video_tokens_per_frame=video_tokens_per_frame,
            mot_mode=self.mot_mode,
            visual_gate=visual_gate,
            visual_gate_log_bias=visual_gate_log_bias,
            action_layer_hook=action_layer_hook,
        )

    def _compute_video_loss_per_sample(
        self,
        pred_video: torch.Tensor,
        target_video: torch.Tensor,
        image_is_pad: Optional[torch.Tensor],
        include_initial_video_step: bool,
    ) -> torch.Tensor:
        video_loss_token = F.mse_loss(pred_video.float(), target_video.float(), reduction="none").mean(dim=(1, 3, 4))
        if image_is_pad is None:
            return video_loss_token.mean(dim=1)

        temporal_factor = int(self.vae_config.vae_stride[0])
        if temporal_factor <= 0:
            raise ValueError(f"`vae.temporal_downsample_factor` must be positive, got {temporal_factor}.")
        if image_is_pad.shape[1] < 1:
            raise ValueError("`image_is_pad` must contain at least one frame.")
        if (image_is_pad.shape[1] - 1) % temporal_factor != 0:
            raise ValueError(
                "Cannot align `image_is_pad` with video latent steps: "
                f"num_frames={image_is_pad.shape[1]}, temporal_downsample_factor={temporal_factor}."
            )

        tail_is_pad = image_is_pad[:, 1:]
        latent_tail_is_pad = tail_is_pad.view(image_is_pad.shape[0], -1, temporal_factor).all(dim=2)
        if include_initial_video_step:
            video_is_pad = torch.cat([image_is_pad[:, :1], latent_tail_is_pad], dim=1)
        else:
            video_is_pad = latent_tail_is_pad

        if video_is_pad.shape[1] != video_loss_token.shape[1]:
            raise ValueError(
                "Video-loss mask shape mismatch: "
                f"mask steps={video_is_pad.shape[1]}, loss steps={video_loss_token.shape[1]}."
            )

        valid = (~video_is_pad).to(device=video_loss_token.device, dtype=video_loss_token.dtype)
        valid_sum = valid.sum(dim=1).clamp(min=1.0)
        return (video_loss_token * valid).sum(dim=1) / valid_sum

    def forward(
        self,
        sample,
        tiled: bool = False,
        visual_gate: float | torch.Tensor | None = None,
        use_adaptive_gate_policy: bool = False,
    ):
        visual_gate = (
            visual_gate
            if torch.is_tensor(visual_gate)
            else normalize_visual_gate(visual_gate)
        )
        if visual_gate is not None and self.mot_mode != "joint":
            raise ValueError("`visual_gate` is only supported when `model.mot_mode='joint'`.")
        if use_adaptive_gate_policy and visual_gate is not None:
            raise ValueError("Fixed and adaptive visual gates are mutually exclusive.")
        if use_adaptive_gate_policy and self.mot_mode != "joint":
            raise ValueError("Adaptive visual gate requires `model.mot_mode='joint'`.")

        inputs = self.build_inputs(sample)

        input_latents = inputs["input_latents"]
        context = inputs["context"]
        context_mask = inputs["context_mask"]
        action = inputs["action"]
        action_is_pad = inputs["action_is_pad"]
        image_is_pad = inputs["image_is_pad"]
        proprio = inputs["proprio"]

        batch_size = input_latents.shape[0]
        if torch.is_tensor(visual_gate):
            if visual_gate.ndim != 1 or visual_gate.shape[0] != batch_size:
                raise ValueError(
                    "`visual_gate` must have shape "
                    f"({batch_size},), got {tuple(visual_gate.shape)}."
                )

        noise_video = torch.randn_like(input_latents)
        timestep_video = self.train_video_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=input_latents.dtype,
        )
        latents = self.train_video_scheduler.add_noise(
            input_latents, noise_video, timestep_video,
        )
        target_video = self.train_video_scheduler.training_target(
            input_latents, noise_video, timestep_video,
        )

        if inputs["first_frame_latents"] is not None:
            latents[:, :, 0:1] = inputs["first_frame_latents"]

        noise_action = torch.randn_like(action)
        timestep_action = self.train_action_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=action.dtype,
        )
        noisy_action = self.train_action_scheduler.add_noise(
            action, noise_action, timestep_action,
        )
        target_action = self.train_action_scheduler.training_target(
            action, noise_action, timestep_action,
        )

        gate_logit = adaptive_visual_gate = visual_gate_log_bias = None
        if use_adaptive_gate_policy:
            gate_logit, adaptive_visual_gate, visual_gate_log_bias = self._predict_adaptive_gate(
                video_latents=latents,
                timestep_video=timestep_video,
                timestep_action=timestep_action,
            )

        video_pre = self.video_expert.pre_dit(
            x=latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=action,
            fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=noisy_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )

        tokens_out = self._run_joint_mot(
            video_pre=video_pre,
            action_pre=action_pre,
            visual_gate=visual_gate,
            visual_gate_log_bias=visual_gate_log_bias,
        )

        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)

        include_initial_video_step = inputs["first_frame_latents"] is None
        if inputs["first_frame_latents"] is not None:
            pred_video = pred_video[:, :, 1:]
            target_video = target_video[:, :, 1:]

        loss_video_per_sample = self._compute_video_loss_per_sample(
            pred_video=pred_video,
            target_video=target_video,
            image_is_pad=image_is_pad,
            include_initial_video_step=include_initial_video_step,
        )
        video_weight = self.train_video_scheduler.training_weight(timestep_video).to(
            loss_video_per_sample.device, dtype=loss_video_per_sample.dtype
        )
        loss_video = (loss_video_per_sample * video_weight).mean()

        action_loss_token = F.mse_loss(pred_action.float(), target_action.float(), reduction="none").mean(dim=2)
        if action_is_pad is not None:
            valid = (~action_is_pad).to(device=action_loss_token.device, dtype=action_loss_token.dtype)
            valid_sum = valid.sum(dim=1).clamp(min=1.0)
            action_loss_per_sample = (action_loss_token * valid).sum(dim=1) / valid_sum
        else:
            action_loss_per_sample = action_loss_token.mean(dim=1)

        action_weight = self.train_action_scheduler.training_weight(timestep_action).to(
            action_loss_per_sample.device, dtype=action_loss_per_sample.dtype
        )
        weighted_action_loss_per_sample = action_loss_per_sample * action_weight
        loss_action = weighted_action_loss_per_sample.mean()

        loss_total = self.loss_lambda_video * loss_video + self.loss_lambda_action * loss_action
        loss_dict = {
            "loss_video": self.loss_lambda_video * float(loss_video.detach().item()),
            "loss_action": self.loss_lambda_action * float(loss_action.detach().item()),
        }
        if torch.is_tensor(visual_gate):
            loss_dict["_loss_action_per_sample"] = (
                self.loss_lambda_action * weighted_action_loss_per_sample.detach()
            )
        if adaptive_visual_gate is not None:
            loss_dict.update(
                {
                    "_adaptive_gate_values": adaptive_visual_gate.detach().float(),
                    "_adaptive_gate_logits": gate_logit.detach().float(),
                    "_adaptive_loss_action_per_sample": (
                        self.loss_lambda_action * weighted_action_loss_per_sample.detach()
                    ),
                }
            )

        return loss_total, loss_dict

    @torch.no_grad()
    def _predict_joint_noise(
        self,
        latents_video: torch.Tensor,
        latents_action: torch.Tensor,
        timestep_video: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
        gt_action: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
        visual_gate: float | None = None,
        visual_gate_log_bias: torch.Tensor | None = None,
        action_layer_hook: Callable | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        video_pre = self.video_expert.pre_dit(
            x=latents_video,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=gt_action,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )

        tokens_out = self._run_joint_mot(
            video_pre=video_pre,
            action_pre=action_pre,
            visual_gate=visual_gate,
            visual_gate_log_bias=visual_gate_log_bias,
            action_layer_hook=action_layer_hook,
        )

        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)

        return pred_video, pred_action

    @staticmethod
    def _batch_seeds(
        seed: int | Sequence[int] | None,
        batch_size: int,
        *,
        name: str,
    ) -> list[int] | None:
        if seed is None:
            return None
        if isinstance(seed, int):
            return [int(seed)] * batch_size
        seeds = [int(value) for value in seed]
        if len(seeds) != batch_size:
            raise ValueError(f"`{name}` has {len(seeds)} seeds for batch size {batch_size}.")
        return seeds

    @staticmethod
    def _randn_batch_from_seeds(
        shape: tuple[int, ...],
        *,
        seeds: list[int] | None,
        device: str | torch.device,
    ) -> torch.Tensor:
        if seeds is None:
            return torch.randn(shape, device=device, dtype=torch.float32)
        sample_shape = shape[1:]
        return torch.stack(
            [
                torch.randn(
                    sample_shape,
                    generator=torch.Generator(device=device).manual_seed(seed),
                    device=device,
                    dtype=torch.float32,
                )
                for seed in seeds
            ],
            dim=0,
        )

    @torch.no_grad()
    def infer_joint(
        self,
        prompt: Optional[Union[str, Sequence[str]]],
        input_image: Optional[torch.Tensor],
        num_video_frames: int,
        action_horizon: int = 32,
        action: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        negative_context: Optional[torch.Tensor] = None,
        negative_context_mask: Optional[torch.Tensor] = None,
        text_cfg_scale: float = 6.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: int | Sequence[int] | None = None,
        rand_device: str = "cpu",
        first_frame_latents: Optional[torch.Tensor] = None,
        tiled: bool = False,
        return_video: bool = True,
        visual_gate: float | None = None,
        use_adaptive_gate_policy: bool = False,
        sample_adaptive_gate: bool = False,
        adaptive_gate_seed: int | Sequence[int] | None = None,
        collect_adaptive_gate_trace: bool = False,
        chunk_gate_logits: torch.Tensor | None = None,
        episode_gate_offset: torch.Tensor | None = None,
        show_progress: bool = True,
    ) -> dict[str, Any]:
        visual_gate = normalize_visual_gate(visual_gate)

        if chunk_gate_logits is not None:
            if self.mot_mode != "joint":
                raise ValueError("Chunk gates require joint MoT mode.")
            if (
                visual_gate is not None
                or use_adaptive_gate_policy
                or sample_adaptive_gate
                or collect_adaptive_gate_trace
            ):
                raise ValueError("Chunk gates are exclusive with fixed and internally sampled gates.")
            if chunk_gate_logits.ndim != 1 or not torch.isfinite(chunk_gate_logits).all():
                raise ValueError("chunk_gate_logits must be a finite [B] tensor.")

        if visual_gate is not None and self.mot_mode != "joint":
            raise ValueError("`visual_gate` is only supported when `model.mot_mode='joint'`.")
        if use_adaptive_gate_policy and visual_gate is not None:
            raise ValueError("Fixed and adaptive visual gates are mutually exclusive.")
        if use_adaptive_gate_policy and self.mot_mode != "joint":
            raise ValueError("Adaptive visual gate requires `model.mot_mode='joint'`.")
        if use_adaptive_gate_policy and self.adaptive_gate_policy is None:
            raise RuntimeError(
                "Adaptive gate inference requires `model.adaptive_gate_policy.enabled=true`."
            )
        if sample_adaptive_gate and not use_adaptive_gate_policy:
            raise ValueError("`sample_adaptive_gate=true` requires `use_adaptive_gate_policy=true`.")
        if sample_adaptive_gate and adaptive_gate_seed is None:
            raise ValueError("Stochastic adaptive-gate inference requires `adaptive_gate_seed`.")
        if episode_gate_offset is not None:
            if not use_adaptive_gate_policy or chunk_gate_logits is not None:
                raise ValueError(
                    "`episode_gate_offset` requires the state-conditioned adaptive gate."
                )
            if episode_gate_offset.ndim != 1 or not torch.isfinite(episode_gate_offset).all():
                raise ValueError("`episode_gate_offset` must be a finite [B] tensor.")
        if collect_adaptive_gate_trace and not sample_adaptive_gate:
            raise ValueError("Gate traces are collected only during stochastic adaptive-gate inference.")

        negative_prompt = negative_prompt or DEFAULT_NEGATIVE_PROMPT

        infer_dtype = self.torch_dtype

        module_modes = [
            (self, self.training),
            (self.video_expert, self.video_expert.training),
            (self.action_expert, self.action_expert.training),
            (self.mot, self.mot.training),
        ]
        if self.text_encoder is not None:
            module_modes.append((self.text_encoder, self.text_encoder.training))
        if self.proprio_encoder is not None:
            module_modes.append((self.proprio_encoder, self.proprio_encoder.training))
        if self.adaptive_gate_policy is not None:
            module_modes.append((self.adaptive_gate_policy, self.adaptive_gate_policy.training))

        try:
            self.eval()

            temporal_factor = int(self.vae_config.vae_stride[0])
            spatial_factor = int(self.vae_config.vae_downsample_rate)
            has_input_image = input_image is not None
            has_first_frame_latents = first_frame_latents is not None
            if has_input_image == has_first_frame_latents:
                raise ValueError("Exactly one of `input_image` or `first_frame_latents` must be provided.")
            if input_image is not None and not isinstance(input_image, torch.Tensor):
                raise TypeError(f"`input_image` must be a torch.Tensor or None, got {type(input_image)!r}.")
            if first_frame_latents is not None and not isinstance(first_frame_latents, torch.Tensor):
                raise TypeError(
                    f"`first_frame_latents` must be a torch.Tensor or None, got {type(first_frame_latents)!r}."
                )

            if input_image is not None:
                if input_image.ndim == 3:
                    input_image = input_image.unsqueeze(0)
                if input_image.ndim != 4 or input_image.shape[0] < 1 or input_image.shape[1] != 3:
                    raise ValueError(
                        f"`input_image` must have shape [B,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
                    )
                batch_size = int(input_image.shape[0])
                _, _, height, width = input_image.shape
                latent_h = height // spatial_factor
                latent_w = width // spatial_factor
            else:
                if first_frame_latents.ndim == 4:
                    first_frame_latents = first_frame_latents.unsqueeze(0)
                if first_frame_latents.ndim != 5:
                    raise ValueError(
                        "`first_frame_latents` must have shape [B,C,1,H,W] or [C,1,H,W], "
                        f"got {tuple(first_frame_latents.shape)}"
                    )
                batch_size = int(first_frame_latents.shape[0])
                if batch_size < 1:
                    raise ValueError("`first_frame_latents` batch must be non-empty.")
                expected_channels = int(self.vae_config.vae_latent_dim)
                if first_frame_latents.shape[1] != expected_channels:
                    raise ValueError(
                        "`first_frame_latents` channel dimension mismatch: "
                        f"expected {expected_channels}, got {first_frame_latents.shape[1]}."
                    )
                if first_frame_latents.shape[2] != 1:
                    raise ValueError(
                        f"`first_frame_latents` must contain exactly one latent frame, got {first_frame_latents.shape[2]}."
                    )
                latent_h = int(first_frame_latents.shape[3])
                latent_w = int(first_frame_latents.shape[4])
                if latent_h <= 0 or latent_w <= 0:
                    raise ValueError(
                        f"`first_frame_latents` spatial dimensions must be positive, got {(latent_h, latent_w)}."
                    )
                height = latent_h * spatial_factor
                width = latent_w * spatial_factor

            checked_h, checked_w, checked_t = self._check_resize_height_width(height, width, num_video_frames)
            if (checked_h, checked_w) != (height, width):
                raise ValueError(
                    f"Inference video size must be resized before infer, expected multiples of 16 but got HxW=({height},{width})"
                )
            if checked_t != num_video_frames:
                raise ValueError(f"`num_video_frames` must satisfy T % 4 == 1, got {num_video_frames}")

            if not bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False)):
                raise ValueError("`infer_joint` requires `video_expert.fuse_vae_embedding_in_latents=True`.")

            if self.proprio_encoder is not None and proprio is None:
                raise ValueError("`proprio` is required for `infer_joint` because this model has a proprio encoder.")

            if proprio is not None:
                if self.proprio_dim is None:
                    raise ValueError("`proprio` was provided but `proprio_dim=None` so `proprio_encoder` is disabled.")
                if proprio.ndim == 1:
                    proprio = proprio.unsqueeze(0)
                elif proprio.ndim == 2:
                    pass
                else:
                    raise ValueError(f"`proprio` must be [D] or [B,D], got shape {tuple(proprio.shape)}")

                if proprio.shape != (batch_size, self.proprio_dim):
                    raise ValueError(f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}")

                proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

            latent_t = (num_video_frames - 1) // temporal_factor + 1
            logger.info(f"Inference with size {num_video_frames}x{height}x{width} and latent size {latent_t}x{latent_h}x{latent_w}")

            if return_video and batch_size != 1:
                raise ValueError("Batched `infer_joint` supports `return_video=False` only.")

            if context is None or context_mask is None:
                if prompt is None:
                    raise ValueError("Either `prompt` or both `context/context_mask` must be provided.")
                prompt_batch: str | Sequence[str] = prompt
                if isinstance(prompt, str) and batch_size > 1:
                    prompt_batch = [prompt] * batch_size
                context, context_mask = self.encode_prompt(prompt_batch)
            else:
                if context.ndim == 2:
                    context = context.unsqueeze(0)
                if context_mask.ndim == 1:
                    context_mask = context_mask.unsqueeze(0)
                if context.ndim != 3 or context_mask.ndim != 2:
                    raise ValueError(
                        f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                    )
            if context.shape[0] != batch_size or context_mask.shape[0] != batch_size:
                raise ValueError(
                    "Conditional text batch must match observations: "
                    f"context={context.shape[0]}, mask={context_mask.shape[0]}, B={batch_size}."
                )

            if negative_context is None or negative_context_mask is None:
                if self.text_encoder is None or self.tokenizer is None:
                    raise ValueError(
                        "`infer_joint` uses CFG and requires either a loaded text encoder/tokenizer "
                        "or precomputed `negative_context/negative_context_mask`."
                    )
                negative_prompt_batch: str | Sequence[str] = negative_prompt
                if isinstance(negative_prompt, str) and batch_size > 1:
                    negative_prompt_batch = [negative_prompt] * batch_size
                negative_context, negative_context_mask = self.encode_prompt(
                    negative_prompt_batch
                )
            else:
                if negative_context.ndim == 2:
                    negative_context = negative_context.unsqueeze(0)
                if negative_context_mask.ndim == 1:
                    negative_context_mask = negative_context_mask.unsqueeze(0)
                if negative_context.ndim != 3 or negative_context_mask.ndim != 2:
                    raise ValueError(
                        "`negative_context/negative_context_mask` must be [B,L,D]/[B,L], "
                        f"got {tuple(negative_context.shape)} and {tuple(negative_context_mask.shape)}."
                    )
            if (
                negative_context.shape[0] != batch_size
                or negative_context_mask.shape[0] != batch_size
            ):
                raise ValueError(
                    "Negative text batch must match observations: "
                    f"context={negative_context.shape[0]}, mask={negative_context_mask.shape[0]}, "
                    f"B={batch_size}."
                )

            context = context.to(device=self.device, dtype=infer_dtype, non_blocking=True)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
            negative_context = negative_context.to(device=self.device, dtype=infer_dtype, non_blocking=True)
            negative_context_mask = negative_context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)

            diffusion_seeds = self._batch_seeds(
                seed, batch_size, name="seed"
            )
            latents_video = self._randn_batch_from_seeds(
                (batch_size, self.vae.model.z_dim, latent_t, latent_h, latent_w),
                seeds=diffusion_seeds,
                device=rand_device,
            ).to(device=self.device, dtype=infer_dtype)
            latents_action = self._randn_batch_from_seeds(
                (batch_size, action_horizon, self.action_expert.action_dim),
                seeds=diffusion_seeds,
                device=rand_device,
            ).to(device=self.device, dtype=infer_dtype)

            if input_image is not None:
                input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
                first_frame_latents = self._encode_input_image_latents_tensor(input_image=input_image, tiled=tiled)
            else:
                first_frame_latents = first_frame_latents.to(
                    device=self.device,
                    dtype=infer_dtype,
                    non_blocking=True,
                )

            expected_first_frame_shape = tuple(latents_video[:, :, 0:1].shape)
            if tuple(first_frame_latents.shape) != expected_first_frame_shape:
                raise ValueError(
                    "`first_frame_latents` shape mismatch after preparation: "
                    f"got {tuple(first_frame_latents.shape)}, expected {expected_first_frame_shape}."
                )

            latents_video[:, :, 0:1] = first_frame_latents.clone()
            fuse_flag = bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False))

            if proprio is not None:
                context, context_mask = self._append_proprio_to_context(
                    context=context,
                    context_mask=context_mask,
                    proprio=proprio,
                )
                negative_context, negative_context_mask = self._append_proprio_to_context(
                    context=negative_context,
                    context_mask=negative_context_mask,
                    proprio=proprio,
                )

            latents_video = latents_video.to(dtype=infer_dtype)
            latents_action = latents_action.to(dtype=infer_dtype)
            context = context.to(dtype=infer_dtype)
            negative_context = negative_context.to(dtype=infer_dtype)

            if latents_video.ndim != 5:
                raise ValueError(f"`latents_video` must be [B,C,F,H,W], got {tuple(latents_video.shape)}.")

            infer_timesteps_video, infer_deltas_video = self.infer_video_scheduler.build_inference_schedule(
                num_inference_steps=num_inference_steps,
                device=self.device,
                dtype=latents_video.dtype,
                shift_override=sigma_shift,
            )
            infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
                num_inference_steps=num_inference_steps,
                device=self.device,
                dtype=latents_action.dtype,
                shift_override=sigma_shift,
            )

            adaptive_gate_values: list[torch.Tensor] = []
            adaptive_gate_logits: list[torch.Tensor] = []
            adaptive_gate_trace: list[dict[str, torch.Tensor | int]] = []

            gate_generators: list[torch.Generator] | None = None

            gate_interval = (
                int(getattr(self.adaptive_gate_policy, "decision_interval", 1))
                if use_adaptive_gate_policy
                else 1
            )
            held_gate_logit = held_gate_value = held_gate_bias = None

            if chunk_gate_logits is not None:
                if chunk_gate_logits.shape != (batch_size,):
                    raise ValueError("chunk_gate_logits batch size does not match observations.")
                chunk_gate_logits = chunk_gate_logits.to(device=self.device, dtype=torch.float32)
                chunk_gate = torch.sigmoid(chunk_gate_logits)
                chunk_gate_bias = F.logsigmoid(chunk_gate_logits)

            if episode_gate_offset is not None:
                if episode_gate_offset.shape != (batch_size,):
                    raise ValueError(
                        "episode_gate_offset batch size does not match observations."
                    )
                episode_gate_offset = episode_gate_offset.to(
                    device=self.device, dtype=torch.float32
                )

            if sample_adaptive_gate:
                gate_seeds = self._batch_seeds(
                    adaptive_gate_seed,
                    batch_size,
                    name="adaptive_gate_seed",
                )
                assert gate_seeds is not None
                gate_generators = [
                    torch.Generator(device=self.device).manual_seed(value)
                    for value in gate_seeds
                ]

            for step_idx, (t_video, delta_video, t_action, delta_action) in enumerate(
                tqdm(
                    zip(
                        infer_timesteps_video,
                        infer_deltas_video,
                        infer_timesteps_action,
                        infer_deltas_action,
                    ),
                    total=min(len(infer_timesteps_video), len(infer_timesteps_action)),
                    disable=not show_progress,
                ),
                start=1,
            ):
                timestep_video = t_video.expand(batch_size).to(
                    dtype=latents_video.dtype, device=self.device
                )
                timestep_action = t_action.expand(batch_size).to(
                    dtype=latents_action.dtype, device=self.device
                )

                visual_gate_log_bias = None
                if chunk_gate_logits is not None:
                    visual_gate_log_bias = chunk_gate_bias
                    adaptive_gate_logits.append(chunk_gate_logits.detach().cpu())
                    adaptive_gate_values.append(chunk_gate.detach().cpu())
                elif use_adaptive_gate_policy:
                    decide = held_gate_bias is None or (
                        gate_interval > 0 and (step_idx - 1) % gate_interval == 0
                    )
                    if decide and sample_adaptive_gate:
                        assert gate_generators is not None
                        gate_noise = torch.stack(
                            [
                                torch.randn(
                                    (),
                                    generator=generator,
                                    device=self.device,
                                    dtype=torch.float32,
                                )
                                for generator in gate_generators
                            ]
                        )
                        gate_sample = self._sample_adaptive_gate(
                            video_latents=latents_video,
                            timestep_video=timestep_video,
                            noise=gate_noise,
                            episode_offset=episode_gate_offset,
                        )
                        held_gate_logit = gate_sample["mean"]
                        held_gate_value = gate_sample["visual_gate"]
                        held_gate_bias = gate_sample["visual_gate_log_bias"]
                        if collect_adaptive_gate_trace:
                            adaptive_gate_trace.append(
                                {
                                    "video_latents": latents_video.detach().to(
                                        device="cpu", dtype=torch.bfloat16
                                    ),
                                    "video_timestep": timestep_video.detach().float().cpu(),
                                    "pre_squash_action": gate_sample[
                                        "pre_squash_action"
                                    ].detach().float().cpu(),
                                    "old_log_prob": gate_sample["log_prob"].detach().float().cpu(),
                                    "gate": held_gate_value.detach().float().cpu(),
                                    "denoise_step": step_idx - 1,
                                }
                            )
                    elif decide:
                        (
                            held_gate_logit,
                            held_gate_value,
                            held_gate_bias,
                        ) = self._predict_adaptive_gate(
                            video_latents=latents_video,
                            timestep_video=timestep_video,
                            timestep_action=timestep_action,
                            episode_offset=episode_gate_offset,
                        )
                    visual_gate_log_bias = held_gate_bias
                    adaptive_gate_logits.append(held_gate_logit.detach().float().cpu())
                    adaptive_gate_values.append(held_gate_value.detach().float().cpu())

                noise_pred_video, noise_pred_action = self._predict_joint_noise(
                    latents_video=latents_video,
                    latents_action=latents_action,
                    timestep_video=timestep_video,
                    timestep_action=timestep_action,
                    context=context,
                    context_mask=context_mask,
                    fuse_vae_embedding_in_latents=fuse_flag,
                    gt_action=None,
                    visual_gate=visual_gate,
                    visual_gate_log_bias=visual_gate_log_bias,
                )
                if isinstance(noise_pred_video, Transformer2DModelOutput):
                    noise_pred_video = noise_pred_video[0]
                if isinstance(noise_pred_action, Transformer2DModelOutput):
                    noise_pred_action = noise_pred_action[0]
                noise_pred_video = noise_pred_video.to(dtype=infer_dtype)
                noise_pred_action = noise_pred_action.to(dtype=infer_dtype)

                latents_video_dtype = latents_video.dtype
                latents_video = self.infer_video_scheduler.step(
                    model_output=noise_pred_video,
                    delta=delta_video,
                    sample=latents_video,
                )
                latents_video[:, :, 0:1] = first_frame_latents.clone()

                latents_action_dtype = latents_action.dtype
                latents_action = self.infer_action_scheduler.step(
                    model_output=noise_pred_action,
                    delta=delta_action,
                    sample=latents_action,
                )

            frames = None
            if return_video:
                frames = self._decode_latents(latents_video, tiled=tiled)

            actions = [latent.detach().to(device="cpu", dtype=torch.float32) for latent in latents_action]
            output = {
                "action": actions,
                "latents_video": latents_video.detach(),
                "latents_action": latents_action.detach(),
            }
            if return_video:
                output["video"] = frames
            if adaptive_gate_values:
                output["adaptive_gate_trajectory"] = torch.stack(
                    adaptive_gate_values,
                    dim=0,
                )
                output["adaptive_gate_logit_trajectory"] = torch.stack(
                    adaptive_gate_logits,
                    dim=0,
                )
            if adaptive_gate_trace:
                output["adaptive_gate_trace"] = adaptive_gate_trace
            return output
        finally:
            for module, training in module_modes:
                module.train(training)

    @torch.no_grad()
    def infer(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        num_frames: int,
        action: Optional[torch.Tensor] = None,
        action_horizon: Optional[int] = None,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 5.0,
        action_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
    ):
        return self.infer_joint(
            prompt=prompt,
            input_image=input_image,
            num_video_frames=num_frames,
            action_horizon=action_horizon,
            action=action,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            negative_prompt=negative_prompt,
            text_cfg_scale=text_cfg_scale,
            num_inference_steps=num_inference_steps,
            sigma_shift=sigma_shift,
            seed=seed,
            rand_device=rand_device,
            tiled=tiled,
        )

    def save_checkpoint(self, path, step=None):
        path = Path(path)
        if path.suffix:
            raise ValueError(f"WAM checkpoints must be saved to a directory, got file-like path: {path}")

        tensors = {}
        for key, value in self.mot.state_dict().items():
            tensors[f"mot.{key}"] = value.detach().cpu().contiguous()
        if self.proprio_encoder is not None:
            for key, value in self.proprio_encoder.state_dict().items():
                tensors[f"proprio_encoder.{key}"] = value.detach().cpu().contiguous()
        if self.adaptive_gate_policy is not None:
            for key, value in self.adaptive_gate_policy.state_dict().items():
                tensors[f"adaptive_gate_policy.{key}"] = value.detach().cpu().contiguous()

        path.mkdir(parents=True, exist_ok=True)
        checkpoint_path = path / "model.safetensors"
        tmp_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
        tmp_path.unlink(missing_ok=True)
        total_nbytes = sum(value.numel() * value.element_size() for value in tensors.values())
        logger.info(
            f"[WAM] Saving checkpoint to {path}: "
            f"{len(tensors)} tensors, {total_nbytes / (1024 ** 3):.2f} GiB."
        )
        tmp_path.write_bytes(save_safetensors_bytes(tensors))
        tmp_path.replace(checkpoint_path)
        logger.info(f"[WAM] Saved checkpoint to {checkpoint_path} successfully.")

    def save_adaptive_gate_policy(self, path: str | Path) -> Path:
        if self.adaptive_gate_policy is None:
            raise RuntimeError("Cannot save adaptive gate policy: the model has no policy.")
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        checkpoint_path = path / "policy.safetensors"
        tensors = {
            key: value.detach().cpu().contiguous()
            for key, value in self.adaptive_gate_policy.state_dict().items()
        }
        checkpoint_path.write_bytes(save_safetensors_bytes(tensors))
        return checkpoint_path

    def _adopt_gate_decision_interval(self, checkpoint_path: Path) -> None:
        if not hasattr(self.adaptive_gate_policy, "decision_interval"):
            return

        state_path = checkpoint_path.parent / "trainer_state.json"
        if not state_path.is_file():
            logger.warning(
                "Adaptive gate checkpoint has no trainer_state.json next to "
                f"{checkpoint_path.name}; the gate cadence cannot be verified and "
                f"the configured decision_interval="
                f"{self.adaptive_gate_policy.decision_interval} is used as-is."
            )
            return

        saved = json.loads(state_path.read_text(encoding="utf-8")).get("decision_interval")
        if saved is None:
            return
        configured = int(self.adaptive_gate_policy.decision_interval)
        if int(saved) == configured:
            logger.info(f"Adaptive gate cadence: decision_interval={configured} (matches checkpoint).")
            return
        logger.warning(
            f"Adaptive gate checkpoint was trained with decision_interval={int(saved)} "
            f"but this run constructed decision_interval={configured}; adopting the "
            "trained value because a different cadence is a different gate action space."
        )
        self.adaptive_gate_policy.decision_interval = int(saved)

    def load_adaptive_gate_policy(self, path: str | Path) -> None:
        if self.adaptive_gate_policy is None:
            raise RuntimeError("Cannot load adaptive gate policy: the model has no policy.")
        path = Path(path)
        checkpoint_path = path / "policy.safetensors" if path.is_dir() else path
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Missing adaptive gate policy checkpoint: {checkpoint_path}")
        policy_state = load_safetensors_bytes(checkpoint_path.read_bytes())
        self.adaptive_gate_policy.load_state_dict(policy_state, strict=True)
        self._adopt_gate_decision_interval(checkpoint_path)

    def load_checkpoint(
        self,
        path: str | Path,
        *,
        load_adaptive_gate_policy: bool = True,
    ):
        path = Path(path)
        if not path.is_dir():
            raise ValueError(f"WAM checkpoints must be loaded from a checkpoint directory, got: {path}")

        checkpoint_path = path / "model.safetensors"
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Missing WAM checkpoint file: {checkpoint_path}")

        logger.info(f"Loading checkpoint from {checkpoint_path} ...")
        flat_state = load_safetensors_bytes(checkpoint_path.read_bytes())
        mot_state = {
            key.removeprefix("mot."): value
            for key, value in flat_state.items()
            if key.startswith("mot.")
        }
        if not mot_state:
            raise ValueError(f"Checkpoint missing `mot.*` tensors: {path}")
        self.mot.load_state_dict(mot_state, strict=False)

        proprio_state = {
            key.removeprefix("proprio_encoder."): value
            for key, value in flat_state.items()
            if key.startswith("proprio_encoder.")
        }
        if self.proprio_encoder is not None:
            if proprio_state:
                self.proprio_encoder.load_state_dict(proprio_state, strict=True)
            else:
                logger.warning(
                    "Checkpoint has no `proprio_encoder.*` tensors; keeping current `proprio_encoder` params."
                )
        elif proprio_state:
            logger.warning(
                "Checkpoint contains `proprio_encoder.*` tensors but current model has `proprio_dim=None`; ignoring."
            )

        policy_state = {
            key.removeprefix("adaptive_gate_policy."): value
            for key, value in flat_state.items()
            if key.startswith("adaptive_gate_policy.")
        }
        if self.adaptive_gate_policy is not None and load_adaptive_gate_policy:
            if not policy_state:
                raise ValueError(
                    "Checkpoint is missing `adaptive_gate_policy.*` tensors required by the current model."
                )
            self.adaptive_gate_policy.load_state_dict(policy_state, strict=True)
        elif self.adaptive_gate_policy is None and policy_state:
            logger.warning(
                "Checkpoint contains `adaptive_gate_policy.*` tensors but the current model has no policy; ignoring."
            )
        elif self.adaptive_gate_policy is not None and not load_adaptive_gate_policy:
            logger.info("Keeping the newly initialized adaptive gate policy.")

        logger.info(f"Loaded checkpoint from {checkpoint_path} successfully.")
        return {}
