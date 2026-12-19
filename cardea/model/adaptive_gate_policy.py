from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _sinusoidal_timestep_embedding(
    timestep: torch.Tensor,
    embedding_dim: int,
) -> torch.Tensor:
    if timestep.ndim != 1:
        raise ValueError(f"`timestep` must be 1D [B], got {tuple(timestep.shape)}.")

    half_dim = embedding_dim // 2
    if half_dim == 0:
        raise ValueError(f"`embedding_dim` must be at least 2, got {embedding_dim}.")
    exponent = -math.log(10_000.0) * torch.arange(
        half_dim,
        device=timestep.device,
        dtype=torch.float32,
    ) / max(half_dim - 1, 1)
    angles = timestep.float().unsqueeze(1) * exponent.exp().unsqueeze(0)
    embedding = torch.cat([angles.cos(), angles.sin()], dim=1)
    if embedding_dim % 2:
        embedding = F.pad(embedding, (0, 1))
    return embedding


STATE_CONDITION_MODES = ("fused", "concat", "observation")

COMPOSITIONS = ("additive", "log_multiplicative")


class AdaptiveGatePolicyEncoder(nn.Module):
    def __init__(
        self,
        *,
        latent_channels: int,
        hidden_dim: int = 256,
        conv_channels: Sequence[int] = (64, 128),
        norm_groups: int = 8,
        num_layers: int = 3,
        num_heads: int = 8,
        ffn_dim: int = 1024,
        num_future_frames: int = 2,
        dropout: float = 0.0,
        state_condition: str = "fused",
    ) -> None:
        super().__init__()
        conv_channels = tuple(int(channel) for channel in conv_channels)
        if len(conv_channels) != 2:
            raise ValueError(
                "`conv_channels` must contain the two Conv3D output dimensions, "
                f"got {conv_channels}."
            )
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"`hidden_dim` ({hidden_dim}) must be divisible by `num_heads` ({num_heads})."
            )
        if num_future_frames <= 0 or int(num_future_frames) != num_future_frames:
            raise ValueError("`num_future_frames` must be a positive integer.")
        if any(channel % norm_groups != 0 for channel in conv_channels):
            raise ValueError(
                f"Every Conv3D channel count {conv_channels} must be divisible by "
                f"`norm_groups` ({norm_groups})."
            )

        if state_condition not in STATE_CONDITION_MODES:
            raise ValueError(
                f"`state_condition` must be one of {STATE_CONDITION_MODES}, "
                f"got {state_condition!r}."
            )

        self.num_future_frames = int(num_future_frames)
        self.state_condition = str(state_condition)
        self.output_dim = {
            "fused": (self.num_future_frames + 1) * hidden_dim,
            "concat": (self.num_future_frames + 2) * hidden_dim,
            "observation": hidden_dim,
        }[self.state_condition]

        video_layers: list[nn.Module] = []
        input_channels = int(latent_channels)
        for output_channels in conv_channels:
            video_layers.extend(
                [
                    nn.Conv3d(
                        input_channels,
                        output_channels,
                        kernel_size=3,
                        stride=(1, 2, 2),
                        padding=1,
                    ),
                    nn.GroupNorm(norm_groups, output_channels),
                    nn.SiLU(),
                ]
            )
            input_channels = output_channels
        self.video_encoder = nn.Sequential(*video_layers)
        self.spatial_attention_score = nn.Conv3d(
            conv_channels[-1],
            1,
            kernel_size=1,
        )
        self.frame_projection = nn.Linear(3 * conv_channels[-1], hidden_dim)
        self.frame_position = nn.Parameter(
            torch.zeros(1, self.num_future_frames, hidden_dim)
        )

        channel_hidden_dim = max(hidden_dim // 4, 1)
        self.future_channel_attention = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, channel_hidden_dim),
            nn.SiLU(),
            nn.Linear(channel_hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.observation_gate = nn.Linear(2 * hidden_dim, hidden_dim)
        self.observation_value = nn.Linear(hidden_dim, hidden_dim)

        fusion_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.fusion = nn.TransformerEncoder(
            fusion_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )

        self.video_time_encoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.frame_time_fusion = nn.Sequential(
            nn.LayerNorm(2 * hidden_dim),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )

        self.frame_score = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1, bias=False),
        )

        nn.init.normal_(self.frame_position, std=0.02)

    def _future_timesteps(self, timestep: torch.Tensor, batch_size: int) -> torch.Tensor:
        if timestep.shape == (batch_size,):
            return timestep[:, None].expand(-1, self.num_future_frames)

        if timestep.shape == (batch_size, self.num_future_frames + 1):
            if torch.any(timestep[:, 0] != 0):
                raise ValueError("The clean observation's diffusion timestep must be zero.")
            return timestep[:, 1:]

        raise ValueError(
            "`video_timestep` must be shared [B] or per-frame [B,1+F], "
            f"with B={batch_size}, F={self.num_future_frames}; got {tuple(timestep.shape)}."
        )

    def _frame_tokens(self, video_latents: torch.Tensor) -> torch.Tensor:
        video_features = self.video_encoder(video_latents.float())
        spatial_features = video_features.flatten(start_dim=-2)
        spatial_attention = torch.softmax(
            self.spatial_attention_score(video_features).flatten(start_dim=-2),
            dim=-1,
        )
        attention_pool = (spatial_features * spatial_attention).sum(dim=-1)
        average_pool = video_features.mean(dim=(-1, -2))
        maximum_pool = video_features.amax(dim=(-1, -2))
        return self.frame_projection(
            torch.cat([attention_pool, average_pool, maximum_pool], dim=1).transpose(1, 2)
        )

    def forward(
        self,
        *,
        video_latents: torch.Tensor,
        video_timestep: torch.Tensor,
        action_timestep: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if video_latents.ndim != 5:
            raise ValueError(
                "`video_latents` must be [B,C,1+F,H,W], "
                f"got {tuple(video_latents.shape)}."
            )
        batch_size, _, num_frames, _, _ = video_latents.shape
        if num_frames != self.num_future_frames + 1:
            raise ValueError(
                f"Policy expects one observation + {self.num_future_frames} future "
                f"latent frames, got {num_frames} total frames."
            )
        future_timesteps = self._future_timesteps(video_timestep, batch_size)

        observation = None
        if self.state_condition != "fused":
            observation = self._frame_tokens(video_latents[:, :, :1])[:, 0]
            if self.state_condition == "observation":
                return observation

        frame_tokens = self._frame_tokens(video_latents)

        current_token = frame_tokens[:, 0:1]
        future_tokens = frame_tokens[:, 1:]
        future_tokens = future_tokens * self.future_channel_attention(future_tokens)
        current_condition = current_token.expand(-1, future_tokens.shape[1], -1)
        observation_gate = torch.sigmoid(
            self.observation_gate(torch.cat([future_tokens, current_condition], dim=-1))
        )
        future_tokens = (
            future_tokens
            + observation_gate * self.observation_value(current_condition)
        )
        visual_features = self.fusion(future_tokens + self.frame_position)

        video_time = self.video_time_encoder(
            _sinusoidal_timestep_embedding(
                future_timesteps.reshape(-1), future_tokens.shape[-1]
            )
        ).reshape(batch_size, self.num_future_frames, -1)
        frame_features = self.frame_time_fusion(
            torch.cat([visual_features, video_time], dim=-1)
        )

        frame_weights = self.frame_score(frame_features).softmax(dim=1)
        global_features = (frame_weights * frame_features).sum(dim=1)

        pooled = torch.cat([global_features, frame_features.flatten(1)], dim=-1)
        if self.state_condition == "concat":
            return torch.cat([observation, pooled], dim=-1)
        return pooled


class FFDAdaptiveGatePolicy(nn.Module):
    def __init__(self, *, initial_gate: float = 0.9, **encoder_kwargs) -> None:
        super().__init__()
        if not 0.0 < float(initial_gate) < 1.0:
            raise ValueError(f"`initial_gate` must be in (0, 1), got {initial_gate}.")

        self.encoder = AdaptiveGatePolicyEncoder(**encoder_kwargs)
        hidden_dim = int(encoder_kwargs.get("hidden_dim", 256))
        self.gate_head = nn.Sequential(
            nn.LayerNorm(self.encoder.output_dim),
            nn.Linear(self.encoder.output_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

        final_layer = self.gate_head[-1]
        nn.init.zeros_(final_layer.weight)
        nn.init.constant_(
            final_layer.bias,
            math.log(float(initial_gate) / (1.0 - float(initial_gate))),
        )

    def forward(self, **encoder_inputs) -> torch.Tensor:
        features = self.encoder(**encoder_inputs)
        return self.gate_head(features).squeeze(-1)


class GRPOChunkGatePolicy(nn.Module):
    def __init__(
        self,
        *,
        num_chunks: int,
        initial_gate: float = 0.5,
        initial_std: float = 0.5,
        min_log_std: float = -5.0,
        max_log_std: float = 2.0,
    ) -> None:
        super().__init__()
        if int(num_chunks) <= 0 or not 0.0 < float(initial_gate) < 1.0:
            raise ValueError("Chunk policy needs num_chunks>0 and initial_gate in (0,1).")
        if not math.isfinite(initial_std) or initial_std <= 0:
            raise ValueError("initial_std must be finite and positive.")
        if (
            not min_log_std < max_log_std
            or not min_log_std <= math.log(initial_std) <= max_log_std
        ):
            raise ValueError("initial_std must lie within the log-std bounds.")

        self.num_chunks = int(num_chunks)
        self.min_log_std = float(min_log_std)
        self.max_log_std = float(max_log_std)

        self.mean_logits = nn.Parameter(
            torch.full(
                (self.num_chunks,),
                math.log(initial_gate / (1.0 - initial_gate)),
                dtype=torch.float32,
            )
        )
        self.log_std = nn.Parameter(
            torch.full((self.num_chunks,), math.log(initial_std), dtype=torch.float32)
        )

    def log_prob(self, pre_squash_action: torch.Tensor) -> torch.Tensor:
        count = pre_squash_action.shape[-1]
        if not 0 < count <= self.num_chunks:
            raise ValueError("Gate prefix length must be in [1, num_chunks].")

        return GRPOAdaptiveGatePolicy._squashed_log_prob(
            pre_squash_action.float(),
            self.mean_logits[:count].float(),
            self.log_std[:count].float().clamp(self.min_log_std, self.max_log_std),
        )

    @torch.no_grad()
    def sample(self, seeds: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
        noise = torch.stack(
            [
                torch.randn(
                    self.num_chunks,
                    generator=torch.Generator(device=self.mean_logits.device).manual_seed(
                        int(seed)
                    ),
                    device=self.mean_logits.device,
                    dtype=torch.float32,
                )
                for seed in seeds
            ]
        )

        std = self.log_std.float().clamp(self.min_log_std, self.max_log_std).exp()
        actions = self.mean_logits.float() + std * noise
        return actions, self.log_prob(actions)


class StateNorm(nn.Module):
    def __init__(
        self,
        num_features: int,
        *,
        momentum: float = 0.05,
        variance_floor: float = 1.0e-2,
    ) -> None:
        super().__init__()
        if not 0.0 < float(momentum) <= 1.0:
            raise ValueError(f"`momentum` must be in (0, 1], got {momentum}.")
        if not 0.0 < float(variance_floor) < 1.0:
            raise ValueError(
                f"`variance_floor` must be in (0, 1), got {variance_floor}."
            )
        self.momentum = float(momentum)
        self.variance_floor = float(variance_floor)
        self.register_buffer("running_mean", torch.zeros(int(num_features)))
        self.register_buffer("running_var", torch.ones(int(num_features)))
        self.register_buffer("initialized", torch.zeros((), dtype=torch.bool))

    @torch.no_grad()
    def update(self, mean: torch.Tensor, variance: torch.Tensor) -> None:
        mean = mean.to(self.running_mean).reshape_as(self.running_mean)
        variance = variance.to(self.running_var).reshape_as(self.running_var).clamp_min(0.0)
        if float(variance.mean()) <= 0.0:
            return
        if bool(self.initialized):
            self.running_mean.lerp_(mean, self.momentum)
            self.running_var.lerp_(variance, self.momentum)
            return
        self.running_mean.copy_(mean)
        self.running_var.copy_(variance)
        self.initialized.fill_(True)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        floor =self.variance_floor * self.running_var.mean().clamp_min(
            torch.finfo(torch.float32).tiny
        )
        features = features.float()
        return (features - self.running_mean) * self.running_var.clamp_min(floor).rsqrt()


class GRPOAdaptiveGatePolicy(nn.Module):
    def __init__(
        self,
        *,
        initial_gate: float = 0.9,
        initial_log_std: float = 0.0,
        min_log_std: float = -5.0,
        max_log_std: float = 2.0,
        mean_head_init_std: float = 1.0e-3,
        decision_interval: int = 1,
        episode_offset_enabled: bool = False,
        episode_initial_log_std: float = 0.4,
        episode_min_log_std: float = 0.4,
        episode_max_log_std: float = 2.0,
        freeze_mean_bias: bool = True,
        state_norm_momentum: float = 0.0,
        chunk_state_enabled: bool = True,
        state_scale: float = 0.5,
        composition: str = "additive",
        gate_floor: float = 0.0,
        **encoder_kwargs,
    ) -> None:
        super().__init__()
        if not 0.0 < float(initial_gate) < 1.0:
            raise ValueError(f"`initial_gate` must be in (0, 1), got {initial_gate}.")
        if float(min_log_std) >= float(max_log_std):
            raise ValueError("`min_log_std` must be smaller than `max_log_std`.")
        if not float(min_log_std) <= float(initial_log_std) <= float(max_log_std):
            raise ValueError(
                "`initial_log_std` must be inside [min_log_std, max_log_std], "
                f"got {initial_log_std}."
            )
        if float(mean_head_init_std) <= 0.0:
            raise ValueError("`mean_head_init_std` must be positive.")
        if float(state_scale) <= 0.0:
            raise ValueError("`state_scale` must be positive.")
        if str(composition) not in COMPOSITIONS:
            raise ValueError(
                f"`composition` must be one of {COMPOSITIONS}, got {composition!r}."
            )
        if not 0.0 <= float(gate_floor) < 1.0:
            raise ValueError(f"`gate_floor` must lie in [0, 1), got {gate_floor}.")
        if not 0.0 <= float(state_norm_momentum) <= 1.0:
            raise ValueError(
                "`state_norm_momentum` must be in [0, 1]; 0 disables StateNorm, "
                f"got {state_norm_momentum}."
            )
        if int(decision_interval) != decision_interval:
            raise ValueError("`decision_interval` must be an integer.")
        if float(episode_min_log_std) >= float(episode_max_log_std):
            raise ValueError("`episode_min_log_std` must be smaller than its maximum.")
        if not (
            float(episode_min_log_std)
            <= float(episode_initial_log_std)
            <= float(episode_max_log_std)
        ):
            raise ValueError(
                "`episode_initial_log_std` must be inside "
                f"[{episode_min_log_std}, {episode_max_log_std}], "
                f"got {episode_initial_log_std}."
            )

        self.decision_interval = int(decision_interval)

        self.encoder = AdaptiveGatePolicyEncoder(**encoder_kwargs)
        hidden_dim = int(encoder_kwargs.get("hidden_dim", 256))

        momentum = float(state_norm_momentum)
        self.state_norm_chunk = (
            StateNorm(self.encoder.output_dim, momentum=momentum)
            if momentum > 0.0 and bool(chunk_state_enabled)
            else None
        )
        self.state_scale = float(state_scale)
        self.composition = str(composition)
        self.gate_floor = float(gate_floor)

        self.register_buffer("chunk_level", torch.zeros((), dtype=torch.float32))
        self.register_buffer("chunk_scale", torch.ones((), dtype=torch.float32))

        self.mean_head = nn.Sequential(
            nn.Linear(self.encoder.output_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

        self.log_std = nn.Parameter(torch.tensor(float(initial_log_std)))
        self.min_log_std = float(min_log_std)
        self.max_log_std = float(max_log_std)

        final_layer = self.mean_head[-1]
        nn.init.normal_(final_layer.weight, std=float(mean_head_init_std))
        nn.init.constant_(
            final_layer.bias,
            math.log(float(initial_gate) / (1.0 - float(initial_gate))),
        )

        self.episode_offset_enabled = bool(episode_offset_enabled)
        self.freeze_mean_bias = bool(freeze_mean_bias)
        if self.composition == "log_multiplicative" and not self.episode_offset_enabled:
            raise ValueError(
                "`composition='log_multiplicative'` requires `episode_offset_enabled=true`."
            )
        self.episode_min_log_std = float(episode_min_log_std)
        self.episode_max_log_std = float(episode_max_log_std)

        self.episode_offset_mean = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.episode_log_std = nn.Parameter(
            torch.tensor(float(episode_initial_log_std), dtype=torch.float32)
        )


    def _state_term(self, *, return_raw: bool = False, **encoder_inputs):
        latents = encoder_inputs["video_latents"]
        if self.state_norm_chunk is None:
            zeros = torch.zeros(
                latents.shape[0], device=latents.device, dtype=torch.float32
            )
            return (zeros, zeros) if return_raw else zeros
        state = (
            self.mean_head(self.state_norm_chunk(self.encoder(**encoder_inputs)))
            .squeeze(-1)
            .float()
        )
        executed = self.chunk_scale * (state - self.chunk_level)
        return (executed, state) if return_raw else executed

    @torch.no_grad()
    def set_state_transform(self, *, level: torch.Tensor, scale: float) -> None:
        self.chunk_level.copy_(level.to(self.chunk_level).reshape(()))
        self.chunk_scale.fill_(float(scale))

    def compose(
        self,
        action: torch.Tensor,
        episode_offset: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        action = action.float()
        if self.composition == "additive":
            return torch.sigmoid(action), F.logsigmoid(action)

        offset = (
            self.episode_offset_mean
            if episode_offset is None
            else episode_offset.to(action.device, torch.float32).reshape_as(action)
        )
        log_bias = F.logsigmoid(offset) + action.clamp(max=0.0)
        if self.gate_floor > 0.0:
            closed = log_bias < math.log(self.gate_floor)
            log_bias = torch.where(
                closed, torch.full_like(log_bias, -math.inf), log_bias
            )
        return log_bias.exp(), log_bias

    def _distribution_parameters(
        self,
        *,
        episode_offset: torch.Tensor | None = None,
        return_raw: bool = False,
        **encoder_inputs,
    ):
        mean = self._state_term(return_raw=return_raw, **encoder_inputs)
        raw = None
        if return_raw:
            mean, raw = mean
        if self.episode_offset_enabled and self.composition == "additive":
            offset = (
                self.episode_offset_mean
                if episode_offset is None
                else episode_offset.to(mean.device, torch.float32).reshape_as(mean)
            )
            mean = mean + offset
        log_std = self.log_std.clamp(self.min_log_std, self.max_log_std).expand_as(mean)
        if return_raw:
            return mean.float(), log_std.float(), raw
        return mean.float(), log_std.float()

    def _episode_log_std(self) -> torch.Tensor:
        return self.episode_log_std.clamp(
            self.episode_min_log_std, self.episode_max_log_std
        )

    def episode_log_prob(self, offset: torch.Tensor) -> torch.Tensor:
        offset = offset.float()
        return self._normal_log_prob(
            offset,
            self.episode_offset_mean.float().expand_as(offset),
            self._episode_log_std().expand_as(offset),
        )

    @torch.no_grad()
    def sample_episode_offset(
        self, seeds: Sequence[int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = self.episode_offset_mean.device
        noise = torch.stack(
            [
                torch.randn(
                    (),
                    generator=torch.Generator(device=device).manual_seed(int(seed)),
                    device=device,
                    dtype=torch.float32,
                )
                for seed in seeds
            ]
        )
        offset = self.episode_offset_mean.float() + self._episode_log_std().exp() * noise
        return offset, self.episode_log_prob(offset)

    @staticmethod
    def _normal_log_prob(
        value: torch.Tensor,
        mean: torch.Tensor,
        log_std: torch.Tensor,
    ) -> torch.Tensor:
        inverse_std = torch.exp(-log_std)
        return (
            -0.5 * ((value - mean) * inverse_std).square()
            - log_std
            - 0.5 * math.log(2.0 * math.pi)
        )

    @classmethod
    def _squashed_log_prob(
        cls,
        value: torch.Tensor,
        mean: torch.Tensor,
        log_std: torch.Tensor,
    ) -> torch.Tensor:
        log_jacobian = F.logsigmoid(value) + F.logsigmoid(-value)
        return cls._normal_log_prob(value, mean, log_std) - log_jacobian

    def forward(
        self,
        *,
        pre_squash_action: torch.Tensor | None = None,
        entropy_noise: torch.Tensor | None = None,
        episode_offset: torch.Tensor | None = None,
        **encoder_inputs,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        mean, log_std = self._distribution_parameters(
            episode_offset=episode_offset,
            **encoder_inputs,
        )
        if pre_squash_action is None:
            return mean

        pre_squash_action = pre_squash_action.reshape_as(mean).float()
        log_prob = self._squashed_log_prob(pre_squash_action, mean, log_std)
        if entropy_noise is None:
            entropy_noise = torch.randn_like(mean)
        else:
            entropy_noise = entropy_noise.reshape_as(mean).float()
        entropy_action = mean + log_std.exp() * entropy_noise
        entropy_log_prob = self._squashed_log_prob(
            entropy_action,
            mean,
            log_std,
        )
        entropy = -entropy_log_prob
        return {
            "mean": mean,
            "log_std": log_std,
            "log_prob": log_prob,
            "entropy": entropy,
            "visual_gate": self.compose(pre_squash_action, episode_offset)[0],
        }

    def log_prob(
        self,
        *,
        pre_squash_action: torch.Tensor,
        episode_offset: torch.Tensor | None = None,
        return_raw: bool = False,
        **encoder_inputs,
    ):
        parameters = self._distribution_parameters(
            episode_offset=episode_offset,
            return_raw=return_raw,
            **encoder_inputs,
        )
        mean, log_std = parameters[0], parameters[1]
        action = pre_squash_action.reshape_as(mean).float()
        scored = self._squashed_log_prob(action, mean, log_std)
        return (scored, parameters[2]) if return_raw else scored

    def sample(
        self,
        *,
        generator: torch.Generator | None = None,
        noise: torch.Tensor | None = None,
        episode_offset: torch.Tensor | None = None,
        **encoder_inputs,
    ) -> dict[str, torch.Tensor]:
        mean, log_std = self._distribution_parameters(
            episode_offset=episode_offset,
            **encoder_inputs,
        )
        if noise is None:
            noise = torch.randn(
                mean.shape,
                device=mean.device,
                dtype=mean.dtype,
                generator=generator,
            )
        else:
            noise = noise.to(device=mean.device, dtype=mean.dtype).reshape_as(mean)
        pre_squash_action = mean + log_std.exp() * noise
        visual_gate, visual_gate_log_bias = self.compose(pre_squash_action, episode_offset)
        return {
            "mean": mean,
            "log_std": log_std,
            "pre_squash_action": pre_squash_action,
            "entropy_noise": noise,
            "log_prob": self._squashed_log_prob(pre_squash_action, mean, log_std),
            "visual_gate": visual_gate,
            "visual_gate_log_bias": visual_gate_log_bias,
        }
