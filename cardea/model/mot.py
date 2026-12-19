from __future__ import annotations

import math
import sys
from numbers import Real
from pathlib import Path
from typing import Callable, Dict, Optional

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

FASTWAM_SRC = Path(__file__).resolve().parents[2] / "thirdparty" / "fastwam" / "src"
if str(FASTWAM_SRC) not in sys.path:
    sys.path.insert(0, str(FASTWAM_SRC))

from thirdparty.fastwam.src.fastwam.models.wan22.mot import MoT as FastWAMMoT


VisualGateGamma = Optional[Real | torch.Tensor]
NormalizedVisualGateGamma = Optional[float | torch.Tensor]


def normalize_visual_gate(gamma: VisualGateGamma) -> NormalizedVisualGateGamma:
    if gamma is None:
        return None
    if torch.is_tensor(gamma):
        if gamma.ndim != 1 or gamma.numel() == 0:
            raise TypeError(
                "`visual_gate` tensor must be non-empty and 1D [B], "
                f"got shape {tuple(gamma.shape)}."
            )
        if gamma.dtype == torch.bool:
            raise TypeError("`visual_gate` tensor must not use bool dtype.")
        if gamma.is_complex():
            raise TypeError("`visual_gate` tensor must be real-valued.")
        if not bool(torch.isfinite(gamma).all().item()):
            raise ValueError("`visual_gate` tensor must contain only finite values.")
        if not bool(((gamma >= 0.0) & (gamma <= 1.0)).all().item()):
            raise ValueError("Tensor `visual_gate` must lie in [0, 1].")
        return gamma.to(dtype=torch.float32)
    if isinstance(gamma, bool) or not isinstance(gamma, Real):
        raise TypeError(
            "`visual_gate` must be a real scalar in [0, 1] or None, "
            f"got {type(gamma)!r}."
        )
    gamma_float = float(gamma)
    if not math.isfinite(gamma_float) or not 0.0 <= gamma_float <= 1.0:
        raise ValueError(f"`visual_gate` must be finite and in [0, 1], got {gamma!r}.")
    return gamma_float


class MoT(FastWAMMoT):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._visual_gate_attention_bias: Optional[torch.Tensor] = None
        self._differentiable_gate_video_seq_len: Optional[int] = None
        self._action_layer_hook: Optional[Callable[..., None]] = None
        self._action_block_layers = {
            id(block): layer_idx
            for layer_idx, block in enumerate(self.mixtures["action"].blocks)
        }

    @staticmethod
    def _build_visual_gate_attention_bias(
        *,
        attention_mask: torch.Tensor,
        visual_gate: float | torch.Tensor | None,
        visual_gate_log_bias: torch.Tensor | None,
        batch_size: int,
        video_seq_len: int,
        action_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        total_seq_len = int(video_seq_len) + int(action_seq_len)
        if attention_mask.dtype != torch.bool:
            raise TypeError(
                "Wan22 visual gate requires a boolean structural attention mask, "
                f"got {attention_mask.dtype}."
            )
        if tuple(attention_mask.shape) != (total_seq_len, total_seq_len):
            raise ValueError(
                "`attention_mask` shape mismatch for Wan22 visual gate: "
                f"expected ({total_seq_len}, {total_seq_len}), got {tuple(attention_mask.shape)}."
            )

        current_video_end = min(int(video_tokens_per_frame), int(video_seq_len))
        if current_video_end <= 0:
            raise ValueError(
                "`video_tokens_per_frame` must expose at least one current-video token, "
                f"got {video_tokens_per_frame}."
            )

        future_region = attention_mask[
            video_seq_len:total_seq_len,
            current_video_end:video_seq_len,
        ]
        if future_region.numel() > 0 and not bool(future_region.all().item()):
            raise ValueError(
                "Wan22 visual gate requires the structural mask to allow every "
                "Action-query -> future-Video-key connection."
            )

        structural_mask = attention_mask.to(device=device, non_blocking=True)
        attention_bias = torch.zeros(
            (1, 1, total_seq_len, total_seq_len),
            device=device,
            dtype=dtype,
        )
        attention_bias.masked_fill_(~structural_mask[None, None], float("-inf"))

        if visual_gate_log_bias is not None:
            if visual_gate is not None:
                raise ValueError("Fixed and adaptive visual gates are mutually exclusive.")
            if visual_gate_log_bias.shape != (batch_size,):
                raise ValueError(
                    "`visual_gate_log_bias` batch mismatch: "
                    f"expected ({batch_size},), got {tuple(visual_gate_log_bias.shape)}."
                )
            if not visual_gate_log_bias.is_floating_point() or visual_gate_log_bias.is_complex():
                raise TypeError("`visual_gate_log_bias` must be a real floating-point tensor.")
            probe = visual_gate_log_bias.detach()
            closed_any = bool((probe == float("-inf")).any().item())
            if not bool((torch.isfinite(probe) | (probe == float("-inf"))).all().item()):
                raise ValueError(
                    "`visual_gate_log_bias` must be finite or -inf (an exactly closed gate)."
                )
            if bool((visual_gate_log_bias.detach() > 0).any().item()):
                raise ValueError("`visual_gate_log_bias` must be non-positive log(gamma).")

            log_gamma = visual_gate_log_bias.to(
                device=device,
                dtype=dtype,
                non_blocking=True,
            )
            attention_bias = attention_bias.expand(
                batch_size, -1, -1, -1
            ).clone()
            attention_bias[
                :,
                :,
                video_seq_len:total_seq_len,
                current_video_end:video_seq_len,
            ] += log_gamma[:, None, None, None]
            if closed_any:
                action_rows = attention_bias[:, :, video_seq_len:total_seq_len, :]
                if not bool(torch.isfinite(action_rows).any(dim=-1).all().item()):
                    raise ValueError(
                        "Closing the visual gate left an action query with no finite key."
                    )
        elif torch.is_tensor(visual_gate):
            if visual_gate.shape != (batch_size,):
                raise ValueError(
                    "`visual_gate` batch mismatch: "
                    f"expected ({batch_size},), got {tuple(visual_gate.shape)}."
                )
            if bool(((visual_gate == 0.0) | (visual_gate == 1.0)).all().item()):
                gamma = visual_gate.to(device=device, dtype=dtype, non_blocking=True)
                log_gamma = torch.where(
                    gamma == 0,
                    torch.full_like(gamma, float("-inf")),
                    torch.zeros_like(gamma),
                )
            else:
                log_gamma = torch.log(visual_gate.to(dtype=torch.float64)).to(
                    device=device,
                    dtype=dtype,
                    non_blocking=True,
                )
            attention_bias = attention_bias.expand(
                batch_size, -1, -1, -1
            ).clone()
            attention_bias[
                :,
                :,
                video_seq_len:total_seq_len,
                current_video_end:video_seq_len,
            ] += log_gamma[:, None, None, None]
        else:
            log_gamma = float("-inf") if visual_gate == 0.0 else math.log(visual_gate)
            attention_bias[
                :,
                :,
                video_seq_len:total_seq_len,
                current_video_end:video_seq_len,
            ] += log_gamma

        return attention_bias

    def _mixed_attention(
        self,
        q_cat: torch.Tensor,
        k_cat: torch.Tensor,
        v_cat: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        mixed_attention_mask = self._visual_gate_attention_bias
        if mixed_attention_mask is not None:
            mixed_attention_mask = mixed_attention_mask.to(
                device=q_cat.device,
                dtype=(
                    mixed_attention_mask.dtype
                    if mixed_attention_mask.requires_grad
                    else q_cat.dtype
                ),
                non_blocking=True,
            )
        else:
            mixed_attention_mask = attention_mask

        video_seq_len = self._differentiable_gate_video_seq_len
        if mixed_attention_mask is None or not mixed_attention_mask.requires_grad:
            return super()._mixed_attention(
                q_cat=q_cat,
                k_cat=k_cat,
                v_cat=v_cat,
                attention_mask=mixed_attention_mask,
            )
        if video_seq_len is None or not 0 < video_seq_len < q_cat.shape[1]:
            raise RuntimeError(
                "Differentiable visual-gate attention is missing a valid video sequence length."
            )

        detached_full_bias = mixed_attention_mask.detach().to(dtype=q_cat.dtype)
        action_bias = mixed_attention_mask[..., video_seq_len:, :]

        def _forward(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            full_attention_bias: torch.Tensor,
            differentiable_action_bias: torch.Tensor,
        ) -> torch.Tensor:
            batch_size, total_seq_len, hidden_dim = q.shape
            head_dim = hidden_dim // self.num_heads
            q_heads = q.reshape(batch_size, total_seq_len, self.num_heads, head_dim).transpose(1, 2)
            k_heads = k.reshape(batch_size, total_seq_len, self.num_heads, head_dim).transpose(1, 2)
            v_heads = v.reshape(batch_size, total_seq_len, self.num_heads, head_dim).transpose(1, 2)

            full_attention_out = F.scaled_dot_product_attention(
                q_heads,
                k_heads,
                v_heads,
                attn_mask=full_attention_bias,
            )
            video_out = full_attention_out[:, :, :video_seq_len]
            with sdpa_kernel(SDPBackend.MATH):
                action_out = F.scaled_dot_product_attention(
                    q_heads[:, :, video_seq_len:],
                    k_heads,
                    v_heads,
                    attn_mask=differentiable_action_bias,
                )

            output = torch.cat([video_out, action_out], dim=2)
            return output.transpose(1, 2).reshape(batch_size, total_seq_len, hidden_dim)

        if self.mot_checkpoint_mixed_attn and self.training:
            return checkpoint(
                _forward,
                q_cat,
                k_cat,
                v_cat,
                detached_full_bias,
                action_bias,
                use_reentrant=False,
            )
        return _forward(q_cat, k_cat, v_cat, detached_full_bias, action_bias)

    def _apply_post_with_optional_checkpoint(
        self,
        block,
        residual_x: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        use_gradient_checkpointing: bool,
        mixed_slice: torch.Tensor,
        context_payload: Optional[dict],
    ) -> torch.Tensor:
        updated_tokens = super()._apply_post_with_optional_checkpoint(
            block=block,
            residual_x=residual_x,
            gate_msa=gate_msa,
            shift_mlp=shift_mlp,
            scale_mlp=scale_mlp,
            gate_mlp=gate_mlp,
            use_gradient_checkpointing=use_gradient_checkpointing,
            mixed_slice=mixed_slice,
            context_payload=context_payload,
        )

        action_layer_hook = self._action_layer_hook
        layer_idx = self._action_block_layers.get(id(block))
        if action_layer_hook is not None and layer_idx is not None:
            action_layer_hook(
                layer_idx=layer_idx,
                action_hidden=updated_tokens,
            )
        return updated_tokens

    def forward(
        self,
        embeds_all: Dict[str, torch.Tensor],
        attention_mask: torch.Tensor,
        freqs_all: Dict[str, torch.Tensor],
        context_all: Dict[str, Optional[dict]],
        t_mod_all: Dict[str, torch.Tensor],
        *,
        video_tokens_per_frame: Optional[int] = None,
        mot_mode: Optional[str] = None,
        visual_gate: VisualGateGamma = None,
        visual_gate_log_bias: Optional[torch.Tensor] = None,
        action_layer_hook: Optional[Callable[..., None]] = None,
    ):
        if visual_gate is not None and visual_gate_log_bias is not None:
            raise ValueError("Fixed and adaptive visual gates are mutually exclusive.")
        gate_gamma = normalize_visual_gate(visual_gate)

        if gate_gamma is None and visual_gate_log_bias is None:
            if action_layer_hook is None:
                return super().forward(
                    embeds_all=embeds_all,
                    attention_mask=attention_mask,
                    freqs_all=freqs_all,
                    context_all=context_all,
                    t_mod_all=t_mod_all,
                )
            if self._action_layer_hook is not None:
                raise RuntimeError("Nested Wan22 MoT action-layer probes are not supported.")
            self._action_layer_hook = action_layer_hook
            try:
                return super().forward(
                    embeds_all=embeds_all,
                    attention_mask=attention_mask,
                    freqs_all=freqs_all,
                    context_all=context_all,
                    t_mod_all=t_mod_all,
                )
            finally:
                self._action_layer_hook = None

        if str(mot_mode) != "joint":
            raise ValueError("Visual gate is only supported when `mot_mode='joint'`.")
        if self.expert_order != ["video", "action"]:
            raise ValueError(
                "Wan22 visual gate requires expert_order=['video', 'action'], "
                f"got {self.expert_order}."
            )
        if video_tokens_per_frame is None or int(video_tokens_per_frame) <= 0:
            raise ValueError(
                "A positive `video_tokens_per_frame` is required when Wan22 visual gate is enabled."
            )

        video_tokens = embeds_all["video"]
        action_tokens = embeds_all["action"]
        if video_tokens.shape[0] != action_tokens.shape[0]:
            raise ValueError(
                "Video/action batch mismatch for Wan22 visual gate: "
                f"{video_tokens.shape[0]} vs {action_tokens.shape[0]}."
            )

        attention_bias = self._build_visual_gate_attention_bias(
            attention_mask=attention_mask,
            visual_gate=gate_gamma,
            visual_gate_log_bias=visual_gate_log_bias,
            batch_size=int(video_tokens.shape[0]),
            video_seq_len=int(video_tokens.shape[1]),
            action_seq_len=int(action_tokens.shape[1]),
            video_tokens_per_frame=int(video_tokens_per_frame),
            device=video_tokens.device,
            dtype=(
                visual_gate_log_bias.dtype
                if visual_gate_log_bias is not None and visual_gate_log_bias.requires_grad
                else video_tokens.dtype
            ),
        )

        if (
            self._visual_gate_attention_bias is not None
            or self._differentiable_gate_video_seq_len is not None
            or self._action_layer_hook is not None
        ):
            raise RuntimeError("Nested Wan22 MoT visual-gate forwards are not supported.")
        self._visual_gate_attention_bias = attention_bias
        self._differentiable_gate_video_seq_len = (
            int(video_tokens.shape[1]) if attention_bias.requires_grad else None
        )
        self._action_layer_hook = action_layer_hook
        try:
            return super().forward(
                embeds_all=embeds_all,
                attention_mask=attention_mask,
                freqs_all=freqs_all,
                context_all=context_all,
                t_mod_all=t_mod_all,
            )
        finally:
            self._visual_gate_attention_bias = None
            self._differentiable_gate_video_seq_len = None
            self._action_layer_hook = None
