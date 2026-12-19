from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch


GateCfgWeight = float | torch.Tensor | Callable[[torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class GateCfgArm:
    name: str
    mode: str
    w: float = 0.0
    w_base: float = 0.0
    s_max: float = 2.0

    _MODES = ("flat", "tr_adaptive")

    def __post_init__(self) -> None:
        if self.mode not in self._MODES:
            raise ValueError(f"Unknown guidance mode {self.mode!r}; expected one of {self._MODES}.")
        if self.mode == "tr_adaptive" and float(self.s_max) < 0.0:
            raise ValueError(f"`s_max` must be non-negative, got {self.s_max}.")

    @classmethod
    def from_config(cls, entry: Any) -> "GateCfgArm":
        fields = {key: entry[key] for key in entry}
        unknown = set(fields) - {"name", "mode", "w", "w_base", "s_max"}
        if unknown:
            raise ValueError(f"Unknown gate-guidance keys: {sorted(unknown)}.")
        return cls(
            name=str(fields["name"]),
            mode=str(fields["mode"]),
            w=float(fields.get("w", 0.0)),
            w_base=float(fields.get("w_base", 0.0)),
            s_max=float(fields.get("s_max", 2.0)),
        )


    def weight_rule(self, baseline: Sequence[float] | None) -> GateCfgWeight:
        if self.mode == "flat":
            return self.w
        if baseline is None:
            return 0.0
        reference = torch.as_tensor(list(baseline), dtype=torch.float32)
        if not bool(torch.isfinite(reference).all()) or bool((reference <= 0).any()):
            raise ValueError("Gate-guidance ratio baseline must be finite and positive.")
        w_base, s_max = float(self.w_base), float(self.s_max)

        def rule(ratio: torch.Tensor) -> torch.Tensor:
            scale = (ratio.detach().float().cpu() / reference - 1.0).clamp(0.0, s_max)
            return w_base * scale

        return rule


def member_records(records: list, batch_size: int) -> list[tuple[float | None, float]]:
    if len(records) != 1:
        raise RuntimeError(f"Gate guidance recorded {len(records)} replans, expected 1.")
    record = records[0]
    ratio, weight = record["tr"], record["weight"]
    if ratio is None:
        ratios: list[float | None] = [None] * batch_size
    else:
        ratios = [float(value) for value in ratio.detach().float().cpu().reshape(-1)]
    weights = (
        [float(value) for value in weight.detach().float().cpu().reshape(-1)]
        if torch.is_tensor(weight)
        else [float(weight)] * batch_size
    )
    if len(ratios) != batch_size or len(weights) != batch_size:
        raise RuntimeError(
            f"Gate guidance recorded {len(ratios)}/{len(weights)} members, expected {batch_size}."
        )
    return list(zip(ratios, weights))
