from __future__ import annotations

from dataclasses import dataclass

import torch
from omegaconf import DictConfig

from cardea.dataset.utils import bernoulli_tensor

DISTRIBUTIONS = ("bernoulli", "uniform")


@dataclass(frozen=True)
class VisualGateSampler:
    enabled: bool
    probability_gamma_one: float
    seed: int
    distribution: str = "bernoulli"

    @classmethod
    def from_config(cls, config: DictConfig, *, mot_mode: str) -> "VisualGateSampler":
        enabled = bool(config.enabled)
        probability_gamma_one = float(config.probability_gamma_one)
        if not 0.0 <= probability_gamma_one <= 1.0:
            raise ValueError(
                "`train.visual_gate.probability_gamma_one` must be in [0, 1], "
                f"got {probability_gamma_one}."
            )
        if enabled and str(mot_mode) != "joint":
            raise ValueError("Training visual-gate sampling requires `model.mot_mode=joint`.")
        distribution = str(config.get("distribution", "bernoulli"))
        if distribution not in DISTRIBUTIONS:
            raise ValueError(
                "`train.visual_gate.distribution` must be one of "
                f"{list(DISTRIBUTIONS)}, got {distribution!r}."
            )
        return cls(
            enabled=enabled,
            probability_gamma_one=probability_gamma_one,
            seed=int(config.seed),
            distribution=distribution,
        )

    def sample(
        self,
        *,
        batch_size: int,
        rank: int,
        epoch: int,
        batch_idx: int,
    ) -> torch.Tensor | None:
        if not self.enabled:
            return None

        generator = torch.Generator(device="cpu")
        sample_seed = (
            self.seed
            + 1_000_003 * int(rank)
            + 10_000_019 * int(epoch)
            + int(batch_idx)
        )
        generator.manual_seed(sample_seed)
        if self.distribution == "uniform":
            gate = torch.rand(
                (int(batch_size),),
                dtype=torch.float32,
                device=torch.device("cpu"),
                generator=generator,
            )
        else:
            gate = bernoulli_tensor(
                size=(int(batch_size),),
                p=self.probability_gamma_one,
                device=torch.device("cpu"),
                generator=generator,
            )
        self._assert_support(gate)
        return gate

    def _assert_support(self, gate: torch.Tensor) -> None:
        if self.distribution == "uniform":
            if not bool(((gate >= 0.0) & (gate < 1.0)).all().item()):
                raise ValueError("Uniform visual-gate samples must lie in [0, 1).")
            return
        if not bool(((gate == 0.0) | (gate == 1.0)).all().item()):
            raise ValueError("Bernoulli visual-gate samples must be exactly 0 or 1.")
