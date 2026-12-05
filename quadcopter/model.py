"""Room-unit data exchanged with a quad response model."""

from dataclasses import dataclass
from typing import Protocol

import torch


@dataclass
class QuadOut:
    truth_pos: torch.Tensor
    truth_vel: torch.Tensor
    est_pos: torch.Tensor
    est_vel: torch.Tensor
    status: torch.Tensor
    truth_rpy: torch.Tensor | None = None


class EpisodeRandom(Protocol):
    def uniform(self, count: int) -> torch.Tensor: ...
    def normal(self, count: int) -> torch.Tensor: ...


class QuadModel(Protocol):
    version: str
    hash: str

    def reset(self, mask, start_pos, start_vel, rng: EpisodeRandom) -> QuadOut: ...
    def step(self, target) -> QuadOut: ...
