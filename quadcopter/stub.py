"""TrackingExpert proxy with integrated velocity-estimate drift."""

from dataclasses import dataclass
from hashlib import sha256
from math import expm1

import torch

from .model import QuadOut


@dataclass(frozen=True)
class StubQuadConfig:
    tau_v: float = 0.15  # OPEN: from one cfsim TrackingExpert run.
    dt: float = 0.01  # MLP #2, plan-sim §5.


class StubQuad:
    version = "stub-0.1"

    def __init__(self, params: StubQuadConfig, n: int, device):
        if params.tau_v <= 0 or params.dt <= 0:
            raise ValueError("quad lag and timestep must be positive")
        self.hash = sha256(repr(params).encode()).hexdigest()
        self.lag = -expm1(-params.dt / params.tau_v)
        self.params = params
        zero = torch.zeros((n, 3), dtype=torch.float32, device=device)
        self.out = QuadOut(zero, zero, zero, zero, torch.zeros(n, dtype=torch.int64, device=device))
        self.scale = torch.ones_like(zero)

    def reset(self, mask, start_pos, start_vel, rng):
        # Stage 0: per-axis U(-8%, +8%) velocity scale, 0.033 m horizontal start sigma.
        scale = 1 + 0.08 * (2 * rng.uniform(3) - 1)
        xy_offset = rng.normal(2) * 0.033
        offset = torch.cat((xy_offset, torch.zeros_like(xy_offset[:, :1])), dim=-1)
        mask = mask[:, None]
        self.scale = torch.where(mask, scale, self.scale)
        self.out = QuadOut(
            torch.where(mask, start_pos, self.out.truth_pos),
            torch.where(mask, start_vel, self.out.truth_vel),
            torch.where(mask, start_pos + offset, self.out.est_pos),
            torch.where(mask, start_vel * self.scale, self.out.est_vel),
            self.out.status,
        )
        return self.out

    def step(self, target, active=None):
        o = self.out
        # TrackingExpert, plan-sim §7.3: gain 2/s and ±1.1 m/s per axis.
        command = (2.0 * (target[:, :3] - o.est_pos) + target[:, 3:]).clamp(-1.1, 1.1)
        truth_vel = o.truth_vel + self.lag * (command - o.truth_vel)
        est_vel = truth_vel * self.scale
        truth_pos = o.truth_pos + truth_vel * self.params.dt
        est_pos = o.est_pos + est_vel * self.params.dt
        if active is not None:
            mask = active[:, None]
            truth_pos = torch.where(mask, truth_pos, o.truth_pos)
            truth_vel = torch.where(mask, truth_vel, o.truth_vel)
            est_pos = torch.where(mask, est_pos, o.est_pos)
            est_vel = torch.where(mask, est_vel, o.est_vel)
        self.out = QuadOut(truth_pos, truth_vel, est_pos, est_vel, o.status)
        return self.out
