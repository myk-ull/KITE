"""TrackingExpert proxy with an estimate-space velocity response."""

from dataclasses import dataclass
from hashlib import sha256
from math import expm1, inf
from typing import Literal

import torch

from .model import QuadOut


@dataclass(frozen=True)
class StubQuadConfig:
    # fit/stub_tau.py, seed 0, 190/192 completed episodes. Medians in seconds.
    tau_v: float = 0.3421  # x/y pooled, p10–p90 0.3297–0.3502 s.
    dt: float = 0.01  # MLP #2, plan-sim §5.
    tau_v_z: float | None = 0.2762  # p10–p90 0.2427–0.3226 s. None uses tau_v.
    scale_source: Literal["prior", "flight"] = "prior"
    scale_sigma: float = 0.03  # cfsim/params.py est_vel_scale, Flow-deck prior.
    scale_clip: float = 0.08  # cfsim/params.py est_vel_scale, symmetric error clip.
    # OPEN until flight-card-mlp2 Block A: plan-quad §1.12 landing ratios, scale = 1 / k.
    # The flight option samples uniformly over these provisional endpoints.
    flight_scale_min: float = 1 / 2.25
    flight_scale_max: float = 1 / 1.24


class StubQuad:
    version = "stub-0.2"

    def __init__(self, params: StubQuadConfig, n: int, device):
        tau_z = params.tau_v if params.tau_v_z is None else params.tau_v_z
        if not (0 < params.tau_v < inf and 0 < tau_z < inf and 0 < params.dt < inf):
            raise ValueError("quad lags and timestep must be positive and finite")
        if params.scale_source not in ("prior", "flight"):
            raise ValueError("quad scale source must be 'prior' or 'flight'")
        # The velocity conversion requires a strictly positive scale.
        if not (0 <= params.scale_sigma < inf and 0 <= params.scale_clip < 1):
            raise ValueError("quad prior requires a finite nonnegative sigma and a clip in [0, 1)")
        if not 0 < params.flight_scale_min <= params.flight_scale_max < inf:
            raise ValueError("quad flight scale bounds must be positive, ordered and finite")
        self.hash = sha256(repr(params).encode()).hexdigest()
        lag_xy = -expm1(-params.dt / params.tau_v)
        lag_z = -expm1(-params.dt / tau_z)
        self.lag = torch.tensor((lag_xy, lag_xy, lag_z), dtype=torch.float32, device=device)
        self.params = params
        zero = torch.zeros((n, 3), dtype=torch.float32, device=device)
        self.out = QuadOut(zero, zero, zero, zero, torch.zeros(n, dtype=torch.int64, device=device))
        self.scale = torch.ones_like(zero)

    def reset(self, mask, start_pos, start_vel, rng):
        params = self.params
        if params.scale_source == "prior":
            error = rng.normal(1) * params.scale_sigma
            xy_scale = 1 + error.clamp(-params.scale_clip, params.scale_clip)
        else:
            xy_scale = params.flight_scale_min + (params.flight_scale_max - params.flight_scale_min) * rng.uniform(1)
        # cfsim/estimator.py applies the Flow-deck scale to x/y. Vertical velocity keeps unit scale.
        scale = torch.cat((xy_scale.expand(-1, 2), torch.ones_like(xy_scale)), dim=-1)
        xy_offset = rng.normal(2) * 0.033  # Stage 0 measure_takeoff_offset, plan-sim §7.3.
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
        est_vel = o.est_vel + self.lag * (command - o.est_vel)
        truth_vel = est_vel / self.scale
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
