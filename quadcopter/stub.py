"""TrackingExpert proxy with an estimate-space velocity response."""

from dataclasses import dataclass
from hashlib import sha256
from math import expm1, inf
from typing import Literal

import torch

from .model import QuadOut
from .plant import GRAVITY, _U16_MAX, PlantParams, hover_thrust_u16

_BAT_V_FIXED = 3.8  # external/cfsim/cfsim/params.py bat_v_fixed with the battery model off.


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
    version = "stub-0.3"
    telemetry_source = "stub"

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
        self.scale = torch.ones_like(zero)
        self._takeoff_pos = zero
        self._vbat = zero.new_full((n, 1), _BAT_V_FIXED)
        self._hover_thrust = hover_thrust_u16(PlantParams.nominal(device=device))
        self._hover_action = torch.cat((zero, self._hover_thrust.expand(n, 1)), dim=1)
        self.out = QuadOut(
            zero, zero, zero, zero, torch.zeros(n, dtype=torch.int64, device=device),
            telemetry=self._telemetry(zero, zero, zero, zero), last_action=self._hover_action,
            sample_age=zero.new_zeros((n,)), telemetry_source=self.telemetry_source,
        )

    def _telemetry(self, pos, vel, rpy, gyro):
        return torch.cat((pos - self._takeoff_pos, vel, rpy, gyro, self._vbat), dim=1)

    def reset(self, mask, start_pos, start_vel, rng):
        params = self.params
        o = self.out
        if params.scale_source == "prior":
            error = rng.normal(1).to(self.scale) * params.scale_sigma
            xy_scale = 1 + error.clamp(-params.scale_clip, params.scale_clip)
        else:
            draw = rng.uniform(1).to(self.scale)
            xy_scale = params.flight_scale_min + (params.flight_scale_max - params.flight_scale_min) * draw
        # cfsim/estimator.py applies the Flow-deck scale to x/y. Vertical velocity keeps unit scale.
        scale = torch.cat((xy_scale.expand(-1, 2), torch.ones_like(xy_scale)), dim=-1)
        xy_offset = rng.normal(2).to(self.scale) * 0.033  # Stage 0 measure_takeoff_offset, plan-sim §7.3.
        offset = torch.cat((xy_offset, torch.zeros_like(xy_offset[:, :1])), dim=-1)
        rows = torch.as_tensor(mask, dtype=torch.bool, device=self.scale.device).reshape(-1, 1)
        start_pos = torch.as_tensor(start_pos, dtype=torch.float32, device=self.scale.device)
        start_vel = torch.as_tensor(start_vel, dtype=torch.float32, device=self.scale.device)
        self.scale = torch.where(rows, scale, self.scale)
        self._takeoff_pos = torch.where(rows, start_pos, self._takeoff_pos)
        pos, vel = start_pos + offset, start_vel * self.scale
        level = torch.zeros_like(self.scale)
        self.out = QuadOut(
            torch.where(rows, start_pos, o.truth_pos),
            torch.where(rows, start_vel, o.truth_vel),
            torch.where(rows, pos, o.est_pos),
            torch.where(rows, vel, o.est_vel),
            o.status,
            telemetry=torch.where(rows, self._telemetry(pos, vel, level, level), o.telemetry),
            last_action=torch.where(rows, self._hover_action, o.last_action),
            sample_age=o.sample_age,
            telemetry_source=self.telemetry_source,
        )
        return self.out

    def step(self, target, active=None):
        o = self.out
        target = torch.as_tensor(target, dtype=torch.float32, device=self.scale.device)
        dt = self.params.dt
        # TrackingExpert, plan-sim §7.3: gain 2/s and ±1.1 m/s per axis.
        command = (2.0 * (target[:, :3] - o.est_pos) + target[:, 3:]).clamp(-1.1, 1.1)
        delta_vel = self.lag * (command - o.est_vel)
        est_vel = o.est_vel + delta_vel
        truth_vel = est_vel / self.scale
        truth_pos = o.truth_pos + truth_vel * dt
        est_pos = o.est_pos + est_vel * dt

        # Resolve the commanded acceleration in room axes, with yaw held at zero
        # (external/cfsim/runtime/expert.py yaw_target). Gravity sets the tilt scale.
        ax, ay, az = (delta_vel / (self.scale * dt)).unbind(dim=1)
        roll = (-ay / GRAVITY).atan()
        pitch = (ax / GRAVITY).atan()
        rpy = torch.stack((roll, -pitch, torch.zeros_like(roll)), dim=1).rad2deg()
        # Convert Euler angle differences to FLU body rates with zero yaw rate.
        roll_rate, legacy_pitch_rate, _ = ((rpy - o.est_rpy) / dt).unbind(dim=1)
        cos_roll = roll.cos()
        gyro = torch.stack((roll_rate, -cos_roll * legacy_pitch_rate, roll.sin() * legacy_pitch_rate), dim=1)
        telemetry = self._telemetry(o.est_pos, o.est_vel, rpy, gyro)

        # cfsim's battery-compensated linear thrust map. Project thrust onto room z.
        thrust = self._hover_thrust * (1.0 + az / GRAVITY) / (cos_roll * pitch.cos())
        # cflib send_setpoint thrust range. The runner's raw action keeps fractional u16 units.
        thrust = thrust.clamp(0.0, _U16_MAX)
        action = torch.stack((rpy[:, 0], -rpy[:, 1], rpy[:, 2], thrust), dim=1)
        if active is not None:
            mask = torch.as_tensor(active, dtype=torch.bool, device=self.scale.device).reshape(-1, 1)
            truth_pos = torch.where(mask, truth_pos, o.truth_pos)
            truth_vel = torch.where(mask, truth_vel, o.truth_vel)
            est_pos = torch.where(mask, est_pos, o.est_pos)
            est_vel = torch.where(mask, est_vel, o.est_vel)
            telemetry = torch.where(mask, telemetry, o.telemetry)
            action = torch.where(mask, action, o.last_action)
        self.out = QuadOut(
            truth_pos, truth_vel, est_pos, est_vel, o.status,
            telemetry=telemetry, last_action=action, sample_age=o.sample_age, telemetry_source=self.telemetry_source,
        )
        return self.out
