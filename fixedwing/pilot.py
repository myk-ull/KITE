"""Goal guidance and airspeed-scheduled continuous-time deck LQR."""

from hashlib import sha256
from math import acos
from typing import Protocol

import torch

from aerodeck.runtime.deck import GRAVITY
from aerodeck.runtime.sim import to_local

from .config import PilotConfig
from .limits import LOAD_MAX

DEFAULT_PILOT_CONFIG = PilotConfig()


class Pilot(Protocol):
    version: str
    hash: str

    def reset(self, mask): ...
    def act(self, slots, state, goal) -> torch.Tensor: ...


def schedule(speeds, at):
    """Return the two adjacent trim indices and the interpolation weight."""
    at = at.clamp(speeds[:, 0], speeds[:, -1])
    upper = (at[:, None] >= speeds).sum(-1).clamp(1, speeds.shape[1] - 1)
    lower = upper - 1
    lo, hi = indexed(speeds, lower), indexed(speeds, upper)
    width = hi - lo
    return lower, upper, (at - lo) / torch.where(width > 0, width, 1)


def indexed(value, index):
    shape = (len(value), 1, *value.shape[2:])
    return value.gather(1, index.view(len(value), 1, *((1,) * (value.ndim - 2))).expand(shape)).squeeze(1)


def interpolate(value, selection):
    lo, hi, weight = selection
    return torch.lerp(indexed(value, lo), indexed(value, hi), weight.reshape(len(value), *((1,) * (value.ndim - 2))))


class LQRPilot:
    version = "lqr-0.1"

    def __init__(self, cfg=DEFAULT_PILOT_CONFIG, *, max_load=LOAD_MAX):
        if min(cfg.position_time_s, cfg.heading_time_s, cfg.climb_time_s) <= 0 or max_load <= 1:
            raise ValueError("guidance time constants must be positive and max_load must exceed one")
        self.cfg = cfg
        self.bank_limit = acos(1 / max_load)  # Coordinated level turn, n = 1/cos(bank), §6.3.
        self.hash = sha256(repr((cfg, max_load)).encode()).hexdigest()

    def reset(self, mask):
        pass

    def act(self, slots, state, goal):
        local = to_local(state.rigid)
        speed = state.speed
        speeds = slots.trim_speed

        displacement = goal[:, :3] - state.pos
        desired_xy = goal[:, 3:5] + displacement[:, :2] / self.cfg.position_time_s
        desired_horizontal_speed = desired_xy.norm(dim=-1)
        # Continue along the current track at a stationary Goal with zero position error.
        desired_xy = torch.where((desired_horizontal_speed > 0)[:, None], desired_xy, state.vel[:, :2])
        course_delta = torch.atan2(
            state.vel[:, 1] * desired_xy[:, 0] - state.vel[:, 0] * desired_xy[:, 1],
            (state.vel[:, :2] * desired_xy).sum(-1),
        )
        bank = torch.atan(speed * course_delta / (GRAVITY * self.cfg.heading_time_s))
        desired_z = goal[:, 5] + displacement[:, 2] / self.cfg.climb_time_s

        # The command is feasible only inside this airframe's trimmed speed range.
        requested_speed = torch.hypot(desired_horizontal_speed, desired_z).clamp(speeds[:, 0], speeds[:, -1])
        # Bound the flight-path angle by the deck's positive excess-power climb estimate.
        climb = slots.best_climb_rate.clamp_min(0)
        gamma = torch.atan2(desired_z.clamp(-climb, climb), requested_speed)
        reference = interpolate(slots.trim_state, schedule(speeds, requested_speed))
        phi = (reference[:, 6] + bank).clamp(-self.bank_limit, self.bank_limit)
        attitude = torch.stack((phi, reference[:, 7] + gamma), -1)
        reference = torch.cat((reference[:, :6], attitude), -1)
        current_trim = schedule(speeds, speed)
        gain = interpolate(slots.gain, current_trim)
        feedforward = interpolate(slots.trim_controls, current_trim)
        # Fixed reduction dimension gives the same arithmetic for any batch size.
        return feedforward - (gain * (local - reference)[:, None, :]).sum(-1)
