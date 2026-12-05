"""Goal guidance and airspeed-scheduled continuous-time deck LQR."""

from hashlib import sha256
from math import acos, isfinite
from typing import Protocol

import torch

from aerodeck.runtime.deck import GRAVITY
from aerodeck.runtime.sim import to_local

from .config import PilotConfig
from .limits import BETA_MAX, LOAD_MAX

DEFAULT_PILOT_CONFIG = PilotConfig()
# P3 and plan-sim §5 hold each brain Goal for one 10 Hz interval.
GOAL_HZ = 10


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


def guidance_rates(a, b, gain):
    """Roll, pitch and forward-speed modal decay rates at each trim point.

    Called at deck registration. Left/right eigenvector participation identifies
    the dominant mode in each of the three LQR states used by guidance.
    """
    closed = (a - b @ gain).double()
    poles, right = torch.linalg.eig(closed)
    left, info = torch.linalg.inv_ex(right)
    participation = (right * left.transpose(-1, -2)).abs()
    roll, pitch, forward_speed = 6, 7, 0  # aerodeck's eight-state local model.
    channels = participation[..., (roll, pitch, forward_speed), :]
    decay = -poles.real
    rates = decay.gather(-1, channels.argmax(-1))
    # Repeated poles can make the modal basis singular. The slowest pole is
    # the conservative decay estimate when a dominant mode cannot be selected.
    slowest = decay.amin(-1, keepdim=True)
    usable = (info == 0) & torch.isfinite(channels).all((-1, -2))
    return torch.where(usable[..., None], rates, slowest).clamp_min(0).to(a.dtype)


class LQRPilot:
    version = "lqr-0.3"

    def __init__(self, cfg=DEFAULT_PILOT_CONFIG, *, max_load=LOAD_MAX, baseline=False):
        if min(cfg.position_time_s, cfg.heading_time_s, cfg.climb_time_s) <= 0 or max_load <= 1:
            raise ValueError("guidance time constants must be positive and max_load must exceed one")
        if not isfinite(cfg.bandwidth_separation) or cfg.bandwidth_separation < 5:
            raise ValueError("guidance bandwidth separation must be at least five")
        self.cfg = cfg
        self.baseline = baseline
        self.max_load = max_load
        self.bank_limit = acos(1 / max_load)  # Coordinated level turn, n = 1/cos(bank), §6.3.
        self.hash = sha256(repr((self.version, cfg, max_load, baseline)).encode()).hexdigest()
        self._goal_xy = self._goal_age = self._goal_turn = self._filtered_turn = None

    def reset(self, mask):
        if self.baseline:
            return
        if self._goal_age is None or self._goal_age.shape != mask.shape or self._goal_age.device != mask.device:
            self._goal_xy = torch.zeros((*mask.shape, 2), dtype=torch.float32, device=mask.device)
            self._goal_age = torch.zeros_like(mask, dtype=torch.int64)
            self._goal_turn = torch.zeros_like(mask, dtype=torch.float32)
            self._filtered_turn = torch.zeros_like(self._goal_turn)
        self._goal_age.masked_fill_(mask, 0)
        self._goal_turn.masked_fill_(mask, 0)
        self._filtered_turn.masked_fill_(mask, 0)

    def _goal_course_rate(self, desired_xy, dt):
        if self._goal_xy is None:
            return 0.0
        old = self._goal_xy
        age = self._goal_age
        hold_ticks = round(1 / (GOAL_HZ * dt))
        fresh = (age == 0) | (desired_xy != old).any(-1)
        paired = fresh & (age == hold_ticks)
        change = torch.atan2(
            old[:, 1] * desired_xy[:, 0] - old[:, 0] * desired_xy[:, 1],
            (old * desired_xy).sum(-1),
        )
        # A zero requested velocity has no course. Only differentiate a pair
        # of adjacent brain Goals, and expire the estimate if the stream stops turning.
        paired = paired & old.ne(0).any(-1) & desired_xy.ne(0).any(-1)
        held = torch.where(fresh | (age >= hold_ticks), 0, self._goal_turn)
        self._goal_turn.copy_(torch.where(paired, change * GOAL_HZ, held))
        self._goal_age.copy_(torch.where(fresh, 1, age + 1))
        self._goal_xy.copy_(desired_xy)
        return self._goal_turn

    def act(self, slots, state, goal):
        if self.baseline:
            return self._baseline(slots, state, goal)
        if not hasattr(slots, "guidance_rates"):
            return self._limit_command(slots.deck, self._baseline(slots, state, goal))

        deck = slots.deck
        local = to_local(state.rigid)
        speeds = slots.trim_speed
        speed = state.speed
        current = schedule(speeds, speed)
        inner_roll, inner_pitch, inner_speed = interpolate(slots.guidance_rates, current).unbind(-1)
        separation = self.cfg.bandwidth_separation
        course_rate = inner_roll / separation
        height_rate = inner_pitch / separation
        along_rate = inner_speed / separation
        cross_rate = course_rate / separation

        displacement = goal[:, :3] - state.pos
        desired_xy = goal[:, 3:5]
        goal_speed = desired_xy.norm(dim=-1)
        tangent = desired_xy / torch.where(goal_speed > 0, goal_speed, 1)[:, None]
        along = (displacement[:, :2] * tangent).sum(-1)[:, None] * tangent
        cross = displacement[:, :2] - along
        desired_xy = desired_xy + along * along_rate[:, None] + cross * cross_rate[:, None]
        horizontal_speed = desired_xy.norm(dim=-1)
        desired_xy = torch.where((horizontal_speed > 0)[:, None], desired_xy, state.vel[:, :2])
        course_delta = torch.atan2(
            state.vel[:, 1] * desired_xy[:, 0] - state.vel[:, 0] * desired_xy[:, 1],
            (state.vel[:, :2] * desired_xy).sum(-1),
        )
        goal_turn = self._goal_course_rate(goal[:, 3:5], slots.pool.dt)
        turn_rate = course_rate * course_delta + goal_turn
        load_fraction = slots.goal_load_fraction
        if load_fraction is not None:
            # The finite difference amplifies alternating 10 Hz requests
            # into bank commands the roll loop cannot follow. Filter the
            # feedforward at the outer course bandwidth and budget the
            # combined rate against the remaining sideslip and lift.
            if self._filtered_turn is not None:
                blend = -torch.expm1(-course_rate * slots.pool.dt)
                self._filtered_turn.copy_(torch.lerp(self._filtered_turn, goal_turn, blend))
                turn_rate = course_rate * course_delta + self._filtered_turn
            min_speed = slots.trim_speed[:, 0]
            reserve = load_fraction * ((speed / min_speed).square().clamp(1, self.max_load) - 1)
            turn_limit = GRAVITY * (reserve * (2 + reserve)).sqrt() / speed.clamp_min(min_speed)
            slip_limit = course_rate * load_fraction * (BETA_MAX - state.beta.abs()).clamp_min(0)
            turn_limit = turn_limit.minimum(slip_limit)
            turn_rate = turn_rate.clamp(-turn_limit, turn_limit)
        bank = torch.atan(state.vel[:, :2].norm(dim=-1) * turn_rate / GRAVITY)
        climb = slots.best_climb_rate.nan_to_num(nan=0.0).clamp_min(0).minimum(speeds[:, -1])
        desired_z = (goal[:, 5] + displacement[:, 2] * height_rate).clamp(-climb, climb)

        # Level-turn lift scales with V². Keep equivalent level speed within
        # the trim interval, subject to the structural load bound (§6.3).
        min_speed, max_speed = speeds[:, 0], speeds[:, -1]
        max_bank_load = (speed / min_speed).square().clamp(1, self.max_load)
        bank_limit = max_bank_load.reciprocal().acos()
        turn_load = bank.clamp(-self.bank_limit, self.bank_limit).cos().reciprocal()
        turn_speed = min_speed * turn_load.sqrt()
        target_speed = torch.hypot(horizontal_speed, desired_z).maximum(turn_speed).minimum(max_speed)
        target = schedule(speeds, target_speed)
        reference = interpolate(slots.trim_state, target)
        trim_bank = reference[:, 6]
        phi = (trim_bank + bank.clamp(-bank_limit, bank_limit)).clamp(-self.bank_limit, self.bank_limit)
        gamma = (desired_z / target_speed).clamp(-1, 1).asin()
        theta = reference[:, 7] + gamma
        # Euler kinematics at constant roll and pitch, with coordinated yaw rate.
        yaw_rate = GRAVITY * (phi - trim_bank).tan() / speed.clamp_min(min_speed)
        p = -yaw_rate * theta.sin()
        q = yaw_rate * phi.sin() * theta.cos()
        r = yaw_rate * phi.cos() * theta.cos()
        reference = torch.cat((reference[:, :3], torch.stack((p, q, r, phi, theta), -1)), -1)
        gain = interpolate(slots.gain, current)
        feedforward = interpolate(slots.trim_controls, target)
        command = feedforward - (gain * (local - reference)[:, None, :]).sum(-1)
        return self._limit_command(deck, command)

    @staticmethod
    def _limit_command(deck, command):
        surfaces = command[:, :-1].clamp(-deck.deflection_max, deck.deflection_max) * deck.mask
        throttle_axis = deck._power_interp.axes[1]
        throttle = command[:, -1:].clamp(throttle_axis[0], throttle_axis[-1])
        return torch.cat((surfaces, throttle), -1)

    def _baseline(self, slots, state, goal):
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
