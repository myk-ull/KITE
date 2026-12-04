"""Quaternion, fourth-order Runge–Kutta reference flight dynamics."""

from dataclasses import dataclass
import math

import torch

from .deck import GRAVITY, RHO0
from .dynamics import matvec, rigid_body

# Project choices: small attitude steps probe local feedback and permit
# comparison of the true and predicted models with the same scripted inputs.
STEP_ANGLE = math.radians(3)
STEP_START = 0.5
STEP_END = 2.0
PITCH_SCRIPT_START = 8.0
PITCH_SCRIPT_END = 12.0
ROLL_SCRIPT_START = 17.0
ROLL_SCRIPT_END = 21.0
STEP_DURATION = 6.0
# Project choice: 50 Hz command/servo sampling and RK4 integration.
DEFAULT_DT = 0.02
# Project choices: recovery tolerances after the command is removed.
STEP_ANGLE_TOL = math.radians(1)
STEP_SPEED_FRAC_TOL = 0.05
STEP_RATE_TOL = math.radians(6)
# Project choice: require a signed response during the pulse in both axes,
# so a controller ignoring its command cannot pass by remaining at trim.
STEP_TRACKING_FRACTION = 0.20


@dataclass
class Simulation:
    final: torch.Tensor
    outside: torch.Tensor
    finite: torch.Tensor
    history: torch.Tensor | None
    times: torch.Tensor | None


def quaternion_from_roll_pitch(roll, pitch):
    cr, sr = (roll / 2).cos(), (roll / 2).sin()
    cp, sp = (pitch / 2).cos(), (pitch / 2).sin()
    return torch.stack((cr * cp, sr * cp, cr * sp, -sr * sp), dim=-1)


def roll_pitch(quaternion):
    w, x, y, z = quaternion.unbind(-1)
    roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x.square() + y.square()))
    # Clamp only the inverse-trig input for unit-norm roundoff.
    pitch = (2 * (w * y - x * z)).clamp(-1, 1).asin()
    return torch.stack((roll, pitch), dim=-1)


def quat_rotate(quaternion, vector):
    w, xyz = quaternion[..., :1], quaternion[..., 1:]
    t = 2 * torch.linalg.cross(xyz, vector)
    return vector + w * t + torch.linalg.cross(xyz, t)


def _unit(quaternion):
    return quaternion / torch.linalg.vector_norm(quaternion, dim=-1, keepdim=True)


def _from_local(state):
    velocity, rates = state[..., :3], state[..., 3:6]
    q = quaternion_from_roll_pitch(state[..., 6], state[..., 7])
    return torch.cat((torch.zeros_like(velocity), velocity, q, rates), dim=-1)


def to_local(state):
    return torch.cat((state[..., 3:6], state[..., 10:13], roll_pitch(state[..., 6:10])), dim=-1)


def _derivative(deck, state, controls, rho):
    velocity, q, rates = state[..., 3:6], _unit(state[..., 6:10]), state[..., 10:13]
    position_dot = quat_rotate(q, velocity)
    g_ned = torch.stack((torch.zeros_like(q[..., 0]), torch.zeros_like(q[..., 0]),
                         torch.full_like(q[..., 0], GRAVITY)), dim=-1)
    q_conjugate = torch.cat((q[..., :1], -q[..., 1:]), dim=-1)
    gravity = quat_rotate(q_conjugate, g_ned)
    velocity_dot, rates_dot, outside = rigid_body(deck, velocity, rates, gravity, controls, rho)
    xyz = q[..., 1:]
    q_dot = 0.5 * torch.cat((-(xyz * rates).sum(-1, keepdim=True),
                             q[..., :1] * rates + torch.linalg.cross(xyz, rates)), dim=-1)
    return torch.cat((position_dot, velocity_dot, q_dot, rates_dot), dim=-1), outside


def rk4(deck, state, controls, dt, rho=RHO0):
    k1, o1 = _derivative(deck, state, controls, rho)
    k2, o2 = _derivative(deck, state + dt / 2 * k1, controls, rho)
    k3, o3 = _derivative(deck, state + dt / 2 * k2, controls, rho)
    k4, o4 = _derivative(deck, state + dt * k3, controls, rho)
    next_state = state + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    orientation = _unit(next_state[..., 6:10])
    return torch.cat((next_state[..., :6], orientation, next_state[..., 10:]), -1), o1 | o2 | o3 | o4


def _command(reference, time_s, script):
    command = reference.clone()
    if STEP_START <= time_s < STEP_END:
        command[..., 6:] += STEP_ANGLE
    if script == "maneuver":
        if PITCH_SCRIPT_START <= time_s < PITCH_SCRIPT_END:
            command[..., 7] -= STEP_ANGLE
        if ROLL_SCRIPT_START <= time_s < ROLL_SCRIPT_END:
            command[..., 6] -= STEP_ANGLE
    return command


def fly(deck, x_trim, u_trim, gain, *, duration, dt=DEFAULT_DT, script="step",
        record_every=0, rho=RHO0):
    """Fly a shared reference and gain, allowing several speeds per design."""
    if duration <= 0 or dt <= 0:
        raise ValueError("duration and dt must be positive")
    if script not in ("step", "maneuver"):
        raise ValueError(f"unknown reference flight script {script!r}")
    steps = math.ceil(duration / dt)
    dt = duration / steps
    rigid = _from_local(x_trim)
    case_ndim = x_trim.ndim - 1
    outside = torch.zeros_like(x_trim[..., 0], dtype=torch.bool)
    finite = torch.isfinite(rigid).all(-1) & torch.isfinite(gain).all((-1, -2))
    limits = deck.broadcast(deck.deflection_max, case_ndim)
    mask = deck.broadcast(deck.mask, case_ndim)
    t_grid = deck._power_interp.axes[1]
    actual = u_trim[..., :-1]
    rate = deck.actuators.get("rate_rad_s", torch.full_like(deck.deflection_max, torch.inf))
    lag = deck.actuators.get("lag_s", torch.zeros_like(deck.deflection_max))
    rate = deck.broadcast(torch.where(torch.isfinite(rate), rate, torch.inf), case_ndim)
    lag = deck.broadcast(lag, case_ndim)
    # Manufacturer lag may be missing; use the measured transit-rate constraint
    # in that case, with a zero-delay command as a project model choice.
    lag_fraction = torch.where(lag > 0, -torch.expm1(-dt / lag), 1)
    trajectory = [rigid] if record_every else None
    time_samples = [0.] if record_every else None

    for i in range(steps):
        target = _command(x_trim, i * dt, script)
        requested = u_trim - matvec(gain, to_local(rigid) - target)
        requested = torch.where(torch.isfinite(requested), requested, u_trim)
        surfaces = requested[..., :-1].clamp(-limits, limits) * mask
        actual = actual + ((surfaces - actual) * lag_fraction).clamp(-rate * dt, rate * dt)
        inputs = torch.cat((actual, requested[..., -1:].clamp(t_grid[0], t_grid[-1])), -1)
        updated, invalid = rk4(deck, rigid, inputs, dt, rho)
        update_finite = torch.isfinite(updated).all(-1)
        rigid = torch.where(update_finite[..., None], updated, rigid)
        outside = outside | invalid
        finite = finite & update_finite
        if record_every and ((i + 1) % record_every == 0 or i + 1 == steps):
            trajectory.append(rigid)
            time_samples.append((i + 1) * dt)

    return Simulation(rigid, outside, finite,
                      torch.stack(trajectory) if trajectory is not None else None,
                      rigid.new_tensor(time_samples) if time_samples is not None else None)


def step_test(deck, x_trim, u_trim, gain, rho=RHO0, *, return_outside=False):
    """Return per-speed pass flags and optionally the corresponding grid exits."""
    # Project choice: examine the response at 10 Hz over the command pulse.
    result = fly(deck, x_trim, u_trim, gain, duration=STEP_DURATION, rho=rho,
                 record_every=max(1, round(0.1 / DEFAULT_DT)))
    attitude = roll_pitch(result.history[..., 6:10]) - x_trim[..., 6:]
    active = (result.times >= STEP_START) & (result.times <= STEP_END)
    in_pulse = active.reshape(len(active), *(1,) * (attitude.ndim - 1))
    peak = torch.where(in_pulse, attitude, -torch.inf).amax(0)
    tracked = (peak >= STEP_ANGLE * STEP_TRACKING_FRACTION).all(-1)
    final = to_local(result.final)
    errors = (final - x_trim).abs()
    settled = ((errors[..., :3].norm(dim=-1) <= STEP_SPEED_FRAC_TOL * x_trim[..., :3].norm(dim=-1))
               & (errors[..., 3:6].amax(-1) <= STEP_RATE_TOL)
               & (errors[..., 6:].amax(-1) <= STEP_ANGLE_TOL))
    passed = result.finite & ~result.outside & tracked & settled
    return (passed, result.outside) if return_outside else passed
