"""Reduced 100 Hz quad plant in room metres, with body axes forward, left, up."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from math import cos, log, pi, radians, tau

import torch

from .model import EpisodeRandom

DT = 0.01  # MLP #2's control period, docs/plan-sim.md §5.
GRAVITY = 9.81  # cfsim params.py, research.md §9.
# cflib uint16 packing and firmware 2026.08 crtp_commander_rpyt.c / platform_defaults_cf2.h.
_U16_MAX = 65535
_MIN_THRUST = 1000
_MAX_THRUST = 60000
_COLLECTIVE_N_PER_U16 = 4 * 0.12 / _U16_MAX  # Four motors, 0.12 N per motor.
# deploy/safety.py SafetyConfig.max_tilt_deg, docs/plan-sim.md §10.2.
_CRASH_TILT_COS = cos(radians(45.0))

OK, CRASH_FLOOR, CRASH_TILT, NONFINITE = range(4)

# cfsim compare/out/metrics.json, matched/ours pitch +10° and yaw-rate +60°.
# Divide the measured 10–90% rise by each model's unit-time-constant rise.
# For two equal poles the crossings of 1 - (1 + t) exp(-t) are 0.531812 and 3.889720.
_RP_TAU = 0.3199437943157841 / (3.889720 - 0.531812)
_YAW_TAU = 0.4533362544775841 / log(9.0)
_ATTITUDE_SOURCE = "external/cfsim/compare/out/metrics.json, matched/ours sp_pitch_p10 and sp_yawrate_p60"
_PARAMS_SOURCE = "external/cfsim/cfsim/params.py PARAM_NOMINAL and PARAM_RAND"
_DRAFTS_SOURCE = "external/cfsim/cfsim/drafts.py DraftField, research.md §7 (cfsim assumption)"

# Nominal value, units, source, episode distribution. Research references are to cfsim docs/research.md.
_PARAM_SPECS = {
    "mass": (0.0306, "kg", f"{_PARAMS_SOURCE}, §1.1 Bitcraze 2.1+ with Flow deck",
             ("uniform", 0.0295, 0.0320)),
    "thrust_scale": (1.0, "1", f"{_PARAMS_SOURCE}, §1.4/§9 thrust-stand map scale",
                     ("multiply", 0.9, 1.1)),
    "tau_up": (0.07, "s", f"{_PARAMS_SOURCE}, §1.5 ESCH24/CFW/RLT rotor lag applied to collective force",
               ("uniform", 0.045, 0.12)),
    "tau_down": (0.09, "s", f"{_PARAMS_SOURCE}, §1.5 ESCH24/CFW/RLT rotor lag applied to collective force",
                 ("uniform", 0.06, 0.25)),
    "drag_x": (0.01351483, "N/(m/s)", f"{_PARAMS_SOURCE}, §1.6 Crazyflow P250 body drag",
               ("multiply", 0.6, 1.4)),
    "drag_y": (0.01351483, "N/(m/s)", f"{_PARAMS_SOURCE}, §1.6 Crazyflow P250 body drag",
               ("multiply", 0.6, 1.4)),
    "drag_z": (0.01677452, "N/(m/s)", f"{_PARAMS_SOURCE}, §1.6 Crazyflow P250 body drag",
               ("multiply", 0.6, 1.4)),
    # Time scale of a fixed-stiffness second-order response is proportional to sqrt(inertia).
    "tau_roll": (_RP_TAU, "s", f"{_ATTITUDE_SOURCE}; Ixx spread from {_PARAMS_SOURCE}, §1.3 Förster",
                 ("sqrt_multiply", 0.8, 1.2)),
    "tau_pitch": (_RP_TAU, "s", f"{_ATTITUDE_SOURCE}; Iyy spread from {_PARAMS_SOURCE}, §1.3 Förster",
                  ("sqrt_multiply", 0.8, 1.2)),
    # For the fixed-gain first-order yaw-rate response the time constant scales with Izz.
    "tau_yaw": (_YAW_TAU, "s", f"{_ATTITUDE_SOURCE}; Izz spread from {_PARAMS_SOURCE}, §1.3 Förster",
                ("multiply", 0.8, 1.2)),
    "draft_sigma_h": (0.05, "m/s", _DRAFTS_SOURCE, ("uniform", 0.0, 0.15)),
    "draft_tau": (3.0, "s", _DRAFTS_SOURCE, ("uniform", 1.0, 10.0)),
}

# Optional global calibrations. Leaving these unset preserves the nominal v1 response.
_FIT_FIELDS = {
    "attitude_damping": "Damping ratio of the second-order roll/pitch response (docs/plan-quad.md §5)",
    "thrust_gain": "Collective force slope relative to firmware's battery-compensated map",
    "thrust_trim": "Collective force offset at hover, in units of the quad's weight",
}


@dataclass(frozen=True)
class PlantParams:
    """Per-environment float32 tensors of shape (N,). Positive mass and time constants are required.

    A singleton parameter row can be broadcast across a batch. Replace tensor fields to fit
    them through a rollout. Set the response order and delay before constructing the plant.
    """

    mass: torch.Tensor
    thrust_scale: torch.Tensor
    tau_up: torch.Tensor
    tau_down: torch.Tensor
    drag_x: torch.Tensor
    drag_y: torch.Tensor
    drag_z: torch.Tensor
    tau_roll: torch.Tensor
    tau_pitch: torch.Tensor
    tau_yaw: torch.Tensor
    draft_sigma_h: torch.Tensor
    draft_tau: torch.Tensor
    attitude_order: int = 2
    # The matched cfsim response is seeded from the observed rise; nominal uplink
    # transit (~2 ms in docs/plan-quad.md §1.6) rounds to zero whole 100 Hz ticks.
    attitude_delay_ticks: int = 0
    drafts_enabled: bool = False  # J4 brief. Each environment represents one room.
    metadata: dict = field(default_factory=dict, compare=False, repr=False)
    attitude_damping: torch.Tensor | None = None
    thrust_gain: torch.Tensor | None = None
    thrust_trim: torch.Tensor | None = None
    thrust_lag_on_speed: bool = False

    @classmethod
    def nominal(cls, n: int = 1, device="cpu") -> PlantParams:
        return cls(**{
            name: torch.full((n,), spec[0], dtype=torch.float32, device=device)
            for name, spec in _PARAM_SPECS.items()
        })

    def for_batch(self, n: int, device) -> PlantParams:
        updates = {}
        for name in (*_PARAM_SPECS, *_FIT_FIELDS):
            value = getattr(self, name)
            if value is None:
                continue
            if value.shape not in ((1,), (n,)):
                raise ValueError(f"{name} must have shape (1,) or ({n},)")
            updates[name] = value.to(device=device, dtype=torch.float32).expand(n)
        return replace(self, **updates)

    def sample(self, rng: EpisodeRandom) -> PlantParams:
        """Sample cfsim absolute ranges and multiplicative spreads around these parameters."""
        names = tuple(name for name in _PARAM_SPECS if self.drafts_enabled or not name.startswith("draft_"))
        draws = rng.uniform(len(names)).to(self.mass).unbind(-1)
        sampled = {}
        for name, u in zip(names, draws):
            kind, lo, hi = _PARAM_SPECS[name][3]
            value = lo + (hi - lo) * u
            if kind == "sqrt_multiply":
                value = value.sqrt()
            if kind != "uniform":
                value = value * getattr(self, name)
            sampled[name] = value
        return replace(self, **sampled)

    def save(self, path, *, source_sha256: dict[str, str], made_by: str) -> None:
        """Write a weights-only-loadable checkpoint with JSON-compatible provenance."""
        description = {
            name: {"nominal": nominal, "units": units, "source": source, "episode_distribution": list(distribution)}
            for name, (nominal, units, source, distribution) in _PARAM_SPECS.items()
        }
        description.update({
            "attitude_order": {
                "description": "First- or second-order roll/pitch response; unset damping uses equal real poles",
                "source": "Reduced response model in docs/plan-quad.md §5, seeded from cfsim matched step data",
            },
            "attitude_delay_ticks": {
                "description": "Whole 100 Hz ticks of roll/pitch setpoint delay",
                "source": "docs/plan-quad.md §1.6/§5; nominal transit rounds to zero ticks",
            },
            "drafts_enabled": {"description": "Enable spatially uniform OU drafts", "source": "J4 brief"},
            "thrust_lag_on_speed": {
                "description": "Apply the collective lag to sqrt(force) instead of force",
                "source": "external/cfsim/cfsim/dynamics.py rotor lag on sqrt(thrust)",
            },
        })
        description.update({
            name: {"description": field_doc, "source": made_by}
            for name, field_doc in _FIT_FIELDS.items() if getattr(self, name) is not None
        })
        metadata = {"source_sha256": source_sha256, "made_by": made_by, "fields": description}
        values = {
            name: value.detach().cpu().contiguous().clone()
            for name in (*_PARAM_SPECS, *_FIT_FIELDS) if (value := getattr(self, name)) is not None
        }
        config = {
            "attitude_order": self.attitude_order,
            "attitude_delay_ticks": self.attitude_delay_ticks,
            "drafts_enabled": self.drafts_enabled,
            "thrust_lag_on_speed": self.thrust_lag_on_speed,
        }
        torch.save({"format": 1, "tensors": values, "config": config, "metadata": metadata}, path)

    @classmethod
    def load(cls, path, device="cpu") -> PlantParams:
        model = torch.load(path, map_location=device, weights_only=True)
        if model["format"] != 1:
            raise ValueError(f"unsupported plant format {model['format']}")
        return cls(**model["tensors"], **model["config"], metadata=model["metadata"])


@dataclass(frozen=True)
class PlantState:
    """Room position and velocity, ZYX Euler angles, body rates, status, and collective force."""

    pos: torch.Tensor
    vel: torch.Tensor
    rpy: torch.Tensor  # rad, pitch positive nose down.
    omega: torch.Tensor  # rad/s in body axes.
    status: torch.Tensor  # int64, codes above. Terminal until reset.
    thrust: torch.Tensor | None = None  # N of collective force.


def _decode_thrust(thrust: torch.Tensor) -> torch.Tensor:
    # cfsim radio.uplink_send packs the unsigned integer before firmware.decode_packet.
    raw = thrust.clamp(0, _U16_MAX).trunc()
    return torch.where(raw < _MIN_THRUST, 0.0, raw.clamp_max(_MAX_THRUST))


def decode_rpyt(action: torch.Tensor) -> torch.Tensor:
    """Convert finite send_setpoint rows to FLU radians, radians/s, and decoded thrust u16.

    The air spawn starts with the thrust lock released, following cfsim.core.init_state.
    """
    # cflib negates pitch on the wire; firmware pitch is legacy (-theta). The two signs
    # cancel when the setpoint is expressed in standard FLU. Firmware inverts packet yaw rate.
    roll, pitch, yaw_rate, thrust = action.unbind(-1)
    return torch.stack((roll.deg2rad(), pitch.deg2rad(), -yaw_rate.deg2rad(), _decode_thrust(thrust)), dim=-1)


def hover_thrust_u16(params: PlantParams) -> torch.Tensor:
    """cfsim CrazyflieParams.hover_thrust_u16, including the per-quad thrust scale."""
    hover = params.mass * GRAVITY
    if params.thrust_trim is not None:
        trim = params.thrust_trim if params.thrust_gain is None else params.thrust_trim / params.thrust_gain
        hover = hover * (1.0 - trim)
    return hover / (_COLLECTIVE_N_PER_U16 * params.thrust_scale)


def _wrap_pi(angle: torch.Tensor) -> torch.Tensor:
    return torch.where(angle.abs() <= pi, angle, (angle + pi).remainder(tau) - pi)


def _ou_coefficients(time_constant: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    log_decay = -DT / time_constant
    return log_decay.exp(), (-torch.expm1(2 * log_decay)).sqrt()


class _TickRandom:
    """Lane-local SplitMix64 counters, seeded by the supplied EpisodeRandom at reset."""

    # cfsim _rng.py SplitMix64 constants as signed int64, per plan-sim §11.5.
    _GOLD = -7046029254386353131
    _MIX1 = -4658895280553007687
    _MIX2 = -7723592293110705685
    _SCALE = 2**24  # Float32 significand bits.

    def __init__(self, n: int, device, normal_count: int):
        self.state = torch.zeros(n, device=device, dtype=torch.int64)
        self.count = normal_count
        self.stride = 2 * ((normal_count + 1) // 2)
        self.increments = self._GOLD * torch.arange(1, self.stride + 1, device=device, dtype=torch.int64)

    def reset(self, mask: torch.Tensor, rng: EpisodeRandom) -> None:
        hi, lo = (rng.uniform(2).to(self.state.device) * self._SCALE).to(torch.int64).unbind(-1)
        self.state = torch.where(mask, hi * self._SCALE + lo, self.state)

    @staticmethod
    def _shift(value: torch.Tensor, bits: int) -> torch.Tensor:
        return (value >> bits) & ((1 << (64 - bits)) - 1)

    def normal(self, mask: torch.Tensor | None = None) -> torch.Tensor:
        bits = self.state[:, None] + self.increments
        next_state = self.state + self.increments[-1]
        self.state = next_state if mask is None else torch.where(mask, next_state, self.state)
        bits = (bits ^ self._shift(bits, 30)) * self._MIX1
        bits = (bits ^ self._shift(bits, 27)) * self._MIX2
        bits = bits ^ self._shift(bits, 31)
        u, v = (self._shift(bits, 40).to(torch.float32) / self._SCALE).chunk(2, dim=1)
        # Box–Muller. Using 1 - u keeps the logarithm's argument strictly positive.
        radius = (-2.0 * (1.0 - u).log()).sqrt()
        phase = tau * v
        return torch.cat((radius * phase.cos(), radius * phase.sin()), dim=1)[:, :self.count]


class Plant:
    """Differentiable reduced air-spawn plant. State updates allocate new tensors for autograd."""

    def __init__(self, params: PlantParams, n: int, device):
        if params.attitude_order not in (1, 2):
            raise ValueError("attitude_order must be 1 or 2")
        if type(params.attitude_delay_ticks) is not int or params.attitude_delay_ticks < 0:
            raise ValueError("attitude_delay_ticks must be a nonnegative integer")
        self.base_params = params.for_batch(n, device)
        self.params = self.base_params
        zero = torch.zeros((n, 3), device=device, dtype=torch.float32)
        self.state = PlantState(zero, zero, zero, zero, torch.zeros(n, device=device, dtype=torch.int64), zero[:, 0])
        self._rp_stage = zero[:, :2]
        self._yaw_rate = zero[:, 0]
        self._delay = deque([zero[:, :2]] * params.attitude_delay_ticks)
        self._draft_rng = _TickRandom(n, device, 3) if params.drafts_enabled else None
        self._air = zero
        self._draft_shape = zero.new_tensor([1.0, 1.0, 0.5])  # cfsim drafts.py: sigma_v = sigma_h/2.

    def reset(self, mask, pos, vel, yaw, rng: EpisodeRandom | None = None, *, randomize=True) -> PlantState:
        """Reset masked lanes with level attitude, steady hover thrust and unlocked commander.

        Passing rng samples physical parameters from the construction parameters. Set
        randomize=False to keep the supplied parameters while seeding enabled drafts.
        """
        old = self.state
        mask = torch.as_tensor(mask, dtype=torch.bool, device=old.pos.device).reshape_as(old.status)
        pos = torch.as_tensor(pos, dtype=torch.float32, device=old.pos.device).reshape_as(old.pos)
        vel = torch.as_tensor(vel, dtype=torch.float32, device=old.pos.device).reshape_as(old.vel)
        yaw = torch.as_tensor(yaw, dtype=torch.float32, device=old.pos.device).reshape_as(old.status)
        if self._draft_rng is not None and rng is None:
            raise ValueError("reset requires EpisodeRandom when drafts are enabled")
        fresh = self.base_params.sample(rng) if rng is not None and randomize else self.base_params
        self.params = replace(self.params, **{
            name: torch.where(mask, getattr(fresh, name), getattr(self.params, name))
            for name in _PARAM_SPECS
        })
        hover = self.params.mass * GRAVITY
        finite = torch.isfinite(torch.cat((pos, vel, yaw[:, None], hover[:, None]), dim=1)).all(dim=1)
        # Room floor is z = 0 (docs/plan-quad.md §5).
        status = torch.where(finite, torch.where(pos[:, 2] <= 0.0, CRASH_FLOOR, OK), NONFINITE)

        rows = mask[:, None]
        zero = torch.zeros_like(yaw)
        rpy = torch.stack((zero, zero, _wrap_pi(torch.where(finite, yaw, 0.0))), dim=1)
        self._rp_stage = torch.where(rows, 0.0, self._rp_stage)
        self._yaw_rate = torch.where(mask, 0.0, self._yaw_rate)
        self._delay = deque(torch.where(rows, 0.0, item) for item in self._delay)
        if self._draft_rng is not None:
            self._draft_rng.reset(mask, rng)
            initial_air = self._draft_noise(mask) * self.params.draft_sigma_h[:, None]
            self._air = torch.where(rows, initial_air, self._air)

        self.state = PlantState(
            torch.where(rows, torch.where(finite[:, None], pos, 0.0), old.pos),
            torch.where(rows, torch.where(finite[:, None], vel, 0.0), old.vel),
            torch.where(rows, rpy, old.rpy),
            torch.where(rows, 0.0, old.omega),
            torch.where(mask, status, old.status),
            torch.where(mask, torch.where(finite, hover, 0.0), old.thrust),
        )
        return self.state

    def _draft_noise(self, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self._draft_rng.normal(mask) * self._draft_shape

    def step(self, action: torch.Tensor) -> PlantState:
        old, p = self.state, self.params
        action = action.to(old.pos)
        action_ok = torch.isfinite(action).all(dim=1)
        running = old.status == OK
        command = decode_rpyt(torch.where((running & action_ok)[:, None], action, 0.0))
        cmd_yaw_rate, cmd_thrust = command[:, 2], command[:, 3]
        rp_target = command[:, :2]
        if self._delay:
            self._delay.append(rp_target)
            rp_target = self._delay.popleft()

        # Firmware produces no attitude correction when decoded thrust is zero.
        powered = cmd_thrust > 0.0
        rp = old.rpy[:, :2]
        rp_target = torch.where(powered[:, None], rp_target, rp)
        rp_tau = torch.stack((p.tau_roll, p.tau_pitch), dim=1)
        if p.attitude_order == 2 and p.attitude_damping is not None:
            # Trapezoidal integration of tau² angle'' + 2 zeta tau angle' + angle = setpoint.
            # Store angle + tau * angle' in the same state as the equal-pole response.
            h = DT / rp_tau
            drag = h * p.attitude_damping[:, None]
            stiffness = (0.5 * h).square()
            scaled_rate = self._rp_stage - rp
            scaled_next = ((1.0 - drag - stiffness) * scaled_rate + h * (rp_target - rp)) / (
                1.0 + drag + stiffness
            )
            rp_next = rp + (0.5 * h) * (scaled_rate + scaled_next)
            rp_dot = scaled_next / rp_tau
            stage = rp_next + scaled_next
        else:
            rp_log_decay = -DT / rp_tau
            rp_gain = -torch.expm1(rp_log_decay)
            rp_next = rp + rp_gain * (rp_target - rp)
            if p.attitude_order == 2:
                # Exact zero-order hold for two equal poles driven in series.
                stage = self._rp_stage
                rp_next = rp_next + (-rp_log_decay * rp_log_decay.exp()) * (stage - rp_target)
                stage = stage + rp_gain * (rp_target - stage)
                rp_dot = (stage - rp_next) / rp_tau
            else:
                rp_dot = (rp_target - rp_next) / rp_tau

        yaw_target = torch.where(powered, cmd_yaw_rate, 0.0)
        yaw_rate = self._yaw_rate - torch.expm1(-DT / p.tau_yaw) * (yaw_target - self._yaw_rate)
        yaw = _wrap_pi(old.rpy[:, 2] + (0.5 * DT) * (self._yaw_rate + yaw_rate))
        rpy = torch.cat((rp_next, yaw[:, None]), dim=1)

        thrust_target = cmd_thrust * _COLLECTIVE_N_PER_U16 * p.thrust_scale
        if p.thrust_gain is not None or p.thrust_trim is not None:
            hover = GRAVITY * p.mass
            if p.thrust_gain is not None:
                thrust_target = hover + p.thrust_gain * (thrust_target - hover)
            if p.thrust_trim is not None:
                thrust_target = thrust_target + p.thrust_trim * hover
            thrust_target = torch.where(powered, thrust_target.clamp_min(0.0), 0.0)  # Force cannot be negative.
        thrust_tau = torch.where(thrust_target > old.thrust, p.tau_up, p.tau_down)
        thrust_gain = -torch.expm1(-DT / thrust_tau)
        if p.thrust_lag_on_speed:
            # Stay differentiable at motor-off zero. The unused branch below takes sqrt(1 N).
            def speed(force):
                positive = force > 0.0
                return torch.where(positive, torch.where(positive, force, 1.0).sqrt(), 0.0)

            old_speed = speed(old.thrust)
            thrust = (old_speed + thrust_gain * (speed(thrust_target) - old_speed)).square()
        else:
            thrust = old.thrust + thrust_gain * (thrust_target - old.thrust)

        roll, pitch = rp_next.unbind(1)
        sr, cr = roll.sin(), roll.cos()
        sp, cp = pitch.sin(), pitch.cos()
        sy, cy = yaw.sin(), yaw.cos()
        roll_dot, pitch_dot = rp_dot.unbind(1)
        # ZYX Euler derivatives resolved into body axes.
        omega = torch.stack((roll_dot - sp * yaw_rate,
                             cr * pitch_dot + sr * cp * yaw_rate,
                             cr * cp * yaw_rate - sr * pitch_dot), dim=1)

        # Rotate air-relative velocity into body axes, apply diagonal drag
        # and collective thrust there, then rotate the total force back to the room.
        rotation = torch.stack((
            cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr,
            sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr,
            -sp, cp * sr, cp * cr,
        ), dim=1).reshape(-1, 3, 3)
        relative_vel = old.vel
        if self._draft_rng is not None:
            decay, gain = _ou_coefficients(p.draft_tau)
            self._air = decay[:, None] * self._air + (gain * p.draft_sigma_h)[:, None] * self._draft_noise()
            relative_vel = relative_vel - self._air
        vx, vy, vz = torch.bmm(rotation.transpose(1, 2), relative_vel.unsqueeze(2)).squeeze(2).unbind(1)
        body_force = torch.stack((-p.drag_x * vx, -p.drag_y * vy, thrust - p.drag_z * vz), dim=1)
        ax, ay, az = (torch.bmm(rotation, body_force.unsqueeze(2)).squeeze(2) / p.mass[:, None]).unbind(1)
        acceleration = torch.stack((ax, ay, az - GRAVITY), dim=1)
        vel = old.vel + DT * acceleration
        pos = old.pos + (0.5 * DT) * (old.vel + vel)  # cfsim dynamics.py trapezoidal position.

        finite = action_ok & torch.isfinite(torch.cat((pos, omega, rpy, thrust[:, None]), dim=1)).all(dim=1)
        status = torch.where(cr * cp < _CRASH_TILT_COS, CRASH_TILT, OK)
        status = torch.where(pos[:, 2] <= 0.0, CRASH_FLOOR, status)
        status = torch.where(finite, status, NONFINITE)
        advance = running & finite
        rows = advance[:, None]
        if p.attitude_order == 2:
            self._rp_stage = torch.where(rows, stage, self._rp_stage)
        self._yaw_rate = torch.where(advance, yaw_rate, self._yaw_rate)
        self.state = PlantState(
            torch.where(rows, pos, old.pos),
            torch.where(rows, vel, old.vel),
            torch.where(rows, rpy, old.rpy),
            torch.where(rows, omega, old.omega),
            torch.where(running, status, old.status),
            torch.where(advance, thrust, old.thrust),
        )
        return self.state
