"""Batched fixed-wing flight with the aerodeck RK4 state and ENU outputs."""

from dataclasses import dataclass, fields

import torch

from aerodeck.runtime.deck import GRAVITY, air_angles
from aerodeck.runtime.dynamics import rigid_body
from aerodeck.runtime.sim import quat_rotate, quaternion_from_roll_pitch, rk4

from .limits import SPEED_MIN, model_exit
from .pilot import indexed, interpolate, schedule


def ned_enu(vector):
    """The same axis swap maps both directions between NED and ENU."""
    north, east, down = vector.unbind(-1)
    return torch.stack((east, north, -down), -1)


def enu_quaternion(q):
    # Left-multiply the NED quaternion by the ENU frame rotation (wxyz).
    w, x, y, z = q.unbind(-1)
    return torch.stack((-x - y, w + z, w - z, y - x), -1) * (2**-0.5)


def start_rigid(position, heading_ned, local):
    # Left-multiply the roll/pitch quaternion by a NED yaw rotation.
    w, x, y, z = quaternion_from_roll_pitch(local[:, 6], local[:, 7]).unbind(-1)
    c, s = (heading_ned / 2).cos(), (heading_ned / 2).sin()
    q = torch.stack((c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w), -1)
    return torch.cat((ned_enu(position), local[:, :3], q, local[:, 3:6]), dim=-1)


@dataclass
class Flight:
    rigid: torch.Tensor
    pos: torch.Tensor
    vel: torch.Tensor
    quat: torch.Tensor
    speed: torch.Tensor
    alpha: torch.Tensor
    beta: torch.Tensor
    load: torch.Tensor
    agl: torch.Tensor
    controls: torch.Tensor
    battery_used: torch.Tensor
    battery_empty: torch.Tensor
    ground: torch.Tensor
    off_map: torch.Tensor
    exit_axes: torch.Tensor
    below_grid: torch.Tensor
    nonfinite: torch.Tensor
    saturated: torch.Tensor

    @property
    def rates(self):
        return self.rigid[:, 10:13]

    def merge(self, new, mask):
        values = []
        for field in fields(self):
            before = getattr(self, field.name)
            dims = (len(mask),) + (1,) * (before.ndim - 1)
            values.append(torch.where(mask.view(dims), getattr(new, field.name), before))
        return Flight(*values)


class FixedWing:
    def __init__(self, slots, device, *, terrain, density, dt=0.01, compile_physics=False):
        self.slots = slots
        self.device = torch.device(device)
        self.terrain = terrain
        # Dependency is injected by sim so fixedwing has no sim import.
        self.density = density
        self.dt = dt  # Spec §5.
        self.state = None
        self.compile_physics = compile_physics and self.device.type == "cuda"
        if self.compile_physics:
            self._advance = torch.compile(
                self._advance, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False},
            )

    def _measure(self, rigid, controls, battery_used, density, saturated):
        velocity, q, rates = rigid[:, 3:6], rigid[:, 6:10], rigid[:, 10:13]
        pos = ned_enu(rigid[:, :3])
        vel = ned_enu(quat_rotate(q, velocity))
        speed, alpha, beta = air_angles(velocity)
        gravity_ned = torch.zeros_like(velocity)
        gravity_ned[:, 2] = GRAVITY
        gravity = quat_rotate(torch.cat((q[:, :1], -q[:, 1:]), -1), gravity_ned)
        deck = self.slots.deck
        accel, _, _ = rigid_body(deck, velocity, rates, gravity, controls, rho=density, angles=(speed, alpha, beta))
        # Recover the body-z specific force from Beard & McLain's rigid-body
        # equation, including the implicit alpha-dot contribution.
        coriolis_z = rates[:, 0] * velocity[:, 1] - rates[:, 1] * velocity[:, 0]
        load = -(accel[:, 2] - gravity[:, 2] + coriolis_z) / GRAVITY
        contacts = pos[:, None] + ned_enu(
            quat_rotate(q[:, None].expand(-1, self.slots.contacts.shape[1], -1), self.slots.contacts)
        )
        terrain = self.terrain
        xy = torch.cat((pos[:, None, :2], contacts[:, :, :2]), dim=1)
        heights = terrain.height(xy.reshape(-1, 2)).view_as(xy[..., 0])
        off_map = ~terrain.contains(xy.reshape(-1, 2)).view_as(heights).all(-1)
        agl = pos[:, 2] - heights[:, 0]
        ground = (contacts[:, :, 2] <= heights[:, 1:]).any(-1)
        finite = (
            torch.isfinite(rigid).all(-1)
            & torch.isfinite(controls).all(-1)
            & torch.isfinite(load)
            & torch.isfinite(agl)
            & torch.isfinite(battery_used)
        )
        return Flight(
            rigid,
            pos,
            vel,
            enu_quaternion(q),
            speed,
            alpha,
            beta,
            load,
            agl,
            controls,
            battery_used,
            battery_used >= self.slots.capacity_ah,
            ground,
            off_map,
            model_exit(speed, alpha, beta),
            speed < SPEED_MIN,
            ~finite,
            saturated,
        )

    def reset(self, mask, position, heading_ned, trim_index):
        local = indexed(self.slots.trim_state, trim_index)
        controls = indexed(self.slots.trim_controls, trim_index)
        rigid = start_rigid(position, heading_ned, local)
        used = torch.zeros_like(position[:, 2])
        rho = self.density(self.terrain.datum_m + position[:, 2])
        state = self._measure(rigid, controls, used, rho, torch.zeros_like(mask))
        self.state = state if self.state is None else self.state.merge(state, mask)
        return self.state

    def step(self, controls, active):
        self.state = self._advance(self.state, controls, active)
        return self.state

    def _advance(self, state, controls, active):
        """Advance one tick without mutating the old flight or the deck slots."""
        slots = self.slots
        deck = slots.deck
        requested = controls[:, :-1]
        surface = requested.clamp(-deck.deflection_max, deck.deflection_max) * deck.mask
        actual = state.controls[:, :-1]
        actual = actual + ((surface - actual) * slots.servo_fraction).clamp(-slots.servo_delta, slots.servo_delta)
        min_throttle, max_throttle = deck._power_interp.axes[1][0], deck._power_interp.axes[1][-1]
        command = controls[:, -1].clamp(min_throttle, max_throttle)  # Deck throttle axis §§6.2–6.3.
        tau = interpolate(slots.motor_tau, schedule(slots.trim_speed, state.speed))
        lag = torch.where(tau > 0, -torch.expm1(-self.dt / tau), 1.0)
        motor = state.controls[:, -1] + lag * (command - state.controls[:, -1])
        motor = torch.where(state.battery_empty, 0, motor)
        power, _ = deck.power_at(state.speed, motor)
        # Datasheet capacity in Ah, SI conversion 3600 s/h. Charge cannot be overdrawn.
        used = (state.battery_used + power[:, 2] * (self.dt / 3600)).minimum(slots.capacity_ah)
        actual_controls = torch.cat((actual, torch.where(used >= slots.capacity_ah, 0, motor)[:, None]), -1)
        density = self.density(self.terrain.datum_m + state.pos[:, 2])
        rigid, _ = rk4(deck, state.rigid, actual_controls, self.dt, rho=density)
        saturated = (
            ((requested.abs() >= deck.deflection_max) & deck.mask).any(-1)
            | (command <= min_throttle)
            | (command >= max_throttle)
        )
        state_next = self._measure(
            rigid, actual_controls, used, self.density(self.terrain.datum_m - rigid[:, 2]), saturated
        )
        return state.merge(state_next, active)
