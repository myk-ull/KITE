"""Raw actor views and privileged critic state at the brain tick."""

from dataclasses import dataclass
from math import isfinite, pi, sqrt

import torch
from torch.nn.functional import one_hot

from contracts.api import room_to_game, track

from .config import QUAD_COLLISION_RADIUS_M
from .rules import fixedwing_collision_radius_m

GRAVITY = 9.80665  # BIPM conventional standard gravity, plan-sim §8.4.
STALL_MARGIN = 1.4  # MIL-F-8785C Table I, Category B (D), plan-aerodeck §9.1.
LAYOUTS = 6  # Aerodeck's layout families, in DeckSlots.layout order.


@dataclass(frozen=True)
class TerrainFanConfig:
    bearings_deg: tuple[float, ...] = (-45.0, 0.0, 45.0)  # OPEN: no source. Initial fan bearings.
    turn_radii: tuple[float, ...] = (0.5, 1.0, 2.0)  # OPEN: no source. Initial sampling distances.

    def __post_init__(self):
        if not self.bearings_deg or not all(isfinite(x) and abs(x) < 90 for x in self.bearings_deg):
            raise ValueError("terrain fan bearings must point into the forward half-plane")
        if not self.turn_radii or not all(isfinite(x) and x > 0 for x in self.turn_radii):
            raise ValueError("terrain fan radii must be positive and finite")


class ViewHistory:
    """Preserve runner records before the sim's room-to-game state conversion.

    Call reset with the room-unit QuadOut from quad.reset. Call begin_step once
    per brain interval, then record the original QuadOut and the before/after
    fixed-wing states for each physics tick. Pass this object to raw_views.
    """

    def __init__(self, cfg):
        self.steps = cfg.clock.ticks_per_step
        self.dt = cfg.clock.dt
        self.samples = self.valid = None
        self.telemetry = self.last_action = self.sample_age = self.takeoff_room = None
        self.source = None
        self.accel = self.accel_valid = None
        self.cursor = 0

    def reset(self, quad_room, mask):
        velocity = quad_room.est_vel
        if self.accel is None:
            self.accel = torch.zeros_like(velocity)
            self.accel_valid = torch.zeros_like(mask)
        self.accel = torch.where(mask[:, None], 0.0, self.accel)
        self.accel_valid = self.accel_valid & ~mask
        if not self._has_runner(quad_room):
            return
        if self.samples is None:
            n, fields = quad_room.telemetry.shape
            self.samples = quad_room.telemetry.new_zeros((n, self.steps, fields))
            self.valid = mask.new_zeros((n, self.steps))
            self.telemetry = torch.zeros_like(quad_room.telemetry)
            self.last_action = torch.zeros_like(quad_room.last_action)
            self.sample_age = torch.zeros_like(quad_room.sample_age)
            self.takeoff_room = torch.zeros_like(quad_room.est_pos)
        self.samples.masked_fill_(mask[:, None, None], 0)
        self.valid.masked_fill_(mask[:, None], False)
        self._runner(quad_room, mask)
        # At reset, the estimate and its runner row refer to the same tick.
        # During stepping the runner row precedes the newly returned estimate.
        origin = quad_room.est_pos - quad_room.telemetry[:, :3]
        self.takeoff_room = torch.where(mask[:, None], origin, self.takeoff_room)
        self.samples[:, -1] = torch.where(mask[:, None], self.telemetry, self.samples[:, -1])
        self.valid[:, -1] |= mask

    def begin_step(self):
        self.cursor = 0
        if self.valid is not None:
            self.valid.zero_()

    def record(self, before, after, quad_room, active):
        self.accel = torch.where(active[:, None], (after.vel - before.vel) / self.dt, self.accel)
        self.accel_valid = self.accel_valid | active
        if self.samples is not None and self._has_runner(quad_room):
            self._runner(quad_room, active)
            self.samples[:, self.cursor] = self.telemetry
            self.valid[:, self.cursor] = active
        self.cursor += 1

    def _runner(self, quad, mask):
        self.telemetry = torch.where(mask[:, None], quad.telemetry, self.telemetry)
        self.last_action = torch.where(mask[:, None], quad.last_action, self.last_action)
        self.sample_age = torch.where(mask, quad.sample_age, self.sample_age)
        self.source = quad.telemetry_source

    @staticmethod
    def _has_runner(quad):
        return quad.telemetry is not None and quad.last_action is not None and quad.sample_age is not None

    def runner_records(self):
        if self.samples is None:
            return {}
        return {
            "telemetry": self.telemetry,
            "last_action": self.last_action,
            "sample_age": self.sample_age,
            "telemetry_source": self.source,
            "takeoff_pos_room": self.takeoff_room,
            "telemetry_history": self.samples.clone(),
            "history_valid": self.valid.clone(),
        }


def _attitude(quat):
    # Flight.quat maps body forward/right/down to ENU, in wxyz order.
    w, x, y, z = quat.unbind(-1)
    forward = torch.stack((1 - 2 * (y.square() + z.square()), 2 * (x * y + w * z)), -1)
    heading = torch.atan2(forward[:, 1], forward[:, 0])
    east_up = 2 * (x * z - w * y)
    right_up = 2 * (y * z + w * x)
    down_up = 1 - 2 * (x.square() + y.square())
    pitch = east_up.clamp(-1, 1).asin()
    bank = torch.atan2(-right_up, -down_up)
    # Components of Earth down in the aircraft's forward/left/up axes.
    gravity = torch.stack((-east_up, right_up, down_up), -1)
    return heading, bank, pitch, gravity


def _capabilities(slots, max_load):
    deck = slots.deck
    low, high = slots.trim_speed[:, 0], slots.trim_speed[:, -1]
    trim = slots.trim_speed[:, slots.trim_speed.shape[-1] // 2]
    descriptors = getattr(deck, "descriptors", None) or {}

    def field(name, fallback):
        value = getattr(slots, name, descriptors.get(name))
        return fallback if value is None else torch.where(torch.isfinite(value), value, fallback)

    v_omin = field("v_omin", low)
    v_omax = field("v_omax", high)
    v_s = field("v_s", v_omin / STALL_MARGIN)
    # Coordinated level turn at the S7 load bound, using this deck's trim speed (§8.4).
    turn_radius = trim.square() / (GRAVITY * sqrt(max_load**2 - 1))
    # At least 1 g is sustained by level trim. Optional deck turn rates are
    # converted to load using coordinated-turn kinematics.
    turn_rate = field("sustained_turn_rate", torch.zeros_like(trim))
    turn_speed = field("turn_reference_speed", trim)
    sustained_load = torch.hypot(torch.ones_like(trim), turn_rate * turn_speed / GRAVITY).clamp_max(max_load)

    # Small-angle excess power at the middle trim, as in the deck polar descriptor.
    mid = slots.trim_speed.shape[-1] // 2
    throttle = slots.trim_controls[:, mid, -1]
    trim_power, _ = deck.power_at(trim, throttle)
    max_power, _ = deck.power_at(trim, torch.ones_like(throttle))  # Full command, plan-aerodeck §9.1.
    u, _, w = slots.trim_state[:, mid, :3].unbind(-1)
    projection = (deck.thrust_axis[:, 0] * u + deck.thrust_axis[:, 2] * w) / trim
    climb = ((max_power[:, 0] - trim_power[:, 0]) * projection * trim / (deck.mass * GRAVITY)).clamp_min(0)
    return {
        "v_s": v_s.clone(),
        "v_omin": v_omin.clone(),
        "v_omax": v_omax.clone(),
        "trim_speed": trim.clone(),
        "turn_radius": turn_radius,
        "sustained_load": sustained_load,
        "climb_rate": climb,
        "mass": deck.mass.clone(),
        "span": deck.refs[:, 1].clone(),  # Aerodeck reference columns S, b, c, x_ref.
        "layout": one_hot(slots.layout, LAYOUTS).to(dtype=trim.dtype),
    }


def _terrain_fan(terrain, pos, heading, radius, spec):
    bearings = pos.new_tensor(spec.bearings_deg) * (pi / 180)
    offsets = pos.new_tensor(spec.turn_radii)
    angles = heading[:, None] + bearings
    units = torch.stack((angles.cos(), angles.sin()), -1)
    ranges = radius[:, None] * offsets
    xy = pos[:, None, None, :2] + units[:, :, None, :] * ranges[:, None, :, None]
    return pos[:, None, None, 2] - terrain.height(xy), terrain.contains(xy)


def raw_views(cfg, timeout_tick, state, fw, quad, slots, terrain, *, history=None, terrain_fan=TerrainFanConfig()):
    fw_track = track(fw.pos, fw.vel, ~fw.nonfinite)
    quad_track = track(
        quad.truth_pos, quad.truth_vel, torch.isfinite(quad.truth_pos).all(-1) & torch.isfinite(quad.truth_vel).all(-1)
    )
    records = {
        "telemetry": quad.telemetry,
        "last_action": quad.last_action,
        "sample_age": quad.sample_age,
        "telemetry_source": quad.telemetry_source,
    }
    if history is not None:
        records.update(history.runner_records())
    quad_est_track = track(
        quad.est_pos, quad.est_vel, torch.isfinite(quad.est_pos).all(-1) & torch.isfinite(quad.est_vel).all(-1),
    )
    heading, bank, pitch, gravity = _attitude(fw.quat)
    caps = _capabilities(slots, cfg.rules.max_load)
    fan, fan_valid = _terrain_fan(terrain, fw.pos, heading, caps["turn_radius"], terrain_fan)
    accel = getattr(fw, "acceleration", None) if history is None else history.accel
    accel_valid = history is not None and history.accel_valid is not None
    if accel is None:
        accel = torch.zeros_like(fw.vel)
        accel_known = torch.zeros_like(state.tick, dtype=torch.bool)
    else:
        accel_known = history.accel_valid if accel_valid else ~fw.nonfinite

    room = cfg.world.room
    time_left_s = (timeout_tick - state.tick).clamp_min(0) * cfg.clock.dt
    shared = {
        "marker": state.marker,  # (N, 3) game ENU, including the reset's sampled altitude.
        "time_left_s": time_left_s,
        "episode_horizon_s": timeout_tick * cfg.clock.dt,
        "episode_start": state.tick == 0,
        "goal_dt_s": cfg.clock.brain_dt,
        "room": room,
        "quad_half_width_m": room_to_game(room.half_width_m),
        "quad_band_m": (room_to_game(room.min_z_m), room_to_game(room.max_z_m)),
        "no_go_radius_m": cfg.rules.start_nogo_m,
        "reach_radius_m": cfg.rules.reach_m,
        "reach_in_3d": cfg.rules.reach_in_3d,
        "tag_radius_m": cfg.rules.tag_m,
        "fixedwing_collision_radius_m": fixedwing_collision_radius_m(caps["span"]),
        "quad_collision_radius_m": QUAD_COLLISION_RADIUS_M,
    }
    fixedwing = dict(
        shared,
        self=fw_track,
        other=quad_track,
        last_goal=state.fw_goal,
        quat=fw.quat,
        heading=heading,
        bank=bank,
        pitch=pitch,
        gravity=gravity,
        airspeed=fw.speed,
        alpha=fw.alpha,
        beta=fw.beta,
        rates=fw.rates,
        load_factor=fw.load,
        agl=fw.agl,
        energy=0.5 * fw.speed.square() + GRAVITY * fw.pos[:, 2],
        battery_used=fw.battery_used,
        battery_capacity=slots.capacity_ah.clone(),
        surfaces=fw.controls[:, :-1],
        surface_limits=slots.deck.deflection_max.clone(),
        throttle=fw.controls[:, -1],
        terrain_normal=terrain.normal(fw.pos[:, :2]),
        terrain_fan=fan,
        terrain_fan_valid=fan_valid,
        terrain_fan_bearings_deg=terrain_fan.bearings_deg,
        terrain_fan_turn_radii=terrain_fan.turn_radii,
        contact_radius=slots.contacts.norm(dim=-1).amax(-1),
        capability=caps,
        design=slots.design.clone(),
    )
    critic = {
        "fixedwing": fw_track,
        "quad": quad_track,
        "fixedwing_attitude": fw.quat,
        "fixedwing_rates": fw.rates,
        "fixedwing_accel": accel,
        "fixedwing_load": fw.load,
        "fixedwing_controls": fw.controls,
        "quad_attitude": quad.truth_rpy,
        "capability": caps,
        "terrain_fan": fan,
        "terrain_fan_valid": fan_valid,
    }
    return {
        "fixedwing": fixedwing,
        "quad": dict(
            shared, self=quad_est_track, other=fw_track, last_goal=state.quad_guarded,
            other_accel=accel, other_accel_valid=accel_known, other_heading=heading, other_bank=bank, **records,
        ),
        "critic": critic,
    }
