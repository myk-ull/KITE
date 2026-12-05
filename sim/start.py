"""Start and timeout geometry from plan-sim §8.4."""

import math

import torch

from contracts.api import room_to_game
from fixedwing.api import SPEED_MAX

from .config import GRAVITY
from .rng import EpisodeRNG

# Separate the marker draw from launch, bearing and quad estimate draws.
MARKER_RNG_OFFSET = 1 << 32


def timeout_ticks(cfg, pool):
    if cfg.rules.timeout_s is not None:
        return math.ceil(cfg.rules.timeout_s * cfg.clock.hz)
    speed = pool.rows["trim_speed"][pool.bank, 0].amin().item()
    radius = cfg.limit_turn_radius_m(speed)
    timeout = (cfg.start.range_max_m + math.tau * radius) / speed
    return math.ceil(timeout * cfg.clock.hz)


def required_half_width(cfg, ticks):
    return cfg.start.range_max_m + SPEED_MAX * ticks * cfg.clock.dt


def marker_height_band(cfg, terrain, pool):
    """Resolve the datum-relative marker band once, before device-side resets."""
    if not cfg.rules.reach_in_3d:
        return (cfg.world.marker_z_m, cfg.world.marker_z_m)

    reach = cfg.rules.reach_m
    # Plan-sim §8.3: the farthest contact point bounds the aircraft in every attitude.
    contact = pool.rows["contacts"].norm(dim=-1).amax().item()
    footprint = reach + contact
    # Plan-sim §8.3: bilinear terrain takes its extrema at grid-cell corners.
    # Round the footprint out to grid lines so all intersecting cells are covered.
    cell = getattr(terrain, "cell_m", footprint)
    edge = math.ceil(footprint / cell)
    axis = torch.arange(-edge, edge + 1, device=pool.device, dtype=torch.float32) * cell
    east, north = torch.meshgrid(axis, axis, indexing="xy")
    ground = terrain.height(torch.stack((east, north), -1)).amax().item()
    # Vertical pull-up at level flight: V²/R = g(n−1). Use the model speed
    # limit (§6.5), structural load limit (S7), and the sphere's lowest point.
    pull_up = SPEED_MAX**2 / (GRAVITY * (cfg.rules.max_load - 1))
    # Plan-sim §8.4: the quad Goal floor and the terrain + footprint + pull-up floor.
    lower = max(cfg.marker_floor_m, ground + footprint + pull_up)
    upper = cfg.marker_ceiling_m
    if lower >= upper:
        raise ValueError(f"marker height band has no overlap ({lower:g} to {upper:g} game m)")
    return lower, upper


def sample_marker(seed, env, episode, position, height_band):
    lower, upper = height_band
    marker = torch.zeros_like(position)
    if lower == upper:
        marker[:, 2] = lower
    else:
        rng = EpisodeRNG(seed, env, episode)
        rng.offset = MARKER_RNG_OFFSET
        marker[:, 2] = lower + (upper - lower) * rng.uniform(1).squeeze(-1)
    return marker


def sample_start(cfg, terrain, rng, slots):
    direction, distance, heading, trim = rng.uniform(4).unbind(-1)
    # All trim points for a gated deck passed; choose uniformly across this row.
    point = (trim * slots.trim_speed.shape[1]).long()
    room = cfg.world.room
    outer = cfg.start.range_max_m
    if cfg.start.tello_stage:
        speed = slots.trim_speed.gather(1, point[:, None]).squeeze(1)
        # A circle of radius r at this launch range fits the inscribed room disk.
        outer = (room_to_game(room.half_width_m) - cfg.limit_turn_radius_m(speed)).clamp_max(outer)
    angle = direction * math.tau
    r0 = cfg.start.range_min_m + distance * (outer - cfg.start.range_min_m)
    xy = r0[:, None] * torch.stack((angle.cos(), angle.sin()), -1)
    z = terrain.height(xy) + cfg.start.height_agl_m
    fw_pos = torch.cat((xy, z[:, None]), -1)
    # NED yaw is clockwise from north; point toward the marker.
    heading_ned = torch.atan2(-xy[:, 0], -xy[:, 1])
    heading_ned = heading_ned + (2 * heading - 1) * math.radians(cfg.start.heading_spread_deg)
    quad = rng.uniform(3)
    quad_xy = (2 * quad[:, :2] - 1) * room.half_width_m
    quad_z = room.min_z_m + quad[:, 2:] * (cfg.quad_launch_ceiling_room_m - room.min_z_m)
    return fw_pos, heading_ned, point, torch.cat((quad_xy, quad_z), -1)
