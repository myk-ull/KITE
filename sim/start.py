"""Start and timeout geometry from plan-sim §8.4."""

import math

import torch

from fixedwing.api import SPEED_MAX

# BIPM conventional standard gravity, also used by aerodeck.
GRAVITY = 9.80665


def timeout_ticks(cfg, pool):
    if cfg.rules.timeout_s is not None:
        return math.ceil(cfg.rules.timeout_s * cfg.clock.hz)
    speed = pool.rows["trim_speed"][pool.bank, 0].amin().item()
    radius = speed**2 / (GRAVITY * math.sqrt(cfg.rules.max_load**2 - 1))
    timeout = (cfg.start.range_max_m + math.tau * radius) / speed
    return math.ceil(timeout * cfg.clock.hz)


def required_half_width(cfg, ticks):
    return cfg.start.range_max_m + SPEED_MAX * ticks * cfg.clock.dt


def sample_start(cfg, terrain, rng, slots):
    direction, distance, heading, trim = rng.uniform(4).unbind(-1)
    angle = direction * math.tau
    r0 = cfg.start.range_min_m + distance * (cfg.start.range_max_m - cfg.start.range_min_m)
    xy = r0[:, None] * torch.stack((angle.cos(), angle.sin()), -1)
    z = terrain.height(xy) + cfg.start.height_agl_m
    fw_pos = torch.cat((xy, z[:, None]), -1)
    # NED yaw is clockwise from north; point toward the marker.
    heading_ned = torch.atan2(-xy[:, 0], -xy[:, 1])
    heading_ned = heading_ned + (2 * heading - 1) * math.radians(cfg.start.heading_spread_deg)
    # All trim points for a gated deck passed; choose uniformly across this row.
    point = (trim * slots.trim_speed.shape[1]).long()

    room = cfg.world.room
    quad = rng.uniform(3)
    quad_xy = (2 * quad[:, :2] - 1) * room.half_width_m
    quad_z = room.min_z_m + quad[:, 2:] * (room.max_z_m - room.min_z_m)
    return fw_pos, heading_ned, point, torch.cat((quad_xy, quad_z), -1)
