"""The quad target guard shared by the simulator and room bridge."""

import torch

from .frames import RoomConfig, room_to_game, room_velocity_to_game
from .messages import GOAL_POS, GOAL_VEL, Goal

QUAD_GOAL_SPEED_MPS = room_velocity_to_game(0.5)  # MLP #2 trained maximum, A5 and plan-sim §9.
BRAIN_DT_S = 0.1  # P3 and plan-sim §5.
PHYSICS_DT_S = 0.01  # MLP #2 runner rate, plan-sim §5.
DEFAULT_ROOM = RoomConfig()


def goal_guard(
    goal: Goal,
    estimate_pos: torch.Tensor,
    dt: float = BRAIN_DT_S,
    room: RoomConfig = DEFAULT_ROOM,
    *,
    estimate_vel: torch.Tensor | None = None,
    marker: torch.Tensor | None = None,
    no_go_radius_m: float = 0.0,
    flow_displacement_room: torch.Tensor | None = None,
) -> Goal:
    """Guard a quad Goal in game ENU and integrate it from the current estimate.

    The low level supplies estimated game velocity for the vertical reserve and
    the marker plus its game radius when the no-go rule applies. Optional Flow
    displacement is the horizontal estimate since takeoff, in room metres.
    Calls that only construct an action's Goal use the original speed and box bounds.
    """
    estimate_pos = estimate_pos[..., GOAL_POS]
    velocity = goal[..., GOAL_VEL]
    velocity = torch.where(torch.isfinite(velocity).all(-1, keepdim=True), velocity, 0.0)
    if no_go_radius_m > 0 and (marker is None or estimate_vel is None):
        raise ValueError("the no-go reserve requires a marker and estimated velocity")
    speed = torch.linalg.vector_norm(velocity, dim=-1, keepdim=True)
    velocity = velocity * (QUAD_GOAL_SPEED_MPS / speed.clamp_min(QUAD_GOAL_SPEED_MPS))
    if estimate_vel is not None:
        # Same reserves as QuadTeacher: fitted_v1.plant.json pitch +10° p90
        # rise time plus a brain and physics interval, and the §7.3 MLP #2
        # mean position-estimate error (estimate, OPEN as a guaranteed bound).
        response = 0.33864099365472794 + dt + PHYSICS_DT_S
        margin = room_to_game(0.13)
        limit = QUAD_GOAL_SPEED_MPS
        estimate_vel = torch.where(torch.isfinite(estimate_vel), estimate_vel, 0.0)
        xy, z = velocity[..., :2], velocity[..., 2]
        radial = torch.zeros_like(xy)
        requested_radial = torch.zeros_like(z)
        radial_command = torch.zeros_like(z)
        if no_go_radius_m > 0:
            offset = estimate_pos[..., :2] - marker[..., :2]
            radius = offset.norm(dim=-1)
            east = torch.stack((torch.ones_like(radius), torch.zeros_like(radius)), -1)
            radial = torch.where(
                (radius > 0)[..., None], offset / torch.where(radius > 0, radius, 1)[..., None], east
            )
            hold = no_go_radius_m + margin + limit * response
            if flow_displacement_room is not None:
                # Cfsim prior's clipped Flow velocity scale, cfsim_prior.estimate.json.
                scale_error = 0.08
                displacement = room_to_game(flow_displacement_room.norm(dim=-1))
                hold = hold + torch.where(torch.isfinite(displacement), displacement, 0) * (
                    scale_error / (1 - scale_error)
                )
            radial_speed = (estimate_vel[..., :2] * radial).sum(-1)
            radial_floor = ((hold - radius) / response + (-radial_speed).clamp_min(0)).clamp(-limit, limit)
            requested_radial = (xy * radial).sum(-1)
            radial_command = requested_radial.maximum(radial_floor).clamp_max(limit)
            xy = xy - requested_radial[..., None] * radial

        # The room floor is at zero (§8.3). The box clamp still enforces
        # the configured minimum target altitude. Reserve the current coast
        # in the direction of each physical surface before commanding motion.
        height = estimate_pos[..., 2]
        vertical_speed = estimate_vel[..., 2]
        lower = (margin - height) / response - vertical_speed.clamp_max(0)
        upper = (room_to_game(room.max_z_m) - margin - height) / response - vertical_speed.clamp_min(0)
        # Radial recovery gets first use of the speed budget, then vertical
        # recovery. Any remaining speed is available to the tangent.
        available = (limit**2 - radial_command.square()).clamp_min(0).sqrt()
        lower, upper = lower.clamp(-available, available), upper.clamp(-available, available)
        z = z.clamp(lower.minimum(upper), upper)
        tangent_limit = (available.square() - z.square()).clamp_min(0).sqrt()
        tangent_speed = xy.norm(dim=-1)
        tangent_share = tangent_limit / torch.where(tangent_speed > 0, tangent_speed, 1)
        xy = xy * tangent_share.clamp_max(1)[..., None] + radial_command[..., None] * radial
        changed = (z != velocity[..., 2]) | (radial_command != requested_radial)
        velocity = torch.where(changed[..., None], torch.cat((xy, z[..., None]), -1), velocity)
    position = room.clamp_game(estimate_pos + velocity * dt)
    return torch.cat((position, velocity), dim=-1)


def extrapolate(goal: Goal, dt: float = PHYSICS_DT_S, room: RoomConfig | None = None) -> Goal:
    velocity = goal[..., GOAL_VEL]
    position = goal[..., GOAL_POS] + velocity * dt
    if room is not None:
        position = room.clamp_game(position)
    return torch.cat((position, velocity), dim=-1)


# Stage proximity guard (plan-sim S21, user decision 2026-12-05): on stage there is NO contact. The stage bridge (not
# the policy) calls this every telemetry sample; when it fires the bridge brakes the quad to hover, then lands it, and
# the firing scores the hit. In the sim it is report-only (outcomes are judged by the S20 collision).
STAGE_SEPARATION_M = 0.5  # User, S21 (room metres, centre to centre).
# Look-ahead: how long the quad needs to react and stop. MLP #2 response (fitted_v1.plant.json pitch +10 deg p90
# rise time, 0.339 s) plus one brain interval.
STAGE_GUARD_HORIZON_S = 0.33864099365472794 + BRAIN_DT_S


def proximity_guard(
    quad_pos: torch.Tensor,
    quad_vel: torch.Tensor,
    other_pos: torch.Tensor,
    other_vel: torch.Tensor,
    separation_m: float = STAGE_SEPARATION_M,
    horizon_s: float = STAGE_GUARD_HORIZON_S,
) -> torch.Tensor:
    """Room frame, (N, 3) each. True where the predicted closest approach within the horizon is under the separation.

    Constant relative velocity over the horizon; the current separation is included (t = 0).
    """
    rel_pos = other_pos - quad_pos
    rel_vel = other_vel - quad_vel
    speed_sq = rel_vel.square().sum(-1)
    t_star = (-(rel_pos * rel_vel).sum(-1) / speed_sq.clamp_min(1e-12)).clamp(0.0, horizon_s)
    closest = (rel_pos + t_star[..., None] * rel_vel).norm(dim=-1)
    unknown = ~(torch.isfinite(rel_pos).all(-1) & torch.isfinite(rel_vel).all(-1))
    return (closest < separation_m) | unknown  # Fail safe: no valid estimate -> stop.
