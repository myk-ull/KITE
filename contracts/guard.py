"""The quad target guard shared by the simulator and room bridge."""

import torch

from .frames import RoomConfig, room_velocity_to_game
from .messages import GOAL_POS, GOAL_VEL, Goal

QUAD_GOAL_SPEED_MPS = room_velocity_to_game(0.5)  # MLP #2 trained maximum, A5 and plan-sim §9.
BRAIN_DT_S = 0.1  # P3 and plan-sim §5.
PHYSICS_DT_S = 0.01  # MLP #2 runner rate, plan-sim §5.
DEFAULT_ROOM = RoomConfig()


def goal_guard(goal: Goal, estimate_pos: torch.Tensor, dt: float = BRAIN_DT_S, room: RoomConfig = DEFAULT_ROOM) -> Goal:
    """Integrate the speed-limited command from the current quad estimate."""
    velocity = goal[..., GOAL_VEL]
    velocity = torch.where(torch.isfinite(velocity).all(-1, keepdim=True), velocity, 0.0)
    speed = torch.linalg.vector_norm(velocity, dim=-1, keepdim=True)
    velocity = velocity * (QUAD_GOAL_SPEED_MPS / speed.clamp_min(QUAD_GOAL_SPEED_MPS))
    position = room.clamp_game(estimate_pos[..., GOAL_POS] + velocity * dt)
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
