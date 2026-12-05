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
