"""Shared contracts draft for owner review."""

from . import frames, log_schema, messages
from .frames import (
    LENGTH_SCALE,
    TIME_SCALE,
    RoomConfig,
    game_goal_to_room,
    game_to_room,
    game_velocity_to_room,
    room_goal_to_game,
    room_to_game,
    room_velocity_to_game,
)
from .guard import QUAD_GOAL_SPEED_MPS, STAGE_SEPARATION_M, extrapolate, goal_guard, proximity_guard
from .messages import Goal, Outcome, Track, track

CONTRACT_VERSION = "0.1-draft"

__all__ = [
    "CONTRACT_VERSION",
    "LENGTH_SCALE",
    "QUAD_GOAL_SPEED_MPS",
    "TIME_SCALE",
    "Goal",
    "Outcome",
    "RoomConfig",
    "Track",
    "extrapolate",
    "frames",
    "game_goal_to_room",
    "game_to_room",
    "game_velocity_to_room",
    "goal_guard",
    "proximity_guard",
    "STAGE_SEPARATION_M",
    "log_schema",
    "messages",
    "room_goal_to_game",
    "room_to_game",
    "room_velocity_to_game",
    "track",
]
