"""Room metres and game ENU metres share an origin and horizontal orientation."""

from dataclasses import dataclass

import torch

LENGTH_SCALE = 50.0  # P1, plan-sim §8.1.
TIME_SCALE = 1.0  # P1, plan-sim §8.1.
VELOCITY_SCALE = LENGTH_SCALE / TIME_SCALE


@dataclass(frozen=True)
class RoomConfig:
    half_width_m: float = 1.7  # MLP #2 trained volume, plan-sim §8.2.
    min_z_m: float = 0.3  # P2, plan-sim §8.2.
    max_z_m: float = 1.0  # P2, plan-sim §8.2.

    def clamp_game(self, position: torch.Tensor) -> torch.Tensor:
        half, low, high = room_to_game(self.half_width_m), room_to_game(self.min_z_m), room_to_game(self.max_z_m)
        return torch.cat((position[..., :2].clamp(-half, half), position[..., 2:].clamp(low, high)), dim=-1)


def room_to_game(position):
    return position * LENGTH_SCALE


def game_to_room(position):
    return position / LENGTH_SCALE


def room_velocity_to_game(velocity):
    return velocity * VELOCITY_SCALE


def game_velocity_to_room(velocity):
    return velocity / VELOCITY_SCALE


def room_goal_to_game(goal: torch.Tensor) -> torch.Tensor:
    return torch.cat((room_to_game(goal[..., :3]), room_velocity_to_game(goal[..., 3:])), dim=-1)


def game_goal_to_room(goal: torch.Tensor) -> torch.Tensor:
    return torch.cat((game_to_room(goal[..., :3]), game_velocity_to_room(goal[..., 3:])), dim=-1)
