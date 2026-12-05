"""Device-side game state and quad truth/estimate in game units."""

from dataclasses import dataclass

import torch

from contracts.api import room_to_game, room_velocity_to_game
from quadcopter.api import QuadOut


@dataclass
class GameState:
    env: torch.Tensor
    episode: torch.Tensor
    tick: torch.Tensor
    marker: torch.Tensor
    outcome: torch.Tensor
    winner: torch.Tensor
    reason: torch.Tensor
    outcome_est: torch.Tensor
    design_rejected: torch.Tensor
    design_flags: torch.Tensor
    fw_goal: torch.Tensor
    quad_raw: torch.Tensor
    quad_guarded: torch.Tensor
    quad_target: torch.Tensor


def to_game_quad(room):
    return QuadOut(
        room_to_game(room.truth_pos),
        room_velocity_to_game(room.truth_vel),
        room_to_game(room.est_pos),
        room_velocity_to_game(room.est_vel),
        room.status,
        room.truth_rpy,
    )


def merge_quad(before, after, active):
    if before is None:
        return after
    mask = active[:, None]
    rpy = None if after.truth_rpy is None else torch.where(mask, after.truth_rpy, before.truth_rpy)
    return QuadOut(
        torch.where(mask, after.truth_pos, before.truth_pos),
        torch.where(mask, after.truth_vel, before.truth_vel),
        torch.where(mask, after.est_pos, before.est_pos),
        torch.where(mask, after.est_vel, before.est_vel),
        torch.where(active, after.status, before.status),
        rpy,
    )
