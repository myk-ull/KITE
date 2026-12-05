"""Batched tensor layouts. Quantities use the game frame and seconds.

In the 3D collision rules, ``tagged`` signals contact between the vehicle
spheres. Its event and outcome codes are unchanged. ``tripwire`` is a reserved
legacy event slot.
"""

import torch

Track = torch.Tensor
Goal = torch.Tensor
Outcome = torch.Tensor

POS = slice(0, 3)
VEL = slice(3, 6)
X, Y, Z, VX, VY, VZ = range(6)
GOAL_POS, GOAL_VEL, GOAL_SIZE = POS, VEL, 6
TRACK_POS, TRACK_VEL, TRACK_VALID, TRACK_AGE_S, TRACK_SIZE = POS, VEL, 6, 7, 8
OUTCOME_WINNER, OUTCOME_REASON, OUTCOME_T_END, OUTCOME_MIN_SEP, OUTCOME_SIZE = 0, 1, 2, 3, 4

ONGOING, REACHED, TAGGED, TIMEOUT, CRASH_FW, CRASH_QUAD, CRASH_BOTH = range(7)
OUTCOME_NAMES = ("ongoing", "reached", "tagged", "timeout", "crash_fw", "crash_quad", "crash_both")
NONE, FIXEDWING, QUAD = range(3)
WINNER_NAMES = ("none", "fixed-wing", "quad")

EVENT_NAMES = (
    "reached",
    "tagged",
    "timeout",
    "fw_ground",
    "fw_structural",
    "fw_model_exit",
    "fw_band",
    "quad_fence",
    "quad_band",
    "quad_speed_foul",
    "quad_tilt_foul",
    "quad_tilt",
    "quad_nogo",
    "quad_status",
    "nonfinite",
    "tripwire",
    "fw_battery_empty",
    "quad_ground",
)
(
    EV_REACHED,
    EV_TAGGED,
    EV_TIMEOUT,
    EV_FW_GROUND,
    EV_FW_STRUCTURAL,
    EV_FW_MODEL_EXIT,
    EV_FW_BAND,
    EV_QUAD_FENCE,
    EV_QUAD_BAND,
    EV_QUAD_SPEED_FOUL,
    EV_QUAD_TILT_FOUL,
    EV_QUAD_TILT,
    EV_QUAD_NOGO,
    EV_QUAD_STATUS,
    EV_NONFINITE,
    EV_TRIPWIRE,
    EV_FW_BATTERY_EMPTY,
    EV_QUAD_GROUND,
) = range(len(EVENT_NAMES))
REASON_NAMES = ("none", *EVENT_NAMES)


def track(pos, vel, valid=None, age_s=None) -> Track:
    scalar = pos[..., :1]
    valid = torch.ones_like(scalar) if valid is None else valid[..., None].to(pos.dtype)
    age_s = torch.zeros_like(scalar) if age_s is None else age_s[..., None].to(pos.dtype)
    return torch.cat((pos, vel, valid, age_s), dim=-1)
