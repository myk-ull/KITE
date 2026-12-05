"""Tick-level physical and geometric events and outcome precedence."""

from dataclasses import dataclass

import torch

from contracts.api import messages as msg

from .config import QUAD_COLLISION_RADIUS_M


def fixedwing_collision_radius_m(span_m):
    """The fixed-wing sphere radius is half its design span (plan-sim §10.2)."""
    return span_m / 2


@dataclass
class Judgement:
    events: torch.Tensor
    outcome: torch.Tensor
    winner: torch.Tensor
    reason: torch.Tensor
    outcome_est: torch.Tensor
    truth_sep: torch.Tensor
    truth_sep_3d: torch.Tensor


def _terminal_wins(cfg, fw_bad, quad_bad, reach, tag, timeout):
    terminal = fw_bad | quad_bad | timeout | (reach & cfg.terminate_reached) | (tag & ~quad_bad & cfg.terminate_tagged)
    return reach & terminal, tag & terminal


def _outcome(fw_bad, quad_bad, fw_reason, quad_reason, reach, tag, timeout):
    code = torch.where(timeout, msg.TIMEOUT, msg.ONGOING)
    reason = torch.where(timeout, msg.EV_TIMEOUT + 1, 0)
    code = torch.where(fw_bad, msg.CRASH_FW, code)
    reason = torch.where(fw_bad, fw_reason, reason)
    code = torch.where(quad_bad, torch.where(fw_bad, msg.CRASH_BOTH, msg.CRASH_QUAD), code)
    reason = torch.where(quad_bad & ~fw_bad, quad_reason, reason)

    # Reached and tagged are wins only for a body that is still live.
    won_tag = tag & ~quad_bad
    won_reach = reach & ~fw_bad & ~won_tag
    code = torch.where(won_tag, msg.TAGGED, torch.where(won_reach, msg.REACHED, code))
    reason = torch.where(won_tag, msg.EV_TAGGED + 1, torch.where(won_reach, msg.EV_REACHED + 1, reason))
    winner = torch.where(won_tag, msg.QUAD, torch.where(won_reach, msg.FIXEDWING, msg.NONE))
    return code, winner, reason


def judge(cfg, timeout_tick, state, fw, quad, active, battery_event, *, fixedwing_radius_m, quad_ceiling_m):
    """Judge one physics tick. The quad wins only by a truth 3D sphere-sphere collision (plan-sim §10.2, S20)."""
    deadline = state.tick >= timeout_tick
    speed_exit = fw.exit_axes.any(-1) | (fw.off_map & ~fw.nonfinite)
    structural = (fw.load > cfg.max_load) | (fw.load < cfg.min_load)
    fw_bad = fw.ground | structural | speed_exit | fw.nonfinite
    truth_finite = torch.isfinite(quad.truth_pos).all(-1) & torch.isfinite(quad.truth_vel).all(-1)
    est_finite = torch.isfinite(quad.est_pos).all(-1) & torch.isfinite(quad.est_vel).all(-1)
    if quad.truth_rpy is not None:
        truth_finite = truth_finite & torch.isfinite(quad.truth_rpy).all(-1)
    # The room floor is the quad's physical contact surface (§8.3).
    ground = quad.truth_pos[:, 2] <= 0
    est_ground = quad.est_pos[:, 2] <= 0
    quad_status = quad.status != 0
    quad_nonfinite = ~truth_finite
    # The quad's vertical limit is the room fence top (deploy RoomConfig) in the game frame.
    above_fence = quad.truth_pos[:, 2] > quad_ceiling_m
    est_above_fence = quad.est_pos[:, 2] > quad_ceiling_m
    if cfg.enforce_quad_nogo:
        marker_xy = state.marker[:, :2]
        quad_nogo = (quad.truth_pos[:, :2] - marker_xy).norm(dim=-1) < cfg.start_nogo_m
        est_nogo = (quad.est_pos[:, :2] - marker_xy).norm(dim=-1) < cfg.start_nogo_m
    else:
        quad_nogo = est_nogo = torch.zeros_like(active)
    quad_bad = quad_nonfinite | ground | above_fence | quad_status | quad_nogo
    delta = fw.pos - quad.truth_pos
    delta_est = fw.pos - quad.est_pos
    sep = delta[:, :2].norm(dim=-1)
    sep_3d = delta.norm(dim=-1)
    to_marker = fw.pos - state.marker
    if not cfg.reach_in_3d:  # Legacy replay manifests.
        to_marker = to_marker[:, :2]
    reach = (to_marker.norm(dim=-1) <= cfg.reach_m) & ~fw_bad
    # Collision: the two spheres touch (fixed-wing: half span; quad: Crazyflie 2.1+ radius with props x50).
    contact_radius = fixedwing_radius_m + QUAD_COLLISION_RADIUS_M
    tag = sep_3d <= contact_radius
    tag_est = delta_est.norm(dim=-1) <= contact_radius
    fw_reason = torch.where(speed_exit, msg.EV_FW_MODEL_EXIT + 1, 0)
    fw_reason = torch.where(structural, msg.EV_FW_STRUCTURAL + 1, fw_reason)
    fw_reason = torch.where(fw.ground, msg.EV_FW_GROUND + 1, fw_reason)
    fw_reason = torch.where(fw.nonfinite, msg.EV_NONFINITE + 1, fw_reason)
    quad_reason = torch.where(quad_nogo, msg.EV_QUAD_NOGO + 1, 0)
    quad_reason = torch.where(above_fence, msg.EV_QUAD_FENCE + 1, quad_reason)
    quad_reason = torch.where(quad_status, msg.EV_QUAD_STATUS + 1, quad_reason)
    quad_reason = torch.where(ground, msg.EV_QUAD_GROUND + 1, quad_reason)
    quad_reason = torch.where(quad_nonfinite, msg.EV_NONFINITE + 1, quad_reason)
    wins = _terminal_wins(cfg, fw_bad, quad_bad, reach, tag, deadline)
    outcome, winner, reason = _outcome(fw_bad, quad_bad, fw_reason, quad_reason, *wins, deadline)
    est_bad = ~est_finite | est_ground | est_above_fence | quad_status | est_nogo
    est_wins = _terminal_wins(cfg, fw_bad, est_bad, reach, tag_est, deadline)
    outcome_est, _, _ = _outcome(fw_bad, est_bad, fw_reason, quad_reason, *est_wins, deadline)
    no_event = torch.zeros_like(active)
    events = (
        torch.stack(
            (
                reach,
                tag,
                deadline,
                fw.ground,
                structural,
                speed_exit,
                no_event,
                above_fence,
                no_event,
                no_event,
                no_event,
                no_event,
                quad_nogo,
                quad_status,
                fw.nonfinite | quad_nonfinite,
                no_event,  # Reserved legacy tripwire event index.
                battery_event,
                ground,
            ),
            -1,
        )
        & active[:, None]
    )
    return Judgement(events, outcome, winner, reason, outcome_est, sep, sep_3d)
