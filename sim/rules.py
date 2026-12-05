"""Tick-level physical and geometric events and outcome precedence."""

from dataclasses import dataclass

import torch

from contracts.api import messages as msg


@dataclass
class Judgement:
    events: torch.Tensor
    outcome: torch.Tensor
    winner: torch.Tensor
    reason: torch.Tensor
    outcome_est: torch.Tensor
    truth_sep: torch.Tensor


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


def judge(cfg, timeout_tick, state, fw, quad, active, battery_event):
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
    quad_nonfinite = ~truth_finite | ~est_finite
    quad_bad = quad_nonfinite | ground | quad_status
    sep = (fw.pos[:, :2] - quad.truth_pos[:, :2]).norm(dim=-1)
    sep_est = (fw.pos[:, :2] - quad.est_pos[:, :2]).norm(dim=-1)
    reach = ((fw.pos[:, :2] - state.marker[:, :2]).norm(dim=-1) <= cfg.reach_m) & ~fw_bad
    tag = sep <= cfg.tag_m
    tag_est = sep_est <= cfg.tag_m
    fw_reason = torch.where(speed_exit, msg.EV_FW_MODEL_EXIT + 1, 0)
    fw_reason = torch.where(structural, msg.EV_FW_STRUCTURAL + 1, fw_reason)
    fw_reason = torch.where(fw.ground, msg.EV_FW_GROUND + 1, fw_reason)
    fw_reason = torch.where(fw.nonfinite, msg.EV_NONFINITE + 1, fw_reason)
    quad_reason = torch.where(quad_status, msg.EV_QUAD_STATUS + 1, 0)
    quad_reason = torch.where(ground, msg.EV_QUAD_GROUND + 1, quad_reason)
    quad_reason = torch.where(quad_nonfinite, msg.EV_NONFINITE + 1, quad_reason)
    wins = _terminal_wins(cfg, fw_bad, quad_bad, reach, tag, deadline)
    outcome, winner, reason = _outcome(fw_bad, quad_bad, fw_reason, quad_reason, *wins, deadline)
    est_bad = ~est_finite | est_ground | quad_status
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
                no_event,
                no_event,
                no_event,
                no_event,
                no_event,
                no_event,
                quad_status,
                fw.nonfinite | quad_nonfinite,
                no_event,
                battery_event,
                ground,
            ),
            -1,
        )
        & active[:, None]
    )
    return Judgement(events, outcome, winner, reason, outcome_est, sep)
