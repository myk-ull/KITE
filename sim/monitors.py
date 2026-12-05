"""Per-episode counters for the scoped tick events and vehicle limits."""

import torch

from contracts.api import messages as msg


class Monitors:
    def __init__(self, clock, zeros):
        self.clock = clock
        self.low_speed = self.saturation = self.guard_clamps = self.brain_steps = self.guard_nonfinite = zeros.long()
        self.nonfinite_fw_goal = zeros.long()
        self.min_n = self.max_n = self.max_abs_beta = self.min_agl = self.min_sep = zeros

    def reset(self, mask, fw, quad):
        self.min_n = torch.where(mask, fw.load, self.min_n)
        self.max_n = torch.where(mask, fw.load, self.max_n)
        self.max_abs_beta = torch.where(mask, fw.beta.abs(), self.max_abs_beta)
        self.min_agl = torch.where(mask, fw.agl, self.min_agl)
        self.min_sep = torch.where(mask, (fw.pos[:, :2] - quad.truth_pos[:, :2]).norm(dim=-1), self.min_sep)
        self.low_speed = torch.where(mask, 0, self.low_speed)
        self.saturation = torch.where(mask, 0, self.saturation)
        self.guard_clamps = torch.where(mask, 0, self.guard_clamps)
        self.guard_nonfinite = torch.where(mask, 0, self.guard_nonfinite)
        self.brain_steps = torch.where(mask, 0, self.brain_steps)
        self.nonfinite_fw_goal = torch.where(mask, 0, self.nonfinite_fw_goal)

    def guidance(self, active, clamped, bad_fw, bad_quad):
        self.brain_steps = self.brain_steps + active
        self.guard_clamps = self.guard_clamps + (active & clamped)
        self.nonfinite_fw_goal = self.nonfinite_fw_goal + (active & bad_fw)
        self.guard_nonfinite = self.guard_nonfinite + (active & bad_quad)

    def step(self, fw, active, sep):
        self.low_speed = self.low_speed + (active & fw.below_grid)
        self.saturation = self.saturation + (active & fw.saturated)
        self.min_n = torch.where(active, torch.fmin(self.min_n, fw.load), self.min_n)
        self.max_n = torch.where(active, torch.fmax(self.max_n, fw.load), self.max_n)
        self.max_abs_beta = torch.where(active, torch.fmax(self.max_abs_beta, fw.beta.abs()), self.max_abs_beta)
        self.min_agl = torch.where(active, torch.fmin(self.min_agl, fw.agl), self.min_agl)
        self.min_sep = torch.where(active, torch.fmin(self.min_sep, sep), self.min_sep)

    def summary(self, state, fw, slots, events, ended, gate_totals):
        stats = {
            "duration_s": state.tick * self.clock.dt,
            "min_sep": self.min_sep,
            "min_n": self.min_n,
            "max_n": self.max_n,
            "max_abs_beta": self.max_abs_beta,
            "min_agl": self.min_agl,
            "charge_used_ah": fw.battery_used,
            "low_speed_fraction": self.low_speed / state.tick.clamp_min(1),
            "saturation_fraction": self.saturation / state.tick.clamp_min(1),
            "guard_clamp_fraction": self.guard_clamps / self.brain_steps.clamp_min(1),
            "nonfinite_fw_goals": self.nonfinite_fw_goal,
            "nonfinite_quad_goals": self.guard_nonfinite,
            "outcome_disagreement": state.outcome != state.outcome_est,
            "fw_model_exit": events[:, msg.EV_FW_MODEL_EXIT],
            "fw_structural": events[:, msg.EV_FW_STRUCTURAL],
            "design_fallback": state.design_rejected,
            "layout": slots.layout,
            "pool_pass_rate": gate_totals[-2] / gate_totals[-1].clamp_min(1) + torch.zeros_like(self.min_n),
        }
        return {key: torch.where(ended, value, 0) for key, value in stats.items()}
