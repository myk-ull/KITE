"""Batched game rewards from plan-sim §10.4."""

from dataclasses import dataclass
from math import ceil, isnan, sqrt

import torch

from contracts.api import LENGTH_SCALE, QUAD_GOAL_SPEED_MPS
from contracts.api import messages as msg
from fixedwing.api import SPEED_MAX

TIME_COST = 0.2  # Plan-sim §10.4 / S14, total through the deadline.
SHAPING_BUDGET = 0.1  # Plan-sim §10.4, per side and episode.
SMOOTHNESS_BUDGET = 0.05  # Plan-sim §10.4, per side and episode.
CRASH_PENALTY = -5.0  # Plan-sim §10.4, includes own fouls.
# Soft guards (user, 2026-12-05): a per-side cost that grows as a vehicle nears its own hard limits, so RL keeps a
# margin before the crash penalty. OPEN: total per side and episode when sitting on a limit for the whole episode.
# It must stay under the terminal-ordering gap without it (0.150, verify_ordering) so an outcome never outranks a
# better one; 0.1 leaves a 0.05 margin.
BOUNDARY_BUDGET = 0.1
GRAVITY_MPS2 = 9.80665
# Quad onset distance = how far it travels before it can react, plus its estimate error (same reserve as the
# teacher's no-go hold): Goal speed limit x response time (fitted_v1.plant.json pitch +10 deg p90 rise time)
# + the brain interval, + MLP #2 mean estimate error (plan-quad §7.3, 0.13 room m).
QUAD_RESPONSE_S = 0.33864099365472794
QUAD_ESTIMATE_MARGIN_M = 0.13 * LENGTH_SCALE


def boundary_proximity(fw, quad_pos, marker, *, max_load, min_load, ceiling_m, nogo_m, brain_dt, load_fraction):
    """Per side, how close each vehicle is to its nearest hard limit: 0 = clear, 1 = at the limit."""
    relu = torch.relu
    # Fixed-wing ground: onset at the tightest pull-up radius at its current speed within the structural limit.
    pull_up = fw.speed.square() / (GRAVITY_MPS2 * sqrt(max_load**2 - 1))
    ground = relu(1 - fw.agl / pull_up.clamp_min(1e-3))
    onset_hi = 1 + load_fraction * (max_load - 1)
    onset_lo = 1 + load_fraction * (min_load - 1)
    load = torch.maximum(relu((fw.load - onset_hi) / (max_load - onset_hi)),
                         relu((onset_lo - fw.load) / (onset_lo - min_load)))
    fw_near = torch.maximum(ground, load)
    # Quad: fence top, floor and the no-go ring, each with the response-distance onset.
    onset = QUAD_GOAL_SPEED_MPS * (QUAD_RESPONSE_S + brain_dt) + QUAD_ESTIMATE_MARGIN_M
    z = quad_pos[:, 2]
    ring = (quad_pos[:, :2] - marker[:, :2]).norm(dim=-1) - nogo_m
    quad_near = torch.stack((ceiling_m - z, z, ring), -1).div(onset).neg().add(1).relu().amax(-1)
    return torch.stack((fw_near, quad_near), -1).nan_to_num(nan=1.0).clamp(0, 1)
# S24 (user, 2026-12-05): only a hit (quad) or a reach (fixed-wing) pays. A timeout pays neither side, and the
# other side's crash pays nothing; own crashes and fouls stay at CRASH_PENALTY.
TERMINAL = {
    msg.REACHED: (1.0, -1.0),
    msg.TAGGED: (-1.0, 1.0),
    msg.TIMEOUT: (0.0, 0.0),
    msg.CRASH_FW: (CRASH_PENALTY, 0.0),
    msg.CRASH_QUAD: (0.0, CRASH_PENALTY),
    msg.CRASH_BOTH: (CRASH_PENALTY, CRASH_PENALTY),
}


def pilot_reward(path_error, secondary_error, path_scale, secondary_scale, delta_cost,
                 ticks, deadline, failed, captured):
    """Phase A cost with one episode budget per tracking term.

    Each ratio is bounded by its path-relative scale. The reach value sets
    the budget for geometric and secondary tracking, while §10.4's
    smoothness budget sets the residual cost. Pay the worst remaining cost
    on physical termination so ending early cannot erase dense costs.
    """
    track = path_error / (path_scale + path_error)
    secondary = secondary_error / (secondary_scale + secondary_error)
    track = torch.where(torch.isfinite(track), track, 1.0)
    secondary = torch.where(torch.isfinite(secondary), secondary, 1.0)
    cost = TERMINAL[msg.REACHED][0] * (track + secondary) + SMOOTHNESS_BUDGET * delta_cost
    worst = 2 * TERMINAL[msg.REACHED][0] + SMOOTHNESS_BUDGET
    remaining = (deadline - ticks[1]) / deadline
    elapsed = (ticks[1] - ticks[0]) / deadline
    return (
        -cost * elapsed
        + torch.where(failed, CRASH_PENALTY - worst * remaining, 0.0)
        + torch.where(captured, TERMINAL[msg.REACHED][0], 0.0)
    )


@dataclass(frozen=True)
class RewardConfig:
    # OPEN: no source for the game discount. PPO's provisional 0.99 per
    # 10 Hz decision corresponds to this discount per second.
    gamma_per_second: float = 0.99**10

    def __post_init__(self):
        if not 0 < self.gamma_per_second <= 1:
            raise ValueError("gamma_per_second must be in (0, 1]")


def own_failures(fw, quad, events):
    """Resolve each side's failures even when the outcome records a win."""
    fw_failed = fw.nonfinite | events[:, msg.EV_TRIPWIRE]
    for event in (msg.EV_FW_GROUND, msg.EV_FW_STRUCTURAL, msg.EV_FW_MODEL_EXIT, msg.EV_FW_BAND):
        fw_failed = fw_failed | events[:, event]
    quad_failed = events[:, msg.EV_TRIPWIRE]
    for state in (quad.truth_pos, quad.truth_vel, quad.est_pos, quad.est_vel, quad.truth_rpy):
        if state is not None:
            quad_failed = quad_failed | ~torch.isfinite(state).all(-1)
    for event in (
        msg.EV_QUAD_GROUND, msg.EV_QUAD_FENCE, msg.EV_QUAD_BAND, msg.EV_QUAD_SPEED_FOUL,
        msg.EV_QUAD_TILT_FOUL, msg.EV_QUAD_TILT, msg.EV_QUAD_NOGO, msg.EV_QUAD_STATUS,
    ):
        quad_failed = quad_failed | events[:, event]
    return torch.stack((fw_failed, quad_failed), dim=1)


class GameRewards:
    """Reward one live transition per lane, including partial terminal steps."""

    def __init__(self, cfg, timeout_tick, device, n, reward_cfg=RewardConfig()):
        self.timeout_tick = timeout_tick
        self.ticks_per_step = cfg.clock.ticks_per_step
        self.gamma_per_tick = reward_cfg.gamma_per_second**cfg.clock.dt
        steps = ceil(timeout_tick / self.ticks_per_step)
        gamma = reward_cfg.gamma_per_second**cfg.clock.brain_dt
        # For potentials in [-1, 0] the undiscounted episode sum is
        # -Phi(start) + (gamma - 1) sum(Phi(intermediate)), even during a fade.
        self.potential_scale = SHAPING_BUDGET / (1 + (1 - gamma) * (steps - 1))
        # Reachable horizontal distances: initial range, deck speed limit
        # over the deadline, and the quad's game-frame room diagonal radius.
        fw_max = cfg.start.range_max_m + SPEED_MAX * timeout_tick * cfg.clock.dt
        # Plan-sim §8.3: one room metre spans 50 game metres.
        room_radius = sqrt(2) * cfg.world.room.half_width_m * LENGTH_SCALE
        self.max_distance = torch.tensor((fw_max, fw_max + room_radius), device=device, dtype=torch.float32)
        self.reach_m = cfg.rules.reach_m
        self.brain_dt = cfg.clock.brain_dt
        self.table = torch.tensor(
            [(0.0, 0.0) if code == msg.ONGOING else TERMINAL[code] for code in range(len(msg.OUTCOME_NAMES))],
            device=device,
            dtype=torch.float32,
        )
        self.previous_potential = self.table.new_zeros((n, 2))
        self.previous_goals = self.table.new_zeros((n, 2, msg.GOAL_SIZE))
        self.previous_goal_change = torch.zeros_like(self.previous_goals)
        self.previous_position_accel = torch.zeros_like(self.previous_goals[..., msg.GOAL_POS])

    def potential(self, fw_pos, quad_pos, marker):
        distance = torch.stack((
            (fw_pos - marker).norm(dim=-1),
            # 3D: the quad wins only by contact (S20), so its potential is the 3D separation.
            (quad_pos - fw_pos).norm(dim=-1),
        ), dim=-1)
        return -(distance / self.max_distance).nan_to_num(nan=0, posinf=1).clamp(0, 1) * self.potential_scale

    def step(
        self, *, tick_before, tick_after, active, outcome, previous_potential, next_potential,
        fw_goal, quad_goal, own_failure, shaping_scale=1.0, boundary=None,
    ):
        """Pay the truth outcome once and charge for ticks actually advanced."""
        # Use a scalar kernel argument for Python values. Tensor schedules
        # supplied by a trainer must already reside on the simulation device.
        if torch.is_tensor(shaping_scale):
            if shaping_scale.device != self.table.device or shaping_scale.ndim != 0:
                raise ValueError("shaping_scale must be scalar and on the simulation device")
            scale = shaping_scale.to(self.table.dtype).nan_to_num(nan=0).clamp(0, 1)
        else:
            scale = 0.0 if isnan(shaping_scale) else min(1.0, max(0.0, shaping_scale))
        starting = tick_before == 0
        ended = active & (outcome != msg.ONGOING)
        ticks = tick_after - tick_before
        fraction = ticks.to(self.table.dtype) / self.timeout_tick
        previous = torch.where(starting[:, None], scale * previous_potential, self.previous_potential)
        following = torch.where(ended[:, None], 0.0, scale * next_potential)
        shaping = self.gamma_per_tick ** ticks[:, None] * following - previous
        self.previous_potential = torch.where(active[:, None], following, self.previous_potential)

        goals = torch.stack((fw_goal, quad_goal), dim=1)
        change = goals - self.previous_goals
        second_difference = change - self.previous_goal_change
        position_accel = second_difference[..., msg.GOAL_POS]
        position_jerk = position_accel - self.previous_position_accel
        # Third position difference and second velocity difference express
        # jerk as travel over a brain interval, scaled by the P2 reach radius.
        magnitude = (
            position_jerk.norm(dim=-1)
            + self.brain_dt * second_difference[..., msg.GOAL_VEL].norm(dim=-1)
        ) / self.reach_m
        smoothness = SMOOTHNESS_BUDGET * fraction[:, None] * magnitude.nan_to_num().clamp(0, 1)
        # Three prior Goals from this episode are needed for the finite difference.
        smoothness = torch.where((tick_before >= 3 * self.ticks_per_step)[:, None], smoothness, 0.0)
        self.previous_goals = torch.where(active[:, None, None], goals, self.previous_goals)
        self.previous_goal_change = torch.where(active[:, None, None], change, self.previous_goal_change)
        self.previous_position_accel = torch.where(active[:, None, None], position_accel, self.previous_position_accel)

        # The outcome can name a winner on the same tick the other side
        # crashes. The crashed side still gets its own failure penalty.
        terminal = torch.where(own_failure, CRASH_PENALTY, self.table.index_select(0, outcome))
        reward = shaping - fraction[:, None] * TIME_COST - smoothness
        if boundary is not None:
            reward = reward - BOUNDARY_BUDGET * fraction[:, None] * boundary
        return torch.where(active[:, None], reward + torch.where(ended[:, None], terminal, 0.0), 0.0)


def verify_ordering(timeout_tick):
    """Numerically check all terminal tick pairs via each outcome's extrema."""
    ticks = torch.arange(1, timeout_tick + 1, dtype=torch.float64) / timeout_tick
    crash = CRASH_PENALTY
    orders = (
        (TERMINAL[msg.REACHED][0], TERMINAL[msg.TIMEOUT][0], TERMINAL[msg.TAGGED][0], crash),
        (TERMINAL[msg.TAGGED][1], TERMINAL[msg.TIMEOUT][1], TERMINAL[msg.REACHED][1], crash),
    )
    gaps = {}
    for side, values in zip(("fixedwing", "quad"), orders, strict=True):
        base = torch.tensor(values, dtype=ticks.dtype)[:, None] - TIME_COST * ticks
        base[1, :-1] = base[1, -1]  # Timeout only occurs at the deadline.
        lo = (base - (SMOOTHNESS_BUDGET + BOUNDARY_BUDGET) * ticks).amin(dim=1)
        hi = (base + SHAPING_BUDGET).amax(dim=1)
        minimum = (lo[:-1] - hi[1:]).min().item()
        if minimum <= 0:
            raise AssertionError(f"{side} outcome ordering overlaps by {-minimum:g}")
        gaps[side] = minimum
    return gaps
