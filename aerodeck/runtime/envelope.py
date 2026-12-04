"""Polar-derived envelope estimates and their coverage flags."""

import numpy as np
import torch

from aerodeck import schema
from aerodeck.surrogate.loss import ATTACHED, alpha_slopes
from .deck import GRAVITY, RHO0
from .sim import STEP_SPEED_FRAC_TOL

BETA_ZERO = len(schema.BETA_RAD) // 2
# Project choice: 25 speed samples bracket roots without expensive trim at every
# point. A separate constrained trim checks the interior and both endpoints.
SWEEP_POINTS = 25
# FAA Airplane Flying Handbook, FAA-H-8083-3C, Ch. 9, normal approach speed
# convention of 1.3 Vso. We use it as a project choice for the low trim speed.
STALL_MARGIN = 1.3


def finite_reciprocal(value):
    return torch.where(value != 0, value.reciprocal(), torch.nan)


def _speed_interpolation(values, grid, speed):
    j = (torch.searchsorted(grid, speed.contiguous(), right=True) - 1).clamp(0, len(grid) - 2)
    weight = (speed - grid[j]) / (grid[j + 1] - grid[j])
    return torch.lerp(values[..., j], values[..., j + 1], weight)


def _crossing(y, axis, possible, *, last=False):
    """Linear root of samples along the last axis, with missing-root flag."""
    positions = torch.arange(possible.shape[-1], device=y.device)
    found = possible.any(-1)
    if last:
        i = torch.where(possible, positions, 0).amax(-1)
    else:
        i = torch.where(possible, positions, len(positions) - 1).amin(-1)
    low = y.gather(-1, i[..., None]).squeeze(-1)
    high = y.gather(-1, (i + 1)[..., None]).squeeze(-1)
    fraction = -low / torch.where(high != low, high - low, 1)
    if axis.ndim == 1:
        a, b = axis[i], axis[i + 1]
    else:
        a = axis.gather(-1, i[..., None]).squeeze(-1)
        b = axis.gather(-1, (i + 1)[..., None]).squeeze(-1)
    return torch.where(found, torch.lerp(a, b, fraction), torch.nan), i, fraction, found


def _along_last(values, lower, weight):
    a = values.gather(-1, lower[..., None]).squeeze(-1)
    b = values.gather(-1, (lower + 1)[..., None]).squeeze(-1)
    return torch.lerp(a, b, weight)


def neutral_points(aero):
    slopes = alpha_slopes(aero["static"])
    chord = aero["refs"][:, 2]
    reference = aero["refs"][:, 3]
    return reference[:, None] + chord[:, None] * slopes[:, 4] * finite_reciprocal(slopes[:, 0])


def envelope(deck, rho=RHO0, *, tier1_covered_envelope=False):
    device, dtype = deck.static.device, deck.static.dtype
    vaero = deck._static_interp.axes[2]
    vpower, tgrid = deck._power_interp.axes
    lower, upper = torch.maximum(vaero[0], vpower[0]), torch.minimum(vaero[-1], vpower[-1])
    if not bool(lower < upper):
        raise ValueError("aero and powertrain speed grids have no overlapping interval")
    sweep = torch.lerp(lower, upper, torch.linspace(0, 1, SWEEP_POINTS, device=device, dtype=dtype))
    alpha = torch.as_tensor(schema.ALPHA_RAD[ATTACHED], device=device, dtype=dtype)
    mask = torch.as_tensor(np.flatnonzero(ATTACHED), device=device)
    # Longitudinal polar at beta=0, neutral controls, body rates=0.
    polar = deck.static[:, :2, :, BETA_ZERO].index_select(2, mask)
    cl, cd = _speed_interpolation(polar, vaero, sweep).unbind(1)
    weight = deck.mass * GRAVITY
    q_s = 0.5 * rho * deck.refs[:, :1] * sweep.square()
    lift, drag = (coeff * q_s[:, None] for coeff in (cl, cd))
    lift_residual = lift - weight[:, None, None]
    stall_residual = lift_residual.amax(dim=1)
    stall, _, _, has_stall = _crossing(
        stall_residual, sweep, (stall_residual[:, :-1] <= 0) & (stall_residual[:, 1:] >= 0)
    )
    below = stall_residual[:, 0] >= 0
    # At below-grid stalls only, use the end-knot CLmax and mark it as an estimate.
    edge_stall = (weight / (0.5 * rho * deck.refs[:, 0] * cl[:, :, 0].amax(1))).sqrt()
    stall = torch.where(has_stall, stall, torch.where(below, edge_stall, torch.nan))

    residual = lift_residual.transpose(1, 2)
    crossing = (residual[..., :-1] <= 0) & (residual[..., 1:] >= 0)
    alpha_level, a_i, a_w, lift_ok = _crossing(residual, alpha, crossing)
    drag_level = _along_last(drag.transpose(1, 2), a_i, a_w)

    thrust, electrical = (_speed_interpolation(deck.power[key].transpose(-1, -2), vpower, sweep)
                          .transpose(-1, -2) for key in ("thrust", "power"))
    projected = (deck.thrust_axis[:, 0, None] * alpha_level.cos()
                 + deck.thrust_axis[:, 2, None] * alpha_level.sin())
    thrust = thrust * projected[..., None]
    thrust_margin = thrust.amax(-1) - drag_level
    can_level = lift_ok & (thrust_margin >= 0)
    max_level, _, _, has_power_crossing = _crossing(
        thrust_margin, sweep, can_level[:, :-1] & lift_ok[:, 1:] & (thrust_margin[:, 1:] <= 0),
        last=True
    )
    censored = can_level[:, -1]
    max_level = torch.where(censored, torch.nan, max_level)
    # Project choice: report a small-climb-angle excess-power estimate on the
    # neutral-control level polar, with no structural or artificial rate cap.
    climb = torch.where(lift_ok, thrust_margin * sweep / weight[:, None], -torch.inf).amax(-1)
    climb = torch.where(lift_ok.any(-1), climb, torch.nan)
    surplus = thrust - drag_level[..., None]
    _, t_i, t_w, t_ok = _crossing(surplus, tgrid, (surplus[..., :-1] <= 0) & (surplus[..., 1:] >= 0))
    needed_power = _along_last(electrical, t_i, t_w)
    ok_power = lift_ok & t_ok & (needed_power > 0)
    min_power, min_i = torch.where(ok_power, needed_power, torch.inf).min(-1)
    # Wh / W gives hours; use 3600 SI seconds per hour. This is ideal
    # catalogue-energy endurance under the analytic battery model.
    energy = deck.power.get("energy_wh")
    endurance = (energy / min_power * 3600) if energy is not None else torch.full_like(min_power, torch.nan)
    endurance = torch.where(torch.isfinite(min_power), endurance, torch.nan)

    # Reference speed is the middle published O3 aero knot, 16 m/s.
    reference_speed = vaero[len(vaero) // 2]
    ref_speed = reference_speed.expand(len(deck))
    reference_qs = 0.5 * rho * deck.refs[:, :1] * reference_speed.square()
    ref_cl, ref_cd = deck.static[:, :2, :, BETA_ZERO, len(vaero) // 2].index_select(2, mask).unbind(1)
    ref_thrust, out = deck.power_at(ref_speed, tgrid[-1].expand_as(ref_speed))
    ref_projected = deck.thrust_axis[:, 0, None] * alpha.cos() + deck.thrust_axis[:, 2, None] * alpha.sin()
    possible_lift = torch.where(ref_cd * reference_qs <= ref_thrust[:, :1] * ref_projected,
                                ref_cl * reference_qs, -torch.inf).amax(-1)
    load_factor = possible_lift / weight
    turn = torch.where((load_factor >= 1) & ~out,
                       GRAVITY / ref_speed * (load_factor.square() - 1).sqrt(), torch.nan)

    stall_margin_speed = stall * STALL_MARGIN
    supported_start = torch.maximum(stall_margin_speed, lower)
    first_feasible = torch.where(can_level, sweep, torch.inf).amin(-1)
    last_feasible = torch.where(can_level, sweep, -torch.inf).amax(-1)
    start = torch.maximum(supported_start, first_feasible)
    end = torch.where(torch.isfinite(max_level), max_level, last_feasible)
    has_sweep = torch.isfinite(start) & torch.isfinite(end) & (start < end)
    covered = has_sweep & has_power_crossing & ~censored & (stall_margin_speed >= lower)
    max_level_lower_bound = torch.where(censored, upper, max_level)
    tier1_censored = censored | (stall_margin_speed < lower)
    probe_upper = upper
    if tier1_covered_envelope:
        # Project choice: reserve a fraction of the upper grid speed equal to
        # the reference step's final speed tolerance. A positive excursion of
        # that fraction of trim speed then fits strictly inside the grid.
        # Larger transient excursions still trigger the hard grid-exit check.
        probe_upper = upper * (1 - STEP_SPEED_FRAC_TOL)
        tier1_censored = tier1_censored | (max_level_lower_bound > probe_upper)
        start, end = supported_start, torch.minimum(max_level_lower_bound, probe_upper)
        has_sweep = torch.isfinite(start) & torch.isfinite(end) & (start < end)
    # Fall back to grid-spanning debug speeds for designs with no feasible envelope.
    # The availability flag prevents fallback trims qualifying as flyable.
    start = torch.where(has_sweep, start, lower)
    end = torch.where(has_sweep, end, probe_upper)
    speeds = torch.lerp(start[:, None], end[:, None],
                        torch.linspace(0, 1, len(schema.V_MS), device=device, dtype=dtype))

    ld = torch.where(cd > 0, cl / cd, -torch.inf).flatten(1).amax(-1)
    ld = torch.where(torch.isfinite(ld), ld, torch.nan)
    np_grid = neutral_points(deck._aero)
    return speeds, dict(static_margin=(deck.cg[:, :1] - np_grid) / deck.refs[:, 2:3],
                        neutral_point=np_grid, max_LD=ld,
                        stall_speed=stall, stall_outside_grid=~has_stall,
                        max_level_speed=max_level, max_level_speed_censored=censored,
                        max_level_speed_lower_bound=max_level_lower_bound,
                        best_climb_rate=climb, sustained_turn_rate=turn,
                        turn_reference_speed=ref_speed, endurance_seconds=endurance,
                        best_endurance_speed=torch.where(torch.isfinite(min_power), sweep[min_i], torch.nan),
                        envelope_covered=covered, tier1_envelope_available=has_sweep,
                        tier1_envelope_censored=tier1_censored)
