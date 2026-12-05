"""Level-flight continuation and aerodynamic diagnostics."""

from dataclasses import dataclass
from enum import IntEnum
from math import ceil

import torch

from aerodeck import schema
from aerodeck.surrogate.loss import ATTACHED_SLICE, alpha_slopes
from .deck import GRAVITY, RHO0
from .trim import longitudinal_initial, longitudinal_trim

BETA_ZERO = len(schema.BETA_RAD) // 2
# Existing polar sampling resolution for the reporting-only descriptors.
SWEEP_POINTS = 25
# MIL-F-8785C §3.1.7, Table I, Category B, Descent (D), V_omin: "1.4 V_S".
# §3.1.8.1 defines the separate maximum service speed. Use the thrust
# endpoint for V_omax per plan-aerodeck §9.1.
STALL_MARGIN = 1.4


@dataclass(frozen=True)
class EnvelopeConfig:
    # OPEN: no source. Reuse the former 8–32 m/s sweep's 1 m/s spacing
    # as the initial continuation spacing until it is calibrated.
    continuation_points: int = SWEEP_POINTS
    # OPEN: no source. Refine each transition to 1/1024 of its initial bracket.
    boundary_refinements: int = 10
    # OPEN: no source. §9.1(5) leaves top probe spacing to command design.
    # Measure this fraction inward from V_omax toward the geometric midpoint.
    top_probe_inset: float = 0.10

    def __post_init__(self):
        if self.continuation_points < 3 or self.boundary_refinements < 1:
            raise ValueError("continuation requires at least three samples and a boundary refinement")
        if not 0 < self.top_probe_inset < 1:
            raise ValueError("top_probe_inset must be between zero and one")


class StopReason(IntEnum):
    NOT_EVALUATED = 0
    THRUST = 1
    PITCH_CONTROL = 2
    ATTACHED_FLOW = 3
    NO_EQUILIBRIUM = 4
    TABLE_LIMIT = 5


ENVELOPE_FIELDS = ("v_s", "v_omin", "v_omax", "up_stop", "down_stop", "control_limited")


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


def _polar_descriptors(deck, rho):
    device, dtype = deck.static.device, deck.static.dtype
    vaero = deck._static_interp.axes[2]
    vpower, tgrid = deck._power_interp.axes
    lower, upper = torch.maximum(vaero[0], vpower[0]), torch.minimum(vaero[-1], vpower[-1])
    if not bool(lower < upper):
        raise ValueError("aero and powertrain speed grids have no overlapping interval")
    sweep = torch.lerp(lower, upper, torch.linspace(0, 1, SWEEP_POINTS, device=device, dtype=dtype))
    alpha = deck._static_interp.axes[0][ATTACHED_SLICE]
    # Longitudinal polar at beta=0, neutral controls, body rates=0.
    polar = deck.static[:, :2, ATTACHED_SLICE, BETA_ZERO]
    cl, cd = _speed_interpolation(polar, vaero, sweep).unbind(1)
    weight = deck.mass * GRAVITY
    q_s = 0.5 * rho * deck.refs[:, :1] * sweep.square()
    lift, drag = (coeff * q_s[:, None] for coeff in (cl, cd))
    lift_residual = lift - weight[:, None, None]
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
    ref_cl, ref_cd = deck.static[:, :2, ATTACHED_SLICE, BETA_ZERO, len(vaero) // 2].unbind(1)
    ref_thrust, out = deck.power_at(ref_speed, tgrid[-1].expand_as(ref_speed))
    ref_projected = deck.thrust_axis[:, 0, None] * alpha.cos() + deck.thrust_axis[:, 2, None] * alpha.sin()
    possible_lift = torch.where(ref_cd * reference_qs <= ref_thrust[:, :1] * ref_projected,
                                ref_cl * reference_qs, -torch.inf).amax(-1)
    load_factor = possible_lift / weight
    turn = torch.where((load_factor >= 1) & ~out,
                       GRAVITY / ref_speed * (load_factor.square() - 1).sqrt(), torch.nan)

    ld = torch.where(cd > 0, cl / cd, -torch.inf).flatten(1).amax(-1)
    ld = torch.where(torch.isfinite(ld), ld, torch.nan)
    np_grid = neutral_points(deck._aero)
    return dict(static_margin=(deck.cg[:, :1] - np_grid) / deck.refs[:, 2:3],
                neutral_point=np_grid, max_LD=ld, best_climb_rate=climb,
                sustained_turn_rate=turn, turn_reference_speed=ref_speed, endurance_seconds=endurance,
                best_endurance_speed=torch.where(torch.isfinite(min_power), sweep[min_i], torch.nan))


def _clmax_alpha(polar, grid, angles, speed):
    # Linear table interpolation cannot peak between adjacent alpha knots.
    i = (torch.searchsorted(grid, speed.contiguous(), right=True) - 1).clamp(0, len(grid) - 2)
    design = torch.arange(len(polar), device=speed.device).view(len(polar), *(1,) * (speed.ndim - 1))
    weight = ((speed - grid[i]) / (grid[i + 1] - grid[i])).clamp(0, 1)
    cl = torch.lerp(polar[design, i], polar[design, i + 1], weight[..., None])
    return angles[cl.argmax(-1)]


class AttachedFlow:
    """Design-specific CLmax of the static zero-sideslip, neutral-control deck."""
    def __init__(self, deck):
        alpha, _, self.speed_grid = deck._static_interp.axes
        self.angles = alpha[ATTACHED_SLICE]
        self.polar = deck.static[:, 0, ATTACHED_SLICE, BETA_ZERO, :].transpose(-1, -2).contiguous()
        # Speeds whose two bounding CL tables peak at the same alpha have
        # that same peak throughout the segment. Bypass the polar query there.
        peaks = self.polar.argmax(-1)
        constant = (peaks == peaks[:, :1]).all(-1)
        self.constant = self.angles[peaks[:, 0]] if bool(constant.all()) else None

    def max_alpha(self, speed):
        if self.constant is not None:
            return self.constant.view(len(self.polar), *(1,) * (speed.ndim - 1)).expand_as(speed)
        return _clmax_alpha(self.polar, self.speed_grid, self.angles, speed)


def _point(deck, flow, speed, rho, initial):
    alpha_max = flow.max_alpha(speed)
    v, full, solved, thrust, pitch, alpha = longitudinal_trim(
        deck, speed, flow.angles[0].expand_as(speed), alpha_max, rho, initial=initial)
    reason = torch.full_like(speed, StopReason.NO_EQUILIBRIUM, dtype=torch.int8)
    reason = torch.where(solved, 0, reason)
    reason = torch.where(alpha, StopReason.ATTACHED_FLOW, reason)
    reason = torch.where(pitch, StopReason.PITCH_CONTROL, reason)
    reason = torch.where(thrust, StopReason.THRUST, reason)
    return v, full, reason


def _refine(deck, flow, good, bad, seed, reason, rho, config, active):
    """Warm-start midpoint solves on the last interior equilibrium."""
    if bool(active.any()):
        for _ in range(config.boundary_refinements):
            midpoint = torch.lerp(good, bad, 0.5)
            candidate, _, stop = _point(deck, flow, midpoint, rho, seed)
            interior = active & (stop == 0)
            exterior = active & ~interior
            seed = torch.where(interior[..., None], candidate, seed)
            good = torch.where(interior, midpoint, good)
            bad = torch.where(exterior, midpoint, bad)
            reason = torch.where(exterior, stop, reason)
    return good, bad, reason


def envelope(deck, rho=RHO0, *, config=EnvelopeConfig(), with_initial=False,
             tier1_covered_envelope=False):
    """Find the first bracketed stops in the sim's flight domain in each direction.

    The historical tier1_covered_envelope keyword is accepted for report callers.
    Both call forms use continuation coverage.
    """
    flow = AttachedFlow(deck)
    vpower, _ = deck._power_interp.axes
    lower = torch.maximum(flow.speed_grid[0], vpower[0])
    upper = torch.minimum(flow.speed_grid[-1], vpower[-1])
    if not bool(lower < upper):
        raise ValueError("aero and powertrain speed grids have no overlapping interval")
    fractions = torch.linspace(0, 1, config.continuation_points, device=lower.device, dtype=lower.dtype)
    grid = torch.lerp(lower, upper, fractions)

    seen = torch.zeros_like(deck.valid)[:, None]
    up_stop = torch.zeros_like(seen, dtype=torch.int8)
    down_stop = torch.zeros_like(up_stop)
    first = lower.expand_as(seen)
    last = first
    up_bad = upper.expand_as(seen)
    down_bad = first
    previous_reason = torch.full_like(up_stop, StopReason.TABLE_LIMIT)
    states, accepted, sample_speeds = [], [], []
    seed = first_seed = None
    previous = lower
    for speed in grid:
        point_speed = speed.expand_as(first)
        fresh = longitudinal_initial(deck, point_speed, rho)
        guess = fresh if seed is None else torch.where(seen[..., None], seed, fresh)
        v, full, reason = _point(deck, flow, point_speed, rho, guess)
        if seed is None:
            first_seed = seed = v

        searching = (up_stop == 0) & deck.valid[:, None]
        good = (reason == 0) & searching
        starting = ~seen & good
        stopping = seen & searching & ~good
        first = torch.where(starting, speed, first)
        first_seed = torch.where(starting[..., None], v, first_seed)
        down_bad = torch.where(starting, previous, down_bad)
        down_stop = torch.where(starting, previous_reason, down_stop)
        last = torch.where(good, speed, last)
        seed = torch.where(good[..., None], v, seed)
        up_bad = torch.where(stopping, speed, up_bad)
        up_stop = torch.where(stopping, reason, up_stop)
        seen = seen | good
        previous_reason, previous = reason, speed
        states.append(full)
        accepted.append(good)
        sample_speeds.append(speed)
        if not bool(((up_stop == 0) & deck.valid[:, None]).any()):
            break

    retry = seen & (first > lower)
    # A cold start at the previous speed can fail even when continuation
    # from the first equilibrium succeeds. Keep that warm solution if found.
    v, _, downward = _point(deck, flow, down_bad, rho, first_seed)
    recovered = retry & (downward == 0)
    first = torch.where(recovered, down_bad, first)
    first_seed = torch.where(recovered[..., None], v, first_seed)
    down_stop = torch.where(retry, downward, down_stop)
    if bool((recovered & (first > lower)).any()):
        for speed in reversed(grid.unbind()):
            active = recovered & (speed < first)
            if not bool(active.any()):
                continue
            v, _, reason = _point(deck, flow, speed.expand_as(first), rho, first_seed)
            good = active & (reason == 0)
            bad = active & ~good
            first = torch.where(good, speed, first)
            first_seed = torch.where(good[..., None], v, first_seed)
            down_bad = torch.where(bad, speed, down_bad)
            down_stop = torch.where(bad, reason, down_stop)
            recovered = recovered & ~bad

    # SIM §6.5 allows Reynolds-clamped coefficients at true V below the
    # aero floor. Continue to the power grid's static-thrust knot (V=0),
    # using the same configured maximum spacing as the upward grid.
    slow = seen & (first == lower)
    down_stop = torch.where(slow, StopReason.TABLE_LIMIT, down_stop)
    if bool(slow.any() & (vpower[0] < lower)):
        interval = (upper - lower) / (config.continuation_points - 1)
        steps = ceil(float((lower - vpower[0]) / interval))
        fractions = torch.linspace(0, 1, steps + 1, device=lower.device, dtype=lower.dtype)[1:]
        for speed in torch.lerp(lower, vpower[0], fractions):
            v, full, reason = _point(deck, flow, speed.expand_as(first), rho, first_seed)
            good = slow & (reason == 0)
            bad = slow & ~good
            first = torch.where(good, speed, first)
            first_seed = torch.where(good[..., None], v, first_seed)
            down_bad = torch.where(bad, speed, down_bad)
            down_stop = torch.where(bad, reason, down_stop)
            states.append(full)
            accepted.append(good)
            sample_speeds.append(speed)
            slow = good
            if not bool(slow.any()):
                break

    first, _, down_stop = _refine(deck, flow, first, down_bad, first_seed, down_stop, rho, config,
                                   seen & (down_stop != StopReason.TABLE_LIMIT))
    last, up_bad, up_stop = _refine(deck, flow, last, up_bad, seed, up_stop, rho, config,
                                     seen & (up_stop != 0))
    up_stop = torch.where(seen & (up_stop == 0), StopReason.TABLE_LIMIT, up_stop)
    up_stop = torch.where(~seen & deck.valid[:, None], StopReason.NO_EQUILIBRIUM, up_stop)
    down_stop = torch.where(~seen & deck.valid[:, None], StopReason.NO_EQUILIBRIUM, down_stop)

    stall_known = seen & ((down_stop == StopReason.ATTACHED_FLOW) | (down_stop == StopReason.PITCH_CONTROL)
                          | (down_stop == StopReason.NO_EQUILIBRIUM))
    v_s = torch.where(stall_known, first, torch.nan)
    v_omin = STALL_MARGIN * v_s
    v_omax = torch.where(up_stop == StopReason.THRUST, torch.lerp(last, up_bad, 0.5), torch.nan)
    covered = stall_known & (v_omin < v_omax)
    middle = (v_omin * v_omax).sqrt()
    top = torch.lerp(v_omax, middle, config.top_probe_inset)
    speeds = torch.cat((v_omin, middle, top), -1)
    fallback = torch.stack((lower, (lower * upper).sqrt(), upper)).expand_as(speeds)
    speeds = torch.where(covered, speeds, fallback)

    descriptors = _polar_descriptors(deck, rho)
    descriptors.update(
        v_s=v_s[:, 0], v_omin=v_omin[:, 0], v_omax=v_omax[:, 0],
        up_stop=up_stop[:, 0], down_stop=down_stop[:, 0],
        control_limited=((up_stop == StopReason.PITCH_CONTROL) | (down_stop == StopReason.PITCH_CONTROL))[:, 0],
        stall_speed=v_s[:, 0], stall_outside_grid=(down_stop == StopReason.TABLE_LIMIT)[:, 0],
        max_level_speed=v_omax[:, 0], max_level_speed_censored=(up_stop == StopReason.TABLE_LIMIT)[:, 0],
        max_level_speed_lower_bound=torch.where(up_stop == StopReason.TABLE_LIMIT, upper, v_omax)[:, 0],
        envelope_covered=covered[:, 0], tier1_envelope_available=covered[:, 0],
        tier1_envelope_censored=((down_stop == StopReason.TABLE_LIMIT) | (up_stop == StopReason.TABLE_LIMIT))[:, 0],
    )
    if not with_initial:
        return speeds, descriptors
    coarse = torch.stack(sample_speeds)
    distance = (coarse - speeds[..., None]).abs()
    available = torch.cat(accepted, -1)[:, None, :]
    nearest = torch.where(available, distance, torch.inf).argmin(-1)
    full = torch.cat(states, 1)
    initial = full.gather(1, nearest[..., None].expand(*nearest.shape, full.shape[-1]))
    return speeds, descriptors, initial, flow
