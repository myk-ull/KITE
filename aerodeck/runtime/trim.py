"""Constrained, batched level-flight trim and finite-difference linearization."""

from dataclasses import dataclass

import torch

from aerodeck import schema
from aerodeck.surrogate.loss import alpha_slopes
from .deck import GRAVITY, RHO0, body_velocity
from .dynamics import gravity_body, local_rhs

# Project choices: finite-difference steps resolve fp32 table interpolation.
DIFF = 1e-3
# Existing solver settings: damp the dimensionless least-squares system and stop
# after a bounded number of evaluations. Report the actual equilibrium error.
TRIM_DAMPING = 2e-5
TRIM_ITERATIONS = 8
# plan-aerodeck §9.2: fractions of W and of W times the reference length.
FORCE_TOL = 1e-5
MOMENT_TOL = 1e-5
STATE_NAMES = ("u", "v", "w", "p", "q", "r", "phi", "theta")
ALPHA_ZERO = int(abs(schema.ALPHA_RAD).argmin())
BETA_ZERO = len(schema.BETA_RAD) // 2


@dataclass
class Trim:
    speed: torch.Tensor
    alpha: torch.Tensor
    beta: torch.Tensor
    state: torch.Tensor
    controls: torch.Tensor
    ok: torch.Tensor
    force_residual: torch.Tensor
    moment_residual: torch.Tensor
    outside: torch.Tensor
    solver_failed: torch.Tensor


def _from_variables(deck, speed, variables):
    alpha, beta, bank = variables[..., :3].unbind(-1)
    velocity = body_velocity(speed, alpha, beta)
    u, v, w = velocity.unbind(-1)
    theta = torch.atan2(v * bank.sin() + w * bank.cos(), u)
    limit = deck.broadcast(deck.deflection_max, speed.ndim)
    mask = deck.broadcast(deck.mask, speed.ndim)
    delta = variables[..., 3:-1] * limit * mask
    throttle = variables[..., -1]
    state = torch.cat((velocity, torch.zeros_like(velocity), torch.stack((bank, theta), -1)), dim=-1)
    controls = torch.cat((delta, throttle[..., None]), dim=-1)
    return state, controls, alpha, beta


PITCH = tuple(schema.CHANNELS.index(name) for name in
              ("main_outboard_sym", "second_sym", "main_inboard_sym"))
LONGITUDINAL_VARIABLES = (0, *(3 + i for i in PITCH), 3 + len(schema.CHANNELS))


def _thrust_axis(deck, speeds):
    """Map Newton's thrust fraction back to the hardware throttle grid.

    Current, voltage and RPM limits can flatten the table before full command.
    A delivered-thrust coordinate keeps a usable Jacobian across those plateaus.
    A fraction of one always evaluates the deck at full hardware throttle.
    """
    grid = deck._power_interp.axes[1]
    queries = speeds[..., None].expand(*speeds.shape, len(grid))
    power, _ = deck.power_at(queries, grid.expand_as(queries))
    knots = power[..., 0]
    # The power model's limiting values can differ by roundoff at successive
    # commands. Bracket on the monotone lower envelope ending at full throttle.
    curve = knots.cummax(-1).values.minimum(knots[..., -1:])

    def throttle(variables):
        fraction = variables[..., -1]
        extra_axes = fraction.ndim - speeds.ndim
        values = curve.reshape(*speeds.shape, *(1,) * extra_axes, len(grid))
        target = torch.lerp(values[..., 0], values[..., -1], fraction)
        upper = (values < target[..., None]).sum(-1).clamp(1, len(grid) - 1)
        expanded = values.expand(*target.shape, len(grid))
        lo = expanded.gather(-1, (upper - 1)[..., None]).squeeze(-1)
        hi = expanded.gather(-1, upper[..., None]).squeeze(-1)
        weight = (target - lo) / torch.where(hi > lo, hi - lo, 1)
        result = torch.lerp(grid[upper - 1], grid[upper], weight)
        return torch.where(fraction >= 1, grid[-1], result)

    return throttle


def _with_throttle(variables, throttle):
    return torch.cat((variables[..., :-1], throttle(variables)[..., None]), -1)


def _residual(deck, speed, variables, rho):
    x, u, alpha, beta = _from_variables(deck, speed, variables)
    gravity = gravity_body(x[..., 6], x[..., 7])
    f, m, outside = deck.evaluate(speed, alpha, beta, x[..., 3:6], u[..., :-1],
                                 u[..., -1], rho, dynamic=False)
    weight = deck.broadcast(deck.mass, speed.ndim)[..., None] * GRAVITY
    lengths = deck.broadcast(deck.refs, speed.ndim)[..., (1, 2, 1)]
    return torch.cat((f / weight + gravity / GRAVITY, m / (weight * lengths)), -1), outside


def flight_table_outside(deck, outside, speed, alpha, beta, deflections, throttle):
    """Apply plan-sim §6.5 to the deck's combined interpolation flag."""
    agrid, bgrid, vgrid = deck._static_interp.axes
    pgrid, tgrid = deck._power_interp.axes
    dgrid = deck._control_interp.axes[0]
    mask = deck.broadcast(deck.mask, speed.ndim)
    limits = deck.broadcast(deck.deflection_max, speed.ndim)
    delta = deflections / torch.where(limits > 0, limits, 1)
    # Below the aero floor the combined flag is always set. Retain the
    # other table checks there. Deck.evaluate uses the true V for forces.
    other_inside = ((speed >= pgrid[0]) & (speed <= pgrid[-1])
                    & (alpha >= agrid[0]) & (alpha <= agrid[-1])
                    & (beta >= bgrid[0]) & (beta <= bgrid[-1])
                    & (throttle >= tgrid[0]) & (throttle <= tgrid[-1])
                    & (((delta >= dgrid[0]) & (delta <= dgrid[-1])) | ~mask).all(-1))
    return outside & ~((speed < vgrid[0]) & other_inside)


def _initial(deck, speeds, rho):
    a_grid, _, v_grid = deck._static_interp.axes
    middle = len(v_grid) // 2
    slope = alpha_slopes(deck.static)[:, 0, middle]
    centre_cl = deck.static[:, 0, ALPHA_ZERO, BETA_ZERO, middle]
    required_cl = deck.mass[:, None] * GRAVITY / (0.5 * rho * deck.refs[:, :1] * speeds.square())
    slope = torch.where(slope > 0, slope, torch.nan)
    v = speeds.new_zeros((*speeds.shape, 4 + len(schema.CHANNELS)))
    v[..., 0] = torch.nan_to_num((required_cl - centre_cl[:, None]) / slope[:, None]
                                + a_grid[ALPHA_ZERO], nan=0).clamp(a_grid[0], a_grid[-1])
    v[..., -1] = 0.5  # Midpoint of the zero-to-full thrust coordinate.
    return v


def _newton(speeds, v, low, high, residual, iterations):
    input_dim = v.shape[-1]
    basis = torch.eye(input_dim, device=speeds.device, dtype=speeds.dtype) * DIFF
    equation_count = residual(speeds, v)[0].shape[-1]
    eye = torch.eye(equation_count, device=speeds.device, dtype=speeds.dtype)
    for _ in range(iterations):
        # At the upper bound use the inward difference. Fixed coordinates
        # contribute zero columns to the projected Newton solve.
        signed_step = torch.where(v + DIFF <= high, DIFF, -DIFF)
        perturb = (v[..., None, :] + basis * signed_step.sign()[..., :, None]).clamp(
            low[..., None, :], high[..., None, :])
        queries = torch.cat((v[..., None, :], perturb), dim=-2)
        samples, _ = residual(speeds[..., None].expand(queries.shape[:-1]), queries)
        values = torch.nan_to_num(samples, nan=0, posinf=0, neginf=0)
        f = values[..., :1, :]
        actual_step = (perturb - v[..., None, :]).diagonal(dim1=-2, dim2=-1)
        j = ((values[..., 1:, :] - f) / torch.where(actual_step != 0, actual_step, 1)[..., None]
             ).transpose(-1, -2)
        jj = j @ j.transpose(-1, -2) + TRIM_DAMPING * eye
        correction, _ = torch.linalg.solve_ex(jj, f.transpose(-1, -2), check_errors=False)
        delta = (j.transpose(-1, -2) @ correction).squeeze(-1)
        steps = torch.stack(((v - delta).clamp(low, high), (v - 0.5 * delta).clamp(low, high)), dim=-2)
        errors, _ = residual(speeds[..., None].expand(steps.shape[:-1]), steps)
        norms = torch.cat((samples[..., :1, :].square().sum(-1), errors.square().sum(-1)), dim=-1)
        best = torch.nan_to_num(norms, nan=torch.inf).argmin(-1)
        candidates = torch.cat((v[..., None, :], steps), dim=-2)
        v = candidates.gather(-2, best[..., None, None].expand(*v.shape[:-1], 1, input_dim)).squeeze(-2)
    return v


def longitudinal_initial(deck, speeds, rho):
    return _initial(deck, speeds, rho)[..., LONGITUDINAL_VARIABLES]


def longitudinal_trim(deck, speeds, alpha_min, alpha_max, rho, *, initial=None,
                      iterations=TRIM_ITERATIONS):
    """Wings-level, zero-sideslip continuation using alpha, pitch surfaces and throttle."""
    indices = LONGITUDINAL_VARIABLES
    throttle = _thrust_axis(deck, speeds)
    present = deck.mask[:, None, PITCH].expand(*speeds.shape, len(PITCH)).to(speeds.dtype)
    low = torch.cat((alpha_min[..., None], -present, torch.zeros_like(speeds)[..., None]), -1)
    high = torch.cat((alpha_max[..., None], present, torch.ones_like(speeds)[..., None]), -1)
    if initial is None:
        initial = longitudinal_initial(deck, speeds, rho)

    def expand(variables):
        full = variables.new_zeros((*variables.shape[:-1], 4 + len(schema.CHANNELS)))
        full[..., indices] = variables
        return full

    def residual(speed, variables):
        error, outside = _residual(deck, speed, _with_throttle(expand(variables), throttle), rho)
        return error[..., (0, 2, 4)], outside

    variables = _newton(speeds, initial.clamp(low, high), low, high, residual, iterations)
    full = expand(variables)
    physical = _with_throttle(full, throttle)
    error, outside = _residual(deck, speeds, physical, rho)
    _, controls, alpha, beta = _from_variables(deck, speeds, physical)
    outside = flight_table_outside(deck, outside, speeds, alpha, beta, controls[..., :-1], controls[..., -1])
    error = error[..., (0, 2, 4)]
    solved = ((error[..., :2].abs().amax(-1) <= FORCE_TOL) & (error[..., 2].abs() <= MOMENT_TOL)
              & ~outside & (speeds > 0) & deck.valid[:, None])
    # At rest q is zero and there is no attached level-flight branch.
    flying = speeds > 0
    at_thrust = (variables[..., -1] == high[..., -1]) & (solved | (error[..., 0] < -FORCE_TOL))
    at_pitch = ((variables[..., 1:-1].abs() >= present) & present.bool()).any(-1)
    at_alpha = (variables[..., 0] <= alpha_min) | (variables[..., 0] >= alpha_max)
    return variables, full, solved, flying & at_thrust, flying & at_pitch, flying & at_alpha


def trim(deck, speeds, rho=RHO0, iterations=TRIM_ITERATIONS, *, initial=None, alpha_max=None):
    """Solve all three force and all three moment equations at each probe."""
    a_grid, b_grid, _ = deck._static_interp.axes
    throttle = _thrust_axis(deck, speeds)
    surfaces = deck.mask[:, None, :].expand(*speeds.shape, len(schema.CHANNELS)).to(speeds.dtype)
    bank_limit = torch.pi / 2  # Geometric bound for the upright flight branch.
    alpha_max = a_grid[-1].expand_as(speeds) if alpha_max is None else alpha_max
    low = torch.cat((a_grid[0].expand_as(speeds)[..., None],
                     torch.stack((b_grid[0], b_grid.new_tensor(-bank_limit))).expand(*speeds.shape, 2),
                     -surfaces, torch.zeros_like(speeds)[..., None]), -1)
    high = torch.cat((alpha_max[..., None],
                      torch.stack((b_grid[-1], b_grid.new_tensor(bank_limit))).expand(*speeds.shape, 2),
                      surfaces, torch.ones_like(speeds)[..., None]), -1)

    def residual(speed, variables):
        return _residual(deck, speed, _with_throttle(variables, throttle), rho)

    v = _initial(deck, speeds, rho) if initial is None else initial
    v = _newton(speeds, v.clamp(low, high), low, high, residual, iterations)
    f, outside = residual(speeds, v)
    force_error = f[..., :3].abs().amax(-1)
    moment_error = f[..., 3:].abs().amax(-1)
    state, controls, alpha, beta = _from_variables(deck, speeds, _with_throttle(v, throttle))
    outside = flight_table_outside(deck, outside, speeds, alpha, beta, controls[..., :-1], controls[..., -1])
    solver_failed = ~(force_error.le(FORCE_TOL) & moment_error.le(MOMENT_TOL))
    ok = ~solver_failed & ~outside & deck.valid[:, None]
    return Trim(speeds, alpha, beta, state, controls, ok, force_error, moment_error, outside, solver_failed)


def linearize(deck, trim_result, rho=RHO0):
    x, u = trim_result.state, trim_result.controls
    x_size, u_size = x.shape[-1], u.shape[-1]
    scales = torch.cat((trim_result.speed[..., None].expand_as(x[..., :3]),
                        torch.ones_like(x[..., 3:]), torch.ones_like(u)), dim=-1) * DIFF
    z = torch.cat((x, u), dim=-1)
    i = torch.eye(z.shape[-1], dtype=z.dtype, device=z.device)
    offset = scales[..., :, None] * i
    queries = torch.cat((z[..., None, :] + offset, z[..., None, :] - offset), dim=-2)
    dx, _ = local_rhs(deck, queries[..., :x_size], queries[..., x_size:], rho)
    plus, minus = dx.split(x_size + u_size, dim=-2)
    jacobian = ((plus - minus) / (2 * scales[..., None])).transpose(-1, -2)
    # Untrimmed states still expose diagnostic linearizations when finite.
    return jacobian[..., :x_size].contiguous(), jacobian[..., x_size:].contiguous()
