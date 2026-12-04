"""Constrained, batched level-flight trim and finite-difference linearization."""

from dataclasses import dataclass

import torch

from aerodeck import schema
from aerodeck.surrogate.loss import alpha_slopes
from .deck import GRAVITY, RHO0, body_velocity
from .dynamics import gravity_body, local_rhs

# Project choices: finite-difference steps resolve fp32 table interpolation.
DIFF = 1e-3
# Project choices: damp the dimensionless 6×6 least-squares system and stop
# after a bounded number of evaluations. Report the actual equilibrium error.
TRIM_DAMPING = 2e-5
TRIM_ITERATIONS = 8
FORCE_TOL = 0.005
MOMENT_TOL = 0.003
STATE_NAMES = ("u", "v", "w", "p", "q", "r", "phi", "theta")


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


def trim(deck, speeds, rho=RHO0, iterations=TRIM_ITERATIONS):
    """Solve F=0 and M=0 at each requested speed without a loop over designs."""
    control_count = len(schema.CHANNELS)
    input_dim = 4 + control_count
    n, n_speed = speeds.shape
    a_grid, b_grid, _ = deck._static_interp.axes
    t_grid = deck._power_interp.axes[1]

    def residual(speed, variables):
        x, u, alpha, beta = _from_variables(deck, speed, variables)
        gravity = gravity_body(x[..., 6], x[..., 7])
        f, m, outside = deck.evaluate(speed, alpha, beta, x[..., 3:6], u[..., :-1],
                                     u[..., -1], rho, dynamic=False)
        mass = deck.broadcast(deck.mass, speed.ndim)
        refs = deck.broadcast(deck.refs, speed.ndim)
        lengths = refs[..., (1, 2, 1)]
        force = f / (mass * GRAVITY)[..., None] + gravity / GRAVITY
        moment = m / ((mass * GRAVITY)[..., None] * lengths)
        return torch.cat((force, moment), -1), outside

    unit = speeds.new_tensor([torch.pi / 2] + [1] * control_count)
    low = torch.cat((a_grid[:1], b_grid[:1], -unit, t_grid[:1]))
    high = torch.cat((a_grid[-1:], b_grid[-1:], unit, t_grid[-1:]))
    # Project choice: initialize on the depth of the attached-flow polar, with
    # zero physical-surface deflections and mid-throttle.
    slopes = alpha_slopes(deck.static)
    central_slope = slopes[:, 0, len(schema.V_MS) // 2]
    alpha_index = int(abs(schema.ALPHA_RAD).argmin())
    centre_cl = deck.static[:, 0, alpha_index, len(schema.BETA_RAD) // 2, len(schema.V_MS) // 2]
    required_cl = deck.mass[:, None] * GRAVITY / (0.5 * rho * deck.refs[:, :1] * speeds.square())
    usable_slope = torch.where(central_slope > 0, central_slope, torch.nan)
    v = speeds.new_zeros((n, n_speed, input_dim))
    v[..., 0] = torch.nan_to_num((required_cl - centre_cl[:, None]) / usable_slope[:, None]
                                + a_grid[alpha_index], nan=0)
    v[..., 0] = v[..., 0].clamp(a_grid[alpha_index], a_grid[-1])
    v[..., -1] = (t_grid[0] + t_grid[-1]) / 2
    basis = torch.eye(input_dim, device=speeds.device, dtype=speeds.dtype)
    eye = torch.eye(6, device=speeds.device, dtype=speeds.dtype)
    direction = basis * DIFF
    for _ in range(iterations):
        # Backward differences at upper hardware limits retain Jacobian rank.
        step_sign = torch.where(v + DIFF <= high, 1, -1)
        perturb = v[..., None, :] + direction * step_sign[..., :, None]
        queries = torch.cat((v[..., None, :], perturb), dim=-2)
        speed = speeds[..., None].expand(*queries.shape[:-1])
        samples, _ = residual(speed, queries)
        values = torch.nan_to_num(samples, nan=0, posinf=0, neginf=0)
        f = values[..., 0, :]
        j = ((values[..., 1:, :] - f[..., None, :]) / (DIFF * step_sign[..., None])).transpose(-1, -2)
        jj = j @ j.transpose(-1, -2) + TRIM_DAMPING * eye
        correction, _ = torch.linalg.solve_ex(jj, f[..., None], check_errors=False)
        delta = (j.transpose(-1, -2) @ correction).squeeze(-1)
        # Project choice: compare full and half Newton steps with the incumbent.
        # The Jacobian queries already evaluated the incumbent residual.
        steps = torch.stack(((v - delta).clamp(low, high), (v - 0.5 * delta).clamp(low, high)), dim=-2)
        errors, _ = residual(speeds[..., None].expand(*steps.shape[:-1]), steps)
        norms = torch.cat((samples[..., :1, :].square().sum(-1), errors.square().sum(-1)), dim=-1)
        best = torch.nan_to_num(norms, nan=float("inf")).argmin(-1)
        candidates = torch.cat((v[..., None, :], steps), dim=-2)
        v = candidates.gather(-2, best[..., None, None].expand(n, n_speed, 1, input_dim)).squeeze(-2)

    f, outside = residual(speeds, v)
    force_error = f[..., :3].abs().amax(-1)
    moment_error = f[..., 3:].abs().amax(-1)
    state, controls, alpha, beta = _from_variables(deck, speeds, v)
    # Use actual residuals and declare every clamped aero / propulsion point.
    ok = (force_error <= FORCE_TOL) & (moment_error <= MOMENT_TOL) & ~outside & deck.valid[:, None]
    return Trim(speeds, alpha, beta, state, controls, ok, force_error, moment_error, outside)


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
