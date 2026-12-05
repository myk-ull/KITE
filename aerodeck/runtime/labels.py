"""Local modes, controllability, and MIL-F-8785C Category B screening."""

import math

import torch

from .deck import GRAVITY, RHO0
from .envelope import ENVELOPE_FIELDS
from .spectrum import eigvals, lateral_vector
from .trim import DIFF

# Beard & McLain (2012), §5.4: symmetric-flight longitudinal/lateral modes.
LONGITUDINAL = (0, 2, 4, 7)  # u, w, q, theta
LATERAL = (1, 3, 5, 6)       # v, p, r, phi


STEP_DIAGNOSTICS = (
    "step_test_peak_roll_rad", "step_test_peak_pitch_rad", "step_test_speed_error_fraction",
    "step_test_rate_error_rad_s", "step_test_attitude_error_rad",
)
PROBE_DIAGNOSTICS = (
    "closed_loop_attempted", "closed_loop_ok", "step_test_attempted", "step_test_ok",
    "step_test_outside", *STEP_DIAGNOSTICS,
)


def density_values(densities):
    """Normalize a finite sequence of positive air densities in kg/m³."""
    values = tuple(float(value) for value in densities)
    if not values or any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("densities must be a nonempty sequence of finite positive values")
    return tuple(sorted(set(values)))


def density_margin(densities, passed):
    """Bounds of the widest uninterrupted run of passing samples, or NaNs."""
    dtype = torch.float32 if passed.device.type == "mps" else torch.float64
    points = torch.as_tensor(densities, dtype=dtype, device=passed.device)
    # Each passing point belongs to the run starting after the last failure.
    after = torch.arange(1, len(points) + 1, device=points.device)
    run_start = torch.where(passed, 0, after).cummax(-1).values.clamp_max(len(points) - 1)
    low = points[run_start]
    width = torch.where(passed, points - low, -torch.inf)
    end = width.argmax(-1, keepdim=True)
    bounds = torch.cat((low.gather(-1, end), points[end]), -1)
    return torch.where(passed.any(-1, keepdim=True), bounds, torch.nan)


def label_densities(build_at_density, densities, *, rho=None):
    """Profile the same aero tables with density-specific trim and propulsion.

    The returned Deck uses rho for flight (the lowest sample by default).
    Each entry in labels['by_density'] has shape (designs, densities).
    Probe diagnostics add a trailing probe axis.
    """
    densities = density_values(densities)
    site = densities[0] if rho is None else float(rho)
    if site not in densities:
        raise ValueError("rho must be one of the densities when both are supplied")

    profiles, probes = [], []
    for density in densities:
        deck = build_at_density(density)
        labels = deck.labels
        profile = {key: labels[key] for key in ("tier1", "tier1_evaluated")}
        profile.update({key: deck.descriptors[key] for key in ENVELOPE_FIELDS})
        profile["trim_solver_failed"] = deck.trim.solver_failed.any(-1)
        for key in ("lqr_ok", "step_test_ok", "step_test_attempted", "closed_loop_ok"):
            if key in labels:
                profile[key] = labels[key].all(-1)
        profile.update(valid=deck.valid, battery_fits=deck.validity["battery_fits"],
                       balance_ok=deck.balance_ok, max_abs_eigenvalue=deck.eigenvalues.abs().amax(-1).amax(-1))
        profiles.append(profile)
        probes.append({"trim_solver_failed": deck.trim.solver_failed}
                      | {key: labels[key] for key in PROBE_DIAGNOSTICS if key in labels})
        if density == site:
            reference = deck

    by_density = {key: torch.stack([profile[key] for profile in profiles], -1) for key in profiles[0]}
    by_probe = {key: torch.stack([profile[key] for profile in probes], dim=1) for key in probes[0]}
    passed, evaluated = by_density["tier1"], by_density["tier1_evaluated"]
    reference.labels.update(densities=densities, by_density=by_density, probe_diagnostics_by_density=by_probe,
                            tier1=passed.all(-1),
                            tier1_evaluated=(((~passed) & evaluated).any(-1) | evaluated.all(-1)),
                            density_margin=density_margin(densities, passed))
    return reference


def _linear_algebra(tensor, function):
    # MPS currently lacks the general non-symmetric eigensolver. Aerodynamics,
    # trim and integration still run on-device.
    if tensor.device.type == "mps":
        result = function(tensor.cpu())
        if isinstance(result, tuple):
            return tuple(value.to(tensor.device) for value in result)
        return result.to(tensor.device)
    return function(tensor)


def _pair(roots):
    # Companion-polynomial relations apply to real overdamped poles as well.
    frequency = (roots[..., 0] * roots[..., 1]).real
    frequency = torch.where(frequency > 0, frequency.sqrt(), torch.nan)
    damping = -roots.real.sum(-1) / (2 * frequency)
    return frequency, damping


def modes(A, speed):
    matrix = torch.nan_to_num(A, nan=0, posinf=0, neginf=0)
    roots = eigvals(matrix)
    longitudinal = eigvals(matrix[..., LONGITUDINAL, :][..., LONGITUDINAL])
    long_sorted = longitudinal.gather(-1, longitudinal.abs().argsort(dim=-1))
    phugoid, short = long_sorted[..., :2], long_sorted[..., 2:]
    short_frequency, short_damping = _pair(short)
    phugoid_frequency, phugoid_damping = _pair(phugoid)

    lateral = matrix[..., LATERAL, :][..., LATERAL]
    lateral_eigs = eigvals(lateral)
    real = lateral_eigs.imag == 0
    oscillatory = lateral_eigs.imag > 0
    # Project choice: select the strongest oscillatory lateral pair and order
    # real roots by modal time scale. Leave missing modes explicitly undefined.
    dutch_i = torch.where(oscillatory, lateral_eigs.imag, -torch.inf).argmax(-1, keepdim=True)
    dutch = lateral_eigs.gather(-1, dutch_i).squeeze(-1)
    dutch = torch.where(oscillatory.any(-1), dutch, torch.nan)
    vector = lateral_vector(lateral, dutch)
    beta_component = vector[..., 0].abs() / speed
    bank_component = vector[..., 3].abs()
    roll_i = torch.where(real, lateral_eigs.abs(), -torch.inf).argmax(-1, keepdim=True)
    roll_i_mask = torch.zeros_like(real).scatter_(-1, roll_i, True)
    spiral_i = torch.where(real & ~roll_i_mask, lateral_eigs.abs(), torch.inf).argmin(-1, keepdim=True)
    remaining_pair = oscillatory & ~torch.zeros_like(oscillatory).scatter_(-1, dutch_i, True)
    coupled = -torch.where(remaining_pair, lateral_eigs.real, torch.nan).nan_to_num(
        nan=float("inf")
    ).amin(-1)
    coupled = torch.where(remaining_pair.any(-1), coupled, torch.nan)
    roll = lateral_eigs.gather(-1, roll_i).real.squeeze(-1)
    spiral = lateral_eigs.gather(-1, spiral_i).real.squeeze(-1)
    separate = real.sum(-1) >= 2
    roll = torch.where(separate, roll, torch.nan)
    spiral = torch.where(separate, spiral, torch.nan)
    return roots, dict(short_period=short, phugoid=phugoid, dutch_roll=dutch, roll=roll, spiral=spiral,
                       short_frequency=short_frequency, short_damping=short_damping,
                       phugoid_frequency=phugoid_frequency, phugoid_damping=phugoid_damping,
                       dutch_frequency=dutch.abs(), dutch_damping=-dutch.real / dutch.abs(),
                       dutch_decay=-dutch.real, dutch_bank_beta=bank_component / beta_component,
                       coupled_roll_spiral_decay=coupled,
                       roll_time=torch.where(roll < 0, -roll.reciprocal(), torch.inf),
                       spiral_double_time=torch.where(spiral > 0, math.log(2) / spiral, torch.inf))


def handling_levels(mode, normal_accel_slope):
    """Best Class I Category B level by mode, 0 if outside levels or unknown."""
    # Source: MIL-F-8785C (5 Nov 1980), Tables IV, VI, VII, VIII, and Figure 2.
    # https://quicksearch.dla.mil/qsDocDetails.aspx?ident_number=7180
    # Figure 2 expresses frequency limits through omega_sp² / (n/alpha).
    cap = mode["short_frequency"].square() / normal_accel_slope
    high_ratio = mode["dutch_frequency"].square() * mode["dutch_bank_beta"]
    result = {key: torch.zeros_like(cap, dtype=torch.int64)
              for key in ("short_period", "dutch_roll", "roll", "spiral", "coupled_roll_spiral")}
    for level in (3, 2, 1):
        index = level - 1
        short_min = (0.30, 0.20, 0.15)[index]
        short_max = (2.00, 2.00, float("inf"))[index]
        cap_min = (0.085, 0.038, 0.038)[index]
        cap_max = (3.6, 10.0, float("inf"))[index]
        spread = (0.014, 0.009, 0.005)[index] * (high_ratio - 20).clamp_min(0)
        dutch_decay = (0.15, 0.05, 0.0)[index] + spread
        dutch_min_damping = (0.08, 0.02, 0.0)[index]
        roll_bound = (1.4, 3.0, 10.0)[index]
        spiral_bound = (20., 8., 4.)[index]
        tests = dict(short_period=(mode["short_damping"] >= short_min)
                     & (mode["short_damping"] <= short_max)
                     & (cap >= cap_min) & (cap <= cap_max) & (normal_accel_slope > 0),
                     dutch_roll=(mode["dutch_damping"] >= dutch_min_damping)
                     & (mode["dutch_decay"] >= dutch_decay) & (mode["dutch_frequency"] >= 0.4),
                     roll=(mode["roll_time"] <= roll_bound) & torch.isfinite(mode["roll"]),
                     spiral=(mode["spiral_double_time"] > spiral_bound) & torch.isfinite(mode["spiral"]),
                     # MIL-F-8785C §3.3.1.4 permits a coupled pair in Category B.
                     coupled_roll_spiral=(mode["coupled_roll_spiral_decay"] > (0.5, 0.3, 0.15)[index]))
        for key, ok in tests.items():
            result[key] = torch.where(ok, level, result[key])
    lateral_level = torch.where(torch.isfinite(mode["coupled_roll_spiral_decay"]),
                                  result["coupled_roll_spiral"],
                                  torch.where((result["roll"] > 0) & (result["spiral"] > 0),
                                              torch.maximum(result["roll"], result["spiral"]), 0))
    combined = torch.stack((result["short_period"], result["dutch_roll"], lateral_level), -1)
    return torch.where((combined > 0).all(-1), combined.amax(-1), 0), result, cap


def normal_accel_slope(deck, trim, rho=RHO0):
    speed = trim.speed[..., None]
    a = trim.alpha[..., None] + trim.alpha.new_tensor((-DIFF, DIFF))
    beta = trim.beta[..., None]
    rates = trim.state[..., None, 3:6]
    delta = trim.controls[..., None, :-1]
    throttle = trim.controls[..., None, -1]
    # Expand to query shape, including the signed difference perturbation.
    shape = a.shape
    force, _, _ = deck.evaluate(speed.expand(shape), a, beta.expand(shape), rates.expand(*shape, 3),
                               delta.expand(*shape, delta.shape[-1]), throttle.expand(shape), rho,
                               dynamic=False)
    # Standard definition (MIL-F-8785C §6.2.5): g's per alpha radian,
    # perpendicular to the flight path. Gravity is independent of this force derivative.
    normal = (a.sin() * force[..., 0] - a.cos() * force[..., 2])
    return (normal[..., 1] - normal[..., 0]) / (2 * DIFF * deck.mass[:, None] * GRAVITY)


def controllable(A, B, speed):
    # Normalize state units and matrix growth before constructing Kalman's
    # controllability matrix. Use a float64 Gram test with tolerance based on
    # torch.linalg.matrix_rank's max(rows, cols) * eps. The Frobenius norm
    # bounds the largest singular value and keeps the test conservative.
    velocity_scale = speed[..., None].expand(*speed.shape, 3)
    coordinate_scale = torch.cat((velocity_scale, torch.ones_like(A[..., 0, 3:])), -1)
    a = A * coordinate_scale[..., None, :] / coordinate_scale[..., :, None]
    b = B / coordinate_scale[..., :, None]
    a = torch.nan_to_num(a, nan=0, posinf=0, neginf=0)
    b = torch.nan_to_num(b, nan=0, posinf=0, neginf=0)
    a = a / torch.linalg.matrix_norm(a, ord="fro")[..., None, None].clamp_min(1)
    blocks = [b]
    for _ in range(1, A.shape[-1]):
        blocks.append(a @ blocks[-1])
    matrix = torch.cat(blocks, -1)
    destination = matrix.device
    if destination.type == "mps":
        matrix = matrix.cpu()
    matrix = matrix.double()
    gram = matrix @ matrix.transpose(-1, -2)
    tol = (max(matrix.shape[-2:]) * torch.finfo(A.dtype).eps) ** 2
    floor = tol * gram.diagonal(dim1=-2, dim2=-1).sum(-1)
    eye = torch.eye(A.shape[-1], dtype=gram.dtype, device=gram.device)
    _, info = torch.linalg.cholesky_ex(gram - floor[..., None, None] * eye, check_errors=False)
    return (info == 0).to(destination)


def linear_labels(deck, rho=RHO0):
    eig, identified = modes(deck.A, deck.trim.speed)
    accel = normal_accel_slope(deck, deck.trim, rho)
    level, by_mode, cap = handling_levels(identified, accel)
    deck.eigenvalues = eig
    deck.descriptors.update(modes=identified, normal_accel_slope=accel, cap=cap)
    control_ok = controllable(deck.A, deck.B, deck.trim.speed)
    unstable = eig.real.amax(-1)
    time_double = torch.where(unstable > 0, math.log(2) / unstable, torch.inf)
    servo_rates = deck.actuators.get("rate_rad_s")
    servo_lag = deck.actuators.get("lag_s")
    if servo_rates is None:
        rates_known = torch.zeros_like(deck.valid)
        servo_response = torch.full_like(deck.mass, torch.nan)
    else:
        known = torch.isfinite(servo_rates) & (servo_rates > 0)
        rates_known = (known | ~deck.mask).all(-1)
        travel = torch.where(deck.mask, deck.deflection_max / servo_rates, 0)
        if servo_lag is not None:
            travel = torch.where(torch.isfinite(servo_lag), torch.maximum(travel, servo_lag), travel)
        servo_response = travel.amax(-1)
    actuator_ok = (unstable <= 0) | (rates_known[:, None] & (time_double > servo_response[:, None]))
    covered = deck.descriptors["envelope_covered"] & deck.valid
    linear_pass = (deck.trim.ok & control_ok & actuator_ok).all(-1) & covered
    proven_failure = (~deck.trim.ok | ~control_ok | (rates_known[:, None] & ~actuator_ok)).any(-1)
    evaluated = deck.valid & (~covered | proven_failure)
    deck.labels = dict(tier1=torch.zeros_like(linear_pass), tier1_evaluated=evaluated,
                       tier1_linear=linear_pass, trim_ok=deck.trim.ok, controllable=control_ok,
                       actuator_ok=actuator_ok, servo_rates_known=rates_known,
                       time_to_double=time_double, tier2=torch.where(deck.trim.ok, level, 0),
                       tier2_modes={key: torch.where(deck.trim.ok, value, 0) for key, value in by_mode.items()})
