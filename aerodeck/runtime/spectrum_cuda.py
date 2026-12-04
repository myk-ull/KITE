"""Parallel Aberth–Ehrlich roots for short monic polynomials on CUDA."""

import torch
import triton
import triton.language as tl


@triton.jit
def _aberth(coefficients, radii, result_real, result_imag, degree: tl.constexpr,
            block: tl.constexpr, iterations: tl.constexpr, step_tolerance: tl.constexpr):
    row = tl.program_id(0)
    k = tl.arange(0, block)
    radius = tl.load(radii + row)
    # Project choice: stagger the initial phase to avoid symmetric stagnation.
    angle = (k + 0.3141592653589793) * (6.283185307179586 / degree)
    x = radius * tl.cos(angle.to(tl.float32)).to(tl.float64)
    y = radius * tl.sin(angle.to(tl.float32)).to(tl.float64)

    iteration = 0
    moving = tl.full((), 1, tl.int32)
    while iteration < iterations and moving > 0:
        real = tl.full((block,), 1, tl.float64)
        imag = tl.full((block,), 0, tl.float64)
        dr = tl.full((block,), 0, tl.float64)
        di = tl.full((block,), 0, tl.float64)
        for i in tl.static_range(1, degree + 1):
            coefficient = tl.load(coefficients + row * (degree + 1) + i)
            dr, di = dr * x - di * y + real, dr * y + di * x + imag
            real, imag = real * x - imag * y + coefficient, real * y + imag * x

        dx = x[:, None] - x[None, :]
        dy = y[:, None] - y[None, :]
        finite_pair = (k[:, None] != k[None, :]) & (k[None, :] < degree)
        inverse_distance = tl.where(finite_pair, 1.0 / (dx * dx + dy * dy), 0)
        rr = tl.sum(dx * inverse_distance, axis=1)
        ri = -tl.sum(dy * inverse_distance, axis=1)
        # Aberth's step p / (p' - p * sum(1/(z_i - z_j))).
        denom_r = dr - real * rr + imag * ri
        denom_i = di - real * ri - imag * rr
        power = denom_r * denom_r + denom_i * denom_i
        step_r = (real * denom_r + imag * denom_i) / power
        step_i = (imag * denom_r - real * denom_i) / power
        step_r = tl.where(power > 0, step_r, 0)
        step_i = tl.where(power > 0, step_i, 0)
        step = tl.maximum(tl.abs(step_r), tl.abs(step_i))
        tolerance = step_tolerance * (1 + tl.maximum(tl.abs(x), tl.abs(y)))
        moving = tl.sum(((k < degree) & (step > tolerance)).to(tl.int32), axis=0)
        x -= step_r
        y -= step_i
        iteration += 1

    tl.store(result_real + row * degree + k, x, k < degree)
    tl.store(result_imag + row * degree + k, y, k < degree)


def polynomial_roots(coefficients):
    from .spectrum import RECONSTRUCTION_TOL, ROOT_ITERATIONS, root_radii

    degree = coefficients.shape[-1] - 1
    coefficients = coefficients.reshape(-1, degree + 1).contiguous()
    real = coefficients.new_empty((len(coefficients), degree))
    imag = torch.empty_like(real)
    radii = root_radii(coefficients)
    _aberth[(len(coefficients),)](
        coefficients, radii, real, imag, degree, triton.next_power_of_2(degree),
        # Project choice: allocate the relative reconstruction tolerance
        # across the roots for early exit. Vieta and fallback checks still run.
        ROOT_ITERATIONS, RECONSTRUCTION_TOL / degree, num_warps=1
    )
    return torch.complex(real, imag)
