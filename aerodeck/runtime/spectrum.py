"""Small-matrix modal spectra with a verified parallel CUDA path."""

import math
import os

import torch

# Aberth (1973), Mathematics of Computation 27, 339–344.
# Project choice: 48 sweeps, with fallback for unresolved or ill-conditioned roots.
ROOT_ITERATIONS = 48
# Project choice: relative coefficient reconstruction tolerance in float64.
RECONSTRUCTION_TOL = 2e-8


def root_radii(coefficients):
    degree = coefficients.shape[-1] - 1
    orders = torch.arange(1, degree + 1, dtype=coefficients.dtype, device=coefficients.device)
    # Fujiwara bound for the roots of a monic polynomial.
    radius = 2 * coefficients[:, 1:].abs().pow(orders.reciprocal()).amax(-1)
    return torch.where(radius > 0, radius, 1)


def _companion_coefficients(matrix):
    # Faddeev–LeVerrier recurrence. Work in float64 because coefficients can
    # cancel in the presence of slow spiral/phugoid poles.
    degree = matrix.shape[-1]
    mat = matrix.double()
    eye = torch.eye(degree, dtype=mat.dtype, device=mat.device)
    # Osborne diagonal balancing, four fixed sweeps as a project choice.
    magnitude = mat.abs() * (1 - eye)
    for _ in range(4):
        rows, cols = magnitude.sum(-1), magnitude.sum(-2)
        s = torch.where((rows > 0) & (cols > 0), (rows / cols).sqrt(), 1)
        diagonal = s[..., None, :] / s[..., :, None]
        mat = mat * diagonal
        magnitude = magnitude * diagonal
    scale = mat.abs().amax((-1, -2), keepdim=True)
    scale = torch.where(scale > 0, scale, 1)
    mat = mat / scale
    auxiliary = eye.expand_as(mat)
    coeff = [torch.ones_like(mat[..., 0, 0])]
    for i in range(1, degree + 1):
        product = mat @ auxiliary
        c = -product.diagonal(dim1=-2, dim2=-1).sum(-1) / i
        coeff.append(c)
        auxiliary = product + c[..., None, None] * eye
    return torch.stack(coeff, dim=-1).contiguous(), scale[..., 0]


def _verified(roots, coefficients):
    """Check Vieta reconstruction to catch missing, repeated or spurious roots."""
    reconstructed = torch.ones_like(roots[:, :1])
    absolute = torch.ones_like(reconstructed.real)
    for root in roots.unbind(-1):
        root = root[:, None]
        z = torch.zeros_like(reconstructed[:, :1])
        reconstructed = torch.cat((reconstructed, z), -1) - torch.cat((z, reconstructed * root), -1)
        real_zero = z.real
        absolute = torch.cat((absolute, real_zero), -1) + torch.cat((real_zero, absolute * root.abs()), -1)
    error = (reconstructed - coefficients).abs()
    # Allow polynomial coefficient cancellation up to the stated backward error.
    return torch.isfinite(roots).all(-1) & (error <= RECONSTRUCTION_TOL * absolute).all(-1)


def eigvals(matrix):
    """Batched 4×4 or 8×8 roots. Unresolved CUDA rows use the exact LAPACK path."""
    device = matrix.device
    if device.type == "cpu":
        return torch.linalg.eigvals(matrix)
    if device.type != "cuda" or matrix.shape[-1] not in (4, 8) or os.environ.get("AERODECK_NO_TRITON") == "1":
        return torch.linalg.eigvals(matrix.cpu()).to(device)
    try:
        from .spectrum_cuda import polynomial_roots
    except ImportError:
        return torch.linalg.eigvals(matrix.cpu()).to(device)
    degree = matrix.shape[-1]
    if not matrix.numel():
        return torch.empty(matrix.shape[:-1], dtype=torch.complex64, device=device)
    coeff, scale = _companion_coefficients(matrix)
    roots = polynomial_roots(coeff)
    flat = matrix.reshape(-1, degree, degree)
    trusted = _verified(roots, coeff.reshape(-1, degree + 1))
    # Project choice: round nearly real reconstructions at double-precision
    # error scale. Near-coincident roots fall back to the direct eigensolver.
    real_tolerance = math.sqrt(torch.finfo(torch.float64).eps)
    near_real = roots.imag.abs() <= real_tolerance * (1 + roots.real.abs())
    roots = torch.complex(roots.real, torch.where(near_real, 0, roots.imag))
    # Nearly repeated roots are delicate for the coefficient recurrence. Use
    # direct matrix eigenvalues for those rows, including defective real roots.
    distance = (roots[:, :, None] - roots[:, None, :]).abs()
    diag = torch.eye(degree, device=device, dtype=torch.bool)
    trusted &= (distance.masked_fill(diag, torch.inf).amin((-1, -2)) > real_tolerance)
    roots = (roots.reshape(*matrix.shape[:-1]) * scale).reshape(-1, degree).to(
        torch.complex128 if matrix.dtype == torch.float64 else torch.complex64
    )
    rows = (~trusted).nonzero().flatten()
    if len(rows):
        roots[rows] = torch.linalg.eigvals(flat[rows].cpu()).to(device)
    return roots.reshape(*matrix.shape[:-1])


def lateral_vector(matrix, eigenvalue):
    """Use the largest adjugate column as a null vector of (A - lambda I)."""
    eye = torch.eye(4, dtype=matrix.dtype, device=matrix.device)
    values = matrix - eigenvalue[..., None, None] * eye
    others = torch.tensor([[j for j in range(4) if j != i] for i in range(4)],
                          dtype=torch.long, device=matrix.device)
    minor = values[..., others[:, None, :, None], others[None, :, None, :]]
    first, second, third = minor.unbind(-2)
    det = (first[..., 0] * (second[..., 1] * third[..., 2] - second[..., 2] * third[..., 1])
           - first[..., 1] * (second[..., 0] * third[..., 2] - second[..., 2] * third[..., 0])
           + first[..., 2] * (second[..., 0] * third[..., 1] - second[..., 1] * third[..., 0]))
    order = torch.arange(4, device=matrix.device)
    checkerboard = 1 - 2 * ((order[:, None] + order[None, :]) % 2)
    adjugate = (det * checkerboard).transpose(-1, -2)
    column = adjugate.abs().square().sum(-2).argmax(-1, keepdim=True)
    return adjugate.gather(-1, column[..., None].expand(*adjugate.shape[:-1], 1)).squeeze(-1)
