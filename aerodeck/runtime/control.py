"""Batched continuous LQR through the Hamiltonian stable invariant subspace."""

import torch


def _eigen_solution(h, n):
    device = h.device
    # LAPACK is faster for unresolved small problems and supports MPS fallback.
    if device.type != "cpu":
        h = h.cpu()
    eig, vectors = torch.linalg.eig(h)
    order = eig.real.argsort(dim=-1)[..., :n]
    stable = vectors.gather(-1, order[..., None, :].expand(*vectors.shape[:-1], n))
    above, below = stable.split(n, dim=-2)
    p_t, info = torch.linalg.solve_ex(above.transpose(-1, -2), below.transpose(-1, -2),
                                      check_errors=False)
    separated = (eig.real < 0).sum(-1) == n
    return p_t.transpose(-1, -2).real.to(device), ((info == 0) & separated).to(device)


def _sign_solution(h, n):
    """Stable projector from the matrix sign (Roberts, 1980, IJOC 32:677–687)."""
    value = h.double()
    eye = torch.eye(2 * n, dtype=value.dtype, device=value.device)
    ok = torch.ones_like(value[..., 0, 0], dtype=torch.bool)
    # Project choice: a fixed budget avoids synchronizing on each iteration;
    # the projector and CARE residual checks trigger the eigen fallback.
    for _ in range(18):
        inverse, info = torch.linalg.inv_ex(value, check_errors=False)
        ok = ok & (info == 0) & torch.isfinite(inverse).all((-1, -2))
        scale = (torch.linalg.matrix_norm(inverse) / torch.linalg.matrix_norm(value)).sqrt()
        scale = torch.where(ok & torch.isfinite(scale) & (scale > 0), scale, 1)[..., None, None]
        value = torch.where(ok[..., None, None], 0.5 * (value * scale + inverse / scale), eye)
    defect = (value @ value - eye).abs().amax((-1, -2))
    stable = (eye - value) / 2
    above, below = stable.split(n, dim=-2)
    transposed = above.transpose(-1, -2)
    p_t, info = torch.linalg.solve_ex(above @ transposed, above @ below.transpose(-1, -2),
                                      check_errors=False)
    # Project choice: conservative projector defect tolerance in float64.
    ok = ok & (defect <= 1e-8) & (info == 0) & torch.isfinite(p_t).all((-1, -2))
    return p_t.transpose(-1, -2).to(h.dtype), ok


def care(A, B, Q, R):
    """Return K, P and a validity bit for each batch element.

    SLICOT SB02MD stable invariant subspace formulation:
    https://www.slicot.org/objects/software/shared/doc/SB02MD.html
    R is supplied as a positive diagonal vector.
    """
    good = (torch.isfinite(A).all((-1, -2)) & torch.isfinite(B).all((-1, -2))
            & torch.isfinite(Q).all((-1, -2)) & torch.isfinite(R).all(-1) & (R > 0).all(-1))
    n = A.shape[-1]
    eye = torch.eye(n, device=A.device, dtype=A.dtype)
    A = torch.where(good[..., None, None], A, -eye)
    B = torch.where(good[..., None, None], B, 0)
    Q = torch.where(good[..., None, None], Q, eye)
    R = torch.where(good[..., None], R, 1)
    gam = (B / R[..., None, :]) @ B.transpose(-1, -2)
    h = torch.cat((torch.cat((A, -gam), -1), torch.cat((-Q, -A.transpose(-1, -2)), -1)), -2)

    def residual(p):
        ap = A.transpose(-1, -2) @ p + p @ A
        pgp = p @ gam @ p
        error = torch.linalg.matrix_norm(ap - pgp + Q) / (
            torch.linalg.matrix_norm(ap) + torch.linalg.matrix_norm(pgp) + torch.linalg.matrix_norm(Q)
        ).clamp_min(torch.finfo(A.dtype).eps)
        # Project choice: relative backward-error tolerance for fp32 LQR.
        return torch.isfinite(error) & (error <= 1e-3)

    if A.is_cuda:
        p, good_solver = _sign_solution(h, n)
        p = (p + p.transpose(-1, -2)) / 2
        fallback = (good & ~(good_solver & residual(p))).flatten().nonzero().flatten()
        if len(fallback):
            exact, ok = _eigen_solution(h.reshape(-1, 2 * n, 2 * n)[fallback], n)
            p.reshape(-1, n, n)[fallback] = exact
            good_solver.flatten()[fallback] = ok
    else:
        p, good_solver = _eigen_solution(h, n)
    p = (p + p.transpose(-1, -2)) / 2
    ok = good & good_solver & residual(p)
    gain = (B.transpose(-1, -2) @ p) / R[..., :, None]
    return torch.where(ok[..., None, None], gain, torch.nan), p, ok


def deck_lqr(deck, rows=None):
    a, b, speeds = deck.A, deck.B, deck.trim.speed
    limits = deck.deflection_max
    if rows is not None:
        a, b, speeds, limits = a[rows], b[rows], speeds[rows], limits[rows]
    x_scale = torch.cat((speeds[..., None].expand(*speeds.shape, 3),
                         torch.ones_like(a[..., 0, 3:])), -1)
    throttle = deck._power_interp.axes[1]
    u_scale = torch.cat((torch.where(limits > 0, limits, 1),
                         (throttle[-1] - throttle[0]).expand_as(limits[:, :1])), -1)[:, None]
    a = a * x_scale[..., None, :] / x_scale[..., :, None]
    b = b * u_scale[..., None, :] / x_scale[..., :, None]
    # Project choice: prioritize angle tracking and normalize velocities by trim
    # speed and commands by physical ranges. This is the reference LQR tuning.
    q = torch.diag(a.new_tensor((1., 1., 1., 0.3, 0.3, 0.3, 8., 8.))).expand_as(a)
    r = torch.ones_like(b[..., 0, :])
    gain, _, ok = care(a, b, q, r)
    return gain * u_scale[..., :, None] / x_scale[..., None, :], ok
