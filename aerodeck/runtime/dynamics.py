"""Local rigid-body dynamics shared by linearization and the reference simulator.

Body velocity and angular velocity use forward-right-down axes. Equations:
Beard & McLain, Small Unmanned Aircraft (2012), chapters 2–3.
"""

import torch

from .deck import GRAVITY, RHO0, air_angles


def gravity_body(phi, theta):
    return GRAVITY * torch.stack((-theta.sin(), phi.sin() * theta.cos(), phi.cos() * theta.cos()), -1)


def inverse_inertia(inertia):
    """Explicit inverse of a symmetric 3×3 tensor; singular rows stay flagged."""
    one, two, three = inertia.unbind(-2)
    adjugate = torch.stack((torch.linalg.cross(two, three),
                           torch.linalg.cross(three, one),
                           torch.linalg.cross(one, two)), dim=-1)
    determinant = (one * adjugate[..., :, 0]).sum(-1)
    divisor = torch.where(determinant != 0, determinant, 1)
    return adjugate / divisor[..., None, None]


def matvec(matrix, vector):
    return (matrix @ vector[..., None]).squeeze(-1)


def rigid_body(deck, velocity, rates, gravity, controls, rho=RHO0, *, angles=None):
    speed, alpha, beta = air_angles(velocity) if angles is None else angles
    force, moment, outside, f_dot, m_dot = deck.evaluate(
        speed, alpha, beta, rates, controls[..., :-1], controls[..., -1],
        rho, alpha_dot_response=True
    )
    mass = deck.broadcast(deck.mass, speed.ndim)[..., None]
    accel = gravity + force / mass - torch.linalg.cross(rates, velocity)
    # Solve the scalar implicit alpha-dot equation. F and M are affine in
    # alpha-dot; the derivative follows directly from atan2(w, u).
    u, _, w = velocity.unbind(-1)
    uw_squared = u.square() + w.square()
    f_dot = f_dot / mass
    numerator = u * accel[..., 2] - w * accel[..., 0]
    denominator = uw_squared - (u * f_dot[..., 2] - w * f_dot[..., 0])
    singular = (denominator == 0) & (uw_squared > 0)
    ad = torch.where((uw_squared > 0) & ~singular,
                     numerator / torch.where(denominator != 0, denominator, 1), 0)
    accel = accel + ad[..., None] * f_dot
    moment = moment + ad[..., None] * m_dot
    inertia = deck.broadcast(deck.inertia, speed.ndim)
    i_inv = deck.broadcast(deck.inverse_inertia, speed.ndim)
    omega_dot = matvec(i_inv, moment - torch.linalg.cross(rates, matvec(inertia, rates)))
    return accel, omega_dot, outside | singular


def local_rhs(deck, state, controls, rho=RHO0):
    """Eight-state local model (u,v,w,p,q,r,phi,theta); heading is cyclic."""
    velocity, rates = state[..., :3], state[..., 3:6]
    phi, theta = state[..., 6:].unbind(-1)
    accel, omega_dot, outside = rigid_body(deck, velocity, rates, gravity_body(phi, theta), controls, rho)
    p, q, r = rates.unbind(-1)
    phi_dot = p + (q * phi.sin() + r * phi.cos()) * theta.tan()
    theta_dot = q * phi.cos() - r * phi.sin()
    return torch.cat((accel, omega_dot, torch.stack((phi_dot, theta_dot), dim=-1)), -1), outside
