"""Aerodynamic forces and moments in the body frame, about the current CG."""

from dataclasses import dataclass

import torch

from aerodeck import schema

from .interpolate import Interpolator

# ISO 2533 standard sea-level density; BIPM conventional standard gravity.
RHO0 = 1.225
GRAVITY = 9.80665


@dataclass
class FlightState:
    velocity: torch.Tensor
    rates: torch.Tensor
    rho: torch.Tensor | float = RHO0
    alpha_dot: torch.Tensor | float = 0.0


@dataclass
class Controls:
    deflections: torch.Tensor
    throttle: torch.Tensor


def air_angles(velocity):
    u, v, w = velocity.unbind(-1)
    return torch.linalg.vector_norm(velocity, dim=-1), torch.atan2(w, u), torch.atan2(v, torch.hypot(u, w))


def body_velocity(speed, alpha, beta):
    return torch.stack((speed * alpha.cos() * beta.cos(), speed * beta.sin(),
                        speed * alpha.sin() * beta.cos()), dim=-1)


def wind_basis(alpha, beta):
    cos_alpha, sin_alpha = alpha.cos(), alpha.sin()
    cos_beta, sin_beta = beta.cos(), beta.sin()
    zero = torch.zeros_like(alpha)
    forward = torch.stack((cos_alpha * cos_beta, sin_beta, sin_alpha * cos_beta), dim=-1)
    side = torch.stack((-cos_alpha * sin_beta, cos_beta, -sin_alpha * sin_beta), dim=-1)
    up = torch.stack((sin_alpha, zero, -cos_alpha), dim=-1)
    return forward, side, up


class Deck:
    """One batched set of geometry, mass, inertia, aerodynamics and propulsion."""

    def __init__(self, aero, mass, power, deflection_max, alpha_dot=None, actuator=None,
                 *, thrust_axis=None, thrust_origin=None, torque_direction=None):
        self.static = aero["static"]
        self.rates = aero["rates"]
        self.controls = aero["controls"]
        self.mask = aero["mask"].bool()
        self.refs = aero["refs"]
        self.mass = mass["mass"]
        self.cg = mass["cg"]
        self.inertia = mass["inertia"]
        from .dynamics import inverse_inertia
        self.inverse_inertia = inverse_inertia(self.inertia)
        self.balance_ok = mass.get("balance_ok", torch.ones_like(self.mass, dtype=torch.bool))
        self.battery_x = mass.get("battery_x")
        self.power = power
        self.deflection_max = deflection_max
        self.actuators = {} if actuator is None else actuator
        self.uncertainty = {key: aero[key] for key in ("std", "spread", "distance", "ood") if key in aero}
        self.trusted = torch.zeros_like(self.mass, dtype=torch.bool)
        self.trust_flags = {}
        self.out_of_grid = torch.zeros_like(self.mass, dtype=torch.bool)
        self.valid = self._validity()
        self.validity = {"numerical": self.valid, "balance_ok": self.balance_ok}
        self.validity.update({key: mass[key] for key in ("structural_ok", "within_mtow", "battery_fits", "part_data_ok")
                              if key in mass})
        if isinstance(power.get("limits"), dict) and "compatible" in power["limits"]:
            self.validity["powertrain_compatible"] = power["limits"]["compatible"]
        if "prop_data_covered" in power:
            self.validity["prop_data_covered"] = power["prop_data_covered"]
        self.trim = self.A = self.B = self.K = self.labels = self.eigenvalues = None
        self.descriptors = None
        self._provenance = {}
        self._raw = None
        self._aero = aero
        self._mass = mass

        zero_xyz = torch.zeros_like(self.cg)
        if thrust_axis is None:
            thrust_axis = zero_xyz.clone()
            thrust_axis[:, 0] = 1
        self.thrust_axis = thrust_axis
        self.thrust_origin = zero_xyz if thrust_origin is None else thrust_origin
        self.torque_direction = -torch.ones_like(self.mass) if torque_direction is None else torque_direction
        self.alpha_dot = alpha_dot if alpha_dot is not None else {
            key: torch.zeros_like(self.mass) for key in ("CLad", "Cmad")
        }
        device, dtype = self.static.device, self.static.dtype
        self._static = self.static.flatten(2).transpose(1, 2).contiguous()
        self._rates = self.rates.flatten(2).transpose(1, 2).contiguous()
        self._controls = self.controls.flatten(3).transpose(2, 3).contiguous()
        self._power = torch.stack([power[k] for k in ("thrust", "torque", "current", "power")], dim=-1).flatten(1, 2)
        self._indices = torch.arange(len(self), device=device)
        self._channels = torch.arange(len(schema.CHANNELS), device=device)
        self._static_interp = Interpolator((schema.ALPHA_RAD, schema.BETA_RAD, schema.V_MS),
                                           device=device, dtype=dtype, batched=True)
        self._rate_interp = Interpolator((schema.ALPHA_RAD, schema.V_MS), device=device, dtype=dtype, batched=True)
        self._control_interp = Interpolator((schema.DELTA_NORM, schema.ALPHA_RAD, schema.V_MS),
                                            device=device, dtype=dtype, batched=True)
        self._power_interp = Interpolator((power["V"], power["throttle"]), device=device, dtype=dtype, batched=True)

    def __len__(self):
        return len(self.mass)

    @property
    def provenance(self):
        if self._raw is not None and "design_hash" not in self._provenance:
            from aerodeck.grammar.design import design_hash
            self._provenance["design_hash"] = design_hash(self._raw.detach().cpu().numpy())
        return self._provenance

    def _validity(self):
        # Sylvester's criterion for a positive-definite symmetric inertia tensor.
        a, b, c = self.inertia.unbind(-2)
        determinant = (a * torch.linalg.cross(b, c)).sum(-1)
        minors = (a[..., 0] > 0) & (a[..., 0] * b[..., 1] > a[..., 1] * b[..., 0]) & (determinant > 0)
        valid = (self.mass > 0) & torch.isfinite(self.mass) & minors
        valid &= torch.isfinite(self.cg).all(-1) & torch.isfinite(self.inertia).flatten(1).all(-1)
        valid &= (self.refs[:, :3] > 0).all(-1) & torch.isfinite(self.refs).all(-1)
        for key in ("static", "rates", "controls"):
            valid &= torch.isfinite(getattr(self, key)).flatten(1).all(-1)
        for key in ("thrust", "torque", "current", "power"):
            valid &= torch.isfinite(self.power[key]).flatten(1).all(-1)
        return valid

    def subset(self, rows):
        def select(fields, same=()):
            return {key: (value[rows] if torch.is_tensor(value) and key not in same and value.ndim
                          else value) for key, value in fields.items() if key != "std"}

        deck = Deck(select(self._aero), select(self._mass), select(self.power, ("V", "throttle")),
                    self.deflection_max[rows], select(self.alpha_dot), select(self.actuators),
                    thrust_axis=self.thrust_axis[rows], thrust_origin=self.thrust_origin[rows],
                    torque_direction=self.torque_direction[rows])
        deck.trusted = self.trusted[rows]
        deck.trust_flags = select(self.trust_flags)
        return deck

    def broadcast(self, value, query_ndim):
        return value.reshape(len(self), *(1,) * (query_ndim - 1), *value.shape[1:])

    def power_at(self, speed, throttle):
        indices = self.broadcast(self._indices, speed.ndim)
        return self._power_interp(self._power, indices, speed, throttle, ordered=True)

    def evaluate(self, speed, alpha, beta, rates, deflections, throttle, rho=RHO0, alpha_dot=0.0,
                 *, alpha_dot_response=False, dynamic=True):
        query_ndim = speed.ndim
        idx = self.broadcast(self._indices, query_ndim)
        area, span, chord, x_ref = self.broadcast(self.refs, query_ndim).unbind(-1)
        static, invalid_static = self._static_interp(self._static, idx, alpha, beta, speed, ordered=True)
        cl, cd, cy, roll, cm, cn = static.unbind(-1)
        inv_speed = torch.where(speed > 0, 0.5 / speed, 0)
        if dynamic:
            derivatives, _ = self._rate_interp(self._rates, idx, alpha, speed, ordered=True)
            clq, cdq, cmq, cyp, clp, cnp, cyr, clr, cnr = derivatives.unbind(-1)
            p, q, r = rates.unbind(-1)
            p, q, r = p * span * inv_speed, q * chord * inv_speed, r * span * inv_speed
            cl, cd, cm = cl + clq * q, cd + cdq * q, cm + cmq * q
            cy, roll, cn = cy + cyp * p + cyr * r, roll + clp * p + clr * r, cn + cnp * p + cnr * r
        mask = self.broadcast(self.mask, query_ndim)
        limits = self.broadcast(self.deflection_max, query_ndim)
        delta = torch.where(mask, deflections / torch.where(limits > 0, limits, 1), 0)
        increments, invalid_controls = self._control_interp(
            self._controls, idx[..., None], delta, alpha[..., None], speed[..., None],
            channel_index=self._channels, ordered=True,
        )
        inc_cl, inc_cd, inc_cy, inc_roll, inc_cm, inc_cn = (increments * mask[..., None]).sum(-2).unbind(-1)
        lift_dot = self.broadcast(self.alpha_dot["CLad"], query_ndim) * chord * inv_speed
        pitch_dot = self.broadcast(self.alpha_dot["Cmad"], query_ndim) * chord * inv_speed
        cl = cl + inc_cl + lift_dot * alpha_dot
        cm = cm + inc_cm + pitch_dot * alpha_dot
        cd, cy, roll, cn = cd + inc_cd, cy + inc_cy, roll + inc_roll, cn + inc_cn

        dynamic_pressure_area = 0.5 * rho * speed.square() * area  # textbook q = rho V² / 2
        forward, side, up = wind_basis(alpha, beta)
        aero_force = dynamic_pressure_area[..., None] * (
            -cd[..., None] * forward + cy[..., None] * side + cl[..., None] * up
        )
        aero_moment = dynamic_pressure_area[..., None] * torch.stack(
            (roll * span, cm * chord, cn * span), dim=-1
        )
        origin = torch.stack((x_ref, torch.zeros_like(x_ref), torch.zeros_like(x_ref)), dim=-1)
        cg = self.broadcast(self.cg, query_ndim)
        aero_arm = (origin - cg).expand_as(aero_force)
        aero_moment = aero_moment + torch.linalg.cross(aero_arm, aero_force)
        power, invalid_power = self.power_at(speed, throttle)
        thrust, torque = power[..., :2].unbind(-1)
        thrust_axis = self.broadcast(self.thrust_axis, query_ndim)
        thrust_force = thrust[..., None] * thrust_axis
        thrust_arm = self.broadcast(self.thrust_origin, query_ndim) - cg
        thrust_moment = torch.linalg.cross(thrust_arm.expand_as(thrust_force), thrust_force)
        thrust_moment = thrust_moment + (
            torque * self.broadcast(self.torque_direction, query_ndim)
        )[..., None] * thrust_axis
        outside = invalid_static | (invalid_controls & mask).any(-1) | invalid_power
        result = (aero_force + thrust_force, aero_moment + thrust_moment, outside)
        if alpha_dot_response:
            force_dot = (dynamic_pressure_area * lift_dot)[..., None] * up
            moment_dot = torch.stack((torch.zeros_like(pitch_dot),
                                      dynamic_pressure_area * chord * pitch_dot,
                                      torch.zeros_like(pitch_dot)), -1)
            moment_dot = moment_dot + torch.linalg.cross(aero_arm, force_dot)
            return (*result, force_dot, moment_dot)
        return result

    def forces_moments(self, state, controls):
        """Return (F, M). The latest clamp flags are stored on deck.out_of_grid."""
        if isinstance(state, FlightState):
            speed, alpha, beta = air_angles(state.velocity)
            rates, rho, alpha_dot = state.rates, state.rho, state.alpha_dot
        else:
            velocity = state.get("velocity", state.get("airspeed_body"))
            if velocity is None:
                speed, alpha, beta = (state[key] for key in ("V", "alpha", "beta"))
            else:
                speed, alpha, beta = air_angles(velocity)
            rates, rho, alpha_dot = state["rates"], state.get("rho", RHO0), state.get("alpha_dot", 0.0)
        if isinstance(controls, Controls):
            deflections, throttle = controls.deflections, controls.throttle
        else:
            deflections, throttle = controls["deflections"], controls["throttle"]
        force, moment, outside = self.evaluate(speed, alpha, beta, rates, deflections, throttle, rho, alpha_dot)
        self.out_of_grid = outside
        return force, moment
