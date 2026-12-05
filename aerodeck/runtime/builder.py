"""Build a simulation deck from raw geometry and catalogue design fields."""

from importlib import import_module
from pathlib import Path

import torch

from aerodeck import schema
from aerodeck.surrogate import load_ensemble
from .control import deck_lqr
from .deck import Deck, RHO0, air_angles
from .dynamics import matvec
from .envelope import AttachedFlow, EnvelopeConfig, envelope, neutral_points
from .labels import STEP_DIAGNOSTICS, label_densities, linear_labels
from .sim import (
    DEFAULT_DT, STEP_ANGLE, STEP_ANGLE_TOL, STEP_DURATION, STEP_END, STEP_RATE_TOL,
    STEP_SPEED_FRAC_TOL, STEP_START, STEP_TRACKING_FRACTION, _from_local, fly,
    rk4, roll_pitch, to_local,
)
from .trim import linearize, trim
from .trust import TrustRegion, checkpoint_digest, sample_trusted


# plan-aerodeck §9.3 nominal-reference flight duration.
CLOSED_LOOP_SECONDS = 30.0


class _FlightDomain:
    """Apply the attached upper-alpha bound at every RK4 stage."""
    def __init__(self, deck):
        self.deck = deck
        self.flow = AttachedFlow(deck)

    def __getattr__(self, name):
        return getattr(self.deck, name)

    def evaluate(self, speed, alpha, beta, *args, **kwargs):
        force, moment, outside, f_dot, m_dot = self.deck.evaluate(speed, alpha, beta, *args, **kwargs)
        return force, moment, outside | (alpha >= self.flow.max_alpha(speed)), f_dot, m_dot


def _closed_loop(deck, reference, trim_controls, gain, rho):
    state = _from_local(reference)
    domain = _FlightDomain(deck)
    limits = deck.deflection_max[:, None, :]
    mask = deck.mask[:, None, :]
    rate = deck.actuators["rate_rad_s"][:, None, :]
    rate = torch.where(torch.isfinite(rate), rate, torch.inf) * DEFAULT_DT
    lag = deck.actuators.get("lag_s", torch.zeros_like(deck.deflection_max))[:, None, :]
    actuator_fraction = torch.where(lag > 0, -torch.expm1(-DEFAULT_DT / lag), 1)
    throttle = deck._power_interp.axes[1]
    surfaces = trim_controls[..., :-1]
    good = torch.isfinite(state).all(-1) & torch.isfinite(gain).all((-1, -2))
    for _ in range(round(CLOSED_LOOP_SECONDS / DEFAULT_DT)):
        commands = trim_controls - matvec(gain, to_local(state) - reference)
        requested = commands[..., :-1].clamp(-limits, limits) * mask
        surfaces = surfaces + ((requested - surfaces) * actuator_fraction).clamp(-rate, rate)
        controls = torch.cat((surfaces, commands[..., -1:].clamp(throttle[0], throttle[-1])), -1)
        updated, outside = rk4(domain, state, controls, DEFAULT_DT, rho)
        finite = torch.isfinite(updated).all(-1)
        state = torch.where(finite[..., None], updated, state)
        good = good & finite & ~outside
    speed, alpha, beta = air_angles(state[..., 3:6])
    a, b, v = deck._static_interp.axes
    power_speed = deck._power_interp.axes[0]
    lower, upper = torch.maximum(v[0], power_speed[0]), torch.minimum(v[-1], power_speed[-1])
    return (good & (alpha >= a[0]) & (alpha < domain.flow.max_alpha(speed)) &
            (beta >= b[0]) & (beta <= b[-1]) & (speed >= lower) & (speed <= upper))


def _step_diagnostics(deck, state, controls, gain, rho):
    result = fly(deck, state, controls, gain, duration=STEP_DURATION, rho=rho,
                 record_every=max(1, round(0.1 / DEFAULT_DT)))
    attitude = roll_pitch(result.history[..., 6:10]) - state[..., 6:]
    active = (result.times >= STEP_START) & (result.times <= STEP_END)
    peak = torch.where(active[:, None, None, None], attitude, -torch.inf).amax(0)
    error = (to_local(result.final) - state).abs()
    speed = error[..., :3].norm(dim=-1) / state[..., :3].norm(dim=-1)
    rate = error[..., 3:6].amax(-1)
    angle = error[..., 6:].amax(-1)
    passed = (result.finite & ~result.outside & (peak >= STEP_ANGLE * STEP_TRACKING_FRACTION).all(-1)
              & (speed <= STEP_SPEED_FRAC_TOL) & (rate <= STEP_RATE_TOL) & (angle <= STEP_ANGLE_TOL))
    return passed, result.outside, (*peak.unbind(-1), speed, rate, angle)


def derive(deck, *, trim_speeds=None, rho=None, with_controller=False, with_step_test=False,
           tier1_covered_envelope=False, envelope_config=EnvelopeConfig()):
    """Derive continuation probes and, when requested, evaluate nonlinear Tier 1.

    The historical tier1_covered_envelope keyword is accepted for profile callers.
    Continuation coverage applies to every Tier 1 evaluation.
    """
    rho = getattr(deck, "rho", RHO0) if rho is None else rho
    speeds, deck.descriptors, initial, flow = envelope(deck, rho, config=envelope_config, with_initial=True)
    if trim_speeds is not None:
        speeds = torch.as_tensor(trim_speeds, dtype=deck.static.dtype, device=deck.static.device)
        if speeds.ndim == 1:
            speeds = speeds.expand(len(deck), -1)
        if speeds.ndim != 2 or speeds.shape[0] != len(deck):
            raise ValueError("trim_speeds must have shape (n_speeds,) or (batch, n_speeds)")
        initial = None

    deck.trim = trim(deck, speeds, rho, initial=initial, alpha_max=flow.max_alpha(speeds))
    deck.A, deck.B = linearize(deck, deck.trim, rho)
    linear_labels(deck, rho)
    labels = deck.labels
    # Custom requests are diagnostics and cannot substitute for the three envelope probes.
    if trim_speeds is not None:
        labels["tier1_linear"][:] = False
        labels["tier1_evaluated"][:] = False

    if with_controller:
        deck.K, labels["lqr_ok"] = deck_lqr(deck)
    if with_step_test:
        labels["lqr_attempted"] = torch.full_like(deck.trim.ok, with_controller)
        for key in ("step_test_attempted", "step_test_ok", "step_test_outside",
                    "closed_loop_attempted", "closed_loop_ok"):
            labels[key] = torch.zeros_like(deck.trim.ok)
        for key in STEP_DIAGNOSTICS:
            labels[key] = torch.full_like(deck.trim.speed, torch.nan)
        if not with_controller:
            labels["lqr_ok"] = torch.zeros_like(deck.trim.ok)
        candidates = torch.nonzero(labels["tier1_linear"] & labels["servo_rates_known"]).flatten()
        if len(candidates):
            if with_controller:
                gain, lqr_ok = deck.K[candidates], labels["lqr_ok"][candidates]
            else:
                gain, lqr_ok = deck_lqr(deck, candidates)
                labels["lqr_ok"][candidates] = lqr_ok
            labels["lqr_attempted"][candidates] = True
            ready = lqr_ok.all(-1)
            fly_rows = candidates[ready]
            if len(fly_rows):
                subset = deck.subset(fly_rows)
                state, controls = deck.trim.state[fly_rows], deck.trim.controls[fly_rows]
                gain = gain[ready]
                safe = _closed_loop(subset, state, controls, gain, rho)
                labels["closed_loop_attempted"][fly_rows] = True
                labels["closed_loop_ok"][fly_rows] = safe
                labels["tier1"][fly_rows] = safe.all(-1)
                passed, outside, diagnostics = _step_diagnostics(subset, state, controls, gain, rho)
                labels["step_test_attempted"][fly_rows] = True
                labels["step_test_ok"][fly_rows] = passed
                labels["step_test_outside"][fly_rows] = outside
                for key, values in zip(STEP_DIAGNOSTICS, diagnostics, strict=True):
                    labels[key][fly_rows] = values
        if trim_speeds is None:
            labels["tier1_evaluated"] |= deck.valid
    return deck


class DeckBuilder:
    def __init__(self, ckpt, catalogue=None, device="cpu", *, trust_region=None,
                 envelope_config=EnvelopeConfig()):
        self.device = torch.device(device)
        self.catalogue = catalogue
        self.envelope_config = envelope_config
        if isinstance(trust_region, (str, Path)):
            trust_region = TrustRegion.from_json(trust_region)
        self.trust_region = trust_region
        if trust_region is not None:
            if ckpt is None:
                raise ValueError("a trust region requires a surrogate checkpoint")
            expected = trust_region.checkpoint_sha256
            if expected is not None and (not isinstance(ckpt, (str, Path)) or checkpoint_digest(ckpt) != expected):
                raise ValueError("trust region was calibrated for a different checkpoint")
        if isinstance(ckpt, (str, Path)):
            self.ensemble = load_ensemble(ckpt, self.device)
            self.version = Path(ckpt).name
        else:
            self.ensemble = ckpt
            self.version = "in-memory"
        if trust_region is not None and getattr(self.ensemble, "split_layout_counts", None):
            trained = self.ensemble.split_layout_counts["train"]
            if not set(trust_region.allowed_layouts) <= trained.keys():
                raise ValueError("trust region includes a layout absent from training")

    def _raw_batch(self, raw):
        from aerodeck.grammar.design import N_RAW

        raw = torch.as_tensor(raw, dtype=torch.float32, device=self.device)
        if raw.ndim == 1:
            raw = raw.unsqueeze(0)
        if raw.ndim != 2 or raw.shape[1] != N_RAW:
            raise ValueError(f"expected raw design tensor of shape (batch, {N_RAW})")
        return raw

    def _predict(self, raw, *, table_std=False):
        from aerodeck.grammar.design import aero_features, channel_mask
        from aerodeck.grammar.geometry import reference_values

        if self.ensemble is None:
            raise ValueError("building predicted decks requires a surrogate checkpoint")
        references = torch.stack(reference_values(raw), -1)
        return self.ensemble(aero_features(raw), channel_mask(raw), references, table_std=table_std)

    @torch.no_grad()
    def assess_trust(self, raw):
        """Evaluate the reset gate without mass, propulsion or trim work."""
        if self.trust_region is None:
            raise ValueError("trust assessment requires a configured trust region")
        raw = self._raw_batch(raw)
        return self.trust_region.evaluate(raw, self._predict(raw))

    def sample_trusted(self, draw, n, *, max_attempts, proposal_batch_size=None, fallback=None):
        return sample_trusted(self, draw, n, max_attempts=max_attempts,
                              proposal_batch_size=proposal_batch_size, fallback=fallback)

    @torch.no_grad()
    def build(self, raw, with_controller=False, *, with_step_test=False, trim_speeds=None,
              derive_quantities=True, table_std=False, rho=None, densities=None):
        """Build at a site density and optionally label across density samples."""
        raw = self._raw_batch(raw)
        aero = self._predict(raw, table_std=table_std)
        return self._assemble(raw, aero, trim_speeds, rho, with_controller, with_step_test,
                              derive_quantities, "surrogate-" + self.version, densities=densities)

    @torch.no_grad()
    def build_from_tables(self, raw, aero, with_controller=False, *, with_step_test=False,
                          trim_speeds=None, derive_quantities=True, rho=None, densities=None):
        """Build an identical runtime deck from truth arrays or external A.4 tables."""
        raw = self._raw_batch(raw)
        aero = {key: torch.as_tensor(aero[key], device=self.device,
                                     dtype=torch.bool if key == "mask" else raw.dtype)
                for key in ("static", "rates", "controls", "mask", "refs")}
        if aero["static"].ndim == len(schema.STATIC_SHAPE):
            aero = {key: value.unsqueeze(0) for key, value in aero.items()}
        return self._assemble(raw, aero, trim_speeds, rho, with_controller, with_step_test,
                              derive_quantities, "generator-" + schema.GENERATOR_VERSION, densities=densities)

    def _assemble(self, raw, aero, speeds, rho, controller, step, derived, source, *, densities=None):
        if densities is not None:
            if not derived:
                raise ValueError("density labels require derive_quantities=True")
            return label_densities(
                lambda density: self._assemble(raw, aero, speeds, density, controller, step, derived, source),
                densities, rho=rho,
            )
        from aerodeck.analytic import alpha_dot, catalogue
        from aerodeck.grammar.design import FIELD_INDEX, control_max_deg

        mass_module = import_module("aerodeck.analytic.mass")
        powertrain = import_module("aerodeck.analytic.powertrain")
        if self.catalogue is None:
            self.catalogue = catalogue.load()
        cat = self.catalogue
        np_grid = neutral_points(aero)
        ref_speed = len(schema.V_MS) // 2  # O3 middle speed for battery balance.
        x_np = np_grid[:, ref_speed]
        balance_np = torch.isfinite(x_np)
        x_np = torch.where(balance_np, x_np, aero["refs"][:, 3])
        mass = mass_module.mass_properties(raw, x_np, cat)
        mass["balance_ok"] = mass["balance_ok"] & balance_np
        rho = RHO0 if rho is None else rho
        power = powertrain.tables(raw, cat, rho=rho)
        if "energy_wh" not in power:
            capacity = cat.select(raw, "cell", "cells", "capacity_ah")
            voltage = cat.select(raw, "cell", "cells", "nominal_v")
            power["energy_wh"] = capacity * voltage * raw[:, FIELD_INDEX["battery_series"]] * raw[:, FIELD_INDEX["battery_parallel"]]
        limit_rad = torch.deg2rad(control_max_deg(raw))
        travel = cat.select(raw, "servo", "servos", "seconds_per_60deg")
        lag = cat.select(raw, "servo", "servos", "response_lag_s")
        actuators = dict(rate_rad_s=(torch.pi / 3 / travel)[:, None].expand_as(limit_rad),
                         lag_s=lag[:, None].expand_as(limit_rad))
        offset = raw[:, FIELD_INDEX["thrust_offset"]]
        angle = torch.deg2rad(raw[:, FIELD_INDEX["thrust_angle"]])
        fuselage = raw[:, FIELD_INDEX["fus_length"]]
        pusher = raw[:, FIELD_INDEX["pusher"]].bool()
        zero = torch.zeros_like(offset)
        # Project choice for raw convention: positive angle is thrust-up,
        # positive offset is body-down. Tractor at nose, pusher at aft station.
        axis = torch.stack((angle.cos(), zero, -angle.sin()), -1)
        origin = torch.stack((torch.where(pusher, -fuselage, zero), zero, offset), -1)
        deck = Deck(aero, mass, power, limit_rad, alpha_dot(raw, aero["refs"]), actuators,
                    thrust_axis=axis, thrust_origin=origin, torque_direction=-power["rotation"])
        deck.rho = rho
        deck._raw = raw
        deck._provenance.update(source=source, schema_version=schema.SCHEMA_VERSION)
        if source.startswith("surrogate-"):
            deck._provenance.update(self.ensemble.provenance)
            if self.trust_region is not None:
                deck.trusted, deck.trust_flags = self.trust_region.evaluate(raw, aero)
        return derive(deck, trim_speeds=speeds, rho=rho, with_controller=controller,
                      with_step_test=step, envelope_config=self.envelope_config) if derived else deck
