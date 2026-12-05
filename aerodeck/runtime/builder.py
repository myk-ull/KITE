"""Build a simulation deck from raw geometry and catalogue design fields."""

from importlib import import_module
from pathlib import Path

import torch

from aerodeck import schema
from aerodeck.surrogate import load_ensemble
from .control import deck_lqr
from .deck import Deck, RHO0
from .envelope import envelope, neutral_points
from .labels import label_densities, linear_labels
from .sim import step_test
from .trim import linearize, trim
from .trust import TrustRegion, checkpoint_digest, sample_trusted


def derive(deck, *, trim_speeds=None, rho=None, with_controller=False, with_step_test=False,
           tier1_covered_envelope=False):
    """Derive runtime quantities, with an opt-in grid-limited Tier 1 for profiles."""
    rho = getattr(deck, "rho", RHO0) if rho is None else rho
    speeds, deck.descriptors = envelope(deck, rho, tier1_covered_envelope=tier1_covered_envelope)
    if trim_speeds is not None:
        speeds = torch.as_tensor(trim_speeds, dtype=deck.static.dtype, device=deck.static.device)
        if speeds.ndim == 1:
            speeds = speeds.expand(len(deck), -1)
        if speeds.ndim != 2 or speeds.shape[0] != len(deck):
            raise ValueError("trim_speeds must have shape (n_speeds,) or (batch, n_speeds)")

    deck.trim = trim(deck, speeds, rho)
    deck.A, deck.B = linearize(deck, deck.trim, rho)
    linear_labels(deck, rho, tier1_covered_envelope=tier1_covered_envelope)
    # Envelope coverage is independent of the requested diagnostic trim speeds.
    # A custom speed list by itself cannot establish envelope-wide flyability.
    if trim_speeds is not None:
        deck.labels["tier1_linear"][:] = False
        deck.labels["tier1_evaluated"][:] = False

    if with_controller:
        deck.K, lqr_ok = deck_lqr(deck)
        deck.labels["lqr_ok"] = lqr_ok
    if with_step_test:
        # Keep the attempted cases distinguishable from skipped cases.
        deck.labels["lqr_attempted"] = torch.full_like(deck.trim.ok, with_controller)
        for key in ("step_test_attempted", "step_test_ok", "step_test_outside"):
            deck.labels[key] = torch.zeros_like(deck.trim.ok)
        if not with_controller:
            deck.labels["lqr_ok"] = torch.zeros_like(deck.trim.ok)
        candidates = torch.nonzero(deck.labels["tier1_linear"] & deck.labels["servo_rates_known"]).flatten()
        if len(candidates):
            if with_controller:
                gain, lqr_ok = deck.K[candidates], deck.labels["lqr_ok"][candidates]
            else:
                gain, lqr_ok = deck_lqr(deck, candidates)
                deck.labels["lqr_ok"][candidates] = lqr_ok
            deck.labels["lqr_attempted"][candidates] = True
            deck.labels["tier1_evaluated"][candidates] = True
            ready = lqr_ok.all(-1)
            fly_rows = candidates[ready]
            if len(fly_rows):
                passed, outside = step_test(
                    deck.subset(fly_rows), deck.trim.state[fly_rows],
                    deck.trim.controls[fly_rows], gain[ready], rho, return_outside=True,
                )
                deck.labels["step_test_attempted"][fly_rows] = True
                deck.labels["step_test_ok"][fly_rows] = passed
                deck.labels["step_test_outside"][fly_rows] = outside
                deck.labels["tier1"][fly_rows] = passed.all(-1)
        if tier1_covered_envelope and trim_speeds is None:
            # With the profile step test enabled, all valid decks get an
            # outcome. A design without the required servo data cannot pass.
            deck.labels["tier1_evaluated"] |= deck.valid
    return deck


class DeckBuilder:
    def __init__(self, ckpt, catalogue=None, device="cpu", *, trust_region=None):
        self.device = torch.device(device)
        self.catalogue = catalogue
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
                      with_step_test=step) if derived else deck
