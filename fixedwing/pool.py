"""Gated deck registration and device-resident per-environment flight slots."""

import json
import math
import struct
import warnings
from copy import copy
from hashlib import blake2b, sha256
from pathlib import Path

import torch

from aerodeck.grammar.design import AERO_SPEC, DESIGN_SPEC, FIELD_INDEX, N_RAW, RAW_FIELDS, aero_features
from aerodeck.runtime import DeckBuilder
from aerodeck.runtime.deck import RHO0
from aerodeck.runtime.trust import layout_ids, sample_trusted

from .config import PoolConfig
from .limits import contact_points

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "aerodeck/checkpoints/deploy-all.pt"
DEFAULT_TRUST = ROOT / "aerodeck/validate/reports/production_v2/trust_region.json"
DEFAULT_BANK = ROOT / "fixedwing/bank/bank_v0_truth.pt"
DEFAULT_BANK = DEFAULT_BANK if DEFAULT_BANK.is_file() else DEFAULT_BANK.with_name("bank_v0.pt")
SEA_LEVEL_BANK = ROOT / "fixedwing/bank/bank_v0_sealevel_truth.pt"
SEA_LEVEL_BANK = SEA_LEVEL_BANK if SEA_LEVEL_BANK.is_file() else SEA_LEVEL_BANK.with_name("bank_v0_sealevel.pt")
PROPOSAL = Path(__file__).with_name("proposal_v0.json")
DEFAULT_POOL_CONFIG = PoolConfig()
RK4_LIMIT = 2.785  # Spec §5, classical RK4 negative real-axis stability boundary.
GATE_NAMES = ("trusted", "tier1", "step_test_ok", "lqr_ok", "valid", "battery_fits", "balance_ok", "rk4_ok")
DECK_FIELDS = (
    "_static",
    "_rates",
    "_controls",
    "_power",
    "refs",
    "mass",
    "cg",
    "inertia",
    "inverse_inertia",
    "mask",
    "deflection_max",
    "thrust_axis",
    "thrust_origin",
    "torque_direction",
)
_OTHER_CONTINUOUS = tuple(v for v in DESIGN_SPEC if v not in AERO_SPEC and v.kind == "continuous")
_OTHER_DISCRETE = tuple(v for v in DESIGN_SPEC if v not in AERO_SPEC and v.kind != "continuous")


class DesignRejected(ValueError):
    def __init__(self, rejected):
        super().__init__("submitted designs failed deck gates; see .rejected")
        self.rejected = rejected


def _hashes(raw):
    # Same canonical little-endian float32 format as aerodeck. Registration
    # may copy to the host; slot assignment and auto-reset never hash rows.
    rows = torch.where(raw == 0, 0.0, raw).cpu().tolist()
    fmt = f"<{raw.shape[1]}f"
    return [blake2b(struct.pack(fmt, *row), digest_size=8).hexdigest() for row in rows]


def _gates(deck, dt):
    return torch.stack(
        (
            deck.trusted,
            deck.labels["tier1"],
            deck.labels["step_test_ok"].all(-1),
            deck.labels["lqr_ok"].all(-1),
            deck.valid,
            deck.validity["battery_fits"],
            deck.balance_ok,
            deck.eigenvalues.abs().flatten(1).amax(-1) * dt <= RK4_LIMIT,
        ),
        dim=-1,
    )


def _design_features(raw):
    """Extend aerodeck's aero encoding with the powertrain, balance and mission fields."""
    fields = [FIELD_INDEX[v.name] for v in _OTHER_CONTINUOUS]
    lower, upper = raw.new_tensor([v.bounds for v in _OTHER_CONTINUOUS]).unbind(-1)
    features = [aero_features(raw), (raw[:, fields] - lower) / (upper - lower)]
    for v in _OTHER_DISCRETE:
        lo, hi = map(int, v.bounds)
        category = raw[:, FIELD_INDEX[v.name]].long() - lo
        features.append(torch.nn.functional.one_hot(category, hi - lo + 1).to(raw.dtype))
    return torch.cat(features, dim=-1)


def _motor_tau(deck, raw, catalogue):
    def part(name, group, field, missing=float("nan")):
        return catalogue.select(raw, name, group, field, missing=missing)

    diameter = part("prop", "props", "diameter_m")
    mass = part("prop", "props", "mass_kg")
    rotor = part("motor", "motors", "rotor_inertia_kg_m2", 0.0)
    # Spec §6.3, S9: uniform-rod prop inertia and SI motor reciprocity.
    inertia = mass * diameter.square() / 12 + rotor
    resistance = part("motor", "motors", "resistance_ohm") + part("esc", "escs", "resistance_ohm", 0.0)
    kt = 60 / (math.tau * part("motor", "motors", "kv_rpm_v"))
    speed, throttle = deck.trim.speed, deck.trim.controls[..., -1]
    rpm, _ = deck._power_interp(
        deck.power["rpm"].flatten(1, 2)[..., None],
        deck._indices[:, None],
        speed,
        throttle,
        ordered=True,
    )
    omega = rpm[..., 0] * (math.tau / 60)
    power, _ = deck.power_at(speed, throttle)
    prop_derivative = torch.where(omega > 0, 2 * power[..., 1] / omega, 0)
    return inertia[:, None] / (kt[:, None].square() / resistance[:, None] + prop_derivative)


class DeckPool:
    """Register unique designs once at a fixed site density and clock rate."""

    def __init__(self, builder: DeckBuilder, *, dt=0.01, rho=RHO0, cfg=DEFAULT_POOL_CONFIG):
        if builder.trust_region is None:
            raise ValueError("DeckPool requires a calibrated trust region")
        if cfg.build_batch_size < 1:
            raise ValueError("deck build batch size must be positive")
        self.builder = builder
        self.cfg = cfg
        self.device = torch.empty(0, device=builder.device).device
        # SIM H5 applies to deck construction as well as flight.
        torch.backends.cuda.matmul.allow_tf32 = False
        self.dt = dt  # Plan-sim §5.
        self.rho = self.effective_rho = rho
        self.bank = torch.empty(0, device=self.device, dtype=torch.int64)
        self.rows = {}
        self.hashes: list[str] = []
        self._registered: dict[str, tuple[int, list[bool]]] = {}
        self._template = None
        self.checkpoint_hash = builder.trust_region.checkpoint_sha256
        self.trust_hash = self.bank_hash = self.truth_hash = None
        self._counts = torch.zeros(len(GATE_NAMES) + 2, dtype=torch.int64, device=self.device)

    @classmethod
    def load(
        cls,
        device,
        *,
        checkpoint=DEFAULT_CHECKPOINT,
        trust_region=DEFAULT_TRUST,
        bank=DEFAULT_BANK,
        rho=RHO0,
        dt=0.01,
        cfg=DEFAULT_POOL_CONFIG,
        initial_designs=None,
    ):
        pool = cls(DeckBuilder(checkpoint, device=device, trust_region=trust_region), dt=dt, rho=rho, cfg=cfg)
        pool.trust_hash = sha256(Path(trust_region).read_bytes()).hexdigest()
        if pool.checkpoint_hash is None:
            from aerodeck.runtime.trust import checkpoint_digest

            pool.checkpoint_hash = checkpoint_digest(checkpoint)
        if bank == DEFAULT_BANK and rho == RHO0 and SEA_LEVEL_BANK.is_file():
            bank = SEA_LEVEL_BANK
        if bank is not None and Path(bank).is_file():
            artifact = torch.load(bank, map_location="cpu", weights_only=True)
            if "raw_fields" in artifact and tuple(artifact["raw_fields"]) != tuple(RAW_FIELDS):
                raise ValueError("the design bank uses a different raw field order")
            indices, flags = pool.register(artifact["raw"])
            if not (indices >= 0).all():
                counts = dict(zip(GATE_NAMES, (~flags).sum(0).tolist(), strict=True))
                warnings.warn(
                    f"design bank rows failed re-gating at site density: {counts}", RuntimeWarning, stacklevel=2
                )
            pool.bank = indices[indices >= 0].unique(sorted=True)
            pool.bank_hash = sha256(Path(bank).read_bytes()).hexdigest()
        if not len(pool.bank) and initial_designs is not None:
            rows, flags = pool.register(initial_designs)
            if not bool(flags.all()):
                raise DesignRejected({"mask": rows < 0, "flags": flags})
            pool.set_bank(rows)
        if not len(pool.bank):
            pool._sample_bank()
        return pool

    def _sample_bank(self):
        proposal = json.loads(PROPOSAL.read_text())
        raw = torch.tensor(
            [[proposal["raw_fields"][name] for name in RAW_FIELDS]], dtype=torch.float32, device=self.device
        )
        if _hashes(raw) != [proposal["design_hash"]]:
            raise ValueError("fallback proposal design hash differs from its raw fields")
        # The portable fallback corpus contains one independently screened
        # proposal. Trust and all flight gates still run at the requested density.
        sample = sample_trusted(self.builder, lambda _: raw, len(raw), max_attempts=len(raw))
        indices, flags = self.register(sample.raw)
        if not bool(flags.all()):
            failed = [name for name, ok in zip(GATE_NAMES, flags[0].tolist(), strict=True) if not ok]
            raise RuntimeError(f"fallback design failed {failed} at density {self.rho:g}; provide a gated design bank")
        self.set_bank(indices)

    def _build(self, raw):
        try:
            return self.builder.build(raw, with_controller=True, with_step_test=True, rho=self.rho)
        except TypeError as error:
            if "unexpected keyword argument 'rho'" not in str(error):
                raise
            warnings.warn(
                "DeckBuilder lacks rho=. Building at standard sea-level density.", RuntimeWarning, stacklevel=2
            )
            self.effective_rho = RHO0
            return self.builder.build(raw, with_controller=True, with_step_test=True)

    @torch.no_grad()
    def register(self, raw):
        """Return (pool rows, pass flags) in submission order, using -1 for rejects."""
        raw = torch.as_tensor(raw, device=self.device, dtype=torch.float32)
        if raw.ndim != 2 or raw.shape[1] != N_RAW:
            raise ValueError(f"raw designs must have shape (M, {N_RAW})")
        unique, inverse = torch.unique(raw, dim=0, return_inverse=True)
        keys = _hashes(unique)
        new = {key: i for i, key in enumerate(keys) if key not in self._registered}
        if new:
            rows = unique[list(new.values())]
            basic = self.builder.trust_region._design_flags(rows)
            eligible = torch.nonzero(basic["box"] & basic["layout"]).flatten()
            flags = torch.zeros((len(rows), len(GATE_NAMES)), dtype=torch.bool, device=self.device)
            assigned = torch.full((len(rows),), -1, dtype=torch.int64, device=self.device)
            chunks = []
            new_keys = tuple(new)
            passing_keys = []
            for batch in eligible.split(self.cfg.build_batch_size):
                if not len(batch):
                    continue
                ready, _ = self.builder.assess_trust(rows[batch])
                batch = batch[ready]
                if not len(batch):
                    continue
                deck = self._build(rows[batch])
                passing = _gates(deck, self.dt)
                flags[batch] = passing
                keep = torch.nonzero(passing.all(-1)).flatten()
                if len(keep):
                    first = len(self.hashes) + len(passing_keys)
                    chunks.append(self._slot_rows(deck, rows[batch], keep))
                    assigned[batch[keep]] = torch.arange(first, first + len(keep), device=self.device)
                    passing_keys.extend(new_keys[i] for i in batch[keep].tolist())
            self._commit(chunks)
            self.hashes.extend(passing_keys)
            self._registered.update(
                (key, (row, flag)) for key, row, flag in zip(new, assigned.tolist(), flags.tolist(), strict=True)
            )
            self._counts += torch.cat(
                (flags.sum(0), flags.all(-1).sum().view(1), flags.new_full((1,), len(rows), dtype=torch.int64))
            )
        if not keys:
            return inverse, raw.new_empty((0, len(GATE_NAMES)), dtype=torch.bool)
        indices, flags = zip(*(self._registered[key] for key in keys), strict=True)
        return (
            torch.tensor(indices, device=self.device)[inverse],
            torch.tensor(flags, dtype=torch.bool, device=self.device)[inverse],
        )

    def _slot_rows(self, deck, raw, keep):
        if self._template is None:
            # The slots use the original Deck class, grids and evaluate methods.
            self._template = copy(deck)
            self._template.__dict__ = {
                key: value for key, value in deck.__dict__.items() if key.endswith("_interp") or key == "_channels"
            }
        raw = raw[keep]
        rate = deck.actuators["rate_rad_s"][keep]
        lag = deck.actuators["lag_s"][keep]
        data = {name: getattr(deck, name)[keep] for name in DECK_FIELDS}
        data.update(
            raw=raw,
            design=_design_features(raw),
            layout=layout_ids(raw),
            trim_speed=deck.trim.speed[keep],
            trim_state=deck.trim.state[keep],
            trim_controls=deck.trim.controls[keep],
            gain=deck.K[keep],
            best_climb_rate=deck.descriptors["best_climb_rate"][keep],
            capacity_ah=deck.power["limits"]["capacity_ah"][keep],
            motor_tau=_motor_tau(deck, deck._raw, self.builder.catalogue)[keep],
            contacts=contact_points(raw, deck.cg[keep]),
            servo_delta=torch.where(torch.isfinite(rate), rate, torch.inf) * self.dt,
            servo_fraction=torch.where(lag > 0, -torch.expm1(-self.dt / lag), 1.0),
            CLad=deck.alpha_dot["CLad"][keep],
            Cmad=deck.alpha_dot["Cmad"][keep],
        )
        return data

    def _commit(self, chunks):
        if chunks:
            for name in tuple(chunks[0]):
                parts = [chunk.pop(name) for chunk in chunks]
                if name in self.rows:
                    parts.insert(0, self.rows[name])
                self.rows[name] = torch.cat(parts) if len(parts) > 1 else parts[0]

    def draw(self, uniform):
        return self.bank[(uniform * len(self.bank)).long()]

    def set_bank(self, indices):
        """Set the assignment pool for subsequent resets."""
        indices = torch.as_tensor(indices, dtype=torch.int64, device=self.device)
        if indices.ndim != 1 or not len(indices) or not ((indices >= 0) & (indices < len(self.hashes))).all():
            raise ValueError("bank must contain valid pool row indices")
        self.bank = indices.clone()
        self.bank_hash = sha256("".join(self.hashes[i] for i in self.bank.tolist()).encode()).hexdigest()

    @property
    def gate_totals(self):
        return self._counts.clone()

    @torch.no_grad()
    def with_truth_tables(self, raw, aero, *, source_sha256):
        """Build a separate replay pool for one previously gated design."""
        row, flags = self.register(torch.as_tensor(raw, device=self.device).reshape(1, -1))
        if not bool(flags.all()):
            raise DesignRejected({"mask": row < 0, "flags": flags})
        raw = self.rows["raw"].index_select(0, row)
        deck = self.builder.build_from_tables(raw, aero, with_controller=True, with_step_test=True, rho=self.rho)
        # Eligible raw designs keep their calibrated surrogate trust decision.
        deck.trusted = torch.ones_like(deck.valid)
        gates = _gates(deck, self.dt)
        if not bool(gates.all()):
            raise DesignRejected({"mask": ~gates.all(-1), "flags": gates})
        variant = DeckPool(self.builder, dt=self.dt, rho=self.rho, cfg=self.cfg)
        variant.trust_hash = self.trust_hash
        variant.truth_hash = source_sha256
        key = self.hashes[row.item()]
        variant.hashes.append(key)
        variant._registered[key] = (0, gates[0].tolist())
        variant._commit([variant._slot_rows(deck, raw, torch.zeros_like(row))])
        variant._counts.fill_(1)
        variant.set_bank([0])
        return variant


class DeckSlots:
    """Device-local batched Deck with row buffers allocated once."""

    def __init__(self, pool: DeckPool, n: int):
        self.pool = pool
        self.row = pool.bank[:1].expand(n).clone()
        self.deck = copy(pool._template)
        self.deck._indices = torch.arange(n, device=pool.device)
        for name, table in pool.rows.items():
            dest = table.index_select(0, self.row)
            setattr(self.deck if name in DECK_FIELDS else self, name, dest)
        self.deck.alpha_dot = {"CLad": self.CLad, "Cmad": self.Cmad}

    def assign(self, rows, mask, selected=None):
        """Masked gather with fixed shapes in step, compact indices at explicit reset."""
        if len(self.pool.hashes) == 1:
            return  # Every row already contains the sole design.
        for name, table in self.pool.rows.items():
            dest = getattr(self.deck if name in DECK_FIELDS else self, name)
            gathered = table.index_select(0, rows)
            if selected is None:
                shape = (len(mask),) + (1,) * (dest.ndim - 1)
                torch.where(mask.view(shape), gathered, dest, out=dest)
            else:
                dest.index_copy_(0, selected, gathered)
        if selected is None:
            torch.where(mask, rows, self.row, out=self.row)
        else:
            self.row.index_copy_(0, selected, rows)
