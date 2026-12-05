"""Gated deck registration and device-resident per-environment flight slots."""

import json
import math
import struct
import subprocess
import sys
import warnings
from copy import copy
from hashlib import blake2b, file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from aerodeck import schema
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
SEA_LEVEL_BANK = DEFAULT_BANK.with_name("bank_v0_sealevel_truth.pt")
SITE_RHO = 1.1705  # Plan-aerodeck §8.5: ISA at Blue Mountains datum, rounded to 4 decimals.
PROPOSAL = Path(__file__).with_name("proposal_v0.json")
DEFAULT_POOL_CONFIG = PoolConfig()
RK4_LIMIT = 2.785  # Spec §5, classical RK4 negative real-axis stability boundary.
GATE_NAMES = ("trusted", "tier1", "step_test_ok", "lqr_ok", "valid", "battery_fits", "balance_ok", "rk4_ok")
TRUTH_TABLE_FIELDS = ("static", "rates", "controls", "mask", "refs")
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


def _bank_density(rho):
    rho = float(rho)
    return SITE_RHO if round(rho, 4) == SITE_RHO else rho  # §8.5 bank artifact precision.


def _confirmed_rows(artifact, rho):
    """Return a raw-row mask, or None for a surrogate bank."""
    if "accept_mask" in artifact:
        densities = [_bank_density(density) for density in artifact["densities"]]
        if rho not in densities:
            raise ValueError(f"truth confirmation has no results at density {rho:g} kg/m³")
        if len(densities) > 1 and "density_pass" in artifact:
            return artifact["density_pass"][:, densities.index(rho)] & artifact["trusted"]
        return artifact["accept_mask"]
    if "truth_gate_flags" in artifact:
        if _bank_density(artifact["rho"]) != rho:
            raise ValueError(f"truth bank was confirmed at {artifact['rho']:g}, expected {rho:g} kg/m³")
        return torch.stack([artifact["truth_gate_flags"][name] for name in GATE_NAMES[1:]]).all(0)
    return None


def _restore_truth_tables(raw, batch_size):
    # Offline subprocess shares confirm.py's versioned, locked design-hash cache.
    # Keep the truth generator and its dependencies out of the simulator process.
    with TemporaryDirectory(prefix="airleague-truth-") as directory:
        pending = Path(directory) / "raw.pt"
        restored = pending.with_name("tables.pt")
        torch.save({"raw": raw, "raw_fields": list(RAW_FIELDS)}, pending)
        subprocess.run(
            [sys.executable, "-m", "aerodeck.validate.confirm", "--restore-tables", "--bank", str(pending),
             "--out", str(restored), "--batch-size", str(batch_size)],
            cwd=ROOT,
            check=True,
        )
        return torch.load(restored, map_location="cpu", weights_only=True)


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
        self.rho = self.effective_rho = _bank_density(rho)
        self.bank = torch.empty(0, device=self.device, dtype=torch.int64)
        self.rows = {}
        self.hashes: list[str] = []
        self.deck_source: list[str] = []
        self._registered: dict[str, tuple[int, list[bool]]] = {}
        self._template = None
        self.checkpoint_hash = builder.trust_region.checkpoint_sha256
        self.trust_hash = self.bank_trust_hash = self.bank_hash = self.truth_hash = None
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
        limit=None,
    ):
        """Load a map-specific bank, optionally limiting the rows examined at startup."""
        if limit is not None and limit < 1:
            raise ValueError("bank row limit must be positive")
        pool = cls(DeckBuilder(checkpoint, device=device, trust_region=trust_region), dt=dt, rho=rho, cfg=cfg)
        pool.trust_hash = sha256(Path(trust_region).read_bytes()).hexdigest()
        if pool.checkpoint_hash is None:
            from aerodeck.runtime.trust import checkpoint_digest

            pool.checkpoint_hash = checkpoint_digest(checkpoint)
        if bank == DEFAULT_BANK:
            truth_bank = {SITE_RHO: DEFAULT_BANK, RHO0: SEA_LEVEL_BANK}.get(pool.rho)
            candidates = [] if truth_bank is None else [truth_bank]
            if candidates and cfg.allow_surrogate_decks:
                candidates.append(truth_bank.with_name(truth_bank.name.replace("_truth.pt", ".pt")))
        else:
            candidates = [] if bank is None else [Path(bank)]
        for path in candidates:
            if path.is_file() and pool._load_bank(path, limit):
                break
        if not len(pool.bank) and initial_designs is not None:
            rows, flags = pool.register(initial_designs)
            if not bool(flags.all()):
                raise DesignRejected({"mask": rows < 0, "flags": flags})
            pool.set_bank(rows)
        if not len(pool.bank):
            if not cfg.allow_surrogate_decks:
                raise RuntimeError(
                    f"No usable truth-confirmed bank rows at {pool.rho:g} kg/m³. "
                    "Provide a matching truth bank or enable PoolConfig(allow_surrogate_decks=True) for experiments."
                )
            pool._sample_bank()
        return pool

    def _load_bank(self, path, limit):
        from aerodeck.grammar import geometric_validity

        # Hash the same file snapshot we loaded if a publisher replaces the bank concurrently.
        with path.open("rb") as stream:
            artifact = torch.load(stream, map_location="cpu", weights_only=True)
            stream.seek(0)
            digest = file_digest(stream, "sha256").hexdigest()
        if "raw_fields" in artifact and tuple(artifact["raw_fields"]) != tuple(RAW_FIELDS):
            raise ValueError(f"{path}: the design bank uses a different raw field order")
        raw = artifact["raw"]
        if raw.ndim != 2 or raw.shape[1] != N_RAW or raw.dtype != torch.float32:
            raise ValueError(f"{path}: expected float32 raw rows with shape (M, {N_RAW})")
        if "design_hash" in artifact and list(artifact["design_hash"]) != _hashes(raw):
            raise ValueError(f"{path}: design hashes differ from raw rows")
        if artifact.get("checkpoint_sha256") not in (None, self.checkpoint_hash):
            raise ValueError(f"{path}: the bank was built with a different checkpoint")
        bank_trust_hash = artifact.get("trust_region_sha256")
        if bank_trust_hash is not None and bank_trust_hash != self.trust_hash:
            warnings.warn(
                f"{path}: bank trust digest {bank_trust_hash} differs from current {self.trust_hash}. "
                "Rechecking current trust thresholds and layout allow-list.", RuntimeWarning, stacklevel=3
            )
        confirmed = _confirmed_rows(artifact, self.rho)
        if confirmed is None:
            if not self.cfg.allow_surrogate_decks:
                return False
            if _bank_density(artifact.get("rho", self.rho)) != self.rho:
                raise ValueError(f"{path}: surrogate bank does not match density {self.rho:g} kg/m³")
            confirmed = torch.ones(len(raw), dtype=torch.bool)
            source = "surrogate"
        else:
            if confirmed.shape != (len(raw),) or confirmed.dtype != torch.bool:
                raise ValueError(f"{path}: confirmation flags must be Boolean and aligned to raw rows")
            if artifact.get("schema_version", schema.SCHEMA_VERSION) != schema.SCHEMA_VERSION:
                raise ValueError(f"{path}: incompatible aerodynamic table schema")
            generator = artifact.get("generator_version", artifact.get("truth", {}).get("generator_version"))
            if generator not in (None, schema.GENERATOR_VERSION):
                raise ValueError(f"{path}: incompatible aerodynamic table generator version")
            source = "truth"

        basic = self.builder.trust_region._design_flags(raw)
        selected = (confirmed & basic["box"] & basic["layout"]).nonzero().flatten()
        geometry, _ = geometric_validity(raw[selected].numpy())
        selected = selected[torch.from_numpy(geometry)][:limit]
        if not len(selected):
            return False
        if source == "truth":
            rows, flags = self._load_truth_rows(artifact, raw, selected)
        else:
            rows, flags = self.register(raw[selected])
        if not bool((rows >= 0).all()):
            counts = dict(zip(GATE_NAMES, (~flags).sum(0).tolist(), strict=True))
            warnings.warn(f"{path}: rows failed re-gating at {self.rho:g} kg/m³ ({counts})",
                          RuntimeWarning, stacklevel=3)
        passing = rows[rows >= 0].unique(sorted=True)
        if not len(passing):
            return False
        self.bank = passing
        self.bank_hash = digest
        self.bank_trust_hash = bank_trust_hash
        if source == "truth":
            self.truth_hash = digest
        return True

    def _load_truth_rows(self, artifact, raw, selected):
        tables = artifact.get("truth_tables")
        table_indices = torch.full((len(raw),), -1, dtype=torch.long)
        if tables is not None:
            count = len(tables["static"])
            truth_rows = artifact.get("truth_rows", torch.arange(len(raw)))
            truth_rows = torch.as_tensor(truth_rows)
            if (truth_rows.dtype != torch.long or truth_rows.shape != (count,)
                    or torch.unique(truth_rows).numel() != count
                    or ((truth_rows < 0) | (truth_rows >= len(raw))).any()
                    or any(len(tables[key]) != count for key in TRUTH_TABLE_FIELDS)):
                raise ValueError("truth tables and their raw-row indices are misaligned")
            table_indices[truth_rows] = torch.arange(count)
        present = table_indices[selected] >= 0
        results = []
        if present.any():
            stored = selected[present]
            results.append(self._register(raw[stored], tables, table_indices[stored]))
        if not present.all():
            missing = selected[~present]
            restored = _restore_truth_tables(raw[missing], self.cfg.build_batch_size)
            restored_rows = missing[restored["truth_rows"]]
            if len(restored_rows) != len(missing):
                warnings.warn(f"Could not restore finite truth tables for {len(missing) - len(restored_rows)} rows",
                              RuntimeWarning, stacklevel=3)
            results.append(self._register(raw[restored_rows], restored["truth_tables"]))
        rows, flags = zip(*results, strict=True)
        return torch.cat(rows), torch.cat(flags)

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

    def register(self, raw):
        """Resolve known designs, optionally building surrogate decks for new rows."""
        return self._register(raw)

    @torch.no_grad()
    def _register(self, raw, truth_tables=None, table_rows=None):
        """Return (pool rows, pass flags) in submission order, using -1 for rejects."""
        raw = torch.as_tensor(raw, device=self.device, dtype=torch.float32)
        if raw.ndim != 2 or raw.shape[1] != N_RAW:
            raise ValueError(f"raw designs must have shape (M, {N_RAW})")
        unique, inverse = torch.unique(raw, dim=0, return_inverse=True)
        keys = _hashes(unique)
        new = {key: i for i, key in enumerate(keys) if key not in self._registered}
        if new:
            new_indices = list(new.values())
            rows = unique[new_indices]
            source = "truth" if truth_tables is not None else "surrogate"
            eligible = torch.empty(0, dtype=torch.long, device=self.device)
            if truth_tables is not None or self.cfg.allow_surrogate_decks:
                basic = self.builder.trust_region._design_flags(rows)
                eligible = torch.nonzero(basic["box"] & basic["layout"]).flatten()
            if truth_tables is not None:
                input_indices = torch.arange(len(raw), device=self.device)
                first = torch.full((len(unique),), len(raw), dtype=torch.long, device=self.device)
                first.scatter_reduce_(0, inverse, input_indices, reduce="amin")
                first = first[new_indices].cpu()
                table_rows = first if table_rows is None else table_rows[first]
            flags = torch.zeros((len(rows), len(GATE_NAMES)), dtype=torch.bool, device=self.device)
            assigned = torch.full((len(rows),), -1, dtype=torch.int64, device=self.device)
            chunks = []
            new_keys = tuple(new)
            passing_keys = []
            options = {"with_controller": True, "with_step_test": True, "rho": self.rho}
            for batch in eligible.split(self.cfg.build_batch_size):
                if not len(batch):
                    continue
                ready, _ = self.builder.assess_trust(rows[batch])
                batch = batch[ready]
                if not len(batch):
                    continue
                if truth_tables is None:
                    deck = self.builder.build(rows[batch], **options)
                else:
                    take = table_rows[batch.cpu()]
                    aero = {key: truth_tables[key][take] for key in TRUTH_TABLE_FIELDS}
                    deck = self.builder.build_from_tables(rows[batch], aero, **options)
                    # The current surrogate trust decision was checked above.
                    deck.trusted = torch.ones_like(deck.valid)
                passing = _gates(deck, self.dt)
                flags[batch] = passing
                keep = torch.nonzero(passing.all(-1)).flatten()
                if len(keep):
                    first = len(self.hashes) + len(passing_keys)
                    chunks.append(self._slot_rows(deck, rows[batch], keep))
                    assigned[batch[keep]] = torch.arange(first, first + len(keep), device=self.device)
                    passing_keys.extend(new_keys[i] for i in batch[keep].tolist())
            if source == "surrogate" and passing_keys and "surrogate" not in self.deck_source:
                warnings.warn(f"Using surrogate fixed-wing decks at {self.rho:g} kg/m³ under the experiment opt-in",
                              RuntimeWarning, stacklevel=3)
            self._commit(chunks)
            self.hashes.extend(passing_keys)
            self.deck_source.extend([source] * len(passing_keys))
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

    @property
    def deck_source_counts(self):
        """Counts over all registered pool rows, including explicitly submitted designs."""
        return {source: self.deck_source.count(source) for source in ("truth", "surrogate")}

    @torch.no_grad()
    def with_truth_tables(self, raw, aero, *, source_sha256):
        """Build a separate replay pool for one design with externally supplied tables."""
        tables = {key: torch.as_tensor(aero[key]) for key in TRUTH_TABLE_FIELDS}
        if tables["static"].ndim == len(schema.STATIC_SHAPE):
            tables = {key: table.unsqueeze(0) for key, table in tables.items()}
        variant = DeckPool(self.builder, dt=self.dt, rho=self.rho, cfg=self.cfg)
        variant.checkpoint_hash = self.checkpoint_hash
        variant.trust_hash = self.trust_hash
        variant.bank_trust_hash = self.bank_trust_hash
        variant.truth_hash = source_sha256
        rows, flags = variant._register(torch.as_tensor(raw).reshape(1, -1), tables)
        if not bool(flags.all()):
            raise DesignRejected({"mask": rows < 0, "flags": flags})
        variant.set_bank(rows)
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
