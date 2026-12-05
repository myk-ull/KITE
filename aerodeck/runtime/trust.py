"""Section 8.4 trust checks and batched rejection sampling for RL resets."""

from dataclasses import dataclass, field
from functools import lru_cache
from hashlib import file_digest
import json
from math import isfinite
from pathlib import Path
import warnings

import torch

from aerodeck import schema
from aerodeck.grammar.design import DESIGN_SPEC, FIELD_INDEX
from aerodeck.surrogate.loss import DELTA_DX, at_alpha_zero
from aerodeck.surrogate.model import DELTA_ZERO

# Appendix A.3 functions. Ruddervators act on both yaw and roll. The
# inboard flap is a lift channel in A.3 and is scored separately.
MOMENT_POWERS = (
    ("main_outboard_sym", "Cm"),
    ("main_outboard_antisym", "Cl"),
    ("second_sym", "Cm"),
    ("second_antisym", "Cl"),
    ("second_antisym", "Cn"),
    ("vertical", "Cn"),
)
AUTHORITY_POWERS = tuple(pair for pair in MOMENT_POWERS if pair[1] in ("Cm", "Cn"))
LAYOUT_FAMILIES = ("conventional", "twin-fin", "tandem", "v-tail", "canard", "tailless")
GRAMMAR_BOX = tuple(tuple(v.bounds) for v in DESIGN_SPEC)
DISCRETE_FIELDS = tuple(i for i, variable in enumerate(DESIGN_SPEC) if variable.kind != "continuous")
FORMAT_VERSION = 1  # Project choice: reject incompatible threshold artifacts.


def power_name(pair):
    return "/".join(pair)


def layout_ids(raw):
    """Vectorized form of grammar.geometry.layout_family in the same precedence."""
    # 30 degrees and area ratio 0.55 are the project choices in that classifier.
    area = raw[:, FIELD_INDEX["second_area_ratio"]]
    code = (raw[:, FIELD_INDEX["fin_count"]] == 2).long()
    code = torch.where(area >= 0.55, LAYOUT_FAMILIES.index("tandem"), code)
    code = torch.where(raw[:, FIELD_INDEX["second_dihedral"]].abs() >= 30, LAYOUT_FAMILIES.index("v-tail"), code)
    code = torch.where(raw[:, FIELD_INDEX["second_x"]] < raw[:, FIELD_INDEX["wing_x"]],
                       LAYOUT_FAMILIES.index("canard"), code)
    return torch.where(area == 0, LAYOUT_FAMILIES.index("tailless"), code)


def control_powers(controls, pairs):
    """Signed local A.2 coefficients per normalized deflection at all grid speeds."""
    channels = [schema.CHANNELS.index(channel) for channel, _ in pairs]
    coefficients = [schema.COEFFS.index(coef) for _, coef in pairs]
    minus, plus = at_alpha_zero(
        controls[:, channels, coefficients, DELTA_ZERO - 1:DELTA_ZERO + 2:2]
    ).unbind(2)
    return (plus - minus) / (2 * DELTA_DX)


def authority_inputs(controls, mask):
    """Return presence and the weakest absolute power over the three A.2 speeds."""
    channels = [schema.CHANNELS.index(channel) for channel, _ in AUTHORITY_POWERS]
    return mask[:, channels].bool(), control_powers(controls, AUTHORITY_POWERS).abs().amin(-1)


def checkpoint_digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class TrustRegion:
    """Raw-field bounds and predicted-table thresholds for one deployed ensemble."""

    bounds: tuple
    allowed_layouts: tuple
    authority_floors: tuple
    max_spread: float
    checkpoint_sha256: str | None = None
    calibration: dict = field(default_factory=dict, compare=False, hash=False)

    def __post_init__(self):
        object.__setattr__(self, "bounds", tuple(tuple(bound) for bound in self.bounds))
        object.__setattr__(self, "allowed_layouts", tuple(self.allowed_layouts))
        object.__setattr__(self, "authority_floors", tuple(self.authority_floors))
        if len(self.bounds) != len(GRAMMAR_BOX):
            raise ValueError("trust box needs a bound pair for every raw design field")
        for name, (lo, hi), (gram_lo, gram_hi) in zip(schema.RAW_FIELDS, self.bounds, GRAMMAR_BOX):
            if not (isfinite(lo) and isfinite(hi) and gram_lo <= lo <= hi <= gram_hi):
                raise ValueError(f"trust bounds for {name} must be within the design grammar")
        if (not self.allowed_layouts or len(set(self.allowed_layouts)) != len(self.allowed_layouts)
                or not set(self.allowed_layouts) <= set(LAYOUT_FAMILIES)):
            raise ValueError("allowed layouts must be distinct known layout families")
        if len(self.authority_floors) != len(AUTHORITY_POWERS) or any(
            not isfinite(value) or value < 0 for value in (*self.authority_floors, self.max_spread)
        ):
            raise ValueError("spread and all pitch/yaw floors must be finite and nonnegative")
        digest = self.checkpoint_sha256
        if digest is not None and (len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)):
            raise ValueError("checkpoint SHA-256 must be a lowercase hexadecimal digest")

    def to_json(self, path):
        """Write a human-readable threshold artifact with explicit raw field names."""
        payload = dict(format_version=FORMAT_VERSION, schema_version=schema.SCHEMA_VERSION,
                       checkpoint_sha256=self.checkpoint_sha256,
                       bounds=dict(zip(schema.RAW_FIELDS, self.bounds)),
                       allowed_layouts=self.allowed_layouts,
                       authority_floors=dict(zip(map(power_name, AUTHORITY_POWERS), self.authority_floors)),
                       max_spread=self.max_spread, calibration=self.calibration)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def from_json(cls, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if (payload["format_version"] != FORMAT_VERSION
                or payload["schema_version"] != schema.SCHEMA_VERSION):
            raise ValueError("trust region uses a different format or aero-deck schema")
        bounds, floors = payload["bounds"], payload["authority_floors"]
        if set(bounds) != set(schema.RAW_FIELDS) or set(floors) != set(map(power_name, AUTHORITY_POWERS)):
            raise ValueError("trust region has different raw fields or control powers")
        return cls(tuple(bounds[k] for k in schema.RAW_FIELDS), tuple(payload["allowed_layouts"]),
                   tuple(floors[power_name(pair)] for pair in AUTHORITY_POWERS), payload["max_spread"],
                   payload.get("checkpoint_sha256"), payload.get("calibration", {}))

    @lru_cache(maxsize=16)  # Project choice: reuse small constant tensors across builds.
    def _thresholds(self, device, dtype):
        # Constants can be cached when the first call comes from inference_mode.
        with torch.inference_mode(False):
            bounds = torch.tensor(self.bounds, device=device, dtype=dtype)
            layouts = torch.tensor([family in self.allowed_layouts for family in LAYOUT_FAMILIES],
                                   device=device, dtype=torch.bool)
            floors = torch.tensor(self.authority_floors, device=device, dtype=dtype)
        return bounds[:, 0], bounds[:, 1], layouts, floors

    def _design_flags(self, raw):
        # Production RL allow-list: sea-level truth Tier 1 among surrogate passes
        # was 0/50 for canard and 4/50 for V-tail (fixedwing/bank/truth_check.md).
        lo, hi, layouts, _ = self._thresholds(raw.device, raw.dtype)
        categories = raw[:, DISCRETE_FIELDS]
        return {
            "box": ((raw >= lo) & (raw <= hi)).all(-1) & (categories == categories.round()).all(-1),
            "layout": layouts[layout_ids(raw)],
        }

    def evaluate(self, raw, aero):
        """Return the joint decision and individual (N,) Boolean pass flags."""
        _, _, _, floors = self._thresholds(raw.device, raw.dtype)
        present, power = authority_inputs(aero["controls"], aero["mask"])
        spread = aero["spread"]
        flags = self._design_flags(raw) | {
            "control_authority": (~present | ((power > floors) & torch.isfinite(power))).all(-1),
            "in_distribution": ~aero["ood"].bool(),
            "ensemble_spread": torch.isfinite(spread) & (spread >= 0) & (spread <= self.max_spread),
        }
        return torch.stack(tuple(flags.values())).all(0), flags


@dataclass(frozen=True)
class TrustedSample:
    raw: torch.Tensor
    used_fallback: torch.Tensor
    attempts: int
    proposals: int


class TrustSamplingError(RuntimeError):
    """Raised when the proposal budget runs out without an explicit fallback."""


@torch.no_grad()
def sample_trusted(builder, draw, n, *, max_attempts, proposal_batch_size=None, fallback=None):
    """Draw reset rows in batches. A fallback is explicit and marked row by row.

    draw(count) and fallback(count) return raw designs in proposal order. The
    latter should return a known usable reset design for each unfilled slot.
    The caller can use used_fallback to distinguish it from the proposal stream.
    """
    if n < 0 or max_attempts < 1 or (proposal_batch_size is not None and proposal_batch_size < 1):
        raise ValueError("n must be nonnegative and attempt and batch limits must be positive")
    if builder.trust_region is None:
        raise ValueError("trusted sampling requires a configured trust region")
    from aerodeck.grammar.design import N_RAW

    remaining = n
    attempts = proposals = 0
    accepted = []
    while remaining and attempts < max_attempts:
        count = remaining if proposal_batch_size is None else proposal_batch_size
        candidate = builder._raw_batch(draw(count))
        if len(candidate) != count:
            raise ValueError("draw(count) must return count design rows")
        attempts += 1
        proposals += count
        # Fail cheap raw-geometry criteria before spending a forward pass on
        # the ensemble. The public Deck still reports every separate flag.
        geometry = builder.trust_region._design_flags(candidate)
        candidate = candidate[geometry["box"] & geometry["layout"]]
        if len(candidate):
            trusted, _ = builder.assess_trust(candidate)
            rows = candidate[trusted][:remaining]
            accepted.append(rows)
            remaining -= len(rows)
    if remaining:
        message = (f"trust sampling filled {n - remaining}/{n} slots after "
                   f"{attempts} attempts and {proposals} proposals")
        if fallback is None:
            raise TrustSamplingError(message)
        rows = builder._raw_batch(fallback(remaining))
        if len(rows) != remaining:
            raise ValueError("fallback(count) must return count design rows")
        warnings.warn(f"{message}; using an explicit fallback for {remaining} slots", RuntimeWarning, stacklevel=2)
        accepted.append(rows)
    raw = torch.cat(accepted) if accepted else torch.empty((0, N_RAW), device=builder.device, dtype=torch.float32)
    used_fallback = torch.arange(n, device=builder.device) >= n - remaining
    return TrustedSample(raw, used_fallback, attempts, proposals)
