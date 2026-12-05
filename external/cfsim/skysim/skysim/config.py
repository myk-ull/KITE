"""Environment conditions: one set of weather/atmosphere parameters per parallel env.

A `Conditions` object holds one (N,) float array per field, so env i is described by
`field[i]` of every array. Conditions are sampled once per episode (at reset) and stay
constant during it; the time-varying weather (gusts, turbulence, drifting thermals) lives in
`skysim.weather`.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np


@dataclass(frozen=True)
class ConditionSpec:
    """Metadata for one condition field: random range, UI default, unit, meaning."""
    name: str
    lo: float
    hi: float
    default: float
    unit: str
    description: str
    integer: bool = False


# Order matters: it fixes the RNG draw order in `sample_conditions` (determinism).
CONDITION_SPECS: tuple[ConditionSpec, ...] = (
    ConditionSpec("field_elevation_m", 0.0, 2500.0, 0.0, "m",
                  "Ground elevation above mean sea level (hot & high airfields have thin air)"),
    ConditionSpec("surface_temp_c", -20.0, 42.0, 15.0, "°C", "Air temperature at the ground"),
    ConditionSpec("qnh_pa", 98500.0, 104000.0, 101325.0, "Pa",
                  "Sea-level-reduced pressure (what an altimeter is set to)"),
    ConditionSpec("lapse_rate_k_per_m", 0.0045, 0.0098, 0.0065, "K/m",
                  "Temperature drop with height (0.0065 = ISA, 0.0098 = dry adiabatic / well mixed)"),
    ConditionSpec("surface_rh", 0.05, 1.0, 0.5, "-", "Relative humidity at the ground (1.0 = fog)"),
    ConditionSpec("wind_speed_mps", 0.0, 14.0, 4.0, "m/s", "Mean wind speed at 10 m above ground"),
    ConditionSpec("wind_from_deg", 0.0, 360.0, 270.0, "deg",
                  "Direction the wind blows FROM, clockwise from north (270 = westerly)"),
    ConditionSpec("shear_exponent", 0.10, 0.30, 0.14, "-",
                  "Hellmann power-law exponent: 0.1 open water/flat, 0.3 rough terrain/towns"),
    ConditionSpec("veer_deg_per_100m", 0.0, 10.0, 3.0, "deg/100m",
                  "Clockwise turning of the wind direction with height (Ekman spiral)"),
    ConditionSpec("turbulence_scale", 0.3, 2.5, 1.0, "-",
                  "Multiplier on Dryden turbulence intensities (mechanical + convective)"),
    ConditionSpec("gust_rate_per_min", 0.0, 4.0, 1.0, "1/min", "Average number of discrete gusts per minute"),
    ConditionSpec("gust_max_mps", 0.0, 8.0, 3.0, "m/s", "Maximum discrete gust amplitude"),
    ConditionSpec("thermal_strength_mps", 0.0, 4.0, 1.5, "m/s",
                  "Peak thermal updraft speed (strong sun = strong thermals)"),
    ConditionSpec("n_thermals", 0.0, 6.0, 2.0, "-", "Number of thermals in the arena", integer=True),
)

SPEC_BY_NAME: dict[str, ConditionSpec] = {s.name: s for s in CONDITION_SPECS}

# Plain-dict ranges for the UI / JSON API.
CONDITION_RANGES: dict[str, dict] = {
    s.name: {"min": s.lo, "max": s.hi, "default": s.default, "unit": s.unit,
             "description": s.description, "integer": s.integer}
    for s in CONDITION_SPECS
}

MAX_THERMALS = 6


@dataclass(eq=False)
class Conditions:
    """Per-env environment conditions; every field is a float64 array of shape (N,)."""
    field_elevation_m: np.ndarray
    surface_temp_c: np.ndarray
    qnh_pa: np.ndarray
    lapse_rate_k_per_m: np.ndarray
    surface_rh: np.ndarray
    wind_speed_mps: np.ndarray
    wind_from_deg: np.ndarray
    shear_exponent: np.ndarray
    veer_deg_per_100m: np.ndarray
    turbulence_scale: np.ndarray
    gust_rate_per_min: np.ndarray
    gust_max_mps: np.ndarray
    thermal_strength_mps: np.ndarray
    n_thermals: np.ndarray  # float array holding integers 0..6

    @property
    def n(self) -> int:
        return int(self.field_elevation_m.shape[0])

    @staticmethod
    def field_names() -> list[str]:
        return [f.name for f in fields(Conditions)]

    def subset(self, mask) -> "Conditions":
        """New Conditions containing only the envs selected by `mask` (bool (N,) or index array)."""
        return Conditions(**{k: getattr(self, k)[mask].copy() for k in self.field_names()})

    def assign(self, mask, other: "Conditions") -> None:
        """In-place: overwrite the envs selected by `mask` with values from `other`.

        `other` may either have exactly as many envs as `mask` selects (e.g. a freshly sampled
        `sample_conditions(rng, mask.sum())`), or the same N as self (then other[mask] is used).
        """
        sel = np.zeros(self.n, dtype=bool)
        sel[mask] = True
        k_sel = int(sel.sum())
        for k in self.field_names():
            dst, src = getattr(self, k), getattr(other, k)
            if src.shape[0] == k_sel:
                dst[sel] = src
            elif src.shape[0] == self.n:
                dst[sel] = src[sel]
            else:
                raise ValueError(f"assign: other has {src.shape[0]} envs, expected {k_sel} or {self.n}")

    def copy(self) -> "Conditions":
        return Conditions(**{k: getattr(self, k).copy() for k in self.field_names()})

    def to_dict(self, i: int) -> dict:
        """Plain Python floats (ints for integer fields) for env i — JSON friendly."""
        out = {}
        for k in self.field_names():
            v = float(getattr(self, k)[i])
            out[k] = int(round(v)) if SPEC_BY_NAME[k].integer else v
        return out


def sample_conditions(rng: np.random.Generator, n: int, overrides: dict | None = None) -> Conditions:
    """Draw N random environments uniformly from the ranges in CONDITION_SPECS.

    `overrides` maps field name -> scalar (or (n,) array) applied to all envs. All fields are drawn
    first and overrides applied afterwards, so overriding one field does not change the random values
    of the others for the same seed (handy for A/B comparisons).
    """
    data = {}
    for s in CONDITION_SPECS:
        if s.integer:
            data[s.name] = rng.integers(int(s.lo), int(s.hi) + 1, size=n).astype(np.float64)
        else:
            data[s.name] = rng.uniform(s.lo, s.hi, size=n)
    for k, v in (overrides or {}).items():
        if k not in SPEC_BY_NAME:
            raise KeyError(f"unknown condition '{k}'; valid: {list(SPEC_BY_NAME)}")
        data[k] = np.broadcast_to(np.asarray(v, dtype=np.float64), (n,)).copy()
    data["n_thermals"] = np.clip(np.round(data["n_thermals"]), 0, MAX_THERMALS)
    data["surface_rh"] = np.clip(data["surface_rh"], 0.0, 1.0)
    return Conditions(**data)


def default_conditions(n: int, overrides: dict | None = None) -> Conditions:
    """Deterministic conditions at the UI default values (+ overrides), no randomness."""
    vals = {s.name: s.default for s in CONDITION_SPECS}
    vals.update(overrides or {})
    unknown = set(vals) - set(SPEC_BY_NAME)
    if unknown:
        raise KeyError(f"unknown condition(s) {sorted(unknown)}")
    data = {k: np.broadcast_to(np.asarray(v, dtype=np.float64), (n,)).copy() for k, v in vals.items()}
    data["n_thermals"] = np.clip(np.round(data["n_thermals"]), 0, MAX_THERMALS)
    return Conditions(**data)
