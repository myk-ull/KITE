"""Per-drone settings for real Crazyflies (``deploy/drones.json``, keyed by radio address).

Today one setting: ``thrust_base``, the hover thrust the EXPERT assumes, measured with ``calib.run C4`` +
``calib.fit --check-expert`` (docs/deploy.md "Calibration", day-1 order). It is applied to the expert that flies
(``--policy expert``, mission control's expert modes, the calibration expert) and to the expert fallback -- never
to an MLP's shadow expert: the MLPs observe that shadow's integrators and were trained with thrust_base 41000.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REGISTRY = Path(__file__).with_name("drones.json")
DEFAULT_THRUST_BASE = 41000.0


def address(uri: str) -> str | None:
    """radio://0/80/2M/E7E7E7E701 -> 'E7E7E7E701' (None for sim:// or a URI without an address)."""
    if not isinstance(uri, str) or not uri.startswith("radio://"):
        return None
    tail = uri.split("?")[0].rstrip("/").rsplit("/", 1)[-1].upper()
    return tail if len(tail) == 10 and all(c in "0123456789ABCDEF" for c in tail) else None


def load(path: Path | str | None = None) -> dict:
    p = Path(path) if path else REGISTRY
    if not p.exists():
        return {}
    return {k.upper(): v for k, v in json.loads(p.read_text()).items() if not k.startswith("_")}


def drone_config(uris, path=None) -> list[dict]:
    """One dict per link: {uri, address, name, thrust_base, source} (defaults for unknown or simulated drones)."""
    reg = load(path)
    out = []
    for u in uris:
        a = address(u)
        e = reg.get(a, {}) if a else {}
        out.append({"uri": u, "address": a, "name": e.get("name"),
                    "thrust_base": float(e.get("thrust_base", DEFAULT_THRUST_BASE)),
                    "source": e.get("source", "default" if a else "simulated drone: default")})
    return out


def _unwrap(policy):
    seen = set()
    while id(policy) not in seen and "inner" in getattr(policy, "__dict__", {}):
        seen.add(id(policy))
        policy = policy.__dict__["inner"]
    return policy


def flying_experts(policy, fallback=None) -> list:
    """The PositionExpert/TrackingExpert instances that command the motors: the policy itself (through wrappers such
    as ui.live.LivePolicy), a calibration policy's ``flying_expert``, and the fallback. MLP shadows are excluded."""
    from runtime.expert import PositionExpert
    out = []
    p = _unwrap(policy)
    if isinstance(p, PositionExpert):
        out.append(p)
    fe = getattr(p, "__dict__", {}).get("flying_expert")
    if isinstance(fe, PositionExpert):
        out.append(fe)
    if isinstance(fallback, PositionExpert):
        out.append(fallback)
    uniq = []
    for e in out:
        if all(e is not u for u in uniq):
            uniq.append(e)
    return uniq


def apply_thrust_base(experts, cfg: list[dict]) -> list[float]:
    """Set each expert's thrust_base from ``cfg`` (one value per drone; a scalar when all drones agree)."""
    tb = np.array([c["thrust_base"] for c in cfg], float)
    val = float(tb[0]) if np.all(tb == tb[0]) else tb
    for e in experts:
        e.g["thrust_base"] = val
        gains = getattr(e, "metadata", {}).get("gains")
        if isinstance(gains, dict):
            gains["thrust_base"] = tb.tolist() if isinstance(val, np.ndarray) else val
    return tb.tolist()


__all__ = ["REGISTRY", "DEFAULT_THRUST_BASE", "address", "load", "drone_config", "flying_experts",
           "apply_thrust_base"]
