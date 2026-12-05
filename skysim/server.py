#!/usr/bin/env python3
"""SkySim UI server (stdlib only).

    .venv/bin/python server.py [--port 8765] [--host 127.0.0.1] [--mock]

Serves the single-page UI in ./web and a small JSON API:

    GET  /api/scenarios  -> {"scenarios": [{name, description, overrides}], "ranges": {field: {...}},
                              "source": "skysim"|"mock", "sim_error": str|null, "policies": [str]}
    POST /api/simulate   body {scenario, overrides, seed, policy?}     -> trajectory JSON (plan.md schema) + "source"
    POST /api/batch      body {scenario, overrides, n, seed, policy?}  -> outcome stats (see BATCH RESULT) + "source"

    "policy" (optional): "autopilot" (default) or a trained network by NAME (never a path):
    "bc_v1" (behaviour-cloned MLP, models/bc_mlp.pt), "bc_gps" (BC + GPS-height input, models/bc_gps.pt),
    "bc_dagger" (BC+GPS refined with DAgger, models/bc_dagger.pt), "bc_stack" (memory: stacked frames +
    previous command, models/bc_stack.pt), "bc_gru" (memory: GRU, models/bc_gru.pt), or "bc" (= the best of
    those that exist, by closed-loop success; see BEST_ORDER).
    "policies" lists only the networks whose file exists ("bc" is accepted but not listed). The mock ignores
    the policy and always flies its own pursuit pilot.

INTEGRATION CONTRACT -- names this server imports lazily (retried every few seconds until they exist):

    from skysim.env import simulate_episode, batch_evaluate
        simulate_episode(scenario=<str|None>, overrides=<dict|None>, seed=<int>) -> dict
            Called with KEYWORD args. Must return the trajectory dict from plan.md ("Trajectory JSON
            schema"). numpy arrays / numpy scalars / bools are fine -- the server converts them,
            maps NaN/inf -> null and rounds floats to 4 decimals.
            Optional extra keys the UI uses if present:
              "aircraft": {"mass_kg": float, "pitot_heater": bool, ...}   (shown in the HUD)
              "start": [x, y, z]                                        (else frames.pos[0])
              thermals[i]["drift"]: [vx, vy]  m/s                       (UI moves the columns over time)
        batch_evaluate(scenario=<str|None>, overrides=<dict|None>, n=<int>, seed=<int>) -> dict
            BATCH RESULT: {"n": int,
                           "counts": {"reached": int, "crashed": int, "out_of_bounds": int, "timeout": int},
                           "stall_pct": float (0-100, % of episodes with >=1 stall),
                           "mean_time_to_marker_s": float|None}
            Any other top-level numeric keys are shown generically in the UI table.

    from skysim.scenarios import SCENARIOS
        dict name -> {"description": str, "overrides": dict}  (objects with .description/.overrides,
        or a list of dicts with "name", are accepted too)

    from skysim.config import CONDITION_RANGES
        dict field -> {"min", "max", "default", "unit", "description", "integer"}  ((lo, hi) tuples accepted)

    "overrides" sent by the UI contain Conditions field names (see CONDITION_RANGES) plus the aircraft
    keys "mass_kg" (float, kg) and "pitot_heater" (bool). Fields the user left on "random" are omitted,
    so the sim should sample them. "scenario" is a scenario name ("random" = no preset).

If the real sim cannot be imported (or --mock is given), a built-in MOCK produces schema-valid, plausible
data so the UI is fully usable. Errors raised by the real sim are returned as JSON {"error": ...}.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import random
import sys
import threading
import time
import traceback
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

ROOT = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(ROOT, "web")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

MAX_BODY = 1 << 20
FORCE_MOCK = False
# named networks (mirrors skysim.bc_policy.MODELS; kept here so the server needs no torch to list them)
MODEL_FILES = {name: os.path.join(ROOT, "models", f) for name, f in
               (("bc_v1", "bc_mlp.pt"), ("bc_gps", "bc_gps.pt"), ("bc_dagger", "bc_dagger.pt"),
                ("bc_stack", "bc_stack.pt"), ("bc_gru", "bc_gru.pt"))}
BEST_ORDER = ("bc_stack", "bc_dagger", "bc_gru", "bc_gps", "bc_v1")   # = skysim.bc_policy.BEST_ORDER
POLICIES = ("autopilot", "bc") + tuple(MODEL_FILES)   # whitelist of accepted names


def available_policies(real_sim: bool) -> list[str]:
    if not real_sim:
        return ["autopilot"]
    return ["autopilot"] + [k for k, f in MODEL_FILES.items() if os.path.exists(f)]

# ----------------------------------------------------------------------------------------------
# Lazy binding to the real simulator
# ----------------------------------------------------------------------------------------------
_sim_lock = threading.Lock()
_sim: dict | None = None          # {"simulate_episode", "batch_evaluate", "SCENARIOS", "CONDITION_RANGES"}
_sim_error: str | None = None
_sim_last_try = 0.0
RETRY_S = 5.0


def _purge_skysim_modules() -> None:
    for name in list(sys.modules):
        if name == "skysim" or name.startswith("skysim."):
            del sys.modules[name]


def load_sim() -> dict | None:
    """Return the real sim bindings, or None (then the mock is used). Thread-safe, retried."""
    global _sim, _sim_error, _sim_last_try
    if FORCE_MOCK:
        return None
    if _sim is not None:
        return _sim
    with _sim_lock:
        if _sim is not None:
            return _sim
        now = time.monotonic()
        if now - _sim_last_try < RETRY_S:
            return None
        _sim_last_try = now
        try:
            importlib.invalidate_caches()
            env = importlib.import_module("skysim.env")
            scen = importlib.import_module("skysim.scenarios")
            cfg = importlib.import_module("skysim.config")
            ranges = getattr(scen, "CONDITION_RANGES", None) or getattr(cfg, "CONDITION_RANGES")
            _sim = {
                "simulate_episode": getattr(env, "simulate_episode"),
                "batch_evaluate": getattr(env, "batch_evaluate"),
                "SCENARIOS": getattr(scen, "SCENARIOS"),
                "CONDITION_RANGES": ranges,
            }
            _sim_error = None
            log("real simulator loaded (skysim.env / skysim.scenarios / skysim.config)")
        except Exception as exc:  # noqa: BLE001 - anything missing -> mock
            _sim_error = f"{type(exc).__name__}: {exc}"
            _purge_skysim_modules()
        return _sim


def _normalise_scenarios(raw) -> list[dict]:
    out = []
    if isinstance(raw, dict):
        items = list(raw.items())
    else:
        items = [(getattr(s, "name", None) or s.get("name"), s) for s in raw]
    for name, s in items:
        if isinstance(s, dict):
            desc, ov = s.get("description", ""), s.get("overrides", {})
        else:
            desc, ov = getattr(s, "description", ""), getattr(s, "overrides", {})
        out.append({"name": str(name), "description": str(desc or ""), "overrides": dict(ov or {})})
    return out


def _normalise_ranges(raw) -> dict:
    out = {}
    for k, v in dict(raw).items():
        if isinstance(v, dict):
            lo, hi = v.get("min", v.get("lo")), v.get("max", v.get("hi"))
            d = dict(v)
        elif hasattr(v, "lo"):
            lo, hi = v.lo, v.hi
            d = {"default": getattr(v, "default", None), "unit": getattr(v, "unit", ""),
                 "description": getattr(v, "description", ""), "integer": getattr(v, "integer", False)}
        else:
            lo, hi = v[0], v[1]
            d = {}
        d["min"], d["max"] = float(lo), float(hi)
        if d.get("default") is None:
            d["default"] = (d["min"] + d["max"]) / 2
        out[k] = d
    return out


# ----------------------------------------------------------------------------------------------
# JSON helpers
# ----------------------------------------------------------------------------------------------
def to_jsonable(obj):
    """numpy-aware conversion; NaN/inf -> None; floats rounded to 4 decimals."""
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, float):
        return round(obj, 4) if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if hasattr(obj, "tolist"):          # numpy array or numpy scalar
        return to_jsonable(obj.tolist())
    if hasattr(obj, "item"):
        return to_jsonable(obj.item())
    if hasattr(obj, "to_dict"):
        return to_jsonable(obj.to_dict())
    if hasattr(obj, "__dataclass_fields__"):
        import dataclasses
        return to_jsonable(dataclasses.asdict(obj))
    return str(obj)


def log(msg: str) -> None:
    sys.stderr.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


# ----------------------------------------------------------------------------------------------
# MOCK simulator (used until skysim.env exists)
# ----------------------------------------------------------------------------------------------
MOCK_RANGES = {
    "field_elevation_m": {"min": 0.0, "max": 2500.0, "default": 0.0, "unit": "m",
                          "description": "Ground elevation above mean sea level"},
    "surface_temp_c": {"min": -20.0, "max": 42.0, "default": 15.0, "unit": "°C",
                       "description": "Air temperature at the ground"},
    "qnh_pa": {"min": 98500.0, "max": 104000.0, "default": 101325.0, "unit": "Pa",
               "description": "Sea-level-reduced pressure"},
    "lapse_rate_k_per_m": {"min": 0.0045, "max": 0.0098, "default": 0.0065, "unit": "K/m",
                           "description": "Temperature drop with height"},
    "surface_rh": {"min": 0.05, "max": 1.0, "default": 0.5, "unit": "-",
                   "description": "Relative humidity at the ground"},
    "wind_speed_mps": {"min": 0.0, "max": 14.0, "default": 4.0, "unit": "m/s",
                       "description": "Mean wind speed at 10 m AGL"},
    "wind_from_deg": {"min": 0.0, "max": 360.0, "default": 270.0, "unit": "deg",
                      "description": "Direction the wind blows FROM, clockwise from north"},
    "shear_exponent": {"min": 0.10, "max": 0.30, "default": 0.14, "unit": "-",
                       "description": "Hellmann power-law shear exponent"},
    "veer_deg_per_100m": {"min": 0.0, "max": 10.0, "default": 3.0, "unit": "deg/100m",
                          "description": "Clockwise wind veer with height"},
    "turbulence_scale": {"min": 0.3, "max": 2.5, "default": 1.0, "unit": "-",
                         "description": "Multiplier on Dryden turbulence intensities"},
    "gust_rate_per_min": {"min": 0.0, "max": 4.0, "default": 1.0, "unit": "1/min",
                          "description": "Discrete gusts per minute"},
    "gust_max_mps": {"min": 0.0, "max": 8.0, "default": 3.0, "unit": "m/s",
                     "description": "Maximum discrete gust amplitude"},
    "thermal_strength_mps": {"min": 0.0, "max": 4.0, "default": 1.5, "unit": "m/s",
                             "description": "Peak thermal updraft"},
    "n_thermals": {"min": 0.0, "max": 6.0, "default": 2.0, "unit": "-",
                   "description": "Number of thermals in the arena", "integer": True},
    "mass_kg": {"min": 2.6, "max": 3.6, "default": 3.0, "unit": "kg", "description": "Takeoff mass incl. payload"},
    "pitot_heater": {"min": 0, "max": 1, "default": 0.5, "unit": "bool", "type": "bool", "integer": True,
                     "description": "Pitot heater fitted/on"},
}

MOCK_SCENARIOS = [
    {"name": "calm_standard", "description": "ISA sea-level day, light air, no thermals.",
     "overrides": {"field_elevation_m": 0, "surface_temp_c": 15, "qnh_pa": 101325, "lapse_rate_k_per_m": 0.0065,
                   "surface_rh": 0.4, "wind_speed_mps": 1, "turbulence_scale": 0.3, "gust_rate_per_min": 0,
                   "gust_max_mps": 0, "thermal_strength_mps": 0, "n_thermals": 0}},
    {"name": "hot_and_high", "description": "2300 m field at 38 °C: density altitude ~5 km, weak climb.",
     "overrides": {"field_elevation_m": 2300, "surface_temp_c": 38, "qnh_pa": 100500, "surface_rh": 0.15,
                   "lapse_rate_k_per_m": 0.0098, "wind_speed_mps": 4, "thermal_strength_mps": 2.5, "n_thermals": 3}},
    {"name": "cold_dense", "description": "-18 °C, high pressure: dense air, cold battery.",
     "overrides": {"field_elevation_m": 0, "surface_temp_c": -18, "qnh_pa": 103500, "surface_rh": 0.3,
                   "wind_speed_mps": 3, "thermal_strength_mps": 0, "n_thermals": 0}},
    {"name": "strong_crosswind", "description": "12 m/s wind at 10 m, strong shear: big crab angle, drift.",
     "overrides": {"wind_speed_mps": 12, "shear_exponent": 0.22, "turbulence_scale": 1.2,
                   "gust_rate_per_min": 1, "gust_max_mps": 3}},
    {"name": "gusty_turbulent", "description": "Rough air with frequent strong gusts.",
     "overrides": {"wind_speed_mps": 8, "turbulence_scale": 2.2, "gust_rate_per_min": 3.5, "gust_max_mps": 7}},
    {"name": "thermals", "description": "Hot sunny day with six strong thermals and sink between them.",
     "overrides": {"surface_temp_c": 30, "surface_rh": 0.3, "lapse_rate_k_per_m": 0.0095, "wind_speed_mps": 2,
                   "thermal_strength_mps": 3.5, "n_thermals": 6}},
    {"name": "icing_cloud", "description": "Low cloud base near freezing, pitot heater OFF: icing + blocked pitot.",
     "overrides": {"surface_temp_c": 1, "surface_rh": 0.97, "lapse_rate_k_per_m": 0.0065, "wind_speed_mps": 4,
                   "thermal_strength_mps": 0, "n_thermals": 0, "pitot_heater": False}},
    {"name": "storm", "description": "Everything heavy: strong wind, gusts, turbulence, low pressure, humid.",
     "overrides": {"wind_speed_mps": 13, "turbulence_scale": 2.5, "gust_rate_per_min": 4, "gust_max_mps": 8,
                   "surface_rh": 0.9, "surface_temp_c": 12, "qnh_pa": 98800, "thermal_strength_mps": 1,
                   "n_thermals": 2}},
    {"name": "random", "description": "Every condition sampled at random from its full range.", "overrides": {}},
]

G = 9.80665
RD, RV = 287.058, 461.495
ARENA = {"x": [-500, 500], "y": [-500, 500], "z": [0, 400]}


def _esat(tk: float) -> float:
    tc = tk - 273.15
    return 611.21 * math.exp((18.678 - tc / 234.5) * (tc / (257.14 + tc)))


def _dewpoint(e: float) -> float:
    lg = math.log(max(e, 1e-3) / 611.21)
    return 273.15 + 243.04 * lg / (17.625 - lg)  # Magnus inverse


class _MockAir:
    def __init__(self, c: dict):
        self.ts = c["surface_temp_c"] + 273.15
        self.lapse = max(c["lapse_rate_k_per_m"], 1e-4)
        self.ps = c["qnh_pa"] * (1 - 0.0065 * c["field_elevation_m"] / 288.15) ** 5.25588
        es = c["surface_rh"] * _esat(self.ts)
        self.w = 0.622 * es / (self.ps - es)
        self.td_s = _dewpoint(es)
        self.cloud_base = max(0.0, 125.0 * (self.ts - self.td_s))

    def at(self, z: float) -> dict:
        t = self.ts - self.lapse * z
        p = self.ps * (t / self.ts) ** (G / (RD * self.lapse))
        e = self.w * p / (0.622 + self.w)
        es = _esat(t)
        in_cloud = e >= es or z >= self.cloud_base
        e = min(e, es)
        rho = (p - e) / (RD * t) + e / (RV * t)
        da = 288.15 / 0.0065 * (1 - (rho / 1.225) ** (1 / 4.25588))
        return {"t": t, "p": p, "rho": rho, "da": da, "in_cloud": in_cloud}


def _mock_conditions(rng: random.Random, scenario: str | None, overrides: dict) -> tuple[dict, dict]:
    merged = {}
    for s in MOCK_SCENARIOS:
        if s["name"] == scenario:
            merged.update(s["overrides"])
    merged.update(overrides or {})
    cond = {}
    for k, r in MOCK_RANGES.items():
        if k in ("mass_kg", "pitot_heater"):
            continue
        v = merged.get(k)
        if v is None:
            v = rng.uniform(r["min"], r["max"])
        v = float(v)
        if r.get("integer"):
            v = float(int(round(v)))
        cond[k] = v
    ac = {
        "mass_kg": float(merged["mass_kg"]) if merged.get("mass_kg") is not None else rng.uniform(2.6, 3.6),
        "pitot_heater": bool(merged["pitot_heater"]) if merged.get("pitot_heater") is not None else rng.random() < 0.5,
    }
    return cond, ac


def mock_episode(scenario: str | None, overrides: dict | None, seed: int, *, frames: bool = True,
                 dt: float = 0.04) -> dict:
    """Kinematic mock: bank-limited pursuit of the marker with wind, gusts, turbulence, thermals, icing."""
    rng = random.Random(int(seed))
    cond, ac = _mock_conditions(rng, scenario, overrides or {})
    air = _MockAir(cond)

    marker = [rng.uniform(-450, 450), rng.uniform(-450, 450), rng.uniform(30, 200)]
    for _ in range(50):
        start = [rng.uniform(-450, 450), rng.uniform(-450, 450), rng.uniform(60, 150)]
        if math.hypot(start[0] - marker[0], start[1] - marker[1]) >= 400:
            break
    psi = rng.uniform(-math.pi, math.pi)

    therm = []
    for _ in range(int(cond["n_thermals"])):
        if cond["thermal_strength_mps"] <= 0:
            break
        therm.append({"x": rng.uniform(-420, 420), "y": rng.uniform(-420, 420), "radius": rng.uniform(30, 120),
                      "strength": cond["thermal_strength_mps"] * rng.uniform(0.5, 1.0)})

    f = math.radians(cond["wind_from_deg"])
    u10 = cond["wind_speed_mps"]

    def mean_wind(z):
        u = u10 * (max(z, 1.0) / 10.0) ** cond["shear_exponent"]
        fz = f + math.radians(cond["veer_deg_per_100m"]) * z / 100.0
        return [-u * math.sin(fz), -u * math.cos(fz)]

    w100 = mean_wind(100.0)
    for th in therm:
        th["drift"] = [round(w100[0], 3), round(w100[1], 3)]

    sig = 0.12 * u10 * cond["turbulence_scale"] + 0.25 * cond["thermal_strength_mps"] * cond["turbulence_scale"]
    turb = [0.0, 0.0, 0.0]
    tau_turb = 1.5
    gust_rate = cond["gust_rate_per_min"] / 60.0
    gust = None  # (t0, dur, amp, dir3)

    x, y, z = start
    bank, ias_meas, ice, soc = 0.0, 18.0, 0.0, rng.uniform(0.6, 1.0)
    gamma, thr = 0.0, 0.5
    sink_mass = 0.0
    stall_count, was_stalled = 0, False
    frozen = None
    out = {k: [] for k in ("t", "pos", "vel", "bank", "tas", "ias", "ias_measured", "wind", "rho",
                           "density_altitude", "in_cloud", "ice", "stalled", "throttle", "soc", "load_factor",
                           "temp_c", "pitot_blocked")}
    outcome, detail = "timeout", "Did not reach the marker within 90 s"
    t, max_t = 0.0, 90.0
    cold = max(0.65, min(1.0, 1 - 0.012 * (15 - cond["surface_temp_c"])))
    decim = max(1, int(round(0.04 / dt)))
    step = 0
    while True:
        a = air.at(z)
        sqrt_sig = math.sqrt(a["rho"] / 1.225)
        # --- wind at aircraft
        mw = mean_wind(z)
        k = math.exp(-dt / tau_turb)
        for i in range(3):
            s = sig * (0.6 if i == 2 else 1.0) * min(1.0, 0.3 + z / 150)
            turb[i] = k * turb[i] + s * math.sqrt(1 - k * k) * rng.gauss(0, 1)
        if gust is None and rng.random() < gust_rate * dt and cond["gust_max_mps"] > 0:
            ang = rng.uniform(0, 2 * math.pi)
            vz = rng.uniform(-0.4, 0.4)
            gust = (t, rng.uniform(1, 4), rng.uniform(0.3, 1.0) * cond["gust_max_mps"],
                    [math.cos(ang), math.sin(ang), vz])
        g = [0.0, 0.0, 0.0]
        if gust is not None:
            tt = (t - gust[0]) / gust[1]
            if tt >= 1:
                gust = None
            else:
                m = 0.5 * gust[2] * (1 - math.cos(2 * math.pi * tt))
                g = [m * gust[3][0], m * gust[3][1], m * gust[3][2]]
        wz = 0.0
        grow = min(1.0, z / 60.0)
        for th in therm:
            cx, cy = th["x"] + th["drift"][0] * t, th["y"] + th["drift"][1] * t
            rr = math.hypot(x - cx, y - cy) / th["radius"]
            wz += th["strength"] * (1 - rr * rr) * math.exp(-rr * rr) * grow
        wz -= 0.08 * sum(th["strength"] for th in therm) / 6 * grow
        wind = [mw[0] + turb[0] + g[0], mw[1] + turb[1] + g[1], turb[2] + g[2] + wz]

        # --- guidance (course to marker from ground velocity), kinematic aircraft
        ias_target = 18.0 - 3.0 * ice
        tas = ias_target / sqrt_sig
        # longitudinal gust effect on airspeed
        head = [math.cos(psi), math.sin(psi)]
        tas = max(4.0, tas - 0.6 * (g[0] * head[0] + g[1] * head[1]) - 0.3 * (turb[0] * head[0] + turb[1] * head[1]))
        ias = tas * sqrt_sig
        vg = [tas * math.cos(gamma) * head[0] + wind[0], tas * math.cos(gamma) * head[1] + wind[1]]
        course = math.atan2(vg[1], vg[0])
        dx, dy, dz = marker[0] - x, marker[1] - y, marker[2] - z
        dh = math.hypot(dx, dy)
        want = math.atan2(dy, dx)
        err = (want - course + math.pi) % (2 * math.pi) - math.pi
        bank_cmd = max(-math.radians(45), min(math.radians(45), -1.6 * err))
        bank += (bank_cmd - bank) * min(1.0, dt / 0.35)
        psi += -G * math.tan(bank) / max(tas, 1.0) * dt
        gamma_cmd = max(-math.radians(12), min(math.radians(12), math.atan2(dz, max(dh, 40.0)) * 1.5))
        if z < 25:
            gamma_cmd = max(gamma_cmd, math.radians(6))
        gamma_max = math.radians(12) * cold * (soc + 0.3) * sqrt_sig - math.radians(6) * ice
        gamma_cmd = min(gamma_cmd, gamma_max)
        if ice > 0.75:
            gamma_cmd -= math.radians(8) * (ice - 0.75) * 4
        gamma += (gamma_cmd - gamma) * min(1.0, dt / 0.6)
        stalled = ias < 11.5 or (ice > 0.85 and abs(bank) > math.radians(30))
        if stalled:
            if not was_stalled:
                stall_count += 1
            gamma -= math.radians(15) * dt
        was_stalled = stalled
        vz = tas * math.sin(gamma) + wind[2]
        vel = [vg[0], vg[1], vz]
        thr = max(0.0, min(1.0, 0.42 + 2.5 * gamma + 0.4 * ice + (0.1 if stalled else 0)))
        soc = max(0.0, soc - (thr * 0.0011 + 0.0001) * dt / max(cold, 0.65))
        if a["in_cloud"] and 258.15 <= a["t"] <= 274.15:
            ice = min(1.0, ice + dt / 70.0)
        # pitot
        if ice > 0.4 and not ac["pitot_heater"]:
            if frozen is None:
                frozen = ias_meas
            frozen *= math.exp(-dt / 6.0)
            ias_meas = frozen + rng.gauss(0, 0.05)
        else:
            ias_meas = ias + rng.gauss(0, 0.3)
        n_load = 1 / max(math.cos(bank), 0.2) + 0.05 * rng.gauss(0, 1)

        if frames and step % decim == 0:
            out["t"].append(t)
            out["pos"].append([x, y, z])
            out["vel"].append(vel)
            out["bank"].append(bank)
            out["tas"].append(tas)
            out["ias"].append(ias)
            out["ias_measured"].append(max(0.0, ias_meas))
            out["wind"].append(wind)
            out["rho"].append(a["rho"])
            out["density_altitude"].append(a["da"])
            out["in_cloud"].append(bool(a["in_cloud"]))
            out["ice"].append(ice)
            out["stalled"].append(bool(stalled))
            out["throttle"].append(thr)
            out["soc"].append(soc)
            out["load_factor"].append(n_load)
            out["temp_c"].append(a["t"] - 273.15)
            out["pitot_blocked"].append(frozen is not None)

        # termination (checked after logging so the final frame is included)
        if math.sqrt(dh * dh + dz * dz) <= 10.0:
            outcome, detail = "reached", f"Reached the marker in {t:.1f} s"
            break
        if z <= 0.0:
            outcome = "crashed"
            detail = ("Crashed: lost lift after heavy airframe icing" if ice > 0.7
                      else "Crashed: stalled close to the ground" if stalled else "Crashed into the ground")
            break
        if not (-500 <= x <= 500 and -500 <= y <= 500 and z <= 400):
            outcome = "out_of_bounds"
            detail = "Left the arena: wind stronger than the aircraft could penetrate" if u10 > 9 \
                else "Left the arena"
            break
        if t >= max_t:
            break
        x += vel[0] * dt
        y += vel[1] * dt
        z += vel[2] * dt
        t += dt
        step += 1

    a0 = air.at(0.0)
    res = {
        "dt": 0.04,
        "arena": ARENA,
        "marker": marker,
        "marker_radius": 10,
        "start": start,
        "conditions": cond,
        "aircraft": ac,
        "derived": {"cloud_base_agl_m": air.cloud_base, "surface_density": a0["rho"],
                    "density_altitude_m": a0["da"], "mean_wind_10m": mean_wind(10.0) + [0.0]},
        "thermals": therm,
        "outcome": outcome,
        "outcome_detail": detail,
        "time_s": round(t, 2),
        "stall_count": stall_count,
    }
    if frames:
        res["frames"] = out
    return res


def mock_batch(scenario: str | None, overrides: dict | None, n: int, seed: int) -> dict:
    counts = {"reached": 0, "crashed": 0, "out_of_bounds": 0, "timeout": 0}
    stalls, times, reasons = 0, [], {}
    for i in range(n):
        r = mock_episode(scenario, overrides, seed + i, frames=False, dt=0.1)
        counts[r["outcome"]] += 1
        if r["outcome"] != "reached":
            reasons[r["outcome_detail"]] = reasons.get(r["outcome_detail"], 0) + 1
        stalls += r["stall_count"] > 0
        if r["outcome"] == "reached":
            times.append(r["time_s"])
    return {"n": n, "counts": counts, "stall_pct": 100.0 * stalls / max(n, 1),
            "mean_time_to_marker_s": (sum(times) / len(times)) if times else None,
            "success_pct": 100.0 * counts["reached"] / max(n, 1), "failure_reasons": reasons,
            "top_failure_reason": max(reasons, key=reasons.get) if reasons else None}


# ----------------------------------------------------------------------------------------------
# HTTP
# ----------------------------------------------------------------------------------------------
class ApiError(Exception):
    def __init__(self, status: int, msg: str):
        super().__init__(msg)
        self.status = status


def _parse_common(body: dict) -> tuple[str | None, dict, int]:
    scenario = body.get("scenario") or None
    if scenario is not None and not isinstance(scenario, str):
        raise ApiError(400, "'scenario' must be a string")
    overrides = body.get("overrides") or {}
    if not isinstance(overrides, dict):
        raise ApiError(400, "'overrides' must be an object")
    clean = {}
    for k, v in overrides.items():
        if isinstance(v, bool) or v is None:
            clean[str(k)] = v
        elif isinstance(v, (int, float)) and math.isfinite(v):
            clean[str(k)] = float(v)
        else:
            raise ApiError(400, f"override '{k}' must be a finite number or boolean")
    clean = {k: v for k, v in clean.items() if v is not None}
    try:
        seed = int(body.get("seed", 0))
    except (TypeError, ValueError):
        raise ApiError(400, "'seed' must be an integer") from None
    return scenario, clean, seed


def _parse_policy(body: dict) -> str:
    policy = body.get("policy") or "autopilot"
    if policy not in POLICIES:   # whitelist: never pass client-supplied paths to the sim
        raise ApiError(400, f"'policy' must be one of {list(POLICIES)}")
    return policy


def _policy_kw(policy: str) -> dict:
    """Only pass `policy` when it is not the default, so older sims without the argument keep working."""
    if policy == "autopilot":
        return {}
    if policy == "bc":
        name = next((k for k in BEST_ORDER if os.path.exists(MODEL_FILES[k])), None)
        if name is None:
            raise ApiError(400, "policy 'bc' needs a trained model in models/ (run train_bc.py)")
        return {"policy": name}
    if not os.path.exists(MODEL_FILES[policy]):
        raise ApiError(400, f"policy '{policy}' needs a trained model at {MODEL_FILES[policy]}")
    return {"policy": policy}


class Handler(SimpleHTTPRequestHandler):
    server_version = "SkySim/0.1"

    def __init__(self, *a, **kw):
        super().__init__(*a, directory=WEB_DIR, **kw)

    def log_message(self, fmt, *args):  # minimal: API calls + errors only
        if self.path.startswith("/api/") or (len(args) > 1 and str(args[1])[:1] in "45"):
            log(f"{self.command} {self.path} -> {args[1] if len(args) > 1 else ''}")

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    # --- helpers
    def _send_json(self, status: int, obj) -> None:
        data = json.dumps(to_jsonable(obj), separators=(",", ":"), allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:
            raise ApiError(413, "request body too large")
        raw = self.rfile.read(n) if n else b"{}"
        try:
            body = json.loads(raw or b"{}")
        except json.JSONDecodeError as exc:
            raise ApiError(400, f"invalid JSON: {exc}") from None
        if not isinstance(body, dict):
            raise ApiError(400, "body must be a JSON object")
        return body

    def _api(self, fn) -> None:
        try:
            self._send_json(200, fn())
        except ApiError as exc:
            self._send_json(exc.status, {"error": str(exc)})
        except Exception as exc:  # noqa: BLE001
            tb = traceback.format_exc()
            log(tb)
            self._send_json(500, {"error": f"{type(exc).__name__}: {exc}", "traceback": tb.splitlines()[-6:]})

    # --- routes
    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/scenarios":
            return self._api(self.api_scenarios)
        if path.startswith("/api/"):
            return self._send_json(404, {"error": f"unknown endpoint {path}"})
        return super().do_GET()

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/api/simulate":
            return self._api(self.api_simulate)
        if path == "/api/batch":
            return self._api(self.api_batch)
        return self._send_json(404, {"error": f"unknown endpoint {path}"})

    def api_scenarios(self):
        sim = load_sim()
        if sim:
            return {"scenarios": _normalise_scenarios(sim["SCENARIOS"]),
                    "ranges": _normalise_ranges(sim["CONDITION_RANGES"]), "source": "skysim", "sim_error": None,
                    "policies": available_policies(True)}
        return {"scenarios": MOCK_SCENARIOS, "ranges": MOCK_RANGES, "source": "mock",
                "sim_error": None if FORCE_MOCK else _sim_error, "policies": available_policies(False)}

    def api_simulate(self):
        body = self._read_json()
        scenario, overrides, seed = _parse_common(body)
        policy = _parse_policy(body)
        sim = load_sim()
        t0 = time.perf_counter()
        if sim:
            res = sim["simulate_episode"](scenario=scenario, overrides=overrides, seed=seed, **_policy_kw(policy))
            res = dict(res)
            res["source"] = "skysim"
            res["policy"] = policy
        else:
            res = mock_episode(scenario, overrides, seed)
            res["source"] = "mock"
        res["compute_s"] = round(time.perf_counter() - t0, 3)
        return res

    def api_batch(self):
        body = self._read_json()
        scenario, overrides, seed = _parse_common(body)
        policy = _parse_policy(body)
        try:
            n = int(body.get("n", 64))
        except (TypeError, ValueError):
            raise ApiError(400, "'n' must be an integer") from None
        sim = load_sim()
        t0 = time.perf_counter()
        if sim:
            n = max(1, min(n, 4096))
            res = dict(sim["batch_evaluate"](scenario=scenario, overrides=overrides, n=n, seed=seed,
                                             **_policy_kw(policy)))
            res["source"] = "skysim"
            res["policy"] = policy
        else:
            n = max(1, min(n, 256))
            res = mock_batch(scenario, overrides, n, seed)
            res["source"] = "mock"
        res.setdefault("n", n)
        res["compute_s"] = round(time.perf_counter() - t0, 3)
        return res


def main() -> None:
    global FORCE_MOCK
    ap = argparse.ArgumentParser(description="SkySim UI server")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--mock", action="store_true", help="always use the built-in mock simulator")
    args = ap.parse_args()
    FORCE_MOCK = args.mock
    sim = load_sim()
    log("simulator: " + ("skysim (real)" if sim else f"MOCK ({'--mock' if FORCE_MOCK else _sim_error})"))
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.daemon_threads = True
    log(f"SkySim UI on http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
