"""Flight-log format used by the calibration tools, and the adapter from FlightRunner output.

One ``FlightLog`` = ONE drone, ONE flight, sampled at the control rate (one row per policy step):

  t        (K,)    laptop time of the policy step [s] (flight clock, 0 = first logged step)
  cmd      (K, 4)  send_setpoint args ACTUALLY sent that step (roll deg, pitch deg, yawrate deg/s, thrust u16;
                   cflib caller semantics, after ``cfsim.deploy.to_send_setpoint``); NaN row = no packet sent
  obs      (K, 13) telemetry the policy saw (cfsim.state.OBS_FIELDS: stateEstimate x/y/z, vx/vy/vz, roll/pitch/yaw
                   deg with legacy pitch, gyro x/y/z deg/s, pm.vbat V)
  obs_t    (K,)    time the telemetry row was SAMPLED on the drone, in the flight clock (t_rx - downlink latency
                   estimate on hardware, exact in sim)
  target   (K, 3)  position target given to the expert
  phase    (K,)    int: PH_GROUND 0, PH_TAKEOFF 1 (HL commander), PH_POLICY 2 (low-level setpoints), PH_LAND 3,
                   PH_STOPPED 4
  inject   (K,)    int injection code of the calibration policy (0 none, see flights.INJ_*)
  extra    dict    name -> (K,) extra log variables, e.g. "acc.z" [g] with "acc.z_t" sample times (optional)
  truth    dict    synthetic logs only: "pos" (K,3) world, "rpy" (K,3) rad, "pos_takeoff" (K,3) true position in the
                   takeoff frame (what a tape measure gives), ... Never used by fit.py (only tests compare with it).
  meta     dict    flight name ("C1".."C5"), dt, firmware, events (injections), user measurements under
                   meta["calib"]["measured"], params, ...

Files: ``<dir>/calib_log.npz`` (arrays) + ``<dir>/meta.json``. ``load_flight(path)`` also reads the FlightRunner
output (``deploy/runner.py``) through ``from_runner`` (one FlightLog per drone).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PH_GROUND, PH_TAKEOFF, PH_POLICY, PH_LAND, PH_STOPPED = range(5)
PHASE_NAMES = ("ground", "takeoff", "policy", "land", "stopped")
LOG_NAME = "calib_log.npz"
META_NAME = "meta.json"


@dataclass
class FlightLog:
    t: np.ndarray
    cmd: np.ndarray
    obs: np.ndarray
    obs_t: np.ndarray
    target: np.ndarray
    phase: np.ndarray
    inject: np.ndarray
    meta: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)
    truth: dict = field(default_factory=dict)

    def __post_init__(self):
        k = len(self.t)
        for name in ("cmd", "obs", "obs_t", "target", "phase", "inject"):
            if len(getattr(self, name)) != k:
                raise ValueError(f"FlightLog.{name} has {len(getattr(self, name))} rows, t has {k}")

    @property
    def name(self) -> str:
        return str(self.meta.get("flight", "?"))

    @property
    def dt(self) -> float:
        return float(self.meta.get("dt", np.median(np.diff(self.t)) if len(self.t) > 1 else 0.01))

    @property
    def measured(self) -> dict:
        """User measurements (tape / camera) recorded by the flight script."""
        return self.meta.setdefault("calib", {}).setdefault("measured", {})

    @property
    def events(self) -> list:
        return self.meta.get("events", [])

    def policy_mask(self) -> np.ndarray:
        return self.phase == PH_POLICY

    def save(self, directory) -> Path:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        arrs = dict(t=self.t, cmd=self.cmd, obs=self.obs, obs_t=self.obs_t, target=self.target, phase=self.phase,
                    inject=self.inject)
        arrs.update({f"extra__{k}": np.asarray(v) for k, v in self.extra.items()})
        arrs.update({f"truth__{k}": np.asarray(v) for k, v in self.truth.items()})
        np.savez_compressed(d / LOG_NAME, **arrs)
        (d / META_NAME).write_text(json.dumps(self.meta, indent=1, default=_json_default))
        return d


def tel_valid(ts, *vals) -> np.ndarray:
    """Mask of usable telemetry rows: finite time and values, strictly increasing time (a lost packet repeats
    the previous sample, NaN before the first packet)."""
    ts = np.asarray(ts, float)
    m = np.isfinite(ts)
    for v in vals:
        m &= np.all(np.isfinite(np.asarray(v, float).reshape(len(ts), -1)), axis=1)
    idx = np.flatnonzero(m)
    keep = np.zeros(len(ts), bool)
    if len(idx):
        t = ts[idx]
        prev = np.r_[-np.inf, np.maximum.accumulate(t)[:-1]]
        keep[idx[t > prev]] = True
    return keep


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def load_flight(path) -> list[FlightLog]:
    """Load a flight directory (or its npz). Returns one FlightLog per drone."""
    p = Path(path)
    d = p if p.is_dir() else p.parent
    if (d / LOG_NAME).exists():
        z = np.load(d / LOG_NAME, allow_pickle=False)
        meta = json.loads((d / META_NAME).read_text()) if (d / META_NAME).exists() else {}
        extra = {k[7:]: z[k] for k in z.files if k.startswith("extra__")}
        truth = {k[7:]: z[k] for k in z.files if k.startswith("truth__")}
        log = FlightLog(t=z["t"], cmd=z["cmd"], obs=z["obs"], obs_t=z["obs_t"], target=z["target"],
                        phase=z["phase"].astype(int), inject=z["inject"].astype(int), meta=meta, extra=extra,
                        truth=truth)
        log.meta.setdefault("path", str(d))
        return [log]
    return from_runner(d)


def save_meta(log: FlightLog, directory=None):
    """Rewrite meta.json (e.g. after adding user measurements)."""
    d = Path(directory or log.meta["path"])
    (d / META_NAME).write_text(json.dumps(log.meta, indent=1, default=_json_default))


def from_runner(directory) -> list[FlightLog]:
    """Adapter: FlightRunner output (deploy/runner.py, flights/<timestamp>_<name>/) -> FlightLogs.

    The runner's format is owned by impl-deploy; this is the single place to retarget when it changes. Expected
    (see deploy/runner.py docstring): an npz with per-step arrays shaped (K, N, ...) and a json with metadata."""
    from .runner_adapter import read_runner_dir   # deferred: only needed for hardware / sim_link flights
    return read_runner_dir(directory)
