"""Shared pieces of the closed-loop cross-sim harness (refs/<sim>/closed_loop.py, compare/xsim.py).

Pure NumPy: imported by the reference venvs (Crazyflow, gpd) AND by the main cfsim venv (compare/xsim.py), so it
must not import cfsim, jax, pybullet, ... A policy is anything with ``reset(mask=None)`` and
``act(log (N,13) cflib log units, target (N,3) takeoff-frame m) -> (N,4) send_setpoint values`` (plan-mlp.md
"Shared runtime API"); it is loaded by file path from <repo>/runtime/ (numpy only), so the reference venvs need
nothing extra.

Conventions (identical to cfsim.CFEnv obs, see cfsim/state.py OBS_FIELDS):
  log = [x, y, z (m, takeoff frame: origin on the floor below the spawn point, x along the spawn heading),
         vx, vy, vz (m/s, takeoff frame), roll, pitch, yaw (deg; pitch = -theta = legacy nose-UP positive),
         gyro.x, gyro.y, gyro.z (deg/s, body FLU), pm.vbat (V)]
  action = cflib Commander.send_setpoint(roll_deg, pitch_deg, yawrate_deg_s, thrust_u16) CALLER values:
         +roll = right side down -> move -y; +pitch = nose down -> move +x; +yawrate = clockwise.

Case file (JSON, written by compare/xsim_cases.py):
  {"version": .., "seg_s": 4.0, "cmd_hz": 100, "room": {...}, "cases": [
      {"id": 0, "start": [0, 0, 1.0], "start_yaw": 0.0, "targets": [[x, y, z], ...]}, ...]}
  start/targets in the takeoff frame (start z = height above the floor).

Trajectory file (npz, one per sim run; C cases, K = max steps + 1 samples at t_k = k / cmd_hz):
  t (K,), pos (C,K,3) TRUE position in the takeoff frame, vel (C,K,3), rpy (C,K,3) rad (FLU, ZYX),
  log (C,K,13) the log vector the policy saw at step k (after delay/noise), action (C,K,4) (NaN after the end),
  target (C,K,3), n_steps (C,), crash_step (C,) (-1 = none), crash_reason (C,) str, meta (JSON str).
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

REFS_DIR = Path(__file__).resolve().parent
ROOT = REFS_DIR.parent
RUNTIME_DIR = ROOT / "runtime"

LOG_FIELDS = ("stateEstimate.x", "stateEstimate.y", "stateEstimate.z", "stateEstimate.vx", "stateEstimate.vy",
              "stateEstimate.vz", "stateEstimate.roll", "stateEstimate.pitch", "stateEstimate.yaw",
              "gyro.x", "gyro.y", "gyro.z", "pm.vbat")
VBAT_CONST = 3.8
# 1-sigma of the optional Gaussian telemetry noise at --noise 1.0 (per log field, log units)
NOISE_SIGMA = np.array([0.005, 0.005, 0.005, 0.02, 0.02, 0.02, 0.5, 0.5, 0.5, 2.0, 2.0, 2.0, 0.01])

# crash definition, identical in every sim (truth-based; cfsim additionally ends episodes on its own crash/lock)
CRASH_TILT_DEG = 80.0
FLOOR_EPS = 0.01          # m: CoM within this of its resting height = floor contact
FLOOR_CRASH_SPEED = 0.5   # m/s: floor contact faster than this (or tilted > 45 deg) = crash, else "landed"
FLOOR_CRASH_TILT_DEG = 45.0
ROOM = {"size_x": 6.0, "size_y": 6.0, "height": 3.0, "body_radius": 0.07, "top_clearance": 0.03}
CRASH_NAMES = ("none", "tilt", "floor", "landed", "bounds", "ceiling", "nonfinite", "sim_status")


# ------------------------------------------------------------------------------------------------
# log vector
# ------------------------------------------------------------------------------------------------
def build_log(pos, vel, rpy, gyro_deg, vbat=VBAT_CONST):
    """Truth in the takeoff frame -> (N,13) cflib log vector. rpy: (N,3) rad FLU ZYX (pitch>0 nose down);
    gyro_deg: (N,3) body rates deg/s (FLU)."""
    pos = np.atleast_2d(np.asarray(pos, float))
    n = pos.shape[0]
    out = np.empty((n, 13))
    out[:, 0:3] = pos
    out[:, 3:6] = np.atleast_2d(vel)
    r = np.degrees(np.atleast_2d(rpy))
    out[:, 6] = r[:, 0]
    out[:, 7] = -r[:, 1]                  # stateEstimate.pitch = -theta (legacy CF2 frame)
    out[:, 8] = (r[:, 2] + 180.0) % 360.0 - 180.0
    out[:, 9:12] = np.atleast_2d(gyro_deg)
    out[:, 12] = vbat
    return out


class Telemetry:
    """Optional fixed delay (in policy steps) + Gaussian noise between the sim's log vector and the policy."""

    def __init__(self, n, delay_steps=1, noise=0.0, seed=0):
        self.n, self.delay, self.noise = int(n), int(delay_steps), float(noise)
        self.rng = np.random.default_rng(seed)
        self.buf = []

    def reset(self, log0):
        self.buf = [np.array(log0, float)] * (self.delay + 1)

    def push(self, log):
        """Store the newest log, return what the laptop sees now (the one `delay` steps old, + noise)."""
        self.buf.append(np.array(log, float))
        self.buf = self.buf[-(self.delay + 1):]
        out = self.buf[0].copy()
        if self.noise > 0:
            out += self.rng.standard_normal(out.shape) * NOISE_SIGMA * self.noise
        return out


# ------------------------------------------------------------------------------------------------
# crash detection
# ------------------------------------------------------------------------------------------------
def tilt_deg(rpy):
    rpy = np.atleast_2d(rpy)
    c = np.cos(rpy[:, 0]) * np.cos(rpy[:, 1])          # R33 = cos(roll) cos(pitch)
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def detect_crash(pos, vel, rpy, z_floor=0.0, room=ROOM):
    """Per-world crash code (index into CRASH_NAMES, 0 = none). pos: TRUE position in the takeoff frame with
    the start at the room centre (x, y) and z = CoM height above its resting height on the floor."""
    pos, vel, rpy = np.atleast_2d(pos), np.atleast_2d(vel), np.atleast_2d(rpy)
    n = pos.shape[0]
    code = np.zeros(n, np.int64)
    tilt = tilt_deg(rpy)
    fin = np.isfinite(pos).all(1) & np.isfinite(vel).all(1) & np.isfinite(rpy).all(1)
    speed = np.linalg.norm(vel, axis=1)
    floor = pos[:, 2] - z_floor <= FLOOR_EPS
    hx = room["size_x"] / 2 - room["body_radius"]
    hy = room["size_y"] / 2 - room["body_radius"]
    out = (np.abs(pos[:, 0]) > hx) | (np.abs(pos[:, 1]) > hy)
    ceil = pos[:, 2] > room["height"] - room["top_clearance"]
    code[floor] = CRASH_NAMES.index("landed")
    code[floor & ((speed > FLOOR_CRASH_SPEED) | (tilt > FLOOR_CRASH_TILT_DEG))] = CRASH_NAMES.index("floor")
    code[out] = CRASH_NAMES.index("bounds")
    code[ceil] = CRASH_NAMES.index("ceiling")
    code[tilt > CRASH_TILT_DEG] = CRASH_NAMES.index("tilt")
    code[~fin] = CRASH_NAMES.index("nonfinite")
    return code


# ------------------------------------------------------------------------------------------------
# cases
# ------------------------------------------------------------------------------------------------
def load_cases(path):
    d = json.loads(Path(path).read_text())
    if d.get("kind") == "track":        # moving-marker cases (compare/xsim_track.py): markers in an npz next to it
        with np.load(Path(path).parent / d["marker_file"]) as z:
            d["markers"] = np.asarray(z["markers"], float)
    return d


def case_schedule(case_set, cmd_hz=100):
    """-> (targets (C, K, 3) per step, n_steps (C,)) ; K = max steps. Target j is active on
    steps [j*seg, (j+1)*seg). Moving-marker case sets (``kind`` "track", plan-track.md T5): targets (C, K+1, 6)
    [x, y, z, vx, vy, vz] per step from ``markers``, every case ``n_steps`` = K, seg = K."""
    if case_set.get("kind") == "track":
        mk = np.asarray(case_set["markers"], float)
        if int(case_set.get("cmd_hz", cmd_hz)) != cmd_hz:
            raise ValueError("track case set recorded at a different cmd_hz")
        K = mk.shape[1] - 1
        return mk, np.full(mk.shape[0], K), K
    seg = int(round(case_set["seg_s"] * cmd_hz))
    cases = case_set["cases"]
    n_steps = np.array([seg * len(c["targets"]) for c in cases])
    K = int(n_steps.max())
    tg = np.full((len(cases), K + 1, 3), np.nan)
    for i, c in enumerate(cases):
        for j, t in enumerate(c["targets"]):
            tg[i, j * seg:(j + 1) * seg] = t
        tg[i, n_steps[i]] = c["targets"][-1]   # sample at the very end (t = T) belongs to the last segment
    return tg, n_steps, seg


# ------------------------------------------------------------------------------------------------
# policies
# ------------------------------------------------------------------------------------------------
class ConstPolicy:
    """Constant setpoint (sign/convention tests): spec 'const:roll,pitch,yawrate,thrust'."""

    def __init__(self, n, values):
        self.n, self.v = n, np.asarray(values, float).reshape(4)

    def reset(self, mask=None):
        pass

    def act(self, log, target):
        return np.tile(self.v, (np.asarray(log).shape[0], 1))


class StandInPD:
    """Tiny cascaded P/PI position controller (stand-in until runtime/expert.py exists; NOT the expert).
    pos P -> vel setpoint (|v| <= 1 m/s) -> P on vel -> tilt; z PI -> thrust around 30.6 g hover."""

    HOVER_U16 = 0.0306 * 9.81 / 4 / 0.12 * 65535

    def __init__(self, n, kp=1.5, kv=4.0, kpz=2.0, kvz=6.0, kiz=1.5):
        self.n, self.kp, self.kv, self.kpz, self.kvz, self.kiz = n, kp, kv, kpz, kvz, kiz
        self.iz = np.zeros(n)

    def reset(self, mask=None):
        if mask is None:
            self.iz[:] = 0
        else:
            self.iz[np.asarray(mask)] = 0

    def act(self, log, target):
        log, target = np.asarray(log, float), np.asarray(target, float)
        e = target - log[:, 0:3]
        vsp = np.clip(self.kp * e[:, :2], -1.0, 1.0)
        a = self.kv * (vsp - log[:, 3:5])
        yaw = np.radians(log[:, 8])
        c, s = np.cos(yaw), np.sin(yaw)
        axb, ayb = c * a[:, 0] + s * a[:, 1], -s * a[:, 0] + c * a[:, 1]
        pitch = np.clip(np.degrees(np.arctan2(axb, 9.81)), -20, 20)
        roll = np.clip(-np.degrees(np.arctan2(ayb, 9.81)), -20, 20)
        vzsp = np.clip(self.kpz * e[:, 2], -1.0, 1.0)
        ez = vzsp - log[:, 5]
        self.iz = np.clip(self.iz + self.kiz * ez * 0.01, -0.3, 0.3)
        thrust = self.HOVER_U16 * (1 + self.kvz * ez / 9.81 + self.iz)
        yawrate = np.clip(2.0 * log[:, 8], -90, 90)   # +yawrate = clockwise -> reduces +yaw
        return np.column_stack([roll, pitch, yawrate, np.clip(thrust, 15000, 60000)])


def _import_runtime(modname):
    """Import runtime/<modname>.py by file path, supporting both `from runtime.x import` and `from .x import`
    and plain `from x import` inside the runtime package. Never imports cfsim."""
    path = RUNTIME_DIR / f"{modname}.py"
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist (yet)")
    for p in (str(ROOT), str(RUNTIME_DIR)):
        if p not in sys.path:
            sys.path.append(p)
    try:
        return importlib.import_module(f"runtime.{modname}")
    except ImportError:
        spec = importlib.util.spec_from_file_location(modname, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


def load_policy(spec: str, n: int, firmware="2026.08"):
    """spec: 'expert' (runtime/expert.py PositionExpert) | <path>.npz (runtime/mlp.py MLPPolicy) |
    'standin' (StandInPD) | 'const:r,p,y,t'. Returns (policy, description dict)."""
    if spec.startswith("const:"):
        v = [float(x) for x in spec.split(":", 1)[1].split(",")]
        return ConstPolicy(n, v), {"policy": spec}
    if spec == "standin":
        return StandInPD(n), {"policy": "standin", "note": "harness stand-in PD, not the expert"}
    if spec == "expert":
        mod = _import_runtime("expert")
        pol = mod.PositionExpert(n, hz=100, firmware=firmware)
        return pol, {"policy": "expert", "module": str(mod.__file__)}
    if spec == "tracking_expert":        # MLP #2's teacher (plan-track.md)
        mod = _import_runtime("expert")
        pol = mod.TrackingExpert(n, hz=100, firmware=firmware)
        return pol, {"policy": "tracking_expert", "module": str(mod.__file__)}
    if spec.endswith(".npz"):
        mod = _import_runtime("mlp")
        try:
            pol = mod.MLPPolicy.load(spec, n)
        except TypeError:
            pol = mod.MLPPolicy.load(spec)
        return pol, {"policy": str(Path(spec).resolve()), "module": str(mod.__file__)}
    raise SystemExit(f"--policy: unknown spec {spec!r} (expert | <path>.npz | standin | const:r,p,y,t)")


def target_at(targets, k, start):
    """Targets of step k: (C, 3) position or (C, 6) position + velocity; non-finite rows -> start (velocity 0)."""
    tk = targets[:, k]
    start = np.asarray(start, float)
    if tk.shape[1] == 6:
        start = np.column_stack([start, np.zeros((start.shape[0], 3))])
    return np.where(np.isfinite(tk), tk, start)


def policy_act(policy, log, target):
    a = np.asarray(policy.act(np.asarray(log, float), np.asarray(target, float)), float)
    return a.reshape(-1, 4)


# ------------------------------------------------------------------------------------------------
# output
# ------------------------------------------------------------------------------------------------
class TrajBuffer:
    def __init__(self, C, K):
        nan = np.nan
        self.pos = np.full((C, K + 1, 3), nan)
        self.vel = np.full((C, K + 1, 3), nan)
        self.rpy = np.full((C, K + 1, 3), nan)
        self.log = np.full((C, K + 1, 13), nan)
        self.action = np.full((C, K + 1, 4), nan)
        self.crash_step = np.full(C, -1, np.int64)
        self.crash_code = np.zeros(C, np.int64)

    def save(self, path, targets, n_steps, cmd_hz, meta):
        K1 = self.pos.shape[1]
        crash_reason = np.array([CRASH_NAMES[c] for c in self.crash_code])
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, t=np.arange(K1) / cmd_hz, pos=self.pos, vel=self.vel, rpy=self.rpy, log=self.log,
                            action=self.action, target=targets, n_steps=n_steps, crash_step=self.crash_step,
                            crash_reason=crash_reason, meta=np.array(json.dumps(meta, default=_jd)))


def _jd(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


def add_common_args(ap):
    ap.add_argument("--cases", required=True, help="case JSON (compare/xsim_cases.py)")
    ap.add_argument("--policy", default="expert", help="expert | tracking_expert | <path>.npz | standin | const:r,p,y,t")
    ap.add_argument("--out", required=True, help="trajectory npz")
    ap.add_argument("--mass", choices=["matched", "native"], default="matched",
                    help="matched = 30.6 g override (cfsim nominal mass); native = the sim's own drone mass")
    ap.add_argument("--delay", type=int, default=1, help="telemetry delay in 10 ms policy steps (default 1)")
    ap.add_argument("--noise", type=float, default=0.0, help="Gaussian telemetry noise scale (1.0 = NOISE_SIGMA)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", type=str, default=None, help="comma-separated case ids (debugging)")
    ap.add_argument("--firmware", default="2026.08")


MATCHED_MASS = 0.0306


# ------------------------------------------------------------------------------------------------
# metrics (plan-mlp.md "Success"); used by compare/xsim.py and tests
# ------------------------------------------------------------------------------------------------
SUCCESS_RADIUS = 0.10
HOLD_S = 1.0
HOVER_WINDOW_S = 1.5


def segment_metrics(pos, target, n_steps, crash_step, seg, cmd_hz=100, rule="last"):
    """Per-segment metrics for one case. pos/target (K+1, 3) TRUE takeoff frame; returns list of dicts.
    success (``rule="last"``, the pre-registered plan-mlp.md definition, default since 2026-12-04, audit-ml m1):
    3-D distance <= 0.10 m on EVERY one of the last HOLD_S*cmd_hz samples of the segment (continuously for 1.0 s
    before the segment ends), and no crash within the segment (a crash ends the episode: later segments count as
    failed+crashed). ``success_any`` (always reported) = the harness's original rule: any HOLD_S run inside the
    segment. ``rule="any"`` makes ``success`` use the original rule."""
    if rule not in ("last", "any"):
        raise ValueError("rule must be 'last' or 'any'")
    hold = int(round(HOLD_S * cmd_hz))
    hw = int(round(HOVER_WINDOW_S * cmd_hz))
    n_seg = int(n_steps // seg)
    out = []
    d_all = np.linalg.norm(pos - target, axis=1)
    for j in range(n_seg):
        a, b = j * seg, (j + 1) * seg                     # samples a .. b-1 belong to segment j
        crashed = crash_step >= 0 and crash_step < b
        end = min(b, crash_step) if crashed else b
        d = d_all[a:end]
        d = np.where(np.isfinite(d), d, np.inf)
        inside = d <= SUCCESS_RADIUS
        run, best, first = 0, 0, None
        for k, f in enumerate(inside):
            run = run + 1 if f else 0
            best = max(best, run)
            if f and first is None:
                first = k
        ok_any = (best >= hold) and not crashed
        ok_last = (not crashed) and len(d) == b - a and len(d) >= hold and bool(np.all(inside[-hold:]))
        ok = ok_last if rule == "last" else ok_any
        rms = float(np.sqrt(np.mean(d[-hw:] ** 2))) if (not crashed and len(d) >= hw) else float("nan")
        out.append({"seg": j, "success": bool(ok), "success_last": bool(ok_last), "success_any": bool(ok_any),
                    "crashed": bool(crashed),
                    "time_to_target": (first / cmd_hz) if first is not None else float("nan"),
                    "hover_rms": rms, "max_hold_s": best / cmd_hz})
    return out
