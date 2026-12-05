"""FlightRunner: fixed-rate control loop for N drone links (real or simulated), a policy, a target schedule, the
safety layer and flight logging. The SAME code runs on hardware (cflib_link + MonotonicClock) and in the
simulator (sim_link + SimWorld.clock).

STABLE API (impl-calib builds on it; extend, do not change):

    runner = FlightRunner(links, policy, targets, *, rate_hz=100, safety=SafetyConfig(...) | None, room=RoomConfig(),
                          takeoff_xy=None, clock=None, name="flight", out_dir="flights", takeoff="hl" | "policy",
                          takeoff_height=0.4, takeoff_duration=2.0, settle_s=1.0, land_duration=None,
                          flight_time_s=12.0, fallback="expert" | policy | None, metadata=None, kill_switch=None,
                          preflight=True, reset_estimator=True, expect_firmware=None, verbose=False,
                          allow_metadata_mismatch=False)
    result = runner.run()        -> FlightResult(dir, ok, events, stats, final_phase)
    update_metadata(result.dir, calib={...})       # merge keys into meta.json afterwards

  * policy: ``reset(mask=None)``, ``act(log (N, 13), target (N, 3)) -> (N, 4)`` cflib send_setpoint values.
    Optional ``policy.finished`` ((N,) bool, read every tick): True lands that drone ("info" event "policy
    finished"), exactly like the end of ``flight_time_s``.
  * policy metadata (plan-fixes.md "Shared interface", audit-deploy M4): ``policy_metadata(policy)`` reads
    ``policy.metadata``, else the npz key ``metadata_json`` of ``policy.path``, else (non-learned controllers such
    as runtime.expert.PositionExpert or a wrapper holding one as ``.expert``) {firmware, cmd_hz} from their
    attributes. The runner REFUSES (PreflightError, before connecting) when the metadata has no firmware or cmd_hz,
    when cmd_hz != rate_hz, or when the firmware differs from ``expect_firmware``, unless
    ``allow_metadata_mismatch=True``; the decision is logged in meta.json["policy_metadata"].
  * targets: ``TargetSchedule`` or any callable ``f(t_policy, logs (N, 13)) -> (N, 3)`` (takeoff frame, m);
    t_policy = seconds since the policy phase started. It may also return ``(N, 6)`` = ``[x, y, z, vx, vy, vz]``
    (moving marker, plan-track.md "Build contract" 6): a velocity-aware policy / fallback (``policy_task_info``: task
    "track" by MLPPolicy's rules, or a TrackingExpert) gets the full (N, 6) array, every other consumer gets the
    positions ``[:, :3]`` (MLP #1 / PositionExpert ignore the velocity anyway); geofence / static checks and the
    ``target`` record use the positions, ``target_vel`` records the velocity (zeros for (N, 3) schedules).
  * safety: if None it is built from ``room`` + ``takeoff_xy`` (room frame, default: drones 1 m apart on y).
    Before connecting, each takeoff point must be >= 0.3 m inside its own fence and every target inside it.
  * takeoff="hl": wait until every drone's supervisor reports can-fly, unlock, notify-setpoint-stop, HL takeoff to
    ``takeoff_height`` over ``takeoff_duration`` (re-sent once if the supervisor shows no active HL trajectory
    0.25 s later: takeoff2 returns EBUSY silently while not can-fly), wait ``settle_s``, check the drone reached
    z > 0.5 h with |vz| < 0.2 m/s (else land), then low-level setpoints from the policy; at the end HL land (land
    command FIRST, then notify-setpoint-stop). takeoff="policy": unlock, then the policy flies from the floor.
  * expect_firmware: firmware the policy was trained for (default: from the policy metadata, else "2026.08" =
    plan-mlp.md fixed decision, only reachable with allow_metadata_mismatch); preflight refuses any other tag.
  * Link failures (audit-deploy M1): commands go to each link's own sender thread (cflib_link), so a dying link
    never blocks the loop; the kill switch e-stops every link from one thread per link, directly from the thread
    that triggered it; a link the backend declares lost (cflib ``connection_lost``) becomes phase "lost" and the
    other drone lands at once.

Output ``<out_dir>/<YYYYmmdd-HHMMSS>_<name>/``:
  flight.npz  per control step (T steps, N drones):
      t (T,) runner clock at the tick [s]; lateness (T,) wake-up lateness vs the drift-free schedule [s];
      policy_dt (T,) [s]; log (T,N,13) telemetry the policy saw; t_rx, t_fw, age, sample_age (T,N) [s]
      (age = t - t_rx; sample_age = t - (t_fw + min over the flight of (t_rx - t_fw)) = age of the measurement
      on the runner clock up to the unknown MINIMUM transit time (~1-2 ms on hardware), so t - sample_age is the
      drone-side sample time mapped to the runner clock; inf before the first sample);
      target (T,N,3); target_vel (T,N,3) marker velocity [m/s] (0 for (N,3) schedules, NaN when the policy was
      not consulted); action (T,N,4) raw policy output (NaN when the policy was not consulted);
      cmd (T,N,4) what was actually sent with send_setpoint (NaN row = no setpoint packet that step);
      phase (T,N) int8 (meta["phases"]); send_dt (T,N) duration of the send call in the loop [s];
      send_busy (T,N) how long the link's sender thread had been blocked in one send at the tick [s];
      sample_age_ground, transit_excess (T,N) [s]: the backlog check's inputs (ground-frozen transit baseline);
      event_t, event_drone, event_code (E,) (codes: safety.KIND_CODE, 0 = info)
    telemetry stream as received (own 100 Hz, every merged sample), per drone i:
      tel{i}_t_rx (M,), tel{i}_t_fw (M,), tel{i}_log (M,13), tel{i}_extra (M,K) (columns meta["extra_log_vars"])
  meta.json   policy, policy_metadata (+ decision), firmware, uris, names, rate, takeoff, safety, room, targets,
              preflight, events (with reasons), stats (timing/age percentiles), phases, link counters (sender
              stats), kill (dispatch time, per-link e-stop send times), sim description (sim only), versions.
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import platform
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cfsim.deploy import to_send_setpoint

from .link import LOG_DIM, MonotonicClock
from .safety import (ESTOP, FALLBACK, HOLD, KIND_CODE, LAND, NONFATAL_KINDS, STOP, KillSwitch, RoomConfig,
                     SafetyConfig, SafetyMonitor, Trigger, takeoff_clearance)

PHASES = ("idle", "hl_takeoff", "policy", "hold_level", "hl_land", "stopped", "estopped", "landed", "lost")
IDLE, HL_TAKEOFF, POLICY, HOLD_LEVEL, HL_LAND, STOPPED, ESTOPPED, LANDED, LOST = range(len(PHASES))
AIRBORNE = (HL_TAKEOFF, POLICY, HOLD_LEVEL, HL_LAND)
TERMINAL = (IDLE, STOPPED, ESTOPPED, LANDED, LOST)
DEFAULT_FIRMWARE = "2026.08"
TAKEOFF_CLEARANCE_M = 0.3          # takeoff point must be this far inside its own fence (audit-deploy B1)
SEND_SLOW_S = 0.020                # a send blocking longer than this is logged ("link_slow", audit-deploy M1)
CAN_FLY_BIT, HL_ACTIVE_BIT = 3, 8  # supervisor.info (supervisor.c L545-583)
CAN_FLY_WAIT_S = 1.0               # the auto-arm cycle clears can-fly for ~120 ms every 30 s (audit-deploy m2)
TAKEOFF_CHECK_S = 0.25             # HL takeoff accepted? (supervisor.info bit 8 in a status packet sent after it)
LAND_CUTOFF_MIN, LAND_CUTOFF_MAX = 0.03, 0.15   # motor-cutoff height range [m]: never a drop from higher
LAND_CUTOFF_LAG_S = 0.15          # after the HL land trajectory ends, before the motors go off
HANDOVER_MIN_Z_FRAC = 0.5         # at handover z > 0.5 * takeoff_height ...
HANDOVER_MAX_VZ = 0.2              # ... and |vz| < 0.2 m/s, else land (audit-deploy m2; needs settle >= ~0.5 s)
ESTOP_JOIN_S = 0.02                # the loop waits at most this for the e-stop threads (a dead link may block)


class PreflightError(RuntimeError):
    pass


@dataclass
class FlightResult:
    dir: Path
    ok: bool
    events: list
    stats: dict
    final_phase: list = field(default_factory=list)


# ------------------------------------------------------------------------------------------------ moving targets
def _is_tracking_expert(obj) -> bool:
    for o in (obj, getattr(obj, "inner", None), getattr(obj, "expert", None)):
        if o is not None and any(c.__name__ == "TrackingExpert" for c in type(o).__mro__):
            return True
    return False


def _obs_version(policy, md):
    ov = None
    for o in (policy, getattr(policy, "inner", None)):
        if o is not None and getattr(o, "obs_version", None) is not None:
            ov = getattr(o, "obs_version")
            break
    if ov is None:
        ov = md.get("obs_version")
    if isinstance(ov, str):
        ov = ov.strip().lower().lstrip("v")
    try:
        return None if ov is None or ov == "" or isinstance(ov, bool) else int(ov)
    except (TypeError, ValueError):
        return None


def policy_task_info(policy) -> dict:
    """The one place the runner and the UI read what a policy expects (plan-track.md; audit mm3), by the same rules
    as ``runtime.mlp.MLPPolicy``:
      * task = ``policy.task`` when the policy has one (MLPPolicy: metadata "task", default "track" for obs v3 and
        "fly_to" for v1/v2), else metadata "task", else "track" for obs v3 or a TrackingExpert, else "fly_to";
      * velocity_aware = an explicit ``accepts_target_vel`` attribute, else task == "track";
      * max_target_speed = metadata ``max_target_speed`` (None if absent or not a positive number);
      * problems (the runner REFUSES to fly them, --allow-metadata-mismatch does not override): obs v3 with a task
        other than "track", obs v3 without max_target_speed (its velocity clamp would be off), obs v1/v2 labelled
        "track" (it cannot see the marker velocity; its fallback would be the wrong expert).
    Returns {task, obs_version, velocity_aware, max_target_speed, problems}."""
    if policy is None:
        return {"task": None, "obs_version": None, "velocity_aware": False, "max_target_speed": None, "problems": []}
    try:
        md = policy_metadata(policy)[0] or {}
    except Exception:
        md = {}
    ov = _obs_version(policy, md)
    task = None
    for o in (policy, getattr(policy, "inner", None)):
        t = getattr(o, "task", None) if o is not None else None
        if isinstance(t, str) and t:
            task = t
            break
    if task is None and isinstance(md.get("task"), str) and md.get("task"):
        task = md["task"]
    if task is None:
        task = "track" if (ov == 3 or _is_tracking_expert(policy)) else "fly_to"
    explicit = getattr(policy, "accepts_target_vel", None)
    aware = bool(explicit) if explicit is not None else task == "track"
    mts = md.get("max_target_speed")
    try:
        mts = float(mts) if mts is not None and not isinstance(mts, bool) else None
        if mts is not None and not (math.isfinite(mts) and mts > 0):
            mts = None
    except (TypeError, ValueError):
        mts = None
    problems = []
    if ov == 3 and task != "track":
        problems.append(f"policy has obs_version 3 (marker-velocity inputs) but task {task!r}: inconsistent metadata")
    if ov in (1, 2) and task == "track":
        problems.append(f"policy has obs_version {ov} (no marker-velocity input) but task 'track': inconsistent "
                        "metadata")
    if ov == 3 and mts is None:
        problems.append("obs_version 3 policy without metadata max_target_speed: its marker-velocity clamp "
                        "(plan-track.md A2) would be off")
    return {"task": task, "obs_version": ov, "velocity_aware": aware, "max_target_speed": mts, "problems": problems}


def target_velocity_aware(obj) -> bool:
    """True if ``obj.act`` wants (N, 6) targets (position + velocity): ``policy_task_info(obj)["velocity_aware"]``
    (an explicit ``accepts_target_vel``, else task "track": MLP #2, a TrackingExpert). Everything else (MLP #1,
    PositionExpert, user callables) gets positions."""
    return bool(policy_task_info(obj)["velocity_aware"])


def split_target(target, n: int):
    """(N, 3) or (N, 6) target -> (full (N, 3|6), positions (N, 3), velocities (N, 3); zeros for (N, 3)). Decided by
    the SHAPE (audit mm6): a 2-D (n, 3) or (n, 6) array; for n = 1 also a 1-D (3,) or (6,). Anything else (e.g. one
    (6,) row for n = 2, which could be 2 positions or 1 position + velocity) raises ValueError."""
    a = np.asarray(target, float)
    if a.ndim == 1 and n == 1 and a.shape[0] in (3, 6):
        a = a[None]
    if a.ndim != 2 or a.shape[0] != n or a.shape[1] not in (3, 6):
        raise ValueError(f"targets must be ({n}, 3) or ({n}, 6) [x, y, z(, vx, vy, vz)], got shape {a.shape}")
    if a.shape[1] == 6:
        return a, a[:, :3], a[:, 3:6]
    return a, a, np.zeros((n, 3))


# ------------------------------------------------------------------------------------------------ policy metadata
def policy_metadata(policy) -> tuple:
    """(metadata dict, source). Empty dict = missing."""
    md = getattr(policy, "metadata", None)
    if isinstance(md, dict) and md:
        return dict(md), "policy.metadata"
    path = getattr(policy, "path", None)
    if path and str(path).endswith(".npz") and Path(path).exists():
        try:
            with np.load(path, allow_pickle=False) as z:
                if "metadata_json" in z.files:
                    return json.loads(str(np.asarray(z["metadata_json"]))), "npz metadata_json"
        except Exception:
            pass
    for ctl in (policy, getattr(policy, "expert", None)):           # non-learned controllers
        if ctl is None:
            continue
        cm = getattr(ctl, "metadata", None)
        if ctl is not policy and isinstance(cm, dict) and cm:
            hz = getattr(policy, "hz", None)
            return ({**cm, "cmd_hz": hz} if hz is not None else dict(cm)), f"{type(ctl).__name__}.metadata"
        if isinstance(getattr(ctl, "firmware", None), str) and (hasattr(ctl, "hz") or hasattr(policy, "hz")):
            hz = getattr(policy, "hz", None) if hasattr(policy, "hz") else ctl.hz
            return {"firmware": ctl.firmware, "cmd_hz": float(hz)}, f"{type(ctl).__name__} attributes (controller)"
    return {}, "missing"


def _fw_of(md):
    fw = md.get("firmware") if md else None
    if isinstance(fw, dict):
        fw = fw.get("version")
    return fw if isinstance(fw, str) and fw else None


def metadata_problems(md: dict, rate_hz: float, expect_firmware: str | None = None) -> list:
    """Reasons a policy with metadata ``md`` must not fly at ``rate_hz`` on ``expect_firmware`` (empty = ok)."""
    from cfsim.deploy import sim_firmware_for_tag
    out = []
    if not md:
        return ["policy has no training metadata (firmware, cmd_hz): it cannot be checked against this flight"]
    fw = _fw_of(md)
    if fw is None:
        out.append("policy metadata has no firmware")
    elif expect_firmware is not None:
        try:
            same = sim_firmware_for_tag(fw) == sim_firmware_for_tag(expect_firmware)
        except ValueError as e:
            same, fw = False, f"{fw} ({e})"
        if not same:
            out.append(f"policy trained for firmware {fw}, flight expects {expect_firmware}")
    hz = md.get("cmd_hz")
    if hz is None:
        out.append("policy metadata has no cmd_hz")
    elif abs(float(hz) - float(rate_hz)) > 1e-6:
        out.append(f"policy trained at {float(hz):g} Hz, flight runs at --rate {float(rate_hz):g} Hz")
    return out


def policy_firmware(policy) -> tuple:
    """(firmware, source) the policy was trained for."""
    md, src = policy_metadata(policy)
    fw = _fw_of(md)
    if fw:
        return fw, src
    fw = getattr(policy, "firmware", None)
    if isinstance(fw, str) and fw:
        return fw, "policy.firmware"
    meta = getattr(policy, "meta", None) or {}
    for k in ("firmware", "sim_firmware"):
        if isinstance(meta.get(k), str):
            return meta[k], f"policy.meta[{k!r}]"
        if isinstance(meta.get(k), dict) and "version" in meta[k]:
            return meta[k]["version"], f"policy.meta[{k!r}]['version']"
    return DEFAULT_FIRMWARE, "assumed (plan-mlp.md: trained with CFEnv(firmware='2026.08'); not in model metadata)"


def update_metadata(flight_dir, **kv):
    """Merge keys into ``<flight_dir>/meta.json`` (e.g. update_metadata(d, calib={"measured": ...}))."""
    p = Path(flight_dir) / "meta.json"
    meta = json.loads(p.read_text()) if p.exists() else {}
    meta.update(_jsonify(kv))
    p.write_text(json.dumps(meta, indent=1))
    return meta


def _jsonify(o):
    if isinstance(o, dict):
        return {str(k): _jsonify(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonify(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonify(o.tolist())
    if isinstance(o, (np.floating,)):
        o = float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, Path):
        return str(o)
    return o


def _pct(x, qs=(50, 95, 99, 100)):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {f"p{q}": None for q in qs}
    return {f"p{q}": float(np.percentile(x, q)) for q in qs}


def _sup(L, newer_than=None):
    """supervisor.info of link L (int) if available and received after ``newer_than``; else None."""
    f = getattr(L, "supervisor_info", None)
    if f is None:
        return None
    try:
        v = f()
    except Exception:
        return None
    if v is None:
        return None
    val, t_rx = v
    if newer_than is not None and t_rx < newer_than:
        return None
    return int(val)


class FlightRunner:
    def __init__(self, links, policy, targets, *, rate_hz: float = 100.0, safety: SafetyConfig | None = None,
                 room: RoomConfig | None = None, takeoff_xy=None, clock=None, name: str = "flight",
                 out_dir="flights", takeoff: str = "hl", takeoff_height: float = 0.4, takeoff_duration: float = 2.0,
                 settle_s: float = 1.0, land_duration: float | None = None, land_cutoff: float | None = None,
                 flight_time_s: float = 12.0,
                 fallback="expert", metadata: dict | None = None, kill_switch=None, preflight: bool = True,
                 reset_estimator: bool = True, expect_firmware: str | None = None, verbose: bool = False,
                 tail_s: float = 0.5, stop_repeat_s: float = 1.0, switch_interval: float | None = 0.0005,
                 allow_metadata_mismatch: bool = False):
        self.links = list(links)
        self.n = len(self.links)
        if self.n < 1:
            raise ValueError("need at least one link")
        self.policy = policy
        self.targets = targets
        self.rate_hz = float(rate_hz)
        self.dt = 1.0 / self.rate_hz
        self.clock = clock or getattr(self.links[0], "clock", None) or MonotonicClock()
        if takeoff not in ("hl", "policy"):
            raise ValueError("takeoff must be 'hl' or 'policy'")
        self.takeoff = takeoff
        self.takeoff_height = float(takeoff_height)
        self.takeoff_duration = float(takeoff_duration)
        self.settle_s = float(settle_s)
        self.flight_time_s = float(flight_time_s)
        self.name = name
        self.out_dir = Path(out_dir)
        self.metadata = dict(metadata or {})
        self.kill = kill_switch or KillSwitch()
        self.do_preflight = preflight
        self.do_reset_estimator = reset_estimator
        self.verbose = verbose
        self.tail_s = tail_s
        self.stop_repeat_s = stop_repeat_s
        # GIL hand-off interval while flying: the default 5 ms lets any Python thread doing CPU work (cflib's
        # packet handling, logging, a plot) delay the control loop by 10-50 ms; 0.5 ms keeps lateness p99 < 2 ms
        # even with 2 spinning threads (docs/deploy.md "Loop timing", measured with deploy.budget --load hog).
        self.switch_interval = switch_interval
        self.allow_metadata_mismatch = bool(allow_metadata_mismatch)
        self._expect_arg = expect_firmware
        self.policy_md, self.policy_md_source = policy_metadata(policy)
        fw, src = policy_firmware(policy)
        self.expect_firmware = expect_firmware or fw
        self.firmware_source = "argument" if expect_firmware else src
        self.policy_meta_record = None
        # fallback
        self.task_info = policy_task_info(policy)                # task / obs_version / velocity awareness (mm3)
        if fallback == "expert":
            if self.task_info["task"] == "track":                # MLP #2: its own teacher (plan-track.md contract 6)
                from runtime.expert import TrackingExpert
                fallback = TrackingExpert(self.n, hz=self.rate_hz)
            else:                                              # MLP #1 / expert: unchanged
                from runtime.expert import PositionExpert
                fallback = PositionExpert(self.n, hz=self.rate_hz)
        self.fallback = fallback
        # per-drone expert thrust_base for real drones (deploy/drones.json; MLP shadow experts are never touched)
        from .drones import apply_thrust_base, drone_config, flying_experts
        self.drone_config = drone_config([getattr(L, "uri", "") for L in self.links])
        self._experts_tuned = flying_experts(policy, fallback)
        if any(c["address"] for c in self.drone_config):
            apply_thrust_base(self._experts_tuned, self.drone_config)
        self._policy_vel = bool(self.task_info["velocity_aware"])
        self._fallback_vel = target_velocity_aware(fallback)
        # safety
        self.room = room or RoomConfig()
        if takeoff_xy is None:
            takeoff_xy = np.column_stack([np.zeros(self.n), (np.arange(self.n) - (self.n - 1) / 2) * 1.0])
        self.takeoff_xy = np.asarray(takeoff_xy, float).reshape(self.n, 2)
        if safety is None:
            lo, hi = self.room.fence_for(self.takeoff_xy)
            safety = SafetyConfig(fence_lo=lo, fence_hi=hi, takeoff_xy=self.takeoff_xy)
        self.safety = safety
        self.monitor = SafetyMonitor(self.safety, self.n)
        self.land_duration = float(land_duration) if land_duration else None
        # land_cutoff: HL-land to this height, then motors off (the drone drops the rest). Skips the last few cm
        # where ground effect pushes the drone sideways and the Flow deck (min range ~0.1 m) cannot see it.
        if land_cutoff is not None and not (LAND_CUTOFF_MIN <= float(land_cutoff) <= LAND_CUTOFF_MAX):
            raise ValueError(f"land_cutoff must be within [{LAND_CUTOFF_MIN}, {LAND_CUTOFF_MAX}] m (got {land_cutoff})")
        self.land_cutoff = float(land_cutoff) if land_cutoff is not None else None
        self.events: list[dict] = []
        self.preflight_results = []
        self.offset_ground = np.full(self.n, np.inf)
        self._estop_lock = threading.Lock()
        self._estop_threads = {}
        self.estop_sent_t = [[] for _ in range(self.n)]      # clock times each e-stop call RETURNED, per link
        self.kill_dispatch = None                            # (clock time, reason, thread) of the direct kill path
        self._manual_land_done = False                       # a land request (key 'l') is acted on once
        self._async_errors = []

    # ------------------------------------------------------------------------------------------------ helpers
    def _log(self, msg):
        if self.verbose:
            print(f"[{self.clock.now():8.3f}] {msg}", flush=True)

    def _event(self, t, drone, kind, action, reason):
        ev = {"t": float(t), "drone": int(drone), "kind": kind, "action": action, "reason": reason}
        self.events.append(ev)
        self._log(f"EVENT drone {drone} {kind} -> {action}: {reason}")

    def _land_time(self, z):
        if self.land_duration:
            return self.land_duration
        z = 0.5 if not math.isfinite(z) else max(z, 0.1)
        return float(np.clip(z / 0.25, 2.0, 8.0))          # ~0.25 m/s descent

    def _wait(self, dt):
        t_end = self.clock.now() + dt
        while self.clock.now() < t_end - 1e-9:
            self.clock.sleep_until(min(t_end, self.clock.now() + 0.01))

    # ------------------------------------------------------------------------------------------------ prepare
    def static_checks(self) -> list:
        """Everything that can be checked without a radio: policy metadata (M4) and geometry (B1).
        Returns the list of problems (also stored); ``_prepare`` refuses to fly on any."""
        problems = []
        probs = metadata_problems(self.policy_md, self.rate_hz, self._expect_arg)
        if probs and self.allow_metadata_mismatch:
            decision = "fly anyway (allow_metadata_mismatch / --allow-metadata-mismatch)"
        else:
            decision = "refuse" if probs else "ok"
        self.policy_meta_record = {"metadata": self.policy_md, "source": self.policy_md_source, "problems": probs,
                                   "decision": decision, "rate_hz": self.rate_hz,
                                   "expect_firmware": self.expect_firmware, "firmware_source": self.firmware_source,
                                   "task_info": self.task_info}
        if probs:
            self._event(self.clock.now(), -1, "info", "metadata", f"{decision}: " + "; ".join(probs))
            if not self.allow_metadata_mismatch:
                problems.append("policy metadata: " + "; ".join(probs) + " (source: " + self.policy_md_source +
                                "). Pass --allow-metadata-mismatch to fly anyway.")
        if self.task_info["problems"]:                           # never overridable (audit mm3)
            problems.append("policy task / inputs: " + "; ".join(self.task_info["problems"]) +
                            " (fix the model file's metadata)")
        lo, hi = self.safety.fence_lo, self.safety.fence_hi
        clear = takeoff_clearance(lo, hi)
        bad = np.flatnonzero(clear < TAKEOFF_CLEARANCE_M)
        if bad.size:
            problems.append(
                "takeoff point too close to (or outside) its own geofence for drones "
                f"{bad.tolist()}: clearance {np.round(clear[bad], 2).tolist()} m < {TAKEOFF_CLEARANCE_M} m. Room x "
                f"{list(self.room.x)} y {list(self.room.y)}, --margin {self.room.margin_xy} m, --takeoff-xy "
                f"{self.takeoff_xy.tolist()} -> fence lo {np.round(lo, 2).tolist()} hi {np.round(hi, 2).tolist()} "
                "(takeoff frames). Use a smaller --margin (>= 0.5) or move the drones: each needs margin + 0.3 m "
                "to every wall.")
        pts = self.targets.points(self.n) if hasattr(self.targets, "points") else None
        if pts is not None:
            pts = np.asarray(pts, float)[..., :3]                 # (K, n, 3|6): positions only
            out = np.any((pts < lo[None]) | (pts > hi[None]), axis=(0, 2))
            if out.any():
                problems.append(f"targets outside the geofence for drones {np.flatnonzero(out).tolist()}: "
                                f"fence lo {np.round(lo, 2).tolist()} hi {np.round(hi, 2).tolist()}")
            else:
                near = np.min(np.minimum(pts[..., :2] - lo[None, :, :2], hi[None, :, :2] - pts[..., :2]))
                if near < 0.2:
                    self._event(self.clock.now(), -1, "info", "geometry",
                                f"a target is only {near:.2f} m from the fence: overshoot may trigger it")
        if self.takeoff == "hl" and np.any(self.takeoff_height > hi[:, 2]):
            problems.append("takeoff height above the geofence ceiling")
        return problems

    def _prepare(self):
        problems = self.static_checks()
        if problems:
            raise PreflightError("refusing to fly:\n  " + "\n  ".join(problems))
        for L in self.links:
            try:
                L.connect()
            except Exception as e:
                raise PreflightError(f"could not connect to {L.name} ({L.uri}): {e!r}") from e
        if self.do_preflight:
            bad = []
            for L in self.links:
                r = L.preflight(expect_firmware=self.expect_firmware)
                self.preflight_results.append({"name": L.name, "uri": L.uri, **r})
                if not r["ok"]:
                    fails = [c for c in r["checks"] if not c["ok"] and c["severity"] == "error"]
                    bad.append(f"{L.name} ({L.uri}): " + "; ".join(f"{c['name']}: {c['msg']}" for c in fails))
            if bad:
                raise PreflightError("preflight failed -> refusing to fly:\n  " + "\n  ".join(bad))
            self._compare_sample_age()
        if self.do_reset_estimator:
            if getattr(self.clock, "realtime", False) and self.n > 1 and not hasattr(self.links[0], "world"):
                res = [None] * self.n
                ths = [threading.Thread(target=lambda i=i: res.__setitem__(i, self.links[i].reset_estimator()))
                       for i in range(self.n)]
                [th.start() for th in ths]
                [th.join() for th in ths]
            else:
                res = [L.reset_estimator() for L in self.links]
            if not all(res):
                raise PreflightError(f"Kalman estimator did not converge: {res}")
        t_end = self.clock.now() + 2.0
        while self.clock.now() < t_end:
            if all(L.latest_sample() is not None for L in self.links):
                break
            self.clock.sleep_until(self.clock.now() + 0.01)
        else:
            raise PreflightError("no telemetry from " + ", ".join(L.name for L in self.links
                                                                  if L.latest_sample() is None))
        for i, L in enumerate(self.links):
            L.drain_samples()
            tel = getattr(L, "tel", None)
            if tel is not None and hasattr(tel, "freeze_ground"):
                self.offset_ground[i] = tel.freeze_ground()
        self._wait_can_fly()

    def _compare_sample_age(self):
        """Warn (event) if the measured sample age exceeds what a learned policy was trained with (audit m1)."""
        tr = (self.policy_md or {}).get("train_sample_age_ms")
        if not isinstance(tr, dict) or tr.get("p95") is None:
            return
        for r in self.preflight_results:
            sa = (r.get("readings") or {}).get("sample_age_ms")
            if sa and sa.get("p50") is not None and sa["p50"] > float(tr["p95"]):
                self._event(self.clock.now(), -1, "info", "sample_age",
                            f"{r['name']}: sample age p50 {sa['p50']:.1f} ms > training p95 {tr['p95']} ms: "
                            "consider flying the expert")

    def _wait_can_fly(self):
        """takeoff2/land2 return EBUSY (no reply) while the supervisor is not can-fly (crtp_commander_high_level.c
        L511-516); with auto-arming that is ~120 ms every 30 s (audit-deploy m2). Wait for can-fly on every drone."""
        t_end = self.clock.now() + CAN_FLY_WAIT_S
        while True:
            bad = []
            for i, L in enumerate(self.links):
                v = _sup(L)
                if v is not None and not (v >> CAN_FLY_BIT) & 1:
                    bad.append(i)
            if not bad:
                return
            if self.clock.now() >= t_end:
                raise PreflightError(f"supervisor not ready to fly (supervisor.info bit 3 clear) for drones {bad} "
                                     f"after {CAN_FLY_WAIT_S} s: check it is upright and not locked, reboot")
            self.clock.sleep_until(self.clock.now() + 0.01)

    # ------------------------------------------------------------------------------------------------ actions
    def _do(self, i, fn, *args):
        L = self.links[i]
        try:
            getattr(L, fn)(*args)
            return True
        except Exception as e:                                  # link errors must not kill the loop
            self._event(self.clock.now(), i, "link_error", "none", f"{fn}{args}: {e!r}")
            return False

    def _land(self, i, t, z):
        ph = self.phase[i]
        if ph in (HL_LAND, STOPPED, ESTOPPED, LANDED, IDLE, LOST):
            return
        d = self._land_time(z)
        # cutoff only when clearly above it (a drone already that low lands normally to 0)
        h = self.land_cutoff if (self.land_cutoff is not None and math.isfinite(z)
                                 and z > self.land_cutoff + 0.05) else 0.0
        # land FIRST (planner plans from the current estimate), THEN relax the priority (commander.c L93-98)
        self._do(i, "hl_land", d, h)
        self.land_h[i] = h
        self._do(i, "notify_setpoint_stop")
        self.phase[i] = HL_LAND
        self.t_phase[i] = t
        self.land_dur[i] = d

    def _stop(self, i, t):
        if self.phase[i] in (STOPPED, ESTOPPED, LOST):
            return
        self._do(i, "send_stop")
        self.phase[i] = STOPPED
        self.t_phase[i] = t

    # e-stop: one thread per link, so a dead link (cflib send blocked up to ~0.5 s) never delays the others
    def _estop_send(self, i):
        try:
            self.links[i].emergency_stop()
            self.estop_sent_t[i].append(self.clock.now())
        except Exception as e:
            self._async_errors.append((i, "emergency_stop", repr(e)))

    def _dispatch_estop(self, idx, join_s=ESTOP_JOIN_S):
        """Start one e-stop thread per link in ``idx`` (skipping a link whose previous e-stop is still blocked),
        then wait at most ``join_s`` for all of them together."""
        started, waits = [], []
        with self._estop_lock:
            for i in idx:
                th = self._estop_threads.get(i)
                if th is not None and th.is_alive():
                    waits.append(th)                            # previous e-stop to this link still running
                    continue
                th = threading.Thread(target=self._estop_send, args=(i,), daemon=True, name=f"estop-{i}")
                self._estop_threads[i] = th
                th.start()
                started.append(th)
        if join_s:
            t_end = time.perf_counter() + join_s
            for th in started + waits:
                th.join(max(0.0, t_end - time.perf_counter()))
        return started

    def _on_kill(self, reason):
        """Kill-switch callback, runs in the thread that triggered (keyboard reader, Ctrl-C handler, tests)."""
        if self.kill_dispatch is None:
            self.kill_dispatch = (self.clock.now(), reason)
        self._dispatch_estop(range(self.n), join_s=0.0)

    def _estop(self, i, t):
        if self.phase[i] == ESTOPPED:
            return
        self.phase[i] = ESTOPPED
        self.t_phase[i] = t
        self._dispatch_estop([i])

    def _apply(self, trig: Trigger, logs):
        i, t = trig.drone, trig.t
        ph = self.phase[i]
        act = trig.action
        if ph == HL_TAKEOFF and act == HOLD:
            act = LAND                                     # HL commander flies on-board; nothing to hold
        if ph == HL_LAND and act in (LAND, HOLD):
            act = "none (already landing)"
        if ph in (STOPPED, ESTOPPED, LANDED, IDLE, LOST) and act != ESTOP:
            act = "none (" + PHASES[ph] + ")"
        self._event(t, i, trig.kind, act, trig.reason)
        if act == ESTOP:
            self._estop(i, t)
        elif act == STOP:
            self._stop(i, t)
        elif act == LAND:
            self._land(i, t, logs[i, 2])
        elif act == HOLD:
            self.phase[i] = HOLD_LEVEL
            self.t_phase[i] = t
        else:
            return
        if act in (ESTOP, STOP, LAND, HOLD) and self.safety.land_all_on_trigger and trig.kind != "kill":
            self._land_peers(i, t, logs, trig.kind)

    def _land_peers(self, i, t, logs, why):
        for j in range(self.n):
            if j != i and self.phase[j] in (HL_TAKEOFF, POLICY, HOLD_LEVEL):
                self._event(t, j, "peer", LAND, f"drone {i} {why}")
                self._land(j, t, logs[j, 2])

    def _estop_all(self, reason):
        t = self.clock.now()
        todo = []
        for i in range(self.n):
            if self.phase[i] != ESTOPPED:
                self._event(t, i, "kill", ESTOP, reason)
                self.phase[i] = ESTOPPED
                self.t_phase[i] = t
                todo.append(i)
        self._dispatch_estop(todo)

    # ------------------------------------------------------------------------------------------------ main loop
    def run(self) -> FlightResult:
        self.t_created = _dt.datetime.now()
        n = self.n
        self.phase = [IDLE] * n
        self.t_phase = np.zeros(n)
        self.land_dur = np.zeros(n)
        self.land_h = np.zeros(n)                       # HL land target height per drone (0 or land_cutoff)
        self.t_cut = np.full(n, np.nan)                 # when the motors were cut at the end of a landing
        self.rows = {k: [] for k in ("t", "lateness", "policy_dt", "log", "t_rx", "t_fw", "age", "sample_age",
                                     "target", "target_vel", "action", "cmd", "phase", "send_dt", "send_busy",
                                     "sample_age_ground", "transit_excess")}
        self.tel = [[] for _ in range(n)]
        self.error = None
        import gc
        import sys
        old_si = sys.getswitchinterval()
        if self.switch_interval:
            sys.setswitchinterval(self.switch_interval)
        # A full (gen-2) GC with a large heap stalls the loop for ~60 ms (6 missed ticks; measured in the full test
        # suite, plan-ui.md "Findings - backend fix round 1"). Collect once before flying, then move every existing
        # object to the permanent generation so in-flight collections only scan objects made during the flight.
        gc.collect()
        gc.freeze()
        try:
            return self._run()
        finally:
            gc.unfreeze()
            sys.setswitchinterval(old_si)
            if hasattr(self.kill, "remove_callback"):
                self.kill.remove_callback(self._on_kill)

    def _run(self) -> FlightResult:
        n = self.n
        try:
            self._prepare()
        except PreflightError as e:
            self.error = str(e)
            self._write(aborted=str(e))
            raise
        if hasattr(self.kill, "add_callback"):
            self.kill.add_callback(self._on_kill)                 # from here on a kill e-stops directly
        try:
            self._loop()
        except KeyboardInterrupt:
            self._on_kill("Ctrl-C")
            self._estop_all("Ctrl-C")
            self._tail_estop()
        except Exception as e:                                         # code bug: land what flies, then re-raise
            self.error = repr(e)
            t = self.clock.now()
            for i in range(n):
                if self.phase[i] in (HL_TAKEOFF, POLICY, HOLD_LEVEL):
                    self._event(t, i, "link_error", LAND, f"runner exception {e!r}")
                    self._land(i, t, float("nan"))
            self._write()
            self.kill.close()
            raise
        self.kill.close()
        return self._write()

    def _tail_estop(self):
        for _ in range(5):
            self._dispatch_estop(range(self.n))
            self.clock.sleep_until(self.clock.now() + self.dt)

    def _collect_tel(self):
        for i, L in enumerate(self.links):
            self.tel[i].extend(L.drain_samples())

    def _check_links(self, t, logs):
        """Link-level events: lost links (peer lands now), sender errors, slow sends."""
        while self._async_errors:
            j, kind, err = self._async_errors.pop(0)
            self._event(t, j, "link_error", "none", f"{kind}: {err}")
        for i, L in enumerate(self.links):
            for (tt, kind, err) in (L.pop_send_errors() if hasattr(L, "pop_send_errors") else []):
                self._event(t, i, "link_error", "none", f"{kind} (sender thread): {err}")
            lost = getattr(L, "lost", None)
            if lost and not self._lost_seen[i]:
                self._lost_seen[i] = True
                ph = self.phase[i]
                self._event(t, i, "link_lost", "none (unreachable)",
                            f"link lost ({lost[1]}) in phase {PHASES[ph]}: without setpoints the firmware levels "
                            "out at 0.5 s and locks (motors off) at 2 s; an HL land already in progress continues")
                if ph in AIRBORNE:
                    self.phase[i] = LOST
                    self.t_phase[i] = t
                if self.safety.land_all_on_trigger:
                    self._land_peers(i, t, logs, "link lost")
            busy = L.send_busy_s() if hasattr(L, "send_busy_s") else 0.0
            if busy > SEND_SLOW_S and not self._slow_now[i]:
                self._slow_now[i] = True
                if self._slow_count[i] < 20:
                    self._event(t, i, "link_slow", "none", f"a send has been blocking {busy * 1e3:.0f} ms (> "
                                                           f"{SEND_SLOW_S * 1e3:.0f} ms): radio not ACKing?")
                self._slow_count[i] += 1
            elif busy <= SEND_SLOW_S:
                self._slow_now[i] = False
            self._busy[i] = busy

    def _takeoff_checks(self, t, logs):
        """m2: re-send an HL takeoff the firmware silently rejected (no active trajectory after TAKEOFF_CHECK_S)."""
        for i, L in enumerate(self.links):
            if self.phase[i] != HL_TAKEOFF or self._to_checked[i] or t - self._to_sent[i] < TAKEOFF_CHECK_S:
                continue
            v = _sup(L, newer_than=self._to_sent[i] + 0.12)
            if v is None:
                if t - self._to_sent[i] > 2 * TAKEOFF_CHECK_S + 0.3:
                    self._to_checked[i] = True                      # no status block: cannot check
                continue
            self._to_checked[i] = True
            if not (v >> HL_ACTIVE_BIT) & 1:
                if self._to_resent[i]:
                    continue
                self._to_resent[i] = True
                self._to_checked[i] = False
                self._event(t, i, "info", "hl_takeoff", f"HL takeoff not active (supervisor.info {v:#06x}, can_fly "
                                                        f"{(v >> CAN_FLY_BIT) & 1}): re-sent")
                self._do(i, "hl_takeoff", self.takeoff_height, self.takeoff_duration)
                self._to_sent[i] = t
                self.t_phase[i] = t
                self.t_takeoff[i] = t

    def _loop(self):
        n, dt, clk = self.n, self.dt, self.clock
        t_pol0 = None
        self.t_takeoff = np.full(n, np.nan)
        hold_thrust = np.full(n, 40000.0)
        fb_mode = np.zeros(n, bool)
        estop_sends = np.zeros(n, int)
        self._lost_seen = np.zeros(n, bool)
        self._slow_now = np.zeros(n, bool)
        self._slow_count = np.zeros(n, int)
        self._busy = np.zeros(n)
        self._to_sent = np.full(n, np.nan)
        self._to_checked = np.zeros(n, bool)
        self._to_resent = np.zeros(n, bool)
        self.overruns = 0
        t0 = clk.now()
        reason = self.kill.poll(t0)
        if reason:                                           # killed before takeoff: e-stop, send nothing else
            self._estop_all(reason)
        else:
            for i in range(n):
                self._do(i, "send_unlock")                   # crtp_commander_rpyt.c L125-136
        if self.takeoff == "hl" and not reason:
            for i in range(n):
                self._do(i, "notify_setpoint_stop")          # give the HL commander the priority back
                self._do(i, "hl_takeoff", self.takeoff_height, self.takeoff_duration)
                self.phase[i] = HL_TAKEOFF
                self.t_phase[i] = t0
                self.t_takeoff[i] = t0
                self._to_sent[i] = t0
            self._event(t0, -1, "info", "hl_takeoff", f"HL takeoff to {self.takeoff_height} m in "
                                                       f"{self.takeoff_duration} s")
        k = 0
        t_end_seen = None
        h = self.takeoff_height
        while True:
            k += 1
            t_sched = t0 + k * dt
            late = clk.sleep_until(t_sched)
            if late > dt:                                     # missed whole periods: skip, do not burst
                skip = int(late // dt)
                self.overruns += skip
                k += skip
            t = clk.now()
            reason = self.kill.poll(t)
            if reason and any(p != ESTOPPED for p in self.phase):
                self._estop_all(reason)
            logs = np.full((n, LOG_DIM), np.nan)
            t_rx = np.full(n, -np.inf)
            t_fw = np.full(n, np.nan)
            s_age = np.full(n, np.inf)
            for i, L in enumerate(self.links):
                s = L.latest_sample()
                if s is not None:
                    logs[i] = s.log
                    t_rx[i] = s.t_rx
                    t_fw[i] = s.t_fw
                    s_age[i] = L.sample_age(t) if hasattr(L, "sample_age") else np.inf
            ages = t - t_rx
            with np.errstate(invalid="ignore"):
                sa_ground = np.where(np.isfinite(self.offset_ground), t - (t_fw + self.offset_ground), np.nan)
                transit_x = np.where(np.isfinite(self.offset_ground), (t_rx - t_fw) - self.offset_ground, np.nan)
            self._check_links(t, logs)
            if self.takeoff == "hl":
                self._takeoff_checks(t, logs)
            # ---- time-based phase transitions
            if self.takeoff == "hl" and t_pol0 is None and all(
                    p != HL_TAKEOFF or t - self.t_phase[i] >= self.takeoff_duration + self.settle_s
                    for i, p in enumerate(self.phase)):
                t_pol0 = t
                start = [i for i in range(n) if self.phase[i] == HL_TAKEOFF]
                failed = [i for i in start if not (logs[i, 2] > HANDOVER_MIN_Z_FRAC * h
                                                    and abs(logs[i, 5]) < HANDOVER_MAX_VZ)]
                start = [i for i in start if i not in failed]
                for i in start:
                    self.phase[i] = POLICY
                    self.t_phase[i] = t
                if start:
                    self._reset_policies(start)
                    self._event(t, -1, "info", "policy", f"handover to the policy for drones {start}")
                for i in failed:
                    self._apply(Trigger(t, i, "takeoff", LAND, f"HL takeoff not reached at handover: z "
                                        f"{logs[i, 2]:.2f} m (need > {HANDOVER_MIN_Z_FRAC * h:.2f}), vz "
                                        f"{logs[i, 5]:.2f} m/s (need |vz| < {HANDOVER_MAX_VZ})"), logs)
            if self.takeoff == "policy" and t_pol0 is None and all(p == IDLE for p in self.phase):
                t_pol0 = t
                for i in range(n):
                    self.phase[i] = POLICY
                    self.t_phase[i] = t
                    self.t_takeoff[i] = t
                self._reset_policies(list(range(n)))
                self._event(t, -1, "info", "policy", "policy takeoff from the floor")
            fin = getattr(self.policy, "finished", None)            # optional: policy says it is done
            fin = np.zeros(n, bool) if fin is None else np.broadcast_to(np.asarray(fin, bool), (n,))
            for i in range(n):
                if self.phase[i] == POLICY and t_pol0 is not None and t - t_pol0 >= self.flight_time_s:
                    self._event(t, i, "info", LAND, f"end of flight ({self.flight_time_s} s)")
                    self._land(i, t, logs[i, 2])
                elif self.phase[i] == POLICY and fin[i]:
                    self._event(t, i, "info", LAND, "policy finished")
                    self._land(i, t, logs[i, 2])
                elif self.phase[i] == HOLD_LEVEL and t - self.t_phase[i] >= self.safety.stale_hold_s:
                    why = (f"telemetry still stale after {self.safety.stale_hold_s} s of hold-level"
                           if ages[i] > self.safety.stale_s else "hold-level period over")
                    self._event(t, i, "stale", LAND, why)
                    self._land(i, t, logs[i, 2])
                elif (self.phase[i] == HL_LAND and self.land_h[i] > 0
                      and (t - self.t_phase[i] >= self.land_dur[i] + LAND_CUTOFF_LAG_S         # trajectory over
                           or (t - self.t_phase[i] >= 0.5 * self.land_dur[i]                 # or measured at the
                               and math.isfinite(logs[i, 2]) and logs[i, 2] <= self.land_h[i] + 0.01))):  # height
                    self._event(t, i, "info", "land_cutoff", f"motors off at {self.land_h[i]:.2f} m "
                                f"(estimate z {logs[i, 2]:.2f} m)")
                    self._do(i, "send_stop")
                    self.t_cut[i] = t
                    self.phase[i] = LANDED
                    self.t_phase[i] = t
                elif self.phase[i] == HL_LAND and t - self.t_phase[i] >= self.land_dur[i] + 0.5:
                    self.phase[i] = LANDED
                    self.t_phase[i] = t
            # ---- manual gentle landing (keyboard 'l', or KillSwitch.request_land): HL land every airborne drone
            land_req = getattr(self.kill, "land_requested", None)
            land_req = land_req() if callable(land_req) else None
            if land_req and not self._manual_land_done:
                self._manual_land_done = True
                for i in range(n):
                    if self.phase[i] in AIRBORNE and self.phase[i] != HL_LAND:
                        self._event(t, i, "manual_land", LAND, land_req)
                        self._land(i, t, logs[i, 2])
            # ---- safety
            airborne = np.array([p in AIRBORNE for p in self.phase])
            monitored = np.array([p in AIRBORNE for p in self.phase])
            t_air = t - self.t_takeoff
            for trig in self.monitor.check(t, logs, ages, airborne, np.nan_to_num(t_air, nan=0.0), monitored,
                                           sample_ages=sa_ground, transit_excess=transit_x):
                self._apply(trig, logs)
            # ---- policy
            action = np.full((n, 4), np.nan)
            target = np.full((n, 3), np.nan)
            target_vel = np.full((n, 3), np.nan)
            pol_dt = np.nan
            fb = np.full((n, 4), np.nan)
            if t_pol0 is not None and any(p == POLICY for p in self.phase):
                full, target, target_vel = split_target(self.targets(t - t_pol0, logs), n)
                tp = time.perf_counter()
                with np.errstate(all="ignore"):
                    action = np.asarray(self.policy.act(logs, full if self._policy_vel else target),
                                        float).reshape(n, 4)
                    fb = (np.asarray(self.fallback.act(logs, full if self._fallback_vel else target),
                                     float).reshape(n, 4)
                          if self.fallback is not None else np.full((n, 4), np.nan))
                pol_dt = time.perf_counter() - tp
            cmd = np.full((n, 4), np.nan)
            send_dt = np.full(n, np.nan)
            for i in range(n):
                ph = self.phase[i]
                a = None
                if ph == POLICY:
                    a = fb[i] if fb_mode[i] else action[i]
                    if not np.all(np.isfinite(a)):
                        if not fb_mode[i] and np.all(np.isfinite(fb[i])):
                            fb_mode[i] = True
                            self.monitor.fired[i].add("nan_action")
                            self._event(t, i, "nan_action", FALLBACK, f"policy action {a.tolist()} -> fallback "
                                                                       "expert for the rest of the flight")
                            a = fb[i]
                        else:
                            self._apply(Trigger(t, i, "nan_action" if not fb_mode[i] else "fallback_nan", LAND,
                                                f"non-finite action {a.tolist()}"), logs)
                            a = None
                    if a is not None and self.phase[i] == POLICY:
                        args = to_send_setpoint(a)
                        if args is not None:
                            ts = time.perf_counter()
                            if self._do(i, "send_setpoint", *args):
                                cmd[i] = args
                            send_dt[i] = time.perf_counter() - ts
                            hold_thrust[i] += (args[3] - hold_thrust[i]) * min(1.0, dt / 0.5)
                elif ph == HOLD_LEVEL:
                    args = (0.0, 0.0, 0.0, int(hold_thrust[i]))
                    ts = time.perf_counter()
                    if self._do(i, "send_setpoint", *args):
                        cmd[i] = args
                    send_dt[i] = time.perf_counter() - ts
                elif ph == STOPPED and t - self.t_phase[i] < self.stop_repeat_s:
                    self._do(i, "send_stop")
                elif ph == LANDED and np.isfinite(self.t_cut[i]) and t - self.t_cut[i] < self.stop_repeat_s:
                    self._do(i, "send_stop")                # motor cutoff: repeat like a stop
                elif ph == ESTOPPED and estop_sends[i] < 5:
                    self._dispatch_estop([i])               # skipped while a previous one is still blocked
                    estop_sends[i] += 1
            # ---- record
            R = self.rows
            R["t"].append(t)
            R["lateness"].append(late)
            R["policy_dt"].append(pol_dt)
            R["log"].append(logs)
            R["t_rx"].append(t_rx)
            R["t_fw"].append(t_fw)
            R["age"].append(ages)
            R["sample_age"].append(s_age)
            R["target"].append(target)
            R["target_vel"].append(target_vel)
            R["action"].append(action)
            R["cmd"].append(cmd)
            R["phase"].append(np.array(self.phase, np.int8))
            R["send_dt"].append(send_dt)
            R["send_busy"].append(self._busy.copy())
            R["sample_age_ground"].append(sa_ground)
            R["transit_excess"].append(transit_x)
            if k % 10 == 0:
                self._collect_tel()
            # ---- end
            if all(p in TERMINAL for p in self.phase):
                if t_end_seen is None:
                    t_end_seen = t
                if t - t_end_seen >= self.tail_s and np.all(estop_sends[[p == ESTOPPED for p in self.phase]] >= 5):
                    break
        self._collect_tel()
        for L in self.links:                                  # let queued commands (land/notify) go out
            if hasattr(L, "flush"):
                L.flush(0.2)

    def _reset_policies(self, idx):
        m = np.zeros(self.n, bool)
        m[idx] = True
        self.policy.reset(m if len(idx) < self.n else None)
        if self.fallback is not None:
            self.fallback.reset(m if len(idx) < self.n else None)

    # ------------------------------------------------------------------------------------------------ output
    def _stats(self):
        R = self.rows
        if not R["t"]:
            return {}
        age = np.array(R["age"])
        sage = np.array(R["sample_age"])
        ph = np.array(R["phase"])
        pol = ph == POLICY
        st = {"steps": len(R["t"]), "rate_hz": self.rate_hz, "overruns": int(getattr(self, "overruns", 0)),
              "lateness_s": _pct(R["lateness"]), "policy_dt_s": _pct(R["policy_dt"]),
              "send_dt_s": _pct(np.array(R["send_dt"])), "send_busy_s": _pct(np.array(R["send_busy"])),
              "telemetry_age_s_policy": _pct(age[pol]) if pol.any() else None,
              "sample_age_s_policy": _pct(sage[pol]) if pol.any() else None,
              "sample_age_ground_s_policy": _pct(np.array(R["sample_age_ground"])[pol]) if pol.any() else None}
        t = np.asarray(R["t"])
        if len(t) > 2:
            st["period_s"] = _pct(np.diff(t))
        st["telemetry_samples"] = [len(x) for x in self.tel]
        if any(len(x) > 2 for x in self.tel):
            st["telemetry_interval_s"] = [_pct(np.diff([s.t_fw for s in x])) if len(x) > 2 else None
                                          for x in self.tel]
        return st

    def _write(self, aborted: str | None = None) -> FlightResult:
        stamp = self.t_created.strftime("%Y%m%d-%H%M%S")
        d = self.out_dir / f"{stamp}_{self.name}"
        k = 1
        while d.exists():
            k += 1
            d = self.out_dir / f"{stamp}_{self.name}_{k}"
        d.mkdir(parents=True)
        R = self.rows
        arrays = {}
        if R["t"]:
            arrays = {k: np.array(v) for k, v in R.items()}
            arrays["phase"] = np.array(R["phase"], np.int8)
        extra_names = []
        for i, L in enumerate(self.links):
            names = [v for b in getattr(L, "extra_blocks", ()) for v, _ in b.variables]
            extra_names.append(names)
            S = self.tel[i]
            arrays[f"tel{i}_t_rx"] = np.array([s.t_rx for s in S])
            arrays[f"tel{i}_t_fw"] = np.array([s.t_fw for s in S])
            arrays[f"tel{i}_log"] = np.array([s.log for s in S]).reshape(-1, LOG_DIM)
            arrays[f"tel{i}_extra"] = np.array([[s.extra.get(v, np.nan) for v in names] for s in S],
                                               float).reshape(len(S), len(names))
        evs = [e for e in self.events]
        arrays["event_t"] = np.array([e["t"] for e in evs], float)
        arrays["event_drone"] = np.array([e["drone"] for e in evs], int)
        arrays["event_code"] = np.array([KIND_CODE.get(e["kind"], 0) for e in evs], int)
        np.savez_compressed(d / "flight.npz", **arrays)
        safety_kinds = [e for e in evs if e["kind"] not in NONFATAL_KINDS]
        final = [PHASES[p] for p in self.phase]
        ok = aborted is None and self.error is None and not safety_kinds and all(p == LANDED for p in self.phase)
        stats = self._stats()
        pol = self.policy
        try:
            import cflib
            cflib_ver = getattr(cflib, "__version__", None)
            if cflib_ver is None:
                from importlib.metadata import version
                cflib_ver = version("cflib")
        except Exception:
            cflib_ver = None
        meta = {
            "name": self.name, "created": self.t_created.isoformat(), "ok": ok, "aborted": aborted,
            "error": self.error,
            "policy": {"class": type(pol).__name__, "path": getattr(pol, "path", None),
                       "meta": getattr(pol, "meta", None) if isinstance(getattr(pol, "meta", None), dict) else None},
            "policy_metadata": self.policy_meta_record,
            "fallback": type(self.fallback).__name__ if self.fallback is not None else None,
            "firmware_expected": self.expect_firmware, "firmware_source": self.firmware_source,
            "links": [{"name": L.name, "uri": L.uri, "sent": getattr(L, "sent", None),
                       "describe": L.describe() if hasattr(L, "describe") else None} for L in self.links],
            "rate_hz": self.rate_hz, "takeoff": self.takeoff, "takeoff_height": self.takeoff_height,
            "takeoff_duration": self.takeoff_duration, "settle_s": self.settle_s,
            "flight_time_s": self.flight_time_s, "land_duration": self.land_duration, "land_cutoff": self.land_cutoff,
            "room": self.room.__dict__, "takeoff_xy": self.takeoff_xy, "safety": self.safety.as_dict(),
            "targets": self.targets.as_list() if hasattr(self.targets, "as_list") else repr(self.targets),
            "preflight": self.preflight_results, "events": evs, "stats": stats, "phases": list(PHASES),
            "final_phase": final, "extra_log_vars": extra_names, "offset_ground_s": self.offset_ground,
            "drone_config": self.drone_config,
            "kill": {"dispatch_t": self.kill_dispatch[0] if self.kill_dispatch else None,
                     "reason": self.kill_dispatch[1] if self.kill_dispatch else None,
                     "estop_sent_t": self.estop_sent_t},
            "clock": type(self.clock).__name__,
            "versions": {"python": platform.python_version(), "platform": platform.platform(),
                         "numpy": np.__version__, "cflib": cflib_ver},
            **self.metadata,
        }
        (d / "meta.json").write_text(json.dumps(_jsonify(meta), indent=1))
        self._log(f"flight log -> {d}  ok={ok}")
        return FlightResult(d, ok, evs, stats, final)


def load_flight(flight_dir):
    """(arrays dict, meta dict) of a flight directory."""
    d = Path(flight_dir)
    with np.load(d / "flight.npz") as z:
        arrays = {k: z[k] for k in z.files}
    return arrays, json.loads((d / "meta.json").read_text())


__all__ = ["FlightRunner", "FlightResult", "PreflightError", "PHASES", "update_metadata", "load_flight",
           "policy_firmware", "policy_metadata", "metadata_problems", "target_velocity_aware", "split_target",
           "policy_task_info"]
