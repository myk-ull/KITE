"""Mission control: drag the marker, press Go -- the cfsim twin or real Crazyflies through the unchanged deploy/ stack.

    # simulator (real-time), 1 or 2 drones; open http://127.0.0.1:8770/
    .venv/bin/python -m ui.server --sim --n 1
    .venv/bin/python -m ui.server --sim --n 2 --policy models/fly/student.npz
    # hardware (after deploy.preflight / the runbook), same flags and refusals as deploy.fly
    .venv/bin/python -m ui.server --uris radio://0/80/2M/E7E7E7E701 --room -2 2 -2 2 2.5 --margin 0.5 \\
        --takeoff-xy 0 0 --policy expert

The server binds 127.0.0.1 only. Every flight is ONE ``deploy.runner.FlightRunner.run()`` in a background thread
(Take off -> HL takeoff -> policy hovering at (0, 0, --height) -> targets from Go -> Land / end -> landed); the
safety layer, the fallback, the flight record (``--out``) and the kill switch are the runner's own. Between flights
the links stay connected (sim: the world keeps stepping in real time so telemetry stays live).

Kill: the page's E-STOP (button, Space, Esc) -> POST /api/estop -> KillSwitch.trigger -> the runner e-stops every link
from the calling thread. Hardware: the terminal kill switch (space / esc / q / enter) stays active for the whole
session, Ctrl-C e-stops too. After any e-stop on hardware the drones are locked: power-cycle them and restart the
server. Heartbeat: no /api/state poll for 2 s during a flight -> every drone lands.

JSON API: see plan-ui.md ("JSON API"); all coordinates are in each drone's takeoff frame unless the key says _room.
Moving marker (plan-track.md "UI behaviour"): POST /api/stream {drone, xyz, end?} = drag live (~20 Hz while dragging;
the server caps the marker at 0.5 m/s, clamps it into the allowed volume, holds it if the stream stops),
POST /api/path {drone, kind, center, size, speed, repeats, axis?} = preset path (every point checked first),
POST /api/hold {drone} = stop the marker where it is, POST /api/predict {drone, path: {...}} = Preview of a path.
``--policy expert-track`` flies MLP #2's teacher (TrackingExpert); MLP #1 / 'expert' get positions only.
"""
from __future__ import annotations

import argparse
import gc
import hmac
import json
import math
import mimetypes
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from deploy.fly import URI_RE, _refuse
from deploy.runner import AIRBORNE, ESTOPPED, HL_TAKEOFF, HOLD_LEVEL, LOST, PHASES, POLICY, STOPPED, FlightRunner, \
    PreflightError, update_metadata
from deploy.safety import KeyboardKillSwitch, KillSwitch, RoomConfig, SafetyConfig

from .live import (FLIGHT_WARN_S, MAX_PATH_S, MAX_STEP, MAX_TARGET_ACCEL, MAX_TARGET_SPEED, MIN_SEPARATION,
                   MOVING_SEP_MARGIN, PATH_ACCEL_K, PATH_AXES, PATH_DT, PATH_KINDS, PATH_LEAD_IN_S, PATH_LEN_K,
                   PATH_LIMITS, PATH_SEPARATION, PATH_SLANT, STREAM_SILENCE_S, STREAM_TAU, TARGET_MARGIN, Z_RANGE, LivePolicy,
                   LiveTarget, PredictorProcess, brake_traj, build_path, check_moving_separation, check_path,
                   check_separation, check_target, load_policy, path_params_problems, policy_info, target_box)

STATIC = Path(__file__).resolve().parent / "static"
ROOT = Path(__file__).resolve().parent.parent
VIZ = ROOT / "viz"               # replay viewer (viz/replay.html) and saved replays (viz/replays/*.json)
REPLAY_TIMEOUT_S = 180
HOST = "127.0.0.1"
DEFAULT_PORT = 8770
HEARTBEAT_S = 2.0
HOME_TOL_M = 0.25            # hardware: a 2nd flight needs each drone within this of its takeoff mark (estimate)
MAX_EVENTS = 20
MAX_FLIGHT_UI_EVENTS = 500    # ui events stored per flight (meta.json); beyond this they are counted, not kept
REFUSAL_WINDOW_S = 1.0        # refused requests: the first of a window is logged, the rest coalesced into one event
REFUSALS_SHOWN = 2            # /api/state event log: at most this many refusal events (runner events stay visible)
MAX_BODY = 64 * 1024
CLIENT_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
TOKEN_PLACEHOLDER = b"__CF_TOKEN__"
STATE_CHANGING = ("/api/takeoff", "/api/target", "/api/land", "/api/estop", "/api/reset", "/api/stream", "/api/path",
                  "/api/hold", "/api/mission", "/api/calibrate")
STEERING = ("/api/takeoff", "/api/target", "/api/land", "/api/stream", "/api/path", "/api/hold",
            "/api/mission", "/api/calibrate")                                                                     # need X-CF-Client
TRACK_EMA_S = 2.0             # state: tracking error averaged with this time constant (housekeeping, 20 Hz)
# One-click Go (POST /api/mission): take off if on the ground, fly to the marker, land once it has arrived
ARRIVE_TOL_M = 0.10           # arrived = the drone's estimate within this of the marker ...
ARRIVE_HOLD_S = 1.0           # ... continuously for this long -> land
ARRIVE_TIMEOUT_S = 20.0       # not arrived this long after the target was set -> land anyway (ui event says so)
# Calibrate (POST /api/calibrate, on the ground, no motors): preflight + estimator reset on the mark + a still check
CAL_STILL_S = 1.5             # after the reset: watch the estimate this long ...
CAL_MAX_XY_M = 0.05           # ... hardware: right after the reset it must read within this of (0, 0)
CAL_MAX_CREEP_M = 0.03        # ... and move less than this while standing still (a misreading Flow sensor creeps)
CAL_MAX_SPEED = 0.05          # ... and read at most this speed [m/s]
CAL_MAX_TILT_DEG = 5.0        # level on the floor (a tilted takeoff starts sideways)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--uris", nargs="+", help="cflib URIs, one per drone")
    src.add_argument("--sim", action="store_true", help="fly the cfsim twin through sim_link (real time)")
    ap.add_argument("--n", type=int, default=2, help="number of sim drones (--sim)")
    ap.add_argument("--policy", default="expert",
                    help="'expert' (MLP #1's teacher), 'expert-track' (MLP #2's teacher: + marker-velocity "
                         "feed-forward) or a path to an MLP .npz (models/fly/student.npz = MLP #1, "
                         "models/track/student.npz = MLP #2)")
    ap.add_argument("--height", type=float, default=None,
                    help="hover target after the handover, (0, 0, height) [m] (default: --takeoff-height)")
    ap.add_argument("--takeoff", choices=("hl", "policy"), default="hl",
                    help="hl: firmware takeoff then handover (default); policy: the policy takes off from the floor")
    # fast takeoff / landing by default (2026-12-05 real flights): the Flow deck cannot see drift low over a
    # plain or patterned floor, so spend as little time as possible below ~0.6 m
    ap.add_argument("--takeoff-height", type=float, default=0.9)
    ap.add_argument("--takeoff-duration", type=float, default=1.8)
    ap.add_argument("--land-duration", type=float, default=2.5,
                    help="HL landing duration [s] (default 2.5; 0 = height / 0.25 m/s, clamped to 2-8 s); "
                         "shorter = less time low over a floor the Flow deck cannot track")
    ap.add_argument("--land-cutoff", type=float, default=0.08,
                    help="HL-land to this height [m] (0.03-0.15), then motors off: skips the ground-effect "
                         "slide in the last few cm (default 0.08; 0 = land all the way to the floor)")
    ap.add_argument("--max-flight", type=float, default=180.0,
                    help="policy phase limit per flight [s] (the runner lands at the end)")
    ap.add_argument("--rate", type=float, default=100.0, help="control rate [Hz]; must equal the policy's cmd_hz")
    ap.add_argument("--allow-metadata-mismatch", action="store_true",
                    help="fly a policy whose training metadata is missing or does not match --rate / firmware")
    ap.add_argument("--room", nargs=5, type=float, metavar=("XMIN", "XMAX", "YMIN", "YMAX", "HEIGHT"),
                    default=None, help="room box in the room frame [m] (REQUIRED on hardware; sim default 6x6x3)")
    ap.add_argument("--margin", type=float, default=1.5,
                    help="geofence margin inside the walls [m] (>= 0.5); each takeoff point needs margin + 0.3 m "
                         "to every wall (4 x 4 m room: use 0.5)")
    ap.add_argument("--takeoff-xy", nargs="+", type=float, default=None,
                    help="takeoff x y of each drone in the room frame (drones face +x)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", default="flights")
    ap.add_argument("--fallback", choices=("expert", "none"), default="expert")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-keyboard", action="store_true", help="hardware: no terminal kill switch (Ctrl-C still kills)")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help="HTTP port on 127.0.0.1")
    ap.add_argument("--log-flow", action="store_true",
                    help="hardware: also record the Flow deck's readings (motion.squal/shutter/deltaX/deltaY, "
                         "range.zrange) in every flight.npz (tel{i}_extra), as deploy.fly --log-flow")
    return ap


def _f(x, nd=4):
    """JSON-safe rounded float (None for non-finite)."""
    if x is None:
        return None
    x = float(x)
    return round(x, nd) if math.isfinite(x) else None


def _v(a, nd=4):
    return [_f(v, nd) for v in np.asarray(a, float).reshape(-1)]


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


class ApiError(Exception):
    def __init__(self, status, problems, **extra):
        super().__init__("; ".join(problems))
        self.status = status
        self.problems = list(problems)
        self.extra = extra


# ------------------------------------------------------------------------------------------------ mission control
class MissionControl:
    """Owns the links, the policy and one FlightRunner per flight. All public methods are called from HTTP threads.

    Locks: ``_lock`` serialises takeoff / reset (never held by the control loop or the e-stop path). The control loop
    reads LiveTarget / LivePolicy.finished, which writers replace atomically. ``estop`` takes no lock of ours."""

    def __init__(self, *, mode, n, policy, policy_spec, rate_hz, room, takeoff_xy, links, clock, runner_kw,
                 hover_height, max_flight_s, world=None, sim_factory=None, keyboard=None, heartbeat_s=HEARTBEAT_S,
                 predictor=None, verbose=True, argv=None, terminal_kill=False):
        self.mode = mode
        self.n = int(n)
        self.policy = policy
        self.policy_spec = policy_spec
        self.rate_hz = float(rate_hz)
        self.room = room
        self.takeoff_xy = np.asarray(takeoff_xy, float).reshape(self.n, 2)
        self.fence_lo, self.fence_hi = room.fence_for(self.takeoff_xy)
        self.links = list(links)
        self.clock = clock
        self.world = world
        self._sim_factory = sim_factory
        self.runner_kw = dict(runner_kw)
        self.hover_height = float(hover_height)
        self.max_flight_s = float(max_flight_s)
        self.keyboard = keyboard
        self.terminal_kill = bool(terminal_kill)
        self.token = secrets.token_urlsafe(24)          # page gets it in index.html; every /api request must carry it
        self.port = None                                # set by make_server (Host / Origin checks)
        self.controller = None                          # X-CF-Client of the window that controls the flight
        self.heartbeat_s = float(heartbeat_s)
        self.verbose = verbose
        self.argv = list(argv or [])
        self.predictor = predictor or PredictorProcess(policy_spec, rate_hz, runner_kw.get("expect_firmware") or
                                                       _policy_fw(policy), runner_kw["takeoff_height"],
                                                       max(self.n, 2), env_kwargs={"room": dict(SIM_ROOM)})
        self._lock = threading.Lock()
        self._flying = False
        self._flights = 0
        self._runner = None
        self._target = None
        self._livepol = None
        self._kill = None
        self._thread = None
        self._estop_latched = None          # reason of an e-stop not yet cleared (sim: /api/reset)
        self._idle_estop = False            # e-stop while no flight ran -> phases "estopped"
        self.last_result = None
        self.ui_events = []
        self._flight_ui_events = []
        self._flight_ui_dropped = 0
        self._ev_lock = threading.Lock()                # ui event lists (HTTP threads + housekeeping)
        self._target_lock = threading.Lock()            # check + LiveTarget.set atomic across drones (R4)
        self._refusals = None                           # [window start (monotonic), count, {origin: n}] coalescing
        self._last_poll = time.monotonic()
        self._hb_fired = False
        self._closed = threading.Event()
        self._test_hook = None                          # tests: called inside takeoff() to force races
        self._ticker_stop = threading.Event()
        self._ticker = None
        self.pinfo = policy_info(policy)                 # task / obs_version / velocity_aware / max_target_speed
        self.max_target_speed = float(self.pinfo["max_target_speed"])
        self.z_range = tuple(self.pinfo["z_range"])          # trained target heights (MLP #2 0.3-2.0, MLP 2.5 0.3-3.5)
        self.max_target_accel = float(self.pinfo["max_target_accel"])
        # n = 2 (audit mm2): moving modes only with a policy that sees the marker velocity (MLP #2 / expert-track);
        # MLP #1 / expert lag a moving marker by 15-55 cm, which eats the separation margin. n = 1: allowed (compare)
        self.moving_block = (None if self.n < 2 or self.pinfo["velocity_aware"] else
                             f"with {self.n} drones, Drag live and Preset path need a policy that sees the marker's "
                             f"velocity (--policy models/track/student.npz = MLP #2, or expert-track); {policy_spec} "
                             "lags a moving marker by 15-55 cm, which eats the separation margin between the drones. "
                             "Use Point & Go, or fly one drone (--n 1) to compare.")
        self._t_flight0 = None                          # clock time of the current flight's takeoff
        self._track = [None] * self.n                   # per drone: preset path run stats (housekeeping)
        self._ema = np.full((self.n, 2), np.nan)        # tracking error (estimate, truth) averaged over TRACK_EMA_S
        self._stream_n = [0] * self.n                   # stream messages of the current drag (logged at its end)
        self._track_lock = threading.RLock()            # _track (housekeeping + HTTP threads)
        self._mission = None                            # one-click Go: {i, p, stage, land_all, t_set, ok_since}
        self._calib = None                              # last Calibrate: {status, checks, drones, t, flights}
        self._calibrating = False
        if keyboard is not None:
            keyboard.add_callback(lambda reason: self.estop(reason))
        self._house = threading.Thread(target=self._housekeeping, daemon=True, name="ui-housekeeping")
        self._house.start()
        if self.mode == "sim":
            self._start_ticker()

    # ---------------------------------------------------------------------------------------- helpers
    def _ui_event(self, drone, action, reason):
        t = self.clock.now()
        ev = {"t": float(t), "drone": int(drone), "kind": "ui", "action": action, "reason": reason}
        with self._ev_lock:
            self.ui_events.append(ev)
            if len(self.ui_events) > 200:
                del self.ui_events[:100]
            if self._flying:
                if len(self._flight_ui_events) < MAX_FLIGHT_UI_EVENTS:
                    self._flight_ui_events.append(dict(ev))
                else:
                    self._flight_ui_dropped += 1
        if self.verbose:
            print(f"[{t:8.3f}] UI drone {drone} {action}: {reason}", flush=True)

    def refused(self, summary, origin) -> bool:
        """A refused request (403 / 415 / refused state change). The first one of each REFUSAL_WINDOW_S window becomes
        a ui event (and a log line); the rest of the window are counted and flushed as ONE event "N more requests
        refused ..." by _flush_refusals (housekeeping, next refusal). Returns True if this one was logged."""
        now = time.monotonic()
        with self._ev_lock:
            w = self._refusals
            if w is not None and now - w[0] < REFUSAL_WINDOW_S:
                w[1] += 1
                w[2][origin] = w[2].get(origin, 0) + 1
                return False
            self._refusals = [now, 0, {}]                    # this request opens a new window
        self._emit_refusals(w)
        self._ui_event(-1, "request refused", summary)
        return True

    def _flush_refusals(self):
        with self._ev_lock:
            w = self._refusals
            if w is None or time.monotonic() - w[0] < REFUSAL_WINDOW_S:
                return
            self._refusals = None
        self._emit_refusals(w)

    def _emit_refusals(self, w):
        if w is not None and w[1]:
            src = ", ".join(f"{o} x{n}" for o, n in sorted(w[2].items(), key=lambda kv: -kv[1])[:5])
            self._ui_event(-1, "request refused", f"{w[1]} more request(s) refused within {REFUSAL_WINDOW_S:.0f} s "
                                                  f"(origin: {src})")

    def _phases(self):
        r = self._runner
        ph = getattr(r, "phase", None) if r is not None else None
        if ph is None:
            ph = [ESTOPPED if self._idle_estop else 0] * self.n
        if self._estop_latched and all(p == 0 for p in ph):   # e-stopped before the runner sent anything
            ph = [ESTOPPED] * self.n
        return list(ph)

    def _sample(self, i):
        s = self.links[i].latest_sample()
        return s

    def _start_ticker(self):
        """Sim only: keep the world stepping in real time between flights (live telemetry, no catch-up burst)."""
        self._ticker_stop = threading.Event()
        stop, clock = self._ticker_stop, self.clock

        def run():
            while not stop.is_set():
                try:
                    clock.sleep_until(clock.now() + 0.01)
                except Exception:                                # pragma: no cover
                    traceback.print_exc()
                    time.sleep(0.05)

        self._ticker = threading.Thread(target=run, daemon=True, name="sim-idle")
        self._ticker.start()

    def _stop_ticker(self):
        if self._ticker is not None:
            self._ticker_stop.set()
            self._ticker.join(2.0)
            self._ticker = None

    def _housekeeping(self):
        """Heartbeat (no /api/state for heartbeat_s during a flight -> land all) and telemetry-history trimming."""
        last_drain = 0.0
        while not self._closed.wait(0.05):
            now = time.monotonic()
            self._flush_refusals()
            if self._flying:
                if not self._hb_fired and now - self._last_poll > self.heartbeat_s:
                    pol = self._livepol
                    if pol is not None:
                        self._hb_fired = True
                        pol.request_land(None)
                        self._ui_event(-1, "land", f"heartbeat: no /api/state for {now - self._last_poll:.1f} s "
                                                   f"(> {self.heartbeat_s} s) -> landing all drones")
                try:
                    self._track_tick()
                    self._mission_tick()
                except Exception:                                # pragma: no cover (never kill housekeeping)
                    traceback.print_exc()
            elif now - last_drain > 1.0:                         # links keep a history only the runner drains
                last_drain = now
                for L in self.links:
                    try:
                        L.drain_samples()
                    except Exception:
                        pass

    def _track_tick(self, dt=0.05):
        """Every housekeeping pass during a flight: the tracking error by the estimate (and the sim truth) of every
        drone in phase policy, averaged over TRACK_EMA_S, and the running mean of each preset path after its lead-in
        (finished paths are closed with a ui event naming the mean error)."""
        tgt = self._target
        if tgt is None:
            return
        ph = self._phases()
        t = self.clock.now()
        full = tgt.full(t)
        truth = self._truth()[0] if (self.mode == "sim" and self.world is not None) else None
        a = 1.0 - math.exp(-dt / TRACK_EMA_S)
        for i in range(self.n):
            s = self._sample(i)
            if ph[i] != POLICY or s is None:
                self._ema[i] = np.nan
                continue
            e = (float(np.linalg.norm(s.log[0:3] - full[i, :3])),
                 float(np.linalg.norm(truth[i] - full[i, :3])) if truth is not None else np.nan)
            for k in range(2):
                self._ema[i, k] = e[k] if not np.isfinite(self._ema[i, k]) else self._ema[i, k] + a * (e[k] - self._ema[i, k])
            with self._track_lock:
                tr = self._track[i]
                if tr is None or tr["done"]:
                    continue
                ts = t - tr["t0"]
                if ts >= tr["duration_s"]:
                    self._end_track(i, "path finished")
                elif ts >= tr["lead_in_s"]:
                    tr["n"] += 1
                    tr["sum_est"] += e[0]
                    tr["max_est"] = max(tr["max_est"], e[0])
                    if np.isfinite(e[1]):
                        tr["sum_true"] += e[1]
                        tr["n_true"] += 1

    def _track_view(self, i):
        tr = self._track[i]
        if tr is None:
            return None
        tr = dict(tr)
        t = self.clock.now()
        return {"kind": tr["kind"], "t": _f(min(t - tr["t0"], tr["duration_s"]), 2) if not tr["done"] else
                _f(tr["t_end"] - tr["t0"], 2), "duration_s": _f(tr["duration_s"], 2),
                "lead_in_s": _f(tr["lead_in_s"], 2), "done": tr["done"], "end": tr.get("end"),
                "mean_err_est": _f(tr["sum_est"] / tr["n"]) if tr["n"] else None,
                "max_err_est": _f(tr["max_est"]) if tr["n"] else None,
                "mean_err_true": _f(tr["sum_true"] / tr["n_true"]) if tr["n_true"] else None, "samples": tr["n"]}

    def _end_track(self, i, why):
        with self._track_lock:
            tr = self._track[i]
            if tr is None or tr["done"]:
                return
            tr["done"], tr["end"], tr["t_end"] = True, why, self.clock.now()
            v = self._track_view(i)
        cm = (lambda x: "-" if x is None else f"{x * 100:.1f} cm")
        self._ui_event(i, "path end", f"{tr['kind']}: {why}; mean tracking error by the estimate {cm(v['mean_err_est'])}"
                                      f" (max {cm(v['max_err_est'])})" +
                       (f", true {cm(v['mean_err_true'])}" if v["mean_err_true"] is not None else "") +
                       f" over {tr['n'] * 0.05:.1f} s after the lead-in; policy {self.policy_spec}")

    def _off_mark(self):
        """Drones more than HOME_TOL_M from their takeoff mark (x/y, takeoff frame): sim = TRUE position (the sim
        estimate drifts and the sim never re-zeroes it), hardware = estimate (an extra check; the operator must also
        confirm the marks, see needs_mark_confirm)."""
        off = []
        if self.mode == "sim" and self.world is not None:
            pos = self._truth()[0]
            src = "true position"
        else:
            pos = np.full((self.n, 3), np.nan)
            for i in range(self.n):
                s = self._sample(i)
                if s is not None:
                    pos[i] = s.log[0:3]
            src = "estimate"
        for i in range(self.n):
            d = float(np.hypot(pos[i, 0], pos[i, 1]))
            if not d <= HOME_TOL_M:
                off.append(f"drone {i} {d:.2f} m ({src})")
        return off

    def needs_mark_confirm(self) -> bool:
        # a passed Calibrate since the last flight counts: the user put the drone on its mark for it and the
        # estimator was reset there
        return self.mode == "hardware" and self._flights > 0 and not self._calibrated_since_flight()

    def _calibrated_since_flight(self) -> bool:
        c = self._calib
        return bool(c and c["status"] == "ok" and c["flights"] == self._flights)

    def _blocked(self, for_calibrate=False):
        """Why a takeoff is refused now (None = allowed). ``for_calibrate``: hardware ignores the off-the-mark rule
        (the drone was carried back after landing, so its old estimate still says it is away; Calibrate resets it
        where it stands, which is what clears that rule)."""
        if self._flying:
            return "already flying"
        if self._calibrating:
            return "calibrating (wait for it to finish)"
        if self._estop_latched:
            return (f"e-stopped ({self._estop_latched}): " +
                    ("press Reset to respawn the sim" if self.mode == "sim" else
                     "power-cycle the drones and restart the server"))
        if self.mode == "sim" and self.world is not None and bool(np.any(self.world.env.finished)):
            return "a sim drone crashed or locked: press Reset to respawn the sim"
        ph = self._phases()
        if self.mode == "sim" and any(p in (STOPPED, LOST) for p in ph):
            return f"last flight ended {[PHASES[p] for p in ph]}: press Reset to respawn the sim"
        lost = [L.name for L in self.links if getattr(L, "lost", None)]
        if lost:
            return f"link lost ({', '.join(lost)}): restart the server"
        if self._flights > 0 and not (for_calibrate and self.mode == "hardware"):
            # hardware: every flight resets the Kalman filter where the drone stands (runner._prepare), so that spot
            # becomes the takeoff-frame origin while the fence assumes the measured --takeoff-xy. Sim: same rule on
            # the true position (Reset puts the drones back on their marks).
            off = self._off_mark()
            if off:
                return (f"not on the takeoff mark ({', '.join(off)} > {HOME_TOL_M} m): " +
                        ("press Reset to put the sim drones back on their marks" if self.mode == "sim" else
                         "its position estimate still counts the carry back from where it landed: put it on its "
                         "mark facing +x and press Calibrate (it resets the position there)"))
        return None

    # ---------------------------------------------------------------------------------------- API
    def config(self) -> dict:
        r = self.room
        tlo, thi = target_box(self.fence_lo, self.fence_hi, TARGET_MARGIN, self.z_range)
        return {"mode": self.mode, "n": self.n, "policy": self.policy_spec, "rate_hz": self.rate_hz,
                "room": {"x": list(map(float, r.x)), "y": list(map(float, r.y)), "height": float(r.height)},
                "margin": float(r.margin_xy), "takeoff_xy_room": self.takeoff_xy.tolist(),
                "fence_lo": np.round(self.fence_lo, 4).tolist(), "fence_hi": np.round(self.fence_hi, 4).tolist(),
                "target_lo": np.round(tlo, 4).tolist(), "target_hi": np.round(thi, 4).tolist(),
                "target_margin": TARGET_MARGIN, "min_separation": MIN_SEPARATION, "path_separation": PATH_SEPARATION,
                "z_range": list(self.z_range), "max_step": MAX_STEP, "takeoff_height": self.runner_kw["takeoff_height"],
                "hover_height": self.hover_height, "max_flight_s": self.max_flight_s,
                "heartbeat_s": self.heartbeat_s, "names": [L.name for L in self.links],
                "terminal_kill": self.terminal_kill,
                # moving marker (plan-track.md D5)
                "policy_task": self.pinfo["task"], "policy_obs_version": self.pinfo["obs_version"],
                "policy_velocity_aware": self.pinfo["velocity_aware"], "max_target_speed": self.max_target_speed,
                "stream_tau_s": STREAM_TAU, "stream_silence_s": STREAM_SILENCE_S, "stream_hz": 20,
                "path_kinds": list(PATH_KINDS), "path_slant": PATH_SLANT, "path_axes": list(PATH_AXES), "path_lead_in_s": PATH_LEAD_IN_S,
                "path_limits": {k: ([v[0], min(v[1], self.max_target_speed)] if k == "speed" else list(v))
                                for k, v in PATH_LIMITS.items()}, "max_path_s": MAX_PATH_S,
                "max_target_speed_source": self.pinfo["max_target_speed_source"],
                "max_target_accel": self.max_target_accel, "path_accel_k": dict(PATH_ACCEL_K),
                "path_len_k": dict(PATH_LEN_K), "moving_separation_margin": MOVING_SEP_MARGIN,
                "moving_modes_blocked": self.moving_block, "flight_warn_s": FLIGHT_WARN_S,
                "arrive_tol_m": ARRIVE_TOL_M, "arrive_hold_s": ARRIVE_HOLD_S, "arrive_timeout_s": ARRIVE_TIMEOUT_S}

    def state(self, client=None) -> dict:
        """``client`` = the caller's X-CF-Client; only the controlling client's polls count as the heartbeat."""
        if client is not None and client == self.controller:
            self._last_poll = time.monotonic()
        t = self.clock.now()
        ph = self._phases()
        flying = self._flying
        tgt_obj = self._target if flying else None
        full = tgt_obj.full(t) if tgt_obj is not None else None
        tg = full[:, :3] if full is not None else None
        modes = tgt_obj.modes() if tgt_obj is not None else None
        truth = None
        if self.mode == "sim" and self.world is not None:
            truth = self._truth()
        drones = []
        for i in range(self.n):
            s = self._sample(i)
            d = {"est": None, "vel": None, "rpy_deg": None, "vbat": None, "age_ms": None,
                 "target": None, "err_est": None, "truth": None, "truth_quat": None,
                 "target_vel": None, "marker_speed": None, "mode": None, "err_true": None,
                 "err_est_avg": None, "err_true_avg": None, "track": self._track_view(i)}
            if s is not None:
                lg = s.log
                d.update(est=_v(lg[0:3]), vel=_v(lg[3:6]), rpy_deg=_v(lg[6:9], 2), vbat=_f(lg[12], 3),
                         age_ms=_f((t - s.t_rx) * 1e3, 1))
            if tg is not None:
                d["target"] = _v(tg[i])
                d["target_vel"] = _v(full[i, 3:6])
                d["marker_speed"] = _f(np.linalg.norm(full[i, 3:6]))
                d["mode"] = modes[i]
                d["err_est_avg"], d["err_true_avg"] = _f(self._ema[i, 0]), _f(self._ema[i, 1])
                if s is not None:
                    d["err_est"] = _f(np.linalg.norm(s.log[0:3] - tg[i]))
            if truth is not None:
                d["truth"] = _v(truth[0][i])
                d["truth_quat"] = _v(truth[1][i], 5)
                if tg is not None:
                    d["err_true"] = _f(np.linalg.norm(truth[0][i] - tg[i]))
            drones.append(d)
        r = self._runner
        with self._ev_lock:
            uev = list(self.ui_events)
        ref = [e for e in uev if e["action"] == "request refused"][-REFUSALS_SHOWN:]
        uev = [e for e in uev if e["action"] != "request refused"][-MAX_EVENTS:] + ref
        evs = (list(r.events[-MAX_EVENTS:]) if r is not None else []) + uev
        evs.sort(key=lambda e: e["t"])
        evs = [{"t": _f(e["t"], 3), "drone": e["drone"], "kind": e["kind"], "action": e["action"],
                "reason": e["reason"]} for e in evs[-MAX_EVENTS:]]
        blocked = self._blocked()
        t0 = self._t_flight0
        return {"t": _f(t, 3), "flying": flying,
                "flight_s": _f(t - t0, 1) if (flying and t0 is not None) else None, "phase": [PHASES[p] for p in ph], "drones": drones, "events": evs,
                "last_result": self.last_result, "can_takeoff": blocked is None, "blocked": blocked,
                "preparing": bool(flying and (r is None or getattr(r, "phase", None) is None or
                                              all(p == 0 for p in ph))),
                "estopped": self._estop_latched, "controller": self.controller if flying else None,
                "needs_mark_confirm": self.needs_mark_confirm(), "mission": self._mission_view(),
                "calibration": self._calib_view(), "calibrating": self._calibrating}

    def _truth(self):
        from cfsim import state as st
        w = self.world
        with w._lock:                                            # consistent row copy; the step holds it ~0.1 ms
            S = w.env.S.copy()
        p0 = S[:, st.P0:st.P0 + 3]
        psi = S[:, st.PSI0]
        d = S[:, st.POS:st.POS + 3] - p0
        c, s = np.cos(psi), np.sin(psi)
        pos = np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]])
        q = S[:, st.QUAT:st.QUAT + 4]
        qr = np.array([_qmul([math.cos(-a / 2), 0.0, 0.0, math.sin(-a / 2)], q[i]) for i, a in enumerate(psi)])
        return pos, qr

    def takeoff(self, drones=None, client=None, confirm_on_marks=False, who="", mission=None) -> dict:
        with self._lock:
            why = self._blocked()
            if why is not None:
                raise ApiError(409, [why])
            if self.needs_mark_confirm() and confirm_on_marks is not True:
                raise ApiError(409, ["confirm that every drone is back on its takeoff mark (the estimate cannot tell): "
                                     "send confirm_on_marks: true"], needs_mark_confirm=True)
            kill = KillSwitch()
            target = LiveTarget(self.n, [0.0, 0.0, self.hover_height], self.clock, with_velocity=True)
            pol = LivePolicy(self.policy, self.n)
            kw = dict(self.runner_kw)
            lo, hi = self.room.fence_for(self.takeoff_xy)
            kw["safety"] = SafetyConfig(fence_lo=lo, fence_hi=hi, takeoff_xy=self.takeoff_xy,
                                        max_flight_s=_safety_max_flight(kw))
            kw["clock"] = self.clock
            runner = FlightRunner(self.links, pol, target, kill_switch=kill, **kw)
            problems = runner.static_checks()
            if problems:
                raise ApiError(409, problems)
            # A full (generation-2) garbage collection walks every tracked object while holding the GIL: ~90 ms
            # with a large heap (measured: a 93 ms control-loop stall during the full pytest run). Collect now,
            # then freeze the survivors so in-flight collections only see objects created during the flight.
            if self._test_hook is not None:
                self._test_hook("takeoff")
            gc.collect()
            gc.freeze()
            if self.mode == "sim":
                self._stop_ticker()
            # E-stop vs takeoff (audit m1): publish the new kill switch FIRST, then re-check the sticky e-stop flag.
            # estop() sets the flag first, then triggers self._kill. Either this check sees the flag (no flight), or
            # estop() triggers this kill switch, which the runner polls before it sends anything (-> e-stop only).
            self._kill = kill
            if self._estop_latched:
                gc.unfreeze()
                if self.mode == "sim":
                    self._start_ticker()
                raise ApiError(409, [f"e-stopped while taking off ({self._estop_latched}): no motor command sent"])
            with self._ev_lock:
                self._flight_ui_events = []
                self._flight_ui_dropped = 0
            self._target, self._livepol, self._runner = target, pol, runner
            self._track = [None] * self.n
            self._ema[:] = np.nan
            self._stream_n = [0] * self.n
            self.controller = client
            self._last_poll = time.monotonic()
            self._hb_fired = False
            self._idle_estop = False
            self._mission = mission                     # one-click Go (set here: a flight that ends at once clears it)
            self._flying = True
            self._t_flight0 = self.clock.now()
            self._flights += 1
            self._ui_event(-1, "takeoff", f"flight started (all {self.n} drone(s); HL takeoff to "
                                          f"{kw['takeoff_height']} m, then hover at (0, 0, {self.hover_height})); "
                                          f"controller {client or '-'}{who}")
            self._thread = threading.Thread(target=self._fly, args=(runner,), daemon=True, name="flight")
            self._thread.start()
        return {"ok": True, "drones": list(range(self.n)), "controller": client,
                "note": None if drones in (None, list(range(self.n))) else "all drones take off together"}

    def _fly(self, runner):
        res = None
        try:
            res = runner.run()
            s = res.stats or {}
            lat = s.get("lateness_s") or {}
            self.last_result = {
                "ok": bool(res.ok), "dir": str(res.dir), "final_phase": list(res.final_phase), "error": None,
                "overruns": s.get("overruns"),
                "lateness_ms": {k: _f(lat.get(k) * 1e3, 3) if lat.get(k) is not None else None
                                for k in ("p50", "p99", "p100")},
                "events": [e for e in res.events if e["kind"] not in ("info",)][-MAX_EVENTS:]}
        except PreflightError as e:
            # an e-stop during preflight locks the links -> the preflight refuses: report it as the e-stop it is
            stopped = self._estop_latched
            self.last_result = {"ok": False, "dir": None,
                                "error": (f"e-stopped before takeoff ({stopped}); preflight then refused: {e}"
                                          if stopped else f"refused: {e}"),
                                "final_phase": [PHASES[ESTOPPED]] * self.n if stopped else None}
            self._ui_event(-1, "refused", str(e))
        except Exception as e:                                   # runner bug: it already landed what flies
            traceback.print_exc()
            self.last_result = {"ok": False, "error": repr(e), "dir": None, "final_phase": None}
        finally:
            ph = self._phases()
            for i in range(self.n):                              # close any preset path still running
                self._end_track(i, f"flight ended ({PHASES[ph[i]]})")
            if res is not None:
                try:
                    update_metadata(res.dir, ui={"mode": self.mode, "argv": self.argv,
                                                 "targets": self._target.as_list(),
                                                 "events": list(self._flight_ui_events),
                                                 "events_dropped": self._flight_ui_dropped,
                                                 "land_requested": self._livepol.finished.tolist()})
                except Exception:
                    traceback.print_exc()
            gc.unfreeze()
            if self.mode == "sim" and not self._closed.is_set():
                self._start_ticker()
            self._mission = None
            self.controller = None
            self._flying = False

    def _control(self, client, take_control, who):
        """Only the controlling window may steer the flight (estop excepted)."""
        if self.controller is None or client == self.controller:
            return
        if take_control is True:
            self._ui_event(-1, "take control", f"controller {self.controller} -> {client}{who}")
            self.controller = client
            self._last_poll = time.monotonic()
            return
        raise ApiError(409, ["another window controls this flight (send take_control: true to take over)"],
                       controller=self.controller)

    def _room_state(self):
        """(est_room (N, 3), active targets room (N, 3) NaN = none) for the separation checks. Room frame =
        takeoff_xy + takeoff-frame x/y (drones face +x, as RoomConfig.fence_for assumes)."""
        est = np.full((self.n, 3), np.nan)
        for j in range(self.n):
            s = self._sample(j)
            if s is not None:
                est[j] = s.log[0:3]
                if not self._flying and not est[j, 2] > 0.15:
                    est[j] = 0.0               # between flights: on its mark (the takeoff resets the stale estimate)
        tg = np.full((self.n, 3), np.nan)
        if self._flying and self._target is not None:
            ph = self._phases()
            cur = self._target.get()
            for j in range(self.n):
                if ph[j] in (HL_TAKEOFF, POLICY, HOLD_LEVEL):
                    tg[j] = cur[j]
        off = np.column_stack([self.takeoff_xy, np.zeros(self.n)])
        return est + off, tg + off

    def _paths_room(self):
        """Per drone: every point its marker will still pass through (the rest of a preset path, of a drag incl. a
        released drag still gliding to its release point, of a stop), room frame (M, 3); None = standing still."""
        out = [None] * self.n
        if self._flying and self._target is not None:
            for j in range(self.n):
                r = self._target.remaining(j)
                if r is not None:
                    out[j] = r + np.r_[self.takeoff_xy[j], 0.0]
        return out

    def _separation(self, i, p, est_room=None, tg_room=None, paths_room=None, motion=None):
        """Point target p of drone i (Go, drag-live point) vs the other drones: check_separation (targets, estimates,
        straight paths) plus check_moving_separation against every other drone's marker motion (preset path, drag
        still gliding, stop: MM1). ``motion`` (K, 3) takeoff frame = the points drone i's marker itself will pass
        through (a drag: its planned motion from the marker's current point; Go: None): checked with the
        moving-marker distances (+MOVING_SEP_MARGIN), accepted if it only moves away (from_current)."""
        if self.n < 2:
            return []
        if est_room is None:
            est_room, tg_room = self._room_state()
        if paths_room is None:
            paths_room = self._paths_room()
        off = np.r_[self.takeoff_xy[i], 0.0]
        p_room = np.asarray(p, float) + off
        out = check_separation(i, p_room, est_room, tg_room)
        if motion is not None:
            G = np.vstack([np.asarray(motion, float) + off, p_room[None]])
            out += check_moving_separation(i, G, est_room, tg_room, paths_room, approach=(est_room[i], p_room),
                                           from_current=True)
        elif any(q is not None for q in paths_room):
            out += check_moving_separation(i, p_room[None], est_room, tg_room, paths_room,
                                           approach=(est_room[i], p_room))
        return out

    def set_target(self, i, xyz, client=None, take_control=False, who="") -> dict:
        i = self._drone(i)
        p = _xyz(xyz)
        if not self._flying or self._target is None:
            raise ApiError(400, ["not flying: take off first"])
        self._control(client, take_control, who)
        ph = self._phases()[i]
        if ph != POLICY:
            raise ApiError(400, [f"drone {i} is in phase {PHASES[ph]!r}; targets are accepted only in 'policy'"])
        # One lock across check + set for ALL drones (R4): two concurrent Go's cannot both pass a separation check
        # against each other's OLD targets.
        with self._target_lock:
            s = self._sample(i)
            prev = None if s is None else s.log[0:3]
            if prev is None:
                raise ApiError(400, [f"drone {i}: no telemetry"])
            problems = check_target(p, i, self.fence_lo, self.fence_hi, prev, z_range=self.z_range) + self._separation(i, p)
            if not problems:
                self._target.set(i, p)
                self._end_track(i, "interrupted by Go")
                self._cancel_mission(i, "a manual Go replaced it")
        if problems:
            self._ui_event(i, "target rejected", "; ".join(problems) + who)
            raise ApiError(400, problems)
        self._ui_event(i, "target", f"go to {np.round(p, 3).tolist()} ({np.linalg.norm(p - prev):.2f} m away){who}")
        return {"ok": True, "problems": [], "target": _v(p)}

    # ---------------------------------------------------------------------------------------- moving marker
    def _steer(self, i, client, take_control, who, what):
        """Common gate for Go-like requests: flying, the controlling window, drone i in phase policy."""
        if not self._flying or self._target is None:
            raise ApiError(400, ["not flying: take off first"])
        self._control(client, take_control, who)
        ph = self._phases()[i]
        if ph != POLICY:
            raise ApiError(400, [f"drone {i} is in phase {PHASES[ph]!r}; {what} only in 'policy'"])
        self._cancel_mission(i, "the marker is now steered by hand")

    def _moving_ok(self):
        if self.moving_block:
            raise ApiError(400, [self.moving_block])

    def stream(self, i, xyz, end=False, client=None, take_control=False, who="") -> dict:
        """Drag live (plan-track.md D5): one dragged point. It is clamped into drone i's allowed target box; the
        marker then moves toward it at <= max_target_speed (LiveTarget.stream: velocity = its exact derivative,
        ~0.2 s catch-up), holds still if no message comes for STREAM_SILENCE_S, and after ``end`` (released) goes to
        that point and stops. n = 2: a point too close to the other drone (or its path) is refused and the marker
        holds where it is. Only the first and the last message of a drag are logged (20 Hz).
        The marker's planned motion (from its current position and velocity, acceleration <= MAX_TARGET_ACCEL) is
        checked against everything the other drone's marker may still do (MM1), with the moving-marker distances."""
        i = self._drone(i)
        p = _xyz(xyz)
        self._moving_ok()
        self._steer(i, client, take_control, who, "drag-live points are accepted")
        tlo, thi = target_box(self.fence_lo, self.fence_hi, TARGET_MARGIN, self.z_range)
        g = np.minimum(np.maximum(p, tlo[i]), thi[i])
        clamped = bool(np.any(np.abs(g - p) > 1e-9))
        held = None
        with self._target_lock:
            tgt = self._target
            plan = tgt.plan_stream(i, g, end=end, max_speed=self.max_target_speed, max_accel=self.max_target_accel)
            mo = plan["motion"]
            sep = self._separation(i, g, motion=mo.remaining(plan["t"]))
            if sep:
                if tgt.motion(i).mode == "stream":                # an ongoing drag: the marker brakes to a stop
                    held = tgt.hold(i, "stream", max_accel=self.max_target_accel)
            else:
                first = tgt.motion(i).mode != "stream" or self._stream_n[i] == 0
                tgt.commit(i, mo, [plan["t"], int(i), g.tolist(), "stream_end" if end else "stream"]
                           if (first or end) else None)
                info = plan
        if sep:
            self._stream_n[i] = 0
            raise ApiError(400, sep + (["the marker holds where it is"] if held is not None else []),
                           held=None if held is None else _v(held))
        self._stream_n[i] += 1
        if first:
            self._end_track(i, "interrupted by drag live")
            self._ui_event(i, "drag live", f"started toward {np.round(g, 3).tolist()}" +
                           (" (clamped into the allowed volume)" if clamped else "") + who)
        if end:
            self._ui_event(i, "drag live", f"released at {np.round(g, 3).tolist()} after {self._stream_n[i]} "
                                           f"message(s){who}")
            self._stream_n[i] = 0
        return {"ok": True, "problems": [], "target": _v(info["pos"]), "target_vel": _v(info["vel"]),
                "goal": _v(g), "clamped": clamped, "capped": info["capped"], "_log": bool(first or end)}

    def _path_from(self, i, spec, start, start_vel=None):
        """Build drone i's preset path from the marker at ``start`` moving at ``start_vel``: the parameters are
        checked FIRST (ranges, acceleration, duration: 400, nothing built; audit mm5), then a moving marker brakes
        (<= MAX_TARGET_ACCEL), the lead-in and the path follow; every point is checked (check_path). Call it WITHOUT
        the target lock. Returns (path, problems)."""
        pre = path_params_problems(spec["kind"], spec["size"], spec["speed"], spec["repeats"], spec["axis"],
                                   max_speed=self.max_target_speed, max_accel=self.max_target_accel)
        if pre:
            raise ApiError(400, pre)
        start = np.asarray(start, float).reshape(3)
        brake = None
        if start_vel is not None and float(np.linalg.norm(start_vel)) > 1e-9:
            brake = brake_traj(start, start_vel, self.max_target_accel)
            start = brake[0][-1]
        try:
            path = build_path(spec["kind"], spec["center"], spec["size"], spec["speed"], spec["repeats"], spec["axis"],
                              start=start, max_speed=self.max_target_speed)
        except ValueError as e:
            raise ApiError(400, [str(e)])
        if brake is not None:                                    # brake first, then the lead-in (no velocity step)
            Pb, Vb = brake
            nb = len(Pb) - 1
            path["P"] = np.vstack([Pb[:-1], path["P"]])
            path["V"] = np.vstack([Vb[:-1], path["V"]])
            path["lead_in_s"] += nb * path["dt"]
            path["duration_s"] = float((len(path["P"]) - 1) * path["dt"])
            path["start"] = Pb[0].tolist()
        tlo, thi = target_box(self.fence_lo, self.fence_hi, TARGET_MARGIN, self.z_range)
        return path, check_path(path, i, tlo, thi, self.max_target_speed, max_accel=self.max_target_accel)

    def _path_separation(self, i, path, est_room=None, tg_room=None, paths_room=None):
        if self.n < 2:
            return []
        if est_room is None:
            est_room, tg_room = self._room_state()
        if paths_room is None:
            paths_room = self._paths_room()
        st_ = max(1, int(round(0.1 / path["dt"])))
        P = np.vstack([path["P"][::st_], path["P"][-1:]]) + np.r_[self.takeoff_xy[i], 0.0]
        return check_moving_separation(i, P, est_room, tg_room, paths_room, from_current=True)

    def start_path(self, i, spec, client=None, take_control=False, who="") -> dict:
        """Preset path (plan-track.md D5): built from the marker's current point (2 s+ lead-in), refused if ANY point
        leaves the allowed volume, is faster than max_target_speed, or comes too close to the other drone (its
        estimate, target, straight path or preset path); else it starts at once."""
        i = self._drone(i)
        self._moving_ok()
        self._steer(i, client, take_control, who, "preset paths are accepted")
        tgt = self._target
        t_s, p_s, v_s, m_s = tgt.state(i)
        path, problems = self._path_from(i, spec, p_s, v_s)          # built OUTSIDE the target lock (mm5)
        t0 = None
        with self._target_lock:
            problems += self._path_separation(i, path)
            if not problems:
                t0 = tgt.start_path(i, path, t0=t_s, expect=m_s)
        if not problems and t0 is None:
            raise ApiError(409, [f"drone {i}'s marker changed while the path was being prepared: try again"])
        desc = (f"{spec['kind']} size {spec['size']:g} m at {spec['speed']:g} m/s x{spec['repeats']} around "
                f"{np.round(spec['center'], 3).tolist()}" + (f" axis {spec['axis']}" if spec["kind"] == "line" else ""))
        if problems:
            self._ui_event(i, "path rejected", desc + ": " + "; ".join(problems) + who)
            raise ApiError(400, problems)
        with self._track_lock:
            self._end_track(i, "replaced by a new path")
            self._track[i] = {"kind": spec["kind"], "t0": t0, "duration_s": path["duration_s"],
                              "lead_in_s": path["lead_in_s"], "done": False, "n": 0, "sum_est": 0.0, "max_est": 0.0,
                              "sum_true": 0.0, "n_true": 0}
        self._stream_n[i] = 0
        self._ui_event(i, "path", f"{desc}: {path['duration_s']:.1f} s incl. {path['lead_in_s']:.1f} s lead-in{who}")
        return {"ok": True, "problems": [], "duration_s": path["duration_s"], "lead_in_s": path["lead_in_s"],
                "max_speed": _f(path["max_speed"]), "hz": 20.0, "target_path": _path_pts(path, 20.0)}

    def hold(self, i, client=None, take_control=False, who="") -> dict:
        """Stop path / stop drag: the marker of drone i stops where it is now (velocity 0)."""
        i = self._drone(i)
        self._steer(i, client, take_control, who, "hold is accepted")
        with self._target_lock:
            p = self._target.hold(i, max_accel=self.max_target_accel)
        self._end_track(i, "stopped (Stop path)")
        self._stream_n[i] = 0
        self._ui_event(i, "hold", f"marker stopped at {np.round(p, 3).tolist()}{who}")
        return {"ok": True, "problems": [], "target": _v(p)}

    def predict(self, i, xyz=None, seconds=6.0, path=None) -> dict:
        i = self._drone(i)
        if path is not None:
            return self._predict_path(i, path)
        p = _xyz(xyz)
        s = self._sample(i)
        lg = None if s is None else s.log.copy()
        if lg is not None and not self._flying and not (math.isfinite(lg[2]) and lg[2] > 0.15):
            # on the ground between flights the x/y estimate is stale (it counts every hand move since the last
            # reset; the takeoff resets it to 0, 0 on the mark): predict from the takeoff point, like the flight will
            lg[0:2] = 0.0
            lg[3:6] = 0.0
        if lg is not None and not (math.isfinite(lg[2]) and lg[2] > 0.15):
            ref = np.array([lg[0], lg[1], self.runner_kw["takeoff_height"]])      # predict starts at takeoff hover
        elif lg is not None:
            ref = lg[0:3]
        else:
            ref = np.array([0.0, 0.0, self.runner_kw["takeoff_height"]])
        est_room, tg_room = self._room_state()
        if lg is not None:                                       # path starts where the prediction starts
            est_room[i] = ref + np.r_[self.takeoff_xy[i], 0.0]
        problems = check_target(p, i, self.fence_lo, self.fence_hi, ref, z_range=self.z_range) + self._separation(i, p, est_room, tg_room)
        if not _num(seconds):
            raise ApiError(400, [f"seconds must be a finite number (got {seconds!r})"])
        seconds = float(np.clip(float(seconds), 0.5, 15.0))
        try:
            out = self.predictor.predict(lg, p, seconds=seconds)
        except RuntimeError as e:                                # worker died / hung: it has been restarted
            raise ApiError(503, [f"preview failed: {e}; try again"])
        return {"ok": not problems, "problems": problems, **out}

    def _predict_path(self, i, spec) -> dict:
        """Preview of a preset path: the same path Go would start (lead-in from the marker's current point when the
        drone flies under the policy, else from the takeoff hover above it), rolled out with the moving marker."""
        s = self._sample(i)
        lg = None if s is None else s.log.copy()
        h = self.runner_kw["takeoff_height"]
        if lg is not None and not (math.isfinite(lg[2]) and lg[2] > 0.15):
            ref = np.array([lg[0], lg[1], h])
        elif lg is not None:
            ref = lg[0:3].copy()
        else:
            ref = np.array([0.0, 0.0, h])
        start, vel = ref, None
        if self._flying and self._target is not None and self._phases()[i] == POLICY:
            _, start, vel, _ = self._target.state(i)
        est_room, tg_room = self._room_state()
        if lg is not None:
            est_room[i] = ref + np.r_[self.takeoff_xy[i], 0.0]
        path, problems = self._path_from(i, spec, start, vel)
        problems = ([self.moving_block] if self.moving_block else []) + problems
        problems += self._path_separation(i, path, est_room, tg_room)
        secs = float(min(path["duration_s"] + 2.0, MAX_PATH_S + 5.0))
        try:
            out = self.predictor.predict(lg, np.hstack([path["P"], path["V"]]), seconds=secs, target_dt=path["dt"],
                                         score_from_s=path["lead_in_s"], out_hz=20.0)
        except RuntimeError as e:
            raise ApiError(503, [f"preview failed: {e}; try again"])
        return {"ok": not problems, "problems": problems, **out, "duration_s": path["duration_s"],
                "lead_in_s": path["lead_in_s"], "max_speed": _f(path["max_speed"]),
                "policy_velocity_aware": self.pinfo["velocity_aware"]}

    # ---------------------------------------------------------------------------------------- Calibrate
    def calibrate(self, client=None, who="") -> dict:
        """On the ground, no motor command: the takeoff's own preflight (radio, firmware, Flow deck, battery,
        telemetry rate and latency), the Kalman reset where the drone stands (= its takeoff mark: x/y back to 0, 0),
        then CAL_STILL_S of watching the estimate (it must stay near 0, 0 and still: a frozen or misreading Flow
        sensor drifts) and the attitude (level). Plus the drone's thrust calibration on file (deploy/drones.json).
        Runs in a thread; /api/state.calibration shows progress and the checklist. The takeoff still runs its own
        preflight and reset: Calibrate is the check you can look at before pressing Go, not a replacement."""
        with self._lock:
            why = self._blocked(for_calibrate=True)
            if why is not None:
                raise ApiError(409, [why])
            self._calibrating = True
            self._calib = {"status": "running", "checks": [], "t": time.time(), "flights": self._flights,
                           "step": "starting"}
        self._ui_event(-1, "calibrate", f"calibration started (propeller test, then sensors; no flight){who}")
        threading.Thread(target=self._calibrate_run, daemon=True, name="calibrate").start()
        return {"ok": True, "status": "running"}

    def _calibrate_run(self):
        from deploy.drones import drone_config
        c = self._calib
        checks = c["checks"]

        def add(i, name, ok, value, msg="", severity="error"):
            checks.append({"drone": i, "name": name, "ok": bool(ok), "value": value, "msg": msg,
                           "severity": severity})
        try:
            fw = self.runner_kw.get("expect_firmware") or _policy_fw(self.policy)
            for i, L in enumerate(self.links):
                c["step"] = f"drone {i}: preflight (radio, firmware, Flow deck, battery)"
                try:
                    L.connect()
                    r = L.preflight(expect_firmware=fw)
                    for ch in r["checks"]:
                        add(i, ch["name"], ch["ok"], ch["value"], ch["msg"] or "", ch["severity"])
                except Exception as e:
                    add(i, "preflight", False, None, repr(e))
            spun = False
            for i, L in enumerate(self.links):
                pt = getattr(L, "propeller_test", None)
                if pt is None:
                    add(i, "motors and props", True, "sim: skipped", "", "warn")
                    continue
                c["step"] = f"drone {i}: spinning each motor in turn (hands clear)"
                self._ui_event(i, "calibrate", "propeller test: the motors spin one by one")
                try:
                    r = pt()
                except Exception as e:
                    r = {"supported": True, "ran": False, "error": repr(e)}
                spun = spun or bool(r.get("ran"))
                if not r.get("supported"):
                    add(i, "motors and props", True, "not available", r.get("error") or "", "warn")
                elif not r.get("ran"):
                    add(i, "motors and props", False, "did not run", (r.get("error") or "") +
                        ": try Calibrate again; check the battery is connected and the drone is not locked "
                        "(power-cycle after an e-stop)", "warn")
                else:
                    ok = r["motors_ok"]
                    bad = [f"M{k + 1}" for k in range(4) if not ok[k]]
                    add(i, "motors and props", not bad, "all 4 pass" if not bad else "FAIL " + ", ".join(bad),
                        "" if not bad else
                        f"{', '.join(bad)} vibrates too much: check that prop for a crack, chip or loose fit, swap "
                        "it, and run Calibrate again (motor 1 = front right, numbering clockwise from above)")
                    c.setdefault("drones", {})[i] = {"propeller_test": r}
            if spun:
                c["step"] = "letting the drone settle after the motor test"
                time.sleep(1.5)
            for i, L in enumerate(self.links):
                c["step"] = f"drone {i}: resetting the position on the mark (keep it still)"
                try:
                    conv = bool(L.reset_estimator())
                except Exception as e:
                    conv, e_msg = False, repr(e)
                else:
                    e_msg = ""
                add(i, "estimator reset", conv, conv, e_msg or ("" if conv else
                    "Kalman estimator did not converge: power-cycle the drone (a frozen Flow sensor does this), "
                    "keep it still on a textured floor"))
            c["step"] = f"watching the estimate for {CAL_STILL_S} s (keep the drone still)"
            t_end = self.clock.now() + CAL_STILL_S
            worst = np.zeros((self.n, 4))                                # |xy| at start, creep, speed, tilt
            first = [None] * self.n
            seen = [False] * self.n
            while self.clock.now() < t_end:
                for i in range(self.n):
                    smp = self._sample(i)
                    if smp is None:
                        continue
                    lg = smp.log
                    seen[i] = True
                    if first[i] is None:
                        first[i] = lg[0:2].copy()
                        worst[i, 0] = float(np.hypot(lg[0], lg[1]))
                    worst[i, 1:] = np.maximum(worst[i, 1:], [float(np.linalg.norm(lg[0:2] - first[i])),
                                                             float(np.linalg.norm(lg[3:6])),
                                                             float(max(abs(lg[6]), abs(lg[7])))])
                time.sleep(0.05)
            for i in range(self.n):
                if not seen[i]:
                    add(i, "telemetry", False, None, "no telemetry after the reset")
                    continue
                if self.mode == "sim":                   # sim_link's reset only waits (cfsim keeps its own frame)
                    add(i, "position reset to 0, 0", True, "sim (not reset)", "", "warn")
                else:
                    add(i, "position reset to 0, 0", worst[i, 0] <= CAL_MAX_XY_M, f"{worst[i, 0] * 100:.1f} cm",
                        "" if worst[i, 0] <= CAL_MAX_XY_M else
                        "the reset did not bring the estimate back to the mark: Calibrate again; if it repeats, "
                        "power-cycle the drone")
                if self.mode == "sim":
                    # cfsim's Flow-deck error model (velocity noise + slow bias, tuned to in-flight drift) keeps running
                    # on the floor, so a parked sim drone reads 0.04-0.1 m/s and creeps whatever the room: report it,
                    # never block on it (the real drone's check is unchanged)
                    add(i, "steady", True, f"sim: {worst[i, 1] * 100:.1f} cm", "", "warn")
                    add(i, "still", True, f"sim: {worst[i, 2]:.3f} m/s", "", "warn")
                else:
                    add(i, "steady", worst[i, 1] <= CAL_MAX_CREEP_M, f"{worst[i, 1] * 100:.1f} cm",
                        "" if worst[i, 1] <= CAL_MAX_CREEP_M else
                        f"estimate crept > {CAL_MAX_CREEP_M * 100:.0f} cm in {CAL_STILL_S} s while still: Flow "
                        "sensor misreading (keep it still; power-cycle; textured floor; clean lens)")
                    add(i, "still", worst[i, 2] <= CAL_MAX_SPEED, f"{worst[i, 2]:.3f} m/s",
                        "" if worst[i, 2] <= CAL_MAX_SPEED else "estimate says it moves while it stands still")
                add(i, "level", worst[i, 3] <= CAL_MAX_TILT_DEG, f"{worst[i, 3]:.1f} deg",
                    "" if worst[i, 3] <= CAL_MAX_TILT_DEG else "put it on a flat floor")
            cfg = drone_config([getattr(L, "uri", "") for L in self.links])
            for i, d in enumerate(cfg):
                if self.mode == "sim":
                    add(i, "thrust calibration", True, "sim", "", "warn")
                elif d.get("source"):
                    add(i, "thrust calibration", True, f"{d['thrust_base']:.0f} ({d['name']})", d["source"], "warn")
                else:
                    add(i, "thrust calibration", False, f"{d['thrust_base']:.0f} (default)",
                        "no C4 thrust check on file for this drone (deploy/drones.json): it flies with the default "
                        "hover thrust", "warn")
            ok = all(ch["ok"] for ch in checks if ch["severity"] == "error")
            c["status"] = "ok" if ok else "failed"
        except Exception as e:                                       # pragma: no cover
            traceback.print_exc()
            add(-1, "calibration", False, None, repr(e))
            c["status"] = "failed"
        finally:
            c["step"] = None
            self._calibrating = False
            bad = [f"D{ch['drone']} {ch['name']}: {ch['msg'] or ch['value']}" for ch in checks
                   if not ch["ok"] and ch["severity"] == "error"]
            self._ui_event(-1, "calibrate", "READY TO FLY (all checks passed)" if c["status"] == "ok" else
                           "NOT READY: " + "; ".join(bad))
            if self.verbose:
                print(f"calibration: {c['status']}" + ("" if not bad else " -- " + "; ".join(bad)), flush=True)

    def _calib_view(self):
        c = self._calib
        if c is None:
            return None
        return {"status": c["status"], "step": c.get("step"), "checks": list(c["checks"]),
                "current": c["flights"] == self._flights, "age_s": _f(time.time() - c["t"], 0)}

    # ---------------------------------------------------------------------------------------- one-click Go
    def mission(self, i, xyz, client=None, confirm_on_marks=False, take_control=False, who="") -> dict:
        """One click: take off (if on the ground), fly drone ``i`` to ``xyz``, land once its estimate has been within
        ARRIVE_TOL_M of it for ARRIVE_HOLD_S (or after ARRIVE_TIMEOUT_S, with a ui event saying it did not arrive).
        On the ground every target check runs BEFORE the takeoff, from the hover point the drone takes off to, so a
        bad marker never starts the motors; the same checks run again, from the real estimate, at the handover.
        Started from the ground, all drones took off for it, so all land with it. In the air (phase policy) it is a
        Go that lands on arrival. Take off / Go / Land / E-STOP keep working exactly as before."""
        i = self._drone(i)
        p = _xyz(xyz)
        if self._flying:
            r = self.set_target(i, xyz, client, take_control, who)       # same checks + lock as Go
            self._mission = {"i": i, "p": p, "stage": "fly", "land_all": False, "t_set": self.clock.now(),
                             "ok_since": None}
            self._ui_event(i, "mission", f"land once within {ARRIVE_TOL_M} m of the marker for {ARRIVE_HOLD_S} s")
            return {**r, "took_off": False}
        hover = np.array([0.0, 0.0, float(self.runner_kw["takeoff_height"])])
        problems = check_target(p, i, self.fence_lo, self.fence_hi, hover, z_range=self.z_range) + self._separation(i, p)
        if problems:
            self._ui_event(i, "target rejected", "; ".join(problems) + who)
            raise ApiError(400, problems)
        r = self.takeoff(None, client, confirm_on_marks, who,
                         mission={"i": i, "p": p, "stage": "takeoff", "land_all": True, "t_set": None,
                                  "ok_since": None})
        self._ui_event(i, "mission", f"take off, fly to {np.round(p, 3).tolist()}, land on arrival{who}")
        return {"ok": True, "problems": [], "target": _v(p), "took_off": True, "controller": r["controller"]}

    def _cancel_mission(self, i, why):
        m = self._mission
        if m is not None and m["i"] == i:
            self._mission = None
            if why:
                self._ui_event(i, "mission", f"auto-land cancelled: {why}")

    def _mission_land(self, m, why):
        self._mission = None
        pol = self._livepol
        if pol is None:
            return
        idx = list(range(self.n)) if m["land_all"] else [m["i"]]
        pol.request_land(idx)
        self._ui_event(m["i"], "land", f"{why} -> landing drone(s) {idx}")

    def _mission_tick(self):
        """Housekeeping (20 Hz, during a flight): drive the one-click Go."""
        m = self._mission
        if m is None or self._target is None:
            return
        i = m["i"]
        ph = self._phases()[i]
        now = self.clock.now()
        if m["stage"] == "takeoff":
            if ph in (0, HL_TAKEOFF, HOLD_LEVEL):
                return                                           # preflight / HL takeoff / handover still running
            if ph != POLICY:                                     # landed / e-stopped / lost before the handover
                self._mission = None
                return
            with self._target_lock:
                s = self._sample(i)
                prev = None if s is None else s.log[0:3]
                problems = (["no telemetry"] if prev is None else
                            check_target(m["p"], i, self.fence_lo, self.fence_hi, prev, z_range=self.z_range) + self._separation(i, m["p"]))
                if not problems:
                    self._target.set(i, m["p"])
            if problems:
                self._mission_land(m, "marker refused at the handover: " + "; ".join(problems))
                return
            m.update(stage="fly", t_set=now, ok_since=None)
            self._ui_event(i, "target", f"go to {np.round(m['p'], 3).tolist()} (one-click Go)")
            return
        if ph != POLICY:                                         # landing already / lost / e-stopped
            self._mission = None
            return
        s = self._sample(i)
        err = float(np.linalg.norm(s.log[0:3] - m["p"])) if s is not None else np.inf
        if err <= ARRIVE_TOL_M:
            if m["ok_since"] is None:
                m["ok_since"] = now
            elif now - m["ok_since"] >= ARRIVE_HOLD_S:
                self._mission_land(m, f"arrived (estimate within {err * 100:.1f} cm of the marker for "
                                      f"{ARRIVE_HOLD_S:.0f} s, {now - m['t_set']:.1f} s after Go)")
                return
        else:
            m["ok_since"] = None
        if now - m["t_set"] > ARRIVE_TIMEOUT_S:
            self._mission_land(m, f"did not arrive within {ARRIVE_TIMEOUT_S:.0f} s (estimate {err:.2f} m from the "
                                  "marker)")

    def _mission_view(self):
        m = self._mission
        if m is None:
            return None
        return {"drone": m["i"], "target": _v(m["p"]), "stage": m["stage"], "land_all": m["land_all"],
                "arrive_tol_m": ARRIVE_TOL_M, "arrive_hold_s": ARRIVE_HOLD_S}

    def land(self, drones=None, client=None, take_control=False, who="") -> dict:
        pol = self._livepol
        if not self._flying or pol is None:
            raise ApiError(409, ["not flying"])
        self._control(client, take_control, who)
        idx = list(range(self.n)) if drones is None else [self._drone(i) for i in drones]
        for j in idx:
            self._cancel_mission(j, None)
        pol.request_land(idx)
        self._ui_event(-1 if drones is None else idx[0] if len(idx) == 1 else -1, "land",
                       f"land requested for drones {idx}{who}")
        return {"ok": True, "drones": idx}

    def estop(self, reason="ui e-stop", who="") -> dict:
        """Never blocks, takes no lock: the sticky flag is set FIRST, then the current kill switch is triggered (the
        runner's callback starts one e-stop thread per link); without an armed runner the links are e-stopped
        directly as well."""
        t0 = time.perf_counter()
        if not self._estop_latched:
            self._estop_latched = reason
        k, r = self._kill, self._runner
        armed = (k is not None and r is not None and self._flying and
                 any(cb == r._on_kill for cb in list(getattr(k, "_cbs", ()))))
        if k is not None:
            k.trigger(reason)                                    # latched: the loop e-stops all at its next tick
        if not armed:                                            # idle / preflight / takeoff being set up:
            self._idle_estop = not self._flying                  # e-stop the links directly as well
            for L in self.links:
                threading.Thread(target=_safe_estop, args=(L,), daemon=True, name=f"ui-estop-{L.name}").start()
        self._ui_event(-1, "estop", reason + who)
        return {"ok": True, "dispatch_ms": round((time.perf_counter() - t0) * 1e3, 3)}

    def save_replay(self, who="") -> dict:
        """POST /api/replay: the sim twin of the last flight (viz/sim_replay.py: the same marker, timing, takeoff and
        landing, flown by the sim) saved as viz/replays/<flight>.json for the replay viewer (/replay.html). On the
        ground only; it runs in its own process, so it never touches the links or the flight loop."""
        with self._lock:
            if self._flying:
                raise ApiError(409, ["flying: land first"])
            lr = self.last_result or {}
        d = lr.get("dir")
        if not d or not (Path(d) / "flight.npz").is_file():
            raise ApiError(409, ["no finished flight to replay yet"])
        src = Path(d).resolve()
        try:
            r = subprocess.run([sys.executable, "-m", "viz.sim_replay", str(src)], cwd=str(ROOT), capture_output=True,
                               text=True, timeout=REPLAY_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            raise ApiError(500, [f"the sim replay took longer than {REPLAY_TIMEOUT_S} s"])
        out = (r.stdout or "").strip().splitlines()
        if not (VIZ / "replays" / f"{src.name}.json").is_file() or r.returncode not in (0, 1):
            tail = ((r.stderr or "") + (r.stdout or "")).strip().splitlines()[-3:]
            raise ApiError(500, ["sim replay failed: " + " | ".join(tail)])
        self._ui_event(-1, "replay", f"sim replay saved: {src.name}{who}")
        return {"ok": True, "name": src.name, "url": f"/replay.html?r={src.name}", "summary": out[-2:]}

    def reset(self, who="") -> dict:
        if self.mode != "sim":
            raise ApiError(400, ["reset is sim only (hardware: power-cycle the drones, restart the server)"])
        with self._lock:
            if self._flying:
                raise ApiError(409, ["flying: land first"])
            self._stop_ticker()
            world = self._sim_factory()
            self.world, self.links, self.clock = world, list(world.links), world.clock
            self.takeoff_xy = world.takeoff_xy()
            self.fence_lo, self.fence_hi = self.room.fence_for(self.takeoff_xy)
            self.runner_kw["takeoff_xy"] = self.takeoff_xy
            self._runner = self._target = self._livepol = self._kill = None
            self._estop_latched = None
            self._idle_estop = False
            with self._ev_lock:                     # the new world's clock restarts at 0: the old world's ui
                self.ui_events = []                 # events (larger t) would sort after every new event (R2)
                self._refusals = None
            self._start_ticker()
            self._ui_event(-1, "reset", "sim world respawned" + who)
        return {"ok": True}

    def _drone(self, i):
        if isinstance(i, bool) or not isinstance(i, int):
            raise ApiError(400, [f"drone must be an integer 0..{self.n - 1} (got {i!r})"])
        if not 0 <= i < self.n:
            raise ApiError(400, [f"drone must be 0..{self.n - 1}"])
        return i

    # ---------------------------------------------------------------------------------------- shutdown
    def close(self, timeout=8.0):
        if self._flying:
            self.estop("server shutdown")
            if self._thread is not None:
                self._thread.join(timeout)
        self._closed.set()
        self._stop_ticker()
        if hasattr(self.predictor, "close"):
            try:
                self.predictor.close()
            except Exception:
                pass
        if self.keyboard is not None:
            try:
                self.keyboard.close()
            except Exception:
                pass
        for L in self.links:
            try:
                L.close()
            except Exception:
                pass

    def wait_idle(self, timeout=30.0) -> bool:
        t_end = time.monotonic() + timeout
        while self._flying and time.monotonic() < t_end:
            time.sleep(0.02)
        return not self._flying


def _stdin_is_tty() -> bool:
    try:
        return bool(sys.stdin is not None and sys.stdin.isatty())
    except Exception:
        return False


def _safe_estop(L):
    try:
        L.emergency_stop()
    except Exception as e:
        print(f"e-stop {L.name}: {e!r}", file=sys.stderr, flush=True)


def _policy_fw(policy):
    from deploy.runner import policy_firmware
    return policy_firmware(policy)[0]


def _safety_max_flight(kw):
    """SafetyConfig.max_flight_s (time since the takeoff COMMAND) that does not cut a --max-flight policy phase short:
    takeoff + settle + max_flight + 10 s, within the validated limit (420 s)."""
    return float(min(420.0, max(120.0, kw["takeoff_duration"] + 1.0 + kw["flight_time_s"] + 10.0)))


def _num(v):
    """A JSON number usable as a float: not a bool, finite, |v| <= 1e9 (huge JSON integers / NaN / Infinity -> the
    caller's 400, never an OverflowError -> 500; audit mm4)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    if isinstance(v, int):
        return -10 ** 9 <= v <= 10 ** 9
    return math.isfinite(v) and abs(v) <= 1e9


def _path_pts(path, hz):
    """Marker positions of a built path every 1/hz s (drawing)."""
    st_ = max(1, int(round(1.0 / (hz * path["dt"]))))
    P = path["P"]
    idx = np.r_[np.arange(0, len(P), st_), len(P) - 1] if (len(P) - 1) % st_ else np.arange(0, len(P), st_)
    return np.round(P[idx], 4).tolist()


def _path_spec(b):
    """Strictly parsed preset-path request: kind, center [x, y, z], size, speed, repeats (default 1), axis."""
    if not isinstance(b, dict):
        raise ApiError(400, ["path must be a JSON object {kind, center, size, speed, repeats, axis}"])
    kind = b.get("kind")
    if not isinstance(kind, str) or kind not in PATH_KINDS:
        raise ApiError(400, [f"kind must be one of {list(PATH_KINDS)} (got {kind!r})"])
    center = _xyz(b.get("center"))
    out = {"kind": kind, "center": center}
    for k in ("size", "speed"):
        v = b.get(k)
        if not _num(v):
            raise ApiError(400, [f"{k} must be a finite number (got {str(v)[:40]!r})"])
        out[k] = float(v)
    rep = b.get("repeats", 1)
    if isinstance(rep, bool) or not isinstance(rep, int) or not -10 ** 9 <= rep <= 10 ** 9:
        raise ApiError(400, [f"repeats must be an integer (got {str(rep)[:40]!r})"])
    out["repeats"] = rep
    axis = b.get("axis", "x")
    if not isinstance(axis, str) or axis not in PATH_AXES:
        raise ApiError(400, [f"axis must be one of {list(PATH_AXES)} (got {axis!r})"])
    out["axis"] = axis
    return out


def _xyz(xyz):
    if not (isinstance(xyz, list) and len(xyz) == 3 and all(_num(v) for v in xyz)):
        raise ApiError(400, [f"xyz must be a list of 3 finite numbers [x, y, z] in metres (got {str(xyz)[:80]!r})"])
    p = np.asarray(xyz, float)
    if not np.all(np.isfinite(p)):
        raise ApiError(400, ["xyz must be finite"])
    return p


# ------------------------------------------------------------------------------------------------ build (= deploy.fly)
# The simulated room (sim mode's SimWorld and the Preview predictor): 5 m tall, so MLP 2.5's targets (<= 3.5 m) have
# headroom; the fence (--room) still limits where the marker may go. cfsim's own default room is 6 x 6 x 3 m.
SIM_ROOM = {"size_x": 6.0, "size_y": 6.0, "height": 5.0}


def build(argv=None, *, sim_world_kwargs=None, heartbeat_s=HEARTBEAT_S):
    """Parse ``argv`` and build a MissionControl exactly like deploy.fly.main builds its runner (same flags, same
    refusals, same order). Returns the MissionControl, or an int exit code (2 = refused); raises SystemExit for the
    argument errors deploy.fly also exits on. Nothing touches cflib/USB before the URI and geometry checks pass."""
    a = build_parser().parse_args(argv)
    if a.margin < 0.5:
        raise SystemExit("--margin must be >= 0.5 m")
    if not a.sim:
        if a.takeoff_xy is None:
            raise SystemExit("--takeoff-xy is required on hardware (measure where each drone stands)")
        if a.room is None:
            raise SystemExit("--room XMIN XMAX YMIN YMAX HEIGHT is required on hardware (the geofence is built "
                             "from it; there is no safe default room)")
    links, keyboard, world, sim_factory = [], None, None, None
    ok = False
    try:
        n = a.n if a.sim else len(a.uris)
        try:
            policy = load_policy(a.policy, n, a.rate)          # ui.live: + 'expert-track' (TrackingExpert)
        except Exception as e:
            return _refuse(f"{type(e).__name__}: {e}")
        try:
            if a.sim:
                from deploy.sim_link import SimWorld
                swk = dict(sim_world_kwargs or {})
                ek = dict(swk.get("env_kwargs") or {})
                ek.setdefault("room", dict(SIM_ROOM))          # 5 m tall sim room (walls 6 x 6 m, cfsim default)
                swk["env_kwargs"] = ek

                def sim_factory():
                    return SimWorld(n_drones=n, seed=a.seed, pacing="realtime", cmd_hz=int(round(a.rate)), **swk)

                world = sim_factory()
                links, clock = world.links, world.clock
                takeoff_xy = world.takeoff_xy()
            else:
                bad = [u for u in a.uris if not URI_RE.fullmatch(u)]
                if bad:                              # checked before cflib is touched (no USB scan)
                    raise ValueError(f"not a Crazyradio URI: {' '.join(bad)} (expected e.g. radio://0/80/2M/E7E7E7E701)")
                if not a.no_keyboard and not _stdin_is_tty():
                    # KeyboardKillSwitch silently reads nothing without a terminal (IDE run configs, nohup, pipes)
                    raise ValueError("the terminal kill switch needs an interactive terminal (stdin is not a tty): "
                                     "start the server from a terminal, or pass --no-keyboard to fly without it")
                from deploy.cflib_link import CflibLink, init_drivers
                init_drivers()
                from deploy.fly import FLOW_LOG_VARS
                links = [CflibLink(u, name=f"cf{i}", extra_log_vars=FLOW_LOG_VARS if a.log_flow else ())
                         for i, u in enumerate(a.uris)]
                clock = links[0].clock
                for L in links[1:]:
                    L.clock = clock
        except Exception as e:
            return _refuse(f"could not set up the links: {type(e).__name__}: {e}")
        if a.takeoff_xy is not None:
            if len(a.takeoff_xy) != 2 * n:
                raise SystemExit(f"--takeoff-xy needs {2 * n} numbers")
            takeoff_xy = np.asarray(a.takeoff_xy, float).reshape(n, 2)
        room = RoomConfig(margin_xy=a.margin) if a.room is None else RoomConfig(
            x=(a.room[0], a.room[1]), y=(a.room[2], a.room[3]), height=a.room[4], margin_xy=a.margin)
        hover = a.takeoff_height if a.height is None else a.height
        name = a.name or f"ui_{'sim_' if a.sim else ''}{Path(a.policy).stem}"
        kw = dict(rate_hz=a.rate, room=room, takeoff_xy=takeoff_xy, name=name, out_dir=a.out,
                  takeoff=a.takeoff, takeoff_height=a.takeoff_height, takeoff_duration=a.takeoff_duration, land_duration=a.land_duration or None, land_cutoff=a.land_cutoff or None,
                  flight_time_s=a.max_flight, fallback=None if a.fallback == "none" else "expert",
                  verbose=not a.quiet, allow_metadata_mismatch=a.allow_metadata_mismatch,
                  metadata={"argv": list(sys.argv if argv is None else argv), "ui": True})
        # the same pre-connection checks the runner does before every flight (policy metadata, geometry, targets)
        try:
            lo, hi = room.fence_for(takeoff_xy)
            probe = FlightRunner(links, LivePolicy(policy, n), LiveTarget(n, [0.0, 0.0, hover]), clock=clock,
                                 kill_switch=KillSwitch(), **{**kw, "verbose": False})
        except ValueError as e:                          # e.g. the margin leaves no fence at all
            return _refuse(str(e))
        problems = probe.static_checks()
        tlo, thi = target_box(lo, hi, TARGET_MARGIN, Z_RANGE)
        bad_h = [i for i in range(n) if not (tlo[i, 2] <= hover <= thi[i, 2])]
        if bad_h:
            problems.append(f"--height {hover} m outside the allowed target heights "
                            f"{np.round([tlo[bad_h[0], 2], thi[bad_h[0], 2]], 2).tolist()} (training range "
                            f"{list(Z_RANGE)}, >= {TARGET_MARGIN} m below the fence ceiling)")
        if problems:
            return _refuse("\n  ".join(problems))
        if not a.sim:
            if not a.no_keyboard:
                keyboard = KeyboardKillSwitch()
            for L in links:                              # stay connected for the whole session (live telemetry)
                try:
                    L.connect()
                except Exception as e:
                    return _refuse(f"could not connect to {L.name} ({L.uri}): {e!r}")
        mc = MissionControl(mode="sim" if a.sim else "hardware", n=n, policy=policy, policy_spec=a.policy,
                            rate_hz=a.rate, room=room, takeoff_xy=takeoff_xy, links=links, clock=clock,
                            runner_kw=kw, hover_height=hover, max_flight_s=a.max_flight, world=world,
                            sim_factory=sim_factory, keyboard=keyboard, heartbeat_s=heartbeat_s,
                            verbose=not a.quiet, argv=list(sys.argv if argv is None else argv),
                            terminal_kill=keyboard is not None and _stdin_is_tty())
        mc.port = a.port
        ok = True
        return mc
    finally:
        if not ok:
            if keyboard is not None:
                keyboard.close()
            for L in links:
                try:
                    L.close()
                except Exception:
                    pass


# ------------------------------------------------------------------------------------------------ HTTP
class Handler(BaseHTTPRequestHandler):
    """Request checks (plan-ui.md fix round 1, audit B1), in this order, before anything happens:
      Host must be 127.0.0.1:<port> or localhost:<port> (DNS rebinding) -> 403, every request incl. static files;
      Origin, when present, must be http://127.0.0.1:<port> or http://localhost:<port> -> 403;
      /api/*: header X-CF-Token = the per-process token served inside index.html -> 403 (a custom header forces a
        CORS preflight on any cross-origin page; OPTIONS is always answered 403 without Access-Control-* headers);
      POST except /api/estop: Content-Type application/json -> 415;
      X-CF-Client, when present, must match [A-Za-z0-9_-]{1,64} -> 400.
    /api/estop needs only Host/Origin/token: it fires before its body is read (the body is never read)."""
    server_version = "cfsim-ui/1"
    mc: MissionControl = None            # set on the subclass made by make_server

    def log_message(self, fmt, *args):   # 20 Hz polling: keep the terminal for runner events
        pass

    # ---------------------------------------------------------------------------------------- plumbing
    def _send(self, status, body: bytes, ctype="application/json", extra=()):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
        self.send_header("Referrer-Policy", "no-referrer")
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)
        self._status = status

    def _json(self, status, obj):
        self._send(status, json.dumps(obj, allow_nan=False).encode())

    def _port(self):
        return self.server.server_address[1]

    def _who(self):
        o = self.headers.get("Origin")
        return (f" [client {self.headers.get('X-CF-Client') or '-'} @ {self.client_address[0]}:"
                f"{self.client_address[1]}, origin {o or '-'}]")

    def _client(self):
        c = self.headers.get("X-CF-Client")
        if c is None:
            return None
        if not CLIENT_RE.fullmatch(c):
            raise ApiError(400, ["X-CF-Client must match [A-Za-z0-9_-]{1,64}"])
        return c

    def _guard(self, api: bool):
        """Host / Origin (all requests) and token (API) checks; raises ApiError(403)."""
        port = self._port()
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        h = self.headers.get("Host")
        if h not in hosts:
            raise ApiError(403, [f"Host {h!r} refused (only {sorted(hosts)})"])
        o = self.headers.get("Origin")
        if o is not None and o not in {f"http://{x}" for x in hosts}:
            raise ApiError(403, [f"Origin {o!r} refused"])
        if api:
            tok = self.headers.get("X-CF-Token") or ""
            if not hmac.compare_digest(tok.encode(), self.mc.token.encode()):
                raise ApiError(403, ["missing or wrong X-CF-Token (reload the page served by this server)"])

    def _body(self):
        ct = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ct != "application/json":
            raise ApiError(415, ["Content-Type must be application/json"])
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise ApiError(400, ["bad Content-Length"])
        if n < 0 or n > MAX_BODY:
            raise ApiError(413 if n > 0 else 400, ["bad Content-Length"])
        if n == 0:
            return {}
        self.connection.settimeout(2.0)                  # a short body must not hold a thread forever
        try:
            raw = self.rfile.read(n)
        except (socket.timeout, OSError):
            raise ApiError(400, ["body shorter than Content-Length"])
        try:
            d = json.loads(raw or b"{}")
        except Exception:
            raise ApiError(400, ["body is not valid JSON"])
        if not isinstance(d, dict):
            raise ApiError(400, ["body must be a JSON object"])
        return d

    def _log(self, method, path, problems=None):
        if not self.mc.verbose:
            return
        st = getattr(self, "_status", "?")
        print(f"[http] {method} {path} -> {st}{self._who()}" + (f": {'; '.join(problems)}" if problems else ""),
              flush=True)

    def _error(self, method, path, e: "ApiError"):
        self._json(e.status, {"ok": False, "problems": e.problems, **e.extra})
        if e.status in (403, 415) or (path in STATE_CHANGING and path not in ("/api/target", "/api/path", "/api/mission")):
            # coalesced (R1): a flood of refused requests is one event + one log line per second, not one each
            if self.mc.refused(f"{method} {path} -> {e.status}: {'; '.join(e.problems)}{self._who()}",
                               self.headers.get("Origin") or "-"):
                self._log(method, path, e.problems)
        elif method == "POST":
            self._log(method, path, e.problems)

    # ---------------------------------------------------------------------------------------- methods
    def do_OPTIONS(self):                # never approve a CORS preflight
        self._send(403, b'{"ok": false, "problems": ["cross-origin requests are not allowed"]}')
        self._log("OPTIONS", urlparse(self.path).path)

    def do_GET(self):
        path = urlparse(self.path).path
        try:
            self._guard(api=path.startswith("/api/"))
            if path == "/api/config":
                return self._json(200, self.mc.config())
            if path == "/api/state":
                return self._json(200, self.mc.state(self._client()))
            if path.startswith("/api/"):
                return self._json(404, {"ok": False, "problems": [f"unknown endpoint {path}"]})
            return self._static(path)
        except ApiError as e:
            return self._error("GET", path, e)
        except Exception as e:
            traceback.print_exc()
            return self._json(500, {"ok": False, "problems": [f"server error: {e!r}"]})

    def do_POST(self):
        path = urlparse(self.path).path
        mc = self.mc
        try:
            self._guard(api=True)
            who = self._who()
            if path == "/api/estop":                     # fire first; the body is never read (audit m2)
                r = mc.estop("ui e-stop", who)
                self._json(200, r)
                return self._log("POST", path)
            client = self._client()
            b = self._body()
            if path in STEERING and client is None:
                raise ApiError(400, ["X-CF-Client header required"])
            quiet = False
            if path == "/api/takeoff":
                r = mc.takeoff(_drones(b.get("drones")), client, _flag(b, "confirm_on_marks"), who)
            elif path == "/api/calibrate":
                r = mc.calibrate(client, who)
            elif path == "/api/mission":
                r = mc.mission(_req(b, "drone"), _req(b, "xyz"), client, _flag(b, "confirm_on_marks"),
                               _flag(b, "take_control"), who)
            elif path == "/api/target":
                r = mc.set_target(_req(b, "drone"), _req(b, "xyz"), client, _flag(b, "take_control"), who)
            elif path == "/api/stream":
                r = mc.stream(_req(b, "drone"), _req(b, "xyz"), _flag(b, "end"), client, _flag(b, "take_control"),
                              who)
                quiet = not r.pop("_log", True)                 # 20 Hz: only a drag's first / last message
            elif path == "/api/path":
                r = mc.start_path(_req(b, "drone"), _path_spec(b), client, _flag(b, "take_control"), who)
            elif path == "/api/hold":
                r = mc.hold(_req(b, "drone"), client, _flag(b, "take_control"), who)
            elif path == "/api/predict":
                if "path" in b:
                    r = mc.predict(_req(b, "drone"), path=_path_spec(b["path"]))
                else:
                    sec = b.get("seconds", 6.0)
                    if not _num(sec):
                        raise ApiError(400, ["seconds must be a number"])
                    r = mc.predict(_req(b, "drone"), _req(b, "xyz"), sec)
            elif path == "/api/land":
                r = mc.land(_drones(b.get("drones")), client, _flag(b, "take_control"), who)
            elif path == "/api/reset":
                r = mc.reset(who)
            elif path == "/api/replay":
                r = mc.save_replay(who)
            else:
                raise ApiError(404, [f"unknown endpoint {path}"])
            self._json(200, r)
            if not quiet:
                self._log("POST", path)
        except ApiError as e:
            return self._error("POST", path, e)
        except Exception as e:
            traceback.print_exc()
            return self._json(500, {"ok": False, "problems": [f"server error: {e!r}"]})

    def _static(self, path):
        rel = "index.html" if path in ("", "/") else path.lstrip("/")
        base = STATIC
        if rel == "replay.html" or (rel.startswith("replays/") and rel.count("/") == 1 and rel.endswith(".json")):
            base = VIZ                                   # the replay viewer + saved replays (viz/)
        f = (base / rel).resolve()
        if base.resolve() not in f.parents or not f.is_file():
            return self._send(404, b"not found", "text/plain")
        ctype = mimetypes.guess_type(str(f))[0] or "application/octet-stream"
        if f.suffix == ".js":
            ctype = "text/javascript"
        body = f.read_bytes()
        if f.name == "index.html":
            body = body.replace(TOKEN_PLACEHOLDER, self.mc.token.encode())
        return self._send(200, body, ctype + ("; charset=utf-8" if ctype.startswith("text/") else ""))


def _req(b, key):
    if key not in b:
        raise ApiError(400, [f"missing {key!r}"])
    return b[key]


def _flag(b, key):
    v = b.get(key, False)
    if not isinstance(v, bool):
        raise ApiError(400, [f"{key} must be true or false"])
    return v


def _drones(v):
    if v is None:
        return None
    if not (isinstance(v, list) and v and all(isinstance(i, int) and not isinstance(i, bool) for i in v)):
        raise ApiError(400, ["drones must be null or a non-empty list of drone indices"])
    return sorted(set(v))


class _Server(ThreadingHTTPServer):
    request_queue_size = 128     # listen backlog (default 5): a request flood must not reset the page's own requests


def make_server(mc: MissionControl, port: int = DEFAULT_PORT) -> ThreadingHTTPServer:
    """HTTP server bound to 127.0.0.1 ONLY (port 0 = any free port)."""
    h = type("BoundHandler", (Handler,), {"mc": mc})
    httpd = _Server((HOST, int(port)), h)
    httpd.daemon_threads = True
    mc.port = httpd.server_address[1]
    return httpd


def warm_up(mc: MissionControl):
    """JIT/caches: one short offline rollout so the first Preview is fast."""
    t = time.perf_counter()
    mc.predictor.predict(None, [0.0, 0.0, mc.hover_height], seconds=0.3)
    return time.perf_counter() - t


def main(argv=None) -> int:
    mc = build(argv)
    if isinstance(mc, int):
        return mc
    httpd = None

    why = ["Ctrl-C"]

    def _term(signum, frame):     # SIGTERM / SIGHUP: same path as Ctrl-C = e-stop if flying (like deploy.fly Ctrl-C)
        why[0] = signal.Signals(signum).name
        raise KeyboardInterrupt

    import signal
    for sig in (signal.SIGTERM, signal.SIGHUP):
        try:
            signal.signal(sig, _term)
        except (ValueError, OSError):                    # not the main thread
            pass
    try:
        dt = warm_up(mc)
        httpd = make_server(mc, mc.port)
        host, port = httpd.server_address[:2]
        banner = ("SIM" if mc.mode == "sim" else
                  "REAL DRONES -- terminal kill switch: space / esc / q / enter, or Ctrl-C" if mc.terminal_kill else
                  "REAL DRONES -- NO terminal kill switch (--no-keyboard): Ctrl-C or the page's E-STOP")
        print(f"mission control ({banner}): http://{host}:{port}/  ({mc.n} drone(s), policy {mc.policy_spec}, "
              f"warm-up {dt:.1f} s; fence lo {np.round(mc.fence_lo, 2).tolist()} hi "
              f"{np.round(mc.fence_hi, 2).tolist()})", flush=True)
        httpd.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        if mc._flying:
            mc.estop(why[0])
        print("\nshutting down", flush=True)
    finally:
        if httpd is not None:
            httpd.server_close()
        mc.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
