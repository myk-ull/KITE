"""Safety layer of the FlightRunner: always on, thresholds validated, no switch to disable it.

Triggers (each is latched per drone and logged with its reason):
  kill switch (keyboard space/esc/q, Ctrl-C)  -> EMERGENCY STOP all drones (supervisor port: motors off, locked). The
                                                keyboard thread e-stops every link itself, one thread per link, without
                                                waiting for the control loop (audit-deploy M1)
  geofence (estimate outside the box)          -> land (HL commander)
  tilt > warn_tilt_deg (35) for warn_tilt_s (0.1 s) -> land (HL commander; the supervisor still allows HL commands:
                                                canFly in Flying/WarningLevelOut, supervisor.c L132-139)
  tilt > max_tilt_deg (45)                     -> stop motors (generic STOP setpoint, repeated every tick)
  telemetry age > stale_s (0.1 s)              -> land at once via HL (it flies on the drone's own estimate);
                                                stale_hold_s (default 0, max 0.1 s) of open-loop hold-level first
  sample age > max_sample_age_s (40 ms) or downlink transit > its ground baseline + max_transit_growth_s (30 ms),
               for backlog_s (0.2 s)           -> land ("backlog": on-drone TX queue, invisible to the stale check)
  link declared lost by the backend            -> that drone is "lost" (nothing reaches it); the peer lands at once
  1 s moving mean of vbat < min_vbat (3.2 V under load), not in the first battery_grace_s (2 s) after the takeoff
               command                         -> land (the firmware itself never lands on low battery:
                                                pm_stm32f4.c only sets pm.state lowPower after 5 s < 3.2 V, LED/sound)
  non-finite policy action                     -> switch that drone to the fallback (expert); no fallback or
                                                   non-finite fallback -> land
  time in the air > max_flight_s               -> land
  two drones closer than min_separation_m (room frame; needs takeoff positions) -> land both
  HL takeoff not reached at handover (z < 0.5 h or |vz| > 0.2 m/s) -> land
With ``land_all_on_trigger`` (default) any flight-ending trigger on one drone also lands the other ("peer").

Frames: the estimate is in each drone's TAKEOFF frame (Flow deck: origin = where it was when the Kalman filter was
reset, heading = its heading then). ``RoomConfig.fence_for`` turns a room box (room frame) + the takeoff positions
into per-drone boxes, ASSUMING each drone was placed facing the room's +x axis (docs/deploy.md runbook).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass, field

import numpy as np

# actions, most severe first
ESTOP, STOP, LAND, HOLD, FALLBACK = "estop", "stop", "land", "hold_land", "fallback"
SEVERITY = {ESTOP: 4, STOP: 3, LAND: 2, HOLD: 1, FALLBACK: 0}
KINDS = ("kill", "geofence", "tilt", "stale", "battery", "nan_action", "max_time", "separation", "peer",
         "link_error", "fallback_nan", "link_lost", "backlog", "tilt_warn", "takeoff", "link_slow",
         "manual_land")                                                                          # append only
NONFATAL_KINDS = ("info", "link_slow", "manual_land")   # events that do not make a flight "not ok"
KIND_CODE = {k: i + 1 for i, k in enumerate(KINDS)}


@dataclass
class RoomConfig:
    """Room box in the room frame (x forward, y left, z up, origin anywhere on the floor) [m]."""
    x: tuple = (-3.0, 3.0)
    y: tuple = (-3.0, 3.0)
    height: float = 3.0
    margin_xy: float = 1.5
    margin_z: float = 0.5

    def fence_for(self, takeoff_xy) -> tuple:
        """(N, 2) takeoff positions in the room frame -> (lo (N,3), hi (N,3)) fence in each takeoff frame."""
        p = np.atleast_2d(np.asarray(takeoff_xy, float))[:, :2]
        lo = np.column_stack([self.x[0] + self.margin_xy - p[:, 0], self.y[0] + self.margin_xy - p[:, 1],
                              np.full(len(p), -1.0)])
        hi = np.column_stack([self.x[1] - self.margin_xy - p[:, 0], self.y[1] - self.margin_xy - p[:, 1],
                              np.full(len(p), self.height - self.margin_z)])
        if np.any(hi[:, :2] <= lo[:, :2]):
            raise ValueError(f"room {self.x} x {self.y} with margin {self.margin_xy} m leaves no fence for takeoff "
                             f"positions {p.tolist()}")
        return lo, hi


def takeoff_clearance(lo, hi) -> np.ndarray:
    """(N,) horizontal distance of each drone's takeoff point (0, 0) from its own fence wall [m] (< 0: outside)."""
    lo = np.atleast_2d(lo)
    hi = np.atleast_2d(hi)
    return np.min(np.column_stack([-lo[:, 0], hi[:, 0], -lo[:, 1], hi[:, 1]]), axis=1)


@dataclass
class SafetyConfig:
    fence_lo: np.ndarray | None = None      # (N, 3) takeoff frame; None -> must be set by the runner
    fence_hi: np.ndarray | None = None
    takeoff_xy: np.ndarray | None = None    # (N, 2) room frame (separation check)
    max_tilt_deg: float = 45.0
    warn_tilt_deg: float = 35.0             # > this for warn_tilt_s -> HL land (normal flight: p99 ~29 deg in cfsim)
    warn_tilt_s: float = 0.10
    stale_s: float = 0.100
    stale_hold_s: float = 0.0               # 0 = land at once (audit m9); the HL land runs on the drone's estimate
    max_sample_age_s: float = 0.040         # backlog check (audit M2): sample age (t - t_fw on the ground baseline)
    max_transit_growth_s: float = 0.030     # ... or t_rx - t_fw grown over its ground baseline
    backlog_s: float = 0.20                 # ... for this long -> land
    min_vbat: float = 3.2
    vbat_debounce_s: float = 1.0            # 1 s MOVING MEAN of vbat (takeoff/manoeuvre sag lasts < 1 s; audit m8)
    battery_grace_s: float = 2.0            # no battery check in the first 2 s after the takeoff command
    max_flight_s: float = 120.0
    min_separation_m: float = 0.40
    land_all_on_trigger: bool = True
    ignore_tilt_below_z: float = -1.0       # tilt check active everywhere by default

    # limits that make the checks meaningful; the CLI cannot loosen beyond them
    LIMITS = {"max_tilt_deg": (10.0, 60.0), "warn_tilt_deg": (10.0, 60.0), "warn_tilt_s": (0.0, 0.5),
              "stale_s": (0.02, 0.30), "stale_hold_s": (0.0, 0.1), "max_sample_age_s": (0.02, 0.20),
              "max_transit_growth_s": (0.01, 0.20), "backlog_s": (0.05, 1.0),
              "min_vbat": (3.0, 3.7), "vbat_debounce_s": (0.0, 5.0), "battery_grace_s": (0.0, 5.0), "max_flight_s": (1.0, 420.0),
              "min_separation_m": (0.2, 3.0)}

    def validate(self, n: int):
        for k, (lo, hi) in self.LIMITS.items():
            v = getattr(self, k)
            if not (lo <= v <= hi):
                raise ValueError(f"SafetyConfig.{k} = {v} outside the allowed range [{lo}, {hi}]")
        if self.warn_tilt_deg > self.max_tilt_deg:
            raise ValueError("SafetyConfig.warn_tilt_deg must be <= max_tilt_deg")
        if self.fence_lo is None or self.fence_hi is None:
            raise ValueError("SafetyConfig needs a geofence (RoomConfig.fence_for(takeoff_xy))")
        self.fence_lo = np.broadcast_to(np.asarray(self.fence_lo, float), (n, 3)).copy()
        self.fence_hi = np.broadcast_to(np.asarray(self.fence_hi, float), (n, 3)).copy()
        if np.any(self.fence_hi <= self.fence_lo):
            raise ValueError("empty geofence")
        if self.takeoff_xy is not None:
            self.takeoff_xy = np.asarray(self.takeoff_xy, float).reshape(n, 2)

    def as_dict(self):
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, np.ndarray):
                d[k] = v.tolist()
        return d


@dataclass
class Trigger:
    t: float
    drone: int
    kind: str
    action: str
    reason: str

    def as_dict(self):
        return {"t": self.t, "drone": self.drone, "kind": self.kind, "action": self.action, "reason": self.reason}


def tilt_deg(roll_deg, pitch_deg):
    """Angle between body z and world z from roll/pitch [deg] (ZYX Euler): cos(tilt) = cos(roll) cos(pitch)."""
    r = np.radians(roll_deg)
    p = np.radians(pitch_deg)
    return np.degrees(np.arccos(np.clip(np.cos(r) * np.cos(p), -1.0, 1.0)))


class SafetyMonitor:
    """Stateless thresholds + per-drone latches/debounce. ``check`` returns NEW triggers only."""

    def __init__(self, cfg: SafetyConfig, n: int):
        cfg.validate(n)
        self.cfg = cfg
        self.n = n
        self.fired = [set() for _ in range(n)]
        self._vbat_win = [deque() for _ in range(n)]       # (t, vbat) within the last vbat_debounce_s
        self._vbat_t0 = np.full(n, np.nan)                 # when the current uninterrupted window started
        self._tilt_since = np.full(n, np.nan)
        self._backlog_since = np.full(n, np.nan)

    def _new(self, out, t, i, kind, action, reason):
        if kind in self.fired[i]:
            return
        self.fired[i].add(kind)
        out.append(Trigger(float(t), int(i), kind, action, reason))

    def vbat_mean(self, i):
        w = self._vbat_win[i]
        return float(np.mean([v for _, v in w])) if w else float("nan")

    def check(self, t: float, logs: np.ndarray, ages: np.ndarray, airborne: np.ndarray, t_air: np.ndarray,
              monitored: np.ndarray, sample_ages=None, transit_excess=None) -> list:
        """logs (N, 13); ages (N,) telemetry receive age t - t_rx [s]; airborne (N,) bool (motors commanded); t_air
        (N,) time since takeoff command [s]; monitored (N,) bool (drones whose flight is not over); optional
        sample_ages (N,) t - (t_fw + ground transit baseline) [s] and transit_excess (N,) (t_rx - t_fw) - ground
        baseline [s] (NaN = unknown: no backlog check)."""
        c = self.cfg
        out = []
        stale_action = HOLD if c.stale_hold_s > 0 else LAND
        for i in range(self.n):
            if not monitored[i]:
                self._vbat_win[i].clear()
                self._vbat_t0[i] = np.nan
                continue
            lg = logs[i]
            if not math.isfinite(ages[i]) or ages[i] > c.stale_s:
                self._new(out, t, i, "stale", stale_action,
                          f"telemetry age {ages[i] * 1e3:.0f} ms > {c.stale_s * 1e3:.0f} ms")
                continue                                    # nothing below is trustworthy on stale data
            if not np.all(np.isfinite(lg)):
                self._new(out, t, i, "stale", stale_action, "non-finite telemetry")
                continue
            # downlink backlog (M2): fresh packets, old measurements
            sa = np.nan if sample_ages is None else float(sample_ages[i])
            te = np.nan if transit_excess is None else float(transit_excess[i])
            lagging = (math.isfinite(sa) and sa > c.max_sample_age_s) or (math.isfinite(te) and
                                                                          te > c.max_transit_growth_s)
            if lagging:
                if np.isnan(self._backlog_since[i]):
                    self._backlog_since[i] = t
                if t - self._backlog_since[i] >= c.backlog_s - 1e-9:
                    self._new(out, t, i, "backlog", LAND,
                              f"sample age {sa * 1e3:.0f} ms (> {c.max_sample_age_s * 1e3:.0f}) / downlink transit "
                              f"+{te * 1e3:.0f} ms over the ground baseline (> {c.max_transit_growth_s * 1e3:.0f}) "
                              f"for {c.backlog_s} s: telemetry backlog on the drone")
            else:
                self._backlog_since[i] = np.nan
            tl = float(tilt_deg(lg[6], lg[7]))
            if tl > c.max_tilt_deg and lg[2] > c.ignore_tilt_below_z:
                self._new(out, t, i, "tilt", STOP, f"tilt {tl:.0f} deg > {c.max_tilt_deg:.0f} deg")
            if tl > c.warn_tilt_deg and lg[2] > c.ignore_tilt_below_z:
                if np.isnan(self._tilt_since[i]):
                    self._tilt_since[i] = t
                if t - self._tilt_since[i] >= c.warn_tilt_s - 1e-9:
                    self._new(out, t, i, "tilt_warn", LAND, f"tilt {tl:.0f} deg > {c.warn_tilt_deg:.0f} deg for "
                                                            f"{c.warn_tilt_s} s")
            else:
                self._tilt_since[i] = np.nan
            p = lg[0:3]
            if np.any(p < c.fence_lo[i]) or np.any(p > c.fence_hi[i]):
                self._new(out, t, i, "geofence", LAND,
                          f"estimate {np.round(p, 2).tolist()} outside {np.round(c.fence_lo[i], 2).tolist()}.."
                          f"{np.round(c.fence_hi[i], 2).tolist()}")
            if airborne[i] and t_air[i] >= c.battery_grace_s:
                w = self._vbat_win[i]
                if np.isnan(self._vbat_t0[i]):
                    self._vbat_t0[i] = t
                w.append((t, float(lg[12])))
                while w and w[0][0] <= t - c.vbat_debounce_s:
                    w.popleft()
                if not w:
                    w.append((t, float(lg[12])))
                vm = self.vbat_mean(i)
                if t - self._vbat_t0[i] >= c.vbat_debounce_s - 1e-9 and vm < c.min_vbat:
                    self._new(out, t, i, "battery", LAND, f"vbat {c.vbat_debounce_s} s mean {vm:.2f} V < "
                                                          f"{c.min_vbat} V")
            else:
                self._vbat_win[i].clear()
                self._vbat_t0[i] = np.nan
            if airborne[i] and t_air[i] > c.max_flight_s:
                self._new(out, t, i, "max_time", LAND, f"flight time {t_air[i]:.1f} s > {c.max_flight_s} s")
        if c.takeoff_xy is not None and self.n > 1:
            room = c.takeoff_xy + logs[:, 0:2]
            for i in range(self.n):
                for j in range(i + 1, self.n):
                    if not (monitored[i] and monitored[j] and airborne[i] and airborne[j]):
                        continue
                    d = float(np.hypot(*(room[i] - room[j])))
                    if math.isfinite(d) and d < c.min_separation_m:
                        for k in (i, j):
                            self._new(out, t, k, "separation", LAND,
                                      f"drones {i},{j} {d:.2f} m apart < {c.min_separation_m} m")
        return out


# ------------------------------------------------------------------------------------------------------- kill switch
class KillSwitch:
    """Programmatic kill switch: ``trigger(reason)``; the runner calls ``poll(t)`` every tick and registers a callback
    (``add_callback``) that e-stops every link at once, in the thread that triggers (audit-deploy M1: the keyboard
    thread must not wait for a control loop that may be stuck)."""

    def __init__(self):
        self._reason = None
        self._land_reason = None
        self._cbs = []
        import threading
        self._lock = threading.Lock()

    def add_callback(self, cb):
        self._cbs.append(cb)

    def remove_callback(self, cb):
        if cb in self._cbs:
            self._cbs.remove(cb)

    def trigger(self, reason: str = "kill switch"):
        with self._lock:
            if self._reason is not None:
                return
            self._reason = reason
        for cb in list(self._cbs):
            try:
                cb(reason)
            except Exception as e:                     # a callback must never stop the others
                import sys
                print(f"kill callback failed: {e!r}", file=sys.stderr)

    def poll(self, t: float):
        return self._reason

    def request_land(self, reason: str = "land request"):
        """Gentle landing of every airborne drone (HL land, the same path as a safety LAND), NOT an emergency stop:
        the motors keep running until the on-board planner has landed. The runner picks it up on its next tick."""
        if self._land_reason is None:
            self._land_reason = reason

    def land_requested(self):
        return self._land_reason

    def close(self):
        pass


class TimedLand(KillSwitch):
    """Test helper: requests a gentle landing at runner time ``t_land``."""

    def __init__(self, t_land: float):
        super().__init__()
        self.t_land = t_land

    def poll(self, t):
        if t >= self.t_land:
            self.request_land(f"timed land at {self.t_land} s")
        return self._reason


class TimedKill(KillSwitch):
    """Test helper: fires at runner time ``t_kill``."""

    def __init__(self, t_kill: float):
        super().__init__()
        self.t_kill = t_kill

    def poll(self, t):
        if t >= self.t_kill:
            self.trigger(f"timed kill at {self.t_kill} s")
        return self._reason


class KeyboardKillSwitch(KillSwitch):
    """Space, Esc, q or Enter in the terminal -> kill (emergency stop: motors off, the drone falls). l / L -> gentle
    landing of every airborne drone (``request_land``). Puts the tty in cbreak mode (restored on close); reads in a
    daemon thread. Ctrl-C is handled by the runner (KeyboardInterrupt -> emergency stop)."""

    KEYS = {" ": "space", "\x1b": "esc", "q": "q", "Q": "q", "\n": "enter", "\r": "enter"}
    LAND_KEYS = {"l": "l", "L": "l"}

    def __init__(self, stream=None):
        super().__init__()
        import sys
        import threading
        self._stream = stream or sys.stdin
        self._old = None
        try:
            import termios
            import tty
            fd = self._stream.fileno()
            if self._stream.isatty():
                self._old = termios.tcgetattr(fd)
                tty.setcbreak(fd)
        except Exception:                              # not a tty (CI, pipes): still read lines
            self._old = None
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def _run(self):
        while self._reason is None:
            try:
                ch = self._stream.read(1)
            except Exception:
                return
            if not ch:
                return
            if ch in self.KEYS:
                self.trigger(f"keyboard kill ({self.KEYS[ch]})")
            elif ch in self.LAND_KEYS:
                self.request_land(f"keyboard land ({self.LAND_KEYS[ch]})")

    def close(self):
        if self._old is not None:
            import termios
            termios.tcsetattr(self._stream.fileno(), termios.TCSADRAIN, self._old)
            self._old = None


__all__ = ["RoomConfig", "SafetyConfig", "SafetyMonitor", "Trigger", "KillSwitch", "TimedKill", "TimedLand",
           "KeyboardKillSwitch", "tilt_deg", "takeoff_clearance", "ESTOP", "STOP", "LAND", "HOLD", "FALLBACK",
           "KIND_CODE", "NONFATAL_KINDS"]
