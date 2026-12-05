"""DroneLink protocol: what the runner (and calib/) needs from one Crazyflie, real (cflib_link) or simulated (sim_link).

STABLE API (impl-calib builds on it; extend, do not change):

    link.name, link.uri                       str
    link.connect()                            open the link, start the telemetry log blocks
    link.preflight(expect_firmware="2026.08") -> dict  {"ok": bool, "checks": [Check.as_dict()...], "readings": {...}}
    link.reset_estimator(timeout=10.0)        -> bool  kalman.resetEstimation + wait for convergence (cflib method)
    link.latest()                             -> (log13 (13,) float64 copy, t_rx [clock s], age_s [clock s])
                                                 log13 is all-NaN and t_rx = -inf before the first sample
    link.latest_sample()                      -> Sample | None  (log13, t_rx, t_fw [s, firmware clock], extra, skew)
    link.drain_samples()                      -> list[Sample]  every merged sample received since the last call
    link.send_setpoint(roll, pitch, yawrate, thrust)   cflib Commander.send_setpoint (caller units, port 3)
    link.send_unlock()                        send_setpoint(0, 0, 0, 0): releases the RPYT thrust lock
    link.send_stop()                          commander.send_stop_setpoint (generic STOP: motors off, CRTP priority)
    link.notify_setpoint_stop()               commander.send_notify_setpoint_stop (relax priority -> HL commander)
    link.hl_takeoff(height_m, duration_s)     high_level_commander.takeoff(h, d, yaw=None)  (keep current yaw)
    link.hl_land(duration_s, height_m=0.0)    high_level_commander.land(h, d, yaw=None)
    link.emergency_stop()                     supervisor.send_emergency_stop (port 9): motors off, LOCKED until reboot
    link.read_params(names)                   -> dict name -> value (None if unknown)
    link.close()
    link.clock                                the Clock the link timestamps with (runner uses the same one)

  Optional (LinkBase provides them; the runner uses them with getattr):
    link.lost                                 None, or (clock time, msg) once the backend declared the link lost
    link.supervisor_info()                    -> (supervisor.info uint16, t_rx) | None   (status block, 10 Hz)
    link.send_busy_s()                        how long the current (threaded) send has been blocking [s]
    link.pop_send_errors()                    -> [(t, kind, repr)] exceptions raised in the sender thread
    link.flush(timeout)                       wait until queued commands went out (threaded backends)
  cflib_link queues every command except the emergency stop on a per-link ``MailboxSender`` thread (setpoints
  are a latest-value mailbox), so ``send_setpoint`` & co. never block the caller; ``emergency_stop`` drops the
  queue and sends directly in the CALLING thread (the runner calls it from one thread per link, in parallel).

Clock (``MonotonicClock`` for hardware; ``sim_link.SimWorld.clock`` for the simulator):
    clock.now() -> float seconds; clock.sleep_until(t) -> float lateness [s] (>= 0, how late the wake-up was)

Firmware semantics the runner relies on (crazyflie-firmware 2026.08; see docs/deploy.md "Firmware facts"):
  * commander.h L35-41: priorities DISABLE 0, HIGHLEVEL 1, CRTP 2. commander.c L81-89: any accepted CRTP setpoint
    (RPYT or generic) overrides the HL commander and stops its planner. commander.c L93-98 (commanderRelaxPriority,
    called for notify-setpoint-stop, crtp_commander.c L82-103) gives control back to the HL commander and tells it
    the current state. While the planner is IDLE the HL commander outputs a null setpoint = motors off
    (crtp_commander_high_level.c L359-369). Handover low-level -> HL is therefore: send the HL command FIRST
    (planner plans from the current estimate), THEN notify-setpoint-stop, and never another RPYT packet after it.
  * crtp_commander_rpyt.c L125-136: RPYT thrust is forced to 0 until one packet with thrust == 0 arrives
    (``send_unlock``); the HL commander keeps the priority >= 1 afterwards, so the lock does not re-engage.
  * supervisor.c L58-59/481-487: 500 ms without a fresh setpoint -> level-out, 2000 ms -> locked (reboot).
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from .logblocks import Block, to_obs, unwrap_ms

LOG_DIM = 13


# ------------------------------------------------------------------------------------------------------- clocks
def precise_sleep_until(t_target: float, now=time.perf_counter, spin_s: float = 0.0005) -> float:
    """Sleep until ``now() >= t_target`` with ~10-100 us wake-up error on macOS. Returns lateness [s] (>= 0).

    Measured on this Mac (macOS 27, M5 Max, Python 3.12, docs/deploy.md "Loop timing"): ``time.sleep(d)``
    overshoots by ~0.5 * d (timer coalescing / slack: sleep(8 ms) -> 12 ms, sleep(2 ms) -> 3 ms), so a single
    "sleep(dt - margin), then spin" is late by ~1.7 ms at 100 Hz. Instead sleep HALF of the remaining time
    repeatedly (each sleep ends at ~0.75 of the remainder) and spin only the last ``spin_s``."""
    while True:
        dt = t_target - now()
        if dt <= 0:
            return -dt
        if dt > spin_s:
            time.sleep(0.5 * dt)


class MonotonicClock:
    """Wall clock for hardware: seconds since construction (time.perf_counter, monotonic)."""

    def __init__(self, spin_s: float = 0.0005):
        self._t0 = time.perf_counter()
        self.spin_s = spin_s
        self.realtime = True

    def now(self) -> float:
        return time.perf_counter() - self._t0

    def sleep_until(self, t: float) -> float:
        return precise_sleep_until(t + self._t0, time.perf_counter, self.spin_s)

    def sleep(self, dt: float) -> float:
        return self.sleep_until(self.now() + dt)


@runtime_checkable
class Clock(Protocol):
    def now(self) -> float: ...

    def sleep_until(self, t: float) -> float: ...


# ------------------------------------------------------------------------------------------------------- telemetry
@dataclass
class Sample:
    log: np.ndarray             # (13,) policy units
    t_rx: float                 # laptop clock time the newest contributing packet arrived [s]
    t_fw: float                 # firmware time of the OLDEST contributing block [s] (log.c ms timestamp)
    skew: float = 0.0           # max - min firmware timestamp over the merged obs blocks [s]
    extra: dict = field(default_factory=dict)


class TelemetryBuffer:
    """Thread-safe merge of log blocks into 13-vectors (cflib callbacks run on cflib's incoming-packet thread).

    Each block's newest values are kept with their firmware timestamp. A merged sample is emitted when an OBS
    block arrives and every obs block has been seen; its ``t_fw`` is the oldest of the obs blocks' timestamps
    and ``skew`` their spread (merge by firmware timestamp: with 2 obs blocks started together on the same 10 ms
    period the spread is 0-1 ms; a lost packet shows up as skew = one period and the older half is reused).
    Extra blocks only update ``extra`` values (latest, with their own timestamps in ``extra_t``).
    Also estimates the downlink transit offset: ``min(t_rx - t_fw)`` over the flight (``sample_age``).
    """

    def __init__(self, obs_blocks, extra_blocks=(), history: bool = True):
        self.obs_blocks = tuple(obs_blocks)
        self.extra_blocks = tuple(extra_blocks)
        self._lock = threading.Lock()
        self._vals = {b.name: None for b in self.obs_blocks}     # name -> (t_fw_s, dict)
        self._extra = {}
        self._extra_t = {}
        self._latest: Sample | None = None
        self._hist: list[Sample] = []
        self._keep_hist = history
        self._ts_unwrapped = {}
        self._extra_rx = {}
        self.offset_min = math.inf             # min(t_rx - t_fw) seen: transit + clock offset lower bound
        self.offset_ground = math.inf          # offset_min frozen at the end of the ground phase (freeze_ground)
        self.n_packets = 0
        self.n_samples = 0

    def push(self, block_name: str, ts_ms: int, values: dict, t_rx: float):
        """One received log packet: block name, 24-bit firmware ms timestamp, decoded {var: value}, rx time."""
        with self._lock:
            self.n_packets += 1
            ts = unwrap_ms(int(ts_ms), self._ts_unwrapped.get(block_name))
            self._ts_unwrapped[block_name] = ts
            t_fw = ts * 1e-3
            if block_name in self._vals:
                self._vals[block_name] = (t_fw, values, t_rx)
                if any(v is None for v in self._vals.values()):
                    return
                obs = np.full(LOG_DIM, np.nan)
                tf = [v[0] for v in self._vals.values()]
                for v in self._vals.values():
                    to_obs(v[1], obs)
                s = Sample(obs, t_rx, min(tf), max(tf) - min(tf), dict(self._extra))
                self.offset_min = min(self.offset_min, t_rx - s.t_fw)
                self._latest = s
                self.n_samples += 1
                if self._keep_hist:
                    self._hist.append(s)
            else:
                for k, v in values.items():
                    self._extra[k] = float(v)
                    self._extra_t[k] = t_fw
                    self._extra_rx[k] = t_rx

    def extra_value(self, name: str):
        """(value, t_rx) of the newest extra/status variable ``name`` or None."""
        with self._lock:
            if name not in self._extra:
                return None
            return self._extra[name], self._extra_rx[name]

    def freeze_ground(self) -> float:
        """Freeze the downlink baseline (min t_rx - t_fw so far, measured on the ground with the radio loaded by every
        link) for the in-flight backlog check: a TX backlog on the drone (CRTP_TX_QUEUE_SIZE 200, crtp.c L73) makes
        t_rx - t_fw GROW while t - t_rx stays small."""
        self.offset_ground = self.offset_min
        return self.offset_ground

    def latest(self) -> Sample | None:
        with self._lock:
            return self._latest

    def drain(self) -> list:
        with self._lock:
            h, self._hist = self._hist, []
            return h

    def sample_age(self, s: Sample, t_now: float) -> float:
        """Estimated age of the sample's measurement at ``t_now`` = (t_now - t_rx) + (t_rx - t_fw - offset_min):
        exact up to the (unknown, ~1-2 ms) minimum transit time."""
        if s is None or not math.isfinite(self.offset_min):
            return math.inf
        return t_now - (s.t_fw + self.offset_min)


# ------------------------------------------------------------------------------------------------------- sender
class MailboxSender:
    """One sender thread per link, so the control loop never blocks on the radio (audit-deploy M1).

    cflib's ``RadioDriver.send_packet`` does a blocking ``out_queue.put(pk, True, 2)`` on a 1-slot queue
    (radiodriver.py L282, L365-374). While a drone does not ACK, the driver thread never drains that queue and only
    declares the link lost after 100 failed transactions (~0.3-0.55 s, audit/deploy_linkdrop.py). Called from the
    control loop, one dying link would freeze the loop, the other drone's setpoints and the kill-switch poll.

    Commands are sent in the order they were queued. Consecutive items of a ``coalesce`` kind (setpoints) are a
    latest-value mailbox: a newer setpoint replaces a queued one that has not gone out yet, so a slow link never
    sends stale setpoints in a burst. Everything else (unlock, notify, HL takeoff/land, stop) is never dropped.
    ``clear()`` drops what is queued (emergency stop: nothing queued may go out after it).
    """

    SLOW_S = 0.020

    def __init__(self, name: str = "", now=time.perf_counter):
        self.name = name
        self._now = now
        self._cv = threading.Condition()
        self._q = []                         # [(kind, fn, args)]
        self._closed = False
        self._busy_since = None              # perf_counter() when the current send started; None = idle
        self._busy_kind = None
        self.errors = []                     # (perf time, kind, repr(exception)) not yet popped
        self.n_sent = 0
        self.n_coalesced = 0
        self.n_dropped = 0
        self.max_dt = 0.0
        self.slow = []                       # (perf start, dt, kind) of sends that took > SLOW_S (max 200 kept)
        self._th = threading.Thread(target=self._run, daemon=True, name=f"sender-{name}")
        self._th.start()

    def put(self, kind: str, fn, *args, coalesce: bool = False) -> bool:
        with self._cv:
            if self._closed:
                return False
            if coalesce and self._q and self._q[-1][0] == kind:
                self._q[-1] = (kind, fn, args)
                self.n_coalesced += 1
            else:
                self._q.append((kind, fn, args))
            self._cv.notify_all()
        return True

    def clear(self) -> int:
        with self._cv:
            k = len(self._q)
            self._q.clear()
            self.n_dropped += k
            self._cv.notify_all()
            return k

    def busy_for(self) -> float:
        """How long the send in progress has been blocking [s] (0 when idle)."""
        b = self._busy_since
        return 0.0 if b is None else max(0.0, self._now() - b)

    def pending(self) -> int:
        with self._cv:
            return len(self._q)

    def flush(self, timeout: float = 1.0) -> bool:
        """Wait until everything queued has been sent (True) or ``timeout`` passed (False)."""
        t_end = time.perf_counter() + timeout
        with self._cv:
            while self._q or self._busy_since is not None:
                left = t_end - time.perf_counter()
                if left <= 0:
                    return False
                self._cv.wait(min(left, 0.01))
        return True

    def pop_errors(self) -> list:
        with self._cv:
            e, self.errors = self.errors, []
            return e

    def close(self, timeout: float = 0.5):
        self.flush(timeout)
        with self._cv:
            self._closed = True
            self._q.clear()
            self._cv.notify_all()
        self._th.join(timeout)

    def _run(self):
        while True:
            with self._cv:
                while not self._q and not self._closed:
                    self._cv.wait(0.1)
                if self._closed and not self._q:
                    return
                kind, fn, args = self._q.pop(0)
                self._busy_kind = kind
                self._busy_since = t0 = self._now()
            try:
                fn(*args)
            except Exception as e:                      # never let a link error kill the sender
                with self._cv:
                    self.errors.append((t0, kind, repr(e)))
            dt = self._now() - t0
            with self._cv:
                self._busy_since = None
                self._busy_kind = None
                self.n_sent += 1
                self.max_dt = max(self.max_dt, dt)
                if dt > self.SLOW_S and len(self.slow) < 200:
                    self.slow.append((t0, dt, kind))
                self._cv.notify_all()

    def stats(self) -> dict:
        return {"sent": self.n_sent, "coalesced": self.n_coalesced, "dropped": self.n_dropped,
                "max_send_s": self.max_dt, "slow_sends": len(self.slow),
                "slow_examples": [[round(dt, 4), k] for _, dt, k in self.slow[:10]]}


# ------------------------------------------------------------------------------------------------------- checks
@dataclass
class Check:
    name: str
    ok: bool
    value: object = None
    expected: object = None
    msg: str = ""
    severity: str = "error"          # "error" fails preflight, "warn" only prints

    def as_dict(self):
        return {"name": self.name, "ok": bool(self.ok), "value": _jsonable(self.value),
                "expected": _jsonable(self.expected), "msg": self.msg, "severity": self.severity}


def _jsonable(v):
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


# ------------------------------------------------------------------------------------------------------- protocol
@runtime_checkable
class DroneLink(Protocol):
    name: str
    uri: str
    clock: object

    def connect(self) -> None: ...
    def preflight(self, expect_firmware: str = "2026.08") -> dict: ...
    def reset_estimator(self, timeout: float = 10.0) -> bool: ...
    def latest(self) -> tuple: ...
    def latest_sample(self): ...
    def drain_samples(self) -> list: ...
    def send_setpoint(self, roll: float, pitch: float, yawrate: float, thrust: int) -> None: ...
    def send_unlock(self) -> None: ...
    def send_stop(self) -> None: ...
    def notify_setpoint_stop(self) -> None: ...
    def hl_takeoff(self, height_m: float, duration_s: float) -> None: ...
    def hl_land(self, duration_s: float, height_m: float = 0.0) -> None: ...
    def emergency_stop(self) -> None: ...
    def read_params(self, names) -> dict: ...
    def close(self) -> None: ...


class LinkBase:
    """Shared telemetry plumbing: subclasses call ``self._on_block(block, ts_ms, values)`` from their log
    callback and implement the command methods."""

    def __init__(self, name: str, uri: str, clock, obs_blocks, extra_blocks=()):
        self.name = name
        self.uri = uri
        self.clock = clock
        self.obs_blocks = tuple(obs_blocks)
        self.extra_blocks = tuple(extra_blocks)
        self.tel = TelemetryBuffer(self.obs_blocks, self.extra_blocks)
        self.sent = {"setpoint": 0, "stop": 0, "notify": 0, "hl_takeoff": 0, "hl_land": 0, "estop": 0, "unlock": 0}
        self.lost = None                # (clock time, message) once the backend reports the link lost
        self.sender: MailboxSender | None = None

    def _on_block(self, block: Block | str, ts_ms: int, values: dict, t_rx: float | None = None):
        self.tel.push(block if isinstance(block, str) else block.name, ts_ms, values,
                      self.clock.now() if t_rx is None else t_rx)

    def latest(self):
        s = self.tel.latest()
        t = self.clock.now()
        if s is None:
            return np.full(LOG_DIM, np.nan), -math.inf, math.inf
        return s.log.copy(), s.t_rx, t - s.t_rx

    def latest_sample(self):
        return self.tel.latest()

    def drain_samples(self):
        return self.tel.drain()

    def sample_age(self, t_now: float | None = None) -> float:
        return self.tel.sample_age(self.tel.latest(), self.clock.now() if t_now is None else t_now)

    def send_unlock(self):
        self.sent["unlock"] += 1
        self.send_setpoint(0.0, 0.0, 0.0, 0)

    def supervisor_info(self):
        """(supervisor.info uint16, t_rx) from the status block, or None when not logged."""
        v = self.tel.extra_value("supervisor.info")
        return None if v is None else (int(v[0]), v[1])

    def send_busy_s(self) -> float:
        return 0.0 if self.sender is None else self.sender.busy_for()

    def pop_send_errors(self) -> list:
        return [] if self.sender is None else self.sender.pop_errors()

    def flush(self, timeout: float = 1.0) -> bool:
        return True if self.sender is None else self.sender.flush(timeout)


__all__ = ["LOG_DIM", "MonotonicClock", "Clock", "precise_sleep_until", "Sample", "TelemetryBuffer", "Check",
           "DroneLink", "LinkBase", "MailboxSender"]
