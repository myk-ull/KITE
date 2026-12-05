"""Calibration flights C1-C5 as a POLICY: ``CalibPolicy`` wraps ``runtime.expert.PositionExpert`` (the firmware PID
position controller on the laptop) and, on a fixed schedule, overrides ONE send_setpoint channel for a short time.

It has the runtime policy API (``reset(mask)``, ``act(log (N,13), target (N,3)) -> (N,4)``), so the same object flies
in ``deploy.runner.FlightRunner`` (hardware or sim_link) and in ``calib.synth`` (synthetic "real" logs for tests).
The runner's own target schedule is ignored: each flight defines its targets in the takeoff (Kalman-reset) frame.

Schedule clock = policy steps since the last ``reset`` (handover from takeoff), t = k / hz.

Flights (see docs/deploy.md "Calibration"):
  C1 hover drift   hold (0, 0, h) for 10 s or 30 s at h = 0.5 / 1.0 / 2.0 m; the TRUE position of the hovering drone
                   is read at MARKs (4 s, 12 s, end; beep + camera frame); the landing spot is optional (it includes
                   touchdown and flow below ~8 cm, audit-ml M3)
  C2 out-and-back  hold, (+d, 0) hold 8 s, (0, 0) hold, then (0, +d) / back; tape far points (optional) + landing
  C3 roll/pitch    hold 1 m; roll then pitch steps of +5, -5, +10, -10 deg for 0.3 s every 3 s, x2
  C4 thrust steps  hold 1 m; thrust = baseline +A / -A for D s every 2.5 s, 12 pairs (baseline = mean expert thrust
                   over the previous 1 s), then a 6 s quiet hover (acc.z noise floor). Day-1 design v2 (C4_V2):
                   A = 6000, D = 0.4 s (the function default), two flights on full packs. Before fix round 1:
                   A = 3000, D = 0.3 s, one flight (C4_OLD)
  C5 battery       hold 1 m until pm.vbat (2 s mean) < 3.4 V or 240 s

Injections are only started when the drone is settled (|pos - target| < 0.25 m, |v_est| < 0.5 m/s, tilt < 10 deg) and are
aborted (with the remaining ones skipped) when tilt > 30 deg or |pos - target| > 0.6 m; the expert takes over again
immediately. Every injection is recorded in ``events`` (step index, value, baseline, status).
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field

import numpy as np

from runtime.expert import PositionExpert

INJ_NONE, INJ_ROLL, INJ_PITCH, INJ_THRUST = 0, 1, 2, 3
INJ_CODES = {"roll": INJ_ROLL, "pitch": INJ_PITCH, "thrust": INJ_THRUST}
SETTLE_POS, SETTLE_VEL, SETTLE_TILT = 0.25, 0.5, 10.0
ABORT_TILT, ABORT_POS = 30.0, 0.6
VBAT_STOP_WINDOW_S = 2.0
LOW_HOLD_Z = 0.25


@dataclass
class Injection:
    t0: float              # s after handover
    channel: str           # "roll" | "pitch" | "thrust"
    amp: float             # roll/pitch: absolute cflib angle [deg]; thrust: offset from baseline [u16]
    dur: float = 0.3


@dataclass
class FlightSpec:
    name: str
    duration: float                                   # s of low-level (policy) flight after handover
    holds: list = field(default_factory=list)         # [(t_start, (x, y, z))], sorted
    injections: list = field(default_factory=list)    # [Injection]
    height: float = 1.0                               # takeoff / hold height [m]
    vbat_stop: float | None = None                    # end early when the 2 s mean of pm.vbat drops below this
    prompts: list = field(default_factory=list)       # user measurements to ask for after landing
    note: str = ""
    marks: list = field(default_factory=list)         # C1: policy times [s] at which the TRUE position is read

    def target_at(self, t: float) -> np.ndarray:
        tgt = self.holds[0][1]
        for ts, p in self.holds:
            if t >= ts - 1e-9:
                tgt = p
        return np.asarray(tgt, float)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["injections"] = [asdict(i) for i in self.injections]
        return d


# ------------------------------------------------------------------------------------------------ flight builders
LANDING_PROMPTS = [("landing_x_m", "landing spot x (forward along the takeoff heading) from the takeoff mark [cm]"),
                   ("landing_y_m", "landing spot y (left) from the takeoff mark [cm]")]


MARK_HALF_S = 0.5           # the estimate is averaged over +-0.5 s around each MARK (camera: average the frames)
C1_MARKS = (4.0, 12.0)      # intermediate MARKs (s after handover); the last MARK is always 0.5 s before the end


def c1_marks(hold_s: float, marks=C1_MARKS) -> list:
    return [float(t) for t in marks if t < hold_s - 2.0] + [float(hold_s) - MARK_HALF_S]


def c1_hover(height: float = 1.0, hold_s: float = 30.0, marks=C1_MARKS) -> FlightSpec:
    """Hover ``hold_s`` at ``height`` over the takeoff mark. At each MARK (default 4 s, 12 s if the hover is long
    enough, and 0.5 s before the end) the laptop beeps and the TRUE position of the HOVERING drone is read from a
    camera filming from above (the frame at the beep) -- several readings per flight separate sqrt(T) noise growth
    from a slow bias (audit-ml M3). The last MARK can instead be a floor mark set under the hovering drone. The
    landing spot is still prompted (optional): it includes touchdown and the flow-blind last ~8 cm."""
    mk = c1_marks(hold_s, marks)
    prompts = []
    for j, t in enumerate(mk):
        last = j == len(mk) - 1
        for ax, axn in (("x", "x (forward)"), ("y", "y (left)")):
            prompts.append((f"mark{j}_{ax}_m", f"TRUE {axn} at MARK {j + 1}/{len(mk)} (beep at t = {t:.1f} s; camera "
                            "frame" + (" or the floor mark set under the hovering drone" if last else "")
                            + ") [cm], blank = not measured"))
    return FlightSpec("C1", duration=float(hold_s), holds=[(0.0, (0.0, 0.0, height))], height=height,
                      prompts=prompts + list(LANDING_PROMPTS), marks=mk,
                      note=f"C1 hover drift: {hold_s:.0f} s at {height} m over the takeoff mark, MARKs at "
                           + ", ".join(f"{t:.1f}" for t in mk) + " s")


def mark_windows(spec: FlightSpec) -> list:
    """[(t0, t1)] policy-time windows of the C1 MARKs (estimate averaged over each)."""
    out = []
    for t in getattr(spec, "marks", None) or []:
        out.append((max(0.0, t - MARK_HALF_S), min(spec.duration, t + MARK_HALF_S)))
    return out


def c2_out_back(dist: float = 2.0, height: float = 0.5, hold_far: float = 8.0, hold_home: float = 4.0,
                axes: str = "xy") -> FlightSpec:
    holds, t = [(0.0, (0.0, 0.0, height))], 3.0
    prompts = []
    for ax in axes:
        far = (dist, 0.0, height) if ax == "x" else (0.0, dist, height)
        holds.append((t, far))
        t += 3.0 + hold_far        # ~2-3 s transit at <= 1.1 m/s
        holds.append((t, (0.0, 0.0, height)))
        t += 3.0 + hold_home
        prompts.append((f"home_{ax}_true_m", f"TRUE {ax} of the drone while it hovered over home just BEFORE the "
                        f"{ax} leg (plumb line / camera from above) [cm], blank = not measured"))
        prompts.append((f"far_{ax}_true_m", f"TRUE {ax} of the drone while it hovered at the far {ax} point "
                        f"(target {dist} m) [cm], blank = not measured"))
    return FlightSpec("C2", duration=t, holds=holds, height=height, prompts=prompts + list(LANDING_PROMPTS),
                      note=f"C2 out-and-back {dist} m along {axes} at {height} m")


# Day-1 C4 design after audit-ml M2 (see docs/deploy.md "Calibration"): two flights, each on a fresh pack, of 12
# pairs of +-6000 u16 x 0.4 s steps every 2.5 s. Chosen with calib.sweep on seeds 31000.. (not the test seeds).
C4_V2 = dict(amp=6000.0, dur=0.4, pairs=12, spacing=2.5, flights=2)
C4_OLD = dict(amp=3000.0, dur=0.3, pairs=12, spacing=2.5, flights=1)


def c3_attitude_steps(height: float = 1.0, amps=(5.0, -5.0, 10.0, -10.0), dur: float = 0.3, spacing: float = 3.0,
                      reps: int = 2, settle: float = 3.0) -> FlightSpec:
    inj, t = [], settle
    for _ in range(reps):
        for ch in ("roll", "pitch"):
            for a in amps:
                inj.append(Injection(t, ch, float(a), dur))
                t += spacing
    return FlightSpec("C3", duration=t + 1.0, holds=[(0.0, (0.0, 0.0, height))], injections=inj, height=height,
                      prompts=list(LANDING_PROMPTS),
                      note=f"C3 roll/pitch steps {list(amps)} deg x {dur} s, every {spacing} s, x{reps}")


def c4_thrust_steps(height: float = 1.0, amp: float = 6000.0, dur: float = 0.4, spacing: float = 2.5,
                    pairs: int = 12, settle: float = 4.0, quiet_s: float = 6.0) -> FlightSpec:
    """Thrust steps; the last ``quiet_s`` is a plain hover (no injection) where ``calib.fit.acc_noise`` measures the
    acc.z noise floor (together with the quiet rows between steps)."""
    inj, t = [], settle
    for _ in range(pairs):
        for a in (amp, -amp):
            inj.append(Injection(t, "thrust", float(a), dur))
            t += spacing
    return FlightSpec("C4", duration=t + 1.0 + quiet_s, holds=[(0.0, (0.0, 0.0, height))], injections=inj,
                      height=height, prompts=list(LANDING_PROMPTS),
                      note=f"C4 thrust steps +-{amp:.0f} u16 x {dur} s, every {spacing} s, {pairs} pairs, "
                           f"{quiet_s:.0f} s quiet hover at the end")


def c5_battery(height: float = 1.0, vbat_stop: float = 3.4, max_s: float = 240.0) -> FlightSpec:
    return FlightSpec("C5", duration=max_s, holds=[(0.0, (0.0, 0.0, height))], height=height, vbat_stop=vbat_stop,
                      prompts=list(LANDING_PROMPTS),
                      note=f"C5 battery: hover {height} m until vbat < {vbat_stop} V (2 s mean) or {max_s:.0f} s")


def c2_windows(spec: FlightSpec, last_s: float = 3.0) -> list:
    """C2 measurement windows in policy time: [(axis, (home t0, t1), (far t0, t1))], the last ``last_s`` of the
    home hold before each leg and of the far hold (when the user reads the camera / plumb line)."""
    out = []
    H = spec.holds
    for j, (ts, p) in enumerate(H):
        if j == 0 or (abs(p[0]) < 1e-9 and abs(p[1]) < 1e-9):
            continue
        ax = "x" if abs(p[0]) > abs(p[1]) else "y"
        te = H[j + 1][0] if j + 1 < len(H) else spec.duration
        out.append((ax, (ts - last_s, ts), (te - last_s, te)))
    return out


FLIGHTS = {"C1": c1_hover, "C2": c2_out_back, "C3": c3_attitude_steps, "C4": c4_thrust_steps, "C5": c5_battery}


# ------------------------------------------------------------------------------------------------ policy
class CalibPolicy:
    """Expert + scheduled single-channel injections for ``n`` drones flying the same ``spec`` in lockstep."""

    def __init__(self, n: int, spec: FlightSpec, hz: float = 100.0, firmware: str = "2026.08", cue_fn=None,
                 **expert_gains):
        self.n = int(n)
        self.cue_fn = cue_fn               # called once with a message when the C1 MARK window starts
        self.spec = spec
        self.hz = float(hz)
        self.expert = PositionExpert(self.n, hz=hz, firmware=firmware, **expert_gains)
        self.flying_expert = self.expert                 # deploy.drones applies the per-drone thrust_base to it
        self.k = 0
        self.inject_code = np.zeros(self.n, int)       # code applied in the LAST act() (logged per step)
        self.events: list[list[dict]] = [[] for _ in range(self.n)]
        self.finished = np.zeros(self.n, bool)
        self._abort = np.zeros(self.n, bool)
        self._thr_hist = [deque(maxlen=int(round(self.hz))) for _ in range(self.n)]
        self._vbat_hist = [deque(maxlen=int(round(VBAT_STOP_WINDOW_S * self.hz))) for _ in range(self.n)]
        self._active: list[dict | None] = [None] * self.n
        self._inj_steps = [(int(round(i.t0 * self.hz)), max(1, int(round(i.dur * self.hz))), i)
                           for i in spec.injections]

    @property
    def duration_s(self) -> float:
        return self.spec.duration

    def reset(self, mask=None):
        """Handover: restart the schedule (all drones of one flight hand over together)."""
        self.expert.reset(mask)
        self.k = 0
        self.finished[:] = False
        self._abort[:] = False
        self._active = [None] * self.n
        for h in self._thr_hist + self._vbat_hist:
            h.clear()

    def act(self, log, target=None) -> np.ndarray:
        log = np.asarray(log, float).reshape(self.n, 13)
        t = self.k / self.hz
        tgt = np.tile(self.spec.target_at(t), (self.n, 1))
        if self.spec.vbat_stop is not None:
            # battery flight over: descend to 0.25 m and hold until the runner lands the drone (it lands drones
            # whose ``finished`` flag is set, or at flight_time_s / its own 3.2 V battery trigger)
            tgt[self.finished, 2] = np.minimum(tgt[self.finished, 2], LOW_HOLD_Z)
        a = self.expert.act(log, tgt)              # always run: keeps the expert's PID state continuous
        if self.cue_fn is not None:
            for j, tm in enumerate(self.spec.marks):
                if self.k == int(round(tm * self.hz)):
                    self.cue_fn(f"MARK {j + 1}/{len(self.spec.marks)} at t = {tm:.1f} s")
        code = np.zeros(self.n, int)
        tilt = np.maximum(np.abs(log[:, 6]), np.abs(log[:, 7]))
        perr = np.linalg.norm(log[:, :3] - tgt, axis=1)
        speed = np.linalg.norm(log[:, 3:6], axis=1)
        for i in range(self.n):
            ev = self._active[i]
            if ev is not None:
                if tilt[i] > ABORT_TILT or perr[i] > ABORT_POS:
                    ev["status"] = "aborted"
                    ev["nsteps_done"] = self.k - ev["k0"]
                    ev["abort_reason"] = f"tilt {tilt[i]:.1f} deg, pos err {perr[i]:.2f} m"
                    self._abort[i] = True
                    self._active[i] = None
                elif self.k >= ev["k0"] + ev["nsteps"]:
                    ev["status"] = "done"
                    self._active[i] = None
            if self._active[i] is None and not self._abort[i]:
                for k0, ns, inj in self._inj_steps:
                    if k0 == self.k:
                        ev = dict(channel=inj.channel, amp=inj.amp, dur=inj.dur, k0=self.k, nsteps=ns, t0=t,
                                  status="active")
                        settled = perr[i] < SETTLE_POS and speed[i] < SETTLE_VEL and tilt[i] < SETTLE_TILT
                        if inj.channel == "thrust":
                            if len(self._thr_hist[i]) < self._thr_hist[i].maxlen // 2:
                                settled = False
                            else:
                                ev["baseline"] = float(np.mean(self._thr_hist[i]))
                        if not settled:
                            ev["status"] = "skipped"
                            ev["skip_reason"] = (f"not settled: pos err {perr[i]:.2f} m, speed {speed[i]:.2f} m/s, "
                                                 f"tilt {tilt[i]:.1f} deg")
                            self.events[i].append(ev)
                            continue
                        self.events[i].append(ev)
                        self._active[i] = ev
                        break
            ev = self._active[i]
            if ev is None:
                self._thr_hist[i].append(a[i, 3])
            else:
                if ev["channel"] == "roll":
                    a[i, 0] = ev["amp"]
                elif ev["channel"] == "pitch":
                    a[i, 1] = ev["amp"]
                else:
                    a[i, 3] = np.clip(ev["baseline"] + ev["amp"], 0.0, self.expert.max_thrust)
                code[i] = INJ_CODES[ev["channel"]]
            self._vbat_hist[i].append(log[i, 12])
        # end of flight
        if self.k + 1 >= int(round(self.spec.duration * self.hz)):
            self.finished[:] = True
        if self.spec.vbat_stop is not None:
            for i in range(self.n):
                h = self._vbat_hist[i]
                if not self.finished[i] and len(h) == h.maxlen and np.mean(h) < self.spec.vbat_stop:
                    self.finished[i] = True
                    self.events[i].append(dict(channel="vbat_stop", k0=self.k, t0=t, status="done",
                                               vbat_mean=float(np.mean(h))))
        self.inject_code = code
        self.k += 1
        return a

    @property
    def firmware(self) -> str:
        return self.expert.firmware

    @property
    def meta(self) -> dict:
        """Policy metadata for the runner (firmware the expert models, flight spec)."""
        return {"firmware": self.expert.firmware, "flight": self.spec.name, "spec": self.spec.to_dict()}

    def drone_meta(self, i: int = 0) -> dict:
        return {"flight": self.spec.name, "spec": self.spec.to_dict(), "events": self.events[i],
                "policy_hz": self.hz, "expert_gains": {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                                 for k, v in self.expert.g.items()}}


def ask_measurements(spec: FlightSpec, input_fn=input, print_fn=print) -> dict:
    """Prompt for the tape/camera measurements of ``spec`` after landing. Values in cm -> stored in m.
    Blank = not measured (None). Re-asks on unparsable input."""
    out = {}
    if not spec.prompts:
        return out
    print_fn(f"--- {spec.name}: measurements (takeoff frame: x = forward along the takeoff heading, y = left; "
             "origin = takeoff mark) ---")
    for key, text in spec.prompts:
        while True:
            s = input_fn(f"{text}: ").strip()
            if s == "":
                out[key] = None
                break
            try:
                out[key] = float(s.replace(",", ".")) / 100.0
                break
            except ValueError:
                print_fn("  please enter a number in cm (or leave blank)")
    s = input_fn("drone weight on a scale incl. battery and Flow deck [g], blank = not weighed: ").strip()
    try:
        out["weight_kg"] = float(s.replace(",", ".")) / 1000.0 if s else None
    except ValueError:
        out["weight_kg"] = None
    out["notes"] = input_fn("notes (floor texture, light, anything odd), blank = none: ").strip()
    return out
