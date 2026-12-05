"""Live pieces the mission-control server plugs into the unchanged ``deploy.runner.FlightRunner``.

    tgt = LiveTarget(n, default (N, 3))       # the runner's ``targets`` callable f(t, logs) -> (N, 3)
    tgt.set(i, xyz); tgt.get() -> (N, 3) copy; tgt.points(n) -> (1, n, 3) (runner.static_checks fence check)
    pol = LivePolicy(inner, n)                # forwards reset/act + every attribute the runner's metadata checks read
    pol.request_land(i | None)                # -> pol.finished[i] = True -> the runner HL-lands that drone
    check_target(xyz, i, fence_lo, fence_hi, prev) -> [problem str]   (empty = accepted)
    Predictor(policy_spec, rate_hz, firmware, takeoff_height, ...).predict(start_log, target, seconds, seed)
    PredictorProcess(...)                     # the same in a worker process (what the server uses)
    predict(policy_spec, start_log, target, seconds=6.0, seed=0, ...)   # one-shot wrapper

Moving marker (plan-track.md "UI behaviour", D5): ``LiveTarget(n, default, clock, with_velocity=True)`` returns (N, 6)
``[x, y, z, vx, vy, vz]`` from ``__call__`` and holds one immutable motion per drone, evaluated at the clock time of
every control tick: ``Hold`` (Go) or a sampled ``PathMotion`` (drag live: ``stream(i, goal)`` -> ``follow_traj``; Stop:
``hold(i)`` -> ``brake_traj``; preset path: ``start_path(i, build_path(...))``). Every moving motion starts from the
marker's current position and velocity and accelerates at <= MAX_TARGET_ACCEL (1.5 m/s^2). ``path_params_problems``
checks a path's parameters (ranges, peak acceleration, duration) before it is built, ``build_path`` makes line /
circle / figure-8 paths (positions + velocities at 100 Hz, 2 s lead-in from the current marker point, smooth speed
ramps), ``check_path`` / ``check_moving_separation`` validate every point; the predictor accepts a target trajectory
(K, 3|6) instead of one point.

All coordinates: metres, the drone's TAKEOFF frame (x forward, y left, z up; origin = takeoff point on the floor),
the frame of stateEstimate.x/y/z and of the runner's targets.

Thread model: the runner's control loop reads ``LiveTarget.__call__`` and ``LivePolicy.finished`` every tick; the HTTP
threads write them. Writers build a NEW array and swap the reference (one atomic attribute store under the GIL), so
the control loop never waits on a lock held by an HTTP thread and never sees a half-written target.
"""
from __future__ import annotations

import math
import threading
import time

import numpy as np

Z_RANGE = (0.3, 2.0)          # training range of target heights (plan-mlp.md / cfsim.task: z ~ U[0.3, 2.0] m)
MAX_STEP = 2.5                # each new target <= 2.5 m from the previous one (cfsim.task max_step)
TARGET_MARGIN = 0.3          # targets >= this inside the geofence walls / below its ceiling (plan-ui.md fix round 1)
MIN_SEPARATION = 0.7         # two drones' targets / target vs other estimate, room frame, horizontal [m]
PATH_SEPARATION = 0.5        # straight paths vs the other drone / its path, horizontal [m]
AIRBORNE_Z = 0.15             # predict: an estimate above this counts as airborne (start from it)
MAX_TARGET_SPEED = 0.5        # marker speed cap [m/s] (plan-track.md D2: the trained maximum of MLP #2)
MAX_TARGET_ACCEL = 1.5        # marker acceleration cap [m/s^2] (training envelope, cfsim/track_task.py: along-path
                              # acceleration U(0.3, 1.5), lateral <= U(0.5, 1.5)); preset paths above it are refused,
                              # drag live / hold / path starts ramp the velocity at <= this (0.5 m/s -> 0 in 0.33 s)
MOVING_SEP_MARGIN = 0.3       # n = 2: every separation check involving a MOVING marker (drag live, preset path, a
                              # drag still gliding) uses min_separation + this and path_separation + this (tracking
                              # lag of MLP #2 ~5-15 cm, MLP #1 up to 55 cm, plus estimate drift; audit mm2)
FLIGHT_WARN_S = 60.0          # moving modes: the page warns after this long in the air (estimate drift grows)
STREAM_TAU = 0.2              # drag live: the streamed marker closes the gap to the dragged point in ~0.2 s
STREAM_SILENCE_S = 0.5        # drag live: no message for this long -> the marker brakes to a stop (<= 0.33 s)
PATH_KINDS = ("line", "circle", "figure8", "figure8_slant")
PATH_SLANT = 0.5              # figure8_slant: height = PATH_SLANT * x (27 deg; one loop high, one low; training lines <= 30 deg)
PATH_AXES = ("x", "y", "z")
PATH_LEAD_IN_S = 2.0          # minimum lead-in from the current marker point to the path start
PATH_RAMP_S = 1.0             # circle / figure-8: speed ramps up / down over this long (no velocity steps)
PATH_DT = 0.01                # path sample period [s] (the 100 Hz control rate)
HARD_MAX_TARGET_SPEED = 1.0   # m/s: no policy's metadata can raise the marker speed above this (MLP 2.5's maximum)
HARD_Z_MAX = 3.5              # m: no policy's metadata can raise target heights above this (Flow deck v2 ToF ~4 m)
PATH_LIMITS = {"size": (0.1, 4.0), "speed": (0.05, HARD_MAX_TARGET_SPEED), "repeats": (1, 20)}
MAX_PATH_S = 150.0            # whole path incl. lead-in (a flight's policy phase is --max-flight, 180 s)
_ZERO3 = np.zeros(3)
_ZERO3.setflags(write=False)


# ------------------------------------------------------------------------------------------------ target
class Hold:
    """Marker standing still at ``p`` (Go, Stop path, the hover target)."""
    __slots__ = ("p", "mode")

    def __init__(self, p, mode="point"):
        self.p = np.array(p, float).reshape(3)
        self.p.setflags(write=False)
        self.mode = mode

    def eval(self, t):
        return self.p, _ZERO3

    def end_t(self):
        return None


def follow_traj(p0, v0, goal=None, active_s=0.0, settle=False, max_speed=MAX_TARGET_SPEED,
                max_accel=MAX_TARGET_ACCEL, tau=STREAM_TAU, dt=None, max_s=60.0):
    """Acceleration-limited marker motion (takeoff frame) from position ``p0`` moving at ``v0``: for ``active_s``
    seconds (or, with ``settle``, until it rests AT the goal) it steers straight toward ``goal`` at the desired speed
    min(max_speed, d0 / tau, vb(d)) (d0 = distance at the start, d = now: a steady drag at u is followed at exactly u
    with a lag ~u tau; vb = the fastest speed from which the 100 Hz steps can still stop within d at max_accel,
    a dt (sqrt(1/4 + 2 d / (a dt^2)) - 1/2), so it stops at the goal without overshoot); after that (or if ``goal``
    is None) it brakes to rest. Per step the velocity changes by <= max_accel * dt and never exceeds max_speed.
    Returns (P (K, 3), V (K, 3)) every ``dt``: P[0] = p0, V[0] = v0, the last sample at rest."""
    dt = PATH_DT if dt is None else float(dt)
    px, py, pz = (float(x) for x in np.asarray(p0, float).reshape(3))
    vx, vy, vz = (float(x) for x in np.asarray(v0, float).reshape(3))
    sp0 = math.sqrt(vx * vx + vy * vy + vz * vz)
    if sp0 > max_speed:                                   # never start above the cap
        f = max_speed / sp0
        vx, vy, vz = vx * f, vy * f, vz * f
    steer_goal = goal is not None
    if steer_goal:
        gx, gy, gz = (float(x) for x in np.asarray(goal, float).reshape(3))
        d0 = math.sqrt((gx - px) ** 2 + (gy - py) ** 2 + (gz - pz) ** 2)
        cap0 = min(max_speed, d0 / tau)
    dvm = max_accel * dt
    P = [(px, py, pz)]
    V = [(vx, vy, vz)]
    kmax = int(round(max_s / dt))
    for k in range(1, kmax + 1):
        steer = steer_goal and (settle or k * dt <= active_s + 1e-9)
        wx = wy = wz = 0.0
        if steer:
            dx, dy, dz = gx - px, gy - py, gz - pz
            d = math.sqrt(dx * dx + dy * dy + dz * dz)
            if settle and d <= dvm * dt + 1e-12 and vx * vx + vy * vy + vz * vz <= dvm * dvm + 1e-18:
                P.append((gx, gy, gz))                    # rest at the goal (a velocity change <= max_accel dt)
                V.append((0.0, 0.0, 0.0))
                break
            if d > 1e-12:
                vb = dvm * (math.sqrt(0.25 + 2.0 * d / (dvm * dt)) - 0.5)
                f = min(cap0, vb) / d
                wx, wy, wz = dx * f, dy * f, dz * f
        ex, ey, ez = wx - vx, wy - vy, wz - vz
        e = math.sqrt(ex * ex + ey * ey + ez * ez)
        if e > dvm:
            f = dvm / e
            ex, ey, ez = ex * f, ey * f, ez * f
        vx, vy, vz = vx + ex, vy + ey, vz + ez
        px, py, pz = px + vx * dt, py + vy * dt, pz + vz * dt
        P.append((px, py, pz))
        V.append((vx, vy, vz))
        if not steer and vx == 0.0 and vy == 0.0 and vz == 0.0:
            break                                         # braked to rest
    return np.array(P), np.array(V)


def brake_traj(p0, v0, max_accel=MAX_TARGET_ACCEL, dt=None):
    """The marker brakes from (p0, v0) to rest at <= max_accel (Stop, a refused drag point, the start of a path)."""
    return follow_traj(p0, v0, None, max_accel=max_accel, dt=dt)


class PathMotion:
    """Sampled marker motion: ``P``/``V`` (K, 3) every ``dt`` from ``t0``; after the last sample it holds the end
    point (velocity 0). Preset paths (mode "path"), drag live (mode "stream": follow_traj) and braking to a stop
    (mode "hold" / "stream": brake_traj)."""
    __slots__ = ("t0", "P", "V", "dt", "info", "mode")

    def __init__(self, t0, P, V, dt, info=None, mode="path"):
        self.t0, self.dt, self.mode = float(t0), float(dt), mode
        self.P = np.asarray(P, float)
        self.V = np.asarray(V, float)
        self.info = dict(info or {})

    def eval(self, t):
        k = (t - self.t0) / self.dt
        K = len(self.P)
        if k >= K - 1:
            return self.P[-1], _ZERO3
        if k <= 0:
            return self.P[0], self.V[0]
        j = int(k)
        f = k - j
        return self.P[j] + f * (self.P[j + 1] - self.P[j]), self.V[j] + f * (self.V[j + 1] - self.V[j])

    def end_t(self):
        return self.t0 + (len(self.P) - 1) * self.dt

    def remaining(self, t, step_s=0.1):
        """Positions from time t to the end (incl. the end point), every ``step_s`` (separation checks)."""
        k0 = int(max(0.0, (t - self.t0) / self.dt))
        st = max(1, int(round(step_s / self.dt)))
        idx = np.r_[np.arange(min(k0, len(self.P) - 1), len(self.P), st), len(self.P) - 1]
        return self.P[idx]


class LiveTarget:
    """Thread-safe, settable target source for FlightRunner (``targets`` = any callable f(t, logs) -> (N, 3|6)).

    Each drone has one immutable motion (``Hold`` or a sampled ``PathMotion``: preset path, drag live, braking)
    evaluated at the clock time of the call, so a moving marker advances every control tick without any writer
    involved. Every motion starts from the marker's current position AND velocity (no position or velocity steps,
    acceleration <= MAX_TARGET_ACCEL), except Go (``set``: a point target, the fly-to task). ``with_velocity=True``: the call
    returns (N, 6) ``[x, y, z, vx, vy, vz]`` (the runner gives the velocity only to velocity-aware policies, MLP #2 /
    TrackingExpert; MLP #1 gets the positions); False (default): (N, 3) positions as before."""

    MAX_HISTORY = 2000

    def __init__(self, n: int, default, clock=None, with_velocity: bool = False):
        self.n = int(n)
        d = np.broadcast_to(np.asarray(default, float), (self.n, 3))
        self._m = tuple(Hold(d[i]) for i in range(self.n))   # immutable; replaced (never mutated) by writers
        self._wlock = threading.Lock()      # writers only; the control loop never takes it
        self.clock = clock
        self.with_velocity = bool(with_velocity)
        self.history = []                   # [t, drone, [x, y, z]] every accepted set (flight record) + motion events
        self.dropped = 0

    def _now(self):
        return float(self.clock.now()) if self.clock is not None else time.monotonic()

    def full(self, t=None) -> np.ndarray:
        """(N, 6) positions + velocities at clock time ``t`` (default now)."""
        t = self._now() if t is None else t
        m = self._m
        out = np.empty((self.n, 6))
        for i in range(self.n):
            out[i, :3], out[i, 3:] = m[i].eval(t)
        return out

    def __call__(self, t=None, logs=None) -> np.ndarray:
        f = self.full()
        return f if self.with_velocity else f[:, :3].copy()

    def get(self) -> np.ndarray:
        return self.full()[:, :3].copy()

    def modes(self):
        return [m.mode for m in self._m]

    def motion(self, i):
        return self._m[int(i)]

    def _swap(self, i, motion, rec):
        """Under _wlock: replace drone i's motion (atomic reference swap of the tuple) and log ``rec``."""
        m = list(self._m)
        m[int(i)] = motion
        self._m = tuple(m)
        if rec is not None:
            if len(self.history) < self.MAX_HISTORY:
                self.history.append(rec)
            else:
                self.dropped += 1

    def set(self, i: int, xyz) -> np.ndarray:
        xyz = np.asarray(xyz, float).reshape(3)
        if not np.all(np.isfinite(xyz)):
            raise ValueError("target must be 3 finite numbers")
        with self._wlock:
            self._swap(i, Hold(xyz), [self._now(), int(i), xyz.tolist()])
        return self.get()

    def state(self, i: int, t=None):
        """(t, position (3,), velocity (3,), motion) of drone i's marker at clock time t (default now)."""
        t = self._now() if t is None else float(t)
        m = self._m[int(i)]
        p, v = m.eval(t)
        return t, np.array(p, float), np.array(v, float), m

    def plan_stream(self, i: int, goal, end: bool = False, max_speed: float = MAX_TARGET_SPEED,
                    max_accel: float = MAX_TARGET_ACCEL, tau: float = STREAM_TAU,
                    silence_s: float = STREAM_SILENCE_S, t=None):
        """Drag live, without applying it: the motion a ``stream`` message would start (see ``stream``) and
        {pos, vel (now), capped, t, motion}. Apply it with ``commit(i, motion, expect=<the motion it replaced>)``."""
        g = np.asarray(goal, float).reshape(3)
        if not np.all(np.isfinite(g)):
            raise ValueError("goal must be 3 finite numbers")
        t, pc, vc, old = self.state(i, t)
        dist = float(np.linalg.norm(g - pc))
        P, V = follow_traj(pc, vc, g, active_s=silence_s, settle=bool(end), max_speed=max_speed,
                           max_accel=max_accel, tau=tau)
        mo = PathMotion(t, P, V, PATH_DT, None, mode="stream")
        return {"pos": pc, "vel": vc, "capped": bool(dist / tau > max_speed + 1e-12), "t": t, "motion": mo,
                "replaces": old, "end_pos": P[-1].copy()}

    def commit(self, i: int, motion, rec=None, expect=None) -> bool:
        """Replace drone i's motion by ``motion`` (False, nothing changed, if ``expect`` is given and drone i's
        motion is no longer that object: someone else changed it in between)."""
        with self._wlock:
            if expect is not None and self._m[int(i)] is not expect:
                return False
            self._swap(i, motion, rec)
        return True

    def stream(self, i: int, goal, end: bool = False, max_speed: float = MAX_TARGET_SPEED, tau: float = STREAM_TAU,
               silence_s: float = STREAM_SILENCE_S, record: bool = False, max_accel: float = MAX_TARGET_ACCEL) -> dict:
        """Drag live: the marker of drone ``i`` steers from where it is NOW (position and velocity) straight toward
        ``goal`` at up to min(max_speed, distance / tau), accelerating / braking at <= max_accel, so a steady drag at
        u <= max_speed is followed at u with a lag of about u * tau; faster drags are capped at ``max_speed``.
        Unless ``end`` (the drag was released: go all the way to the release point and rest there), each message
        steers for at most ``silence_s``: if the stream stops, the marker then brakes to a stop where it is."""
        with self._wlock:
            info = self.plan_stream(i, goal, end, max_speed, max_accel, tau, silence_s)
            g = np.asarray(goal, float).reshape(3)
            self._swap(i, info["motion"],
                       [info["t"], int(i), g.tolist(), "stream_end" if end else "stream"] if (record or end) else None)
        return info

    def start_path(self, i: int, path: dict, t0=None, expect=None):
        """Start a built path (its P[0] must be the marker's position at ``t0``, default now). ``expect``: only if
        drone i's motion is still that object (else None is returned and nothing changes)."""
        with self._wlock:
            if expect is not None and self._m[int(i)] is not expect:
                return None
            t = self._now() if t0 is None else float(t0)
            info = {k: v for k, v in path.items() if k not in ("P", "V")}
            self._swap(i, PathMotion(t, path["P"], path["V"], path["dt"], info),
                       [t, int(i), np.asarray(path["P"][0]).tolist(), "path", info])
        return t

    def hold(self, i: int, mode="hold", max_accel: float = MAX_TARGET_ACCEL) -> np.ndarray:
        """Stop the marker of drone i: it brakes from its current velocity at <= max_accel (<= 0.33 s from 0.5 m/s,
        <= 8 cm) and rests there. Returns the point where it comes to rest."""
        with self._wlock:
            t, p, v, _ = self.state(i)
            if float(np.linalg.norm(v)) < 1e-9:
                mo, end = Hold(p, mode), p
            else:
                P, V = brake_traj(p, v, max_accel)
                mo, end = PathMotion(t, P, V, PATH_DT, None, mode=mode), P[-1].copy()
            self._swap(i, mo, [t, int(i), np.asarray(end).tolist(), mode])
        return np.asarray(end, float)

    def remaining(self, i: int, step_s: float = 0.1, t=None):
        """(M, 3) every point drone i's marker will still pass through: the rest of a preset path, of a drag (incl.
        a released drag still gliding to its release point) or of a stop; None if the marker stands still."""
        m = self._m[int(i)]
        if isinstance(m, PathMotion):
            t = self._now() if t is None else t
            if t < m.end_t():
                return m.remaining(t, step_s)
        return None

    def points(self, n: int) -> np.ndarray:
        """(1, n, 3): the current targets, for ``FlightRunner.static_checks`` (fence check before connecting)."""
        return np.broadcast_to(self.get(), (n, 3))[None].copy()

    def as_list(self):
        """meta.json["targets"] of the flight record: every target the UI set, [[t, drone, [x, y, z]], ...] (moving
        markers: also [t, drone, goal, "stream_end"|"path"|"hold", ...]; the 100 Hz marker is in flight.npz)."""
        return {"set": list(self.history), "current": self.get().tolist(), "history_dropped": self.dropped}


# ------------------------------------------------------------------------------------------------ policy
class LivePolicy:
    """Wraps a runtime policy for the runner. ``finished`` ((N,) bool, read by the runner every tick) is set by
    ``request_land``: the runner then HL-lands that drone exactly like at the end of ``flight_time_s``. A land
    request during the HL takeoff takes effect at the handover (the runner only consults ``finished`` in phase
    "policy"). Every other attribute (metadata, path, hz, firmware, meta, expert, ...) is forwarded to the inner
    policy, so ``deploy.runner.policy_metadata`` / ``policy_firmware`` see exactly what they see for the inner one."""

    def __init__(self, inner, n: int):
        self.inner = inner
        self.n = int(n)
        self.finished = np.zeros(self.n, bool)
        self._land_lock = threading.Lock()

    def __getattr__(self, name):               # only called for attributes not found on the wrapper
        if name in ("inner", "_land_lock", "finished"):
            raise AttributeError(name)
        return getattr(self.inner, name)

    def reset(self, mask=None):
        return self.inner.reset(mask)

    def act(self, log, target):
        return self.inner.act(log, target)

    def request_land(self, i=None):
        with self._land_lock:                   # HTTP + heartbeat threads; the control loop only reads
            f = self.finished.copy()
            if i is None:
                f[:] = True
            else:
                f[np.atleast_1d(np.asarray(i, int))] = True
            self.finished = f                   # atomic reference swap


# ------------------------------------------------------------------------------------------------ checks
def target_box(fence_lo, fence_hi, margin=TARGET_MARGIN, z_range=Z_RANGE):
    """Allowed target volume (lo, hi), same shape as the fence ((3,) or (N, 3), takeoff frames): the geofence shrunk by
    ``margin`` on x/y and below the ceiling (the runner's geofence trigger acts on the ESTIMATE, so a normal
    overshoot next to a wall would land every drone), z also clipped to the policy's training range."""
    lo = np.array(fence_lo, float, copy=True)
    hi = np.array(fence_hi, float, copy=True)
    lo[..., 0:2] += margin
    hi[..., 0:2] -= margin
    hi[..., 2] -= margin
    lo[..., 2] = np.maximum(lo[..., 2], z_range[0])
    hi[..., 2] = np.minimum(hi[..., 2], z_range[1])
    return lo, hi


def check_target(xyz, i, fence_lo, fence_hi, prev=None, z_range=Z_RANGE, max_step=MAX_STEP,
                 margin=TARGET_MARGIN) -> list:
    """Problems with flying drone ``i`` to ``xyz`` (empty list = accepted). All are hard rejections:
    closer than ``margin`` to the drone's geofence walls / ceiling (fence_lo/hi (N, 3) or (3,), takeoff frame) or
    outside it, z outside the policy's training range, a step > ``max_step`` from ``prev`` (the drone's current
    estimate; None = not checked)."""
    try:
        p = np.asarray(xyz, float).reshape(3)
    except Exception:
        return [f"target must be [x, y, z] (got {xyz!r})"]
    if not np.all(np.isfinite(p)):
        return [f"target must be 3 finite numbers (got {np.asarray(xyz).tolist()})"]
    lo = np.asarray(fence_lo, float)
    hi = np.asarray(fence_hi, float)
    if lo.ndim == 2:
        lo, hi = lo[int(i)], hi[int(i)]
    out = []
    names = "xyz"
    for k in range(3):
        a = lo[k] + (margin if k < 2 else 0.0)          # z floor: the training range (z >= 0.3) is the binding limit
        b = hi[k] - margin
        if a <= p[k] <= b:
            continue
        if p[k] < lo[k] or p[k] > hi[k]:
            out.append(f"outside the geofence: {names[k]} = {p[k]:.2f} m not in [{lo[k]:.2f}, {hi[k]:.2f}] "
                       f"(drone {int(i)} takeoff frame; room minus margin)")
        else:
            out.append(f"within {margin} m of the geofence: {names[k]} = {p[k]:.2f} m not in [{a:.2f}, {b:.2f}] "
                       f"(drone {int(i)} takeoff frame): an overshoot there would trip the geofence and land every "
                       "drone")
    if p[2] < z_range[0] or p[2] > z_range[1]:
        out.append(f"height z = {p[2]:.2f} m outside the policy's training range [{z_range[0]}, {z_range[1]}] m")
    if prev is not None:
        q = np.asarray(prev, float).reshape(3)
        if np.all(np.isfinite(q)):
            d = float(np.linalg.norm(p - q))
            if d > max_step:
                out.append(f"step {d:.2f} m from the drone's current estimate > {max_step} m (training range): "
                           "go there in shorter hops")
        else:
            out.append("no valid position estimate for this drone: cannot check the step size")
    return out


def _seg_point(a, b, p):
    """Distance from point p to segment a-b (2-D)."""
    ab = b - a
    L = float(ab @ ab)
    t = 0.0 if L < 1e-12 else float(np.clip((p - a) @ ab / L, 0.0, 1.0))
    return float(np.linalg.norm(a + t * ab - p))


def _seg_seg(a, b, c, d):
    """Minimum distance between segments a-b and c-d (2-D)."""
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
    if (o1 * o2 < 0) and (o3 * o4 < 0):
        return 0.0                                        # proper crossing
    return min(_seg_point(a, b, c), _seg_point(a, b, d), _seg_point(c, d, a), _seg_point(c, d, b))


def check_separation(i, target_room, est_room, targets_room, min_sep=MIN_SEPARATION, path_sep=PATH_SEPARATION) -> list:
    """Problems between drone ``i``'s new target and every other drone j (ROOM frame, horizontal x/y like the runner's
    separation trigger, which also catches a drone stacked over another's downwash):
      * the target within ``min_sep`` of drone j's active target or current estimate;
      * the straight path est_i -> target within ``path_sep`` of drone j's estimate or of j's path est_j -> target_j.
    ``est_room`` (N, >=2) current estimates (NaN = unknown, skipped); ``targets_room`` (N, >=2) active targets or None
    (NaN row = none)."""
    t = np.asarray(target_room, float)[:2]
    E = np.asarray(est_room, float)[:, :2]
    T = None if targets_room is None else np.asarray(targets_room, float)[:, :2]
    out = []
    ei = E[i]
    for j in range(len(E)):
        if j == i:
            continue
        ej = E[j]
        tj = None if T is None or not np.all(np.isfinite(T[j])) else T[j]
        if tj is not None:
            d = float(np.linalg.norm(t - tj))
            if d < min_sep:
                out.append(f"too close to drone {j}'s target: {d:.2f} m apart (room frame, horizontal) < {min_sep} m")
        if np.all(np.isfinite(ej)):
            d = float(np.linalg.norm(t - ej))
            if d < min_sep:
                out.append(f"too close to drone {j}'s current position: {d:.2f} m (horizontal) < {min_sep} m")
            if np.all(np.isfinite(ei)):
                d = _seg_point(ei, t, ej)
                if d < path_sep:
                    out.append(f"the path passes {d:.2f} m from drone {j} (horizontal) < {path_sep} m")
                if tj is not None:
                    d = _seg_seg(ei, t, ej, tj)
                    if d < path_sep:
                        out.append(f"the path comes within {d:.2f} m of drone {j}'s path to its target "
                                   f"(horizontal) < {path_sep} m: the paths cross")
    return out


# ------------------------------------------------------------------------------------------------ preset paths
def _lap(kind, size, n=4000):
    """One lap of a closed horizontal shape around (0, 0, 0): (M, 3) dense points and cumulative arc length."""
    th = np.linspace(0.0, 2 * np.pi, n + 1)
    a = size / 2.0
    if kind == "circle":                                  # diameter = size, starts at (+r, 0), counter-clockwise
        Q = np.column_stack([a * np.cos(th), a * np.sin(th), np.zeros_like(th)])
    elif kind == "figure8":                               # lemniscate of Gerono: width = size, height = size / 2
        Q = np.column_stack([a * np.sin(th), 0.5 * a * np.sin(2 * th), np.zeros_like(th)])
    elif kind == "figure8_slant":                         # the same, tilted about y: z = PATH_SLANT x (+-size/4)
        Q = np.column_stack([a * np.sin(th), 0.5 * a * np.sin(2 * th), PATH_SLANT * a * np.sin(th)])
    else:
        raise ValueError(kind)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    return Q, s


def _shape_constants(kind, n=20000):
    """Closed shape of size 1 m: (max curvature [1/m], lap length [m]), numerically (3-D)."""
    Q, sl = _lap(kind, 1.0, n)
    d1 = np.gradient(Q, sl, axis=0)
    d2 = np.gradient(d1, sl, axis=0)
    kappa = np.linalg.norm(np.cross(d1, d2), axis=1) / np.maximum(np.linalg.norm(d1, axis=1), 1e-12) ** 3
    return float(kappa[5:-5].max()), float(sl[-1])


_K8, _L8 = _shape_constants("figure8")
_K8S, _L8S = _shape_constants("figure8_slant")
# peak marker acceleration of a path at its full speed v = PATH_ACCEL_K[kind] * v^2 / size (line: the cosine profile's
# turn-around v^2 / (size / 2); circle: v^2 / r; figure-8: v^2 * its maximum curvature); the 1 s speed ramps add less
# (tangential <= 0.8 m/s^2 while the lateral part is at most a quarter of its peak).
PATH_ACCEL_K = {"line": 2.0, "circle": 2.0, "figure8": _K8, "figure8_slant": _K8S}
# duration of the path body = repeats * PATH_LEN_K[kind] * size / speed (+ the ramp time, <= 1 s, circle / figure-8)
PATH_LEN_K = {"line": math.pi, "circle": math.pi, "figure8": _L8, "figure8_slant": _L8S}


def path_params_problems(kind, size, speed, repeats, axis="x", max_speed=MAX_TARGET_SPEED,
                         max_accel=MAX_TARGET_ACCEL, max_s=MAX_PATH_S) -> list:
    """Problems with preset-path PARAMETERS, found without building the path (cheap; audit mm5): kind / axis,
    size / speed / repeats ranges, the peak marker acceleration PATH_ACCEL_K v^2 / size against ``max_accel`` (with
    the fastest safe speed for this size and the smallest safe size for this speed), and the body's duration
    against ``max_s``. Empty = buildable (the built path is then checked point by point by check_path)."""
    lim = PATH_LIMITS
    out = []
    if kind not in PATH_KINDS:
        out.append(f"kind must be one of {list(PATH_KINDS)} (got {kind!r})")
    if axis not in PATH_AXES:
        out.append(f"axis must be one of {list(PATH_AXES)} (got {axis!r})")
    ok_num = []
    for name, v, (a, b) in (("size", size, lim["size"]), ("speed", speed, (lim["speed"][0], min(lim["speed"][1],
                                                                                              max_speed)))):
        if (isinstance(v, bool) or not isinstance(v, (int, float)) or not -10 ** 9 <= v <= 10 ** 9
                or not math.isfinite(float(v))):                  # NaN fails the range test too
            out.append(f"{name} must be a finite number (got {v!r})")
        elif not a - 1e-12 <= float(v) <= b + 1e-12:
            out.append(f"{name} {float(v):g} {'m' if name == 'size' else 'm/s'} outside [{a:g}, {b:g}]" +
                       (f" (the marker speed cap is {max_speed:g} m/s, the trained maximum)" if name == "speed" else
                        " m"))
        else:
            ok_num.append(name)
    if isinstance(repeats, bool) or not isinstance(repeats, int) or not lim["repeats"][0] <= repeats <= lim["repeats"][1]:
        out.append(f"repeats must be an integer {lim['repeats'][0]}..{lim['repeats'][1]} (got {repeats!r})")
    elif len(ok_num) == 2 and kind in PATH_KINDS:
        size, speed = float(size), float(speed)
        k = PATH_ACCEL_K[kind]
        acc = k * speed ** 2 / size
        if acc > max_accel + 1e-9:
            v_ok = math.floor(min(max_speed, math.sqrt(max_accel * size / k)) * 100) / 100
            s_ok = math.ceil(k * speed ** 2 / max_accel * 100) / 100
            what = {"line": "line's turns at its ends need", "circle": "circle needs", "figure8": "figure-8's tightest turns "
                    "need", "figure8_slant": "slanted figure-8's tightest turns need"}[kind]
            out.append(f"too tight: the {what} {acc:.2f} m/s^2 of marker acceleration > {max_accel:g} m/s^2 "
                       f"(the trained envelope). At size {size:g} m use a speed <= {v_ok:.2f} m/s"
                       + (f", or at {speed:g} m/s a size >= {s_ok:.2f} m" if s_ok <= lim["size"][1] else ""))
        body = repeats * PATH_LEN_K[kind] * size / speed + (0.0 if kind == "line" else PATH_RAMP_S)
        if body > max_s:
            out.append(f"the path takes {body:.0f} s > {max_s:.0f} s: fewer repeats, a smaller size or a higher speed")
    return out


def build_path(kind, center, size, speed, repeats=1, axis="x", start=None, lead_in_s=PATH_LEAD_IN_S,
               max_speed=MAX_TARGET_SPEED, dt=PATH_DT, ramp_s=PATH_RAMP_S) -> dict:
    """Time-parameterised marker path (takeoff frame of one drone), sampled every ``dt``:
      line    back and forth along ``axis`` through ``center``, length ``size``: x = c - size/2 cos(w t), so it starts
              and turns at the ends with zero velocity, peak speed = ``speed``; one repeat = there and back;
      circle  horizontal, diameter ``size`` around ``center``, constant ``speed`` (raised-cosine ramps of ``ramp_s``
              at both ends), one repeat = one lap, starts at center + (size/2, 0, 0);
      figure8 horizontal lemniscate, ``size`` wide and size/2 deep, constant ``speed`` with the same ramps;
      figure8_slant  the same figure-8 tilted along x: height = center z + PATH_SLANT x (one loop size/4 higher, the
              other size/4 lower), constant 3-D ``speed``.
    ``start`` (the marker's current point; None = no lead-in): a smoothstep lead-in from there to the path start that
    takes max(lead_in_s, 1.5 distance / max_speed) seconds (zero velocity at both ends, peak <= max_speed).
    Returns {P (K,3), V (K,3) analytic-consistent velocities, dt, lead_in_s, duration_s, max_speed (of the samples),
    kind, center, size, speed, repeats, axis, start}. Raises ValueError for bad parameters (the caller's 400)."""
    if kind not in PATH_KINDS:
        raise ValueError(f"kind must be one of {list(PATH_KINDS)} (got {kind!r})")
    if axis not in PATH_AXES:
        raise ValueError(f"axis must be one of {list(PATH_AXES)} (got {axis!r})")
    if isinstance(repeats, bool) or not isinstance(repeats, (int, np.integer)):
        raise ValueError(f"repeats must be an integer (got {repeats!r})")
    c = np.asarray(center, float).reshape(3)
    if not np.all(np.isfinite(c)):
        raise ValueError("center must be 3 finite numbers")
    lim = PATH_LIMITS
    size, speed = float(size), float(speed)
    if not lim["size"][0] <= size <= lim["size"][1]:
        raise ValueError(f"size {size:g} m outside [{lim['size'][0]}, {lim['size'][1]}] m")
    if not (lim["speed"][0] <= speed <= lim["speed"][1]) or speed > max_speed + 1e-12:
        raise ValueError(f"speed {speed:g} m/s outside [{lim['speed'][0]}, {min(lim['speed'][1], max_speed)}] m/s "
                         f"(the marker speed cap is {max_speed:g} m/s, the trained maximum)")
    if isinstance(repeats, bool) or int(repeats) != repeats or not lim["repeats"][0] <= repeats <= lim["repeats"][1]:
        raise ValueError(f"repeats must be an integer {lim['repeats'][0]}..{lim['repeats'][1]} (got {repeats!r})")
    repeats = int(repeats)
    if kind == "line":
        e = np.zeros(3)
        e["xyz".index(axis)] = 1.0
        half = size / 2.0
        w = speed / half
        T = repeats * 2 * np.pi / w
        t = np.arange(int(np.ceil(T / dt)) + 1) * dt
        t[-1] = T
        P = c + np.outer(-half * np.cos(w * t), e)
        V = np.outer(half * w * np.sin(w * t), e)
    else:
        Q, sl = _lap(kind, size)
        L = sl[-1]
        D = repeats * L
        R = min(ramp_s, D / speed)                         # short paths: shorter ramps, never above ``speed``
        T = D / speed + R
        t = np.arange(int(np.ceil(T / dt)) + 1) * dt
        t[-1] = T
        up = np.clip(t / R, 0, 1)
        dn = np.clip((T - t) / R, 0, 1)
        # arc length = speed * integral of min(ramp_up, ramp_down) with raised-cosine ramps (closed form)
        ri = lambda x: 0.5 * (x - np.sin(np.pi * x) / np.pi)          # integral of 0.5 (1 - cos(pi x)) dx, x in [0, 1]
        s_arc = speed * np.where(t < R, R * ri(up), np.where(t <= T - R, R / 2 + (t - R), D / speed - R * ri(dn)))
        s_arc = np.clip(s_arc * (D / s_arc[-1]), 0.0, D)
        u = np.mod(s_arc, L)
        u[-1] = L if repeats else 0.0
        P = c + np.column_stack([np.interp(u, sl, Q[:, k]) for k in range(3)])
        f = 0.5 * (1 - np.cos(np.pi * np.minimum(up, dn)))                     # speed profile factor
        tang = np.gradient(Q, sl, axis=0)
        tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-12)
        Tg = np.column_stack([np.interp(u, sl, tang[:, k]) for k in range(3)])
        Tg /= np.maximum(np.linalg.norm(Tg, axis=1, keepdims=True), 1e-12)
        V = Tg * (speed * f)[:, None]
    lead = 0.0
    if start is not None:
        s0 = np.asarray(start, float).reshape(3)
        dist = float(np.linalg.norm(P[0] - s0))
        if dist > 1e-6:
            lead = max(float(lead_in_s), 1.5 * dist / max_speed)
            tl = np.arange(int(np.ceil(lead / dt))) * dt          # excludes the joint (P[0] follows)
            x = tl / lead
            h = 3 * x ** 2 - 2 * x ** 3
            hd = (6 * x - 6 * x ** 2) / lead
            p0 = P[0].copy()
            P = np.vstack([s0 + np.outer(h, p0 - s0), P])
            V = np.vstack([np.outer(hd, p0 - s0), V])
    sp = np.linalg.norm(V, axis=1)
    return {"P": P, "V": V, "dt": float(dt), "lead_in_s": float(lead), "duration_s": float((len(P) - 1) * dt),
            "max_speed": float(sp.max()) if len(sp) else 0.0, "kind": kind, "center": c.tolist(), "size": size,
            "speed": speed, "repeats": repeats, "axis": axis,
            "start": None if start is None else np.asarray(start, float).reshape(3).tolist()}


def check_path(path: dict, i, target_lo, target_hi, max_speed=MAX_TARGET_SPEED, max_s=MAX_PATH_S,
               max_accel=MAX_TARGET_ACCEL) -> list:
    """Problems with a built path for drone ``i``: ANY sample outside the allowed target box (target_lo/hi: fence minus
    margin, z in the trained range; (N, 3) or (3,), takeoff frame), a sample faster than ``max_speed``, a marker
    acceleration above ``max_accel`` (finite differences, 2 % tolerance), too long."""
    P = np.asarray(path["P"], float)
    lo = np.asarray(target_lo, float)
    hi = np.asarray(target_hi, float)
    if lo.ndim == 2:
        lo, hi = lo[int(i)], hi[int(i)]
    out = []
    names = "xyz"
    dt = path["dt"]
    for k in range(3):
        bad = np.flatnonzero((P[:, k] < lo[k] - 1e-9) | (P[:, k] > hi[k] + 1e-9))
        if bad.size:
            j = bad[np.argmax(np.maximum(lo[k] - P[bad, k], P[bad, k] - hi[k]))]
            out.append(f"the path leaves the allowed volume: {names[k]} reaches {P[j, k]:.2f} m (t = {j * dt:.1f} s, "
                       f"{bad.size} of {len(P)} points outside [{lo[k]:.2f}, {hi[k]:.2f}] m, drone {int(i)} takeoff "
                       "frame: fence minus margin, trained heights)")
    vmax = float(np.max(np.linalg.norm(path["V"], axis=1))) if len(P) else 0.0
    if vmax > max_speed + 1e-6:
        out.append(f"the marker would move at {vmax:.2f} m/s > {max_speed:g} m/s (the trained maximum)")
    if len(P) > 1:
        amax = float(np.max(np.linalg.norm(np.diff(path["V"], axis=0), axis=1))) / dt
        if amax > max_accel * 1.02:
            out.append(f"the marker would accelerate at {amax:.2f} m/s^2 > {max_accel:g} m/s^2 (the trained "
                       "envelope): a larger size or a lower speed")
    if path["duration_s"] > max_s:
        out.append(f"the path takes {path['duration_s']:.0f} s > {max_s:.0f} s: fewer repeats or a higher speed")
    return out


def _pts_seg(P, a, b):
    """Distances (K,) from points P (K, 2) to segment a-b (2-D)."""
    ab = b - a
    L = float(ab @ ab)
    if L < 1e-12:
        return np.linalg.norm(P - a, axis=1)
    t = np.clip((P - a) @ ab / L, 0.0, 1.0)
    return np.linalg.norm(a + t[:, None] * ab - P, axis=1)


def _pts_pts(A, B, chunk=2000):
    """Minimum distance between two point sets (K, 2) and (M, 2)."""
    best = np.inf
    for k in range(0, len(A), chunk):
        d = np.linalg.norm(A[k:k + chunk, None, :] - B[None, :, :], axis=2)
        best = min(best, float(d.min()))
    return best


def _pts_min(A, B, chunk=1000):
    """(K,) distance from each point of A (K, 2) to the nearest point of B (M, 2)."""
    out = np.empty(len(A))
    for k in range(0, len(A), chunk):
        out[k:k + chunk] = np.linalg.norm(A[k:k + chunk, None, :] - B[None, :, :], axis=2).min(axis=1)
    return out


def check_moving_separation(i, goal_room, est_room, targets_room, paths_room, approach=None,
                            min_sep=MIN_SEPARATION, path_sep=PATH_SEPARATION, margin=MOVING_SEP_MARGIN,
                            from_current=False) -> list:
    """Separation of drone ``i``'s marker when a marker MOVES (ROOM frame, horizontal, like check_separation):
    ``goal_room`` (K, >=2) every point i's marker will occupy (K = 1: a Go / dragged point; K > 1: the samples of
    its drag motion or preset path); ``paths_room[j]`` (M, >=2) every point drone j's marker will still pass through
    (the rest of its preset path, of a drag incl. a released drag still gliding, of a stop) or None (standing);
    ``approach`` optional (a, b) = the straight segment from i's estimate to its target / dragged point. Every
    check involving a moving marker uses ``min_sep + margin`` / ``path_sep + margin`` (audit mm2):
      * a goal point within min_sep + margin of j's marker motion;
      * ``approach`` within path_sep + margin of j's marker motion;
      * K > 1: a goal point within min_sep + margin of j's estimate or (j standing) j's target, or within
        path_sep + margin of j's straight approach est_j -> target_j.
    ``from_current`` (G[0] = i's marker now): a moving goal that only moves AWAY from j (never closer than it
    starts) is accepted, so a marker that ended up too close (the other drone moved) can always be dragged clear.
    (A point target vs j's estimate / target / approach is check_separation's job.)"""
    G = np.asarray(goal_room, float).reshape(-1, np.asarray(goal_room).shape[-1])[:, :2]
    E = np.asarray(est_room, float)[:, :2]
    T = None if targets_room is None else np.asarray(targets_room, float)[:, :2]
    msep, psep = min_sep + margin, path_sep + margin
    moving_i = len(G) > 1
    out = []

    def worse(dists, sep):
        d = float(np.min(dists))
        if d >= sep:
            return None
        if from_current and moving_i and d >= float(dists[0]) - 1e-3:     # never closer than now: moving away
            return None
        return d

    for j in range(len(E)):
        if j == i:
            continue
        Pj = None if paths_room is None or paths_room[j] is None else np.asarray(paths_room[j], float)[:, :2]
        if Pj is not None and not len(Pj):
            Pj = None
        ej = E[j] if np.all(np.isfinite(E[j])) else None
        tj = T[j] if T is not None and np.all(np.isfinite(T[j])) else None
        if Pj is not None:
            d = worse(_pts_min(G, Pj), msep)
            if d is not None:
                out.append(f"comes {d:.2f} m (horizontal) from where drone {j}'s marker is still going (its preset "
                           f"path or drag) < {msep:.1f} m (moving-marker separation)")
            if approach is not None:
                a, b = (np.asarray(x, float)[:2] for x in approach)
                if np.all(np.isfinite(a)):
                    d = float(np.min(_pts_seg(Pj, a, b)))
                    if d < psep:
                        out.append(f"the straight path there passes {d:.2f} m from where drone {j}'s marker is still "
                                   f"going (horizontal) < {psep:.1f} m")
        if moving_i:
            if ej is not None:
                d = worse(np.linalg.norm(G - ej, axis=1), msep)
                if d is not None:
                    out.append(f"the marker's path comes {d:.2f} m (horizontal) from drone {j}'s current position "
                               f"< {msep:.1f} m (moving-marker separation)")
            if tj is not None and Pj is None:
                d = worse(np.linalg.norm(G - tj, axis=1), msep)
                if d is not None:
                    out.append(f"the marker's path comes {d:.2f} m (horizontal) from drone {j}'s target "
                               f"< {msep:.1f} m (moving-marker separation)")
            if ej is not None and tj is not None and Pj is None:
                d = worse(_pts_seg(G, ej, tj), psep)
                if d is not None:
                    out.append(f"the marker's path comes {d:.2f} m (horizontal) from drone {j}'s path to its target "
                               f"< {psep:.1f} m")
    return out


def policy_info(policy) -> dict:
    """{task, obs_version, max_target_speed, z_range, max_target_accel, velocity_aware, problems} of a loaded policy
    (config / predictor), from ``deploy.runner.policy_task_info`` (the same rules as MLPPolicy and the runner).
    The UI's limits come from the policy's metadata when it has them, else MLP #2's: max_target_speed =
    min(HARD_MAX_TARGET_SPEED, metadata) (no metadata: MAX_TARGET_SPEED); z_range = metadata ``z_range`` with the top
    at most HARD_Z_MAX (no metadata: Z_RANGE); max_target_accel = metadata ``max_target_accel`` (MLP 2.5: 2.5 m/s^2;
    no metadata: MAX_TARGET_ACCEL)."""
    from deploy.runner import policy_task_info
    info = policy_task_info(policy)
    mts = info["max_target_speed"]
    md = getattr(policy, "metadata", None) or {}
    zr = md.get("z_range")
    try:
        zr = (float(zr[0]), min(float(zr[1]), HARD_Z_MAX)) if zr is not None else Z_RANGE
        if not (0.0 < zr[0] < zr[1]):
            zr = Z_RANGE
    except (TypeError, ValueError, IndexError):
        zr = Z_RANGE
    acc = md.get("max_target_accel")
    acc = float(acc) if isinstance(acc, (int, float)) and 0.0 < float(acc) <= 3.0 else MAX_TARGET_ACCEL
    return {"task": info["task"], "obs_version": info["obs_version"],
            "max_target_speed": float(min(HARD_MAX_TARGET_SPEED, mts)) if mts is not None else MAX_TARGET_SPEED,
            "max_target_speed_source": "policy metadata" if mts is not None else "UI cap",
            "z_range": tuple(zr), "max_target_accel": acc,
            "velocity_aware": bool(info["velocity_aware"]), "problems": list(info["problems"])}


# ------------------------------------------------------------------------------------------------ predict
TRACK_EXPERT_SPECS = ("expert-track",)


def load_policy(spec: str, n: int, rate_hz: float):
    """deploy.fly.load_policy ('expert' = PositionExpert = MLP #1's teacher, or an MLP .npz), plus 'expert-track' =
    ``runtime.expert.TrackingExpert`` (MLP #2's teacher: the same PID plus marker-velocity feed-forward)."""
    if spec in TRACK_EXPERT_SPECS:
        from runtime.expert import TrackingExpert
        p = TrackingExpert(n, hz=rate_hz)
        p.path = "runtime.expert.TrackingExpert"
        return p
    from deploy.fly import load_policy as _lp
    return _lp(spec, n, rate_hz)


class Predictor:
    """Fast offline cfsim rollout of the SAME policy (type and weights) from a drone's current estimated state.

    Start state (exact cfsim support via ``cfsim.core.init_state``): the true state of the 1-drone CFEnv is set to the
    drone's ESTIMATE (position, velocity, roll/pitch/yaw, body rates from gyro) with rotors at hover thrust, takeoff
    frame = world frame shifted by the takeoff point (heading 0). APPROXIMATIONS: (a) truth = estimate at the start
    (the real estimator error is unknown); (b) the policy starts freshly reset (zero integrators / previous action =
    the unlock packet), exactly as at the runner's handover, not with its live internal state; (c) nominal (not
    randomised) Crazyflie parameters, default extras (radio, drafts, battery, ...) with a fixed seed. On the ground
    (no estimate or z < 0.15 m) it starts at the end of the HL takeoff: hover at (est x, est y, takeoff_height).
    """

    def __init__(self, policy_spec: str = "expert", rate_hz: float = 100.0, firmware: str = "2026.08",
                 takeoff_height: float = 0.4, drones_on_dongle: int = 2, env_kwargs: dict | None = None):
        self.policy_spec = policy_spec
        self.rate_hz = float(rate_hz)
        self.firmware = firmware
        self.takeoff_height = float(takeoff_height)
        self.drones_on_dongle = int(drones_on_dongle)
        self.env_kwargs = dict(env_kwargs or {})
        self._lock = threading.Lock()           # one rollout at a time (the policy/env objects are reused)
        self._env = None
        self._pol = None

    def _setup(self):
        if self._env is None:
            from cfsim import CFEnv
            from cfsim.deploy import sim_firmware_for_tag
            try:
                fw = sim_firmware_for_tag(self.firmware)
            except Exception:
                fw = "2026.08"
            kw = dict(seed=0, cmd_hz=int(round(self.rate_hz)), randomize=False, auto_reset=False, max_time_s=1e6,
                      spawn="air", spawn_yaw=0.0, firmware=fw, drones_per_world=1,
                      drones_on_dongle=self.drones_on_dongle)
            kw.update(self.env_kwargs)
            self._env = CFEnv(1, **kw)
            self._env.reset()
        if self._pol is None:
            self._pol = load_policy(self.policy_spec, 1, self.rate_hz)

    def _start_state(self, start_log, seed):
        from cfsim import state as st
        from cfsim.core import init_state
        from cfsim.params import P_G, P_MASS, P_Z_REST
        env = self._env
        r_env, r_draft = (np.random.default_rng(q) for q in np.random.SeedSequence(seed).spawn(2))
        env.rng, env.drafts.rng = r_env, r_draft            # same seed -> same rollout (CFEnv's own seeding)
        env.reset()                                         # fresh params / radio / drafts, deterministic per seed
        P = env.P[:1]
        z_rest = float(P[0, P_Z_REST])
        lg = None if start_log is None else np.asarray(start_log, float).reshape(-1)
        airborne = lg is not None and lg.size >= 12 and np.all(np.isfinite(lg[:12])) and lg[2] > AIRBORNE_Z
        if airborne:
            pos_to = lg[0:3].copy()
            vel = lg[3:6].copy()
            rpy = np.array([math.radians(lg[6]), -math.radians(lg[7]), math.radians(lg[8])])
            omega = np.radians(lg[9:12])
            mode = "estimate"
        else:
            xy = (lg[0:2] if lg is not None and lg.size >= 2 and np.all(np.isfinite(lg[0:2])) else np.zeros(2))
            pos_to = np.array([xy[0], xy[1], self.takeoff_height])
            vel = np.zeros(3)
            rpy = np.zeros(3)
            omega = np.zeros(3)
            mode = "takeoff_hover"
        p0 = np.array([0.0, 0.0, z_rest])
        hov = float(np.floor(np.asarray(env.params.hover_thrust_u16(env.firmware)).reshape(-1)[0]))
        mt = np.full((1, 4), P[0, P_MASS] * P[0, P_G] / 4.0)
        S = init_state(P, (p0 + pos_to)[None], vel=vel[None], rpy=rpy[None], omega=omega[None], motor_thrust=mt,
                       landed=np.zeros(1, bool), unlocked=True, sp_thrust=hov, p0=p0[None], psi0=np.zeros(1),
                       flags=env.flags)
        env.S[0] = S[0]
        env.finished[:] = False
        env.obs = env.S[:, st.OBS:st.OBS + st.NOBS].copy()
        return mode, pos_to, p0

    def predict(self, start_log, target, seconds: float = 6.0, seed: int = 0, out_hz: float = 50.0,
                target_dt: float | None = None, score_from_s: float = 0.0) -> dict:
        """``target``: one point (3,) or a marker trajectory (K, 3) / (K, 6) sampled every ``target_dt`` (default the
        control period; after the last sample it holds the last point). With a trajectory the verdict also has the
        tracking error (estimate / simulated truth vs the marker at the same time) averaged from ``score_from_s``
        (e.g. after the lead-in), and the result has ``target_path`` (the marker, <= out_hz) for drawing. A
        velocity-aware policy (MLP #2, TrackingExpert) gets (1, 6) targets, every other one (1, 3) positions."""
        from cfsim import state as st
        from deploy.runner import target_velocity_aware
        traj = np.asarray(target, float)
        moving = traj.ndim == 2 and traj.shape[0] > 1
        if traj.ndim == 1 or traj.shape[0] == 1:
            traj = traj.reshape(1, -1)
        if traj.shape[1] == 3:
            traj = np.hstack([traj, np.zeros((len(traj), 3))])
        if traj.shape[1] != 6:
            raise ValueError("target must be (3,), (K, 3) or (K, 6)")
        with self._lock:
            t_wall = time.perf_counter()
            self._setup()
            env, pol = self._env, self._pol
            aware = target_velocity_aware(pol)
            dt_c = 1.0 / self.rate_hz
            tdt = float(target_dt) if target_dt else dt_c
            K = len(traj)

            def tgt_at(k):                                  # target row at control step k (time k * dt_c)
                return traj[min(K - 1, int(round(k * dt_c / tdt)))]
            mode, start, p0 = self._start_state(start_log, seed)
            pol.reset()
            steps = int(round(seconds * self.rate_hz))
            every = max(1, int(round(self.rate_hz / out_hz)))
            obs = env.obs.copy()
            path = [start.tolist()]
            tpath = [tgt_at(0)[:3].tolist()]
            errs = []
            errs_est = []
            max_tilt = 0.0
            crashed = False
            status = "running"
            for k in range(1, steps + 1):
                row = tgt_at(k - 1)
                with np.errstate(all="ignore"):
                    a = np.asarray(pol.act(obs, row[None] if aware else row[None, :3]), float).reshape(1, 4)
                if not np.all(np.isfinite(a)):
                    status = "non-finite policy action"
                    crashed = True
                    break
                obs, _, term, trunc, info = env.step(a)
                pos = env.S[0, st.POS:st.POS + 3] - p0
                tk = tgt_at(k)[:3]
                errs.append(float(np.linalg.norm(pos - tk)))
                errs_est.append(float(np.linalg.norm(env.S[0, st.EST_POS:st.EST_POS + 3] - tk)))
                q = env.S[0, st.QUAT:st.QUAT + 4]
                # tilt = angle between body z and world z: cos = 1 - 2 (qx^2 + qy^2)
                c = 1.0 - 2.0 * (q[1] ** 2 + q[2] ** 2)
                max_tilt = max(max_tilt, math.degrees(math.acos(max(-1.0, min(1.0, c)))))
                if k % every == 0:
                    path.append(pos.tolist())
                    tpath.append(tk.tolist())
                if term[0] or env.finished[0]:
                    crashed = True
                    status = st.STATUS_NAMES[int(info["status"][0])] if int(info["status"][0]) < len(
                        st.STATUS_NAMES) else str(int(info["status"][0]))
                    if (k % every) != 0:
                        path.append(pos.tolist())
                    break
            dt = 1.0 / self.rate_hz
            e = np.asarray(errs)
            ee = np.asarray(errs_est)

            def first_below(x, r):
                idx = np.flatnonzero(x <= r)
                return None if idx.size == 0 else round(float((idx[0] + 1) * dt), 3)

            t10, t25 = first_below(e, 0.10), first_below(e, 0.25)
            hold = int(round(1.0 / dt))                    # the last 1.0 s of the run
            holds = bool(not crashed and ee.size >= hold and np.all(ee[-hold:] <= 0.10))
            # *_est: the drone's own (simulated Flow-deck) estimate, what the controller and the live panel see;
            # *_true / reached_* / final_err: the simulated TRUE position (includes estimator drift, ~0.1-0.2 m)
            verdict = {"reached_10cm": t10 is not None, "reached_25cm": t25 is not None, "time_to_10cm": t10,
                       "time_to_25cm": t25, "final_err": float(e[-1]) if e.size else None,
                       "final_err_true": float(e[-1]) if e.size else None,
                       "final_err_est": float(ee[-1]) if ee.size else None,
                       "time_to_10cm_est": first_below(ee, 0.10), "holds_10cm_est": holds,
                       "max_tilt_deg": float(max_tilt), "crashed": bool(crashed), "status": status}
            out = {"path": path, "hz": self.rate_hz / every, "verdict": verdict,
                   "start": {"from": mode, "xyz": [float(v) for v in start]},
                   "seconds": float(seconds), "velocity_aware": bool(aware)}
            if moving:
                k0 = int(round(score_from_s / dt))
                sl_e, sl_t = ee[k0:], e[k0:]
                verdict.update(
                    track_from_s=float(score_from_s),
                    track_err_est_mean=float(sl_e.mean()) if sl_e.size else None,
                    track_err_est_max=float(sl_e.max()) if sl_e.size else None,
                    track_err_true_mean=float(sl_t.mean()) if sl_t.size else None)
                out["target_path"] = tpath
            out["compute_ms"] = (time.perf_counter() - t_wall) * 1e3
            return out


class PredictorProcess:
    """``Predictor`` in a persistent worker PROCESS (same ``predict`` interface), so a Preview never competes with the
    control loop for the GIL. Measured (plan-ui.md Findings): an in-thread rollout starves other Python threads for
    its whole duration (~50 ms), because cfsim's draft model calls numpy's Generator, which releases and re-takes the
    GIL every env step; that restarts the waiting thread's switch-interval timer (CPython GIL convoy), so the control
    loop missed 3 ticks (39 ms late) per Preview. The worker is a plain ``python -m ui.live --worker`` (no
    multiprocessing main-module re-import), talks length-prefixed pickles over its stdin/stdout and runs at a lower
    scheduling priority (nice +10)."""

    def __init__(self, policy_spec: str = "expert", rate_hz: float = 100.0, firmware: str = "2026.08",
                 takeoff_height: float = 0.4, drones_on_dongle: int = 2, env_kwargs: dict | None = None,
                 nice: int = 10):
        import json
        import os
        import subprocess
        import sys
        from pathlib import Path
        root = str(Path(__file__).resolve().parents[1])
        kw = dict(policy_spec=policy_spec, rate_hz=rate_hz, firmware=firmware, takeoff_height=takeoff_height,
                  drones_on_dongle=drones_on_dongle, env_kwargs=env_kwargs)
        env = dict(os.environ)
        env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        self._cmd = [sys.executable, "-m", "ui.live", "--worker", json.dumps(kw), str(int(nice))]
        self._popen_kw = dict(stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0, cwd=root, env=env)
        self._lock = threading.Lock()
        self._rid = 0
        self.restarts = 0
        self.takeoff_height = float(takeoff_height)
        self._proc = None
        self._spawn()

    def _spawn(self):
        import subprocess
        self._proc = subprocess.Popen(self._cmd, **self._popen_kw)

    def _kill(self):
        p = self._proc
        if p is None:
            return
        try:
            p.kill()
            p.wait(2.0)
        except Exception:
            pass
        for f in (p.stdin, p.stdout):
            try:
                f.close()
            except Exception:
                pass

    def predict(self, start_log, target, seconds: float = 6.0, seed: int = 0, timeout: float = 30.0,
                target_dt: float | None = None, score_from_s: float = 0.0, out_hz: float = 50.0) -> dict:
        args = (None if start_log is None else np.asarray(start_log, float), np.asarray(target, float),
                float(seconds), int(seed), float(out_hz), target_dt, float(score_from_s))
        with self._lock:                                   # the HTTP thread blocks in select/read WITHOUT the GIL
            if self._proc.poll() is not None:              # crashed worker: start a new one
                self._kill()
                self._spawn()
                self.restarts += 1
            self._rid += 1
            rid = self._rid
            try:
                _send_msg(self._proc.stdin, (rid, args))
                t_end = time.monotonic() + timeout
                while True:                                # replies are tagged; a stale one is discarded
                    got, ok, out = _recv_msg(self._proc.stdout, max(0.0, t_end - time.monotonic()))
                    if got == rid:
                        break
            except (TimeoutError, EOFError, OSError, BrokenPipeError) as e:
                self._kill()                               # hung / dead worker: replace it, never reuse its pipe
                self._spawn()
                self.restarts += 1
                raise RuntimeError(f"predict worker failed ({type(e).__name__}: {e}); restarted it") from e
        if not ok:
            raise RuntimeError(f"predict failed in the worker: {out}")
        return out

    def close(self, timeout: float = 2.0):
        try:
            _send_msg(self._proc.stdin, None)
            self._proc.stdin.close()
        except Exception:
            pass
        try:
            self._proc.wait(timeout)
        except Exception:
            self._proc.kill()
            self._proc.wait(timeout)
        try:
            self._proc.stdout.close()
        except Exception:
            pass


def _send_msg(f, obj):
    import pickle
    import struct
    b = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    f.write(struct.pack("<I", len(b)) + b)
    f.flush()


def _read_exact(f, n, t_end=None):
    import select
    buf = bytearray()
    while len(buf) < n:
        if t_end is not None:
            left = t_end - time.monotonic()
            if left <= 0 or not select.select([f], [], [], left)[0]:
                raise TimeoutError("predict worker did not answer in time")
        chunk = f.read(n - len(buf))
        if not chunk:
            raise EOFError("predict worker closed its pipe")
        buf += chunk
    return bytes(buf)


def _recv_msg(f, timeout=None):
    import pickle
    import struct
    t_end = None if timeout is None else time.monotonic() + timeout
    (n,) = struct.unpack("<I", _read_exact(f, 4, t_end))
    return pickle.loads(_read_exact(f, n, t_end))


def _worker_main(argv):
    """``python -m ui.live --worker '<json kwargs>' <nice>``: serve Predictor.predict over stdin/stdout."""
    import json
    import os
    import sys
    kw = json.loads(argv[0])
    try:
        os.nice(int(argv[1]) if len(argv) > 1 else 10)
    except Exception:
        pass
    fin, fout = sys.stdin.buffer.raw if hasattr(sys.stdin.buffer, "raw") else sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr                                 # nothing else may write to the message pipe
    pr = Predictor(**kw)
    try:
        pr.predict(None, [0.0, 0.0, pr.takeoff_height], seconds=0.3)        # JIT / numba cache warm-up
    except Exception as e:
        print(f"predict worker warm-up failed: {e!r}", file=sys.stderr, flush=True)
    while True:
        try:
            msg = _recv_msg(fin)
        except (EOFError, OSError):
            break
        if msg is None:
            break
        rid, args = msg
        try:
            _send_msg(fout, (rid, True, pr.predict(*args)))
        except Exception as e:                              # report, keep serving
            _send_msg(fout, (rid, False, f"{type(e).__name__}: {e}"))


def predict(policy_spec, start_log, target, seconds: float = 6.0, seed: int = 0, *, rate_hz: float = 100.0,
            firmware: str = "2026.08", takeoff_height: float = 0.4, drones_on_dongle: int = 2) -> dict:
    """One-shot ``Predictor(...).predict(...)``: path (<= 50 Hz, takeoff frame) + verdict
    {reached_10cm, reached_25cm, time_to_10cm, time_to_25cm, final_err (= final_err_true), final_err_true,
    final_err_est, time_to_10cm_est, holds_10cm_est, max_tilt_deg, crashed, status}."""
    return Predictor(policy_spec, rate_hz, firmware, takeoff_height, drones_on_dongle).predict(
        start_log, target, seconds, seed)


__all__ = ["LiveTarget", "LivePolicy", "check_target", "check_separation", "target_box", "TARGET_MARGIN",
           "MIN_SEPARATION", "PATH_SEPARATION", "Predictor", "PredictorProcess", "predict", "Z_RANGE", "MAX_STEP",
           "Hold", "PathMotion", "follow_traj", "brake_traj", "build_path", "check_path", "path_params_problems",
           "check_moving_separation", "policy_info", "load_policy", "MAX_TARGET_SPEED", "MAX_TARGET_ACCEL",
           "HARD_MAX_TARGET_SPEED", "HARD_Z_MAX",
           "MOVING_SEP_MARGIN", "FLIGHT_WARN_S", "STREAM_TAU", "STREAM_SILENCE_S", "PATH_KINDS", "PATH_SLANT", "PATH_AXES",
           "PATH_LEAD_IN_S", "PATH_LIMITS", "MAX_PATH_S", "PATH_ACCEL_K", "PATH_LEN_K", "TRACK_EXPERT_SPECS"]


if __name__ == "__main__":
    import sys as _sys
    if len(_sys.argv) >= 3 and _sys.argv[1] == "--worker":
        _worker_main(_sys.argv[2:])
