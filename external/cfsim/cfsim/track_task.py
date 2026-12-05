"""Follow-a-moving-marker task for MLP #2 (plan-track.md "How the marker moves in training", decisions D1/D2).

    task = TrackTask(n=4096, seed=0, replay_bank=bank)       # bank: train/track_bank.py (MLP #1 replays)
    log, target6 = task.reset()                               # target6 (N, 6) [x, y, z, vx, vy, vz] takeoff frame
    log, target6, done, info = task.step(action)              # action (N, 4) send_setpoint values
    task.track_episodes() / task.track_summary() / task.flyto_summary()

Same episode and spawn conventions as ``FlyToTask`` (it is a subclass): 12 s at 100 Hz, spawn 50 % floor / 50 % air,
random heading, ``auto_reset=False`` (synchronous batches). Each episode draws ONE path type, balanced 20 % each
within every reset batch (``types`` selects a subset, e.g. the moving ones only):

  1 ``line``     straight runs back and forth between two points (0.5-3.0 m apart, elevation <= 30 deg), the marker
                 stops at every reversal (dwell 0-0.5 s);
  2 ``circle8``  a circle (radius 0.3-1.0 m) or a figure-8 (Gerono lemniscate, half-width 0.4-1.0 m), random centre
                 and orientation, optional height wave (<= 0.3 m), several laps;
  3 ``wander``   smooth random wander (cubic spline through random waypoints 0.3-1.2 m apart, heading changes
                 <= 90 deg, height steps <= 0.4 m) with a slowly varying speed (30-100 % of the episode speed), like
                 a hand-dragged marker;
  4 ``replay``   the TRUE centre of mass of a cfsim drone flown by MLP #1 to random fixed markers (bank recorded by
                 train/track_bank.py; separate seeds for the train / validation / test banks), translated into the
                 allowed volume, played back slowed down by f = max(1, peak speed / episode speed) so the marker
                 never exceeds the episode speed (same shape, gentler motion), starting at a hover point (t = 0, 4 or
                 8 s of the recording: the spawn hover or a reached target, only where the drone then moves off
                 within 2 s); ``replay_full_speed=True`` plays the
                 whole recording at f = 1 (peaks ~1.8 m/s: the stretch test only, never in training);
  5 ``jump``     MLP #1's old jumping targets (FlyToTask's own sampling, marker velocity 0).

Types 1-3: speed V ~ U(0.1, 0.5) m/s per episode (``v_range``), along-path acceleration U(0.3, 1.5) m/s^2, lateral
acceleration <= U(0.5, 1.5) m/s^2 (the speed is planned along the path: forward/backward acceleration passes, a
curvature cap, and v = 0 at every stop), and with probability 0.5 one or two pauses (0.5-2 s) at random points.
Every episode of types 1-4 starts with the marker holding still at a hover point P0 (air spawn: the spawn position;
floor spawn: above the spawn point at z ~ U(0.5, 1.2) m; both moved inside the allowed volume) for U(0.5, 1.5) s
(air) / U(2.0, 3.0) s (floor), so a takeoff hands over to a still target as in FlyToTask. If the path does not start
at P0 (circle/figure-8, some replays) a straight lead-in at the same speed limits brings the marker from P0 to the
path start, where it stops before the path begins.

Allowed volume (types 1-4, plan-track.md build contract): x, y inside the room minus ``fence_margin`` 0.5 m (the
deploy geofence) minus ``target_margin`` 0.3 m (ui/live.py TARGET_MARGIN), z (takeoff frame = height) in
``z_range`` = [0.3, 2.0] m. Every sample of every path is inside it (checked). Type 5 keeps FlyToTask's own target
distribution (room minus 0.5 m) unchanged, so MLP #1's targets are reproduced exactly in kind.

Metrics (``track_episodes()``, one row per finished episode, every type): tracking error = 3-D distance between the
drone and the marker at the SAME control time (the marker sample of the step the drone has just reached), by the
drone's own state ESTIMATE (``err_est``; the pre-registered metric) and by the TRUE position (``err_true``; Flow-deck
drift dominates it), averaged over every control step at or after ``catchup_s`` = 2.0 s from the episode start
(10 s window). Crashed episodes are flagged (``crash``) and their (partial) errors kept but excluded from the means
in ``track_summary``. ``flyto_summary()``: FlyToTask's own per-segment metrics (``cfsim.task.summarize``) restricted
to the ``jump`` episodes. ``segments()``/``episodes()`` carry a ``path_type`` column.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from . import state as st
from .task import FlyToTask, summarize, truth_takeoff_frame

PATH_TYPES = {1: "line", 2: "circle8", 3: "wander", 4: "replay", 5: "jump"}
MOVING_TYPES = (1, 2, 3, 4)
TRACK_FIELDS = ("episode", "drone", "path_type", "spawn_air", "speed", "slow", "crash", "status", "n_win",
                "err_est", "err_true", "rms_est", "max_est", "err_est_moving", "n_moving", "t_end")
DS = 0.01                     # m, dense path spacing
MAX_TARGET_SPEED = 0.5        # m/s, plan-track.md D2


# ------------------------------------------------------------------------------------------------ path planning
@njit(cache=True)
def _speed_passes(vmax, seg, a_long):
    """Planned speed at the nodes of one piece: v <= vmax, 0 at both ends, |dv^2/ds| <= 2 a_long."""
    n = vmax.size
    v = vmax.copy()
    v[0] = 0.0
    v[n - 1] = 0.0
    for i in range(n - 1):
        lim = math.sqrt(v[i] * v[i] + 2.0 * a_long * seg[i])
        if v[i + 1] > lim:
            v[i + 1] = lim
    for i in range(n - 2, -1, -1):
        lim = math.sqrt(v[i + 1] * v[i + 1] + 2.0 * a_long * seg[i])
        if v[i] > lim:
            v[i] = lim
    return v


def plan_piece(P, V, a_long, a_lat, vscale=None):
    """Dense points P (M, 3) (consecutive distinct points) -> (t (M,), P, vel (M, 3)) with t[0] = 0, starting and
    ending at rest."""
    d = np.diff(P, axis=0)
    seg = np.linalg.norm(d, axis=1)
    keep = np.r_[True, seg > 1e-9]
    if not keep.all():
        P = P[keep]
        d = np.diff(P, axis=0)
        seg = np.linalg.norm(d, axis=1)
    if P.shape[0] < 2:
        return np.zeros(1), P[:1], np.zeros((1, 3))
    T = d / seg[:, None]
    Tn = np.empty_like(P)
    Tn[0], Tn[-1] = T[0], T[-1]
    if P.shape[0] > 2:
        tm = T[:-1] + T[1:]
        nm = np.linalg.norm(tm, axis=1)
        Tn[1:-1] = np.where(nm[:, None] > 1e-9, tm / np.maximum(nm, 1e-12)[:, None], T[1:])
    kappa = np.zeros(P.shape[0])
    if P.shape[0] > 2:
        kappa[1:-1] = np.linalg.norm(T[1:] - T[:-1], axis=1) / (0.5 * (seg[1:] + seg[:-1]))
    vmax = np.full(P.shape[0], float(V)) if vscale is None else float(V) * vscale
    vmax = np.minimum(vmax, np.sqrt(a_lat / np.maximum(kappa, 1e-9)))
    v = _speed_passes(vmax, seg, float(a_long))
    dt = 2.0 * seg / np.maximum(v[:-1] + v[1:], 1e-9)
    t = np.r_[0.0, np.cumsum(dt)]
    return t, P, Tn * v[:, None]


def _line_pts(a, b, ds=DS):
    n = max(2, int(math.ceil(np.linalg.norm(b - a) / ds)) + 1)
    return a + (b - a) * np.linspace(0.0, 1.0, n)[:, None]


class _Timeline:
    """Concatenates planned pieces, holds and dwells into (t, pos, vel) knots; sampled with linear interpolation."""

    def __init__(self, p0):
        self.t = [np.zeros(1)]
        self.p = [np.asarray(p0, float)[None]]
        self.v = [np.zeros((1, 3))]
        self.end = 0.0

    @property
    def last(self):
        return self.p[-1][-1]

    def hold(self, dur):
        if dur > 1e-9:
            self.end += dur
            self.t.append(np.array([self.end]))
            self.p.append(self.last[None].copy())
            self.v.append(np.zeros((1, 3)))

    def piece(self, t, P, vel):
        if t.size < 2:
            return
        self.t.append(self.end + t[1:])
        self.p.append(P[1:])
        self.v.append(vel[1:])
        self.end += float(t[-1])

    def sample(self, times):
        t = np.concatenate(self.t)
        p = np.concatenate(self.p)
        v = np.concatenate(self.v)
        out = np.empty((times.size, 6))
        for j in range(3):
            out[:, 3 + j] = np.interp(times, t, v[:, j])
        # position: velocity varies linearly in time between knots (constant acceleration, the planner's model), so
        # the fraction of each knot chord covered grows quadratically in time (consistent with the velocity samples)
        i = np.clip(np.searchsorted(t, times, side="right") - 1, 0, t.size - 1)
        i1 = np.minimum(i + 1, t.size - 1)
        h = t[i1] - t[i]
        tau = np.clip(times - t[i], 0.0, None)
        sa, sb = np.linalg.norm(v[i], axis=1), np.linalg.norm(v[i1], axis=1)
        den = h * 0.5 * (sa + sb)
        hs = np.maximum(h, 1e-12)
        w = np.where(den > 1e-12, (sa * tau + 0.5 * (sb - sa) * tau ** 2 / hs) / np.maximum(den, 1e-12), tau / hs)
        w = np.where(h > 0, np.clip(w, 0.0, 1.0), 0.0)
        out[:, 0:3] = p[i] + (p[i1] - p[i]) * w[:, None]
        return out


class PathGen:
    """Marker paths in the ROOM frame for x, y (room centre origin) and the takeoff frame for z (height)."""

    def __init__(self, rng, lo, hi, v_range=(0.1, MAX_TARGET_SPEED), horizon_s=12.0, hz=100,
                 a_long=(0.3, 1.5), a_lat=(0.5, 1.5), max_speed=MAX_TARGET_SPEED):
        self.rng = rng
        self.a_long, self.a_lat, self.max_speed = tuple(a_long), tuple(a_lat), float(max_speed)
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)
        self.v_range = tuple(v_range)
        self.T = float(horizon_s)
        self.hz = int(hz)
        self.times = np.arange(int(round(self.T * self.hz)) + 1) / self.hz

    # -------------------------------------------------------------------------------------------- helpers
    def inside(self, P, eps=1e-6):
        return bool(np.all(P >= self.lo - eps) and np.all(P <= self.hi + eps))

    def _rand_point(self):
        return self.rng.uniform(self.lo, self.hi)

    def _dyn(self):
        r = self.rng
        return float(r.uniform(*self.v_range)), float(r.uniform(*self.a_long)), float(r.uniform(*self.a_lat))

    def _split_pauses(self, P):
        """With probability 0.5, 1-2 pauses at random points: returns [(points, dwell_after), ...]."""
        r = self.rng
        if r.uniform() >= 0.5 or P.shape[0] < 60:
            return [(P, 0.0)]
        k = int(r.integers(1, 3))
        cuts = np.sort(r.choice(np.arange(20, P.shape[0] - 20), k, replace=False))
        out, a = [], 0
        for c in cuts:
            out.append((P[a:c + 1], float(r.uniform(0.5, 2.0))))
            a = c
        out.append((P[a:], 0.0))
        return out

    def _lead_in(self, tl, q, V, al, alat):
        if np.linalg.norm(q - tl.last) > 0.01:
            tl.piece(*plan_piece(_line_pts(tl.last, q), V, al, alat))

    # -------------------------------------------------------------------------------------------- types
    def line(self, p0, hold0):
        r = self.rng
        V, al, alat = self._dyn()
        a = p0.copy()
        for _ in range(200):
            L = r.uniform(0.5, 3.0)
            az = r.uniform(-np.pi, np.pi)
            el = r.uniform(-np.pi / 6, np.pi / 6)
            u = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
            b = a + L * u
            if self.inside(b):
                break
        else:
            b = np.clip(a + np.array([0.5, 0, 0]), self.lo, self.hi)
            if np.linalg.norm(b - a) < 0.2:
                b = np.clip(a - np.array([0.5, 0, 0]), self.lo, self.hi)
        tl = _Timeline(p0)
        tl.hold(hold0)
        ends = [b, a]
        i = 0
        while tl.end < self.T + 1.0:
            for P, dw in self._split_pauses(_line_pts(tl.last, ends[i % 2])):
                tl.piece(*plan_piece(P, V, al, alat))
                tl.hold(dw)
            tl.hold(r.uniform(0.0, 0.5))
            i += 1
        return tl, V, 1.0

    def circle8(self, p0, hold0):
        r = self.rng
        V, al, alat = self._dyn()
        for _ in range(500):
            eight = r.uniform() < 0.5
            size = r.uniform(0.4, 1.0) if eight else r.uniform(0.3, 1.0)
            h = r.uniform(0.0, 0.3) if r.uniform() < 0.5 else 0.0
            phi = r.uniform(-np.pi, np.pi)
            sgn = 1.0 if r.uniform() < 0.5 else -1.0
            c = self._rand_point()
            th = np.linspace(0.0, 2 * np.pi, 2000)
            if eight:
                xy = np.column_stack([size * np.sin(th), sgn * 0.5 * size * np.sin(2 * th)])
            else:
                xy = np.column_stack([size * np.cos(th) - size, sgn * size * np.sin(th)])     # starts at the centre
            cs, sn = np.cos(phi), np.sin(phi)
            xy = xy @ np.array([[cs, sn], [-sn, cs]])
            one = np.column_stack([c[0] + xy[:, 0], c[1] + xy[:, 1], c[2] + h * np.sin(th)])
            if self.inside(one):
                break
        else:
            one = np.tile(p0, (2, 1))
        lap = float(np.linalg.norm(np.diff(one, axis=0), axis=1).sum())
        laps = int(math.ceil(self.T * V / max(lap, 1e-3))) + 1
        m = max(4, int(math.ceil(lap / DS)))
        th = np.linspace(0.0, 2 * np.pi, m + 1)[:-1]
        thf = np.linspace(0.0, 2 * np.pi, one.shape[0])
        lap_pts = np.column_stack([np.interp(th, thf, one[:, j]) for j in range(3)])
        P = np.concatenate([np.tile(lap_pts, (laps, 1)), one[:1]])
        tl = _Timeline(p0)
        tl.hold(hold0)
        self._lead_in(tl, P[0], V, al, alat)
        for Q, dw in self._split_pauses(P):
            tl.piece(*plan_piece(Q, V, al, alat))
            tl.hold(dw)
        return tl, V, 1.0

    def wander(self, p0, hold0):
        from scipy.interpolate import CubicSpline
        r = self.rng
        V, al, alat = self._dyn()
        need = self.T * V + 2.0
        wp = [p0.copy()]
        head = r.uniform(-np.pi, np.pi)
        length = 0.0
        while length < need:
            for _ in range(100):
                hd = head + r.uniform(-np.pi / 2, np.pi / 2)
                st_ = r.uniform(0.3, 1.2)
                q = wp[-1] + np.array([st_ * np.cos(hd), st_ * np.sin(hd), r.uniform(-0.4, 0.4)])
                q[2] = np.clip(q[2], self.lo[2], self.hi[2])
                if self.inside(q):
                    break
                head = r.uniform(-np.pi, np.pi)
            else:
                q = np.clip(q, self.lo, self.hi)
            head = hd
            length += float(np.linalg.norm(q - wp[-1]))
            wp.append(q)
        W = np.array(wp)
        u = np.r_[0.0, np.cumsum(np.maximum(np.linalg.norm(np.diff(W, axis=0), axis=1), 1e-6))]
        cs = CubicSpline(u, W, bc_type="clamped")
        uu = np.linspace(0.0, u[-1], max(10, int(math.ceil(u[-1] / DS * 1.5))))
        P = np.clip(cs(uu), self.lo, self.hi)
        sarc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        f1, f2 = r.uniform(0.3, 1.5, 2)
        ph1, ph2 = r.uniform(0, 2 * np.pi, 2)
        vs = 0.65 + 0.35 * (0.5 * np.sin(f1 * sarc + ph1) + 0.5 * np.sin(f2 * sarc + ph2))
        tl = _Timeline(p0)
        tl.hold(hold0)
        a = 0
        for Q, dw in self._split_pauses(P):
            k = Q.shape[0]
            tl.piece(*plan_piece(Q, V, al, alat, vscale=vs[a:a + k]))
            tl.hold(dw)
            a += k - 1
        return tl, V, 1.0

    def replay(self, p0, hold0, pos, vel, full_speed=False):
        """pos/vel (K, 3) recorded at self.hz (room x/y, takeoff z)."""
        r = self.rng
        V, al, alat = self._dyn()
        peak = float(np.linalg.norm(vel, axis=1).max())
        f = 1.0 if full_speed else max(1.0, peak / V)
        if not full_speed:          # start at a hover point: t = 0 or a target switch (4 s, 8 s) of the recording
            sp = np.linalg.norm(vel, axis=1)
            cand = [o * self.hz for o in (0, 4, 8) if sp[o * self.hz:(o + 2) * self.hz].max(initial=0.0) > 0.2]
            off = int(cand[int(r.integers(len(cand)))]) if cand else 0
            pos, vel = pos[off:], vel[off:]
        mn, mx = pos.min(0), pos.max(0)
        lo_s, hi_s = self.lo - mn, self.hi - mx
        shift = p0 - pos[0]
        ok = lo_s <= hi_s
        shift = np.where(ok, np.clip(shift, np.minimum(lo_s, hi_s), np.maximum(lo_s, hi_s)), shift)
        P = np.clip(pos + shift, self.lo, self.hi)
        tl = _Timeline(p0)
        tl.hold(hold0)
        Vl = self.max_speed if full_speed else V
        self._lead_in(tl, P[0], Vl, al, alat)
        tr = np.arange(pos.shape[0]) / self.hz * f
        tl.piece(tr, P, vel / f)
        return tl, V, f


def clip_volume(room_arr, fence_margin=0.5, target_margin=0.3, z_range=(0.3, 2.0)):
    m = fence_margin + target_margin
    lo = np.array([room_arr[0] + m, room_arr[2] + m, z_range[0]])
    hi = np.array([room_arr[1] - m, room_arr[3] - m, z_range[1]])
    return lo, hi


# ------------------------------------------------------------------------------------------------ task
class TrackTask(FlyToTask):
    def __init__(self, n: int, seed: int = 0, types=(1, 2, 3, 4, 5), replay_bank: dict | None = None,
                 replay_full_speed: bool = False, v_range=(0.1, MAX_TARGET_SPEED), catchup_s: float = 2.0,
                 fence_margin: float = 0.5, target_margin: float = 0.3, track_z_range=(0.3, 2.0),
                 max_speed: float = MAX_TARGET_SPEED, a_long=(0.3, 1.5), a_lat=(0.5, 1.5), **kw):
        # max_speed / a_long / a_lat: the marker envelope (MLP #2: 0.5 m/s, 0.3-1.5 / 0.5-1.5 m/s^2; MLP 2.5: 1.0 m/s)
        if kw.pop("auto_reset", False):
            raise ValueError("TrackTask runs synchronous batches (auto_reset=False)")
        self.types = tuple(int(t) for t in types)
        if not self.types or any(t not in PATH_TYPES for t in self.types):
            raise ValueError(f"types must be a subset of {sorted(PATH_TYPES)}")
        if 4 in self.types and replay_bank is None:
            raise ValueError("path type 4 (replay) needs replay_bank (train/track_bank.py)")
        self.bank = replay_bank
        self.replay_full_speed = bool(replay_full_speed)
        self.v_range = tuple(v_range)
        self.max_speed, self.a_long, self.a_lat = float(max_speed), tuple(a_long), tuple(a_lat)
        if self.v_range[1] > self.max_speed + 1e-9:
            raise ValueError(f"v_range above max_speed {self.max_speed:g} m/s")
        super().__init__(n, seed=seed, auto_reset=False, **kw)
        self.prng = np.random.default_rng([seed, 0x7EAC])
        self.lo, self.hi = clip_volume(self.env.room_arr, fence_margin, target_margin, track_z_range)
        self.K = self.ep_steps
        self.catchup_steps = int(round(catchup_s * self.hz))
        self.paths = np.zeros((n, self.K + 1, 6), np.float32)
        self.ptype = np.full(n, 5, np.int64)
        self.pspeed = np.zeros(n)
        self.pslow = np.ones(n)
        self._ep_types = []
        self._trk = []
        self._tacc_reset(np.ones(n, bool))

    # -------------------------------------------------------------------------------------------- paths
    def _sample_targets(self, m):
        super()._sample_targets(m)            # FlyToTask's targets (used by type 5; same RNG stream as FlyToTask)
        idx = np.flatnonzero(m)
        k = idx.size
        if k == 0:
            return
        env = self.env
        rng = self.prng
        reps = int(math.ceil(k / len(self.types)))
        ty = rng.permutation(np.tile(np.array(self.types), reps)[:k])
        S_tr = env.truth()
        p0 = env.S[idx, st.P0:st.P0 + 3]
        psi0 = env.S[idx, st.PSI0]
        start_tf = truth_takeoff_frame({"pos": S_tr["pos"][idx], "takeoff_pos": p0, "takeoff_yaw": psi0})
        air = env.spawned_air[idx]
        gen = PathGen(rng, self.lo, self.hi, self.v_range, self.K / self.hz, self.hz, self.a_long, self.a_lat,
                      self.max_speed)
        times = gen.times
        for j, i in enumerate(idx):
            t = int(ty[j])
            self.ptype[i] = t
            if t == 5:
                b = np.minimum(np.arange(self.K + 1) // self.block_steps, self.n_blocks - 1)
                self.paths[i, :, :3] = self.targets[i, b]
                self.paths[i, :, 3:] = 0.0
                self.pspeed[i], self.pslow[i] = 0.0, 1.0
                continue
            if air[j]:
                q = np.array([S_tr["pos"][i, 0], S_tr["pos"][i, 1], start_tf[j, 2]])
                hold0 = rng.uniform(0.5, 1.5)
            else:
                q = np.array([S_tr["pos"][i, 0], S_tr["pos"][i, 1], rng.uniform(0.5, 1.2)])
                hold0 = rng.uniform(2.0, 3.0)
            q = np.clip(q, self.lo, self.hi)
            if t == 1:
                tl, V, f = gen.line(q, hold0)
            elif t == 2:
                tl, V, f = gen.circle8(q, hold0)
            elif t == 3:
                tl, V, f = gen.wander(q, hold0)
            else:
                r = int(rng.integers(self.bank["pos"].shape[0]))
                tl, V, f = gen.replay(q, hold0, self.bank["pos"][r].astype(float), self.bank["vel"][r].astype(float),
                                      self.replay_full_speed)
            room = tl.sample(times)
            # room frame x/y -> takeoff frame (Rz(-psi0) (xy - p0_xy)), z is already the takeoff-frame height
            c, s = np.cos(psi0[j]), np.sin(psi0[j])
            dx, dy = room[:, 0] - p0[j, 0], room[:, 1] - p0[j, 1]
            out = np.empty_like(room)
            out[:, 0], out[:, 1], out[:, 2] = c * dx + s * dy, -s * dx + c * dy, room[:, 2]
            out[:, 3], out[:, 4] = c * room[:, 3] + s * room[:, 4], -s * room[:, 3] + c * room[:, 4]
            out[:, 5] = room[:, 5]
            self.paths[i] = out
            self.pspeed[i], self.pslow[i] = V, f
        self._room_check(idx)

    def _room_check(self, idx):
        """Every moving-type marker sample inside the allowed volume (converted back to the room frame)."""
        mv = idx[self.ptype[idx] != 5]
        if mv.size == 0:
            return
        p0 = self.env.S[mv, st.P0:st.P0 + 3]
        psi0 = self.env.S[mv, st.PSI0]
        c, s = np.cos(psi0)[:, None], np.sin(psi0)[:, None]
        P = self.paths[mv].astype(float)
        x = p0[:, 0:1] + c * P[..., 0] - s * P[..., 1]
        y = p0[:, 1:2] + s * P[..., 0] + c * P[..., 1]
        pts = np.stack([x, y, P[..., 2]], -1)
        tol = 1e-4
        if np.any(pts < self.lo - tol) or np.any(pts > self.hi + tol):
            raise RuntimeError("marker path left the allowed volume")

    # -------------------------------------------------------------------------------------------- API
    @property
    def target(self) -> np.ndarray:
        k = np.minimum(self.step_i, self.K)
        return self.paths[np.arange(self.n), k, :3].astype(np.float64)

    @property
    def target6(self) -> np.ndarray:
        k = np.minimum(self.step_i, self.K)
        return self.paths[np.arange(self.n), k].astype(np.float64)

    def _begin(self, m):
        super()._begin(m)
        self._ep_types.append((self.ep_id[m].copy(), self.ptype[m].copy()))
        self._tacc_reset(m)

    def _tacc_reset(self, m):
        if not hasattr(self, "_t_sum"):
            n = self.n
            self._t_sum, self._t_sumt, self._t_sq, self._t_max = (np.zeros(n) for _ in range(4))
            self._t_n = np.zeros(n, np.int64)
            self._t_mv, self._t_nmv = np.zeros(n), np.zeros(n, np.int64)
        for a in (self._t_sum, self._t_sumt, self._t_sq, self._t_max, self._t_n, self._t_mv, self._t_nmv):
            a[m] = 0

    def reset(self):
        log, _ = super().reset()
        return log, self.target6

    def step(self, action):
        log, _, fin, out = super().step(action)
        ar = np.arange(self.n)
        mk = self.paths[ar, np.minimum(self.step_i, self.K)].astype(np.float64)    # marker at the drone's time
        est = out["env_info"]["truth"]["est_pos"]
        e_est = np.linalg.norm(est - mk[:, :3], axis=1)
        e_tr = np.linalg.norm(out["truth_pos"] - mk[:, :3], axis=1)
        win = out["active"] & ~out["crash"] & (self.step_i >= self.catchup_steps)
        self._t_sum[win] += e_est[win]
        self._t_sumt[win] += e_tr[win]
        self._t_sq[win] += e_est[win] ** 2
        self._t_max[win] = np.maximum(self._t_max[win], e_est[win])
        self._t_n[win] += 1
        mov = win & (np.linalg.norm(mk[:, 3:], axis=1) > 0.05)
        self._t_mv[mov] += e_est[mov]
        self._t_nmv[mov] += 1
        out["err_track_est"] = e_est
        out["err_track_true"] = e_tr
        if fin.any():
            idx = np.flatnonzero(fin)
            nn = np.maximum(self._t_n[idx], 1)
            nanif = lambda v: np.where(self._t_n[idx] > 0, v, np.nan)  # noqa: E731
            self._trk.append({
                "episode": self.ep_id[idx].copy(), "drone": idx, "path_type": self.ptype[idx].copy(),
                "spawn_air": self.env.spawned_air[idx].copy(), "speed": self.pspeed[idx].copy(),
                "slow": self.pslow[idx].copy(), "crash": out["crash"][idx].copy(),
                "status": out["status"][idx].copy(), "n_win": self._t_n[idx].copy(),
                "err_est": nanif(self._t_sum[idx] / nn), "err_true": nanif(self._t_sumt[idx] / nn),
                "rms_est": nanif(np.sqrt(self._t_sq[idx] / nn)), "max_est": nanif(self._t_max[idx]),
                "err_est_moving": np.where(self._t_nmv[idx] > 0, self._t_mv[idx] / np.maximum(self._t_nmv[idx], 1),
                                           np.nan),
                "n_moving": self._t_nmv[idx].copy(), "t_end": self.step_i[idx] / self.hz})
        return log, self.target6, fin, out

    # -------------------------------------------------------------------------------------------- results
    def _type_of(self, episode):
        ids = np.concatenate([e for e, _ in self._ep_types]) if self._ep_types else np.zeros(0, np.int64)
        tys = np.concatenate([t for _, t in self._ep_types]) if self._ep_types else np.zeros(0, np.int64)
        lut = dict(zip(ids.tolist(), tys.tolist()))
        return np.array([lut[int(e)] for e in episode], np.int64)

    def segments(self) -> dict:
        s = super().segments()
        s["path_type"] = self._type_of(s["episode"])
        return s

    def episodes(self) -> dict:
        e = super().episodes()
        e["path_type"] = self._type_of(e["episode"])
        return e

    def track_episodes(self) -> dict:
        return self._cat(self._trk, TRACK_FIELDS)

    def clear_results(self):
        super().clear_results()
        self._trk = []

    def track_summary(self) -> dict:
        return summarize_track(self.track_episodes())

    def flyto_summary(self) -> dict:
        return flyto_summary(self.segments(), self.episodes())


def _filt(d, m):
    return {k: v[m] for k, v in d.items()}


def flyto_summary(seg: dict, ep: dict) -> dict:
    """FlyToTask headline metrics over the ``jump`` (type 5) episodes only."""
    return summarize(_filt(seg, seg["path_type"] == 5), _filt(ep, ep["path_type"] == 5))


def summarize_track(tr: dict, types=MOVING_TYPES) -> dict:
    """Tracking metrics (plan-track.md D3): over episodes of ``types`` (default: the moving ones, 1-4) and per type.
    Means exclude crashed episodes (counted in ``crash_rate``)."""
    def f_mean(x):
        x = x[np.isfinite(x)]
        return float(x.mean()) if x.size else float("nan")

    def block(m):
        ok = m & ~tr["crash"].astype(bool) & (tr["n_win"] > 0)
        f = lambda k: f_mean(tr[k][ok])  # noqa: E731
        return {"n_episodes": int(m.sum()), "crash_rate": float(tr["crash"][m].mean()) if m.any() else float("nan"),
                "err_est_mean_m": f("err_est"), "err_true_mean_m": f("err_true"), "rms_est_mean_m": f("rms_est"),
                "err_est_moving_mean_m": f("err_est_moving"),
                "err_est_median_m": float(np.nanmedian(tr["err_est"][ok])) if ok.any() else float("nan"),
                "err_est_p95_m": float(np.nanpercentile(tr["err_est"][ok], 95)) if ok.any() else float("nan"),
                "max_est_p95_m": float(np.nanpercentile(tr["max_est"][ok], 95)) if ok.any() else float("nan")}
    pt = tr["path_type"]
    out = block(np.isin(pt, types))
    out["types"] = [int(t) for t in types]
    out["per_type"] = {PATH_TYPES[t]: block(pt == t) for t in PATH_TYPES if (pt == t).any()}
    air = tr["spawn_air"].astype(bool)
    out["per_spawn"] = {"air": block(np.isin(pt, types) & air), "floor": block(np.isin(pt, types) & ~air)}
    return out


__all__ = ["TrackTask", "PathGen", "plan_piece", "clip_volume", "summarize_track", "flyto_summary", "PATH_TYPES",
           "MOVING_TYPES", "TRACK_FIELDS", "MAX_TARGET_SPEED"]
