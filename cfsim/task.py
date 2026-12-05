"""Fly-to-marker task on top of ``CFEnv`` (plan-mlp.md "Task episodes" / "Success").

    task = FlyToTask(n=4096, seed=0)
    log, target = task.reset()                      # log (N, 13) cflib telemetry, target (N, 3) takeoff frame [m]
    log, target, done, info = task.step(action)     # action (N, 4) send_setpoint values
    task.segments() / task.episodes() / task.summary()

Episode (per drone): ``episode_s`` = 12 s = 3 blocks of ``block_s`` = 4 s at 100 Hz. Spawn 50 % on the floor (takeoff)
/ 50 % in the air (``CFEnv(spawn="mixed")``), random heading. K ~ U{1, 2, 3} distinct targets: the target can only
change at a block boundary (t = 4 s, 8 s); K = 2 picks one of the two boundaries at random, K = 3 uses both. A
**target segment** is a maximal interval with a constant target (4, 8 or 12 s long). Targets: x, y uniform inside the
room minus ``margin`` = 0.5 m, z (takeoff frame = height of the ToF reference above the floor) uniform in [0.3, 2.0]
m; every target, the first one included (measured from the spawn point), is at most ``max_step`` = 2.5 m from the
previous one (rejection sampling). Targets are handed to the policy in the takeoff frame (the frame of
stateEstimate.x/y/z); the yaw target is 0 in that frame (= spawn heading).

Success of a segment: the 3-D distance between the TRUE position (``info["truth"]``, expressed in the takeoff frame)
and the target is <= ``radius`` = 0.10 m at every control step of the last ``hold_s`` = 1.0 s of the segment, and
no crash / supervisor lock happened up to the end of the segment. A crash or lock ends the episode: the current
segment and all later segments of that episode count as failed (``crash`` = True), so crashes never shrink the
denominator.

Per-segment metrics (``segments()``): success, crash, time_to_target (first step with distance <= radius, s from the
segment start; NaN if never), rms_hold (RMS true distance over the last ``rms_s`` = 1.5 s), max_tilt_deg (true
tilt), sat_hi / sat_lo (share of steps with commanded thrust >= ``sat_hi_u16`` = 60000, the 2026.08 RPYT cap /
<= ``sat_lo_u16`` = 20000, the firmware position controller's thrustMin), final_err, dist (target distance from the
true position at the segment start), spawn_air, n_targets, seg_index, length_s.
DIAGNOSTICS ONLY (not the success criterion): success_est = the same hold test on the drone's own state estimate
(|est - target|, i.e. what the controller can see); est_ok = |est - truth| <= radius over the whole hold window
(a controller that tracked its estimate perfectly would succeed exactly on these segments: the estimator floor);
est_err_hold = RMS |est - truth| over the last rms_s; success_r2 = the success test with the looser diagnostic
radius ``radius2`` = 0.25 m; target_z = the segment's target height (takeoff frame). Per-episode (``episodes()``):
crash, status code, success share.

``auto_reset=True``: a drone whose episode ended (12 s or crash) is reset at the end of ``step`` and
``info["reset"]`` flags it (the policy must call ``reset(mask)``). ``auto_reset=False``: finished drones stay
frozen (their actions are ignored) until ``reset()``; ``task.all_done`` tells when every drone finished.
"""
from __future__ import annotations

import numpy as np

from . import state as st
from .env import CFEnv

SEG_FIELDS = ("episode", "drone", "seg_index", "n_targets", "spawn_air", "length_s", "dist", "success", "crash",
              "time_to_target", "rms_hold", "max_tilt_deg", "sat_hi", "sat_lo", "final_err",
              "success_est", "est_ok", "est_err_hold", "success_r2", "target_z")
EP_FIELDS = ("episode", "drone", "spawn_air", "n_targets", "crash", "status", "n_seg", "n_success", "t_end")


def truth_takeoff_frame(truth: dict) -> np.ndarray:
    """True CoM position in the takeoff frame (frame of stateEstimate.x/y/z): Rz(-psi0) (pos - p0)."""
    d = truth["pos"] - truth["takeoff_pos"]
    psi = truth["takeoff_yaw"]
    c, s = np.cos(psi), np.sin(psi)
    return np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]])


class FlyToTask:
    def __init__(self, n: int, seed: int = 0, episode_s: float = 12.0, block_s: float = 4.0, max_targets: int = 3,
                 air_frac: float = 0.5, margin: float = 0.5, z_range=(0.3, 2.0), max_step: float = 2.5,
                 radius: float = 0.10, radius2: float = 0.25, hold_s: float = 1.0, rms_s: float = 1.5, sat_hi_u16: float = 60000.0,
                 sat_lo_u16: float = 20000.0, auto_reset: bool = True, **env_kwargs):
        kw = dict(drones_per_world=1, drones_on_dongle=2, firmware="2026.08", randomize=True, extras="default",
                  cmd_hz=100)
        kw.update(env_kwargs)
        kw.update(spawn="mixed", spawn_air_frac=air_frac, auto_reset=False, max_time_s=episode_s + 10.0)
        self.env = CFEnv(n, seed=seed, **kw)
        if self.env.k != 1:
            raise ValueError("FlyToTask is single-drone (drones_per_world=1)")
        self.n = n
        self.hz = self.env.cmd_hz
        self.block_steps = int(round(block_s * self.hz))
        self.n_blocks = int(round(episode_s / block_s))
        if abs(self.n_blocks * block_s - episode_s) > 1e-9:
            raise ValueError("episode_s must be a multiple of block_s")
        self.ep_steps = self.n_blocks * self.block_steps
        self.max_targets = min(max_targets, self.n_blocks)
        self.margin, self.z_range, self.max_step = margin, tuple(z_range), max_step
        self.radius = radius
        self.radius2 = radius2
        self.hold_steps = int(round(hold_s * self.hz))
        self.rms_steps = int(round(rms_s * self.hz))
        self.sat_hi_u16, self.sat_lo_u16 = sat_hi_u16, sat_lo_u16
        self.auto_reset = auto_reset
        self.rng = np.random.default_rng([seed, 0xF1F0])
        nb = self.n_blocks
        self.targets = np.zeros((n, nb, 3))          # per block, takeoff frame
        self.seg_of_block = np.zeros((n, nb), np.int64)
        self.n_targets = np.ones(n, np.int64)
        self.step_i = np.zeros(n, np.int64)          # control steps since episode start
        self.done = np.zeros(n, bool)                # episode finished (auto_reset=False: frozen)
        self.ep_id = np.zeros(n, np.int64)
        self._next_ep = 0
        self._seg = []
        self._ep = []
        self._acc_reset(np.ones(n, bool))
        self.log = None

    # ------------------------------------------------------------------------------------------------ targets
    def _sample_targets(self, m: np.ndarray):
        idx = np.flatnonzero(m)
        k = idx.size
        if k == 0:
            return
        rng, env = self.rng, self.env
        ra = env.room_arr
        S_tr = env.truth()
        p0 = env.S[idx, st.P0:st.P0 + 3]
        psi0 = env.S[idx, st.PSI0]
        c, s = np.cos(psi0), np.sin(psi0)
        start = truth_takeoff_frame({"pos": S_tr["pos"][idx], "takeoff_pos": p0, "takeoff_yaw": psi0})
        nt = rng.integers(1, self.max_targets + 1, k)
        prev = start
        pts = np.zeros((k, self.max_targets, 3))
        for j in range(self.max_targets):
            out = np.zeros((k, 3))
            todo = np.ones(k, bool)
            for _ in range(1000):
                q = int(todo.sum())
                if q == 0:
                    break
                wx = rng.uniform(ra[0] + self.margin, ra[1] - self.margin, q)
                wy = rng.uniform(ra[2] + self.margin, ra[3] - self.margin, q)
                z = rng.uniform(self.z_range[0], self.z_range[1], q)
                dx, dy = wx - p0[todo, 0], wy - p0[todo, 1]
                cand = np.column_stack([c[todo] * dx + s[todo] * dy, -s[todo] * dx + c[todo] * dy, z])
                ok = np.linalg.norm(cand - prev[todo], axis=1) <= self.max_step
                ii = np.flatnonzero(todo)[ok]
                out[ii] = cand[ok]
                todo[ii] = False
            if todo.any():
                raise RuntimeError("target sampling failed")
            pts[:, j] = out
            prev = out
        # block -> target index: K = 1 [0,0,0]; K = 2 switch at a random boundary; K = 3 [0,1,2] (n_blocks = 3)
        nb = self.n_blocks
        sob = np.zeros((k, nb), np.int64)
        for r in range(k):
            K = nt[r]
            if K > 1:
                bounds = np.sort(rng.choice(np.arange(1, nb), K - 1, replace=False))
                for b in bounds:
                    sob[r, b:] += 1
        self.seg_of_block[idx] = sob
        self.targets[idx] = np.take_along_axis(pts, sob[:, :, None], axis=1)
        self.n_targets[idx] = nt
        self._start_pos[idx] = start

    # ------------------------------------------------------------------------------------------------ accumulators
    def _acc_reset(self, m):
        if not hasattr(self, "_run"):
            n = self.n
            self._run = np.zeros(n, np.int64)          # consecutive in-radius steps
            self._ttt = np.full(n, -1, np.int64)       # first in-radius step (relative to segment start)
            self._sq = np.zeros(n)                     # sum of err^2 over the rms window
            self._sqn = np.zeros(n, np.int64)
            self._tilt = np.zeros(n)
            self._shi = np.zeros(n, np.int64)
            self._slo = np.zeros(n, np.int64)
            self._len = np.zeros(n, np.int64)          # steps in the current segment
            self._seg_start = np.zeros(n, np.int64)
            self._seg_idx = np.zeros(n, np.int64)
            self._seg_dist = np.zeros(n)
            self._nsucc = np.zeros(n, np.int64)
            self._start_pos = np.zeros((n, 3))
            self._last_err = np.zeros(n)
            self._run_e = np.zeros(n, np.int64)        # consecutive steps with |est - target| <= radius
            self._run_d = np.zeros(n, np.int64)        # consecutive steps with |est - truth| <= radius
            self._esq = np.zeros(n)
            self._run2 = np.zeros(n, np.int64)         # consecutive steps with |truth - target| <= radius2
        for a in (self._run2, self._run, self._sq, self._sqn, self._tilt, self._shi, self._slo, self._len, self._run_e,
                  self._run_d, self._esq):
            a[m] = 0
        self._ttt[m] = -1

    def _segment_len(self, rows, seg):
        """Length (steps) of segment ``seg`` of each drone in ``rows``."""
        return (self.seg_of_block[rows] == seg[:, None]).sum(1) * self.block_steps

    def _close_segments(self, m, crash):
        """Record the current segment of drones in ``m``."""
        idx = np.flatnonzero(m)
        if idx.size == 0:
            return
        L = self._segment_len(idx, self._seg_idx[idx])
        succ = (self._run[idx] >= self.hold_steps) & ~crash[idx] & (self._len[idx] >= L)
        ln = np.maximum(self._len[idx], 1)
        rec = {
            "episode": self.ep_id[idx], "drone": idx, "seg_index": self._seg_idx[idx],
            "n_targets": self.n_targets[idx], "spawn_air": self.env.spawned_air[idx], "length_s": L / self.hz,
            "dist": self._seg_dist[idx], "success": succ, "crash": crash[idx].copy(),
            "time_to_target": np.where(self._ttt[idx] >= 0, (self._ttt[idx] + 1) / self.hz, np.nan),
            "rms_hold": np.where(self._sqn[idx] > 0, np.sqrt(self._sq[idx] / np.maximum(self._sqn[idx], 1)), np.nan),
            "max_tilt_deg": self._tilt[idx].copy(), "sat_hi": self._shi[idx] / ln, "sat_lo": self._slo[idx] / ln,
            "final_err": self._last_err[idx].copy(),
            "success_est": (self._run_e[idx] >= self.hold_steps) & ~crash[idx] & (self._len[idx] >= L),
            "est_ok": (self._run_d[idx] >= self.hold_steps) & (self._len[idx] >= L),
            "est_err_hold": np.where(self._sqn[idx] > 0, np.sqrt(self._esq[idx] / np.maximum(self._sqn[idx], 1)),
                                     np.nan),
            "success_r2": (self._run2[idx] >= self.hold_steps) & ~crash[idx] & (self._len[idx] >= L),
            "target_z": self.targets[idx, np.argmax(self.seg_of_block[idx] == self._seg_idx[idx, None], axis=1), 2],
        }
        self._nsucc[idx] += succ
        self._seg.append(rec)

    def _close_crashed_rest(self, idx):
        """Segments after the crashed one: failed, crash = True, metrics NaN."""
        for r in idx:
            last = self.seg_of_block[r, -1]
            for sgi in range(self._seg_idx[r] + 1, last + 1):
                L = self._segment_len(np.array([r]), np.array([sgi]))[0]
                self._seg.append({
                    "episode": np.array([self.ep_id[r]]), "drone": np.array([r]), "seg_index": np.array([sgi]),
                    "n_targets": np.array([self.n_targets[r]]), "spawn_air": np.array([self.env.spawned_air[r]]),
                    "length_s": np.array([L / self.hz]), "dist": np.array([np.nan]), "success": np.array([False]),
                    "crash": np.array([True]), "time_to_target": np.array([np.nan]), "rms_hold": np.array([np.nan]),
                    "max_tilt_deg": np.array([np.nan]), "sat_hi": np.array([np.nan]), "sat_lo": np.array([np.nan]),
                    "final_err": np.array([np.nan]), "success_est": np.array([False]),
                    "est_ok": np.array([False]), "est_err_hold": np.array([np.nan]),
                    "success_r2": np.array([False]),
                    "target_z": np.array([self.targets[r, np.argmax(self.seg_of_block[r] == sgi), 2]])})

    # ------------------------------------------------------------------------------------------------ API
    def _begin(self, m):
        self._acc_reset(m)
        self._sample_targets(m)
        self.step_i[m] = 0
        self.done[m] = False
        k = int(m.sum())
        self.ep_id[m] = np.arange(self._next_ep, self._next_ep + k)
        self._next_ep += k
        self._seg_idx[m] = 0
        self._seg_start[m] = 0
        self._nsucc[m] = 0
        self._seg_dist[m] = np.linalg.norm(self.targets[m, 0] - self._start_pos[m], axis=1)

    def reset(self):
        """Reset every drone (new episodes). Returns (log (N, 13), target (N, 3))."""
        self.log = self.env.reset().copy()
        self._begin(np.ones(self.n, bool))
        return self.log, self.target

    @property
    def target(self) -> np.ndarray:
        b = np.minimum(self.step_i // self.block_steps, self.n_blocks - 1)
        return self.targets[np.arange(self.n), b].copy()

    @property
    def all_done(self) -> bool:
        return bool(self.done.all())

    def step(self, action):
        env = self.env
        active = ~self.done
        a = np.asarray(action, float)
        tgt = self.target
        log, _, term, trunc, info = env.step(a)
        p = truth_takeoff_frame(info["truth"])
        err = np.linalg.norm(p - tgt, axis=1)
        est = info["truth"]["est_pos"]
        err_e = np.linalg.norm(est - tgt, axis=1)
        drift = np.linalg.norm(est - p, axis=1)
        rpy = info["truth"]["rpy"]
        tilt = np.degrees(np.arccos(np.clip(np.cos(rpy[:, 0]) * np.cos(rpy[:, 1]), -1, 1)))
        crash = term & active
        upd = active & ~crash
        self.step_i[active] += 1
        self._len[upd] += 1
        inr = err <= self.radius
        self._run[upd] = np.where(inr[upd], self._run[upd] + 1, 0)
        self._run2[upd] = np.where(err[upd] <= self.radius2, self._run2[upd] + 1, 0)
        self._run_e[upd] = np.where(err_e[upd] <= self.radius, self._run_e[upd] + 1, 0)
        self._run_d[upd] = np.where(drift[upd] <= self.radius, self._run_d[upd] + 1, 0)
        first = upd & inr & (self._ttt < 0)
        self._ttt[first] = self._len[first] - 1
        L = self._segment_len(np.arange(self.n), self._seg_idx)
        win = upd & (self._len > L - self.rms_steps)
        self._sq[win] += err[win] ** 2
        self._sqn[win] += 1
        self._esq[win] += drift[win] ** 2
        self._tilt[upd] = np.maximum(self._tilt[upd], tilt[upd])
        thr = np.nan_to_num(a[:, 3], nan=0.0)
        self._shi[upd] += thr[upd] >= self.sat_hi_u16
        self._slo[upd] += thr[upd] <= self.sat_lo_u16
        self._last_err[upd] = err[upd]
        # crashes: close current + remaining segments
        if crash.any():
            self._close_segments(crash, crash)
            self._close_crashed_rest(np.flatnonzero(crash))
        # segment boundaries (block boundary where the target index changes) and episode end
        ep_end = upd & (self.step_i >= self.ep_steps)
        b_next = np.minimum(self.step_i // self.block_steps, self.n_blocks - 1)
        seg_next = self.seg_of_block[np.arange(self.n), b_next]
        seg_end = upd & ((seg_next != self._seg_idx) | ep_end)
        if seg_end.any():
            self._close_segments(seg_end, np.zeros(self.n, bool))
            nxt = seg_end & ~ep_end
            self._acc_reset(nxt)
            self._seg_idx[nxt] = seg_next[nxt]
            self._seg_start[nxt] = self.step_i[nxt]
            self._seg_dist[nxt] = np.linalg.norm(self.targets[nxt, b_next[nxt]] - p[nxt], axis=1)
        fin = crash | ep_end
        if fin.any():
            idx = np.flatnonzero(fin)
            nseg = self.seg_of_block[idx, -1] + 1
            self._ep.append({"episode": self.ep_id[idx], "drone": idx, "spawn_air": env.spawned_air[idx].copy(),
                             "n_targets": self.n_targets[idx], "crash": crash[idx].copy(),
                             "status": info["status"][idx].copy(), "n_seg": nseg,
                             "n_success": self._nsucc[idx].copy(), "t_end": self.step_i[idx] / self.hz})
            self.done |= fin
        out = {"err": err, "err_est": err_e, "truth_pos": p, "crash": crash, "episode_end": fin, "reset": np.zeros(self.n, bool),
               "active": active, "env_info": info, "status": info["status"]}
        if self.auto_reset and fin.any():
            env.reset(fin)
            self._begin(fin)
            out["reset"] = fin
            log = env.obs
        self.log = log.copy()
        return self.log, self.target, fin, out

    # ------------------------------------------------------------------------------------------------ results
    @staticmethod
    def _cat(recs, fields):
        if not recs:
            return {f: np.zeros(0) for f in fields}
        return {f: np.concatenate([np.asarray(r[f]) for r in recs]) for f in fields}

    def segments(self) -> dict:
        return self._cat(self._seg, SEG_FIELDS)

    def episodes(self) -> dict:
        return self._cat(self._ep, EP_FIELDS)

    def clear_results(self):
        self._seg, self._ep = [], []

    def summary(self) -> dict:
        return summarize(self.segments(), self.episodes())


def summarize(seg: dict, ep: dict) -> dict:
    """Headline metrics of completed segments / episodes (plan-mlp.md "Success")."""
    ok = seg["success"].astype(bool)
    crash_seg = seg["crash"].astype(bool)
    ttt = seg["time_to_target"]
    rms = seg["rms_hold"]
    nc = ~crash_seg

    def _f(x, fn):
        x = x[np.isfinite(x)]
        return float(fn(x)) if x.size else float("nan")

    out = {
        "n_segments": int(ok.size), "n_episodes": int(ep["crash"].size),
        "success": float(ok.mean()) if ok.size else float("nan"),
        "crash_rate_episode": float(np.mean(ep["crash"])) if ep["crash"].size else float("nan"),
        "crash_rate_segment": float(crash_seg.mean()) if ok.size else float("nan"),
        "reached_share": float(np.isfinite(ttt[nc]).mean()) if nc.any() else float("nan"),
        "ttt_median_s": _f(ttt, np.median),
        "rms_hold_median_m": _f(rms, np.median), "rms_hold_mean_m": _f(rms, np.mean),
        "rms_hold_success_median_m": _f(rms[ok], np.median),
        "max_tilt_median_deg": _f(seg["max_tilt_deg"], np.median), "max_tilt_p99_deg":
            _f(seg["max_tilt_deg"], lambda v: np.percentile(v, 99)),
        "sat_hi_mean": _f(seg["sat_hi"], np.mean), "sat_lo_mean": _f(seg["sat_lo"], np.mean),
        "final_err_median_m": _f(seg["final_err"], np.median),
        # diagnostics (not criteria): success measured on the estimate; estimator floor; est-vs-truth error
        "diag_success_on_estimate": float(np.mean(seg["success_est"])) if ok.size else float("nan"),
        "diag_estimator_floor": float(np.mean(seg["est_ok"])) if ok.size else float("nan"),
        "diag_est_err_hold_median_m": _f(seg["est_err_hold"], np.median),
        "diag_success_r025": float(np.mean(seg["success_r2"])) if ok.size else float("nan"),
    }
    for name, msk in (("air", seg["spawn_air"].astype(bool)), ("floor", ~seg["spawn_air"].astype(bool))):
        out[f"success_{name}"] = float(ok[msk].mean()) if msk.any() else float("nan")
    first = seg["seg_index"] == 0
    out["success_first_seg"] = float(ok[first].mean()) if first.any() else float("nan")
    out["success_later_seg"] = float(ok[~first].mean()) if (~first).any() else float("nan")
    if ep["status"].size:
        out["status_counts"] = {int(k): int(v) for k, v in zip(*np.unique(ep["status"], return_counts=True))}
    return out


__all__ = ["FlyToTask", "truth_takeoff_frame", "summarize", "SEG_FIELDS", "EP_FIELDS"]
