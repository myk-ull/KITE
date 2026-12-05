"""Batched rollouts on TrackTask (MLP #2 "track"), the counterpart of train/rollout.py for FlyToTask.

One batch = ``n`` drones flying one 12-s TrackTask episode each (synchronous). The driver is the TrackingExpert
(teacher) or a policy (MLP #2, MLP #1, ...) given the (N, 6) marker [x, y, z, vx, vy, vz]; the TrackingExpert ALWAYS
runs in shadow mode (beta = 0) and labels every visited observation. Rows kept: every ``stride``-th control step of
every still-flying drone: the v1 features (``obs``, 19), the TrackingExpert integral terms (``integ``, 4) and the
marker velocity (``tvel``, 3); obs v3 = their concatenation (26).
"""
from __future__ import annotations

import time

import numpy as np

from cfsim import state as st
from cfsim.track_task import TrackTask, flyto_summary, summarize_track
from runtime.expert import TrackingExpert
from runtime.obs import OBS_DIM, PREV_ACTION_RESET, build_obs


def rollout_track(n: int, seed: int, policy=None, record: bool = True, stride: int = 2, bank: dict | None = None,
                  task_kwargs: dict | None = None, expert_gains: dict | None = None, verbose: bool = False,
                  keep_traj: bool = False) -> dict:
    tk = dict(task_kwargs or {})
    task = TrackTask(n, seed=seed, replay_bank=bank, **tk)
    ex = TrackingExpert(n, **(expert_gains or {}))
    log, tgt = task.reset()
    ex.reset()
    if policy is not None:
        policy.reset()
    last = np.tile(PREV_ACTION_RESET, (n, 1)).astype(np.float64)
    X, I, V, Y, A, E, T = [], [], [], [], [], [], []
    ages = []
    S = task.env.S
    k = 0
    t0 = time.time()
    traj = {"est": [], "true": [], "marker": []} if keep_traj else None
    while not task.all_done:
        label = ex.act(log, tgt)
        act = label if policy is None else policy.act(log, tgt)
        m = ~task.done
        ages.append((S[m, st.T] - S[m, st.OBS_T]).astype(np.float32))
        if record and k % stride == 0:
            X.append(build_obs(log, tgt[:, :3], last)[m])
            I.append(ex.integral_features()[m].astype(np.float32))
            V.append(tgt[m, 3:6].astype(np.float32))
            Y.append(label[m].astype(np.float32))
            A.append(act[m].astype(np.float32))
            E.append(task.ep_id[m].copy())
            T.append(np.full(int(m.sum()), k, np.int32))
        last = act
        log, tgt, fin, info = task.step(act)
        if keep_traj:
            traj["est"].append(info["env_info"]["truth"]["est_pos"].astype(np.float32))
            traj["true"].append(info["truth_pos"].astype(np.float32))
            traj["marker"].append(task.paths[np.arange(n), np.minimum(task.step_i, task.K), :3].copy())
        k += 1
    seg, ep, tr = task.segments(), task.episodes(), task.track_episodes()
    age = 1000.0 * np.concatenate(ages) if ages else np.zeros(0)
    env = task.env
    out = {"seg": seg, "ep": ep, "track": tr, "track_summary": summarize_track(tr),
           "flyto_summary": flyto_summary(seg, ep) if (ep["path_type"] == 5).any() else None,
           "steps": k, "time_s": time.time() - t0,
           "sample_age_ms": {"p50": float(np.percentile(age, 50)), "p95": float(np.percentile(age, 95)),
                             "mean": float(age.mean()), "n": int(age.size)},
           "env": {"firmware": env.firmware, "cmd_hz": int(env.cmd_hz), "drones_on_dongle": int(env.drones_on_dongle)}}
    if keep_traj:
        out["traj"] = {k_: np.stack(v, 1) for k_, v in traj.items()}
        out["traj"]["path_type"] = task.ptype.copy()
    if record:
        out.update(obs=np.concatenate(X) if X else np.zeros((0, OBS_DIM), np.float32),
                   integ=np.concatenate(I), tvel=np.concatenate(V), label=np.concatenate(Y), exec=np.concatenate(A),
                   episode=np.concatenate(E), t=np.concatenate(T))
    if verbose:
        s = out["track_summary"]
        print(f"  track rollout seed {seed} n {n}: err_est {s['err_est_mean_m']:.4f} m, err_true "
              f"{s['err_true_mean_m']:.4f} m, crash {s['crash_rate']:.4f} {out['time_s']:.1f} s", flush=True)
    return out


def merge_track(results: list[dict]) -> dict:
    """Concatenate the per-episode tracking records of several rollouts (episode ids made unique)."""
    parts, off = [], 0
    for r in results:
        d = dict(r["track"])
        d["episode"] = d["episode"] + off
        off += int(d["episode"].max()) + 1 if d["episode"].size else 0
        parts.append(d)
    return {k: np.concatenate([d[k] for d in parts]) for k in parts[0]}
