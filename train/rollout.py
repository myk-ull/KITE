"""Batched rollouts on FlyToTask shared by collect / dagger / eval.

Every batch = ``n`` drones flying one 12-s episode each (synchronous, ``auto_reset=False``). The driver is the
expert or a student policy; the expert ALWAYS runs (shadow mode for a student, beta = 0) and labels every visited
observation. The expert is stateful only through its PID integrators, which integrate the observed state (errors of
position / velocity), never its own outputs, so shadowing needs no synchronisation (unlike skysim's sync_cmd).
Rows kept: every ``stride``-th control step of every still-flying drone. Each row stores the v1 features (``obs``) and
the expert's integral terms after labelling that step (``integ``, the extra obs-v2 features: a v2 student's own
shadow expert computes exactly these at run time). ``sample_age_ms`` = age of the telemetry sample the policy acts on
(env time - CF timestamp of the latest received log packet), every control step of every flying drone, summarised
as p50/p95 (exported in the policy metadata).
"""
from __future__ import annotations

import time

import numpy as np

from cfsim import state as st
from cfsim.task import FlyToTask, summarize
from runtime.expert import PositionExpert
from runtime.obs import OBS_DIM, PREV_ACTION_RESET, build_obs


def rollout(n: int, seed: int, policy=None, record: bool = True, stride: int = 2, expert_gains: dict | None = None,
            task_kwargs: dict | None = None, verbose: bool = False) -> dict:
    """One synchronous batch of ``n`` episodes. ``policy`` None = expert flies; else an object with
    reset(mask)/act(log, target) (it keeps its own last action). Returns {obs, label, exec, episode, t, seg, ep,
    summary}."""
    task = FlyToTask(n, seed=seed, auto_reset=False, **(task_kwargs or {}))
    ex = PositionExpert(n, **(expert_gains or {}))
    log, tgt = task.reset()
    ex.reset()
    if policy is not None:
        policy.reset()
    last = np.tile(PREV_ACTION_RESET, (n, 1)).astype(np.float64)
    X, Y, A, E, T, I = [], [], [], [], [], []
    ages = []
    S = task.env.S
    k = 0
    t0 = time.time()
    while not task.all_done:
        label = ex.act(log, tgt)
        feat = build_obs(log, tgt, last) if record else None
        act = label if policy is None else policy.act(log, tgt)
        m = ~task.done
        ages.append((S[m, st.T] - S[m, st.OBS_T]).astype(np.float32))
        if record and k % stride == 0:
            X.append(feat[m])
            I.append(ex.integral_features()[m].astype(np.float32))
            Y.append(label[m].astype(np.float32))
            A.append(act[m].astype(np.float32))
            E.append(task.ep_id[m].copy())
            T.append(np.full(int(m.sum()), k, np.int32))
        last = act
        log, tgt, fin, info = task.step(act)
        k += 1
    seg, ep = task.segments(), task.episodes()
    age = 1000.0 * np.concatenate(ages) if ages else np.zeros(0)
    env = task.env
    out = {"seg": seg, "ep": ep, "summary": summarize(seg, ep), "steps": k, "time_s": time.time() - t0,
           "sample_age_ms": {"p50": float(np.percentile(age, 50)), "p95": float(np.percentile(age, 95)),
                             "mean": float(age.mean()), "n": int(age.size)},
           "env": {"firmware": env.firmware, "cmd_hz": int(env.cmd_hz), "drones_on_dongle": int(env.drones_on_dongle)}}
    if record:
        out.update(obs=np.concatenate(X) if X else np.zeros((0, OBS_DIM), np.float32),
                   integ=np.concatenate(I) if I else np.zeros((0, 4), np.float32),
                   label=np.concatenate(Y), exec=np.concatenate(A), episode=np.concatenate(E),
                   t=np.concatenate(T))
    if verbose:
        s = out["summary"]
        print(f"  rollout seed {seed} n {n}: success {s['success']:.3f} crash {s['crash_rate_episode']:.3f} "
              f"(on estimate {s['diag_success_on_estimate']:.3f}) {out['time_s']:.1f} s", flush=True)
    return out


def merge_results(results: list[dict]) -> tuple[dict, dict]:
    """Concatenate seg / ep dicts of several rollouts (episode ids made unique)."""
    segs, eps = [], []
    off = 0
    for r in results:
        s, e = dict(r["seg"]), dict(r["ep"])
        s["episode"] = s["episode"] + off
        e["episode"] = e["episode"] + off
        off += int(e["episode"].max()) + 1 if e["episode"].size else 0
        segs.append(s)
        eps.append(e)
    cat = lambda ds: {k: np.concatenate([d[k] for d in ds]) for k in ds[0]}  # noqa: E731
    return cat(segs), cat(eps)
