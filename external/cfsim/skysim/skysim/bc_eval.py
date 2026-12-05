"""Closed-loop evaluation of pilots (autopilot / BC networks) with closest-approach geometry.

``closed_loop_eval(policy, scenario, n, seed)`` flies exactly the flights ``env.batch_evaluate`` flies
(same ``SkyEnv(n, seed, scenario, auto_reset=False)``, so the same initial conditions / weather for every
pilot) and additionally records, per flight,

* ``min_dist``  closest 3-D approach to the marker (the env's exact segment-based statistic),
* ``dz_closest`` true height of the aircraft minus marker height at the control step of closest 3-D
  approach (sampled at 50 Hz, i.e. within ~0.4 m of the exact closest point),

so the summary can report the median height miss and the share of failures that were near misses.

``compare(policies, scenarios, n, seed, workers)`` runs every (policy, scenario) pair in a process pool.
Policies are given as names ('autopilot', 'bc', 'bc_v1', 'bc_gps', 'bc_dagger', 'bc_stack', 'bc_gru') or
checkpoint paths (MLP, stacked-frame or GRU checkpoints; stateful pilots carry their memory across steps).
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .env import BC_NAMES, OUTCOMES, REACHED, RUNNING, SkyEnv, _make_policy

NEAR_MISS_M = 50.0


def _policy_arg(policy: str):
    if policy == "autopilot" or policy in BC_NAMES or policy.startswith("bc:"):
        return policy
    return "bc:" + policy            # a checkpoint path


def closed_loop_eval(policy: str, scenario: str | None, n: int = 128, seed: int = 0,
                     max_time_s: float = 90.0) -> dict:
    """Fly n flights (one each) and return per-flight arrays: outcome, min_dist, dz_closest, time_s."""
    env = SkyEnv(n, seed=seed, scenario=scenario, max_time_s=max_time_s, auto_reset=False)
    obs = env.reset()
    act, _ = _make_policy(_policy_arg(policy), n)
    outcome = np.zeros(n, np.int64)
    best = np.full(n, np.inf)
    dz = np.full(n, np.nan)
    stats = None
    while True:
        running = outcome == RUNNING
        obs, _, _, _, info = env.step(act(obs, env.dt_control))
        d = env.state.pos - env.marker
        dist = np.linalg.norm(d, axis=1)
        upd = running & (dist < best)
        best = np.where(upd, dist, best)
        dz = np.where(upd, d[:, 2], dz)
        if info["final"] is not None:
            done = info["done"]
            outcome = np.where(done, info["outcome"], outcome)
            fin = info["final"]
            if stats is None:
                stats = {k: fin[k].copy() for k in ("min_dist", "time_s", "ever_stalled")}
            else:
                for k in stats:
                    stats[k] = np.where(done, fin[k], stats[k])
        if np.all(outcome != RUNNING):
            break
    return {"policy": policy, "scenario": scenario, "n": n, "seed": seed, "outcome": outcome,
            "min_dist": stats["min_dist"], "dz_closest": dz, "time_s": stats["time_s"],
            "ever_stalled": stats["ever_stalled"]}


def summarize(rs: list[dict]) -> dict:
    """Pool one or more ``closed_loop_eval`` results (e.g. all scenarios of one policy)."""
    out = np.concatenate([r["outcome"] for r in rs])
    md = np.concatenate([r["min_dist"] for r in rs])
    dz = np.concatenate([r["dz_closest"] for r in rs])
    fail = out != REACHED
    pct = lambda m: 100.0 * float(np.mean(m))  # noqa: E731
    return {
        "n": int(out.size),
        "success_pct": pct(out == REACHED),
        "crashed_pct": pct(out == OUTCOMES.index("crashed")),
        "out_of_bounds_pct": pct(out == OUTCOMES.index("out_of_bounds")),
        "timeout_pct": pct(out == OUTCOMES.index("timeout")),
        "median_abs_dz_m": float(np.nanmedian(np.abs(dz))),
        "median_abs_dz_success_m": float(np.nanmedian(np.abs(dz[~fail]))) if (~fail).any() else None,
        "n_fail": int(fail.sum()),
        "near_miss_share_pct": pct(md[fail] < NEAR_MISS_M) if fail.any() else None,
    }


def _job(args):
    return closed_loop_eval(*args)


def compare(policies, scenarios, n: int = 128, seed: int = 0, workers: int | None = None) -> dict:
    """{policy: {scenario: closed_loop_eval result}} for every pair, run in parallel processes."""
    jobs = [(p, s, n, seed) for p in policies for s in scenarios]
    workers = workers or min(len(jobs), max(1, (os.cpu_count() or 2) - 2))
    if workers <= 1:
        res = [closed_loop_eval(*j) for j in jobs]
    else:
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ.setdefault(k, "1")          # inherited by the (spawned) workers: 1 BLAS thread each
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(_job, jobs))
    out: dict = {p: {} for p in policies}
    for (p, s, _, _), r in zip(jobs, res):
        out[p][s] = r
    return out


# ================================================================================================
# paired significance, offline imitation quality, cost
# ================================================================================================
def paired_diff(ra: dict, rb: dict) -> tuple[float, float]:
    """Success-rate difference (percentage points) of pilot a minus pilot b on the SAME flights (same seed /
    scenario -> identical initial conditions and weather), and its standard error from the per-flight paired
    differences. |diff| > 2 SE ~ significant at ~5 % (normal approximation)."""
    a = np.concatenate([r["outcome"] for r in ra]) == REACHED if isinstance(ra, list) else ra["outcome"] == REACHED
    b = np.concatenate([r["outcome"] for r in rb]) == REACHED if isinstance(rb, list) else rb["outcome"] == REACHED
    d = a.astype(float) - b.astype(float)
    return 100.0 * float(d.mean()), 100.0 * float(d.std(ddof=1) / np.sqrt(d.size)) if d.size > 1 else float("nan")


def _offline_job(args):
    from . import bc_data, dagger
    from .bc_memory import load_policy
    policy, scenario, n_envs, steps, seed = args
    # 1) expert states: the autopilot's own flights, previous action = the expert's (teacher forcing)
    d = bc_data.collect_scenario(scenario, n_envs, steps, seed=seed)
    vec = d["obs"].reshape(n_envs, steps, -1).transpose(1, 0, 2)
    lab = d["action"].reshape(n_envs, steps, 3).transpose(1, 0, 2)
    ep = d["episode"].reshape(n_envs, steps).T
    pol = load_policy(policy, n=n_envs)
    stateful = bool(getattr(pol, "stateful", False))
    pred = np.empty_like(lab)
    for k in range(steps):
        if stateful and k > 0:
            pol.reset(ep[k] != ep[k - 1])
        pred[k] = pol.step(vec[k]) if stateful else pol.forward(vec[k])
        if stateful:
            pol.set_executed(lab[k])
    # 2) the network's own states (on-policy), labelled by the shadow autopilot
    r = dagger.rollout_scenario(policy, scenario, n_envs, steps, seed=seed + 1, stride=steps, return_debug=True)
    return pred.reshape(-1, 3), lab.reshape(-1, 3), r["debug"]["net"].reshape(-1, 3), r["debug"]["label"].reshape(-1, 3)


def offline_r2(policies, scenarios, n_envs: int = 32, steps: int = 3000, seed: int = 777_000,
               workers: int | None = None) -> dict:
    """Held-out imitation R^2 per action for each network: on fresh autopilot flights ("expert", previous
    action teacher-forced) and on the network's own fresh rollouts labelled by the shadow autopilot
    ("on_policy"). n_envs x steps control steps per scenario, scenarios weighted equally."""
    from .bc_policy import r2_score
    jobs = [(p, s, n_envs, steps, seed + 10 * j) for p in policies for j, s in enumerate(scenarios)]
    workers = workers or min(len(jobs), max(1, (os.cpu_count() or 2) - 2))
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(k, "1")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_offline_job, jobs))
    out = {}
    for p in policies:
        rs = [r for (pp, *_), r in zip(jobs, res) if pp == p]
        cat = lambda i: np.concatenate([r[i] for r in rs])  # noqa: E731
        out[p] = {"expert": r2_score(cat(0), cat(1)).tolist(), "on_policy": r2_score(cat(2), cat(3)).tolist()}
    return out


def policy_cost(policy: str, sizes=(1, 256), seed: int = 0) -> dict:
    """Parameters, FLOPs per 50 Hz step and measured wall-clock per ``act`` call (incl. to_vector) on CPU."""
    import time
    from .bc_memory import load_policy, model_cost
    from .autopilot import Autopilot
    out = {}
    if policy != "autopilot":
        out.update(model_cost(load_policy(policy)))
    for n in sizes:
        env = SkyEnv(n, seed=seed, scenario="random")
        obs = env.reset()
        pol = Autopilot(n) if policy == "autopilot" else load_policy(policy, n=n)
        reps = 3000 if n == 1 else 400
        for _ in range(20):
            pol.act(obs, env.dt_control)
        t0 = time.perf_counter()
        for _ in range(reps):
            pol.act(obs, env.dt_control)
        out[f"ms_per_call_n{n}"] = 1e3 * (time.perf_counter() - t0) / reps
    return out
