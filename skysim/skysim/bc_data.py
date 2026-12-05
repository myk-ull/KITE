"""Behaviour-cloning dataset: record the classical autopilot flying many randomised episodes.

Every control step (50 Hz) of every flight becomes one sample

    obs    (20,) float32   sensors.to_vector(obs, marker)   (the MLP input, see sensors.OBS_VECTOR_FIELDS)
    action (3,)  float32   autopilot command [bank_cmd rad, load_factor_cmd g, throttle 0..1]

plus bookkeeping so the data can be filtered / split by flight:

    episode  (int32)  global episode id (index into the per-episode arrays)
    scenario (int8)   index into ``scenario_names``
    t        (float32) time since the episode started [s]

and per-episode arrays ``ep_scenario``, ``ep_outcome`` (env.OUTCOMES code; 0 = "running" means the
collection stopped before that flight ended), ``ep_reason`` (env.REASONS code), ``ep_time_s``, ``ep_len``.

Collection: one auto-resetting ``SkyEnv`` per scenario (named scenarios share the time budget, "random" gets
more envs), stepped for a fixed number of control steps. Auto-reset means no compute is wasted on finished
envs, and keeping the flights still in progress at the end (outcome 0) avoids biasing the data towards
short episodes. Samples from failed flights are KEPT: the label is the autopilot's command for the state the
aircraft was in, which is exactly what we want to imitate (incl. stall recovery / geofence behaviour, which
mostly appears in hard flights). The outcome is recorded so they can be filtered out if desired.

The env action has exactly 3 columns (no pitot-heater or other extra control), so the recorded action is the
complete env action.
"""
from __future__ import annotations

import time

import numpy as np

from .autopilot import Autopilot
from .env import SkyEnv
from .scenarios import SCENARIOS
from .sensors import OBS_VECTOR_FIELDS, to_vector

ACTION_FIELDS = ("bank_cmd_rad", "load_factor_cmd_g", "throttle")
SCENARIO_NAMES = tuple(SCENARIOS)            # index -> name (stored with the dataset)

# default mix: every named scenario gets `envs_per_scenario` parallel flights, "random" gets `random_envs`
DEFAULT_ENVS_PER_SCENARIO = 96
DEFAULT_RANDOM_ENVS = 384
DEFAULT_STEPS = 7500                          # 150 s of sim time per env (~2-4 flights each)


def collect_scenario(scenario: str, n_envs: int, steps: int, seed: int, ep_offset: int = 0,
                     max_time_s: float = 90.0) -> dict:
    """Fly the autopilot in `n_envs` auto-resetting envs of one scenario for `steps` control steps.

    Returns per-sample arrays (obs, action, episode, t) and per-episode arrays (outcome, reason, time_s);
    episode ids start at `ep_offset`.
    """
    env = SkyEnv(n_envs, seed=seed, scenario=scenario, max_time_s=max_time_s, auto_reset=True)
    ap = Autopilot(n_envs)
    obs = env.reset()
    ap.reset()
    obs_buf = np.empty((steps, n_envs, len(OBS_VECTOR_FIELDS)), np.float32)
    act_buf = np.empty((steps, n_envs, 3), np.float32)
    ep_buf = np.empty((steps, n_envs), np.int32)
    t_buf = np.empty((steps, n_envs), np.float32)
    cur = np.arange(n_envs, dtype=np.int64) + ep_offset
    next_id = ep_offset + n_envs
    ep_out: dict[int, tuple[int, int, float]] = {}
    for k in range(steps):
        vec = to_vector(obs, obs["marker"])
        a = ap.act(obs, env.dt_control, obs["marker"])
        obs_buf[k] = vec
        act_buf[k] = a
        ep_buf[k] = cur
        t_buf[k] = env.t
        obs, _, _, _, info = env.step(a)
        done = info["done"]
        if done.any():
            ap.reset(done)
            fin = info["final"]
            idx = np.flatnonzero(done)
            for i in idx:
                ep_out[int(cur[i])] = (int(info["outcome"][i]), int(fin["reason"][i]), float(fin["time_s"][i]))
            cur[idx] = np.arange(next_id, next_id + idx.size)
            next_id += idx.size
    n_ep = next_id - ep_offset
    outcome = np.zeros(n_ep, np.int8)
    reason = np.zeros(n_ep, np.int8)
    time_s = np.full(n_ep, np.nan, np.float32)
    for e, (o, r, ts) in ep_out.items():
        outcome[e - ep_offset], reason[e - ep_offset], time_s[e - ep_offset] = o, r, ts
    # (steps, n_envs) -> env-major order so each episode's samples are contiguous and time-ordered
    return {
        "obs": obs_buf.transpose(1, 0, 2).reshape(-1, obs_buf.shape[-1]),
        "action": act_buf.transpose(1, 0, 2).reshape(-1, 3),
        "episode": ep_buf.T.reshape(-1),
        "t": t_buf.T.reshape(-1),
        "ep_outcome": outcome, "ep_reason": reason, "ep_time_s": time_s,
    }


def collect(envs_per_scenario: int = DEFAULT_ENVS_PER_SCENARIO, random_envs: int = DEFAULT_RANDOM_ENVS,
            steps: int = DEFAULT_STEPS, seed: int = 0, scenarios=None, verbose: bool = False) -> dict:
    """Collect a BC dataset over a scenario mix. Returns a dict of arrays (see module docstring)."""
    names = list(scenarios) if scenarios else list(SCENARIO_NAMES)
    parts = []
    ep_off = 0
    t0 = time.perf_counter()
    for j, name in enumerate(names):
        n = random_envs if name == "random" else envs_per_scenario
        if n <= 0:
            continue
        ts = time.perf_counter()
        r = collect_scenario(name, n, steps, seed=seed * 1000 + j, ep_offset=ep_off)
        sid = SCENARIO_NAMES.index(name)
        r["scenario"] = np.full(r["obs"].shape[0], sid, np.int8)
        r["ep_scenario"] = np.full(r["ep_outcome"].shape[0], sid, np.int8)
        ep_off += r["ep_outcome"].shape[0]
        parts.append(r)
        if verbose:
            done = r["ep_outcome"] > 0
            print(f"  {name:<17} envs {n:4d}  samples {r['obs'].shape[0]:>9,d}  flights {done.sum():4d} done "
                  f"+ {(~done).sum():3d} in progress  success {100 * np.mean(r["ep_outcome"][done] == 1) if done.any() else 0:5.1f}%  "
                  f"[{time.perf_counter() - ts:.1f}s]", flush=True)
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    ep_len = np.bincount(data["episode"], minlength=ep_off).astype(np.int32)
    data["ep_len"] = ep_len
    data["scenario_names"] = np.array(SCENARIO_NAMES)
    data["obs_fields"] = np.array(OBS_VECTOR_FIELDS)
    data["action_fields"] = np.array(ACTION_FIELDS)
    data["collect_time_s"] = np.float64(time.perf_counter() - t0)
    data["meta"] = np.array(repr(dict(envs_per_scenario=envs_per_scenario, random_envs=random_envs, steps=steps,
                                      seed=seed, scenarios=names, dt_control=1.0 / 50)))
    return data


def save(data: dict, path) -> None:
    np.savez(path, **data)


def load(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def split_episodes(data: dict, val_frac: float = 0.1, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Boolean (train, val) sample masks holding out `val_frac` of the EPISODES (not random steps)."""
    n_ep = int(data["ep_outcome"].shape[0])
    rng = np.random.default_rng(seed)
    val_ep = np.zeros(n_ep, bool)
    val_ep[rng.permutation(n_ep)[:max(1, int(round(val_frac * n_ep)))]] = True
    val = val_ep[data["episode"]]
    return ~val, val


def summary(data: dict) -> str:
    from .env import OUTCOMES
    names = [str(s) for s in data["scenario_names"]]
    out = data["ep_outcome"]
    lines = [f"{data['obs'].shape[0]:,d} samples, {out.shape[0]:,d} flights "
             f"({np.sum(out > 0):,d} finished, {np.sum(out == 0):,d} still flying when collection stopped)"]
    oc = {OUTCOMES[c]: int(np.sum(out == c)) for c in range(1, len(OUTCOMES))}
    lines.append("finished-flight outcomes: " + ", ".join(f"{k} {v}" for k, v in oc.items()))
    per = np.bincount(data["scenario"].astype(np.int64), minlength=len(names))
    lines.append("samples per scenario: " + ", ".join(f"{names[i]} {per[i] / 1e3:.0f}k" for i in range(len(names))
                                                     if per[i]))
    return "\n".join(lines)
