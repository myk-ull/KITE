"""DAgger (Ross, Gordon & Bagnell 2011) on top of the behaviour-cloned MLP.

Each round:

1. **Roll out** the current network in auto-resetting ``SkyEnv``s with the same scenario mix as the BC
   collection (``bc_data``: 96 envs per named scenario + 384 ``random``), so the data covers the states the
   *network* visits - near misses, overshoots, late geofence turns - instead of only the expert's.
2. **Shadow-label** every visited state with the classical autopilot: an ``Autopilot`` is stepped on
   exactly the same observation stream every control step and reset with the env's ``done`` mask exactly as
   in normal use, but its command is NOT executed (``beta`` = probability, per env and step, that the expert's
   command is executed instead of the network's; default 0 for every round - round 0, the BC data, already is
   the beta = 1 iteration). ``sync_cmd`` (default on): after each step the autopilot's memory of the load
   factor it commanded (``n_cmd_prev``) is overwritten with the load factor actually EXECUTED. In normal use
   the two are identical; in shadow mode the autopilot would otherwise read the difference between its own
   unexecuted command and the measured accelerometer g as turbulence / gust load / a stall warning (lift
   deficit) and label calm states with stall-recovery or high-speed commands. Nothing else in the autopilot
   is touched (its baro-bias, wind, ice, throttle-integrator and loiter/extend state evolve normally).
3. **Aggregate** the new labelled samples with all previous data (base BC dataset + earlier rounds), keeping
   every ``stride``-th control step of the new rollouts (default 2: 25 Hz; consecutive 50 Hz samples are
   nearly identical) to bound memory.
4. **Retrain** (from scratch by default, same recipe as train_bc.py; ``warm_start`` fine-tunes the previous
   network instead) and evaluate closed-loop (``bc_eval``).

**Stateful pilots** (``arch="stack"`` / ``"gru"``, see ``bc_memory``): the network's history / hidden state is
carried across control steps during the rollout and reset with the env's ``done`` mask (exactly like the
shadow autopilot), and the data is stored as SEQUENCES: every control step (``stride`` 1) of every
``env_stride``-th env (default 2, i.e. the same 4.3 M rows per round as the MLP's every-2nd-step), plus the
previously EXECUTED action per row (``prev_action``, the network's own command; neutral at a flight start).
The base BC data gets ``prev_action`` = the autopilot's previous label (it executed it). Round 0 (BC on the
base data) is trained by ``run`` itself when no ``init_model`` is given.
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import bc_data, bc_memory, bc_policy
from .autopilot import Autopilot
from .env import SkyEnv
from .sensors import OBS_VECTOR_FIELDS, to_vector

SAMPLE_KEYS = ("obs", "action", "episode", "scenario", "t", "round")
OPTIONAL_SAMPLE_KEYS = ("prev_action",)
ARCHS = ("mlp", "stack", "gru")
EPISODE_KEYS = ("ep_outcome", "ep_reason", "ep_time_s", "ep_len", "ep_scenario", "ep_round")


def rollout_scenario(model, scenario: str, n_envs: int, steps: int, seed: int, beta: float = 0.0,
                     stride: int = 2, sync_cmd: bool = True, max_time_s: float = 90.0,
                     return_debug: bool = False, env_stride: int = 1, record_prev_action: bool = False) -> dict:
    """Fly the network (``model``: path / name / policy object - stateless ``BCPolicy`` or a stateful
    ``bc_memory`` policy) with the autopilot labelling in shadow mode.

    Returns per-sample ``obs`` (to_vector, all fields), ``action`` (autopilot label), ``episode`` (local
    ids 0..), ``t`` and per-episode ``ep_outcome / ep_reason / ep_time_s`` (0 = still flying at the end),
    plus ``stats``. With ``return_debug`` also the full-rate executed actions / labels / obs vectors (all envs).
    Rows are kept for every ``stride``-th step of every ``env_stride``-th env; ``record_prev_action`` adds
    ``prev_action`` (the action executed on the previous step of the same flight, neutral at its start).
    A stateful policy keeps its history / hidden state across steps and is reset with the env's done mask.
    """
    net = model if (hasattr(model, "act") and hasattr(model, "reset")) else bc_memory.load_policy(model, n=n_envs)
    stateful = bool(getattr(net, "stateful", False))
    if stateful:
        net.reset()
    env = SkyEnv(n_envs, seed=seed, scenario=scenario, max_time_s=max_time_s, auto_reset=True)
    ap = Autopilot(n_envs)
    rng = np.random.default_rng([seed, 7])
    obs = env.reset()
    ap.reset()
    keep = np.arange(0, steps, max(1, int(stride)))
    m = keep.size
    nf = len(OBS_VECTOR_FIELDS)
    ke = np.arange(0, n_envs, max(1, int(env_stride)))          # envs whose rows are kept
    nk = ke.size
    obs_buf = np.empty((m, nk, nf), np.float32)
    lab_buf = np.empty((m, nk, 3), np.float32)
    ep_buf = np.empty((m, nk), np.int32)
    t_buf = np.empty((m, nk), np.float32)
    pa_buf = np.empty((m, nk, 3), np.float32) if record_prev_action else None
    prev_exec = np.tile(bc_memory.NEUTRAL_PREV_ACTION, (n_envs, 1))
    dbg = {"vec": [], "executed": [], "label": [], "net": []} if return_debug else None
    cur = np.arange(n_envs, dtype=np.int64)
    next_id = n_envs
    ep_out: dict[int, tuple[int, int, float]] = {}
    diff = np.zeros(3)
    n_exp = 0
    j = 0
    for k in range(steps):
        vec = to_vector(obs, obs["marker"])
        clean = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
        a_net = (net.step(clean) if stateful else net.forward(clean)).astype(np.float64)
        label = ap.act(obs, env.dt_control, obs["marker"])          # shadow: stepped on the same obs stream
        if beta > 0.0:
            use_exp = rng.random(n_envs) < beta
            a = np.where(use_exp[:, None], label, a_net)
            n_exp += int(use_exp.sum())
        else:
            a = a_net
        if stateful and beta > 0.0:
            net.set_executed(a)                   # its "previous action" input is what was actually flown
        if sync_cmd:
            ap.n_cmd_prev = a[:, 1].copy()       # the autopilot "remembers" the load factor actually flown
        diff += np.abs(label - a_net).sum(axis=0)
        if j < m and keep[j] == k:
            obs_buf[j] = vec[ke]
            lab_buf[j] = label[ke]
            ep_buf[j] = cur[ke]
            t_buf[j] = env.t[ke]
            if pa_buf is not None:
                pa_buf[j] = prev_exec[ke]
            j += 1
        if dbg is not None:
            dbg["vec"].append(vec)
            dbg["executed"].append(a.copy())
            dbg["label"].append(label.copy())
            dbg["net"].append(a_net.copy())
        obs, _, _, _, info = env.step(a)
        done = info["done"]
        prev_exec = a.astype(np.float32)
        if done.any():
            ap.reset(done)                        # exactly as in normal use
            prev_exec[done] = bc_memory.NEUTRAL_PREV_ACTION
            if stateful:
                net.reset(done)
            fin = info["final"]
            idx = np.flatnonzero(done)
            for i in idx:
                ep_out[int(cur[i])] = (int(info["outcome"][i]), int(fin["reason"][i]), float(fin["time_s"][i]))
            cur[idx] = np.arange(next_id, next_id + idx.size)
            next_id += idx.size
    n_ep = next_id
    outcome = np.zeros(n_ep, np.int8)
    reason = np.zeros(n_ep, np.int8)
    time_s = np.full(n_ep, np.nan, np.float32)
    for e, (o, r, ts) in ep_out.items():
        outcome[e], reason[e], time_s[e] = o, r, ts
    fin = outcome > 0
    out = {
        "obs": obs_buf.transpose(1, 0, 2).reshape(-1, nf),
        "action": lab_buf.transpose(1, 0, 2).reshape(-1, 3),
        "episode": ep_buf.T.reshape(-1),
        "t": t_buf.T.reshape(-1),
        "ep_outcome": outcome, "ep_reason": reason, "ep_time_s": time_s,
        **({"prev_action": pa_buf.transpose(1, 0, 2).reshape(-1, 3)} if pa_buf is not None else {}),
        "stats": {"scenario": scenario, "n_envs": n_envs, "steps": steps, "flights_finished": int(fin.sum()),
                  "reached": int(np.sum(outcome == 1)), "mean_abs_label_minus_net": (diff / (steps * n_envs)).tolist(),
                  "expert_step_frac": n_exp / (steps * n_envs)},
    }
    if dbg is not None:
        out["debug"] = {k: np.stack(v) for k, v in dbg.items()}
    return out


def _rollout_job(kw):
    return rollout_scenario(**kw)


def collect_round(model_path: str, round_idx: int, envs_per_scenario: int = bc_data.DEFAULT_ENVS_PER_SCENARIO,
                  random_envs: int = bc_data.DEFAULT_RANDOM_ENVS, steps: int = bc_data.DEFAULT_STEPS,
                  seed: int = 0, beta: float = 0.0, stride: int = 2, sync_cmd: bool = True, scenarios=None,
                  workers: int | None = None, verbose: bool = True, env_stride: int = 1,
                  record_prev_action: bool = False) -> dict:
    """One DAgger rollout over the scenario mix (process pool; 'random' split into chunks of
    ``envs_per_scenario``). Returns a dataset dict in ``bc_data`` format (episode ids local, from 0)."""
    names = list(scenarios) if scenarios else list(bc_data.SCENARIO_NAMES)
    jobs = []
    for jn, name in enumerate(names):
        n = random_envs if name == "random" else envs_per_scenario
        chunk = max(1, envs_per_scenario) if name == "random" else n
        for c, lo in enumerate(range(0, n, chunk)):
            jobs.append(dict(model=model_path, scenario=name, n_envs=min(chunk, n - lo), steps=steps,
                             seed=(seed + 100 + round_idx) * 1000 + 10 * jn + c, beta=beta, stride=stride,
                             sync_cmd=sync_cmd, **({"env_stride": env_stride} if env_stride != 1 else {}),
                             **({"record_prev_action": True} if record_prev_action else {})))
    t0 = time.perf_counter()
    workers = workers or min(len(jobs), max(1, (os.cpu_count() or 2) - 2))
    if workers <= 1:
        parts = [rollout_scenario(**j) for j in jobs]
    else:
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ.setdefault(k, "1")
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(_rollout_job, jobs))
    off = 0
    for job, p in zip(jobs, parts):
        sid = bc_data.SCENARIO_NAMES.index(job["scenario"])
        p["episode"] = p["episode"] + off
        p["scenario"] = np.full(p["obs"].shape[0], sid, np.int8)
        p["ep_scenario"] = np.full(p["ep_outcome"].shape[0], sid, np.int8)
        off += p["ep_outcome"].shape[0]
    keys = ("obs", "action", "episode", "t", "scenario", "ep_outcome", "ep_reason", "ep_time_s", "ep_scenario")
    keys += tuple(k for k in OPTIONAL_SAMPLE_KEYS if k in parts[0])
    data = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    data["ep_len"] = np.bincount(data["episode"], minlength=off).astype(np.int32)
    data["round"] = np.full(data["obs"].shape[0], round_idx, np.int8)
    data["ep_round"] = np.full(off, round_idx, np.int8)
    stats = {}
    for name in names:
        ps = [p["stats"] for j, p in zip(jobs, parts) if j["scenario"] == name]
        fin = sum(s["flights_finished"] for s in ps)
        w = np.array([s["n_envs"] for s in ps], float)
        stats[name] = {"flights_finished": fin, "rollout_success_pct": 100.0 * sum(s["reached"] for s in ps) / max(fin, 1),
                       "mean_abs_label_minus_net": np.average([s["mean_abs_label_minus_net"] for s in ps], axis=0,
                                                              weights=w).tolist()}
    data["stats"] = stats
    if verbose:
        fin = data["ep_outcome"] > 0
        print(f"  round {round_idx} rollout: {data['obs'].shape[0]:,d} samples kept (stride {stride}, "
              f"env stride {env_stride}), "
              f"{fin.sum()} finished flights, on-policy success {100 * np.mean(data['ep_outcome'][fin] == 1):.1f}%  "
              f"[{time.perf_counter() - t0:.1f}s, {workers} workers]", flush=True)
    return data


def base_dataset(data: dict, prev_action: bool = False) -> dict:
    """Bring a bc_data dataset into the aggregate format (adds round 0 markers, drops metadata).
    ``prev_action``: add the previous executed action per row (= the autopilot's previous label)."""
    out = {k: data[k] for k in ("obs", "action", "episode", "t", "scenario", "ep_outcome", "ep_reason",
                                "ep_time_s", "ep_len", "ep_scenario")}
    if prev_action:
        bc_memory.add_prev_action(out)
    out["round"] = np.zeros(out["obs"].shape[0], np.int8)
    out["ep_round"] = np.zeros(out["ep_outcome"].shape[0], np.int8)
    if data["obs"].shape[1] != len(OBS_VECTOR_FIELDS):
        raise ValueError(f"base dataset has {data['obs'].shape[1]} features, to_vector has {len(OBS_VECTOR_FIELDS)}:"
                         " re-collect it with collect.py")
    for k in ("scenario_names", "obs_fields", "action_fields"):
        if k in data:
            out[k] = data[k]
    return out


def aggregate(agg: dict, new: dict) -> dict:
    """agg + new (new episode ids shifted past agg's). Returns a new dict (arrays concatenated)."""
    off = agg["ep_outcome"].shape[0]
    out = {k: v for k, v in agg.items() if k not in SAMPLE_KEYS + EPISODE_KEYS + OPTIONAL_SAMPLE_KEYS}
    for k in SAMPLE_KEYS + tuple(k for k in OPTIONAL_SAMPLE_KEYS if k in agg):
        if k not in new:
            raise ValueError(f"aggregate has '{k}' but the new data does not")
        v = new[k] + off if k == "episode" else new[k]
        out[k] = np.concatenate([agg[k], v.astype(agg[k].dtype)])
    for k in EPISODE_KEYS:
        out[k] = np.concatenate([agg[k], new[k].astype(agg[k].dtype)])
    return out


class SequenceAggregate:
    """In-place aggregate for the memory models: the per-sample arrays are allocated ONCE (base rows + the
    remaining rounds x the first round's size) and every round's rollout is copied into the next slice, so
    aggregation never holds two full copies (``aggregate`` concatenates: old + new arrays at once).
    ``view()`` returns the usual aggregate dict whose sample arrays are views of the first ``m`` rows."""

    def __init__(self, base: dict, rounds: int):
        self.rounds_left = int(rounds)
        self.skeys = SAMPLE_KEYS + tuple(k for k in OPTIONAL_SAMPLE_KEYS if k in base)
        self.samples = {k: base[k] for k in self.skeys}
        self.eps = {k: base[k] for k in EPISODE_KEYS}
        self.meta = {k: v for k, v in base.items() if k not in self.skeys + EPISODE_KEYS}
        self.m = base["obs"].shape[0]
        self.cap = None

    def add(self, new: dict) -> None:
        n = new["obs"].shape[0]
        if self.cap is None or self.m + n > self.cap:
            self.cap = self.m + max(1, self.rounds_left) * n
            grown = {}
            for k, v in self.samples.items():
                buf = np.empty((self.cap,) + v.shape[1:], v.dtype)
                buf[:self.m] = v[:self.m]
                grown[k] = buf
            self.samples = grown                          # drops the references to the base arrays
        off = self.eps["ep_outcome"].shape[0]
        for k in self.skeys:
            if k not in new:
                raise ValueError(f"aggregate has '{k}' but the new data does not")
            v = new[k] + off if k == "episode" else new[k]
            self.samples[k][self.m:self.m + n] = v
        for k in EPISODE_KEYS:
            self.eps[k] = np.concatenate([self.eps[k], new[k].astype(self.eps[k].dtype)])
        self.m += n
        self.rounds_left -= 1

    def view(self) -> dict:
        return {**self.meta, **{k: v[:self.m] for k, v in self.samples.items()}, **self.eps}


def train_round(agg: dict, init_path: str | None = None, warm_start: bool = False, epochs: int = 10,
                lr: float = 2e-3, seed: int = 0, device: str = "auto", verbose: bool = False, arch: str = "mlp",
                arch_kw: dict | None = None, **kw):
    """Retrain on the aggregate: MLP with the train_bc.py recipe (from scratch, or fine-tune ``init_path``);
    'stack' / 'gru' from scratch with ``bc_memory.train_stack`` / ``train_gru`` (``arch_kw`` = their options)."""
    if arch == "stack":
        return bc_memory.train_stack(agg, seed=seed, device=device, verbose=verbose, **(arch_kw or {}))
    if arch == "gru":
        return bc_memory.train_gru(agg, seed=seed, device=device, verbose=verbose, **(arch_kw or {}))
    init = bc_policy.load_model(init_path)[0] if (warm_start and init_path) else None
    return bc_policy.train(agg, epochs=epochs, batch=kw.pop("batch", 2048), lr=lr,
                           weight_decay=kw.pop("weight_decay", 0.05), seed=seed, device=device, verbose=verbose,
                           init_model=init, **kw)


def run(base_path: str, init_model: str | None, rounds: int = 3, out: str | None = None, ckpt_dir: str = "models/dagger",
        envs_per_scenario: int = bc_data.DEFAULT_ENVS_PER_SCENARIO, random_envs: int = bc_data.DEFAULT_RANDOM_ENVS,
        steps: int = bc_data.DEFAULT_STEPS, stride: int = 2, betas=None, sync_cmd: bool = True,
        warm_start: bool = False, epochs: int = 10, warm_epochs: int = 4, warm_lr: float = 1e-3,
        eval_n: int = 128, eval_seed: int = 0, seed: int = 0, save_rounds_data: str | None = None,
        log_path: str | None = None, workers: int | None = None, verbose: bool = True, arch: str = "mlp",
        arch_kw: dict | None = None, env_stride: int | None = None, resume: bool = False) -> list[dict]:
    """Full DAgger loop. Returns the per-round log (also written to ``log_path`` as JSON).

    ``arch`` 'mlp' (default; the original BC+GPS DAgger, unchanged), or a memory model 'stack' / 'gru'
    (``bc_memory``; ``arch_kw`` = options of ``train_stack`` / ``train_gru``): rollouts then keep full-rate
    sequences (stride 1) of every ``env_stride``-th env (default 2) with the executed previous action, and
    if ``init_model`` is None round 0 is trained here on the base data and saved as ``ckpt_dir/round0.pt``.

    ``resume``: rounds whose checkpoint (``ckpt_dir/round{k}.pt``) and log entry already exist are not retrained:
    their rollouts are re-collected (deterministic: same checkpoint, same seeds - ~11 s per round) to rebuild
    the aggregate, and training continues with the first missing round (e.g. extend 3 rounds to 5)."""
    from .bc_eval import compare, summarize
    from .scenarios import SCENARIOS

    if arch not in ARCHS:
        raise ValueError(f"arch must be one of {ARCHS}")
    memory = arch != "mlp"
    if memory:
        if warm_start:
            raise ValueError("warm_start is only implemented for the MLP")
        stride, env_stride = 1, int(env_stride or 2)
    else:
        env_stride = int(env_stride or 1)
        if init_model is None:
            raise ValueError("the MLP needs an init_model (train_bc.py)")
    t_all = time.perf_counter()
    agg = base_dataset(bc_data.load(base_path), prev_action=memory)
    store = SequenceAggregate(agg, rounds) if memory else None
    os.makedirs(ckpt_dir, exist_ok=True)
    save = (lambda m, p, i, e: bc_memory.save_memory_model(m, p, i, e)) if memory else bc_policy.save_model
    old = {}
    if resume and log_path and os.path.exists(log_path):
        with open(log_path) as f:
            old = {int(r["round"]): r for r in json.load(f)}
    r0_path = os.path.join(ckpt_dir, "round0.pt")
    if init_model is None and resume and os.path.exists(r0_path):
        init_model = r0_path
        if verbose:
            print(f"round 0: resumed {r0_path}", flush=True)
    if init_model is None:
        tb = time.perf_counter()
        model, info = train_round(agg, seed=seed, verbose=verbose, arch=arch, arch_kw=arch_kw)
        init_model = os.path.join(ckpt_dir, "round0.pt")
        save(model, init_model, info, {"dagger_round": 0, "base": base_path, "n_samples": int(agg["obs"].shape[0]),
                                       "arch_kw": arch_kw or {}})
        if verbose:
            print(f"round 0 ({arch}, BC on the base data): val R2 " + " ".join(f"{v:.3f}" for v in info["val"]["r2"])
                  + f", trained {info['train_time_s']:.0f}s [{time.perf_counter() - tb:.0f}s] -> {init_model}",
                  flush=True)
        del model
    cur = init_model
    log: list[dict] = []
    new_parts: list[dict] = []
    names = list(SCENARIOS)
    if 0 in old and old[0].get("model") == cur:
        log.append(dict(old[0], resumed=True))
    elif eval_n > 0:
        r0 = compare([cur], names, n=eval_n, seed=eval_seed, workers=workers)[cur]
        e0 = {s: summarize([r0[s]])["success_pct"] for s in names}
        pooled = summarize(list(r0.values()))
        log.append({"round": 0, "model": cur, "eval_success": e0, "eval_mean_success": float(np.mean(list(e0.values()))),
                    "eval_median_abs_dz_m": pooled["median_abs_dz_m"], "eval_near_miss_pct": pooled["near_miss_share_pct"],
                    "n_samples": int(agg["obs"].shape[0])})
        if memory and os.path.exists(cur):
            log[-1]["val_r2"] = bc_policy.load_checkpoint(cur).get("info", {}).get("val", {}).get("r2")
        if verbose:
            print(f"round 0 ({cur}): closed-loop mean success {log[-1]['eval_mean_success']:.1f}%", flush=True)
    for k in range(1, rounds + 1):
        tr0 = time.perf_counter()
        beta = (betas[k - 1] if betas and k - 1 < len(betas) else 0.0)
        new = collect_round(cur, k, envs_per_scenario, random_envs, steps, seed=seed, beta=beta, stride=stride,
                            sync_cmd=sync_cmd, workers=workers, verbose=verbose, env_stride=env_stride,
                            record_prev_action=memory)
        rstats = new.pop("stats")
        if save_rounds_data:
            new_parts.append(new)
        if store is not None:
            store.add(new)
            agg = store.view()
        else:
            agg = aggregate(agg, new)
        path = os.path.join(ckpt_dir, f"round{k}.pt")
        if k in old and os.path.exists(path):
            log.append(dict(old[k], resumed=True))
            if verbose:
                print(f"round {k}: resumed {path} (aggregate rebuilt: {agg['obs'].shape[0]:,d} samples)", flush=True)
            del new
            cur = path
            continue
        ws = warm_start
        model, info = train_round(agg, init_path=cur, warm_start=ws, epochs=warm_epochs if ws else epochs,
                                  lr=warm_lr if ws else 2e-3, seed=seed + k, verbose=False, arch=arch,
                                  arch_kw=arch_kw)
        ex = {"dagger_round": k, "beta": beta, "stride": stride, "sync_cmd": sync_cmd, "warm_start": ws,
              "n_samples": int(agg["obs"].shape[0]), "base": base_path, "init_model": init_model}
        if memory:
            ex.update(arch=arch, env_stride=env_stride, arch_kw=arch_kw or {})
        save(model, path, info, ex)
        rec = {"round": k, "model": path, "arch": arch, "beta": beta, "n_samples": int(agg["obs"].shape[0]),
               "n_new": int(new["obs"].shape[0]), "rollout": rstats,
               "rollout_success_pct": float(100 * np.mean(new["ep_outcome"][new["ep_outcome"] > 0] == 1)),
               "val_r2": info["val"]["r2"], "train_time_s": info["train_time_s"], "warm_start": ws}
        del new
        if eval_n > 0:
            r = compare([path], names, n=eval_n, seed=eval_seed, workers=workers)[path]
            e = {s: summarize([r[s]])["success_pct"] for s in names}
            pooled = summarize(list(r.values()))
            rec.update(eval_success=e, eval_mean_success=float(np.mean(list(e.values()))),
                       eval_median_abs_dz_m=pooled["median_abs_dz_m"], eval_near_miss_pct=pooled["near_miss_share_pct"])
        rec["time_s"] = time.perf_counter() - tr0
        log.append(rec)
        if verbose:
            ev = (f"closed-loop mean success {rec['eval_mean_success']:.1f}%  (" +
                  " ".join(f"{s[:6]} {v:.0f}" for s, v in rec["eval_success"].items()) +
                  f")  med|dz| {rec['eval_median_abs_dz_m']:.2f} m") if eval_n > 0 else ""
            print(f"round {k}: {rec['n_samples']:,d} samples, val R2 " +
                  " ".join(f"{v:.3f}" for v in info["val"]["r2"]) + f", trained {info['train_time_s']:.0f}s; {ev}"
                  f"  [{rec['time_s']:.0f}s]", flush=True)
        if log_path:
            with open(log_path, "w") as f:
                json.dump(bc_policy._plain(log), f, indent=1)
        cur = path
        del model
    if out:
        import shutil
        shutil.copyfile(cur, out)
    if save_rounds_data and new_parts:
        rd = new_parts[0]
        for p in new_parts[1:]:
            rd = aggregate(rd, p)
        rd["obs_fields"] = np.array(OBS_VECTOR_FIELDS)
        rd["meta"] = np.array(repr(dict(base=base_path, init_model=init_model, rounds=rounds, stride=stride, arch=arch,
                                        env_stride=env_stride,
                                        envs_per_scenario=envs_per_scenario, random_envs=random_envs, steps=steps,
                                        betas=betas, sync_cmd=sync_cmd, seed=seed)))
        np.savez(save_rounds_data, **rd)
    if verbose:
        print(f"DAgger done in {time.perf_counter() - t_all:.0f}s", flush=True)
    return log
