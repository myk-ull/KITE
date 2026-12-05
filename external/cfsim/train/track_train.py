"""MLP #2 "track" training: teacher data -> BC -> DAgger (beta 0), warm-started from MLP #1 or from scratch.

    .venv/bin/python -m train.track_train --init warm    --dir models/track/warm
    .venv/bin/python -m train.track_train --init scratch --dir models/track/scratch --data0 models/track/warm/data/data_r0.npz

Protocol (pre-registered in plan-track.md "Pre-registration"): round 0 = TrackingExpert flies TrackTask (seeds 1000,
1001, 4096 episodes each, train replay bank), BC; round r = the round r-1 student flies (seed 2000 + 100 r, 4096
episodes), the teacher labels every visited observation, all rows aggregated, the network retrained (30 epochs,
train/bc.py recipe). ``--init warm``: every round starts from ``runtime.mlp.warm_start_v3(models/fly/student.npz)``
(MLP #1's weights and the obs mean/std of its 23 inputs; mean/std of the 3 marker-velocity inputs from the round's
data); ``--init scratch``: random init and data statistics (MLP #1's recipe). After every round the network flies the
VALIDATION seed 3000 (2048 episodes, validation bank), full condition and estimator off (diagnostic); the round pick
uses the full condition only (lowest mean tracking error by estimate among rounds with crash <= teacher + 1 pp and
jump-type on-estimate success >= teacher - 5 pp). Files in ``--dir``: data/data_r*.npz (bulky, untracked),
round*.npz, student.npz (the pick), log.json (learning curve). Existing data/round files are reused.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cfsim.track_task import MAX_TARGET_SPEED  # noqa: E402
from runtime.mlp import MLPPolicy, file_sha256, warm_start_v3  # noqa: E402
from train import bc, track_bank  # noqa: E402
from train.rollout import merge_results  # noqa: E402
from train.track_rollout import merge_track, rollout_track  # noqa: E402
from cfsim.track_task import flyto_summary, summarize_track  # noqa: E402

MLP1 = "models/fly/student.npz"
VAL_SEED = 3000
CONDITIONS = {"full": {}, "no_est": {"extras": {"estimator": False}}}


def collect(n, seeds, bank, policy=None, stride=2):
    res = [rollout_track(n, s, policy=policy, stride=stride, bank=bank, verbose=True) for s in seeds]
    data, off = {k: [] for k in ("obs", "integ", "tvel", "label", "exec", "episode", "t")}, 0
    for r in res:
        for k in data:
            data[k].append(r[k] + off if k == "episode" else r[k])
        off += n
    data = {k: np.concatenate(v) for k, v in data.items()}
    tr = merge_track(res)
    data["track_summary"] = summarize_track(tr)
    w = np.array([r["sample_age_ms"]["n"] for r in res], float)
    data["sample_age_ms"] = {q: float(np.average([r["sample_age_ms"][q] for r in res], weights=w))
                             for q in ("p50", "p95", "mean")}
    data["env"] = res[0]["env"]
    return data


def save(path, data, extra):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    meta = json.dumps({"track_summary": data["track_summary"], "sample_age_ms": data["sample_age_ms"],
                       "env": data["env"], **extra})
    np.savez(path, **{k: data[k] for k in ("obs", "integ", "tvel", "label", "exec", "episode", "t")},
             meta=np.array(meta))


def load_data(paths):
    """-> obs v3 (M, 26), labels, episode ids, info {sample_age_ms, env}."""
    obs, lab, epi, ages, envs, off = [], [], [], [], [], 0
    for p in paths:
        with np.load(p) as d:
            obs.append(np.concatenate([d["obs"], d["integ"], d["tvel"]], axis=1))
            lab.append(d["label"])
            epi.append(d["episode"] + off)
            off += int(d["episode"].max()) + 1
            m = json.loads(str(d["meta"]))
        ages.append((m["sample_age_ms"], obs[-1].shape[0]))
        envs.append(m["env"])
    if any(e != envs[0] for e in envs):
        raise ValueError(f"data files come from different env settings: {envs}")
    w = np.array([k for _, k in ages], float)
    age = {q: float(np.average([a[q] for a, _ in ages], weights=w)) for q in ("p50", "p95")}
    return np.concatenate(obs), np.concatenate(lab), np.concatenate(epi), {"sample_age_ms": age, "env": envs[0]}


def evaluate(policy_path, seeds, n, bank, task_kwargs=None, verbose=False, keep=False):
    """policy_path None = the teacher. -> (track summary, flyto summary of the jump episodes, raw)."""
    res = []
    for s in seeds:
        pol = None if policy_path is None else MLPPolicy.load(policy_path, n)
        res.append(rollout_track(n, s, policy=pol, record=False, bank=bank, task_kwargs=task_kwargs,
                                 verbose=verbose))
    tr = merge_track(res)
    seg, ep = merge_results(res)
    fs = flyto_summary(seg, ep) if (ep["path_type"] == 5).any() else None
    ts = summarize_track(tr)
    ts["crash_rate_all_types"] = float(tr["crash"].mean())
    return ts, fs, ({"track": tr, "seg": seg, "ep": ep} if keep else None)


def val(path, n, bank):
    out = {}
    for cond, tk in CONDITIONS.items():
        ts, fs, _ = evaluate(path, [VAL_SEED], n, bank, tk)
        out[cond] = {"err_est": ts["err_est_mean_m"], "err_true": ts["err_true_mean_m"],
                     "crash": ts["crash_rate_all_types"],
                     "per_type_err_est": {k: v["err_est_mean_m"] for k, v in ts["per_type"].items()},
                     "jump_success_est": fs["diag_success_on_estimate"], "jump_success_true": fs["success"]}
    return out


def track_metadata(ex, dinfo, warm: bool):
    md = bc.make_metadata(ex, dinfo)
    md.update(obs_version=3, task="track", max_target_speed=MAX_TARGET_SPEED,
              warm_start_from=file_sha256(MLP1) if warm else None, teacher="TrackingExpert")
    return md


def train_round(paths, warm, epochs, meta):
    obs, lab, epi, dinfo = load_data(paths)
    init = None
    if warm:
        tv = obs[:, 23:26].astype(np.float64)
        init = warm_start_v3(MLP1, tv.mean(0), np.maximum(tv.std(0), 1e-3))
    ex, info = bc.train(obs, lab, epi, epochs=epochs, verbose=False, obs_version=3, init=init)
    rows = int(obs.shape[0])
    del obs, lab, epi
    return ex, {**meta, **info, "rows": rows, "init": "warm (MLP #1)" if warm else "scratch"}, dinfo


def pick_round(rounds, v_exp):
    ok = [r for r in rounds if r["round"] >= 0 and r["val"]["full"]["crash"] <= v_exp["full"]["crash"] + 0.01
          and r["val"]["full"]["jump_success_est"] >= v_exp["full"]["jump_success_est"] - 0.05]
    pool = ok or [r for r in rounds if r["round"] >= 0]
    return min(pool, key=lambda r: r["val"]["full"]["err_est"]), bool(ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", choices=("warm", "scratch"), required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--n0", type=int, default=4096)
    ap.add_argument("--seeds0", type=int, nargs="+", default=[1000, 1001])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--val-n", type=int, default=2048)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--data0", default=None, help="reuse this round-0 data file (hard-linked into --dir/data)")
    a = ap.parse_args()
    warm = a.init == "warm"
    ddir = os.path.join(a.dir, "data")
    os.makedirs(ddir, exist_ok=True)
    log_path = os.path.join(a.dir, "log.json")
    log = {"config": vars(a), "rounds": []}
    t_start = time.time()
    bank_tr, bank_val = track_bank.load("train"), track_bank.load("val")
    log["banks"] = {"train": bank_tr["meta"], "val": bank_val["meta"]}
    d0 = os.path.join(ddir, "data_r0.npz")
    if a.data0 and not os.path.exists(d0):
        os.link(a.data0, d0)
    if not os.path.exists(d0):
        d = collect(a.n0, a.seeds0, bank_tr, stride=a.stride)
        save(d0, d, {"seeds": a.seeds0, "n": a.n0, "stride": a.stride, "driver": "TrackingExpert"})
    else:
        print(f"reusing {d0}", flush=True)
    v_exp = val(None, a.val_n, bank_val)
    log["teacher_val"] = v_exp
    print("teacher val:", json.dumps(v_exp), flush=True)
    if warm:   # round -1: the warm start itself (= MLP #1's behaviour for a still marker only; its shadow is a
               # TrackingExpert, so with a moving marker its integrator features and actions differ from MLP #1's)
        obs, _, _, _ = load_data([d0])
        tv = obs[:, 23:26].astype(np.float64)
        p = warm_start_v3(MLP1, tv.mean(0), np.maximum(tv.std(0), 1e-3))
        del obs
        mw = os.path.join(a.dir, "warm_init.npz")
        np.savez(mw, **p)
        v = val(mw, a.val_n, bank_val)
        log["rounds"].append({"round": -1, "model": mw, "val": v, "note": "warm start before training (= MLP #1 for a still marker only)"})
        print("warm init val:", json.dumps(v), flush=True)
    data_paths = [d0]
    prev = None
    for r in range(0, a.rounds + 1):
        t0 = time.time()
        roll = None
        if r > 0:
            dr = os.path.join(ddir, f"data_r{r}.npz")
            if not os.path.exists(dr):
                pol = MLPPolicy.load(prev, a.n)
                d = collect(a.n, [2000 + 100 * r], bank_tr, policy=pol, stride=a.stride)
                save(dr, d, {"seeds": [2000 + 100 * r], "n": a.n, "stride": a.stride, "driver": prev})
                roll = d["track_summary"]
            else:
                print(f"reusing {dr}", flush=True)
                roll = json.loads(str(np.load(dr)["meta"]))["track_summary"]
            data_paths.append(dr)
        mr = os.path.join(a.dir, f"round{r}.npz")
        if not os.path.exists(mr):
            ex, info, dinfo = train_round(data_paths, warm, a.epochs, {"round": r, "data": data_paths})
            bc.export(mr, ex, info, track_metadata(ex, dinfo, warm))
            rows, vmse, vmse0 = info["rows"], info["val_mse_norm"], info.get("val_mse_init")
        else:
            print(f"reusing {mr}", flush=True)
            mi = json.loads(str(np.load(mr)["meta"]))
            rows, vmse, vmse0 = mi.get("rows"), mi.get("val_mse_norm"), mi.get("val_mse_init")
        v = val(mr, a.val_n, bank_val)
        ent = {"round": r, "model": mr, "rows": rows, "val_mse_norm": vmse, "val_mse_init": vmse0, "val": v,
               "time_s": time.time() - t0}
        if roll is not None:
            ent["rollout"] = {"err_est": roll["err_est_mean_m"], "crash": roll["crash_rate"]}
        log["rounds"].append(ent)
        json.dump(log, open(log_path, "w"), indent=1)
        print(f"round {r}: rows {rows}; val {json.dumps(v)} [{time.time() - t0:.0f} s]", flush=True)
        prev = mr
    best, qualified = pick_round(log["rounds"], v_exp)
    shutil.copy(best["model"], os.path.join(a.dir, "student.npz"))
    log["final"] = {"picked": best["model"], "qualified": qualified, "total_time_s": time.time() - t_start,
                    "rule": "lowest val err_est (full) among rounds with crash <= teacher + 1 pp and jump on-estimate "
                            "success >= teacher - 5 pp"}
    json.dump(log, open(log_path, "w"), indent=1)
    print(f"student.npz <- {best['model']}", flush=True)


if __name__ == "__main__":
    main()
