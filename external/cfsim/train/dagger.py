"""DAgger (Ross et al. 2011) for the fly-to-marker MLP, beta = 0 (after skysim/skysim/dagger.py).

    .venv/bin/python -m train.dagger --rounds 5 [--obs-version 2] [--dir models/fly/v2]

Round-0 size is ``--n0`` x ``--batches0`` expert episodes (default 4096 x 2, seeds 1000, 1001); ``--n`` x
``--batches`` is the size of every DAgger round r >= 1. Files already in ``--dir`` (data/data_r*.npz, round0.npz)
are REUSED (a "reusing ..." line is printed): delete them, or use a fresh ``--dir``, to regenerate. Round-0 data
holds both the v1 features and the integrator features, so a v1 and a v2 run may share it.

Round 0 = BC on expert rollouts (train/collect.py -> models/fly/data/data_r0.npz, train/bc.py -> round0.npz).
Round r >= 1: the round r-1 student flies FlyToTask (n x batches episodes, seeds 2000 + 100 r + b), the expert
labels every visited observation in shadow mode (train/rollout.py), the rows (every 2nd control step) are added to
the aggregate, and a fresh network is trained on everything (same recipe as round 0). After each round the network is
evaluated closed loop on the VALIDATION seed 3000 (never the test seeds), in the full condition and with the
estimator error model off, and logged in models/fly/log.json. Stops early when the student's validation success in
both conditions is >= the expert's. The final network (last round, or best by no-estimator validation success if
``--pick best``) is copied to models/fly/student.npz.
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
from runtime.mlp import MLPPolicy  # noqa: E402
from train import bc, collect  # noqa: E402
from train.eval import evaluate  # noqa: E402

MODEL_DIR = "models/fly"
VAL_SEED = 3000
KEYS = ("success", "crash_rate_episode", "rms_hold_median_m", "ttt_median_s", "diag_success_on_estimate",
        "diag_success_r025", "max_tilt_p99_deg", "sat_hi_mean")


def val(path, n):
    out = {}
    for cond, tk in (("full", {}), ("no_est", {"extras": {"estimator": False}})):
        _, _, s = evaluate(path, [VAL_SEED], n, tk)
        out[cond] = {k: s[k] for k in KEYS}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--batches", type=int, default=1)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--val-n", type=int, default=2048)
    ap.add_argument("--pick", choices=("last", "best"), default="best")
    ap.add_argument("--dir", default=MODEL_DIR)
    ap.add_argument("--n0", type=int, default=4096, help="round-0 expert episodes per batch")
    ap.add_argument("--batches0", type=int, default=2, help="round-0 batches (seeds 1000, 1001, ...)")
    ap.add_argument("--obs-version", type=int, default=1, choices=(1, 2))
    a = ap.parse_args()
    ddir = os.path.join(a.dir, "data")
    os.makedirs(ddir, exist_ok=True)
    log_path = os.path.join(a.dir, "log.json")
    log = {"rounds": [], "config": vars(a)}
    t_start = time.time()
    # ---- round 0
    ov = a.obs_version
    d0 = os.path.join(ddir, "data_r0.npz")
    if not os.path.exists(d0):
        d = collect.collect(a.n0, a.batches0, 1000, a.stride)
        collect.save(d0, d, {"seed0": 1000, "n": a.n0, "batches": a.batches0, "stride": a.stride,
                             "driver": "expert"})
    else:
        print(f"reusing {d0} (delete it to re-collect)", flush=True)
    m0 = os.path.join(a.dir, "round0.npz")
    data_paths = [d0]
    if not os.path.exists(m0):
        obs, lab, epi, dinfo = bc.load_data(data_paths, ov, info=True)
        ex, info = bc.train(obs, lab, epi, epochs=a.epochs, obs_version=ov)
        bc.export(m0, ex, {"round": 0, "data": data_paths, **info}, bc.make_metadata(ex, dinfo))
    else:
        print(f"reusing {m0} (delete it to retrain round 0)", flush=True)
    v_exp = val(None, a.val_n)
    log["expert_val"] = v_exp
    print("expert val:", json.dumps(v_exp), flush=True)
    v = val(m0, a.val_n)
    mse0 = json.loads(str(np.load(m0)["meta"])).get("val_mse_norm")
    log["rounds"].append({"round": 0, "model": m0, "rows": int(np.load(d0)["obs"].shape[0]), "val_mse_norm": mse0,
                          "val": v})
    print("round 0 val:", json.dumps(v), flush=True)
    json.dump(log, open(log_path, "w"), indent=1)
    prev = m0
    for r in range(1, a.rounds + 1):
        t0 = time.time()
        dr = os.path.join(ddir, f"data_r{r}.npz")
        if not os.path.exists(dr):
            pol = MLPPolicy.load(prev, a.n)
            if pol.obs_version != ov:
                raise ValueError(f"{prev} is obs v{pol.obs_version}, this run is v{ov}: use a fresh --dir")
            d = collect.collect(a.n, a.batches, 2000 + 100 * r, a.stride, policy=pol)
            collect.save(dr, d, {"seed0": 2000 + 100 * r, "n": a.n, "batches": a.batches, "stride": a.stride,
                                 "driver": prev})
            roll = d["summary"]
        else:
            print(f"reusing {dr} (delete it to re-collect)", flush=True)
            roll = json.loads(str(np.load(dr)["meta"]))["summary"]
        data_paths.append(dr)
        mr = os.path.join(a.dir, f"round{r}.npz")
        obs, lab, epi, dinfo = bc.load_data(data_paths, ov, info=True)
        ex, info = bc.train(obs, lab, epi, epochs=a.epochs, verbose=False, obs_version=ov)
        bc.export(mr, ex, {"round": r, "data": data_paths, **info}, bc.make_metadata(ex, dinfo))
        rows = int(obs.shape[0])
        del obs, lab, epi
        v = val(mr, a.val_n)
        log["rounds"].append({"round": r, "model": mr, "rows": rows, "rollout": {k: roll[k] for k in KEYS},
                              "val_mse_norm": info["val_mse_norm"], "val": v, "time_s": time.time() - t0})
        json.dump(log, open(log_path, "w"), indent=1)
        print(f"round {r}: rows {rows}, student rollout success {roll['success']:.3f}; val {json.dumps(v)} "
              f"[{time.time() - t0:.0f} s]", flush=True)
        prev = mr
        if all(v[c]["success"] >= v_exp[c]["success"] for c in ("full", "no_est")):
            print("student >= expert on validation in both conditions: stopping early")
            break
    if a.pick == "best":
        best = max(log["rounds"], key=lambda e: (e["val"]["no_est"]["success"], e["val"]["full"]["success"]))
    else:
        best = log["rounds"][-1]
    shutil.copy(best["model"], os.path.join(a.dir, "student.npz"))
    log["final"] = {"picked": best["model"], "rule": a.pick, "total_time_s": time.time() - t_start}
    json.dump(log, open(log_path, "w"), indent=1)
    print(f"student.npz <- {best['model']}")


if __name__ == "__main__":
    main()
