"""Held-out evaluation of MLP #2 "track" against the pre-registered criteria T1-T5 (plan-track.md "Pre-registration").

    .venv/bin/python -m train.track_eval                       # T1-T4 + reported metrics -> models/track/eval/
    .venv/bin/python -m compare.xsim_track --policies models/track/student.npz models/track/student_scratch.npz \
        models/fly/student.npz                                  # T5 (run first or after; picked up if present)

Policies: teacher (TrackingExpert), MLP #2 = models/track/student.npz (warm-started), the from-scratch control
models/track/student_scratch.npz, MLP #1 = models/fly/student.npz (the "before" number; given the (N, 6) marker it
uses the position only). Same seeds for every policy (paths, drones and spawns are drawn at reset, independent of the
policy), so the comparisons are paired.
  * moving-marker test: TrackTask seeds 910001-910004 x 1024 (all 5 path types, test replay bank), full condition
    (T1, T2, T3) and estimator off (reported);
  * MLP #1's fixed-marker test (T4): train/eval.py's FlyToTask seeds 900001-900004 x 1024, full (T4) and estimator
    off (reported);
  * stretch test (reported): TrackTask types (4,) with replays at FULL speed, seed 920001 x 1024, test bank.
Writes models/track/eval/results.json, per-episode records models/track/eval/<policy>_<test>.npz, and
models/track/eval_stdout.txt (via the caller's redirect).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from runtime.mlp import MLPPolicy  # noqa: E402
from train import eval as fly_eval  # noqa: E402
from train import track_bank  # noqa: E402
from train.track_train import evaluate  # noqa: E402

TEST_SEEDS = (910001, 910002, 910003, 910004)
STRETCH_SEED = 920001
POLICIES = {"teacher": None, "mlp2": "models/track/student.npz", "mlp2_scratch": "models/track/student_scratch.npz",
            "mlp1": "models/fly/student.npz"}
CONDITIONS = {"full": {}, "no_est": {"extras": {"estimator": False}}}
XSIM = "compare/out/xsim_track/results.json"


def paired_err_diff(a: dict, b: dict, key="err_est", B=4000, seed=12345) -> dict:
    """mean(b - a) of per-episode errors over moving episodes where neither crashed; episode bootstrap 95 % CI."""
    ia, ib = np.argsort(a["episode"]), np.argsort(b["episode"])
    if not np.array_equal(a["episode"][ia], b["episode"][ib]):
        raise ValueError("episode sets differ")
    m = (a["path_type"][ia] != 5) & ~a["crash"][ia].astype(bool) & ~b["crash"][ib].astype(bool)
    d = b[key][ib][m] - a[key][ia][m]
    d = d[np.isfinite(d)]
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, d.size, d.size)].mean() for _ in range(B)]
    ra = b[key][ib][m].mean() / a[key][ia][m].mean()
    rb = []
    aa, bb = a[key][ia][m], b[key][ib][m]
    for _ in range(1000):
        k = rng.integers(0, aa.size, aa.size)
        rb.append(bb[k].mean() / aa[k].mean())
    return {"diff_m": float(d.mean()), "ci95_m": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "ratio": float(ra), "ratio_ci95": [float(np.percentile(rb, 2.5)), float(np.percentile(rb, 97.5))],
            "n": int(d.size)}


def _round(o):
    if isinstance(o, dict):
        return {k: _round(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_round(v) for v in o]
    if isinstance(o, float):
        return round(o, 6)
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--out", default="models/track/eval")
    ap.add_argument("--skip", nargs="*", default=[], help="parts to skip: moving t4 stretch")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    bank = track_bank.load("test")
    res = {"seeds": {"moving": list(TEST_SEEDS), "t4": list(fly_eval.TEST_SEEDS), "stretch": STRETCH_SEED},
           "n_per_seed": a.n, "policies": POLICIES, "replay_bank": bank["meta"],
           "metadata": {k: MLPPolicy.load(p).metadata for k, p in POLICIES.items() if p}}
    path_res = os.path.join(a.out, "results.json")
    if os.path.exists(path_res):
        old = json.load(open(path_res))
        for k in ("moving", "t4", "stretch"):
            if k in old and k in a.skip:
                res[k] = old[k]
    raw = {}
    if "moving" not in a.skip:
        res["moving"] = {}
        for cond, tk in CONDITIONS.items():
            res["moving"][cond] = {}
            for name, path in POLICIES.items():
                ts, fs, r = evaluate(path, TEST_SEEDS, a.n, bank, tk, keep=True)
                raw[(cond, name)] = r["track"]
                np.savez_compressed(os.path.join(a.out, f"{name}_moving_{cond}.npz"), **r["track"])
                res["moving"][cond][name] = {"track": ts, "jump_flyto": fs}
                print(f"[moving {cond}] {name}: err_est {ts['err_est_mean_m']:.4f} err_true {ts['err_true_mean_m']:.4f} "
                      f"crash(all types) {ts['crash_rate_all_types']:.4f}; per type " +
                      json.dumps({k: round(v['err_est_mean_m'], 4) for k, v in ts['per_type'].items()}), flush=True)
            res["moving"][cond]["paired_vs_teacher"] = {
                n: {"err_est": paired_err_diff(raw[(cond, "teacher")], raw[(cond, n)], "err_est"),
                    "err_true": paired_err_diff(raw[(cond, "teacher")], raw[(cond, n)], "err_true")}
                for n in ("mlp2", "mlp2_scratch", "mlp1")}
    if "t4" not in a.skip:
        res["t4"] = {}
        for cond, tk in fly_eval.CONDITIONS.items():
            res["t4"][cond] = {}
            segs = {}
            for name in ("mlp1", "mlp2", "mlp2_scratch"):
                seg, ep, s = fly_eval.evaluate(POLICIES[name], fly_eval.TEST_SEEDS, a.n, tk)
                segs[name] = seg
                res["t4"][cond][name] = s
                print(f"[t4 {cond}] {name}: success {s['success']:.4f} on estimate {s['diag_success_on_estimate']:.4f} "
                      f"crash {s['crash_rate_episode']:.4f}", flush=True)
            res["t4"][cond]["paired_vs_mlp1"] = {n: fly_eval.paired_gaps(segs["mlp1"], segs[n])
                                                 for n in ("mlp2", "mlp2_scratch")}
    if "stretch" not in a.skip:
        res["stretch"] = {}
        for name, path in POLICIES.items():
            ts, _, r = evaluate(path, [STRETCH_SEED], a.n, bank, {"types": (4,), "replay_full_speed": True},
                                keep=True)
            np.savez_compressed(os.path.join(a.out, f"{name}_stretch.npz"), **r["track"])
            res["stretch"][name] = ts
            print(f"[stretch] {name}: err_est {ts['err_est_mean_m']:.4f} err_true {ts['err_true_mean_m']:.4f} "
                  f"crash {ts['crash_rate']:.4f}", flush=True)
    # ---- criteria
    crit = {}
    if "moving" in res:
        f = res["moving"]["full"]
        te, me = f["teacher"]["track"], f["mlp2"]["track"]
        crit["T1_teacher_err_est_le_0.10"] = {"value": te["err_est_mean_m"], "threshold": 0.10,
                                              "pass": te["err_est_mean_m"] <= 0.10}
        thr2 = min(0.10, 1.2 * te["err_est_mean_m"])
        crit["T2_mlp2_err_est_le_0.10_and_1.2x_teacher"] = {"value": me["err_est_mean_m"], "threshold": thr2,
                                                            "pass": me["err_est_mean_m"] <= thr2}
        thr3 = te["crash_rate_all_types"] + 0.01
        crit["T3_mlp2_crash_le_teacher_plus_1pp"] = {"value": me["crash_rate_all_types"], "threshold": thr3,
                                                     "pass": me["crash_rate_all_types"] <= thr3}
        sc = f["mlp2_scratch"]["track"]
        res["control_scratch_criteria"] = {
            "T2": {"value": sc["err_est_mean_m"], "threshold": thr2, "pass": sc["err_est_mean_m"] <= thr2},
            "T3": {"value": sc["crash_rate_all_types"], "threshold": thr3, "pass": sc["crash_rate_all_types"] <= thr3}}
    if "t4" in res:
        t4 = res["t4"]["full"]
        m1, m2 = t4["mlp1"], t4["mlp2"]
        ok_t = m2["success"] >= m1["success"] - 0.05
        ok_e = m2["diag_success_on_estimate"] >= m1["diag_success_on_estimate"] - 0.05
        crit["T4_fixed_marker_within_5pp_of_mlp1"] = {
            "value": {"success_true": m2["success"], "success_est": m2["diag_success_on_estimate"]},
            "threshold": {"success_true": m1["success"] - 0.05, "success_est": m1["diag_success_on_estimate"] - 0.05},
            "pass": bool(ok_t and ok_e)}
        s3 = t4["mlp2_scratch"]
        res.setdefault("control_scratch_criteria", {})["T4"] = {
            "value": {"success_true": s3["success"], "success_est": s3["diag_success_on_estimate"]},
            "pass": bool(s3["success"] >= m1["success"] - 0.05
                         and s3["diag_success_on_estimate"] >= m1["diag_success_on_estimate"] - 0.05)}
    if os.path.exists(XSIM):
        x = json.load(open(XSIM))
        crit["T5_cross_sim"] = {"rows": x["T5"]["rows"], "pass": x["T5"]["pass"], "source": XSIM}
        res["xsim_track"] = {"results": [{k: v for k, v in r.items() if k != "meta"} for r in x["results"]],
                             "date": x["date"], "n_cases": x["n_cases"]}
    res["criteria"] = crit
    for name in ("warm", "scratch"):
        lp = f"models/track/{name}/log.json"
        if os.path.exists(lp):
            lg = json.load(open(lp))
            res.setdefault("learning_curves", {})[name] = {
                "teacher_val": lg.get("teacher_val", {}).get("full", {}).get("err_est"),
                "rounds": [{"round": r["round"], "rows": r.get("rows"), "val_err_est": r["val"]["full"]["err_est"],
                            "val_err_est_no_est": r["val"]["no_est"]["err_est"], "val_crash": r["val"]["full"]["crash"],
                            "val_jump_success_est": r["val"]["full"]["jump_success_est"],
                            "val_mse_init": r.get("val_mse_init"), "val_mse_norm": r.get("val_mse_norm")}
                           for r in lg["rounds"]], "picked": lg.get("final", {}).get("picked")}
    with open(path_res, "w") as fh:
        json.dump(_round(res), fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    for k, v in crit.items():
        print(f"{k}: {json.dumps(_round(v.get('value')))} vs {json.dumps(_round(v.get('threshold')))} -> "
              f"{'PASS' if v['pass'] else 'FAIL'}")
    print(f"wrote {path_res}")


if __name__ == "__main__":
    main()
