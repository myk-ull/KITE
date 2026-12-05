"""Closed-loop evaluation on HELD-OUT seeds against the pre-registered criteria of plan-mlp.md.

    .venv/bin/python -m train.eval --student models/fly/student.npz [--n 1024 --seeds 900001 900002 900003 900004]

Expert and student fly the same seeds (same drones, parameters, spawns and targets: all drawn at reset). Conditions:
  * ``full``      : FlyToTask defaults (extras="default", randomize=True) - the official criteria 1-4;
  * ``no_est``    : the same with the Flow-deck estimator error model off (extras {"estimator": False}) -
                    DIAGNOSTIC (separates copying error from sensor drift) and Amendment A1(a).
Writes ``models/fly/eval/<policy>_<condition>.npz`` (per-segment + per-episode metrics) and
``models/fly/eval/results.json`` (summaries + criteria table). Test seeds (>= 900000) are never used for training
(collect 1000+, DAgger 2000+100r, validation 3000+).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cfsim.task import summarize  # noqa: E402
from runtime.mlp import MLPPolicy  # noqa: E402
from train.rollout import merge_results, rollout  # noqa: E402

TEST_SEEDS = (900001, 900002, 900003, 900004)
CONDITIONS = {"full": {}, "no_est": {"extras": {"estimator": False}}}


def evaluate(policy_path: str | None, seeds, n: int, task_kwargs: dict | None = None, verbose=False):
    res = []
    for s in seeds:
        pol = None if policy_path is None else MLPPolicy.load(policy_path, n)
        res.append(rollout(n, s, policy=pol, record=False, task_kwargs=task_kwargs, verbose=verbose))
    seg, ep = merge_results(res)
    return seg, ep, summarize(seg, ep)


def paired_gaps(ex_seg: dict, st_seg: dict, B: int = 4000, seed: int = 12345) -> dict:
    """Student - expert per-segment success differences (true position and on own estimate), paired by
    (episode, segment), with an episode-clustered bootstrap 95 % CI (audit-ml M1). NOT a pre-registered criterion."""
    def order(d):
        k = d["episode"].astype(np.int64) * 10 + d["seg_index"].astype(np.int64)
        return np.argsort(k), k
    oe, ke = order(ex_seg)
    os_, ks = order(st_seg)
    if not np.array_equal(ke[oe], ks[os_]):
        raise ValueError("expert and student segment sets differ")
    epi = ex_seg["episode"][oe]
    ids, inv = np.unique(epi, return_inverse=True)
    cnt = np.bincount(inv, minlength=ids.size).astype(float)
    rng = np.random.default_rng(seed)
    out = {}
    for name, f in (("true", "success"), ("on_estimate", "success_est")):
        d = st_seg[f][os_].astype(float) - ex_seg[f][oe].astype(float)
        de = np.bincount(inv, weights=d, minlength=ids.size)
        bs = []
        for _ in range(B):
            k = rng.integers(0, ids.size, ids.size)
            bs.append(de[k].sum() / cnt[k].sum())
        out[name] = {"diff_pp": 100 * float(d.mean()), "ci95_pp": [100 * float(np.percentile(bs, 2.5)),
                                                                    100 * float(np.percentile(bs, 97.5))],
                     "expert": float(ex_seg[f].mean()), "student": float(st_seg[f].mean())}
    hz = []
    for lo, hi in ((0.3, 0.8), (0.8, 1.3), (1.3, 1.7), (1.7, 2.01)):
        m = (ex_seg["target_z"][oe] >= lo) & (ex_seg["target_z"][oe] < hi)
        hz.append({"z": f"{lo}-{min(hi, 2.0)}", "n": int(m.sum()),
                   "true_exp": float(ex_seg["success"][oe][m].mean()), "true_stu": float(st_seg["success"][os_][m].mean()),
                   "est_exp": float(ex_seg["success_est"][oe][m].mean()),
                   "est_stu": float(st_seg["success_est"][os_][m].mean())})
    out["by_target_height"] = hz
    return out


def criteria(ex: dict, st: dict) -> dict:
    """Criteria 1-4 (plan-mlp.md) from expert / student summaries of one condition."""
    c = {}
    c["1_expert_success_ge_0.95"] = {"value": ex["success"], "threshold": 0.95, "pass": ex["success"] >= 0.95}
    thr2 = ex["success"] - 0.05
    c["2_student_success_ge_expert_minus_5pp"] = {"value": st["success"], "threshold": thr2,
                                                  "pass": st["success"] >= thr2}
    thr3 = ex["crash_rate_episode"] + 0.01
    c["3_student_crash_le_expert_plus_1pp"] = {"value": st["crash_rate_episode"], "threshold": thr3,
                                               "pass": st["crash_rate_episode"] <= thr3}
    thr4a = 1.5 * ex["rms_hold_median_m"]
    c["4a_student_hover_rms_le_1.5x_expert"] = {"value": st["rms_hold_median_m"], "threshold": thr4a,
                                                "pass": st["rms_hold_median_m"] <= thr4a}
    thr4b = 1.2 * ex["ttt_median_s"]
    c["4b_student_median_ttt_le_1.2x_expert"] = {"value": st["ttt_median_s"], "threshold": thr4b,
                                                 "pass": st["ttt_median_s"] <= thr4b}
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", default="models/fly/student.npz")
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(TEST_SEEDS))
    ap.add_argument("--out", default="models/fly/eval")
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    a = ap.parse_args()
    if any(s < 900000 for s in a.seeds):
        print("WARNING: seeds < 900000 are not the held-out test seeds")
    os.makedirs(a.out, exist_ok=True)
    from runtime.mlp import MLPPolicy as _P
    out = {"seeds": a.seeds, "n_per_seed": a.n, "student": a.student,
           "student_metadata": _P.load(a.student).metadata, "conditions": {}}
    for cond in a.conditions:
        tk = CONDITIONS[cond]
        sums, segs = {}, {}
        for name, path in (("expert", None), ("student", a.student)):
            seg, ep, s = evaluate(path, a.seeds, a.n, tk, verbose=True)
            segs[name] = seg
            np.savez(os.path.join(a.out, f"{name}_{cond}.npz"), **{f"seg_{k}": v for k, v in seg.items()},
                     **{f"ep_{k}": v for k, v in ep.items()})
            sums[name] = s
            print(f"[{cond}] {name}: " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                                     for k, v in s.items()}), flush=True)
        crit = criteria(sums["expert"], sums["student"])
        a1 = {}
        if cond == "no_est":
            a1["A1a_expert_true_success_no_estimator_ge_0.95"] = {
                "value": sums["expert"]["success"], "threshold": 0.95, "pass": sums["expert"]["success"] >= 0.95}
        else:
            v = sums["expert"]["diag_success_on_estimate"]
            a1["A1b_expert_success_on_estimate_full_ge_0.95"] = {"value": v, "threshold": 0.95, "pass": v >= 0.95}
        gaps = paired_gaps(segs["expert"], segs["student"])
        for k in ("true", "on_estimate"):
            g = gaps[k]
            print(f"  [{cond}] paired student - expert ({k}): {g['diff_pp']:+.2f} pp, 95 % CI "
                  f"[{g['ci95_pp'][0]:+.2f}, {g['ci95_pp'][1]:+.2f}] (episode-clustered bootstrap; diagnostic)")
        out["conditions"][cond] = {"summary": sums, "criteria": crit, "amendment_A1": a1, "paired_diagnostic": gaps}
        for k, v in {**crit, **a1}.items():
            print(f"  [{cond}] {k}: {v['value']:.4f} vs {v['threshold']:.4f} -> {'PASS' if v['pass'] else 'FAIL'}")
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump(out, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"wrote {a.out}/results.json")


if __name__ == "__main__":
    main()
