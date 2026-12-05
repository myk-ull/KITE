"""audit-ml: recompute criteria 1-4 from the saved per-segment eval data and give paired, episode-clustered CIs.

    .venv/bin/python audit/ml_recompute_criteria.py

Reads models/fly/eval/{expert,student}_{full,no_est}.npz (written by train/eval.py). Independent of train/eval.py:
the criteria are recomputed from the raw per-segment / per-episode arrays, not from results.json.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EV = os.path.join(ROOT, "models/fly/eval")
B = 4000
rng = np.random.default_rng(12345)


def load(name):
    z = np.load(os.path.join(EV, name + ".npz"))
    seg = {k[4:]: z[k] for k in z.files if k.startswith("seg_")}
    ep = {k[3:]: z[k] for k in z.files if k.startswith("ep_")}
    return seg, ep


def key(seg):
    return seg["episode"].astype(np.int64) * 10 + seg["seg_index"].astype(np.int64)


def align(a, b):
    ka, kb = key(a), key(b)
    assert len(set(ka)) == ka.size and len(set(kb)) == kb.size
    oa, ob = np.argsort(ka), np.argsort(kb)
    assert np.array_equal(ka[oa], kb[ob]), "segment sets differ"
    a = {k: v[oa] for k, v in a.items()}
    b = {k: v[ob] for k, v in b.items()}
    for f in ("drone", "n_targets", "spawn_air", "length_s", "target_z"):
        assert np.allclose(a[f], b[f], equal_nan=True), f"paired field {f} differs"
    return a, b


def nanmed(x):
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else float("nan")


def crit(ex_seg, ex_ep, st_seg, st_ep):
    e_s, s_s = ex_seg["success"].mean(), st_seg["success"].mean()
    e_c, s_c = ex_ep["crash"].mean(), st_ep["crash"].mean()
    e_r, s_r = nanmed(ex_seg["rms_hold"]), nanmed(st_seg["rms_hold"])
    e_t, s_t = nanmed(ex_seg["time_to_target"]), nanmed(st_seg["time_to_target"])
    return dict(exp_success=e_s, stu_success=s_s, c1=e_s >= 0.95, c2=s_s >= e_s - 0.05,
                exp_crash=e_c, stu_crash=s_c, c3=s_c <= e_c + 0.01,
                exp_rms=e_r, stu_rms=s_r, c4a=s_r <= 1.5 * e_r, exp_ttt=e_t, stu_ttt=s_t, c4b=s_t <= 1.2 * e_t,
                exp_rms_mean=float(np.nanmean(ex_seg["rms_hold"])), stu_rms_mean=float(np.nanmean(st_seg["rms_hold"])),
                exp_est=ex_seg["success_est"].mean(), stu_est=st_seg["success_est"].mean())


def cluster_boot(ex, st, ex_ep, st_ep):
    """Episode-clustered paired bootstrap of student - expert differences."""
    epi = ex["episode"]
    ids, inv = np.unique(epi, return_inverse=True)
    n = ids.size
    # per-episode sums for success / on-estimate
    def sums(x):
        return np.bincount(inv, weights=x.astype(float), minlength=n)
    cnt = np.bincount(inv, minlength=n).astype(float)
    ds = sums(st["success"]) - sums(ex["success"])
    de = sums(st["success_est"]) - sums(ex["success_est"])
    # episode arrays aligned by episode id
    oe, os_ = np.argsort(ex_ep["episode"]), np.argsort(st_ep["episode"])
    assert np.array_equal(ex_ep["episode"][oe], ids) and np.array_equal(st_ep["episode"][os_], ids)
    dc = st_ep["crash"][os_].astype(float) - ex_ep["crash"][oe].astype(float)
    out = {"succ": [], "est": [], "crash": [], "rms_ratio": [], "ttt_ratio": []}
    seg_by_ep = np.argsort(inv, kind="stable")
    starts = np.concatenate([[0], np.cumsum(cnt.astype(int))])
    for _ in range(B):
        k = rng.integers(0, n, n)
        c = cnt[k].sum()
        out["succ"].append(ds[k].sum() / c)
        out["est"].append(de[k].sum() / c)
        out["crash"].append(dc[k].mean())
        rows = np.concatenate([seg_by_ep[starts[i]:starts[i + 1]] for i in k[:600]])  # subsample for medians
        out["rms_ratio"].append(nanmed(st["rms_hold"][rows]) / nanmed(ex["rms_hold"][rows]))
        out["ttt_ratio"].append(nanmed(st["time_to_target"][rows]) / nanmed(ex["time_to_target"][rows]))
    ci = {k: (float(np.mean(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in out.items()}
    # naive iid paired SE for comparison with the docs' "+-"
    d = st["success"].astype(float) - ex["success"].astype(float)
    ci["succ_naive_se"] = float(d.std(ddof=1) / np.sqrt(d.size))
    de_ = st["success_est"].astype(float) - ex["success_est"].astype(float)
    ci["est_naive_se"] = float(de_.std(ddof=1) / np.sqrt(de_.size))
    ci["discordant_succ"] = float(np.mean(st["success"] != ex["success"]))
    return ci


def height_table(ex, st):
    rows = []
    for lo, hi in ((0.3, 0.8), (0.8, 1.3), (1.3, 1.7), (1.7, 2.01)):
        m = (ex["target_z"] >= lo) & (ex["target_z"] < hi)
        rows.append(dict(bin=f"{lo}-{hi}", n=int(m.sum()), exp=float(ex["success"][m].mean()),
                         stu=float(st["success"][m].mean()), exp_est=float(ex["success_est"][m].mean()),
                         stu_est=float(st["success_est"][m].mean()), floor=float(ex["est_ok"][m].mean())))
    return rows


def main():
    res = {}
    for cond in ("full", "no_est"):
        es, ee = load(f"expert_{cond}")
        ss, se = load(f"student_{cond}")
        es, ss = align(es, ss)
        c = crit(es, ee, ss, se)
        ci = cluster_boot(es, ss, ee, se)
        res[cond] = {"criteria": c, "ci": ci, "height": height_table(es, ss),
                     "est_ok_agree": float(np.mean(es["est_ok"] == ss["est_ok"]))}
    print(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    sys.exit(main())
