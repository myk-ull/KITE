"""Round-0 data: the expert flies FlyToTask, every visited observation is labelled with its own command.

    .venv/bin/python -m train.collect --n 4096 --batches 2 --seed0 1000 --out models/fly/data/data_r0.npz

The file holds the v1 features (``obs``, 19) and the expert integral terms (``integ``, 4; obs v2 = concatenation),
labels, executed actions, episode ids, step index and a JSON ``meta`` (rollout summary, sample age, env settings).

Training seeds start at 1000 (DAgger rounds: 2000 + 100 r, validation 3000); held-out test seeds are >= 900000
(train/eval.py) and are never used here.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train.rollout import merge_results, rollout  # noqa: E402
from cfsim.task import summarize  # noqa: E402


def collect(n: int, batches: int, seed0: int, stride: int = 2, policy=None, verbose=True) -> dict:
    res = [rollout(n, seed0 + b, policy=policy, stride=stride, verbose=verbose) for b in range(batches)]
    off = 0
    data = {k: [] for k in ("obs", "integ", "label", "exec", "episode", "t")}
    for r in res:
        for k in data:
            v = r[k]
            data[k].append(v + off if k == "episode" else v)
        off += n
    data = {k: np.concatenate(v) for k, v in data.items()}
    seg, ep = merge_results(res)
    data["summary"] = summarize(seg, ep)
    w = np.array([r["sample_age_ms"]["n"] for r in res], float)
    data["sample_age_ms"] = {q: float(np.average([r["sample_age_ms"][q] for r in res], weights=w))
                             for q in ("p50", "p95", "mean")}
    data["env"] = res[0]["env"]
    return data


def save(path: str, data: dict, extra: dict | None = None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    meta = json.dumps({"summary": data["summary"], "sample_age_ms": data.get("sample_age_ms"),
                       "env": data.get("env"), **(extra or {})})
    np.savez(path, obs=data["obs"], integ=data["integ"], label=data["label"], exec=data["exec"],
             episode=data["episode"], t=data["t"], meta=np.array(meta))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--batches", type=int, default=2)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--out", default="models/fly/data/data_r0.npz")
    a = ap.parse_args()
    d = collect(a.n, a.batches, a.seed0, a.stride)
    save(a.out, d, {"seed0": a.seed0, "n": a.n, "batches": a.batches, "stride": a.stride, "driver": "expert"})
    print(f"{a.out}: {d['obs'].shape[0]} rows; expert success {d['summary']['success']:.3f}")


if __name__ == "__main__":
    main()
