"""audit-ml: reproducibility checks for the fly-to-target pipeline (short; no full retrain of all rounds).

    .venv/bin/python audit/ml_repro.py [--out <scratch dir>]

1. Data: re-collect the first expert batch (seed 1000, n 4096, stride 2) and compare with models/fly/data/data_r0.npz.
2. Training: retrain round 0 from data_r0.npz with the dagger recipe (30 epochs, seed 0) and compare the weights and
   the closed-loop validation (seed 3000, 2048 episodes, estimator off) with models/fly/round0.npz / log.json.
3. Test-set evaluation: re-run the expert + student.npz on test seed 900001 (1024 episodes, full condition) and compare
   with the stored per-segment arrays in models/fly/eval/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from runtime.mlp import MLPPolicy  # noqa: E402
from train import bc  # noqa: E402
from train.eval import evaluate  # noqa: E402
from train.rollout import rollout  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.environ.get("TMPDIR", "/tmp"))
    ap.add_argument("--skip-train", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    # 1. data
    z = np.load(os.path.join(ROOT, "models/fly/data/data_r0.npz"))
    r = rollout(4096, 1000, stride=2)
    m = r["obs"].shape[0]
    same_obs = np.array_equal(r["obs"], z["obs"][:m])
    same_lab = np.array_equal(r["label"], z["label"][:m])
    print(f"[1] re-collected seed 1000: {m} rows; identical obs {same_obs}, labels {same_lab}; "
          f"max|d obs| {np.abs(r['obs'] - z['obs'][:m]).max():.3g}  [{time.time() - t0:.0f} s]")
    # 3. test eval, seed 900001
    for name, path in (("expert", None), ("student", os.path.join(ROOT, "models/fly/student.npz"))):
        seg, ep, s = evaluate(path, [900001], 1024)
        ref = np.load(os.path.join(ROOT, f"models/fly/eval/{name}_full.npz"))
        k = seg["success"].size
        uid = np.unique(ref["ep_episode"])[:1024]
        sel = np.isin(ref["seg_episode"], uid)
        print(f"[3] {name} seed 900001: success {s['success']:.4f} (stored, same seed: "
              f"{ref['seg_success'][sel].mean():.4f}); n seg {k} vs {sel.sum()}  [{time.time() - t0:.0f} s]")
    if a.skip_train:
        return
    # 2. retrain round 0
    obs, lab, epi = bc.load_data([os.path.join(ROOT, "models/fly/data/data_r0.npz")])
    ex, info = bc.train(obs, lab, epi, epochs=30, verbose=False)
    path = os.path.join(a.out, "ml_round0_retrain.npz")
    bc.export(path, ex, {"round": 0, **info})
    ref = np.load(os.path.join(ROOT, "models/fly/round0.npz"))
    dW = max(float(np.abs(ex[f"W{i}"] - ref[f"W{i}"]).max()) for i in range(3))
    print(f"[2] retrained round 0 ({info['device']}): max|dW| vs round0.npz {dW:.3g}; val mse {info['val_mse_norm']} "
          f"(stored {json.loads(str(ref['meta']))['val_mse_norm']})  [{time.time() - t0:.0f} s]")
    for p, tag in ((path, "retrain"), (os.path.join(ROOT, "models/fly/round0.npz"), "stored")):
        _, _, s = evaluate(p, [3000], 2048, {"extras": {"estimator": False}})
        print(f"    {tag}: validation (seed 3000, estimator off) success {s['success']:.4f}, "
              f"hover RMS {s['rms_hold_median_m']:.4f}")
    print(f"[{time.time() - t0:.0f} s total]")


if __name__ == "__main__":
    main()
