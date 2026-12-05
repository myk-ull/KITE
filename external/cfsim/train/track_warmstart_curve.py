"""Diagnostic (NOT pre-registered, added after the main results): warm start vs from scratch when teacher data are
scarce. The main runs (plan-track.md protocol: 8192 round-0 episodes, 30 epochs) both reach the teacher already at
BC round 0, so their closed-loop learning curves cannot separate the two inits. Here BC (round 0 only, no DAgger) is
trained on the first k episodes of models/track/warm/data/data_r0.npz, k in {8, 32, 128, 512, 2048, 8192}, with
the same recipe but at least 600 optimiser steps, warm (MLP #1 init) and scratch, and flown on the VALIDATION seed
3000 (1024 episodes, validation bank, full condition). A transfer diagnostic, NOT an equal-data comparison: the
warm run also inherits everything MLP #1 learned from its own teacher data.

    .venv/bin/python -m train.track_warmstart_curve      # -> models/track/warmstart_curve.json
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from runtime.mlp import warm_start_v3  # noqa: E402
from train import bc, track_bank  # noqa: E402
from train.track_train import MLP1, VAL_SEED, evaluate, load_data, track_metadata  # noqa: E402

SIZES = (8, 32, 128, 512, 2048, 8192)


def main():
    obs, lab, epi, dinfo = load_data(["models/track/warm/data/data_r0.npz"])
    bank = track_bank.load("val")
    out = {"sizes": list(SIZES), "val_seed": VAL_SEED, "val_n": 1024, "runs": []}
    tmp = tempfile.mkdtemp()
    for k in SIZES:
        m = epi < k
        x, y, e = obs[m], lab[m], epi[m]
        spe = max(1, int(0.95 * x.shape[0]) // 8192)
        epochs = max(30, math.ceil(600 / spe))
        for init_name in ("warm", "scratch"):
            init = None
            if init_name == "warm":
                tv = x[:, 23:26].astype(np.float64)
                init = warm_start_v3(MLP1, tv.mean(0), np.maximum(tv.std(0), 1e-3))
            ex, info = bc.train(x, y, e, epochs=epochs, verbose=False, obs_version=3, init=init)
            p = os.path.join(tmp, f"{init_name}_{k}.npz")
            bc.export(p, ex, {"k": k}, track_metadata(ex, dinfo, init_name == "warm"))
            ts, fs, _ = evaluate(p, [VAL_SEED], 1024, bank)
            r = {"episodes": k, "rows": int(x.shape[0]), "epochs": epochs, "init": init_name,
                 "val_err_est": ts["err_est_mean_m"], "val_crash": ts["crash_rate_all_types"],
                 "val_jump_success_est": fs["diag_success_on_estimate"], "val_mse_norm": info["val_mse_norm"]}
            out["runs"].append(r)
            print(json.dumps(r), flush=True)
    json.dump(out, open("models/track/warmstart_curve.json", "w"), indent=1)


if __name__ == "__main__":
    main()
