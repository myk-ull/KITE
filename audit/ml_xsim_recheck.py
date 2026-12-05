"""audit-ml: re-check the cross-sim (criterion 5) trajectories in compare/out/xsim/.

    .venv/bin/python audit/ml_xsim_recheck.py

1. Re-score every saved trajectory with the plan-mlp.md success definition (true distance <= 0.10 m on EVERY sample
   of the LAST 1.0 s of the segment) and with the harness's definition (any 1.0 s run inside the segment).
2. Replay the logged policy inputs (``log``, ``target``) through runtime.mlp.MLPPolicy / runtime.expert and compare
   with the recorded actions: proves the same obs builder / weights produced the actions.
3. Report what the policy saw: vbat values, |log pos - true pos| (truth fed to the references?), delay.
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from runtime.expert import PositionExpert  # noqa: E402
from runtime.mlp import MLPPolicy  # noqa: E402

SEG = 400
HOLD = 100
R = 0.10


def score(z):
    pos, tgt, n_steps, cs = z["pos"], z["target"], z["n_steps"], z["crash_step"]
    plan, harness, seg_n = [], [], 0
    for c in range(pos.shape[0]):
        d = np.linalg.norm(pos[c] - tgt[c], axis=1)
        for j in range(int(n_steps[c] // SEG)):
            a, b = j * SEG, (j + 1) * SEG
            crashed = cs[c] >= 0 and cs[c] < b
            dd = d[a:b]
            ins = dd <= R
            run = best = 0
            for f in ins:
                run = run + 1 if f else 0
                best = max(best, run)
            harness.append(best >= HOLD and not crashed)
            plan.append(bool(ins[-HOLD:].all()) and not crashed)
            seg_n += 1
    return np.array(plan), np.array(harness)


def replay(z, kind):
    log, tgt, act, n_steps = z["log"], z["target"], z["action"], z["n_steps"]
    n, T = log.shape[0], log.shape[1]
    pol = MLPPolicy.load(os.path.join(ROOT, "models/fly/student.npz"), n) if kind == "student" else PositionExpert(n)
    pol.reset()
    err = []
    for k in range(T - 1):
        a = pol.act(log[:, k], tgt[:, k])
        live = k < n_steps
        if live.any():
            err.append(np.abs(a[live] - act[live, k]).max(0))
    return np.max(np.array(err), 0)


def main():
    for f in sorted(glob.glob(os.path.join(ROOT, "compare/out/xsim/traj_*.npz"))):
        name = os.path.basename(f)[5:-4]
        kind = name.split("_")[0]
        z = np.load(f)
        p, h = score(z)
        vb = z["log"][:, :, 12]
        dpos = np.nanmax(np.abs(z["log"][:, 1:, 0:3] - z["pos"][:, :-1, 0:3]))
        try:
            rep = replay(z, kind)
            rep_s = np.array2string(rep, precision=4)
        except Exception as e:  # noqa: BLE001
            rep_s = f"replay failed: {e}"
        print(f"{name:34s} segs {p.size:3d}  plan-def {100 * p.mean():5.1f} %  harness-def {100 * h.mean():5.1f} %  "
              f"vbat [{np.nanmin(vb):.3f}, {np.nanmax(vb):.3f}]  max|log_pos(t) - true_pos(t-1)| {dpos:.4f}  "
              f"replay max|da| {rep_s}")


if __name__ == "__main__":
    main()
