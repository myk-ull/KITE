"""audit-deploy: does the student tolerate a different telemetry delay than it was trained with?

    .venv/bin/python audit/deploy_delay.py [--n 512]

FlyToTask (training config: drones_on_dongle=2, randomised), held-out seed 900001. The downlink base delay is
forced with param_overrides {"down_delay": d} (training draws U[1, 10] ms + jitter + 2 * slot * U); 'extra_steps'
additionally holds the obs the policy sees back by k control steps (k * 10 ms) on the laptop side.
Condition "noest" turns the Flow-deck estimator error model off so control quality is not masked by drift.
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from cfsim.task import FlyToTask, summarize
from runtime.expert import PositionExpert
from runtime.mlp import MLPPolicy


class Delayed:
    def __init__(self, pol, k):
        self.pol, self.k, self.buf = pol, k, []

    def reset(self, mask=None):
        self.pol.reset(mask); self.buf = []

    def act(self, log, tgt):
        self.buf.append(np.array(log, copy=True))
        if len(self.buf) > self.k + 1:
            self.buf.pop(0)
        return self.pol.act(self.buf[0], tgt)


def run(policy, n, seed, overrides, extras, extra_steps):
    kw = {"param_overrides": overrides} if overrides else {}
    if extras is not None:
        kw["extras"] = extras
    task = FlyToTask(n, seed=seed, auto_reset=False, **kw)
    pol = PositionExpert(n) if policy == "expert" else MLPPolicy.load(policy, n)
    if extra_steps:
        pol = Delayed(pol, extra_steps)
    log, tgt = task.reset(); pol.reset()
    while not task.all_done:
        log, tgt, fin, info = task.step(pol.act(log, tgt))
    return summarize(task.segments(), task.episodes())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=512); ap.add_argument("--seed", type=int, default=900001)
    a = ap.parse_args()
    cases = [("train-dist", None, 0), ("down 1ms (fresh)", {"down_delay": 0.001, "down_jitter": 0.0002}, 0),
             ("down 10ms", {"down_delay": 0.010}, 0), ("down 20ms", {"down_delay": 0.020}, 0),
             ("train-dist +10ms", None, 1), ("train-dist +20ms", None, 2), ("train-dist +30ms", None, 3)]
    for cond, extras in (("noest", {"estimator": False}), ("full", None)):
        for pol in ("expert", "models/fly/student.npz"):
            for name, ov, k in cases:
                t0 = time.time()
                s = run(pol, a.n, a.seed, ov, extras, k)
                print(f"{cond:5s} {('student' if 'npz' in pol else 'expert'):7s} {name:18s} succ {s['success']:.3f} "
                      f"on-est {s['diag_success_on_estimate']:.3f} crash {s['crash_rate_episode']:.3f} "
                      f"rms {s['rms_hold_median_m']:.3f} ttt {s['ttt_median_s']:.2f} tilt99 {s['max_tilt_p99_deg']:.1f} "
                      f"({time.time()-t0:.0f}s)", flush=True)
