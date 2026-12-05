"""Benchmark cfsim: env-steps/s and physics-steps/s (1 kHz ticks incl. firmware) vs batch size.

    /Users/ezo/cfsim/.venv/bin/python bench.py [--n 1 256 4096 16384] [--steps 200] [--extras default|none]

Each env step = one 100 Hz command = 10 ticks of (radio, firmware stabiliser, rotors, rigid body, battery,
estimator, telemetry) per drone. Policy: altitude hold + velocity damping + random excitation
(policy time excluded); auto-reset on; spawn in the air.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

from cfsim import CFEnv


def bench(n, steps, extras, parallel=None, spawn="air"):
    env = CFEnv(n, seed=0, extras=extras, spawn=spawn, parallel=parallel)
    env.reset()
    rng = np.random.default_rng(0)
    obs = env.obs

    def policy(obs):   # altitude hold + velocity damping + small random attitude/yaw-rate excitation
        hov = env.params.hover_thrust_u16()
        th = np.clip(hov + 25000 * (1.0 - obs[:, 2]) - 10000 * obs[:, 5], 0, 60000)
        return np.column_stack([10 * obs[:, 4] + rng.normal(0, 2, n), -10 * obs[:, 3] + rng.normal(0, 2, n),
                                rng.normal(0, 20, n), th])
    for _ in range(5):                                   # warm-up (JIT compile / cache load)
        obs, *_ = env.step(policy(obs))
    t_env = 0.0
    n_done = 0
    for _ in range(steps):
        a = policy(obs)
        t0 = time.perf_counter()
        obs, r, te, tr, info = env.step(a)
        t_env += time.perf_counter() - t0
        n_done += int(te.sum())
    sps = n * steps / t_env
    return sps, sps * env.nsub, t_env / steps * 1e3, n_done / (n * steps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[1, 256, 4096, 16384])
    ap.add_argument("--steps", type=int, default=0, help="0 = auto (~1-2 s per size)")
    ap.add_argument("--extras", default="default")
    args = ap.parse_args()
    import numba
    print(f"numba {numba.__version__}, threads {numba.get_num_threads()}, cpus {os.cpu_count()}, "
          f"extras={args.extras}, float64, 100 Hz commands x 10 ticks @ 1 kHz")
    print(f"{'N':>7} {'env-steps/s':>14} {'physics-steps/s':>16} {'ms/step':>9} {'term/step':>10}")
    for n in args.n:
        steps = args.steps or max(50, min(3000, int(3e6 / max(n, 1) / 10)))
        sps, pps, ms, term = bench(n, steps, args.extras)
        print(f"{n:>7} {sps:>14,.0f} {pps:>16,.0f} {ms:>9.3f} {term:>10.1e}")


if __name__ == "__main__":
    main()
