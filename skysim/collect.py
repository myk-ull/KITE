#!/usr/bin/env python3
"""Collect a behaviour-cloning dataset by flying the classical autopilot (see skysim/bc_data.py).

    .venv/bin/python collect.py                                  # default mix -> data/bc_dataset.npz
    .venv/bin/python collect.py --steps 3000 --out data/small.npz
    .venv/bin/python collect.py --envs-per-scenario 64 --random-envs 256 --seed 1
"""
from __future__ import annotations

import argparse
import os
import sys
import time

from skysim import bc_data


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--envs-per-scenario", type=int, default=bc_data.DEFAULT_ENVS_PER_SCENARIO,
                    help="parallel envs for each named scenario (default %(default)s)")
    ap.add_argument("--random-envs", type=int, default=bc_data.DEFAULT_RANDOM_ENVS,
                    help="parallel envs for the 'random' scenario (default %(default)s)")
    ap.add_argument("--steps", type=int, default=bc_data.DEFAULT_STEPS,
                    help="control steps (50 Hz) per env (default %(default)s = 150 s)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/bc_dataset.npz")
    args = ap.parse_args(argv)

    print(f"collecting: {args.envs_per_scenario} envs x 8 named scenarios + {args.random_envs} random envs, "
          f"{args.steps} steps each, seed {args.seed}")
    t0 = time.perf_counter()
    data = bc_data.collect(args.envs_per_scenario, args.random_envs, args.steps, args.seed, verbose=True)
    t_col = time.perf_counter() - t0
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    bc_data.save(data, args.out)
    size = os.path.getsize(args.out) / 1e6
    print(bc_data.summary(data))
    print(f"collected in {t_col:.1f}s ({data['obs'].shape[0] / t_col / 1e3:.0f}k samples/s); "
          f"saved {args.out} ({size:.0f} MB) in {time.perf_counter() - t0 - t_col:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
