"""audit-ml: criterion-5 style cross-sim run on a FRESH case list (the expert fixes were developed while looking at
the default case list, seed 20261204), plus telemetry noise, then re-scored with the plan's success definition.

    .venv/bin/python audit/ml_xsim_fresh.py --out <dir> [--seed 777] [--n 128] [--noise 1.0]

Does not modify compare/ or refs/: wraps compare.xsim.main with a patched case writer and writes to --out.
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from compare import xsim, xsim_cases  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--noise", type=float, default=1.0)
    ap.add_argument("--delay", type=int, default=2)
    a = ap.parse_args()
    orig = xsim_cases.write_cases
    xsim_cases.write_cases = lambda path=None, n=64, seed=None: orig(path, a.n, a.seed)  # noqa: E731
    xsim.main(["--policy", os.path.join(ROOT, "models/fly/student.npz"), "--sims", "cfsim-nominal,crazyflow,gpd-dyn",
               "--mass", "matched,native", "--n-cases", str(a.n), "--noise", str(a.noise), "--delay", str(a.delay),
               "--out", a.out])


if __name__ == "__main__":
    main()
