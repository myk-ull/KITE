"""Deterministic case list for the closed-loop cross-sim evaluation (plan-mlp.md step 5b, criterion 5).

Every case: air spawn hovering at (0, 0, 1.0) m in the takeoff frame (yaw 0, at rest, motors at hover), then 1-3
targets, each held for SEG_S = 4 s. Target x, y = start + offset with offset in [-1.5, 1.5] m, z in [0.3, 2.0] m
(height above the floor), successive target distance (including start -> first target) <= 2.5 m (as FlyToTask).
Success per segment = TRUE 3-D distance <= 0.10 m continuously for 1.0 s inside the segment, no crash
(refs/closed_loop_common.segment_metrics).

    .venv/bin/python -m compare.xsim_cases [--n 64] [--seed 20261204] [--out compare/out/xsim/cases.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "compare" / "out" / "xsim"
VERSION = 1
SEG_S = 4.0
START = (0.0, 0.0, 1.0)
XY_OFF = 1.5
Z_RANGE = (0.3, 2.0)
MAX_STEP = 2.5
SEED = 20261204


def make_cases(n: int = 64, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    cases = []
    for i in range(n):
        n_t = 1 + i % 3                               # balanced 1, 2, 3 targets
        prev = np.array(START)
        tg = []
        while len(tg) < n_t:
            t = np.array([START[0] + rng.uniform(-XY_OFF, XY_OFF), START[1] + rng.uniform(-XY_OFF, XY_OFF),
                          rng.uniform(*Z_RANGE)])
            if np.linalg.norm(t - prev) <= MAX_STEP:
                tg.append([round(float(v), 4) for v in t])
                prev = t
        cases.append({"id": i, "start": list(START), "start_yaw": 0.0, "targets": tg})
    return {"version": VERSION, "seed": seed, "seg_s": SEG_S, "cmd_hz": 100, "start": list(START),
            "xy_offset_max": XY_OFF, "z_range": list(Z_RANGE), "max_step": MAX_STEP,
            "room": {"size_x": 6.0, "size_y": 6.0, "height": 3.0, "origin": "start xy at the room centre"},
            "success": "true 3-D distance <= 0.10 m for 1.0 s continuously inside the 4 s segment, no crash",
            "cases": cases}


def write_cases(path=None, n: int = 64, seed: int = SEED) -> Path:
    path = Path(path) if path else OUT / "cases.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(make_cases(n, seed), indent=1))
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    p = write_cases(a.out, a.n, a.seed)
    d = json.loads(p.read_text())
    print(f"wrote {p}: {len(d['cases'])} cases, {sum(len(c['targets']) for c in d['cases'])} segments")


if __name__ == "__main__":
    main()
