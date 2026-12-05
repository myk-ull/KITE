"""Replay bank for TrackTask path type 4 (plan-track.md D1.4): MLP #1 flights recorded in cfsim.

    .venv/bin/python -m train.track_bank --split train      # -> models/track/data/replay_train.npz
    .venv/bin/python -m train.track_bank --split val
    .venv/bin/python -m train.track_bank --split test

MLP #1 (``models/fly/student.npz``) flies FlyToTask episodes (12 s, 1-3 fixed targets switching at 4 s / 8 s) from
an AIR spawn (hovering at rest, so every replay starts at a hover point); targets are drawn inside the TrackTask volume
(x, y >= 0.8 m from the walls, z in [0.4, 1.9] m so the small overshoot stays inside [0.3, 2.0]). The TRUE centre of
mass is recorded at 100 Hz (1201 samples incl. t = 0): ``pos`` (R, 1201, 3) = room-frame x, y and takeoff-frame z
(height), ``vel`` (R, 1201, 3) = true room-frame velocity. Crashed episodes are dropped. The bank is regenerable
from the seeds below (it lives under models/track/data/, which is not tracked):

    split   seeds (FlyToTask)        episodes
    train   5000, 5001               2 x 1024
    val     5500                     512
    test    950001                   1024     (never used for training or round selection)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cfsim import state as st  # noqa: E402
from cfsim.task import FlyToTask  # noqa: E402
from runtime.mlp import MLPPolicy, file_sha256  # noqa: E402

MLP1 = "models/fly/student.npz"
SPLITS = {"train": ((5000, 5001), 1024), "val": ((5500,), 512), "test": ((950001,), 1024)}
DATA_DIR = "models/track/data"
# recorded flights' target heights and room (MLP #2: the defaults; MLP 2.5: z up to 3.4 m in a 5 m room, set by
# train.track_train --z-max / --room-height before the bank is built)
BANK_KW = {"z_range": (0.4, 1.9)}


def record(n: int, seed: int, policy_path: str = MLP1) -> dict:
    task = FlyToTask(n, seed=seed, air_frac=1.0, margin=0.8, auto_reset=False, **BANK_KW)
    pol = MLPPolicy.load(policy_path, n)
    log, tgt = task.reset()
    pol.reset()
    env = task.env
    K = task.ep_steps
    pos = np.full((n, K + 1, 3), np.nan, np.float32)
    vel = np.full((n, K + 1, 3), np.nan, np.float32)
    p0z = env.S[:, st.P0 + 2].copy()
    tr = env.truth()
    pos[:, 0] = np.column_stack([tr["pos"][:, 0], tr["pos"][:, 1], tr["pos"][:, 2] - p0z])
    vel[:, 0] = tr["vel"]
    k = 0
    crashed = np.zeros(n, bool)
    while not task.all_done:
        act = pol.act(log, tgt)
        active = ~task.done
        log, tgt, fin, info = task.step(act)
        k += 1
        t = info["env_info"]["truth"]
        a = active & ~info["crash"]
        pos[a, k] = np.column_stack([t["pos"][a, 0], t["pos"][a, 1], t["pos"][a, 2] - p0z[a]])
        vel[a, k] = t["vel"][a]
        crashed |= info["crash"]
    keep = ~crashed & np.isfinite(pos).all((1, 2))
    return {"pos": pos[keep], "vel": vel[keep], "n_dropped": int((~keep).sum())}


def build(split: str, out: str | None = None, policy_path: str = MLP1) -> str:
    seeds, n = SPLITS[split]
    out = out or os.path.join(DATA_DIR, f"replay_{split}.npz")
    t0 = time.time()
    parts = [record(n, s, policy_path) for s in seeds]
    pos = np.concatenate([p["pos"] for p in parts])
    vel = np.concatenate([p["vel"] for p in parts])
    peak = np.linalg.norm(vel, axis=2).max(1)
    meta = {"split": split, "seeds": list(seeds), "n_per_seed": n, "policy": policy_path,
            "policy_sha256": file_sha256(policy_path), "dropped_crashed": sum(p["n_dropped"] for p in parts),
            "peak_speed": {"median": float(np.median(peak)), "p95": float(np.percentile(peak, 95)),
                           "max": float(peak.max())}, "time_s": time.time() - t0,
            "frame": "pos: room x, y + takeoff-frame z; vel: room frame; 100 Hz, 1201 samples",
            **({"bank_kw": {k: (list(v) if isinstance(v, tuple) else v) for k, v in BANK_KW.items()}}
               if BANK_KW != {"z_range": (0.4, 1.9)} else {})}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, pos=pos, vel=vel, peak=peak, meta=np.array(json.dumps(meta)))
    print(f"{out}: {pos.shape[0]} replays, peak speed median {meta['peak_speed']['median']:.2f} "
          f"p95 {meta['peak_speed']['p95']:.2f} m/s, dropped {meta['dropped_crashed']} [{meta['time_s']:.0f} s]")
    return out


def load(split: str = "train", path: str | None = None) -> dict:
    path = path or os.path.join(DATA_DIR, f"replay_{split}.npz")
    if not os.path.exists(path):
        build(split, path)
    with np.load(path) as z:
        return {"pos": z["pos"], "vel": z["vel"], "peak": z["peak"], "meta": json.loads(str(z["meta"])),
                "path": path}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=sorted(SPLITS), required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    build(a.split, a.out)


if __name__ == "__main__":
    main()
