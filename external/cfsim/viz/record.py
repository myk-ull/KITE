"""Record a few fly-to-target episodes for the browser viewer (viz/index.html).

    .venv/bin/python -m viz.record                      # 12 episodes, seed 900001, student = models/fly/student.npz
    .venv/bin/python -m viz.record --n 24 --seed 7

The expert and the student fly the SAME episodes (same seed = same spawn, targets and sensor noise), so they can be
compared side by side. Writes viz/flights.json: per pilot, per episode, at 50 Hz, the true position and attitude
(world frame, room centre-floor origin, z up), the drone's own position estimate, the target, the thrust command,
plus the per-target scores the evaluation uses.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cfsim.task import FlyToTask
from runtime.expert import PositionExpert
from runtime.mlp import MLPPolicy

OUT = Path(__file__).with_name("flights.json")


def to_world(v, p0, psi0):
    c, s = np.cos(psi0), np.sin(psi0)
    return np.column_stack([p0[:, 0] + c * v[:, 0] - s * v[:, 1], p0[:, 1] + s * v[:, 0] + c * v[:, 1], p0[:, 2] + v[:, 2]])


def fly(n, seed, student_path, every):
    task = FlyToTask(n, seed=seed, auto_reset=False)
    log, tgt = task.reset()
    pilot = PositionExpert(n) if student_path is None else MLPPolicy.load(student_path, n)
    pilot.reset()
    env = task.env
    frames = []
    k = 0
    while not task.all_done:
        act = pilot.act(log, tgt)
        alive = ~task.done
        log, tgt_next, fin, info = task.step(act)
        if k % every == 0:
            tr = info["env_info"]["truth"]
            p0, psi0 = tr["takeoff_pos"], tr["takeoff_yaw"]
            frames.append({
                "pos": tr["pos"], "quat": tr["quat"],
                "est": to_world(tr["est_pos"], p0, psi0),
                "tgt": to_world(tgt, p0, psi0),
                "err": info["err"], "err_est": info["err_est"],
                "thrust": np.nan_to_num(act[:, 3]),
                "alive": alive & ~info["crash"],
            })
        tgt = tgt_next
        k += 1
    seg = task.segments()
    ep = task.episodes()
    return frames, seg, ep, env.room


def pack(frames, seg, ep, n):
    out = []
    for d in range(n):
        T = [f for f in frames]
        last = max(i for i, f in enumerate(T) if f["alive"][d] or i == 0)
        T = T[: last + 1]
        r = lambda a: np.round(np.asarray(a, float), 4).tolist()
        m = seg["drone"] == d
        segs = [{"i": int(seg["seg_index"][j]), "len": float(seg["length_s"][j]), "ok": bool(seg["success"][j]),
                 "ok_est": bool(seg["success_est"][j]), "ok25": bool(seg["success_r2"][j]),
                 "crash": bool(seg["crash"][j]), "rms": float(seg["rms_hold"][j]),
                 "ttt": None if not np.isfinite(seg["time_to_target"][j]) else float(seg["time_to_target"][j])}
                for j in np.flatnonzero(m)]
        segs.sort(key=lambda s: s["i"])
        e = np.flatnonzero(ep["drone"] == d)[0]
        out.append({
            "pos": r([f["pos"][d] for f in T]), "quat": r([f["quat"][d] for f in T]),
            "est": r([f["est"][d] for f in T]), "tgt": r([f["tgt"][d] for f in T]),
            "err": r([f["err"][d] for f in T]), "err_est": r([f["err_est"][d] for f in T]),
            "thrust": [int(f["thrust"][d]) for f in T],
            "spawn_air": bool(ep["spawn_air"][e]), "crash": bool(ep["crash"][e]), "segments": segs,
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=900001)
    ap.add_argument("--student", default="models/fly/student.npz")
    ap.add_argument("--hz", type=int, default=50)
    a = ap.parse_args()
    every = max(1, 100 // a.hz)
    data = {"hz": 100 / every, "seed": a.seed, "n": a.n, "pilots": {}}
    for name, path in (("expert", None), ("model", a.student)):
        frames, seg, ep, room = fly(a.n, a.seed, path, every)
        data["pilots"][name] = pack(frames, seg, ep, a.n)
        ok = float(np.mean(seg["success"])); ok_e = float(np.mean(seg["success_est"]))
        print(f"{name:6s}: {len(seg['success'])} targets, hit (true, 10 cm) {ok:.0%}, hit (own estimate) {ok_e:.0%}")
    data["room"] = {"x": room.size_x, "y": room.size_y, "h": room.height}
    OUT.write_text(json.dumps(data, separators=(",", ":")))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
