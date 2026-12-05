"""audit-ml: how often does cfsim's battery randomisation sag to <= 3.2 V, and how much training data is affected?

    .venv/bin/python audit/ml_battery.py [--data models/fly/data/data_r0.npz]

Part A (analytic, the drawn parameters of the training seeds): steady hover terminal voltage at the drawn SoC0 and at
a full battery, using cfsim.battery.terminal_voltage with P_motor = bat_kp * m g (hover thrust).
Part B (bat_kp sampling): sample_params(scale=0) should return the nominal bat_kp; check the 'eta' branch.
Part C (training data): the student feature vbat - 3.8 (index 14) in the round-0 data -> share of rows / episodes
with vbat <= 3.2 V.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cfsim.battery import terminal_voltage  # noqa: E402
from cfsim.params import PARAM_NAMES, PARAM_NOMINAL, sample_params  # noqa: E402
from cfsim.task import FlyToTask  # noqa: E402

IDX = {n: i for i, n in enumerate(PARAM_NAMES)}


def hover_v(P, soc):
    out = np.empty(P.shape[0])
    for i in range(P.shape[0]):
        pm = P[i, IDX["bat_kp"]] * P[i, IDX["mass"]] * P[i, IDX["g"]]
        out[i] = terminal_voltage(float(soc[i]), P[i], pm)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "models/fly/data/data_r0.npz"))
    a = ap.parse_args()
    # ---- B: bat_kp sampling
    nom = PARAM_NOMINAL[IDX["bat_kp"]]
    p0 = sample_params(np.random.default_rng(0), 4, scale=0.0).arr[:, IDX["bat_kp"]]
    p1 = sample_params(np.random.default_rng(0), 200000).arr[:, IDX["bat_kp"]]
    print(f"[B] bat_kp nominal {nom:.3f} W/N; sample_params(scale=0) -> {p0[0]:.3f} W/N; "
          f"randomised range [{p1.min():.2f}, {p1.max():.2f}], mean {p1.mean():.2f}; "
          f"share of draws above nominal {np.mean(p1 > nom + 1e-9):.3f}")
    # ---- A: drawn parameters of the training / test seeds (same draw path as CFEnv)
    for seed in (1000, 900001):
        task = FlyToTask(4096, seed=seed, auto_reset=False)
        task.reset()
        P = task.env.P.copy()
        soc0 = P[:, IDX["soc0"]]
        v_full = hover_v(P, np.ones(P.shape[0]))
        v_soc0 = hover_v(P, soc0)
        R = P[:, IDX["bat_r_int"]]
        kp = P[:, IDX["bat_kp"]]
        print(f"[A] seed {seed}: hover vbat at FULL battery: min {v_full.min():.3f} median {np.median(v_full):.3f} V; "
              f"<= 3.2 V {np.mean(v_full <= 3.2):.4f}, <= 3.4 V {np.mean(v_full <= 3.4):.4f}")
        print(f"     at drawn SoC0 (U[0.75,1]): min {v_soc0.min():.3f} median {np.median(v_soc0):.3f} V; "
              f"<= 3.2 V {np.mean(v_soc0 <= 3.2):.4f}, <= 3.3 V {np.mean(v_soc0 <= 3.3):.4f}, "
              f"<= 3.4 V {np.mean(v_soc0 <= 3.4):.4f}")
        hi = (R > 0.30) & (kp > 25.0)
        print(f"     corner R > 0.30 ohm & bat_kp > 25 W/N: {hi.mean():.4f} of drones; their full-battery hover vbat "
              f"{v_full[hi].min():.3f}-{v_full[hi].max():.3f} V")
        # nominal for comparison
        Pn = np.tile(PARAM_NOMINAL, (1, 1))
        print(f"     nominal drone: full {hover_v(Pn, np.ones(1))[0]:.3f} V, SoC 0.75 {hover_v(Pn, [0.75])[0]:.3f} V; "
              f"hover current {0.25 + nom * PARAM_NOMINAL[IDX['mass']] * 9.81 / hover_v(Pn, np.ones(1))[0]:.2f} A")
    # ---- C: training data
    if os.path.exists(a.data):
        z = np.load(a.data)
        vb = z["obs"][:, 14] + 3.8
        ep = z["episode"]
        low = vb <= 3.2
        ids, inv = np.unique(ep, return_inverse=True)
        ep_low = np.bincount(inv, weights=low, minlength=ids.size) > 0
        ep_low_share = np.bincount(inv, weights=low, minlength=ids.size) / np.bincount(inv, minlength=ids.size)
        print(f"[C] {os.path.basename(a.data)}: rows {vb.size}, vbat min {vb.min():.3f} V, p1 {np.percentile(vb, 1):.3f}, "
              f"median {np.median(vb):.3f}; rows <= 3.2 V {low.mean():.4f}, <= 3.4 V {np.mean(vb <= 3.4):.4f}; "
              f"episodes with any row <= 3.2 V {ep_low.mean():.4f}; episodes with > 50 % of rows <= 3.2 V "
              f"{np.mean(ep_low_share > 0.5):.4f}")
    else:
        print(f"[C] {a.data} not found")


if __name__ == "__main__":
    main()


def part_d():
    """Join the test-seed eval segments (models/fly/eval) with each drone's hover vbat at SoC0."""
    vs = []
    for seed in (900001, 900002, 900003, 900004):
        task = FlyToTask(1024, seed=seed, auto_reset=False)
        task.reset()
        P = task.env.P.copy()
        vs.append(hover_v(P, P[:, IDX["soc0"]]))
    v = np.concatenate(vs)
    for name in ("expert_full", "student_full", "expert_no_est", "student_no_est"):
        z = np.load(os.path.join(ROOT, "models/fly/eval", name + ".npz"))
        uid = np.unique(z["ep_episode"].astype(int))          # 4 x 1024 episodes, seed blocks in increasing id order
        assert uid.size == 4096
        rank = {u: i for i, u in enumerate(uid)}
        gidx = lambda e, d: np.array([(rank[int(a)] // 1024) * 1024 for a in e]) + d  # noqa: E731
        vv = v[gidx(z["seg_episode"], z["seg_drone"].astype(int))]
        low = vv <= 3.3
        ok = z["seg_success"].astype(bool)
        oke = z["seg_success_est"].astype(bool)
        ecrash = z["ep_crash"].astype(bool)
        vep = v[gidx(z["ep_episode"], z["ep_drone"].astype(int))]
        print(f"[D] {name:15s} hover vbat<=3.3 V: {low.mean():.3f} of segs; success low/rest {ok[low].mean():.3f}/"
              f"{ok[~low].mean():.3f}; on-est {oke[low].mean():.3f}/{oke[~low].mean():.3f}; sat_hi "
              f"{np.nanmean(z['seg_sat_hi'][low]):.3f}/{np.nanmean(z['seg_sat_hi'][~low]):.3f}; "
              f"crash eps low/rest {ecrash[vep <= 3.3].mean():.4f}/{ecrash[vep > 3.3].mean():.4f}")


if __name__ == "__main__" and os.environ.get("ML_BAT_D", "1") == "1":
    part_d()
