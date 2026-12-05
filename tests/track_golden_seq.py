"""Deterministic telemetry/target sequences for tests/test_track_runtime.py (golden outputs of MLP #1's runtime,
generated from the committed pre-MLP-#2 runtime/ at git HEAD 0891582 into tests/data/track_golden_mlp1.npz)."""
import numpy as np

N, T, RESET_AT = 4, 200, 150


def seq(seed, n=N, t=T):
    r = np.random.default_rng(seed)
    pos = np.cumsum(r.normal(0, 0.01, (t, n, 3)), 0) + np.array([0, 0, 0.6])
    pos[:40, :2, 2] = np.linspace(0.0, 0.3, 40)[:, None]       # takeoff-guard region (z < 0.15 m)
    vel = np.gradient(pos, 0.01, axis=0) * 0.5
    rpy = np.cumsum(r.normal(0, 0.5, (t, n, 3)), 0)
    gyro = r.normal(0, 20, (t, n, 3))
    vb = 3.9 + r.normal(0, 0.02, (t, n, 1))
    logs = np.concatenate([pos, vel, rpy, gyro, vb], 2)
    tg = np.repeat(r.uniform([-1, -1, 0.3], [1, 1, 2.0], (1, n, 3)), t, 0)
    tg[t // 2:] += r.uniform(-0.8, 0.8, (1, n, 3))
    return logs, tg


def run_expert(ex, logs, tg, reset_at=RESET_AT):
    ex.reset()
    A, I = [], []
    for k in range(logs.shape[0]):
        if k == reset_at:
            ex.reset(np.arange(ex.n) % 2 == 0)
        A.append(ex.act(logs[k], tg[k]))
        I.append(ex.integral_features())
    return np.array(A), np.array(I)


def run_policy(pol, logs, tg):
    pol.reset()
    return np.array([pol.act(logs[k], tg[k]) for k in range(logs.shape[0])])
