"""cfsim/track_task.py (MLP #2 moving-marker task), train/track_bank.py, train/track_rollout.py and the T5 harness
pieces (refs/closed_loop_common.py track cases, compare/xsim_track.py)."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cfsim import state as st  # noqa: E402
from cfsim.task import FlyToTask  # noqa: E402
from cfsim.track_task import (MAX_TARGET_SPEED, PATH_TYPES, PathGen, TrackTask, clip_volume,  # noqa: E402
                              plan_piece)


def _fake_bank(r=6, seed=0):
    """MLP #1-like recordings: hover, fly to a point at up to ~1.6 m/s, hold (room x, y; takeoff z)."""
    rng = np.random.default_rng(seed)
    t = np.arange(1201) / 100.0
    pos, vel = [], []
    for _ in range(r):
        a = np.r_[rng.uniform(-1.5, 1.5, 2), rng.uniform(0.6, 1.6)]
        b = np.r_[rng.uniform(-1.5, 1.5, 2), rng.uniform(0.6, 1.6)]
        s = np.clip((t - 1.0) / 2.0, 0, 1)
        s = s * s * (3 - 2 * s)
        p = a + (b - a) * s[:, None]
        pos.append(p)
        vel.append(np.gradient(p, 0.01, axis=0))
    return {"pos": np.array(pos), "vel": np.array(vel)}


def _room_frame(task, idx):
    p0 = task.env.S[idx, st.P0:st.P0 + 3]
    psi0 = task.env.S[idx, st.PSI0]
    P = task.paths[idx].astype(float)
    c, s = np.cos(psi0)[:, None], np.sin(psi0)[:, None]
    x = p0[:, 0:1] + c * P[..., 0] - s * P[..., 1]
    y = p0[:, 1:2] + s * P[..., 0] + c * P[..., 1]
    vx = c * P[..., 3] - s * P[..., 4]
    vy = s * P[..., 3] + c * P[..., 4]
    return np.stack([x, y, P[..., 2]], -1), np.stack([vx, vy, P[..., 5]], -1)


@pytest.fixture(scope="module")
def task():
    t = TrackTask(250, seed=7, replay_bank=_fake_bank())
    t.reset()
    return t


def test_types_balanced_and_volume_and_speed(task):
    counts = np.bincount(task.ptype, minlength=6)[1:]
    assert counts.tolist() == [50] * 5
    mv = np.flatnonzero(task.ptype != 5)
    pos, vel = _room_frame(task, mv)
    lo, hi = clip_volume(task.env.room_arr)
    assert np.allclose(lo, [-2.2, -2.2, 0.3]) and np.allclose(hi, [2.2, 2.2, 2.0])
    assert pos.min(axis=(0, 1)).tolist() >= (lo - 1e-4).tolist()
    assert np.all(pos >= lo - 1e-4) and np.all(pos <= hi + 1e-4)
    sp = np.linalg.norm(vel, axis=2)
    assert sp.max() <= MAX_TARGET_SPEED + 1e-6
    assert np.all(sp.max(1) <= task.pspeed[mv] + 1e-6)          # never above the episode speed
    assert np.all(task.pspeed[mv] >= 0.1) and np.all(task.pspeed[mv] <= 0.5)
    # velocity consistent with the positions (finite difference vs mean of the end-point velocities)
    fd = np.diff(task.paths[mv, :, :3], axis=1) * 100.0
    vm = 0.5 * (task.paths[mv, 1:, 3:] + task.paths[mv, :-1, 3:])
    assert np.percentile(np.linalg.norm(fd - vm, axis=2), 99) < 0.01


def test_marker_starts_still_and_moves(task):
    mv = np.flatnonzero(task.ptype != 5)
    P = task.paths[mv]
    # still for the first 0.5 s (air) / 2.0 s (floor) at the start point
    air = task.env.spawned_air[mv]
    for i, a in enumerate(air):
        k = 50 if a else 200
        assert np.all(np.abs(P[i, :k, 3:]) < 1e-9)
        assert np.allclose(P[i, :k, :3], P[i, 0, :3], atol=1e-6)
    # every moving episode moves (> 0.3 m of path, except a few very slow replays)
    length = np.linalg.norm(np.diff(P[..., :3], axis=1), axis=2).sum(1)
    assert np.mean(length > 0.3) > 0.9
    # air spawn: the marker starts at the drone's spawn point (moved inside the allowed volume)
    est = task.log[mv, 0:3]
    d = np.linalg.norm(P[air, 0, :3] - est[air], axis=1)
    assert np.median(d) < 0.05 and d.max() < 0.5


def test_jump_type_is_flytotask(task):
    ref = FlyToTask(250, seed=7)
    ref.reset()
    j = np.flatnonzero(task.ptype == 5)
    np.testing.assert_allclose(task.targets[j], ref.targets[j])
    b = np.minimum(np.arange(task.K + 1) // task.block_steps, task.n_blocks - 1)
    np.testing.assert_allclose(task.paths[j, :, :3], ref.targets[j][:, b], atol=1e-6)
    assert np.all(task.paths[j, :, 3:] == 0)


def test_replay_slowed_and_full_speed():
    bank = _fake_bank()
    lo, hi = clip_volume(np.array([-3, 3, -3, 3.0]))
    for full in (False, True):
        gen = PathGen(np.random.default_rng(3), lo, hi)
        for r in range(bank["pos"].shape[0]):
            tl, V, f = gen.replay(np.array([0, 0, 1.0]), 1.0, bank["pos"][r], bank["vel"][r], full_speed=full)
            m = tl.sample(gen.times)
            sp = np.linalg.norm(m[:, 3:], axis=1)
            peak = np.linalg.norm(bank["vel"][r], axis=1).max()
            if full:
                assert f == 1.0 and abs(sp.max() - peak) < 0.02 * peak
            else:
                assert f >= 1.0 and np.isclose(f, max(1.0, peak / V)) and sp.max() <= V + 1e-6
            assert np.all(m[:, :3] >= lo - 1e-6) and np.all(m[:, :3] <= hi + 1e-6)


def test_plan_piece_stops_and_limits():
    P = np.column_stack([np.linspace(0, 2, 201), np.zeros(201), np.ones(201)])
    t, Q, v = plan_piece(P, 0.4, 0.5, 1.0)
    sp = np.linalg.norm(v, axis=1)
    assert sp[0] == 0 and sp[-1] == 0 and sp.max() <= 0.4 + 1e-12
    # trapezoid: 2 m at 0.4 m/s with 0.5 m/s^2 ramps = 2/0.4 + 0.4/0.5 = 5.8 s
    assert abs(t[-1] - 5.8) < 0.05


def test_track_metrics_and_rollout_teacher():
    from train.track_rollout import rollout_track
    r = rollout_track(40, 11, bank=_fake_bank(), stride=5)
    tr, s = r["track"], r["track_summary"]
    assert tr["episode"].size == 40 and set(tr["path_type"].tolist()) == {1, 2, 3, 4, 5}
    assert s["n_episodes"] == 32 and np.isfinite(s["err_est_mean_m"])
    assert s["err_est_mean_m"] < 0.08                     # the teacher tracks (estimate) to a few cm
    assert np.all(tr["n_win"][~tr["crash"]] == 1001)      # steps 200..1200 (t in [2, 12] s)
    assert r["obs"].shape[1] == 19 and r["integ"].shape[1] == 4 and r["tvel"].shape[1] == 3
    assert r["obs"].shape[0] == r["tvel"].shape[0] == r["label"].shape[0]
    assert np.abs(r["tvel"]).max() <= MAX_TARGET_SPEED + 1e-6
    assert r["flyto_summary"]["n_episodes"] == 8


def test_track_bank_record_small():
    from train.track_bank import record
    b = record(8, 4242)
    assert b["pos"].shape[1:] == (1201, 3) and b["vel"].shape == b["pos"].shape
    assert np.all(np.linalg.norm(b["vel"][:, 0], axis=1) < 0.05)        # starts at a hover point
    assert np.linalg.norm(b["vel"], axis=2).max() > 0.5                 # MLP #1 actually flies
    fd = np.diff(b["pos"], axis=1) * 100.0
    vm = 0.5 * (b["vel"][:, 1:] + b["vel"][:, :-1])
    assert np.percentile(np.abs(fd - vm), 99) < 0.02


def test_xsim_track_cases_and_cfsim_nominal(tmp_path):
    sys.path.insert(0, os.path.join(ROOT, "refs"))
    import closed_loop_common as cl
    from compare import xsim_track
    bank = _fake_bank()
    import train.track_bank as tb
    orig = tb.load
    tb.load = lambda split="test", path=None: {**bank, "path": "fake", "meta": {}}
    try:
        p = xsim_track.make_cases(tmp_path, seed=1, n_per_type=1)
    finally:
        tb.load = orig
    cs = cl.load_cases(p)
    tg, ns, seg = cl.case_schedule(cs)
    assert tg.shape == (4, 1201, 6) and np.all(ns == 1200)
    np.testing.assert_allclose(cl.target_at(tg, 0, np.zeros((4, 3))), tg[:, 0])
    t3 = np.full((2, 5, 3), np.nan)
    assert np.allclose(cl.target_at(t3, 0, np.ones((2, 3))), 1.0)
    out = tmp_path / "traj.npz"
    xsim_track.run_cfsim_track(cs, "tracking_expert", out)
    m = xsim_track.track_metrics(out, cs["cases"])
    assert m["n_crash"] == 0 and m["err_true_mean_m"] < 0.05
    pol, meta = cl.load_policy("tracking_expert", 2)
    assert type(pol).__name__ == "TrackingExpert"


def test_path_type_names():
    assert PATH_TYPES == {1: "line", 2: "circle8", 3: "wander", 4: "replay", 5: "jump"}
    with pytest.raises(ValueError):
        TrackTask(10, types=(4,))                                  # replay needs a bank
    with pytest.raises(ValueError):
        TrackTask(10, types=(1,), v_range=(0.1, 0.8))
