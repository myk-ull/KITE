"""cfsim.task.FlyToTask: targets, segments, success / crash accounting, mixed spawn."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cfsim import state as st  # noqa: E402
from cfsim.task import FlyToTask, truth_takeoff_frame  # noqa: E402
from runtime.expert import PositionExpert  # noqa: E402


def _run(task, policy):
    log, tgt = task.reset()
    policy.reset()
    while not task.all_done:
        log, tgt, _, _ = task.step(policy.act(log, tgt))
    return task.segments(), task.episodes()


def test_targets_and_segments():
    n = 512
    task = FlyToTask(n, seed=7, auto_reset=False)
    task.reset()
    env = task.env
    assert 0.35 < env.spawned_air.mean() < 0.65
    # floor spawns rest on the floor, air spawns are above 0.4 m
    z = env.S[:, st.POS + 2]
    assert np.all(z[~env.spawned_air] < 0.05) and np.all(z[env.spawned_air] > 0.45)
    # back to world frame: inside the room minus margin, z range, step <= 2.5 m from the previous point
    p0 = env.S[:, st.P0:st.P0 + 3]
    psi = env.S[:, st.PSI0]
    c, s = np.cos(psi), np.sin(psi)
    start = truth_takeoff_frame({"pos": env.S[:, st.POS:st.POS + 3], "takeoff_pos": p0, "takeoff_yaw": psi})
    prev = start
    ra = env.room_arr
    for b in range(task.n_blocks):
        t = task.targets[:, b]
        wx = p0[:, 0] + c * t[:, 0] - s * t[:, 1]
        wy = p0[:, 1] + s * t[:, 0] + c * t[:, 1]
        assert np.all((wx >= ra[0] + 0.5 - 1e-9) & (wx <= ra[1] - 0.5 + 1e-9))
        assert np.all((wy >= ra[2] + 0.5 - 1e-9) & (wy <= ra[3] - 0.5 + 1e-9))
        assert np.all((t[:, 2] >= 0.3) & (t[:, 2] <= 2.0))
        assert np.all(np.linalg.norm(t - prev, axis=1) <= 2.5 + 1e-9)
        prev = t
    # K distinct targets <-> K segments, switching only at 4-s boundaries
    nseg = task.seg_of_block[:, -1] + 1
    np.testing.assert_array_equal(nseg, task.n_targets)
    assert set(np.unique(task.n_targets)) == {1, 2, 3}
    np.testing.assert_array_equal(task.seg_of_block[:, 0], 0)
    assert np.all(np.diff(task.seg_of_block, axis=1) >= 0)


def test_expert_without_estimator_error_succeeds():
    n = 128
    task = FlyToTask(n, seed=11, auto_reset=False, extras={"estimator": False})
    seg, ep = _run(task, PositionExpert(n))
    assert ep["crash"].size == n
    # every episode accounts for 12 s of segments
    for e in np.unique(seg["episode"]):
        assert abs(seg["length_s"][seg["episode"] == e].sum() - 12.0) < 1e-9
    assert seg["success"].mean() > 0.95
    assert not seg["crash"].any()
    # diagnostics consistent with a perfect estimate
    assert np.all(seg["est_ok"]) and np.allclose(seg["est_err_hold"], 0.0)
    np.testing.assert_array_equal(seg["success_est"], seg["success"])
    assert np.all(seg["success_r2"] >= seg["success"])
    s = task.summary()
    assert s["ttt_median_s"] < 3.0 and s["rms_hold_median_m"] < 0.05


class _Cut:
    """Motors off (thrust 0) from the start: air spawns fall and crash."""

    def reset(self, mask=None):
        pass

    def act(self, log, tgt):
        return np.zeros((log.shape[0], 4))


def test_crash_fails_remaining_segments():
    n = 64
    task = FlyToTask(n, seed=5, auto_reset=False, air_frac=1.0, extras="none")
    seg, ep = _run(task, _Cut())
    crashed = ep["crash"].astype(bool)
    assert crashed.mean() > 0.9
    for e in ep["episode"][crashed]:
        m = seg["episode"] == e
        assert m.sum() == ep["n_targets"][ep["episode"] == e][0]
        assert seg["crash"][m].all() and not seg["success"][m].any()
    assert task.summary()["crash_rate_episode"] == crashed.mean()


def test_auto_reset_flags_new_episodes():
    n = 16
    task = FlyToTask(n, seed=2, auto_reset=True, air_frac=1.0, extras="none")
    log, tgt = task.reset()
    pol = _Cut()
    seen = False
    for _ in range(150):
        log, tgt, fin, info = task.step(pol.act(log, tgt))
        if info["reset"].any():
            seen = True
            r = info["reset"]
            assert np.all(task.step_i[r] == 0) and not task.done[r].any()
    assert seen
    assert task.episodes()["crash"].size > 0


@pytest.mark.parametrize("spawn", ["floor", "air"])
def test_pure_spawn_modes_unchanged(spawn):
    from cfsim import CFEnv
    env = CFEnv(8, seed=0, spawn=spawn)
    env.reset()
    assert env.spawned_air.all() == (spawn == "air") and env.spawned_air.any() == (spawn == "air")
