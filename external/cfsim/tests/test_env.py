"""CFEnv: API, takeoff from the floor through the full default pipeline, reset(mask), auto-reset, determinism,
multi-drone worlds, comparison adapter."""
import json
import subprocess
import sys

import numpy as np
import pytest
from conftest import HOVER_U16

from cfsim import CFEnv, OBS_FIELDS, obs_to_flu
from cfsim import state as st
from cfsim.config import Room


def altitude_hold(obs, z_ref=1.0, roll=0.0, pitch=0.0, base=HOVER_U16, damp=0.0):
    """Altitude PD on stateEstimate.z/vz; optional horizontal velocity damping (deg per m/s) in the takeoff frame:
    cflib +pitch accelerates +x, +roll accelerates -y."""
    n = obs.shape[0]
    z, vz = obs[:, 2], obs[:, 5]
    th = np.clip(base + 25000 * (z_ref - z) - 10000 * vz, 0, 60000)
    return np.column_stack([roll + damp * obs[:, 4], pitch - damp * obs[:, 3], np.zeros(n), th])


def test_obs_layout_and_reset():
    env = CFEnv(8, seed=0)
    obs = env.reset()
    assert obs.shape == (8, 13) and len(OBS_FIELDS) == 13
    assert np.allclose(obs[:, :3], [0, 0, 0], atol=1e-9)        # takeoff frame, sitting on the floor
    assert np.all((obs[:, 12] > 3.6) & (obs[:, 12] < 4.25))     # pm.vbat
    flu = obs_to_flu(obs)
    assert flu.shape == obs.shape


def test_takeoff_hover_full_pipeline_default_extras():
    """Default extras (noise, Flow-deck estimator, radio, battery, drafts, ground effect, PWM quant, tumble check,
    randomised params): a simple altitude hold on the telemetry takes off from the floor and hovers."""
    # no walls: spawns are only 0.5 m from a wall and the modelled estimator-bias drift of this simple velocity
    # damper is 0.3 m median / 1 m max after 6 s, so a wall hit would only test spawn luck
    env = CFEnv(64, seed=1, max_time_s=30, room=Room(walls=False))
    obs = env.reset()
    zs = []
    for k in range(600):
        obs, r, term, trunc, info = env.step(altitude_hold(obs, base=env.params.hover_thrust_u16(), damp=10.0))
        assert not term.any(), info["status"][term]
        zs.append(info["truth"]["pos"][:, 2])
    zs = np.array(zs)
    assert np.all(np.abs(zs[-100:] - 1.02).max(axis=0) < 0.2)
    assert np.all(info["truth"]["landed"] == 0)


def test_roll_pitch_commands_move_in_takeoff_frame():
    env = CFEnv(16, seed=2, extras="none", spawn="air", spawn_yaw="random")
    obs = env.reset()
    for _ in range(80):
        obs, *_ = env.step(altitude_hold(obs, z_ref=obs[:, 2], roll=5.0, pitch=5.0, base=HOVER_U16))
    assert np.all(obs[:, 3] > 0.2)      # +pitch -> forward (+x of the takeoff frame)
    assert np.all(obs[:, 4] < -0.2)     # +roll -> right (-y)
    assert np.all(obs[:, 7] < -3)       # stateEstimate.pitch = -theta


def test_reset_mask_only_affects_masked():
    env = CFEnv(6, seed=0, spawn="air")
    obs = env.reset()
    for _ in range(20):
        obs, *_ = env.step(altitude_hold(obs))
    S_before = env.S.copy()
    P_before = env.P.copy()
    m = np.array([True, False, True, False, False, False])
    env.reset(m)
    assert np.array_equal(env.S[~m], S_before[~m]) and np.array_equal(env.P[~m], P_before[~m])
    assert np.all(env.S[m, st.T] == 0)          # time restarted (state.T)
    assert not np.array_equal(env.S[m], S_before[m])


def _run(seed, parallel, n=96, steps=60):
    env = CFEnv(n, seed=seed, spawn="air", parallel=parallel)
    obs = env.reset()
    rng = np.random.default_rng(5)
    out = []
    for _ in range(steps):
        a = altitude_hold(obs)
        a[:, :3] += rng.normal(0, 5, (n, 3))
        obs, r, te, tr, info = env.step(a)
        out.append(info["truth"]["pos"])
    return np.array(out), obs


def test_determinism_and_parallel_equals_serial():
    a, oa = _run(7, True)
    b, ob = _run(7, True)
    c, oc = _run(7, False)
    d, _ = _run(8, True)
    assert np.array_equal(a, b) and np.array_equal(oa, ob)
    assert np.array_equal(a, c) and np.array_equal(oa, oc)
    assert not np.array_equal(a, d)


def test_crash_terminates_and_auto_resets():
    env = CFEnv(4, seed=0, room=Room(size_x=2.0, size_y=2.0), spawn="air", extras="none")
    obs = env.reset()
    ep0 = env.episode_count.copy()
    done_seen = False
    for _ in range(300):
        a = altitude_hold(obs, pitch=25.0)
        obs, r, term, trunc, info = env.step(a)
        if term.any():
            done_seen = True
            assert np.all(info["status"][term] == 2)       # wall
            assert info["final_obs"] is not None
            assert np.all(env.episode_count[term] == ep0[term] + 1)
            assert np.all(env.S[term, st.T] == 0)
            break
    assert done_seen


def test_truncation_at_max_time():
    env = CFEnv(2, seed=0, max_time_s=0.5, spawn="air", extras="none")
    obs = env.reset()
    for k in range(50):
        obs, r, term, trunc, info = env.step(altitude_hold(obs))
    assert trunc.all() and not term.any()


def test_multi_drone_world_shares_drafts_and_resets_together():
    env = CFEnv(8, seed=0, drones_per_world=2, spawn="air", extras={"drafts": True, "downwash": True})
    env.reset()
    assert env.radio_share == 2 and np.all(env.params.radio_share == 2)
    obs, *_, info = env.step(altitude_hold(env.obs))
    air = info["truth"]["air_vel"]
    assert np.allclose(air[0], air[1]) and not np.allclose(air[0], air[2])
    S1 = env.S.copy()
    env.reset(np.array([True] + [False] * 7))        # resets the whole world (drones 0 and 1)
    assert np.all(env.S[:2, st.T] == 0) and np.array_equal(env.S[2:], S1[2:])


def test_adapter_cli_roundtrip(tmp_path):
    from cfsim.traj_io import load_trajectory, save_commands
    cmd = tmp_path / "c.npz"
    out = tmp_path / "o.npz"
    save_commands(cmd, "setpoint", 0.01, np.tile([0, 10, 0, HOVER_U16], (30, 1)), init_pos=(0, 0, 1.0))
    r = subprocess.run([sys.executable, "-m", "cfsim.adapter", "--commands", str(cmd), "--out", str(out),
                        "--extras", '{"ground_effect": true}', "--override", '{"motor_tau": 0.05}'],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    d = load_trajectory(out)
    assert d["t"].shape == (31,) and d["pos"].shape == (31, 3) and d["quat"].shape == (31, 4)
    assert d["rpy"][-1, 1] > 0 and d["vel"][-1, 0] > 0           # cflib +pitch = nose down, forward
    assert d["meta"]["extras"]["ground_effect"] and not d["meta"]["extras"]["radio"]
    assert d["meta"]["params"]["tau_up"] == 0.05
    pp = subprocess.run([sys.executable, "-m", "cfsim.adapter", "--print-params"], capture_output=True, text=True)
    j = json.loads(pp.stdout.strip().splitlines()[-1])
    assert j["mass"] == pytest.approx(0.0306) and j["g"] == pytest.approx(9.81)
