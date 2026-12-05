"""runtime/ (numpy-only policy API): obs builder, expert sign conventions and closed-loop flight, MLP export."""
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from runtime.expert import FIRMWARE_GAINS, PositionExpert  # noqa: E402
from runtime.mlp import MLPPolicy  # noqa: E402
from runtime.obs import (ACTION_HIGH, ACTION_LOW, OBS_DIM, PREV_ACTION_RESET, action_to_norm, build_obs,  # noqa: E402
                         norm_to_action)


def _log(n=1, pos=(0, 0, 1.0), vel=(0, 0, 0), rpy=(0, 0, 0), gyro=(0, 0, 0), vbat=3.9):
    return np.tile(np.r_[pos, vel, rpy, gyro, vbat], (n, 1)).astype(float)


def test_runtime_imports_numpy_only():
    code = ("import sys; import runtime.obs, runtime.expert, runtime.mlp; "
            "bad = [m for m in ('numba', 'torch', 'cfsim') if m in sys.modules]; assert not bad, bad")
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


def test_obs_shapes_and_signs():
    log = _log(3, pos=(1.0, 2.0, 0.5), vel=(0.1, -0.2, 0.3), rpy=(10.0, 5.0, 90.0), gyro=(30.0, -60.0, 90.0))
    tgt = np.array([[1.5, 2.0, 1.0]] * 3)
    last = np.array([[20.0, -20.0, 90.0, 60000.0]] * 3)
    o = build_obs(log, tgt, last)
    assert o.shape == (3, OBS_DIM) and o.dtype == np.float32
    np.testing.assert_allclose(o[0, 0:3], [0.5, 0.0, 0.5], atol=1e-6)
    np.testing.assert_allclose(o[0, 3:6], [0.1, -0.2, 0.3], atol=1e-6)
    np.testing.assert_allclose(o[0, 6], np.radians(10.0), rtol=1e-6)
    np.testing.assert_allclose(o[0, 7], -np.radians(5.0), rtol=1e-6)      # legacy pitch (nose up +) -> FLU
    np.testing.assert_allclose(o[0, 8:10], [1.0, 0.0], atol=1e-6)          # sin, cos of 90 deg
    np.testing.assert_allclose(o[0, 10:13], np.radians([30.0, -60.0, 90.0]), rtol=1e-6)
    np.testing.assert_allclose(o[0, 13:15], [0.5, 0.1], atol=1e-6)
    np.testing.assert_allclose(o[0, 15:19], [1.0, -1.0, 1.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(norm_to_action(action_to_norm(last)), last)
    np.testing.assert_allclose(norm_to_action(np.array([[-1, -1, -1, -1], [1, 1, 1, 1]])), [ACTION_LOW, ACTION_HIGH])
    np.testing.assert_allclose(action_to_norm(PREV_ACTION_RESET[None])[0, 3], -37500 / 22500)


@pytest.mark.parametrize("gains", [{}, FIRMWARE_GAINS])
def test_expert_sign_conventions(gains):
    ex = PositionExpert(1, **gains)
    log = _log(pos=(0, 0, 1.0))

    def act(target, lg=log):
        ex.reset()
        return ex.act(lg, np.array([target]))[0]
    a = act((1.0, 0, 1.0))           # target ahead (+x, yaw 0) -> cflib +pitch (nose down, forward)
    assert a[1] > 5 and abs(a[0]) < 1e-9
    a = act((0, 1.0, 1.0))           # target left (+y) -> cflib -roll (left side down)
    assert a[0] < -5 and abs(a[1]) < 1e-9
    a = act((0, 0, 2.0))             # target above -> more than hover-base thrust
    assert a[3] > ex.g["thrust_base"] + 10000
    a = act((0, 0, 0.5))
    assert a[3] < ex.g["thrust_base"]
    # yaw rotates the target into the body frame: yaw +90 deg (nose along +y), target +y -> forward pitch
    a = act((0, 1.0, 1.0), _log(pos=(0, 0, 1.0), rpy=(0, 0, 90.0)))
    assert a[1] > 5 and abs(a[0]) < 1e-6
    # yaw +10 deg (CCW) with yaw target 0 -> turn clockwise = cflib +yawrate
    a = act((0, 0, 1.0), _log(pos=(0, 0, 1.0), rpy=(0, 0, 10.0)))
    assert a[2] > 0
    # limits: 20 deg, thrust within [thrustMin, 2026.08 cap]
    a = act((50.0, 50.0, 50.0))
    assert abs(a[0]) <= 20 + 1e-9 and abs(a[1]) <= 20 + 1e-9 and a[3] <= 60000
    a = act((0, 0, -50.0))
    assert a[3] >= ex.g["thrust_min"]


def test_expert_takeoff_guard():
    ex = PositionExpert(1)
    ex.reset()
    a = ex.act(_log(pos=(0, 0, 0.0)), np.array([[2.0, 1.0, 1.0]]))[0]
    assert abs(a[0]) < 1e-9 and abs(a[1]) < 1e-9 and a[3] == 60000


@pytest.mark.parametrize("spawn", ["air", "floor"])
def test_expert_hovers_and_reaches_target_in_cfsim(spawn):
    from cfsim import CFEnv
    from cfsim.task import truth_takeoff_frame
    n = 4
    env = CFEnv(n, seed=3, spawn=spawn, extras="none", randomize=False, auto_reset=False, max_time_s=30)
    obs = env.reset()
    ex = PositionExpert(n)
    ex.reset()
    h0 = obs[:, 2].copy()
    for _ in range(300):              # hold the spawn point (air) / take off to 0.6 m (floor)
        tgt = np.column_stack([np.zeros(n), np.zeros(n), np.maximum(h0, 0.6)])
        obs, _, term, _, info = env.step(ex.act(obs, tgt))
    p = truth_takeoff_frame(info["truth"])
    assert not term.any()
    assert np.all(np.linalg.norm(p - tgt, axis=1) < 0.05)
    tgt = tgt + np.array([0.8, -0.5, 0.4])
    for _ in range(400):
        obs, _, term, _, info = env.step(ex.act(obs, tgt))
    p = truth_takeoff_frame(info["truth"])
    assert not env.finished.any()
    assert np.all(np.linalg.norm(p - tgt, axis=1) < 0.05)


def test_mlp_export_roundtrip_numpy_vs_torch(tmp_path):
    torch = pytest.importorskip("torch")
    from train import bc
    rng = np.random.default_rng(0)
    m = 4000
    obs = rng.normal(size=(m, OBS_DIM)).astype(np.float32)
    lab = norm_to_action(np.tanh(obs[:, :4] * 0.5)).astype(np.float32)
    ex, info = bc.train(obs, lab, np.arange(m) // 40, epochs=1, batch=512, device="cpu", verbose=False)
    path = tmp_path / "m.npz"
    bc.export(str(path), ex, {"test": True})
    pol = MLPPolicy.load(path)
    assert pol.meta["test"] is True
    # torch reference forward with the exported weights
    net = bc.build_model()
    lin = [l for l in net if hasattr(l, "weight")]
    with torch.no_grad():
        for i, l in enumerate(lin):
            l.weight.copy_(torch.as_tensor(ex[f"W{i}"].T))
            l.bias.copy_(torch.as_tensor(ex[f"b{i}"]))
        x = torch.as_tensor((obs[:256] - ex["obs_mean"]) / ex["obs_std"])
        ref = torch.clamp((1 + bc.OUT_MARGIN) * torch.tanh(net(x)), -1, 1).numpy()
    np.testing.assert_allclose(pol.forward_norm(obs[:256]), ref, atol=2e-5)
    # act(): keeps and resets the last action
    log = _log(5)
    tgt = np.zeros((5, 3))
    a1 = pol.act(log, tgt)
    assert a1.shape == (5, 4)
    np.testing.assert_allclose(pol.last_action, a1)
    pol.reset(np.array([True, False, False, False, False]))
    np.testing.assert_allclose(pol.last_action[0], PREV_ACTION_RESET)
    np.testing.assert_allclose(pol.last_action[1], a1[1])
    np.testing.assert_allclose(pol.forward(build_obs(log, tgt, np.tile(PREV_ACTION_RESET, (5, 1))))[1:],
                               np.tile(pol.forward(build_obs(log[:1], tgt[:1], PREV_ACTION_RESET[None])), (4, 1)),
                               rtol=1e-6)
