"""MLP #2 "track" runtime (plan-track.md build contract items 2-4): TrackingExpert, obs v3, MLPPolicy v3, warm start;
and MLP #1 stays untouched (file hash, PositionExpert and MLP #1 outputs vs golden outputs of the pre-MLP-#2 code)."""
import hashlib
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from runtime.expert import FIRMWARE_GAINS, PositionExpert, TrackingExpert  # noqa: E402
from runtime.mlp import MLPPolicy, file_sha256, warm_start_v3  # noqa: E402
from runtime.obs import FEATURES_V2, FEATURES_V3, OBS_DIM_V2, OBS_DIM_V3, build_obs  # noqa: E402
from track_golden_seq import N, run_expert, run_policy, seq  # noqa: E402

MLP1 = os.path.join(ROOT, "models", "fly", "student.npz")
MLP1_SHA256 = "618f6dd30e7c89331edb3a24efd1d9aaa29e918170e3ab211304277581ec55bd"
GOLDEN = os.path.join(ROOT, "tests", "data", "track_golden_mlp1.npz")


def _log(n=1, pos=(0, 0, 1.0), vel=(0, 0, 0), rpy=(0, 0, 0), gyro=(0, 0, 0), vbat=3.9):
    return np.tile(np.r_[pos, vel, rpy, gyro, vbat], (n, 1)).astype(float)


# ------------------------------------------------------------------------------------------------ MLP #1 untouched
def test_mlp1_file_byte_identical():
    h = hashlib.sha256(open(MLP1, "rb").read()).hexdigest()
    assert h == MLP1_SHA256
    assert file_sha256(MLP1) == MLP1_SHA256


@pytest.mark.parametrize("gi", [0, 1])
def test_position_expert_outputs_unchanged(gi):
    g = np.load(GOLDEN)
    logs, tg = seq(10 + gi)
    a, i = run_expert(PositionExpert(N, **([{}, FIRMWARE_GAINS][gi])), logs, tg)
    np.testing.assert_array_equal(a, g[f"expert_act{gi}"])
    np.testing.assert_array_equal(i, g[f"expert_integ{gi}"])
    # an (N, 6) target is accepted and its velocity ignored
    a6, _ = run_expert(PositionExpert(N, **([{}, FIRMWARE_GAINS][gi])), logs,
                       np.concatenate([tg, np.full(tg.shape, 0.4)], 2))
    np.testing.assert_array_equal(a6, g[f"expert_act{gi}"])


def test_mlp1_outputs_unchanged():
    g = np.load(GOLDEN)
    logs, tg = seq(10)
    np.testing.assert_allclose(run_policy(MLPPolicy.load(MLP1, N), logs, tg), g["mlp1_act"], rtol=0, atol=1e-6)
    # v2 policy given (N, 6) targets: velocity ignored
    tg6 = np.concatenate([tg, np.full(tg.shape, -0.3)], 2)
    np.testing.assert_allclose(run_policy(MLPPolicy.load(MLP1, N), logs, tg6), g["mlp1_act"], rtol=0, atol=1e-6)


# ------------------------------------------------------------------------------------------------ TrackingExpert
@pytest.mark.parametrize("gi", [0, 1])
def test_tracking_expert_equals_position_expert_at_zero_velocity(gi):
    g = np.load(GOLDEN)
    logs, tg = seq(10 + gi)
    gains = [{}, FIRMWARE_GAINS][gi]
    for t in (tg, np.concatenate([tg, np.zeros(tg.shape)], 2)):      # (N, 3) and (N, 6) with v = 0
        a, i = run_expert(TrackingExpert(N, **gains), logs, t)
        np.testing.assert_allclose(a, g[f"expert_act{gi}"], rtol=0, atol=1e-9)
        np.testing.assert_allclose(i, g[f"expert_integ{gi}"], rtol=0, atol=1e-12)


def test_tracking_expert_feedforward():
    ex = TrackingExpert(1)
    pe = PositionExpert(1)
    log = _log(pos=(0, 0, 1.0))
    for v, check in (((0.5, 0, 0), lambda a: a[1] > 5),            # +x marker velocity -> nose down (cflib +pitch)
                     ((0, 0.5, 0), lambda a: a[0] < -5),           # +y -> cflib -roll
                     ((0, 0, 0.5), lambda a: a[3] > 41000 + 5000)):  # +z -> more thrust
        ex.reset()
        a = ex.act(log, np.array([[0, 0, 1.0, *v]]))[0]
        assert check(a), (v, a)
        np.testing.assert_allclose(ex.vel_sp[0], v, atol=1e-12)    # on the marker: v_sp = marker velocity
    # yaw 90 deg: a +y world velocity is body-forward -> +pitch
    ex.reset()
    a = ex.act(_log(rpy=(0, 0, 90.0)), np.array([[0, 0, 1.0, 0, 0.5, 0]]))[0]
    assert a[1] > 5 and abs(a[0]) < 1e-6
    # clamp applies to PID + FF (|v_sp| <= 1.1 per axis)
    ex.reset()
    ex.act(log, np.array([[2.0, 0, 1.0, 0.5, 0, 0]]))
    np.testing.assert_allclose(ex.vel_sp[0, 0], 1.1)
    pe.reset()
    pe.act(log, np.array([[2.0, 0, 1.0]]))
    np.testing.assert_allclose(pe.vel_sp[0, 0], 1.1)
    # takeoff guard: no x/y feed-forward on the floor
    ex.reset()
    a = ex.act(_log(pos=(0, 0, 0.0)), np.array([[1.0, 1.0, 1.0, 0.5, 0.5, 0.0]]))[0]
    assert abs(a[0]) < 1e-9 and abs(a[1]) < 1e-9
    assert ex.metadata["task"] == "track"


def test_tracking_expert_removes_steady_lag_in_cfsim():
    """Marker moving at 0.4 m/s along x: PositionExpert lags ~v/kp = 0.2 m, TrackingExpert follows."""
    from cfsim import CFEnv
    n = 2
    lag = {}
    for cls in (PositionExpert, TrackingExpert):
        env = CFEnv(n, seed=5, spawn="air", spawn_yaw=0.0, extras="none", randomize=False, auto_reset=False,
                    max_time_s=30)
        obs = env.reset()
        ex = cls(n)
        ex.reset()
        p0 = obs[:, 0:3].copy()
        d = -np.sign(env.truth()["pos"][:, 0])[:, None]      # move towards the room centre (spawn yaw 0)
        v = 0.4
        for k in range(500):
            t = k / 100
            if k < 100:
                tg = np.column_stack([p0, np.zeros((n, 3))])
            else:
                tg = np.column_stack([p0 + d * np.array([v * (t - 1.0), 0, 0]), d * np.array([v, 0, 0])])
            obs, _, term, _, info = env.step(ex.act(obs, tg))
        assert not env.finished.any()
        lag[cls.__name__] = float(np.mean(d[:, 0] * (tg[:, 0] - obs[:, 0])))
    assert lag["PositionExpert"] > 0.15
    assert abs(lag["TrackingExpert"]) < 0.03


# ------------------------------------------------------------------------------------------------ obs v3
def test_obs_v3_layout():
    log = _log(2, pos=(1.0, 2.0, 0.5), rpy=(0, 0, 90.0))
    integ = np.array([[0.1, 0.2, 0.3, 0.4]] * 2)
    last = np.zeros((2, 4))
    t6 = np.array([[1.5, 2.0, 1.0, 0.3, -0.2, 0.1]] * 2)
    o3 = build_obs(log, t6, last, 3, integ)
    o2 = build_obs(log, t6[:, :3], last, 2, integ)
    assert o3.shape == (2, OBS_DIM_V3) and OBS_DIM_V3 == 26 and FEATURES_V3[:23] == FEATURES_V2
    np.testing.assert_array_equal(o3[:, :OBS_DIM_V2], o2)
    np.testing.assert_allclose(o3[0, 23:26], [0.3, -0.2, 0.1], atol=1e-7)   # takeoff frame, like dx/dy (no yaw)
    np.testing.assert_allclose(o3[0, 0:3], [0.5, 0.0, 0.5], atol=1e-7)
    np.testing.assert_array_equal(build_obs(log, t6, last, 2, integ), o2)    # v2 ignores the velocity
    np.testing.assert_array_equal(build_obs(log, t6[:, :3], last, 3, integ)[:, 23:], 0.0)
    with pytest.raises(ValueError):
        build_obs(log, t6, last, 3)                                         # v3 needs integ
    with pytest.raises(ValueError):
        build_obs(log, np.zeros((2, 4)), last, 3, integ)


# ------------------------------------------------------------------------------------------------ MLPPolicy v3
def test_warm_start_equals_mlp1_for_any_target_velocity():
    p3 = warm_start_v3(MLP1, new_mean=[0.05, -0.02, 0.0], new_std=[0.3, 0.3, 0.1])
    m3, m1 = MLPPolicy(p3), MLPPolicy.load(MLP1)
    assert m3.obs_version == 3 and m3.task == "track" and m3.metadata["obs_version"] == 3
    assert m3.metadata["warm_start_from"] == MLP1_SHA256 and m3.metadata["max_target_speed"] == 0.5
    assert m3.W[0].shape == (26, 128) and np.all(m3.W[0][23:] == 0)
    np.testing.assert_array_equal(m3.W[0][:23], m1.W[0])
    np.testing.assert_array_equal(m3.obs_mean[:23], m1.obs_mean)
    np.testing.assert_array_equal(m3.obs_std[:23], m1.obs_std)
    rng = np.random.default_rng(0)
    x = (rng.normal(size=(4000, 23)) * m1.obs_std + m1.obs_mean).astype(np.float32)
    for v in (np.zeros((4000, 3)), rng.uniform(-0.5, 0.5, (4000, 3)), rng.uniform(-5, 5, (4000, 3))):
        np.testing.assert_array_equal(m3.forward(np.concatenate([x, v.astype(np.float32)], 1)), m1.forward(x))
    # closed sequence with a still marker: identical actions to MLP #1 ((N, 3) and (N, 6) targets)
    g = np.load(GOLDEN)
    logs, tg = seq(10)
    m3 = MLPPolicy(p3, N)
    np.testing.assert_allclose(run_policy(m3, logs, tg), g["mlp1_act"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(run_policy(m3, logs, np.concatenate([tg, np.zeros(tg.shape)], 2)), g["mlp1_act"],
                               rtol=0, atol=1e-6)


def test_policy_v3_save_load_and_shadow(tmp_path):
    p3 = warm_start_v3(MLP1)
    path = tmp_path / "w.npz"
    np.savez(path, **p3)
    pol = MLPPolicy.load(path, 3)
    assert type(pol.shadow).__name__ == "TrackingExpert"
    log = _log(3)
    a = pol.act(log, np.array([[0, 0, 1.0, 0.5, 0, 0]] * 3))
    assert a.shape == (3, 4) and np.all(np.isfinite(a))
    # the shadow integrators include the feed-forward (differ from a PositionExpert's after one step)
    pe = PositionExpert(3)
    pe.reset()
    pe.act(log, np.array([[0, 0, 1.0]] * 3))
    assert not np.allclose(pol.shadow.integral_features(), pe.integral_features())
    # tampered weights are refused (hash in metadata)
    p3["W1"] = p3["W1"] * 1.01
    with pytest.raises(ValueError):
        MLPPolicy(p3)


def test_runtime_still_numpy_only():
    code = ("import sys; import runtime.obs, runtime.expert, runtime.mlp; "
            "from runtime.expert import TrackingExpert; from runtime.mlp import warm_start_v3; "
            "bad = [m for m in ('numba', 'torch', 'cfsim') if m in sys.modules]; assert not bad, bad")
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


def test_bc_train_warm_init_starts_from_mlp1():
    pytest.importorskip("torch")
    from train import bc
    init = warm_start_v3(MLP1, [0.0, 0.0, 0.0], [0.2, 0.2, 0.1])
    m1 = MLPPolicy.load(MLP1)
    rng = np.random.default_rng(1)
    m = 3000
    x = np.concatenate([(rng.normal(size=(m, 23)) * m1.obs_std + m1.obs_mean),
                        rng.uniform(-0.5, 0.5, (m, 3))], 1).astype(np.float32)
    lab = m1.forward(x[:, :23]).astype(np.float32)           # labels = MLP #1's own outputs
    ex, info = bc.train(x, lab, np.arange(m) // 30, epochs=1, batch=512, lr=1e-12, lr_min=1e-12, device="cpu",
                        verbose=False, obs_version=3, init=init)
    np.testing.assert_array_equal(ex["obs_mean"], init["obs_mean"])
    np.testing.assert_array_equal(ex["obs_std"], init["obs_std"])
    np.testing.assert_allclose(ex["W0"], init["W0"], atol=1e-6)
    assert max(info["val_mse_init"]) < 1e-8                   # before training it already reproduces MLP #1


def test_v3_marker_speed_clamp():
    p3 = warm_start_v3(MLP1)
    log = _log(2)
    fast = np.array([[0, 0, 1.0, 1.6, 0, -1.2]] * 2)           # 2 m/s
    capped = fast.copy()
    capped[:, 3:] *= 0.5 / 2.0
    a = MLPPolicy(p3, 2)
    b = MLPPolicy(p3, 2)
    a.reset(), b.reset()
    for _ in range(5):
        np.testing.assert_array_equal(a.act(log, fast), b.act(log, capped))
    np.testing.assert_allclose(a.shadow.integral_features(), b.shadow.integral_features())
    slow = np.array([[0, 0, 1.0, 0.3, 0.0, -0.4]] * 2)           # exactly 0.5 m/s: untouched
    c, d = MLPPolicy(p3, 2), MLPPolicy(p3, 2)
    c.reset(), d.reset()
    ex = TrackingExpert(2)
    ex.reset()
    c.act(log, slow)
    ex.act(log, slow)
    np.testing.assert_array_equal(c.shadow.integral_features(), ex.integral_features())
