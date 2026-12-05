"""fix-sim-ml (2026-12-04): battery eta centring (audit-ml M5) and the slow Flow-deck velocity bias (audit-ml M4)."""
import numpy as np
import pytest
from conftest import HOVER_N, Sim

from cfsim import state as st
from cfsim.battery import terminal_voltage
from cfsim.params import PARAM_NOMINAL, PIDX, nominal_params, sample_params


# ---------------------------------------------------------------- battery (M5)
def test_bat_kp_scale0_is_nominal_and_draws_centred():
    nom = PARAM_NOMINAL[PIDX["bat_kp"]]
    assert nom == pytest.approx(24.0 / 1.10)
    p0 = sample_params(np.random.default_rng(0), 8, scale=0.0).bat_kp
    assert np.allclose(p0, nom)
    p1 = sample_params(np.random.default_rng(1), 20000).bat_kp
    assert p1.min() >= 24.0 / 1.2 - 1e-9 and p1.max() <= 24.0 / 1.0 + 1e-9
    assert 0.4 < np.mean(p1 > nom) < 0.6          # was 1.0 with the off-centre eta


def _hover_v(P, soc):
    return np.array([terminal_voltage(float(soc[i]), P[i], P[i, PIDX["bat_kp"]] * P[i, PIDX["mass"]] * P[i, PIDX["g"]])
                     for i in range(P.shape[0])])


def test_healthy_full_pack_hovers_above_3v3():
    """ASSUMPTION until C4/C5: a full pack never hovers at <= 3.3 V, also at the worst R x bat_kp x mass corner."""
    P = sample_params(np.random.default_rng(2), 20000).arr
    assert _hover_v(P, np.ones(P.shape[0])).min() > 3.4
    worst = nominal_params(1).arr.copy()
    worst[0, PIDX["bat_r_int"]] = 0.30
    worst[0, PIDX["bat_kp"]] = 24.0
    worst[0, PIDX["mass"]] = 0.0320
    worst[0, PIDX["bat_ocv_offset"]] = -0.03
    worst[0, PIDX["bat_i_idle"]] = 0.35
    assert _hover_v(worst, [1.0])[0] > 3.3


# ---------------------------------------------------------------- Flow-deck slow bias (M4)
def test_bias_params_randomised_and_include_zero():
    p = sample_params(np.random.default_rng(3), 20000)
    sb = p.est_vel_bias_sigma
    assert sb.min() < 0.0005 and sb.max() <= 0.008 + 1e-12
    assert 5.0 <= p.est_vel_bias_tau.min() and p.est_vel_bias_tau.max() <= 30.0
    z = p.est_vel_bias_x0
    assert abs(z.mean()) < 0.05 and 0.9 < z.std() < 1.1 and np.abs(z).max() <= 3.0
    n = sample_params(np.random.default_rng(3), 4, scale=0.0)
    assert np.all(n.est_vel_bias_x0 == 0.0) and np.allclose(n.est_vel_bias_sigma, 0.0035)


def test_bias_initial_state_from_params():
    s = Sim(n=3, overrides={"est_vel_bias_sigma": 0.01, "est_vel_bias_x0": 2.0, "est_vel_bias_y0": -1.0})
    assert np.allclose(s.get("vb"), [[0.02, -0.01]] * 3)


@pytest.mark.parametrize("h,mult", [(0.5, 1.0), (1.0, 2.0)])
def test_constant_bias_integrates_with_height_multiplier(h, mult):
    """No OU noise, frozen bias (tau huge): the estimate walks off at mult * b * t in the estimate frame."""
    ov = {"est_vel_sigma": 0.0, "est_vel_scale": 0.0, "est_yaw_drift": 0.0, "est_vel_bias_sigma": 0.01,
          "est_vel_bias_tau": 1e9, "est_vel_bias_x0": 1.0, "est_vel_bias_y0": -2.0}
    s = Sim(n=1, pos=(0, 0, h + 0.02), extras={"estimator": True}, overrides=ov)
    for _ in range(500):                                    # 5 s
        s.motor(np.full(4, HOVER_N))
    true_xy = s.get("pos")[0, :2]                           # takeoff spot at (0, 0), heading 0
    err = s.get("est_pos")[0, :2] - true_xy
    expect = mult * np.array([0.01, -0.02]) * 5.0
    assert err == pytest.approx(expect, abs=0.012), (err, expect)


def test_bias_ou_stationary_statistics():
    """Stationary start and slow OU: the across-drone sd of vb stays at est_vel_bias_sigma, and its autocorrelation
    after 5 s is exp(-5/tau)."""
    rng = np.random.default_rng(4)
    n = 2000
    ov = {"est_vel_bias_sigma": 0.01, "est_vel_bias_tau": 10.0,
          "est_vel_bias_x0": np.clip(rng.normal(size=n), -3, 3), "est_vel_bias_y0": np.clip(rng.normal(size=n), -3, 3)}
    s = Sim(n=n, pos=(0, 0, 1.0), extras={"estimator": True}, overrides=ov)
    vb0 = s.get("vb")
    for _ in range(500):
        s.motor(np.full(4, HOVER_N))
    vb1 = s.get("vb")
    assert vb1.std(axis=0) == pytest.approx([0.01, 0.01], rel=0.08)
    rho = np.mean(vb0 * vb1) / np.sqrt(np.mean(vb0 ** 2) * np.mean(vb1 ** 2))
    assert rho == pytest.approx(np.exp(-0.5), abs=0.04)


def test_thirty_second_drift_budget_unchanged():
    """The rebalanced OU + bias keep the population-rms 30 s hover drift at the pre-2026-12-04 level
    (OU only, est_vel_sigma ~ U(0.015, 0.06), tau 0.2 s): 13.7 / 27.5 / 55 cm per axis at 0.5 / 1 / 2 m."""
    from train.flow_drift import analytic, ou_int_var
    old_es2 = (0.06 ** 3 - 0.015 ** 3) / (3 * 0.045)
    for h in (0.5, 1.0, 2.0):
        old = max(1.0, h / 0.5) * np.sqrt(old_es2 * ou_int_var(0.2, 30.0))
        new, _ = analytic(30.0, h)
        assert new == pytest.approx(old, rel=0.01)
        # the shape changed: less drift over a 4 s segment than before (bias grows ~T, OU ~sqrt(T))
        old4 = max(1.0, h / 0.5) * np.sqrt(old_es2 * ou_int_var(0.2, 4.0))
        assert analytic(4.0, h)[0] < old4


def test_estimator_off_ignores_bias():
    s = Sim(n=1, pos=(0, 0, 1.0), overrides={"est_vel_bias_sigma": 0.05, "est_vel_bias_x0": 3.0})
    for _ in range(100):
        s.motor(np.full(4, HOVER_N))
    assert s.get("est_pos")[0, 0] == pytest.approx(s.get("pos")[0, 0], abs=1e-9)
    assert st.FIELDS["vb"][1] == 2


# ---------------------------------------------------------------- obs v2, policy metadata (m5, shared interface)
def _random_export(obs_version, seed=0):
    from runtime.obs import ACTION_OFFSET, ACTION_SCALE, OBS_VERSIONS, obs_dim
    rng = np.random.default_rng(seed)
    d = obs_dim(obs_version)
    ex = {"W0": rng.normal(0, 0.1, (d, 8)).astype(np.float32), "b0": np.zeros(8, np.float32),
          "W1": rng.normal(0, 0.1, (8, 4)).astype(np.float32), "b1": np.zeros(4, np.float32),
          "obs_mean": np.zeros(d, np.float32), "obs_std": np.ones(d, np.float32),
          "act_scale": ACTION_SCALE.copy(), "act_offset": ACTION_OFFSET.copy(), "out_margin": np.float64(0.05),
          "activation": np.array("tanh"), "obs_spec_version": np.int64(obs_version), "obs_dim": np.int64(d),
          "features": np.array(OBS_VERSIONS[obs_version])}
    return ex


def test_build_obs_v1_default_unchanged_and_v2():
    from runtime.obs import OBS_DIM, OBS_DIM_V2, build_obs
    log = np.zeros((2, 13))
    log[:, 12] = 3.9
    v1 = build_obs(log, np.ones((2, 3)), np.zeros((2, 4)))
    assert v1.shape == (2, OBS_DIM) == (2, 19)
    integ = np.array([[0.1, 1.0, -2.0, 3.0]] * 2)
    v2 = build_obs(log, np.ones((2, 3)), np.zeros((2, 4)), obs_version=2, integ=integ)
    assert v2.shape == (2, OBS_DIM_V2) == (2, 23)
    assert np.array_equal(v2[:, :19], v1) and np.allclose(v2[:, 19:], integ)
    with pytest.raises(ValueError):
        build_obs(log, np.ones((2, 3)), np.zeros((2, 4)), obs_version=2)


def test_expert_metadata_and_integral_features():
    from runtime.expert import PositionExpert
    ex = PositionExpert(3)
    assert ex.metadata["firmware"] == "2026.08" and ex.metadata["cmd_hz"] == 100
    log = np.zeros((3, 13))
    log[:, 2] = 1.0
    for _ in range(50):
        ex.act(log, np.array([[0.5, 0.0, 1.2]] * 3))
    f = ex.integral_features()
    assert f.shape == (3, 4)
    # vz integral: ki_z 15 x integ, integ clamped at the vz i-limit 0.5 -> |f| <= 7.5 (thrust / 1000)
    assert np.all(np.abs(f[:, 3]) <= 15 * 0.5 + 1e-9) and np.all(f[:, 0] > 0) and np.all(f[:, 1] > 0)
    ex.reset(np.array([True, False, False]))
    f2 = ex.integral_features()
    assert np.all(f2[0] == 0) and np.allclose(f2[1:], f[1:])


def test_policy_metadata_roundtrip_hash_and_old_files(tmp_path):
    from runtime.mlp import MLPPolicy, weights_hash
    from train.bc import export, make_metadata
    ex = _random_export(2)
    info = {"sample_age_ms": {"p50": 12.0, "p95": 19.5},
            "env": {"firmware": "2026.08", "cmd_hz": 100, "drones_on_dongle": 2}}
    md = make_metadata(ex, info, trained="2026-12-04")
    for k in ("obs_version", "firmware", "cmd_hz", "drones_on_dongle", "train_sample_age_ms", "trained",
              "git_free_hash"):
        assert k in md
    assert md["obs_version"] == "v2" and md["git_free_hash"] == weights_hash(ex)
    path = tmp_path / "p.npz"
    export(str(path), ex, {"round": 0}, md)
    pol = MLPPolicy.load(path, 2)
    assert pol.metadata == md and pol.obs_version == 2 and pol.path == str(path)
    a = pol.act(np.zeros((2, 13)), np.zeros((2, 3)))
    assert a.shape == (2, 4)
    bad = dict(ex)
    bad["W0"] = bad["W0"] + 1.0
    export(str(tmp_path / "bad.npz"), bad, {}, md)
    with pytest.raises(ValueError, match="git_free_hash"):
        MLPPolicy.load(tmp_path / "bad.npz")
    v1 = _random_export(1)
    export(str(tmp_path / "old.npz"), v1, {})          # no metadata_json (pre-2026-12-04 export)
    old = MLPPolicy.load(tmp_path / "old.npz")
    assert old.metadata == {} and old.obs_version == 1


def test_v2_policy_shadow_matches_labelling_expert(tmp_path):
    """The v2 student's own integrator features equal those of the expert that labels its rollouts."""
    from cfsim.task import FlyToTask
    from runtime.expert import PositionExpert
    from runtime.mlp import MLPPolicy
    from train.bc import export, make_metadata
    ex = _random_export(2, seed=1)
    ex["W1"] *= 0.0                                     # hover-ish constant output: keeps the drones alive
    ex["b1"] = np.array([0.0, 0.0, 0.0, 0.16], np.float32)
    info = {"sample_age_ms": {"p50": 1.0, "p95": 2.0},
            "env": {"firmware": "2026.08", "cmd_hz": 100, "drones_on_dongle": 2}}
    export(str(tmp_path / "s.npz"), ex, {}, make_metadata(ex, info))
    n = 16
    task = FlyToTask(n, seed=5, auto_reset=False)
    pol = MLPPolicy.load(tmp_path / "s.npz", n)
    lab = PositionExpert(n)
    log, tgt = task.reset()
    pol.reset()
    lab.reset()
    for _ in range(150):
        lab.act(log, tgt)
        a = pol.act(log, tgt)
        assert np.array_equal(lab.integral_features(), pol.shadow.integral_features())
        log, tgt, fin, info_ = task.step(a)
