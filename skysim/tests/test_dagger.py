"""20-feature vector (baro - GPS height), old 19-input checkpoints, DAgger shadow labelling (fast, untrained nets)."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from skysim import bc_policy, dagger  # noqa: E402
from skysim.autopilot import Autopilot  # noqa: E402
from skysim.bc_policy import ACTION_HIGH, ACTION_LOW, BCPolicy  # noqa: E402
from skysim.env import SkyEnv, batch_evaluate  # noqa: E402
from skysim.sensors import N_OBS_VECTOR_V1, OBS_VECTOR_FIELDS, to_vector  # noqa: E402

NF = len(OBS_VECTOR_FIELDS)


def _ckpt(tmp_path, n_in, name, fields=None):
    torch.manual_seed(n_in)
    rng = np.random.default_rng(n_in)
    m = bc_policy.build_model(rng.normal(size=n_in), rng.uniform(0.5, 2.0, n_in))
    path = tmp_path / name
    bc_policy.save_model(m, path, obs_fields=fields)
    return m, path


def test_vector_has_20_fields_with_baro_minus_gps():
    assert NF == 20 and N_OBS_VECTOR_V1 == 19 and OBS_VECTOR_FIELDS[-1] == "baro_minus_gps/10"
    assert OBS_VECTOR_FIELDS[:19][:3] == ("rel_fwd/500", "rel_left/500", "rel_up/200")      # old layout in place
    env = SkyEnv(64, seed=4, scenario="random")
    obs = env.reset()
    for _ in range(30):                         # let GPS fixes age / update
        obs, *_ = env.step(np.tile([0.0, 1.0, 0.6], (64, 1)))
    v = to_vector(obs)
    assert v.shape == (64, 20) and v.dtype == np.float32 and np.all(np.isfinite(v))
    gps_now = obs["gps_pos"][:, 2] + obs["gps_vel"][:, 2] * obs["gps_age_s"]
    assert np.allclose(v[:, -1], (obs["baro_alt_agl"] - gps_now) / 10.0, atol=1e-5)
    # it measures the baro bias: correlates with the true baro error (GPS noise is only ~3 m)
    true_err = obs["baro_alt_agl"] - env.state.pos[:, 2]
    assert np.corrcoef(v[:, -1], true_err)[0, 1] > 0.6
    # rel_up still uses the baro altitude (unchanged first 19 fields)
    assert np.allclose(v[:, 2], (obs["marker"][:, 2] - obs["baro_alt_agl"]) / 200, atol=1e-6)


def test_old_19_input_checkpoint_loads_and_flies(tmp_path):
    m, path = _ckpt(tmp_path, 19, "v1.pt")
    ck = bc_policy.load_checkpoint(path)
    assert ck["obs_fields"] == list(OBS_VECTOR_FIELDS[:19])
    pol = BCPolicy(path, n=8)
    env = SkyEnv(8, seed=2, scenario="calm_standard")
    obs = env.reset()
    a = pol.act(obs, env.dt_control)
    v = to_vector(obs)
    with torch.no_grad():
        ref = torch.clamp(m(torch.as_tensor(v[:, :19])), m.act_low, m.act_high).numpy()
    assert np.allclose(a, ref, atol=1e-5)
    assert np.allclose(pol.forward(v), pol.forward(v[:, :19]))      # full or own-width input both work
    r = batch_evaluate("calm_standard", n=3, seed=0, max_time_s=0.5, policy="bc:" + str(path))
    assert sum(r["counts"].values()) == 3
    # a checkpoint asking for a field the sensors no longer produce fails with a helpful message
    _, bad = _ckpt(tmp_path, 19, "bad.pt", fields=list(OBS_VECTOR_FIELDS[:18]) + ["airspeed_knots"])
    with pytest.raises(ValueError, match="airspeed_knots"):
        BCPolicy(bad)


def test_named_models_resolve():
    assert bc_policy.resolve_model("bc_v1").endswith("bc_mlp.pt")
    assert bc_policy.resolve_model("bc_gps").endswith("bc_gps.pt")
    assert bc_policy.resolve_model("bc_dagger").endswith("bc_dagger.pt")
    assert bc_policy.resolve_model("some/path.pt") == "some/path.pt"
    best = bc_policy.best_model_name()
    if best:
        assert bc_policy.resolve_model("bc") == bc_policy.MODELS[best]


def test_dagger_shadow_labels_and_network_flies(tmp_path):
    _, path = _ckpt(tmp_path, NF, "net.pt")
    n, steps = 3, 40
    r = dagger.rollout_scenario(str(path), "calm_standard", n, steps, seed=5, stride=2, max_time_s=0.5,
                                return_debug=True)
    dbg = r["debug"]
    # the env was flown on the NETWORK's actions (beta = 0) ...
    assert np.array_equal(dbg["executed"], dbg["net"])
    # ... and the recorded labels are the autopilot's commands: autopilot-shaped, in its envelope, different
    lab = dbg["label"]
    assert lab.shape == (steps, n, 3) and np.all(np.isfinite(lab))
    assert np.all(lab >= ACTION_LOW - 1e-9) and np.all(lab <= ACTION_HIGH + 1e-9)
    assert np.mean(np.abs(lab - dbg["executed"])) > 1e-3
    # the first label is exactly what a fresh autopilot commands on the first observation
    env = SkyEnv(n, seed=5, scenario="calm_standard", max_time_s=0.5, auto_reset=True)
    obs = env.reset()
    assert np.allclose(lab[0], Autopilot(n).act(obs, env.dt_control), atol=1e-9)
    # the observation stream is the one a pure network rollout produces (labelling doesn't perturb the env)
    pol = BCPolicy(path, n=n)
    for k in range(steps):
        assert np.allclose(to_vector(obs), dbg["vec"][k], atol=1e-6)
        obs, *_ = env.step(pol.act(obs, env.dt_control))
    # stride-2 subsampling and episode bookkeeping (0.5 s = 25 steps -> every env restarts once)
    assert r["obs"].shape == (n * steps // 2, NF) and r["action"].shape == (n * steps // 2, 3)
    assert np.allclose(r["action"].reshape(n, steps // 2, 3), lab[::2].transpose(1, 0, 2))
    assert r["ep_outcome"].shape == (2 * n,) and np.sum(r["ep_outcome"] > 0) == n
    # beta = 1 executes the expert: labels == executed actions
    r1 = dagger.rollout_scenario(str(path), "calm_standard", n, 10, seed=5, beta=1.0, return_debug=True)
    assert np.allclose(r1["debug"]["executed"], r1["debug"]["label"])


def test_dagger_aggregate_and_retrain_tiny(tmp_path):
    _, path = _ckpt(tmp_path, NF, "net.pt")
    from skysim import bc_data
    base = dagger.base_dataset(bc_data.collect(envs_per_scenario=2, random_envs=0, steps=30, seed=0,
                                               scenarios=["calm_standard"]))
    new = dagger.collect_round(str(path), 1, envs_per_scenario=2, random_envs=2, steps=30, stride=3,
                               scenarios=["calm_standard", "random"], workers=1, verbose=False)
    new.pop("stats")
    agg = dagger.aggregate(base, new)
    nb, nn = base["obs"].shape[0], new["obs"].shape[0]
    assert nn == 4 * 10 and agg["obs"].shape == (nb + nn, NF)
    assert np.array_equal(np.unique(agg["round"]), [0, 1])
    assert agg["episode"][nb:].min() == base["ep_outcome"].shape[0]       # episode ids shifted, no clash
    assert agg["ep_outcome"].shape[0] == base["ep_outcome"].shape[0] + new["ep_outcome"].shape[0]
    for warm in (False, True):
        model, info = dagger.train_round(agg, init_path=str(path), warm_start=warm, epochs=1, batch=16,
                                         device="cpu", val_frac=0.3)
        assert info["n_inputs"] == NF and info["warm_start"] == warm
        p = tmp_path / f"r{int(warm)}.pt"
        bc_policy.save_model(model, p, info)
        a = BCPolicy(p).forward(agg["obs"][:5])
        assert a.shape == (5, 3) and np.all(np.isfinite(a))


def test_server_policy_whitelist():
    import server
    assert server.available_policies(False) == ["autopilot"]             # mock: autopilot only
    for ok in ("autopilot", "bc", "bc_v1", "bc_gps", "bc_dagger"):
        assert server._parse_policy({"policy": ok}) == ok
    for bad in ("bc:/etc/passwd", "models/bc_gps.pt", "../x"):
        with pytest.raises(server.ApiError):
            server._parse_policy({"policy": bad})
