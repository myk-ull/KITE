"""Behaviour cloning: dataset collection, MLP policy wrapper, checkpoint round trip (fast: tiny data, untrained nets)."""
from __future__ import annotations

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from skysim import bc_data, bc_policy  # noqa: E402
from skysim.bc_policy import ACTION_HIGH, ACTION_LOW, BCPolicy  # noqa: E402
from skysim.env import OUTCOMES, SkyEnv, batch_evaluate, simulate_episode  # noqa: E402
from skysim.sensors import OBS_VECTOR_FIELDS  # noqa: E402

NF = len(OBS_VECTOR_FIELDS)


@pytest.fixture(scope="module")
def tiny():
    # max_time 0.5 s = 25 control steps, 60 steps -> every env finishes 2 flights and starts a 3rd
    return bc_data.collect_scenario("calm_standard", n_envs=4, steps=60, seed=0, max_time_s=0.5)


@pytest.fixture()
def ckpt(tmp_path):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    m = bc_policy.build_model(rng.normal(size=NF), rng.uniform(0.5, 2.0, NF))
    path = tmp_path / "bc.pt"
    bc_policy.save_model(m, path, info={"val": {"r2": np.array([0.5, 0.5, 0.5])}}, extra={"note": "test"})
    return m, path


def test_collect_shapes_dtypes_and_episode_bookkeeping(tiny):
    d = tiny
    assert d["obs"].shape == (240, len(OBS_VECTOR_FIELDS)) and d["obs"].dtype == np.float32
    assert d["action"].shape == (240, 3) and d["action"].dtype == np.float32
    assert d["episode"].shape == (240,) and d["t"].shape == (240,)
    assert np.all(np.isfinite(d["obs"])) and np.all(np.isfinite(d["action"]))
    assert np.all(d["action"] >= ACTION_LOW - 1e-6) and np.all(d["action"] <= ACTION_HIGH + 1e-6)
    # 4 envs x (2 finished + 1 running) episodes; finished ones are 25 steps long and timed out
    assert d["ep_outcome"].shape == (12,)
    assert np.sum(d["ep_outcome"] == OUTCOMES.index("timeout")) == 8 and np.sum(d["ep_outcome"] == 0) == 4
    lens = np.bincount(d["episode"], minlength=12)
    assert np.all(lens[d["ep_outcome"] > 0] == 25) and np.all(lens[d["ep_outcome"] == 0] == 10)
    # samples of one episode are contiguous and time-ordered starting at t = 0
    for e in range(12):
        idx = np.flatnonzero(d["episode"] == e)
        assert np.all(np.diff(idx) == 1)
        assert d["t"][idx[0]] == 0.0 and np.all(np.diff(d["t"][idx]) > 0)


def test_collect_mix_and_episode_split(tmp_path):
    d = bc_data.collect(envs_per_scenario=2, random_envs=3, steps=20, seed=1, scenarios=["storm", "random"])
    names = list(d["scenario_names"])
    assert d["obs"].shape[0] == (2 + 3) * 20
    assert set(np.unique(d["scenario"])) == {names.index("storm"), names.index("random")}
    assert np.array_equal(d["ep_scenario"][d["episode"]], d["scenario"])
    path = tmp_path / "ds.npz"
    bc_data.save(d, path)
    d2 = bc_data.load(path)
    assert np.array_equal(d2["obs"], d["obs"]) and list(d2["obs_fields"]) == list(OBS_VECTOR_FIELDS)
    tr, va = bc_data.split_episodes(d2, val_frac=0.4, seed=0)
    assert np.all(tr ^ va) and va.any() and tr.any()
    assert not set(d2["episode"][tr]) & set(d2["episode"][va])     # whole episodes held out


def test_policy_interface_ranges_and_batching(ckpt):
    _, path = ckpt
    env = SkyEnv(16, seed=3, scenario="random")
    obs = env.reset()
    pol = BCPolicy(path, n=16)
    a = pol.act(obs, env.dt_control, obs["marker"])
    assert a.shape == (16, 3) and a.dtype == np.float64 and np.all(np.isfinite(a))
    assert np.all(a >= ACTION_LOW) and np.all(a <= ACTION_HIGH)
    assert pol.reset(np.ones(16, bool)) is None and pol.reset() is None
    # batched rows are independent: acting on a subset gives the same rows
    sub = {k: (v[:5] if isinstance(v, np.ndarray) and v.shape[:1] == (16,) else v) for k, v in obs.items()}
    assert np.allclose(pol.act(sub, env.dt_control), a[:5], atol=1e-6)
    # extreme / garbage inputs still give in-range, finite commands
    big = pol.forward(np.full((3, NF), 1e6, np.float32))
    nan = pol.act({**obs, "ias": np.full(16, np.nan)}, env.dt_control)
    for x in (big, nan):
        assert np.all(np.isfinite(x)) and np.all(x >= ACTION_LOW) and np.all(x <= ACTION_HIGH)


def test_output_saturates_exactly_at_range_limits(ckpt, tmp_path):
    m, _ = ckpt
    with torch.no_grad():
        m.net[-1].weight.zero_()
        m.net[-1].bias.copy_(torch.tensor([10.0, -10.0, 10.0]))   # tanh -> +-1 -> beyond range -> clipped
    p = tmp_path / "sat.pt"
    bc_policy.save_model(m, p)
    a = BCPolicy(p).forward(np.zeros((2, NF), np.float32))
    assert np.allclose(a, [[ACTION_HIGH[0], ACTION_LOW[1], ACTION_HIGH[2]]] * 2)


def test_save_load_roundtrip_matches_torch(ckpt):
    m, path = ckpt
    ck = bc_policy.load_checkpoint(path)
    assert ck["format"] == "skysim-bc-mlp-v1" and ck["obs_fields"] == list(OBS_VECTOR_FIELDS)
    assert ck["info"]["val"]["r2"] == [0.5, 0.5, 0.5] and ck["extra"]["note"] == "test"
    m2, _ = bc_policy.load_model(path)
    for k, v in m.state_dict().items():
        assert torch.equal(v, m2.state_dict()[k]), k
    x = np.random.default_rng(1).normal(size=(64, NF)).astype(np.float32) * 2
    with torch.no_grad():
        ref = torch.minimum(torch.maximum(m(torch.as_tensor(x)), m.act_low), m.act_high).numpy()
    assert np.allclose(BCPolicy(path).forward(x), ref, atol=1e-5)


def test_bc_flies_closed_loop_in_env_helpers(ckpt):
    _, path = ckpt
    r = batch_evaluate("calm_standard", n=4, seed=0, max_time_s=1.0, policy="bc:" + str(path))
    assert r["n"] == 4 and sum(r["counts"].values()) == 4
    r2 = batch_evaluate("calm_standard", n=4, seed=0, max_time_s=1.0, policy=BCPolicy(path))
    assert r2["counts"] == r["counts"]
    traj = simulate_episode("calm_standard", seed=0, policy=BCPolicy(path), max_time_s=1.0)
    assert traj["outcome"] in OUTCOMES and len(traj["frames"]["t"]) > 10


@pytest.mark.skipif(not os.path.exists(bc_policy.DEFAULT_MODEL_PATH), reason="no trained models/bc_mlp.pt")
def test_trained_model_loads_and_is_in_range():
    pol = BCPolicy(bc_policy.DEFAULT_MODEL_PATH)        # the original 19-input v1 model
    ck = bc_policy.load_checkpoint(bc_policy.DEFAULT_MODEL_PATH)
    n_in = len(ck["obs_fields"])
    assert len(pol.layers) == len(ck["hidden"]) + 1 and pol.layers[0][0].shape == (n_in, ck["hidden"][0])
    env = SkyEnv(8, seed=0)
    a = pol.act(env.reset(), env.dt_control)
    assert a.shape == (8, 3) and np.all(a >= ACTION_LOW) and np.all(a <= ACTION_HIGH)
