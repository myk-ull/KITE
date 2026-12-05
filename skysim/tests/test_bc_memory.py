"""Memory pilots (bc_memory): stacked-frame MLP and GRU wrappers, checkpoints, DAgger with a stateful policy.

Fast: untrained (randomly initialised) networks, tiny rollouts.
"""
from __future__ import annotations

import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from skysim import bc_data, bc_memory, dagger  # noqa: E402
from skysim.bc_memory import NEUTRAL_PREV_ACTION, GRUPolicy, StackPolicy  # noqa: E402
from skysim.bc_policy import ACTION_HIGH, ACTION_LOW  # noqa: E402
from skysim.env import SkyEnv, batch_evaluate  # noqa: E402
from skysim.sensors import OBS_VECTOR_FIELDS, to_vector  # noqa: E402

NF = len(OBS_VECTOR_FIELDS)
LAGS = (2, 5, 12)


def _stack_ckpt(tmp_path, use_prev_action=True, name="stack.pt"):
    torch.manual_seed(1)
    rng = np.random.default_rng(1)
    n_in = NF + 3 + NF * len(LAGS)
    m = bc_memory.build_stack_model(rng.normal(size=n_in), rng.uniform(0.2, 2.0, n_in), hidden=(32, 32))
    m.obs_fields, m.lags, m.activation, m.hidden_sizes = list(OBS_VECTOR_FIELDS), LAGS, "tanh", (32, 32)
    m.use_prev_action = use_prev_action
    path = tmp_path / name
    bc_memory.save_memory_model(m, path, info={"val": {"r2": [0.1, 0.2, 0.3]}}, extra={"note": "test"})
    return m, path


def _gru_ckpt(tmp_path, every=3, name="gru.pt"):
    torch.manual_seed(2)
    rng = np.random.default_rng(2)
    m = bc_memory.build_gru_model(rng.normal(size=NF + 3), rng.uniform(0.2, 2.0, NF + 3), enc=24, hidden=16,
                                  head=24, every=every)
    with torch.no_grad():                         # make the recurrence matter (untrained weights are small)
        for p in m.parameters():
            p.mul_(3.0)
    m.obs_fields = list(OBS_VECTOR_FIELDS)
    m.cfg = dict(enc=24, hidden=16, head=24, every=every)
    path = tmp_path / name
    bc_memory.save_memory_model(m, path, info={"val": {"r2": [0.4, 0.5, 0.6]}})
    return m, path


def _stream(n=4, steps=60, seed=3, max_time_s=0.5):
    """Observation vectors of auto-resetting envs flown with fixed commands: (steps, n, NF) + done masks."""
    env = SkyEnv(n, seed=seed, scenario="gusty_turbulent", max_time_s=max_time_s, auto_reset=True)
    obs = env.reset()
    vecs, dones = [], []
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        vecs.append(to_vector(obs))
        a = np.column_stack([rng.uniform(-0.3, 0.3, n), np.full(n, 1.0), np.full(n, 0.6)])
        obs, _, _, _, info = env.step(a)
        dones.append(info["done"].copy())
    return np.stack(vecs), np.stack(dones)


def _replay(pol, vecs, dones):
    out = []
    for k in range(vecs.shape[0]):
        out.append(pol.step(vecs[k]).copy())
        pol.reset(dones[k])
    return np.stack(out)


def _rows(vecs, dones, actions):
    """(steps, n) streams -> env-major rows with episode ids / prev_action as the training code builds them."""
    steps, n = dones.shape
    ep = np.zeros((steps, n), np.int64)
    cur, nxt = np.arange(n), n
    for k in range(steps):
        ep[k] = cur
        d = np.flatnonzero(dones[k])
        cur = cur.copy()
        cur[d] = np.arange(nxt, nxt + d.size)
        nxt += d.size
    episode = ep.T.reshape(-1)
    a = actions.transpose(1, 0, 2).reshape(-1, 3)
    pa = np.vstack([a[:1], a[:-1]]).astype(np.float32)
    pa[bc_memory.episode_starts(episode)] = NEUTRAL_PREV_ACTION
    return vecs.transpose(1, 0, 2).reshape(-1, NF), pa, episode


def test_stack_policy_matches_torch_features_and_resets_only_masked(tmp_path):
    m, path = _stack_ckpt(tmp_path)
    vecs, dones = _stream()
    assert dones.any(axis=0).all()                            # every env restarted at least once
    pol = StackPolicy(path)
    acts = _replay(pol, vecs, dones)
    assert acts.shape == (60, 4, 3) and np.all(acts >= ACTION_LOW) and np.all(acts <= ACTION_HIGH)
    X, PA, episode = _rows(vecs, dones, acts)
    pos = torch.as_tensor(bc_memory.episode_pos(episode).astype(np.int64))
    with torch.no_grad():
        f = bc_memory.stack_features(torch.as_tensor(X), torch.as_tensor(PA), pos, torch.arange(X.shape[0]), LAGS)
        ref = torch.clamp(m(f), m.act_low, m.act_high).numpy()
    assert np.allclose(acts.transpose(1, 0, 2).reshape(-1, 3), ref, atol=1e-5)
    # reset(mask) clears only the masked envs: the others act exactly as without the reset
    a = StackPolicy(path)
    _replay(a, vecs[:20], np.zeros((20, 4), bool))
    b = copy.deepcopy(a)
    b.reset(np.array([True, False, True, False]))
    assert np.allclose(b.prev_a[[0, 2]], NEUTRAL_PREV_ACTION) and np.array_equal(b.prev_a[[1, 3]], a.prev_a[[1, 3]])
    ya, yb = a.step(vecs[20]), b.step(vecs[20])
    assert np.array_equal(ya[[1, 3]], yb[[1, 3]]) and not np.allclose(ya[[0, 2]], yb[[0, 2]])
    # a reset env's history is its first observation again (all differences zero), like a fresh policy
    fresh = StackPolicy(path)
    fresh.step(vecs[20])
    assert np.allclose(yb[[0, 2]], fresh.prev_a[[0, 2]], atol=1e-6)


def test_gru_policy_matches_torch_sequence_and_resets_only_masked(tmp_path):
    m, path = _gru_ckpt(tmp_path)
    vecs, dones = _stream()
    pol = GRUPolicy(path)
    acts = _replay(pol, vecs, dones)
    assert np.all(np.isfinite(acts)) and np.all(acts >= ACTION_LOW) and np.all(acts <= ACTION_HIGH)
    X, PA, episode = _rows(vecs, dones, acts)
    x = torch.as_tensor(np.concatenate([X, PA], 1).reshape(4, 60, NF + 3))
    st = torch.as_tensor(bc_memory.episode_starts(episode).reshape(4, 60))
    with torch.no_grad():
        ref = torch.minimum(torch.maximum(m.forward_seq(x, st), m.act_low), m.act_high).numpy()
        ref_b = torch.minimum(torch.maximum(m.forward_seq(x, st, burn=30), m.act_low), m.act_high).numpy()
    assert np.allclose(acts.transpose(1, 0, 2), ref, atol=1e-5)
    assert np.allclose(ref_b, ref[:, 30:], atol=1e-5)          # burn-in only drops the gradient / output
    # hidden state carries across steps: same input, different output once the GRU has updated
    g = GRUPolicy(path, n=2)
    v = np.repeat(vecs[0, :1], 2, axis=0)
    y = [g.step(v).copy() for _ in range(7)]
    assert not np.allclose(y[0], y[3]) and np.abs(g.h).sum() > 0
    # reset(mask) clears hidden state and previous action of masked envs only
    a = GRUPolicy(path)
    _replay(a, vecs[:10], np.zeros((10, 4), bool))
    h0 = a.h.copy()
    b = copy.deepcopy(a)
    b.reset(np.array([False, True, False, True]))
    assert np.all(b.h[[1, 3]] == 0) and np.array_equal(b.h[[0, 2]], h0[[0, 2]])
    assert np.allclose(b.prev_a[[1, 3]], NEUTRAL_PREV_ACTION)
    ya, yb = a.step(vecs[10]), b.step(vecs[10])
    assert np.array_equal(ya[[0, 2]], yb[[0, 2]]) and not np.allclose(ya[[1, 3]], yb[[1, 3]])
    # garbage / NaN observations still give finite in-range commands
    env = SkyEnv(4, seed=0)
    obs = env.reset()
    for pol in (GRUPolicy(path), StackPolicy(_stack_ckpt(tmp_path, name="s2.pt")[1])):
        for o in ({**obs, "ias": np.full(4, np.nan)}, {**obs, "gps_pos": obs["gps_pos"] * 1e6}):
            a = pol.act(o, env.dt_control)
            assert a.shape == (4, 3) and a.dtype == np.float64
            assert np.all(np.isfinite(a)) and np.all(a >= ACTION_LOW) and np.all(a <= ACTION_HIGH)


def test_checkpoint_roundtrip_and_load_policy(tmp_path):
    for make, cls, fmt in ((_stack_ckpt, StackPolicy, bc_memory.FORMAT_STACK),
                           (_gru_ckpt, GRUPolicy, bc_memory.FORMAT_GRU)):
        m, path = make(tmp_path)
        ck = torch.load(path, map_location="cpu", weights_only=True)
        assert ck["format"] == fmt and ck["obs_fields"] == list(OBS_VECTOR_FIELDS)
        assert ck["neutral_prev_action"] == pytest.approx(NEUTRAL_PREV_ACTION.tolist())
        assert len(ck["input_fields"]) == ck["state_dict"]["obs_mean" if fmt == bc_memory.FORMAT_STACK
                                                            else "in_mean"].shape[0]
        m2, _ = bc_memory.load_memory_model(path)
        for k, v in m.state_dict().items():
            assert torch.equal(v, m2.state_dict()[k]), k
        pol = bc_memory.load_policy(str(path), n=3)
        assert isinstance(pol, cls) and pol.stateful
        cost = bc_memory.model_cost(pol)
        n_params = sum(p.numel() for p in m.parameters())
        assert cost["params"] == n_params and cost["flops_per_step"] > 0
    m, path = _stack_ckpt(tmp_path, use_prev_action=False, name="nopa.pt")
    pol = StackPolicy(path)
    pol.step(np.zeros((2, NF), np.float32))
    y1 = pol.step(np.zeros((2, NF), np.float32))
    pol.set_executed(np.ones((2, 3)))
    assert np.allclose(pol.step(np.zeros((2, NF), np.float32)), y1)     # previous action ignored
    # a plain MLP checkpoint still loads as BCPolicy through the same entry point
    from skysim import bc_policy
    mlp = bc_policy.build_model(np.zeros(NF), np.ones(NF))
    bc_policy.save_model(mlp, tmp_path / "mlp.pt")
    assert isinstance(bc_memory.load_policy(str(tmp_path / "mlp.pt")), bc_policy.BCPolicy)


def test_stateful_policy_flies_in_env_helpers(tmp_path):
    _, path = _gru_ckpt(tmp_path)
    r = batch_evaluate("calm_standard", n=4, seed=0, max_time_s=0.6, policy="bc:" + str(path))
    assert sum(r["counts"].values()) == 4


def test_tiny_dagger_round_with_stateful_policy(tmp_path):
    _, spath = _stack_ckpt(tmp_path)
    n, steps = 4, 40
    r = dagger.rollout_scenario(str(spath), "calm_standard", n, steps, seed=5, stride=1, max_time_s=0.5,
                                return_debug=True, env_stride=2, record_prev_action=True)
    dbg = r["debug"]
    assert np.array_equal(dbg["executed"], dbg["net"])                  # beta = 0: the network flies
    # the network's actions are exactly what a fresh StackPolicy replaying the obs stream with resets produces
    env = SkyEnv(n, seed=5, scenario="calm_standard", max_time_s=0.5, auto_reset=True)
    obs = env.reset()
    pol = StackPolicy(spath)
    for k in range(steps):
        assert np.allclose(to_vector(obs), dbg["vec"][k], atol=1e-6)
        a = pol.act(obs, env.dt_control)
        assert np.allclose(a, dbg["net"][k], atol=1e-5)
        obs, _, _, _, info = env.step(a)
        pol.reset(info["done"])
    # full-rate sequences of envs 0 and 2, with the executed previous action (neutral at each flight start)
    assert r["obs"].shape == (2 * steps, NF) and r["prev_action"].shape == (2 * steps, 3)
    ex = dbg["executed"][:, ::2].transpose(1, 0, 2).reshape(-1, 3)
    want = np.vstack([ex[:1], ex[:-1]])
    st = bc_memory.episode_starts(r["episode"])
    want[st] = NEUTRAL_PREV_ACTION
    assert np.allclose(r["prev_action"], want) and st.sum() == 4         # 2 envs x 2 flights each
    assert np.allclose(r["action"], dbg["label"][:, ::2].transpose(1, 0, 2).reshape(-1, 3))
    bc_memory.check_sequences(r)
    # aggregate with the base data (prev_action derived from the expert's labels) and train both archs briefly
    base = dagger.base_dataset(bc_data.collect(envs_per_scenario=2, random_envs=0, steps=40, seed=0,
                                               scenarios=["calm_standard"]), prev_action=True)
    new = dagger.collect_round(str(spath), 1, envs_per_scenario=2, random_envs=0, steps=40, stride=1, env_stride=2,
                               record_prev_action=True, scenarios=["calm_standard"], workers=1, verbose=False)
    new.pop("stats")
    agg = dagger.aggregate(base, new)
    assert agg["prev_action"].shape == (agg["obs"].shape[0], 3) and set(np.unique(agg["round"])) == {0, 1}
    store = dagger.SequenceAggregate(base, rounds=2)                    # in-place variant: same content
    store.add(new)
    view = store.view()
    for k in dagger.SAMPLE_KEYS + ("prev_action",) + dagger.EPISODE_KEYS:
        assert np.array_equal(view[k], agg[k], equal_nan=view[k].dtype.kind == "f"), k
    assert store.cap == base["obs"].shape[0] + 2 * new["obs"].shape[0]
    bc_memory.check_sequences(agg)
    for arch, kw in (("stack", dict(lags=LAGS, epochs=1, batch=16, hidden=(16, 16))),
                     ("gru", dict(enc=16, hidden=8, head=16, every=5, epochs=1, windows=4, burn_s=0.2, win_s=0.2))):
        model, info = dagger.train_round(agg, seed=0, device="cpu", arch=arch, arch_kw=dict(kw, val_frac=0.3))
        assert info["arch"] == arch and len(info["val"]["r2"]) == 3
        p = tmp_path / f"{arch}_r1.pt"
        bc_memory.save_memory_model(model, p, info)
        pol = bc_memory.load_policy(str(p))
        assert pol.step(agg["obs"][:5]).shape == (5, 3)


def test_server_lists_and_accepts_memory_models_by_name_only():
    import server
    from skysim import bc_policy
    assert server.available_policies(False) == ["autopilot"]             # mock: autopilot only
    for ok in ("bc_stack", "bc_gru", "bc"):
        assert server._parse_policy({"policy": ok}) == ok
    for bad in ("models/bc_gru.pt", "bc:models/bc_stack.pt", "gru"):
        with pytest.raises(server.ApiError):
            server._parse_policy({"policy": bad})
    # server mirrors bc_policy (names, files, "bc" ranking) without importing torch
    assert {k: v for k, v in server.MODEL_FILES.items()} == bc_policy.MODELS
    assert server.BEST_ORDER == bc_policy.BEST_ORDER
    listed = server.available_policies(True)
    assert listed == ["autopilot"] + bc_policy.available_models()
