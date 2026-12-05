"""Tests for skysim.env (SkyEnv, simulate_episode, batch_evaluate) and skysim.scenarios."""
import json

import numpy as np
import pytest

from skysim import env as E
from skysim.autopilot import Autopilot
from skysim.config import CONDITION_SPECS
from skysim.env import SkyEnv, batch_evaluate, simulate_episode, split_overrides
from skysim.scenarios import CONDITION_RANGES, SCENARIOS


# ---------------------------------------------------------------- scenarios / overrides
def test_scenarios_and_ranges_complete():
    for name in ("calm_standard", "hot_and_high", "cold_dense", "strong_crosswind", "gusty_turbulent",
                 "thermals", "icing_cloud", "storm", "random"):
        assert name in SCENARIOS
        sc = SCENARIOS[name]
        assert isinstance(sc["description"], str) and len(sc["description"]) > 20
        split_overrides(name)                       # every override key is routable
    assert SCENARIOS["random"]["overrides"] == {}
    for s in CONDITION_SPECS:
        assert s.name in CONDITION_RANGES
    for k in ("mass_kg", "pitot_heater"):
        r = CONDITION_RANGES[k]
        assert {"min", "max", "default", "unit"} <= set(r)


def test_override_routing_and_unknown_key():
    cond_ov, ac_ov = split_overrides("icing_cloud", {"mass": 3.4, "wind_speed_mps": 2.0})
    assert ac_ov == {"pitot_heater": False, "mass_kg": 3.4}
    assert cond_ov["wind_speed_mps"] == 2.0 and cond_ov["surface_temp_c"] == SCENARIOS["icing_cloud"]["overrides"]["surface_temp_c"]
    env = SkyEnv(16, seed=1, overrides={"mass_kg": 3.5, "pitot_heater": True, "surface_temp_c": -5})
    env.reset()
    assert np.all(env.params.mass_kg == 3.5) and np.all(env.params.pitot_heater)
    assert np.all(env.cond.surface_temp_c == -5)
    with pytest.raises(ValueError, match="unknown override"):
        SkyEnv(2, overrides={"warp_drive": 1})
    with pytest.raises(ValueError, match="unknown scenario"):
        SkyEnv(2, scenario="volcano")


def test_icing_scenario_actually_ices():
    """Cloud base inside the arena and sub-zero air: unheated pitots block on most flights."""
    r = batch_evaluate("icing_cloud", n=64, seed=0)
    assert r["pitot_blocked_pct"] > 40 and r["mean_max_ice_pct"] > 30


# ---------------------------------------------------------------- closed loop
def test_calm_success_rate():
    r = batch_evaluate("calm_standard", n=128, seed=0)
    assert r["success_pct"] >= 95.0, r
    assert r["mean_time_to_marker_s"] is not None and 10 < r["mean_time_to_marker_s"] < 90


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_every_scenario_runs_90s_without_nan(scenario):
    n = 24
    env = SkyEnv(n, seed=3, scenario=scenario, auto_reset=True)
    obs = env.reset()
    ap = Autopilot(n)
    n_done = 0
    for _ in range(int(90 / env.dt_control)):
        a = ap.act(obs, env.dt_control)
        assert np.all(np.isfinite(a))
        obs, rew, term, trunc, info = env.step(a)
        ap.reset(info["done"])
        n_done += int(info["done"].sum())
        s = env.state
        for arr in (s.pos, s.vel, s.tas, s.ice, s.soc, rew, env.air["rho"]):
            assert np.all(np.isfinite(arr))
        for k, v in obs.items():
            assert np.all(np.isfinite(v)), k
        assert np.all(np.isfinite(env.obs_vector(obs)))
    assert n_done >= n          # every env finished at least one episode in 90 s (timeout at the latest)


# ---------------------------------------------------------------- outcome classification
def _env_one(**kw):
    env = SkyEnv(1, seed=0, overrides={"wind_speed_mps": 0, "turbulence_scale": 0.3, "gust_rate_per_min": 0,
                                       "thermal_strength_mps": 0, "n_thermals": 0}, auto_reset=False, **kw)
    env.reset()
    return env


def _place(env, pos, vel):
    env.state.pos[:] = pos
    env.state.vel[:] = vel


def _run(env, action, steps=2000):
    for _ in range(steps):
        obs, r, te, tr, info = env.step(np.array([action], float))
        if info["done"][0]:
            return info
    raise AssertionError("episode did not end")


def test_outcome_reached_on_segment():
    env = _env_one()
    # marker 3 m beside the straight track: passing within the 10 m radius counts as reached
    env.marker[:] = [[100.0, 3.0, 100.0]]
    _place(env, [[60.0, 0.0, 100.0]], [[18.0, 0.0, 0.0]])
    info = _run(env, [0.0, 1.0, 0.4])
    assert info["outcome"][0] == E.REACHED
    assert info["final"]["min_dist"][0] <= E.MARKER_RADIUS
    assert info["final"]["reason"][0] == 1


def test_outcome_crashed():
    env = _env_one()
    env.marker[:] = [[-400.0, -400.0, 100.0]]
    _place(env, [[0.0, 0.0, 40.0]], [[18.0, 0.0, 0.0]])
    info = _run(env, [0.0, 0.0, 0.0])          # zero lift -> falls into the ground
    assert info["outcome"][0] == E.CRASHED
    assert info["final"]["end_pos"][0, 2] <= 0.0
    assert E.REASONS[info["final"]["reason"][0]] in E.REASONS[2:11]


def test_outcome_out_of_bounds_and_timeout():
    env = _env_one()
    env.marker[:] = [[-400.0, -400.0, 100.0]]
    _place(env, [[480.0, 0.0, 100.0]], [[18.0, 0.0, 0.0]])
    info = _run(env, [0.0, 1.0, 0.4])
    assert info["outcome"][0] == E.OUT_OF_BOUNDS
    env = _env_one(max_time_s=1.0)
    env.marker[:] = [[-400.0, -400.0, 100.0]]
    _place(env, [[0.0, 0.0, 100.0]], [[18.0, 0.0, 0.0]])
    info = _run(env, [0.0, 1.0, 0.4])
    assert info["outcome"][0] == E.TIMEOUT and info["final"]["reason"][0] == 15
    assert abs(info["t"][0] - 1.0) < 1e-6


def test_partial_auto_reset_leaves_other_envs_alone():
    n = 6
    env = SkyEnv(n, seed=5, scenario="calm_standard", auto_reset=True)
    obs = env.reset()
    for _ in range(25):
        obs, *_ = env.step(np.tile([0.0, 1.0, 0.4], (n, 1)))
    env.state.pos[0, 2] = 0.02                 # env 0 is about to hit the ground
    env.state.vel[0, 2] = -5.0
    marker_before = env.marker.copy()
    cond_before = env.cond.copy()
    t_before = env.t.copy()
    ep_before = env.episode_count.copy()
    obs, rew, term, trunc, info = env.step(np.tile([0.0, 0.0, 0.4], (n, 1)))
    assert info["done"][0] and info["outcome"][0] == E.CRASHED and not info["done"][1:].any()
    # env 0 restarted ...
    assert env.t[0] == 0.0 and env.episode_count[0] == ep_before[0] + 1
    assert not np.allclose(env.marker[0], marker_before[0])
    assert np.allclose(env.state.pos[0], obs["gps_pos"][0], atol=20)
    # ... the others continue untouched
    assert np.allclose(env.t[1:], t_before[1:] + env.dt_control)
    assert np.array_equal(env.marker[1:], marker_before[1:])
    assert np.array_equal(env.state.pos[1:], info["truth"]["pos"][1:])
    assert np.array_equal(env.state.vel[1:], info["truth"]["vel"][1:])
    for k in cond_before.field_names():
        assert np.array_equal(getattr(env.cond, k)[1:], getattr(cond_before, k)[1:])
        # info["conditions"] describes the episode that just ended, not the auto-reset one
        assert np.array_equal(getattr(info["conditions"], k), getattr(cond_before, k)), k


# ---------------------------------------------------------------- simulate_episode / batch_evaluate
FRAME_KEYS = {"t", "pos", "vel", "bank", "tas", "ias", "ias_measured", "wind", "rho", "density_altitude",
              "in_cloud", "ice", "stalled", "throttle", "soc", "load_factor", "temp_c", "pitot_blocked"}


def test_simulate_episode_schema_and_json():
    r = simulate_episode("icing_cloud", seed=2, max_time_s=40)
    s = json.dumps(r, allow_nan=False)
    assert len(s) > 1000
    for k in ("dt", "arena", "marker", "marker_radius", "conditions", "derived", "thermals", "outcome",
              "outcome_detail", "time_s", "frames"):
        assert k in r, k
    assert set(r["derived"]) >= {"cloud_base_agl_m", "surface_density", "density_altitude_m", "mean_wind_10m"}
    assert r["outcome"] in ("reached", "crashed", "out_of_bounds", "timeout")
    assert r["conditions"]["pitot_heater"] is False and "mass_kg" in r["conditions"]
    assert isinstance(r["outcome_detail"], str) and len(r["outcome_detail"]) > 10
    F = r["frames"]
    assert set(F) >= FRAME_KEYS
    m = len(F["t"])
    assert all(len(v) == m for v in F.values())
    assert abs(r["dt"] - 0.04) < 1e-9 and abs(F["t"][1] - F["t"][0] - 0.04) < 1e-6
    assert len(F["pos"][0]) == 3 and isinstance(F["in_cloud"][0], bool)


def test_simulate_episode_thermals_listed():
    r = simulate_episode("thermals", seed=0, max_time_s=5)
    assert len(r["thermals"]) == 6
    assert set(r["thermals"][0]) >= {"x", "y", "radius", "strength"}


def test_determinism_by_seed():
    a = simulate_episode("gusty_turbulent", seed=11, max_time_s=20)
    b = simulate_episode("gusty_turbulent", seed=11, max_time_s=20)
    c = simulate_episode("gusty_turbulent", seed=12, max_time_s=20)
    assert json.dumps(a) == json.dumps(b)
    assert a["frames"]["pos"] != c["frames"]["pos"]
    r1 = batch_evaluate("random", n=16, seed=4, max_time_s=20)
    r2 = batch_evaluate("random", n=16, seed=4, max_time_s=20)
    assert r1 == r2


def test_batch_evaluate_contract():
    r = batch_evaluate("strong_crosswind", n=32, seed=1, max_time_s=30)
    assert r["n"] == 32
    assert set(r["counts"]) == {"reached", "crashed", "out_of_bounds", "timeout"}
    assert sum(r["counts"].values()) == 32
    assert 0 <= r["stall_pct"] <= 100
    assert abs(r["success_pct"] + r["crashed_pct"] + r["out_of_bounds_pct"] + r["timeout_pct"] - 100) < 1e-9
    assert sum(r["failure_reasons"].values()) == 32 - r["counts"]["reached"]
    json.dumps(r, allow_nan=False)


# ---------------------------------------------------------------- stall penalty / stall-crash explanations
def test_reward_includes_small_stall_penalty():
    env = _env_one()
    env.marker[:] = [[-400.0, -400.0, 100.0]]
    _place(env, [[0.0, 0.0, 150.0]], [[18.0, 0.0, 0.0]])
    for _ in range(60):                                         # full aft stick -> stalled
        d_prev = np.linalg.norm(env.marker - env.state.pos, axis=1)
        obs, r, te, tr, info = env.step(np.array([[0.0, 4.0, 0.5]]))
        d_new = np.linalg.norm(env.marker - info["truth"]["pos"], axis=1)
    assert info["truth"]["stalled"][0]
    progress = (d_prev - d_new)[0] / 100.0
    assert r[0] == pytest.approx(progress - E.STALL_PENALTY)
    assert 0 < E.STALL_PENALTY <= 0.05                          # modest vs. +10 success / -10 crash


def test_finished_env_stats_frozen():
    """max-ice / min-SoC statistics only update while the episode is live (auto_reset=False)."""
    env = _env_one(max_time_s=0.2)
    obs = env.reset()
    while True:
        obs, r, te, tr, info = env.step(np.array([[0.0, 1.0, 0.4]]))
        if info["done"][0]:
            break
    ice0, soc0 = env.st_max_ice.copy(), env.st_min_soc.copy()
    env.state.ice[:] = 0.9
    env.state.soc[:] = 0.05
    env.step(np.array([[0.0, 1.0, 0.4]]))
    assert np.array_equal(env.st_max_ice, ice0) and np.array_equal(env.st_min_soc, soc0)


def test_low_deep_stall_crashes_and_is_explained():
    env = _env_one()
    env.marker[:] = [[-400.0, -400.0, 100.0]]
    _place(env, [[0.0, 0.0, 30.0]], [[13.0, 0.0, 0.0]])
    info = _run(env, [0.0, 4.0, 1.0], steps=3000)               # pilot holds full aft stick at 30 m
    assert info["outcome"][0] == E.CRASHED
    st = info["final"]
    assert E.REASONS[st["reason"][0]].startswith("stall")
    txt = E.describe_outcome(E.CRASHED, st, 0)
    assert "Stalled at" in txt and "still stalled when it hit the ground" in txt


def test_gust_induced_stall_is_recorded_and_explained():
    """A strong updraft at low speed stalls the wing through the AoA increment; the env records it as a
    gust-induced stall and the crash story names the gust."""
    env = _env_one()
    env.marker[:] = [[-400.0, -400.0, 100.0]]
    _place(env, [[0.0, 0.0, 8.0]], [[10.6, 0.0, 0.0]])
    real_step = env.weather.step
    k = [0]

    def gusty_step(dt, pos, airspeed, t=None):        # +6 m/s updraft ramping in over 0.3 s, at t = 0.1 s
        w = real_step(dt, pos, airspeed, t)
        k[0] += 1
        w = w.copy()
        w[:, 2] += 6.0 * np.clip((k[0] * dt - 0.1) / 0.3, 0.0, 1.0)
        return w
    env.weather.step = gusty_step
    info = _run(env, [0.0, 1.0, 0.6], steps=1000)
    st = info["final"]
    assert st["gust_stall"][0] and st["stall_dcl"][0] > E.GUST_STALL_DCL
    if info["outcome"][0] == E.CRASHED:
        assert E.REASONS[st["reason"][0]] == "stall in gust/turbulence"
        assert "updraft/turbulence raised the angle of attack" in E.describe_outcome(E.CRASHED, st, 0)
