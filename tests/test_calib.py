"""calib/: replay engine == cfsim.adapter, calibration policy schedule/safety, prompts, log I/O, metrics, the
lag model, and the end-to-end path FlightRunner + sim_link -> runner_adapter -> fit/replay."""
import argparse
import json
import math

import numpy as np
import pytest

from calib import fit
from calib.flights import (ABORT_TILT, INJ_PITCH, INJ_ROLL, INJ_THRUST, LOW_HOLD_Z, CalibPolicy, FlightSpec,
                           Injection, ask_measurements, c1_hover, c2_out_back, c3_attitude_steps,
                           c4_thrust_steps, c5_battery, c2_windows)
from calib.logio import PH_POLICY, FlightLog, load_flight, tel_valid
from calib.replay import (STEP_GRID, flight_metrics, init_from_obs, injection_runs, plot_flight, replay,
                          step_metrics)


def hover_log(n=1, z=1.0, vbat=3.9, tilt=0.0, pos_err=0.0):
    o = np.zeros((n, 13))
    o[:, 0] = pos_err
    o[:, 2] = z
    o[:, 6] = tilt
    o[:, 12] = vbat
    return o


# ------------------------------------------------------------------------------------------------ replay engine
def test_replay_matches_cfsim_adapter(tmp_path):
    from cfsim import adapter
    from cfsim.traj_io import save_commands
    rng = np.random.default_rng(0)
    T = 60
    cmds = np.column_stack([rng.normal(0, 4, T), rng.normal(0, 4, T), rng.normal(0, 20, T),
                            41000 + rng.normal(0, 1500, T)])
    cmds[10] = np.nan                                     # one lost packet
    obs = np.array([0.1, -0.2, 0.8, 0.05, 0.0, -0.02, 1.0, -2.0, 15.0, 3.0, -2.0, 1.0, 3.9])
    ini = init_from_obs(obs)
    save_commands(tmp_path / "c.npz", "setpoint", 0.01, cmds, init_pos=ini["pos"], init_vel=ini["vel"],
                  init_rpy=ini["rpy"], init_omega=ini["omega"])
    ov = {"tau_up": 0.09, "Ixx": 1.7e-5}
    adapter.main(["--commands", str(tmp_path / "c.npz"), "--out", str(tmp_path / "o.npz"),
                  "--override", json.dumps(ov)])
    ref = np.load(tmp_path / "o.npz")
    out = replay(cmds, 0.01, ini, [ov, {}])
    np.testing.assert_allclose(out["pos"][0], ref["pos"], atol=1e-12)
    np.testing.assert_allclose(out["rpy"][0], ref["rpy"], atol=1e-12)
    np.testing.assert_allclose(out["omega"][0], ref["omega"], atol=1e-12)
    assert np.abs(out["rpy"][1] - out["rpy"][0]).max() > 1e-4      # second variant really differs


# ------------------------------------------------------------------------------------------------ policy
def test_policy_injections_and_codes():
    spec = FlightSpec("T", duration=3.0, holds=[(0.0, (0, 0, 1.0))],
                      injections=[Injection(1.0, "roll", 7.0, 0.3), Injection(2.0, "thrust", -3000.0, 0.2)])
    pol = CalibPolicy(1, spec)
    pol.reset()
    codes, acts = [], []
    while not pol.finished.all():
        a = pol.act(hover_log(), None)
        codes.append(pol.inject_code[0])
        acts.append(a[0].copy())
    codes, acts = np.array(codes), np.array(acts)
    assert len(codes) == 300
    assert np.all(codes[100:130] == INJ_ROLL) and np.all(acts[100:130, 0] == 7.0)
    assert codes[99] == 0 and codes[130] == 0
    assert np.all(codes[200:220] == INJ_THRUST)
    base = pol.events[0][1]["baseline"]
    np.testing.assert_allclose(acts[200:220, 3], base - 3000.0)
    assert [e["status"] for e in pol.events[0]] == ["done", "done"]
    assert pol.drone_meta(0)["events"][0]["k0"] == 100


def test_policy_skips_when_unsettled_and_aborts_on_tilt():
    spec = FlightSpec("T", duration=3.0, holds=[(0.0, (0, 0, 1.0))],
                      injections=[Injection(0.5, "pitch", 10.0, 0.5), Injection(2.0, "pitch", -10.0, 0.3)])
    pol = CalibPolicy(2, spec)
    pol.reset()
    for k in range(300):
        log = hover_log(2)
        if k == 50:
            log[1, 0] = 0.5                               # drone 1 far from its target at the injection start
        if k == 60:
            log[0, 7] = ABORT_TILT + 5                    # drone 0 tips over during its injection
        pol.act(log, None)
    st0 = [e["status"] for e in pol.events[0]]
    st1 = [e["status"] for e in pol.events[1]]
    assert st0 == ["aborted"]                             # abort -> the remaining injections are skipped
    assert pol.events[0][0]["nsteps_done"] == 10
    assert st1 == ["skipped", "done"]


def test_c5_stops_on_vbat_and_holds_low():
    spec = c5_battery(height=1.0, vbat_stop=3.4, max_s=60)
    pol = CalibPolicy(1, spec)
    pol.reset()
    for _ in range(300):
        pol.act(hover_log(vbat=3.45), None)
    assert not pol.finished[0]
    for _ in range(250):
        pol.act(hover_log(vbat=3.35), None)
    assert pol.finished[0] and pol.events[0][-1]["channel"] == "vbat_stop"
    # target now LOW_HOLD_Z: from z = 1 m the expert commands below-hover thrust
    a = pol.act(hover_log(z=1.0, vbat=3.35), None)
    assert pol.expert.vel_sp[0, 2] < 0 and LOW_HOLD_Z < 1.0


def test_flight_specs_are_sane():
    assert len(c3_attitude_steps().injections) == 16
    assert len(c4_thrust_steps().injections) == 24
    for f in (c1_hover(2.0), c2_out_back(), c3_attitude_steps(), c4_thrust_steps(), c5_battery()):
        d = f.to_dict()
        assert d["duration"] > 0 and d["holds"][0][0] == 0.0
        assert all(i["t0"] + i["dur"] < f.duration for i in d["injections"])
    w = c2_windows(c2_out_back())
    assert [x[0] for x in w] == ["x", "y"] and all(h[1] <= f[0] for _, h, f in w)


def test_ask_measurements_parses_cm():
    answers = iter(["12,5", "", "not weighed", ""])
    out = ask_measurements(c4_thrust_steps(), input_fn=lambda _: next(answers), print_fn=lambda *a: None)
    assert out["landing_x_m"] == pytest.approx(0.125)
    assert out["landing_y_m"] is None
    assert out["weight_kg"] is None
    answers = iter(["10", "abc", "-3", "31.4", "dusty floor"])
    out = ask_measurements(c4_thrust_steps(), input_fn=lambda _: next(answers), print_fn=lambda *a: None)
    assert out["landing_y_m"] == pytest.approx(-0.03)
    assert out["weight_kg"] == pytest.approx(0.0314)
    assert out["notes"] == "dusty floor"


def test_c1_marks_and_prompts():
    """audit-ml M3: C1 reads the TRUE position of the hovering drone at MARKs (4 s, 12 s, end), not after landing."""
    from calib.flights import mark_windows
    s10, s30 = c1_hover(1.0, hold_s=10.0), c1_hover(2.0, hold_s=30.0)
    assert s10.marks == [4.0, 9.5] and s30.marks == [4.0, 12.0, 29.5]
    assert s10.duration == 10.0 and all(t1 <= s30.duration for _, t1 in mark_windows(s30))
    keys = [k for k, _ in s30.prompts]
    assert keys[:6] == ["mark0_x_m", "mark0_y_m", "mark1_x_m", "mark1_y_m", "mark2_x_m", "mark2_y_m"]
    answers = iter(["1", "-2", "", "", "5", "6", "", "", "", ""])
    out = ask_measurements(s30, input_fn=lambda _: next(answers), print_fn=lambda *a: None)
    assert out["mark0_y_m"] == pytest.approx(-0.02) and out["mark1_x_m"] is None and out["mark2_x_m"] == 0.05
    cues = []
    pol = CalibPolicy(1, s10, cue_fn=cues.append)
    pol.reset()
    log = np.zeros((1, 13))
    log[0, 2], log[0, 12] = 1.0, 3.9
    for _ in range(1000):
        pol.act(log, None)
    assert len(cues) == 2 and cues[0].startswith("MARK 1/2")


def test_synthetic_c1_marks_use_hover_truth():
    from calib.synth import fly_synthetic
    lg = fly_synthetic(c1_hover(0.5, hold_s=10.0), n=1, seed=3)[0]
    s = fit.drift_samples([lg])
    assert len(s) == 2 and all(len(q["err"]) == 2 and q["source"] == "mark" for q in s)
    assert np.all(np.diff(np.diag(s[0]["CA"])) > 0)          # error variance grows between the MARKs
    s_land = fit.drift_samples([lg], last_mark_only=True)
    assert all(len(q["err"]) == 1 for q in s_land)
    lg.meta["calib"]["measured"] = {"landing_x_m": 0.1, "landing_y_m": 0.0}
    r = fit.drift_samples([lg])
    assert r and r[0]["source"] == "landing"


# ------------------------------------------------------------------------------------------------ io / metrics
def test_flightlog_roundtrip(tmp_path):
    K = 5
    lg = FlightLog(t=np.arange(K) * 0.01, cmd=np.ones((K, 4)), obs=np.zeros((K, 13)), obs_t=np.arange(K) * 0.01,
                   target=np.zeros((K, 3)), phase=np.full(K, PH_POLICY), inject=np.zeros(K, int),
                   meta={"flight": "C1", "calib": {"measured": {"landing_x_m": 0.1}}},
                   extra={"acc.z": np.ones(K)}, truth={"pos": np.zeros((K, 3))})
    lg.save(tmp_path / "f")
    back = load_flight(tmp_path / "f")[0]
    assert back.name == "C1" and back.measured["landing_x_m"] == 0.1
    np.testing.assert_array_equal(back.extra["acc.z"], np.ones(K))
    assert "pos" in back.truth


def test_tel_valid():
    ts = np.array([np.nan, 0.0, 0.01, 0.01, 0.02, 0.015, 0.03])
    v = np.array([1, 1, np.nan, 1, 1, 1, 1.0])
    assert tel_valid(ts, v).tolist() == [False, True, False, True, True, False, True]


def test_step_metrics_first_order():
    T = 0.05
    y = 1 - np.exp(-STEP_GRID / T)
    m = step_metrics(y, dur=0.6)
    assert m["rise_10_90"] == pytest.approx(math.log(9) * T, rel=0.02)
    assert m["t50"] == pytest.approx(math.log(2) * T, rel=0.02)


def test_lag_model_first_order_step():
    """sqrt-thrust lag: a small step behaves like a first-order lag with tau_up (rising) / tau_down (falling)."""
    tc = np.arange(0, 2.0, 0.01)
    uc = np.where((tc >= 0.5) & (tc < 1.2), 41000 * 1.01, 41000.0)
    te = np.arange(0.0, 2.0, 0.001)
    y = fit.lag_model(tc, uc, te, 0.05, 0.12, 0.0, 0.0)
    rise = (y - 41000) / 410
    k = np.searchsorted(te, 0.5 + 0.05)
    assert rise[k] == pytest.approx(1 - math.exp(-1), abs=0.03)
    k2 = np.searchsorted(te, 1.2 + 0.12)
    assert rise[k2] == pytest.approx(math.exp(-1) * (1 - math.exp(-0.7 / 0.05)), abs=0.03)


def test_drift_mle_on_known_samples():
    rng = np.random.default_rng(1)
    E = rng.uniform(5, 50, 400)
    err = rng.normal(0, 0.04 * np.sqrt(E))
    s, ci, _ = fit._sigma_mle(err, E, 0.0)
    assert s == pytest.approx(0.04, rel=0.08) and ci[0] < 0.04 < ci[1]


# ------------------------------------------------------------------------------------------------ end to end
def test_synthetic_c3_replay_and_plot(tmp_path):
    from calib.synth import fly_synthetic
    lg = fly_synthetic(c3_attitude_steps(reps=1), n=1, seed=3, nuisance_scale=0.0)[0]
    lg.save(tmp_path / "c3")
    lg = load_flight(tmp_path / "c3")[0]
    m = flight_metrics(lg)
    # nominal drone: the replay reproduces the logged attitude closely and the step metrics agree
    assert m["att_rmse_full_deg"]["roll"] < 0.6
    for ch in ("roll", "pitch"):
        d = m["steps"][ch]
        assert abs(d["log"]["rise_10_90"] / d["sim"]["rise_10_90"] - 1) < 0.15
        assert d["curve_rmse"] < 0.08
    plot_flight(lg, tmp_path / "p.png")
    assert (tmp_path / "p.png").stat().st_size > 10_000


def test_runner_sim_link_end_to_end(tmp_path):
    """C4 (2 pairs) flown by deploy.runner.FlightRunner through sim_link, read back by the runner adapter,
    measurements stored, then fit and replay run on it."""
    pytest.importorskip("deploy.runner")
    from calib import run as calib_run
    from deploy.sim_link import SimWorld
    a = calib_run.build_parser().parse_args(["C4", "--sim", "--fast", "--quiet", "--out", str(tmp_path)])
    world = SimWorld(n_drones=1, seed=3, pacing="fast", env_kwargs={"param_overrides": {"soc0": 1.0},
                                                                     "randomize": False},
                     extra_log_vars=calib_run.CALIB_EXTRA_VARS["C4"])
    spec = c4_thrust_steps(pairs=2, settle=3.0)
    res, drones = calib_run.fly_one(spec, a, world.links, world.clock, world)
    lg = load_flight(res.dir)[0]
    assert lg.name == "C4"
    assert set(lg.measured) >= {"landing_x_m", "landing_y_m"}
    done = [e for e in drones[0]["events"] if e["status"] == "done"]
    assert len(done) == 4
    runs = injection_runs(lg, INJ_THRUST)
    assert len(runs) == 4 and all(b - a == 40 for a, b, _ in runs)         # v2 steps: 0.4 s
    for (a0, b0, _), e in zip(runs, done):        # reconstructed rows carry the injected thrust
        np.testing.assert_allclose(lg.cmd[a0:b0, 3], int(e["baseline"] + e["amp"]), atol=1.0)
    assert "acc.z" in lg.extra and np.isfinite(lg.extra["acc.z"]).sum() > 100
    assert lg.meta["acc_lpf_hz"] == 0.0           # sim_link's acc.z is unfiltered
    h = fit.fit_hover_thrust([lg])
    assert h["ok"] and abs(h["u_hover"] / fit.cfsim_hover_u16() - 1) < 0.03     # nominal sim drone
    m = fit.fit_motor_tau([lg])
    assert m["ok"] and m["source"] == "acc.z"
    assert flight_metrics(lg)["thrust_cmd_median"] > 30000


def test_day1_check_expert_cli_on_sim(tmp_path, capsys):
    """audit-ml m6 day-1 gate, run as in docs/deploy.md 'Calibration': C4 through FlightRunner + sim_link, then
    calib.fit --check-expert. The --sim twin of seed 0 is a heavy / weak draw (true hover ~46 500 u16, +13 % over
    the expert's 41000), so the gate must warn (exit 3) and measure the hover within 2 %."""
    pytest.importorskip("deploy.runner")
    from calib import run as calib_run
    from calib.sweep import true_hover_u16
    calib_run.main(["C4", "--sim", "--fast", "--quiet", "--out", str(tmp_path)])
    d = next(tmp_path.iterdir())
    rc = fit.main([str(d), "--check-expert"])
    out = capsys.readouterr().out
    assert rc == 3 and "WARNING (audit-ml m6)" in out
    lg = load_flight(d)[0]
    h = fit.fit_hover_thrust([lg])
    assert abs(h["u_hover"] / true_hover_u16(lg.meta["true_params"]) - 1) < 0.02
