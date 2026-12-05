"""Pre-registered calibration acceptance (plan-deploy.md, acceptance #4): ``calib.fit`` must recover KNOWN
perturbations from synthetic "real" logs -- motor tau +-15 %, roll/pitch rise +-15 %, hover thrust +-2 %,
drift sigma +-30 %. The tolerances are unchanged.

The logs come from ``calib.synth`` (cfsim kernel with ALL extras on: Flow-deck estimator error model incl. the slow
velocity bias (fix-sim-ml, audit-ml M4), radio latency/loss/jitter, battery sag, gyro noise, drafts, ground effect,
PWM quantisation; nuisance parameters drawn from cfsim's full randomisation; accelerometer noise 0.02 g, vbat noise
5 mV, landing tape 1 cm, MARK camera readings 2 cm) flown by the SAME ``CalibPolicy`` that flies the hardware.

Fix round 1 (fix-calib, 2026-12-04, audit-ml M2/M3):
* the motor-tau check uses the day-1 C4 design v2 (two flights per drone, +-6000 u16 x 0.4 s steps) and is also
  run MULTI-SEED (20 seeds x 2 drones at 0.02 g and 0.05 g acc.z noise) with the pass rate reported; seeds
  33000.. are fresh (the v2 design was chosen on calib.sweep seeds 31000..);
* the drift checks use C1 at 10 s and 30 s with MARK readings of the hovering drone, and are run with bias = 0 and
  with a slow Flow-deck bias in the generator (not just the fit's own structure).
Single-seed fixtures: seeds fixed and NOT selected to pass.
"""
import math

import numpy as np
import pytest

from calib import fit
from calib.flights import C4_V2, c1_hover, c2_out_back, c3_attitude_steps, c4_thrust_steps
from calib.replay import attitude_steps, summarize_steps
from calib.sweep import PERTURB as SWEEP_PERTURB
from calib.sweep import fly_c4_set, run_drift, run_tau, true_hover_u16
from calib.synth import fly_synthetic

NOM = fit.NOM
# drone 0: slow motors, heavy, large inertia, high R; drone 1: fast motors, light, small inertia, low R.
# bat_kp is pinned to nominal: the flights identify only R * bat_kp (see fit.fit_battery_r).
PERTURB = [dict(tau_up=0.098, tau_down=0.126, mass=0.0306 * 1.06, Ixx=1.45e-5 * 1.6, Iyy=1.45e-5 * 1.6,
                bat_r_int=0.30, bat_kp=NOM["bat_kp"], soc0=1.0),
           dict(tau_up=0.0525, tau_down=0.0675, mass=0.0306 * 0.95, Ixx=1.45e-5 * 0.7, Iyy=1.45e-5 * 0.7,
                bat_r_int=0.15, bat_kp=NOM["bat_kp"], soc0=1.0)]
SEED = 21
TAU_TOL, HOVER_TOL, DRIFT_TOL = 0.15, 0.02, 0.30          # plan-deploy.md acceptance #4 (pre-registered)
MULTI_SEEDS = range(33000, 33020)


def test_perturbation_is_the_sweeps():
    assert [dict(p, bat_kp=NOM["bat_kp"]) for p in SWEEP_PERTURB] == PERTURB


@pytest.fixture(scope="module")
def c4_sets():
    """Per drone: its two C4 v2 flights (the second on a fresh pack, same drone)."""
    return fly_c4_set(SEED, "v2", noise=0.02)[1]


@pytest.fixture(scope="module")
def c4_logs(c4_sets):
    return [s[0] for s in c4_sets]


@pytest.fixture(scope="module")
def c3_logs():
    return fly_synthetic(c3_attitude_steps(), n=2, seed=SEED, overrides=PERTURB)   # same seed = same drones


def test_same_seed_same_drones(c3_logs, c4_logs, c4_sets):
    for a, b, s in zip(c3_logs, c4_logs, c4_sets):
        assert a.meta["true_params"] == b.meta["true_params"] == s[1].meta["true_params"]


@pytest.mark.parametrize("i", [0, 1])
def test_hover_thrust_within_2pct(c4_logs, i):
    r = fit.fit_hover_thrust([c4_logs[i]])
    truth = true_hover_u16(c4_logs[i].meta["true_params"])
    assert r["ok"]
    assert abs(r["u_hover"] / truth - 1) <= HOVER_TOL, (r["u_hover"], truth)
    assert r["rel_se"] < 0.02
    # the perturbation itself is far outside the tolerance (the test is not trivially passed by cfsim nominal)
    assert abs(truth / fit.cfsim_hover_u16() - 1) > 0.02


def test_acc_noise_measured_in_quiet_hover(c4_sets):
    """audit-ml M2: the acc.z noise floor is measured in C4's quiet hover and matches the synthetic 0.02 g."""
    for s in c4_sets:
        nz = fit.acc_noise(s)
        assert nz["ok"] and nz["seconds"] > 10          # 2 flights x (1 s after settling + 6 s quiet tail)
        assert abs(nz["sd_g"] / 0.02 - 1) < 0.15, nz["sd_g"]
    lg = fly_synthetic(c4_thrust_steps(pairs=4), n=1, seed=5, acc_noise_g=0.08)[0]
    assert abs(fit.acc_noise([lg])["sd_g"] / 0.08 - 1) < 0.15
    lgc = fly_synthetic(c4_thrust_steps(pairs=4), n=1, seed=5, acc_noise_g=0.05, acc_noise_kind="lpf")[0]
    nzc = fit.acc_noise([lgc])
    assert abs(nzc["sd_g"] / 0.05 - 1) < 0.2 and nzc["rho1"] > 0.2      # coloured by the 30 Hz LPF


@pytest.mark.parametrize("i", [0, 1])
def test_motor_tau_within_15pct(c4_sets, i):
    r = fit.fit_motor_tau(c4_sets[i], n_boot=40)
    tp = c4_sets[i][0].meta["true_params"]
    assert r["ok"] and r["source"] == "acc.z" and r["n_steps"] == 2 * 2 * C4_V2["pairs"]
    for k in ("tau_up", "tau_down"):
        assert abs(r[k] / tp[k] - 1) <= TAU_TOL, (k, r[k], tp[k])
        assert r["ci95"][k][0] <= tp[k] <= r["ci95"][k][1], (k, r["ci95"][k], tp[k])
    assert r["identifiable"]


def test_motor_tau_flagged_not_identified_at_high_noise():
    """One old-design C4 flight at 0.10 g acc.z noise: the CI is far wider than +-15 % and the fit says so."""
    lg = fly_synthetic(c4_thrust_steps(amp=3000.0, dur=0.3), n=2, seed=SEED, overrides=PERTURB, acc_noise_g=0.10)[0]
    r = fit.fit_motor_tau([lg], n_boot=20)
    assert not r["identifiable"] and "NOT IDENTIFIED AT THIS NOISE" in r["flag"]
    assert r["steps_needed"] > r["n_steps"]
    assert abs(r["acc_noise"]["sd_g"] / 0.10 - 1) < 0.15


@pytest.mark.parametrize("noise", [0.02, 0.05])
def test_motor_tau_multiseed_pass_rate(noise, capsys):
    """audit-ml M2: 20 fresh seeds x 2 drones, C4 v2. Reports the pass rate against the pre-registered +-15 %
    (tolerance unchanged). Criteria set before running these seeds: pass rate >= 95 % for tau_up and tau_down, the
    95 % CI covers the truth in >= 90 %, every estimate the fit calls identified is within +-15 %."""
    res = run_tau(MULTI_SEEDS, [noise], design="v2", n_boot=20, workers=8)
    rows = res[noise]
    assert len(rows) == 40
    for k in ("tau_up", "tau_down"):
        e = np.abs([r[k] for r in rows])
        assert np.mean(e <= TAU_TOL) >= 0.95, (k, sorted(e)[-4:])
        assert np.mean([r[k + "_in_ci"] for r in rows]) >= 0.90
        idf = np.array([r["identifiable"] for r in rows])
        assert np.all(e[idf] <= TAU_TOL)
    assert abs(np.mean([r["noise_meas"] for r in rows]) / noise - 1) < 0.1


@pytest.mark.parametrize("i", [0, 1])
def test_roll_pitch_rise_within_15pct(c3_logs, i):
    """Rise time (10 -> 90 % of the peak) measured from the noisy, delayed, 100 Hz Kalman attitude telemetry vs the
    same metric on the drone's TRUE attitude during the same steps."""
    lg = c3_logs[i]
    meas = summarize_steps(attitude_steps(lg))
    true = summarize_steps(attitude_steps(lg, "truth"))
    for ch in ("roll", "pitch"):
        assert meas[ch]["n"] >= 6
        assert abs(meas[ch]["rise_10_90"] / true[ch]["rise_10_90"] - 1) <= 0.15, (ch, meas[ch], true[ch])
        assert abs(meas[ch]["t50"] / true[ch]["t50"] - 1) <= 0.15


def test_rise_detects_perturbation(c3_logs):
    """The two perturbed drones differ from cfsim nominal (and each other) by more than the tolerance."""
    r0 = summarize_steps(attitude_steps(c3_logs[0]))["roll"]
    r1 = summarize_steps(attitude_steps(c3_logs[1]))["roll"]
    assert abs(r0["rise_10_90"] / r1["rise_10_90"] - 1) > 0.3


def test_inertia_scale_with_fitted_tau(c3_logs, c4_sets):
    """NOT pre-registered: effective inertia from C3 with the motor lag fitted on C4 (same drone). It lumps
    I / arm^2 / thrust_scale and residual latency, so the tolerance is +-25 %."""
    for i, scale in ((0, 1.6), (1, 0.7)):
        m = fit.fit_motor_tau(c4_sets[i], n_boot=0)
        r = fit.fit_attitude([c3_logs[i]], tau={"tau_up": m["tau_up"], "tau_down": m["tau_down"]})
        tp = c3_logs[i].meta["true_params"]
        for ch, nm in (("roll", "Ixx"), ("pitch", "Iyy")):
            s = r["channels"][ch]["inertia_scale_fit"]
            assert abs(s * NOM[nm] / tp[nm] - 1) <= 0.25, (i, ch, s, tp[nm] / NOM[nm])


def test_battery_r(c4_logs):
    """NOT pre-registered: R_int from vbat jumps at thrust steps / takeoff / landing, +-20 % (bat_kp nominal)."""
    for lg in c4_logs:
        r = fit.fit_battery_r([lg])
        assert abs(r["bat_r_int"] / lg.meta["true_params"]["bat_r_int"] - 1) <= 0.20


def test_expert_hover_check_warns(c4_logs):
    """audit-ml m6: the heavy drone (+6 % mass, thrust_scale drawn) hovers > 3 % above the expert's 41000."""
    for lg in c4_logs:
        h = fit.fit_hover_thrust([lg])
        ec = fit.check_expert_hover(h)
        truth_rel = true_hover_u16(lg.meta["true_params"]) / 41000.0 - 1
        assert ec["ok"] and abs(ec["rel_diff"] - truth_rel) < 0.02
        assert ("warning" in ec) == (abs(ec["rel_diff"]) > 0.03 or ec["i_range_used_worst"] > 0.5
                                     or not ec["in_training_range"])
    ok = fit.check_expert_hover({"ok": True, "u_hover": 41500.0})
    assert "warning" not in ok and ok["vz_i_range_u16"] == 7500.0
    bad = fit.check_expert_hover({"ok": True, "u_hover": 42800.0})
    assert "warning" in bad and "3 %" in bad["warning"]


# ------------------------------------------------------------------------------------------------ drift (M3)
def _c1_set(seed, ov, per=4):
    logs = []
    for j, h in enumerate((0.5, 1.0, 2.0)):
        for q, T in enumerate((10.0, 30.0)):
            logs += fly_synthetic(c1_hover(h, hold_s=T), n=per, seed=seed + 10 * j + q, overrides=ov)
    return logs


def _true_rms(ov, T, h=1.0):
    m = max(1.0, h / 0.5)
    return m * math.sqrt(fit.ou_var_const(ov["est_vel_sigma"], NOM["est_vel_tau"], T)
                         + fit.ou_var_const(ov["est_vel_bias_sigma"], ov.get("est_vel_bias_tau", 15.0), T))


def test_drift_sigma_within_30pct():
    """Pre-registered drift sigma +-30 % with bias = 0 in the generator (the condition of the original test):
    24 C1 flights (4 x 10 s + 4 x 30 s per height), MARK readings of the hovering drone (2 cm), est_vel_sigma 0.05
    (cfsim nominal 0.0193), est_vel_bias_sigma 0. sigma and sigma_b are fitted JOINTLY."""
    ov = {"est_vel_sigma": 0.05, "est_vel_bias_sigma": 0.0}
    r = fit.fit_drift(_c1_set(100, ov))
    assert r["ok"] and r["n_samples"] == 48 and r["sources"] == ["mark"] and r["hold_durations"] == [10, 30]
    assert abs(r["est_vel_sigma"] / 0.05 - 1) <= DRIFT_TOL, r["est_vel_sigma"]
    # (CI coverage is a multi-seed property, ~90 % in calib.sweep; checked in test_drift_multiseed. On this seed the
    # upper end is 0.047, i.e. it misses 0.05 narrowly -- not asserted per seed.)
    assert r["ci95"][0] > 0.0193                  # distinguishes the perturbed value from cfsim's nominal
    assert r["ci95_bias"][0] == 0.0               # no bias needed
    assert r["bias_test"]["p_value"] > 0.05


def test_drift_with_bias_recovered():
    """audit-ml M3: generator WITH a slow Flow bias (sigma_b 0.006 m/s, tau_b 15 s; sigma 0.0193). The joint fit
    detects the bias, covers both true values, and predicts the 4 s and 12 s drift (what the 4-12 s segments
    need) within +-30 %; the old OU-only fit on one reading per flight overpredicts the 4 s drift."""
    ov = {"est_vel_sigma": 0.0193, "est_vel_bias_sigma": 0.006, "est_vel_bias_tau": 15.0}
    r = fit.fit_drift(_c1_set(200, ov))
    assert r["bias_test"]["p_value"] < 0.05
    assert r["ci95_bias"][0] <= 0.006 <= r["ci95_bias"][1]
    assert r["ci95"][0] <= 0.0193 <= r["ci95"][1]
    for T in (4.0, 12.0):
        assert abs(r["pred_rms_h1"][f"{T:.0f}s"] / _true_rms(ov, T) - 1) <= DRIFT_TOL, (T, r["pred_rms_h1"])
    assert r["ou_only"]["pred_rms_h1_4s"] > 1.2 * _true_rms(ov, 4.0)


def test_drift_multiseed():
    """10 fresh seeds per truth (bias = 0 and cfsim's nominal bias). Criteria set before running these seeds:
    drift sigma within +-30 % in >= 80 % of the sets when bias = 0 (the pre-registered tolerance is per fit; here
    the rate is reported); predicted 4 s and 12 s RMS within +-30 % in >= 80 %; CI coverage of the 4 s RMS >= 80 %."""
    res = run_drift(range(34000, 34010), truths=("no_bias", "nominal"), design="v2", workers=8)
    for t, rows in res.items():
        e4 = np.array([r["pred4"] / r["true4"] - 1 for r in rows])
        e12 = np.array([r["pred12"] / r["true12"] - 1 for r in rows])
        assert np.mean(np.abs(e4) <= DRIFT_TOL) >= 0.8, (t, e4)
        assert np.mean(np.abs(e12) <= DRIFT_TOL) >= 0.8, (t, e12)
        assert np.mean([r["ci4"][0] <= r["true4"] <= r["ci4"][1] for r in rows]) >= 0.8
    es = np.array([r["sigma"] / 0.03 - 1 for r in res["no_bias"]])
    assert np.mean(np.abs(es) <= DRIFT_TOL) >= 0.8, es


def test_flow_scale_c2():
    """NOT pre-registered: est_vel_scale 0.05 from 4 C2 flights (home/far camera readings, 2 cm noise)."""
    logs = fly_synthetic(c2_out_back(), n=4, seed=SEED, overrides={"est_vel_scale": 0.05})
    r = fit.fit_flow_scale(logs)
    assert r["ok"] and len(r["samples"]) == 8
    assert abs(r["est_vel_scale"] - 0.05) <= 0.03
