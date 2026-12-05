"""Battery, estimator, radio, drafts."""
import math

import numpy as np
import pytest
from conftest import HOVER_N, HOVER_U16, Sim

from cfsim import battery, state as st
from cfsim.drafts import DraftField, downwash_forces
from cfsim.params import nominal_params
from cfsim.radio import link_utilisation


# ---------------------------------------------------------------- battery
def test_battery_sag_direction():
    p = nominal_params(1).arr[0]
    v0 = battery.terminal_voltage(0.9, p, 0.0)
    v_hover = battery.terminal_voltage(0.9, p, 21.8 * 0.3)
    v_full = battery.terminal_voltage(0.9, p, 21.8 * 0.6)
    assert v0 > v_hover > v_full
    assert 0.3 < v0 - v_hover < 0.5          # research §6: ~2 A, ~0.4 V sag at hover
    assert battery.ocv(1.0, 0.0) == pytest.approx(4.2) and battery.ocv(0.55, 0.0) == pytest.approx(3.94)


def test_battery_compensation_cancels_sag_and_flight_time():
    """Altitude-held hover on a full battery: PWM rises ~43k -> ~50k while thrust command stays ~41k;
    low-battery voltage (3.2 V) reached after ~6.5 min (research §6: 7 min spec, 6.5-7 to the cutoff)."""
    s = Sim(pos=(0, 0, 1.0), extras={"battery": True})
    t, pwm = 0.0, []
    while t < 600:
        z, vz = s.S[0, st.POS + 2], s.S[0, st.VEL + 2]
        s.run([0, 0, 0, HOVER_U16 + 20000 * (1.0 - z) - 8000 * vz])
        t += 0.01
        if int(round(t * 100)) % 1000 == 0:
            pwm.append(s.get("pwm")[0].mean())
        if s.S[0, st.VTERM] < battery.LOW_VOLTAGE:
            break
        assert abs(z - 1.0) < 0.05
    assert 5.5 * 60 < t < 8.0 * 60, t
    assert 42000 < pwm[0] < 44500 and pwm[-1] > 48000
    assert np.all(np.diff(pwm) > -300)       # monotone up (sag + drain)


# ---------------------------------------------------------------- estimator
def test_estimator_off_is_truth_in_takeoff_frame():
    s = Sim(pos=(1.0, 2.0, 1.0), rpy=np.array([[0.0, 0.0, 0.7]]))
    s.motor(np.full(4, HOVER_N) * [1.01, 1.0, 1.0, 1.01], ticks=300)
    assert s.S[0, st.EST_RPY + 2] == pytest.approx(s.rpy[0, 2] - 0.7, abs=1e-9)
    assert s.S[0, st.EST_POS + 2] == pytest.approx(s.S[0, st.POS + 2] - 0.02)


def test_estimator_drift_statistics():
    """Hover at 0.52 m (h = 0.5 m above the ToF reference) for 30 s with the Flow-deck error model:
    per-axis xy error std ~ sqrt(2 sigma^2 tau t) = 0.10 m (research §4.4, '±10 cm' hover reports)."""
    n = 512
    s = Sim(n=n, pos=(0, 0, 0.52), extras={"estimator": True}, seed=3)
    for _ in range(3000):
        s.motor(np.full(4, HOVER_N))
    err = s.get("est_pos")[:, :2]                 # truth stays at the takeoff spot
    sd = err.std(axis=0)
    assert np.all((sd > 0.07) & (sd < 0.14)), sd
    assert np.abs(err.mean(axis=0)).max() < 0.03
    zerr = s.get("est_pos")[:, 2] - 0.5
    assert 0.0005 < zerr.std() < 0.01
    # velocity estimate noise at h = 0.5 m: OU sigma 0.0193 (rebalanced 2026-12-04 against the slow bias term,
    # was 0.03) + the nominal bias (starts at 0 for a nominal drone, sd -> 0.0035 m/s)
    assert 0.014 < s.get("est_vel")[:, 0].std() < 0.026


def test_estimator_yaw_drift_and_bias_randomised():
    from cfsim import CFEnv
    env = CFEnv(256, seed=0, extras={"radio": False}, spawn="air")
    env.reset()
    b = env.params.est_yaw_drift
    # 2026-12-04 (fix-sim-ml, audit-ml M4): N(0, 0.1 deg/s) clipped at 0.25 deg/s (was N(0, 1 deg/min), clip 3)
    assert 0.07 < np.degrees(b.std()) < 0.13
    assert np.abs(np.degrees(b)).max() <= 0.25 + 1e-9


# ---------------------------------------------------------------- radio
def test_radio_uplink_delay_and_loss():
    s = Sim(pos=(0, 0, 1.0), extras={"radio": True},
            overrides={"up_delay": 0.005, "up_jitter": 0.0, "up_loss": 0.0, "down_loss": 0.0})
    s.run([0, 0, 0, HOVER_U16], ticks=5)       # ticks at t = 0..4 ms: not yet arrived
    assert s.S[0, st.UP_SEQ_APPLIED] == 0
    s.run([0, 0, 0, HOVER_U16], ticks=1, send=False)
    assert s.S[0, st.UP_SEQ_APPLIED] == 1 and s.S[0, st.T_RX] == pytest.approx(0.005)
    lossy = Sim(n=200, pos=(0, 0, 1.0), extras={"radio": True}, overrides={"up_loss": 0.3})
    for _ in range(20):
        lossy.run([0, 0, 0, HOVER_U16])
    frac = (lossy.S[:, st.UP_SEQ_APPLIED] > 0).mean()  # at least one of 20 packets arrived
    assert frac == 1.0
    applied_last = (lossy.S[:, st.T_RX] > 0.19).mean()
    assert 0.6 < applied_last < 0.8


def test_radio_downlink_age():
    s = Sim(n=64, pos=(0, 0, 1.0), extras={"radio": True}, overrides={"down_loss": 0.0})
    for _ in range(50):
        s.run([0, 0, 0, HOVER_U16])
    age = s.S[:, st.T] - s.S[:, st.OBS_T]
    assert np.all(age >= 0.0) and np.all(age < 0.02)
    assert s.S[:, st.OBS + 12] == pytest.approx(3.8)


def test_shared_crazyradio_pa_adds_latency():
    def mean_latency(share):
        s = Sim(n=400, pos=(0, 0, 1.0), extras={"radio": True},
                overrides={"radio_share": share, "up_delay": 0.003, "up_jitter": 0.0, "up_loss": 0.0})
        s.run([0, 0, 0, HOVER_U16], ticks=10)
        return s.S[:, st.T_RX].mean()      # arrival tick of the packet sent at t = 0 (ceil to 1 ms)
    l1, l2, l4 = mean_latency(1), mean_latency(2), mean_latency(4)
    assert l1 < l2 < l4
    # extra wait (k-1) x 1 ms slot x U[0,1], seen at the 1 kHz tick grid: ceil -> +1 ms (k=2), +2 ms mean (k=4)
    assert l2 - l1 == pytest.approx(0.001, abs=1e-6)
    assert l4 - l1 == pytest.approx(0.002, abs=0.0003)
    assert link_utilisation(2, 100, 100) == pytest.approx(0.4)


# ---------------------------------------------------------------- drafts
def test_drafts_statistics():
    rng = np.random.default_rng(0)
    d = DraftField(2000, rng, sigma_h=0.05, tau=3.0)
    for _ in range(300):
        d.step(0.01)
    v = d.velocity(np.arange(2000), np.zeros((2000, 3)))
    assert v[:, :2].std() == pytest.approx(0.05, rel=0.1)
    assert v[:, 2].std() == pytest.approx(0.025, rel=0.1)
    dm = DraftField(8, rng, sigma_h=0.05, n_modes=3)
    va = dm.velocity(np.zeros(2, int), np.array([[0, 0, 1.0], [2.0, 1.0, 1.0]]))
    assert not np.allclose(va[0], va[1])


def test_downwash_pushes_lower_drone_down():
    pos = np.array([[0, 0, 1.0], [0, 0, 1.3], [5, 5, 1.0], [5, 5, 1.0]])
    hov = np.full(4, 0.3)
    F = downwash_forces(pos, hov, hov, 2)
    assert F[0, 2] == pytest.approx(-0.09, rel=1e-6) and F[1, 2] == 0 and np.all(F[2:] == 0)
