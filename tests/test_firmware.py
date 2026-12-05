"""Firmware stabiliser port: decode, sign conventions, mixer, PID response, watchdog, thrust lock, MIN_THRUST."""
import math

import numpy as np
import pytest
from conftest import HOVER_N, HOVER_U16, Sim

from cfsim import firmware as fw
from cfsim import state as st


def test_constants():
    # default = latest release 2026.08 (crtp_commander_rpyt.c: MIN_THRUST 1000, fminf(raw, MAX_THRUST 60000))
    assert fw.DEFAULT_FIRMWARE == "2026.08"
    assert fw.MIN_THRUST == 1000 and fw.MAX_THRUST == 60000
    assert fw.THRUST_MAX == 0.12 and fw.THRUST_MIN == pytest.approx(0.012817578393224994, abs=0)
    # master >= 0be18f4: MIN_THRUST = (uint16)(THRUST_MIN/THRUST_MAX*UINT16_MAX) = 7000 (float32 too), no cap
    m = fw.firmware_info("master")
    assert m["min_thrust"] == fw.MIN_THRUST_COMPENSATED == 7000 and m["max_thrust"] == 65535
    assert int(np.float32(m["thrust_min_n"]) / np.float32(m["thrust_max_n"]) * np.float32(65535)) == 7000
    # 2025.12: THRUST_MAX 0.1125, THRUST_MIN 0.02, RPYT 1000 / 60000
    o = fw.firmware_info("2025.12")
    assert (o["min_thrust"], o["max_thrust"], o["thrust_max_n"], o["thrust_min_n"]) == (1000, 60000, 0.1125, 0.02)
    assert fw.resolve_firmware("2025.12.1") == fw.resolve_firmware("2026.04") == "2026.08"
    with pytest.raises(ValueError):
        fw.resolve_firmware("2025.02")
    b0, b1, b2, a1, a2 = fw.lpf2p_coeffs(1000, 80)
    assert (b0, a1, a2) == pytest.approx((0.04613180, -1.30728503, 0.49181224), abs=1e-7)
    # cubic inversion round trip
    for f in (0.0128, 0.05, 0.075, 0.12, 0.2):
        assert fw.vmotor_to_thrust(fw.thrust_to_vmotor(f)) == pytest.approx(f, abs=1e-12)
    assert fw.thrust_to_vmotor(0.0306 * 9.81 / 4) == pytest.approx(2.470, abs=1e-3)


def test_hover_thrust_and_pwm():
    """research §1.4: 30.6 g hovers at thrust ~40,985 (battery-compensated force units), PWM 42,601 at 3.8 V."""
    s = Sim(pos=(0, 0, 1.0))
    for _ in range(300):
        s.run([0, 0, 0, HOVER_U16])
    assert HOVER_U16 == pytest.approx(40985, abs=2)
    pwm = s.get("pwm")[0]
    assert np.all(np.abs(pwm - 42601) <= 2)
    assert abs(s.S[0, st.POS + 2] - 1.0) < 0.005 and abs(s.S[0, st.VEL + 2]) < 0.005
    assert np.abs(np.degrees(s.rpy[0])).max() < 0.01


def _setpoint_run(cmd, t=0.3):
    s = Sim(pos=(0, 0, 1.0))
    for _ in range(int(t * 100)):
        s.run(cmd)
    return s


def test_setpoint_pitch_sign_cflib_caller():
    """cflib send_setpoint(0, +10, 0, T): cflib packs -pitch, firmware legacy pitch = -theta -> theta > 0 nose down
    -> accelerates forward (+x); stateEstimate.pitch reads ~ -10."""
    s = _setpoint_run([0, 10, 0, HOVER_U16], t=1.0)
    assert math.degrees(s.rpy[0, 1]) == pytest.approx(10, abs=1.0)
    assert s.S[0, st.VEL + 0] > 0.3
    assert s.S[0, st.OBS + 7] == pytest.approx(-math.degrees(s.rpy[0, 1]), abs=0.5)   # stateEstimate.pitch
    assert s.S[0, st.SP + 1] == pytest.approx(-10)                                      # decoded legacy pitch


def test_setpoint_roll_sign():
    """+roll = right side down -> accelerates right (-y)."""
    s = _setpoint_run([10, 0, 0, HOVER_U16], t=1.0)
    assert math.degrees(s.rpy[0, 0]) == pytest.approx(10, abs=1.0)
    assert s.S[0, st.VEL + 1] < -0.3


def test_setpoint_yawrate_sign():
    """+yawrate (cflib) = clockwise from above -> body yaw rate < 0, yaw decreasing."""
    s = _setpoint_run([0, 0, 60, HOVER_U16], t=1.0)
    assert s.S[0, st.OMEGA + 2] < 0
    assert math.degrees(s.rpy[0, 2]) < -20
    assert s.S[0, st.SP + 2] == pytest.approx(-60)


def test_mixer_signs_first_tick():
    """One PID tick after a setpoint: which motors go up/down (legacy mixer m1 = T - r + p + y ...)."""
    def pwm_after(cmd):
        s = Sim(pos=(0, 0, 1.0))
        s.run(cmd, ticks=1)
        return s.get("pwm")[0]
    p = pwm_after([10, 0, 0, HOVER_U16])           # roll right: right motors (M1, M2) down
    assert p[0] < p[2] and p[1] < p[3] and p[0] == p[1] and p[2] == p[3]
    p = pwm_after([0, 10, 0, HOVER_U16])           # nose down: front motors (M1, M4) down
    assert p[0] < p[1] and p[3] < p[2] and p[0] == p[3]
    p = pwm_after([0, 0, 90, HOVER_U16])           # cflib +yawrate (clockwise): CCW rotors M1, M3 up
    assert p[0] > p[1] and p[2] > p[3]


def test_rate_and_attitude_step_response():
    """Roll 10 deg setpoint step: fast rise, small overshoot, settles, no sustained oscillation."""
    s = Sim(pos=(0, 0, 1.5))
    roll, rate = [], []
    for _ in range(150):
        s.run([10, 0, 0, HOVER_U16])
        roll.append(math.degrees(s.rpy[0, 0]))
        rate.append(math.degrees(s.S[0, st.OMEGA]))
    roll = np.array(roll)
    t90 = np.argmax(roll >= 9.0) * 0.01
    assert 0.1 < t90 < 0.6
    assert roll.max() < 12.0                       # overshoot < 20%
    # attitude PI (ki = 3, kp = 6) leaves a slow integral tail (~kp/ki = 2 s): within 1 deg after 1 s, shrinking
    assert np.abs(roll[100:] - 10).max() < 1.0 and abs(roll[-1] - 10) < abs(roll[100] - 10)
    late = np.array(rate[60:])
    assert np.abs(late).max() < 5.0                # no oscillation in body rate


def test_rate_loop_stable_with_noise_and_slow_motors():
    """Worst-case randomisation corners stay stable at hover."""
    for tau in (0.12, 0.045):
        s = Sim(pos=(0, 0, 1.5), overrides={"tau_up": tau, "tau_down": 0.25 if tau > 0.1 else 0.06,
                                            "Ixx": 1.16e-5, "Iyy": 1.16e-5},
                extras={"sensor_noise": True, "pwm_quant": True})
        for _ in range(200):
            s.run([0, 0, 0, HOVER_U16])
        assert np.abs(np.degrees(s.rpy[0, :2])).max() < 2.0
        assert np.abs(np.degrees(s.get("omega")[0])).max() < 30


@pytest.mark.parametrize("version,min_thrust,cap", [("2026.08", 1000, 60000), ("master", 7000, 65535),
                                                   ("2025.12", 1000, 60000)])
def test_min_thrust_cutoff_and_reset(version, min_thrust, cap):
    s = Sim(pos=(0, 0, 1.0), firmware=version)
    s.run([5, 0, 0, min_thrust - 1], ticks=4)
    assert s.S[0, st.SP + 3] == 0
    assert np.all(s.get("pwm")[0] == 0)
    assert np.all(s.get("pid_i")[0] == 0)
    s2 = Sim(pos=(0, 0, 1.0), firmware=version)
    s2.run([5, 0, 0, min_thrust], ticks=4)
    assert s2.S[0, st.SP + 3] == min_thrust
    assert s2.get("pid_i")[0, 0] > 0                         # roll PID integrates (not reset)
    s5 = Sim(pos=(0, 0, 1.0), firmware=version)
    s5.run([0, 0, 0, 15000], ticks=4)                         # above THRUST_MIN of every version
    assert np.all(s5.get("pwm")[0] > 0)
    # the [1000, 7000) band: on the releases the PID keeps running (motors below THRUST_MIN stay off unless the
    # attitude controls push them up); on master the setpoint thrust is 0 -> controls 0 and PIDs reset
    s4 = Sim(pos=(0, 0, 1.0), firmware=version)
    s4.run([5, 0, 0, 3000], ticks=4)
    assert (s4.S[0, st.SP + 3] == 3000) == (min_thrust == 1000)
    assert np.any(s4.get("pid_i")[0] != 0) == (min_thrust == 1000)
    # full-scale command: capped at 60000 on the releases, passes on master
    s3 = Sim(pos=(0, 0, 1.0), firmware=version)
    s3.run([0, 0, 0, 65535], ticks=1)
    assert s3.S[0, st.SP + 3] == cap
    assert fw.rpyt_thrust(65535, version) == cap and fw.rpyt_thrust(min_thrust - 1, version) == 0


def test_firmware_2025_12_thrust_map():
    """THRUST_MAX 0.1125 N: the same force needs a 6.7 % larger u16 command; the sim hovers there."""
    hov = fw.hover_thrust_u16(firmware="2025.12")
    assert hov == pytest.approx(HOVER_U16 * 0.12 / 0.1125) and hov == pytest.approx(43717, abs=1)
    s = Sim(pos=(0, 0, 1.0), firmware="2025.12")
    for _ in range(100):
        s.run([0, 0, 0, hov])
    assert abs(s.S[0, st.VEL + 2]) < 2e-3
    pwm_25 = s.get("pwm")[0].copy()
    r = Sim(pos=(0, 0, 1.0))
    for _ in range(100):
        r.run([0, 0, 0, HOVER_U16])
    assert np.all(np.abs(pwm_25 - r.get("pwm")[0]) <= 2)     # same force -> same motor PWM


def test_thrust_lock_until_zero_packet():
    s = Sim(pos=(0, 0, 0.02), motor=np.zeros(4), unlocked=False, landed=np.array([True]))
    for _ in range(10):
        s.run([0, 0, 0, 45000])
    assert np.all(s.get("pwm")[0] == 0) and s.S[0, st.POS + 2] == pytest.approx(0.02)
    s.run([0, 0, 0, 0])                      # unlock packet
    s.run([0, 0, 0, 45000])
    assert np.all(s.get("pwm")[0] > 0)


def test_watchdog_level_out_then_lock():
    s = Sim(pos=(0, 0, 1.5))
    for _ in range(50):
        s.run([8, 0, 0, HOVER_U16])
    assert math.degrees(s.rpy[0, 0]) > 6
    nan = [np.nan] * 4
    for _ in range(45):                       # 0.45 s without packets: still holds the old setpoint
        s.run(nan)
    assert math.degrees(s.rpy[0, 0]) > 6 and s.S[0, st.LEVELOUT] == 0
    for _ in range(40):                       # > 0.5 s: level out
        s.run(nan)
    assert s.S[0, st.LEVELOUT] == 1 and abs(math.degrees(s.rpy[0, 0])) < 1.0
    assert s.S[0, st.FW_LOCK] == 0 and np.all(s.get("pwm")[0] > 0)
    for _ in range(120):                      # > 2 s: motors locked
        s.run(nan)
    assert s.S[0, st.FW_LOCK] == st.STATUS_WATCHDOG_LOCK and np.all(s.get("pwm")[0] == 0)
    s.run([0, 0, 0, HOVER_U16])               # requires reboot: stays locked
    assert np.all(s.get("pwm")[0] == 0)


def test_tumble_check_locks_on_sustained_low_thrust():
    s = Sim(pos=(0, 0, 20.0), extras={"tumble_check": True, "drag": False})
    for _ in range(150):
        s.run([0, 0, 0, 0.3 * HOVER_U16])     # 0.3 g specific force for 1.5 s
    assert s.S[0, st.FW_LOCK] == st.STATUS_TUMBLE_LOCK
    s2 = Sim(pos=(0, 0, 2.5), extras={"tumble_check": True})
    for _ in range(150):
        s2.run([0, 0, 0, 0])                  # thrust 0 = free fall: timers reset, no lock
    assert s2.S[0, st.FW_LOCK] == 0


def test_yaw_setpoint_snaps_on_zero_thrust():
    s = Sim(pos=(0, 0, 1.0), rpy=np.array([[0, 0, 0.5]]))
    for _ in range(20):
        s.run([0, 0, 90, HOVER_U16])          # yaw setpoint runs away from the current yaw
    assert abs(s.S[0, st.YAW_DES] - math.degrees(s.S[0, st.EST_RPY + 2])) > 5
    s.run([0, 0, 0, 0], ticks=2)
    assert s.S[0, st.YAW_DES] == pytest.approx(math.degrees(s.S[0, st.EST_RPY + 2]), abs=0.2)
