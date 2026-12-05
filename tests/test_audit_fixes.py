"""Regression tests for the docs/audit.md findings (firmware versions, NaN/inf actions, watchdog after landing,
radio sharing, deployment helper, integrator energy, PWM quantisation)."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
from conftest import HOVER_N, HOVER_U16, Sim

from cfsim import CFEnv
from cfsim import firmware as fw
from cfsim import state as st
from cfsim.deploy import sanitize_actions, sim_firmware_for_tag, to_send_setpoint, unlock_packet

ROOT = Path(__file__).resolve().parents[1]


def _refcommon():
    spec = importlib.util.spec_from_file_location("refcommon", ROOT / "refs" / "refcommon.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ---------------------------------------------------------------- MAJOR-1/3: firmware versions
def test_refcommon_firmware_table_matches_cfsim():
    """The reference adapters' Python re-implementation uses the same per-version constants as cfsim."""
    rc = _refcommon()
    assert rc.DEFAULT_FIRMWARE == fw.DEFAULT_FIRMWARE
    for v, d in fw.FIRMWARE_VERSIONS.items():
        r = rc.fw_constants(v)
        assert (r["min_thrust"], r["max_thrust"], r["thrust_max_n"], r["thrust_min_n"]) == \
            (d["min_thrust"], d["max_thrust"], d["thrust_max_n"], d["thrust_min_n"])
        for raw in (0, 999, 1000, 3000, 6999, 7000, 41000, 60000, 60001, 65535):
            assert rc.rpyt_thrust(raw, v) == float(fw.rpyt_thrust(raw, v)), (v, raw)
        assert rc.uint16_to_motor_newton(40000, v) == pytest.approx(float(fw.thrust_u16_to_newton(40000, v)))
    for a, v in fw.FIRMWARE_ALIASES.items():
        assert rc.resolve_firmware(a) == v


def test_env_firmware_setting_and_metadata():
    for v in ("2026.08", "master", "2025.12"):
        env = CFEnv(4, seed=0, firmware=v, spawn="air", extras="none")
        obs = env.reset()
        assert env.firmware == v and env.metadata["firmware"]["version"] == v
        hov = env.params.hover_thrust_u16()
        assert np.allclose(hov, fw.hover_thrust_u16(env.params.mass, env.params.g, v) / env.params.thrust_scale)
        for _ in range(30):
            obs, r, te, tr, info = env.step(np.column_stack([np.zeros((4, 3)), hov]))
        assert info["firmware"] == v
        assert np.all(np.abs(info["truth"]["vel"][:, 2]) < 0.05)      # hovers at its own hover command
    # full-scale thrust: capped on the release, not on master (~9 % more collective thrust)
    acc = {}
    for v in ("2026.08", "master"):
        env = CFEnv(1, seed=0, firmware=v, spawn="air", extras="none", randomize=False)
        env.reset()
        for _ in range(5):
            obs, r, te, tr, info = env.step([[0, 0, 0, 65535]])
        acc[v] = env.S[0, st.FSS:st.FSS + 4].sum()            # steady-state motor thrust targets
    assert acc["master"] / acc["2026.08"] == pytest.approx(65535 / 60000, rel=0.02)
    with pytest.raises(ValueError):
        CFEnv(1, firmware="2024.2")


# ---------------------------------------------------------------- MINOR-1: NaN actions
def test_nan_in_any_field_is_no_packet_and_never_poisons_pid():
    """A row with NaN in roll/pitch/yawrate (not only thrust) = no packet: bit-identical to an all-NaN row."""
    runs = []
    for bad in ([np.nan, 0, 0, HOVER_U16], [0, np.nan, 0, HOVER_U16], [0, 0, np.nan, HOVER_U16],
                [np.nan] * 4):
        s = Sim(pos=(0, 0, 1.0))
        for _ in range(10):
            s.run([3, 0, 0, HOVER_U16])
        s.run(bad)
        for _ in range(30):
            s.run([3, 0, 0, HOVER_U16])
        assert np.isfinite(s.S).all()
        assert np.isfinite(s.get("pid_i")).all() and np.isfinite(s.get("rate_des")).all()
        runs.append(s.S.copy())
    for r in runs[1:]:
        assert np.array_equal(np.nan_to_num(r), np.nan_to_num(runs[0]))
    env = CFEnv(2, seed=0, spawn="air", extras="none")
    env.reset()
    hov = env.params.hover_thrust_u16()
    env.step(np.column_stack([np.full(2, np.nan), np.zeros(2), np.zeros(2), hov]))
    for _ in range(20):
        obs, r, te, tr, info = env.step(np.column_stack([np.zeros((2, 3)), hov]))
    assert np.isfinite(env.S[:, st.PID_I:st.PID_I + 6]).all() and np.isfinite(obs).all()
    assert np.all(np.abs(np.degrees(info["truth"]["rpy"][:, :2])) < 1.0)    # roll axis still controlled


# ---------------------------------------------------------------- MINOR-2: inf / huge actions
def test_wrap180_closed_form():
    for a in (0.0, 179.9, 180.0, -180.0, 190.0, -190.0, 539.0, -539.0):
        b = a
        while b > 180.0:
            b -= 360.0
        while b < -180.0:
            b += 360.0
        assert fw.wrap180(a) == b                                  # bit-identical to the firmware loops
    for a in (1e18, -1e18, 12345.6, 3.4e38):
        assert -180.0 <= fw.wrap180(a) <= 180.0
    assert fw.wrap180(1e4) == pytest.approx(1e4 - 28 * 360)
    assert fw.wrap180(math.inf) == 0.0 and fw.wrap180(-math.inf) == 0.0 and fw.wrap180(math.nan) == 0.0


@pytest.mark.parametrize("big", [np.inf, -np.inf, 1e18, 1e39])
def test_inf_and_huge_actions_do_not_hang_or_poison(big):
    env = CFEnv(3, seed=0, spawn="air", extras="none")
    env.reset()
    hov = env.params.hover_thrust_u16()
    a = np.column_stack([np.zeros(3), np.zeros(3), np.zeros(3), hov])
    a[0, 2] = big            # yawrate (used to hang wrap180)
    a[1, 0] = big            # roll
    a[2, 3] = big            # thrust
    obs, r, te, tr, info = env.step(a)
    for _ in range(5):
        obs, r, te, tr, info = env.step(np.column_stack([np.zeros((3, 3)), hov]))
    hot = env.S[:, :st.UP]
    assert np.isfinite(hot).all() and np.isfinite(obs).all()
    strict = CFEnv(1, seed=0, action_check="raise")
    strict.reset()
    with pytest.raises(ValueError):
        strict.step([[0, 0, 0, big]])                     # thrust outside [0, 65535]: cflib raises


def test_action_check_raise_mirrors_cflib():
    env = CFEnv(1, seed=0, action_check="raise")
    env.reset()
    env.step([[0, 0, 0, 65535]])
    env.step([[1e30, -1e30, 0, 0]])
    env.step([[np.nan, 0, 0, 0]])                          # NaN = no packet, allowed
    for bad in ([0, 0, 0, 65536], [0, 0, 0, -1], [0, 0, np.inf, 0], [1e39, 0, 0, 0]):
        with pytest.raises(ValueError):
            env.step([bad])


# ---------------------------------------------------------------- MINOR-3: watchdog after landing
def _fly_then_land(zero_s):
    s = Sim(pos=(0, 0, 0.3))
    for _ in range(20):
        s.run([0, 0, 0, HOVER_U16])
    for _ in range(int(zero_s * 100)):
        s.run([0, 0, 0, 0])                    # motors off, packets keep coming
    return s


def test_watchdog_does_not_lock_landed_drone():
    """supervisor_state_machine.c: Flying -> Landed when no motor ran for 2 s (isFlying hysteresis); Landed has no
    watchdog transition. Silence after that never locks; flying again works."""
    s = _fly_then_land(3.0)
    assert s.S[0, st.LANDED] == 1 and s.S[0, st.SUP] == fw.SUP_GROUND
    for _ in range(500):                       # 5 s without packets
        s.run([np.nan] * 4)
    assert s.S[0, st.FW_LOCK] == 0
    for _ in range(30):
        s.run([0, 0, 0, 1.3 * HOVER_U16])
    assert np.all(s.get("pwm")[0] > 0) and s.S[0, st.POS + 2] > 0.025 and s.S[0, st.SUP] == fw.SUP_FLYING


def test_watchdog_locks_when_silence_starts_while_flying():
    """Silence that starts within 1.5 s of the motors stopping: the 0.5 s watchdog warning (WarningLevelOut) fires
    before isFlying drops; WarningLevelOut has no transition to Landed -> locked at 2 s (as the firmware)."""
    s = _fly_then_land(0.2)
    for _ in range(250):
        s.run([np.nan] * 4)
    assert s.S[0, st.FW_LOCK] == st.STATUS_WATCHDOG_LOCK
    never = Sim(pos=(0, 0, 0.02), motor=np.zeros(4), landed=np.array([True]))
    for _ in range(300):                       # never flown: no watchdog lock
        never.run([np.nan] * 4)
    assert never.S[0, st.FW_LOCK] == 0


# ---------------------------------------------------------------- MINOR-5: radio sharing + nominal latency
def test_drones_on_dongle_parameter():
    env = CFEnv(4, seed=0, drones_on_dongle=2)
    env.reset()
    assert env.k == 1 and env.drones_on_dongle == 2 and np.all(env.params.radio_share == 2)
    assert env.metadata["drones_on_dongle"] == 2
    assert CFEnv(4, seed=0, drones_per_world=2).drones_on_dongle == 2      # default = drones_per_world
    assert CFEnv(4, seed=0).drones_on_dongle == 1
    assert CFEnv(4, seed=0, radio_share=2).drones_on_dongle == 2           # old name still accepted
    with pytest.raises(ValueError):
        CFEnv(4, seed=0, radio_share=1, drones_on_dongle=2)


def test_nominal_round_trip_matches_cited_4ms():
    """research §5: ~4 ms PC->CF->PC (2.99 / 4.77 ms measured). Nominal model, one drone per dongle."""
    s = Sim(n=2000, pos=(0, 0, 1.0), extras={"radio": True}, overrides={"up_loss": 0.0, "down_loss": 0.0})
    s.run([0, 0, 0, HOVER_U16], ticks=10)
    up = s.S[:, st.T_RX].copy()                           # packet sent at t = 0, applied at the first tick >= arrival
    for _ in range(5):
        s.run([0, 0, 0, HOVER_U16])
    down = s.S[:, st.OBS_RX] - s.S[:, st.OBS_T]           # log sample -> laptop
    rt = up.mean() + down.mean()
    assert 1.5e-3 < up.mean() < 3.0e-3 and 1.5e-3 < down.mean() < 2.5e-3
    assert 3.0e-3 < rt < 5.5e-3


# ---------------------------------------------------------------- MINOR-6: deployment helper == sim
def test_deploy_helper_agrees_with_sim():
    rng = np.random.default_rng(0)
    A = np.column_stack([rng.normal(0, 20, 40), rng.normal(0, 20, 40), rng.normal(0, 200, 40),
                         rng.uniform(-5000, 75000, 40)])
    A[3, 1] = np.nan
    A[5, 2] = np.inf
    A[6, 0] = -1e40
    A[7, 3] = 41000.9
    clean = sanitize_actions(A)
    s = Sim(n=40, pos=(0, 0, 1.0), unlocked=True)
    s.run(A, ticks=1)
    for i in range(40):
        args = to_send_setpoint(A[i])
        if i == 3:
            assert args is None and np.isnan(clean[i]).all()
            assert s.S[i, st.T_RX] == 0.0                              # nothing received (initial value)
            continue
        roll, pitch, yawrate, thrust = args
        assert isinstance(thrust, int) and 0 <= thrust <= 65535
        assert (roll, pitch, yawrate, thrust) == tuple(clean[i])
        # what the firmware decoded (radio off): sp.roll, sp.pitch = -pitch (cflib), sp.yawrate = -yawrate
        assert s.S[i, st.SP + 0] == roll and s.S[i, st.SP + 1] == -pitch and s.S[i, st.SP + 2] == -yawrate
        assert s.S[i, st.SP + 3] == float(fw.rpyt_thrust(thrust))
    assert to_send_setpoint(A[7])[3] == 41000
    assert unlock_packet() == (0.0, 0.0, 0.0, 0)
    assert sim_firmware_for_tag("2026.08") == "2026.08" and sim_firmware_for_tag("2025.12.1") == "2026.08"
    with pytest.raises(ValueError):
        sim_firmware_for_tag("2026.08 +3")


# ---------------------------------------------------------------- MINOR-7 / MINOR-8
def test_pwm_quantisation_is_ccr_over_256():
    assert fw.pwm_to_duty(65535.0, True) == 255 / 256
    assert fw.pwm_to_duty(42601.0, True) == (42601 >> 8) / 256
    assert fw.pwm_to_duty(42601.0, False) == 42601 / 65535


def test_torque_free_rotation_conserves_energy():
    """Explicit-midpoint body rates: 10 s at |w| = 3.6 rad/s keeps kinetic energy and world angular momentum
    (explicit Euler gained +0.7 % energy, audit/a3)."""
    J = np.array([1.2e-5, 1.6e-5, 2.25e-5])
    s = Sim(pos=(0, 0, 1000.0), omega=np.array([[3.0, 0.5, 2.0]]), extras={"drag": False, "rotor_inertia": False},
            overrides={"J_diag": J}, motor=np.full(4, HOVER_N))
    w0 = s.get("omega")[0]
    E0 = 0.5 * (J * w0 ** 2).sum()
    s.motor(np.full(4, HOVER_N), ticks=10000)
    w1 = s.get("omega")[0]
    assert (0.5 * (J * w1 ** 2).sum() - E0) / E0 == pytest.approx(0.0, abs=1e-5)
