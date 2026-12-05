"""Rigid body, rotors, ground effect, contacts (motor level)."""
import math

import numpy as np
import pytest
from conftest import HOVER_N, Sim

from cfsim import state as st
from cfsim.config import Room


def test_free_fall_exact():
    s = Sim(extras={"drag": False, "rotor_inertia": False}, pos=(0, 0, 2.0), motor=np.zeros(4))
    for _ in range(50):
        s.motor(np.zeros(4))
    t = s.S[0, st.T]
    z = s.S[0, st.POS + 2]
    assert t == pytest.approx(0.5)
    # trapezoidal position update with the force held over the tick: exact for constant acceleration
    assert z == pytest.approx(2.0 - 0.5 * 9.81 * 0.25, abs=1e-9)
    assert s.S[0, st.VEL + 2] == pytest.approx(-9.81 * 0.5, rel=1e-9)


def test_free_fall_with_drag_slower():
    a = Sim(extras={"drag": False}, pos=(0, 0, 2.5), motor=np.zeros(4))
    b = Sim(extras={"drag": True}, pos=(0, 0, 2.5), motor=np.zeros(4))
    for _ in range(50):
        a.motor(np.zeros(4))
        b.motor(np.zeros(4))
    assert b.S[0, st.VEL + 2] > a.S[0, st.VEL + 2]


def test_motor_level_hover_equilibrium():
    s = Sim(pos=(0, 0, 1.0))
    for _ in range(200):
        s.motor(np.full(4, HOVER_N))
    assert np.abs(s.get("pos")[0] - [0, 0, 1.0]).max() < 1e-9
    assert np.abs(s.get("omega")).max() < 1e-12


@pytest.mark.parametrize("motors,axis,sign", [([2, 3], 0, +1), ([0, 3], 1, -1), ([1, 3], 2, +1)])
def test_motor_level_sign_conventions(motors, axis, sign):
    """Same as refs/smoke_test.py: +10% on M3,M4 -> roll+; M1,M4 -> pitch-; M2,M4 -> yaw+."""
    s = Sim(pos=(0, 0, 1.0))
    cmd = np.full(4, HOVER_N)
    cmd[motors] *= 1.1
    for _ in range(10):
        s.motor(cmd)
    assert np.sign(s.S[0, st.OMEGA + axis]) == sign
    others = [k for k in range(3) if k != axis]
    assert np.abs(s.S[0, st.OMEGA + np.array(others)]).max() < 0.05 * abs(s.S[0, st.OMEGA + axis])


def test_torque_magnitudes_match_geometry():
    """dw/dt from a differential thrust step = arm*dT/I (first tick, motors already at the target)."""
    dT = 0.005
    cmd = np.full(4, HOVER_N)
    cmd[[2, 3]] += dT
    cmd[[0, 1]] -= dT
    s = Sim(pos=(0, 0, 1.0), motor=cmd, extras={"rotor_inertia": False})
    s.motor(cmd, ticks=1)
    expect = 0.0325 * 4 * dT / 1.45e-5 * 1e-3
    assert s.S[0, st.OMEGA] == pytest.approx(expect, rel=1e-6)


@pytest.mark.parametrize("up", [True, False])
def test_motor_lag_time_constants(up):
    """first-order lag on sqrt(thrust): after one tau, sqrt(f) covered 63.2% of the step."""
    f0, f1 = (HOVER_N, 1.5 * HOVER_N) if up else (1.5 * HOVER_N, HOVER_N)
    s = Sim(pos=(0, 0, 1.5), motor=np.full(4, f0), extras={"drag": False})
    tau = 0.07 if up else 0.09
    s.motor(np.full(4, f1), ticks=int(round(tau * 1000)))
    w = s.S[0, st.W]
    frac = (w - math.sqrt(f0)) / (math.sqrt(f1) - math.sqrt(f0))
    assert frac == pytest.approx(1 - math.exp(-1), abs=0.01)


def test_fast_motor_tau_stable():
    s = Sim(pos=(0, 0, 1.0), overrides={"motor_tau": 0.001})
    s.motor(np.full(4, 1.2 * HOVER_N), ticks=5)
    assert s.S[0, st.W] == pytest.approx(math.sqrt(1.2 * HOVER_N), rel=1e-2)


def test_ground_effect_increases_thrust_near_floor():
    ge = Sim(pos=(0, 0, 0.05), extras={"ground_effect": True})
    ge.motor(np.full(4, HOVER_N), ticks=1)
    f = ge.S[0, st.FAPP:st.FAPP + 4]
    h = 0.05 + 0.012
    gain = 1 / (1 - 4 * (0.0235 / (4 * h)) ** 2)
    assert f == pytest.approx(np.full(4, HOVER_N * gain), rel=1e-6)
    far = Sim(pos=(0, 0, 1.5), extras={"ground_effect": True})
    far.motor(np.full(4, HOVER_N), ticks=1)
    assert far.S[0, st.FAPP] / HOVER_N - 1 < 1e-3
    assert ge.S[0, st.VEL + 2] > 0  # accelerates up


def test_floor_landed_and_crash():
    room = Room(walls=False, crash=True)
    # gentle drop -> lands, stays
    s = Sim(pos=(0, 0, 0.1), motor=np.zeros(4), room=room)
    for _ in range(30):
        s.motor(np.zeros(4))
    assert s.S[0, st.STATUS] == 0 and s.S[0, st.LANDED] == 1
    assert s.S[0, st.POS + 2] == pytest.approx(0.02)
    # fast drop -> crash
    c = Sim(pos=(0, 0, 0.5), vel=np.array([[0, 0, -3.0]]), motor=np.zeros(4), room=room)
    for _ in range(30):
        c.motor(np.zeros(4))
    assert c.S[0, st.STATUS] == st.STATUS_CRASH_FLOOR


def test_walls_and_ceiling_crash():
    room = Room(size_x=2, size_y=2, height=2, walls=True, crash=True)
    w = Sim(pos=(0.85, 0, 1.0), vel=np.array([[1.0, 0, 0]]), room=room)
    for _ in range(20):
        w.motor(np.full(4, HOVER_N))
    assert w.S[0, st.STATUS] == st.STATUS_CRASH_WALL
    c = Sim(pos=(0, 0, 1.9), vel=np.array([[0, 0, 1.0]]), room=room)
    for _ in range(20):
        c.motor(np.full(4, HOVER_N))
    assert c.S[0, st.STATUS] == st.STATUS_CRASH_CEILING


def test_rotor_inertia_reaction_torque_sign():
    """Spinning up the CCW rotors (M1, M3) yaws the body clockwise (negative), even before drag torque."""
    cmd = np.full(4, HOVER_N)
    cmd[[0, 2]] *= 1.3
    s = Sim(pos=(0, 0, 1.0), overrides={"kappa": 0.0})
    s.motor(cmd, ticks=5)
    assert s.S[0, st.OMEGA + 2] < 0
    s2 = Sim(pos=(0, 0, 1.0), overrides={"kappa": 0.0}, extras={"rotor_inertia": False})
    s2.motor(cmd, ticks=5)
    assert abs(s2.S[0, st.OMEGA + 2]) < 1e-12
