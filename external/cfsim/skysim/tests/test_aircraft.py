"""Physics tests for skysim.aircraft (3-DOF point-mass UAV)."""
import numpy as np
import pytest

from skysim import aircraft as ac

G = ac.G


def _level_state(params, v=18.0, z=100.0, heading=0.0, wind=None, rho=1.225, throttle=0.4):
    n = params.n
    d = np.array([np.cos(heading), np.sin(heading), 0.0])
    pos = np.tile([0.0, 0.0, z], (n, 1))
    w = np.zeros((n, 3)) if wind is None else np.broadcast_to(wind, (n, 3))
    return ac.init_state(params, pos, v * d + w, w, np.full(n, rho), throttle=throttle)


def _trim_throttle(params, v, rho=1.225, temp_k=288.15, soc=1.0):
    """Throttle for which thrust = drag in level 1-g flight (out of ground effect)."""
    qS = 0.5 * rho * v ** 2 * params.wing_area_m2
    cl = params.mass_kg * G / qS
    drag = qS * (params.cd0 + params.k_induced * cl ** 2)
    cold = np.clip(1 - 0.012 * (15 - (temp_k - 273.15)), 0.65, 1.0)
    t_full = params.thrust_static_n * (1 - v / params.v_pitch_mps) * rho / 1.225 * (0.85 + 0.15 * soc) * params.health * cold
    return drag / t_full


def _run(state, params, action, n_steps, dt=0.01, wind=None, rho=1.225, temp_k=288.15, icing=0.0, log=None):
    n = params.n
    wind = np.zeros((n, 3)) if wind is None else np.broadcast_to(wind, (n, 3))
    for k in range(n_steps):
        a = action(k * dt, state) if callable(action) else action
        ac.step(state, params, a, wind, np.full(n, rho), np.full(n, temp_k), icing, dt)
        if log is not None:
            log.append(state.copy())
    return state


def test_trim_holds_altitude():
    rng = np.random.default_rng(0)
    params = ac.sample_aircraft_params(rng, 16, {"soc_start": 1.0})
    thr = _trim_throttle(params, 18.0)
    s = _level_state(params, throttle=thr)
    action = np.stack([np.zeros(16), np.ones(16), thr], axis=1)
    _run(s, params, action, 2000)                     # 20 s
    assert np.all(np.abs(s.pos[:, 2] - 100.0) < 2.0)
    assert np.all(np.abs(s.tas - 18.0) < 0.5)
    assert not s.stalled.any()


@pytest.mark.parametrize("bank_deg", [20.0, 30.0, 45.0])
def test_turn_radius(bank_deg):
    params = ac.nominal_params(1)
    phi = np.deg2rad(bank_deg)
    s = _level_state(params, v=18.0)
    s.bank[:] = phi                       # start already established in the turn (no roll-in transient)
    s.load_cmd[:] = 1 / np.cos(phi)

    def action(t, st):  # coordinated turn n = 1/cos(phi), throttle P-loop holding 18 m/s
        thr = np.clip(0.5 + 0.3 * (18.0 - st.tas), 0, 1)
        return np.stack([np.full(1, phi), np.full(1, 1 / np.cos(phi)), thr], axis=1)

    log = []
    _run(s, params, action, 4000, log=log)
    xy = np.array([l.pos[0, :2] for l in log[1000:]])
    v = np.mean([np.hypot(*l.vel[0, :2]) for l in log[1000:]])
    # algebraic (Kasa) circle fit
    A = np.c_[2 * xy, np.ones(len(xy))]
    b = (xy ** 2).sum(1)
    cx, cy, c = np.linalg.lstsq(A, b, rcond=None)[0]
    r_fit = np.sqrt(c + cx ** 2 + cy ** 2)
    r_theory = v ** 2 / (G * np.tan(phi))
    assert abs(r_fit / r_theory - 1) < 0.05
    z = np.array([l.pos[0, 2] for l in log[1000:]])
    assert np.ptp(z) < 3.0


def test_positive_bank_turns_right_heading_decreases():
    params = ac.nominal_params(1)
    s = _level_state(params, v=18.0, heading=0.0)          # flying east
    a = np.array([[np.deg2rad(30), 1 / np.cos(np.deg2rad(30)), 0.5]])
    _run(s, params, a, 200)
    assert s.course[0] < -0.1                              # course decreased (clockwise)
    assert s.pos[0, 1] < 0                                 # moved towards the south = right of east


def test_cannot_hold_level_below_stall_speed():
    params = ac.nominal_params(1)
    vs = ac.stall_speed_ias(params)[0]
    assert 8.5 < vs < 9.5
    s = _level_state(params, v=0.85 * vs, throttle=0.0)
    log = []
    _run(s, params, np.array([[0.0, 1.0, 0.0]]), 300, log=log)
    assert any(l.stalled[0] for l in log)
    assert s.pos[0, 2] < 100.0 - 3.0
    assert s.stall_events[0] >= 1


def test_stall_is_at_fixed_ias_not_tas():
    """TAS 10 m/s is fine at sea level but below stall in thin air (IAS = TAS*sqrt(rho/rho0))."""
    params = ac.nominal_params(2)
    s = _level_state(params, v=10.0, throttle=0.3)
    rho = np.array([1.225, 0.85])
    for _ in range(5):
        ac.step(s, params, np.array([[0, 1, 0.3]] * 2), np.zeros((2, 3)), rho, np.full(2, 288.0), 0.0, 0.01)
    assert not s.stalled[0] and s.stalled[1]


def test_ias_less_than_tas_in_thin_air():
    params = ac.nominal_params(3)
    s = _level_state(params, v=18.0)
    rho = np.array([1.225, 1.0, 0.8])
    ac.step(s, params, np.array([[0, 1, 0.4]] * 3), np.zeros((3, 3)), rho, np.full(3, 288.0), 0.0, 0.01)
    assert abs(s.ias[0] - s.tas[0]) < 1e-9
    assert np.all(s.ias[1:] < s.tas[1:])
    assert np.allclose(s.ias, s.tas * np.sqrt(rho / 1.225))


def test_dt_convergence():
    rng = np.random.default_rng(1)
    params = ac.sample_aircraft_params(rng, 8)
    cmds = np.stack([rng.uniform(-0.8, 0.8, (5, 8)), rng.uniform(0.6, 1.8, (5, 8)), rng.uniform(0, 1, (5, 8))], axis=-1)
    wind = rng.normal(0, 4, (8, 3))

    def action(t, st):
        return cmds[min(int(t / 2.0), 4)]

    finals = {}
    for dt in (0.02, 0.01, 0.005):
        s = _level_state(params, wind=wind)
        _run(s, params, action, int(round(10.0 / dt)), dt=dt, wind=wind)
        finals[dt] = s.pos.copy()
    e1 = np.abs(finals[0.01] - finals[0.005]).max()
    e2 = np.abs(finals[0.02] - finals[0.01]).max()
    assert e1 < 1.0                       # metres after 10 s of manoeuvring
    assert e1 < e2                        # error shrinks with dt


def test_power_off_glide_loses_energy():
    params = ac.nominal_params(4)
    s = _level_state(params, v=18.0, throttle=0.0)
    energies = []

    def energy(st):
        m = params.mass_kg
        return m * G * st.pos[:, 2] + 0.5 * m * (st.vel ** 2).sum(1)

    n_cmds = np.array([0.8, 1.0, 1.0, 1.2])
    a = np.stack([np.array([0, 0, 0.5, -0.5]), n_cmds, np.zeros(4)], axis=1)
    for _ in range(1500):
        ac.step(s, params, a, np.zeros((4, 3)), np.full(4, 1.225), np.full(4, 288.0), 0.0, 0.01)
        energies.append(energy(s))
    e = np.array(energies)
    assert np.all(np.diff(e, axis=0) < 0)
    assert np.all(e[-1] < e[0] - 100)


def test_uniform_wind_drifts_ground_track_at_wind_velocity():
    """Galilean invariance: in a steady uniform wind the air-relative motion is identical to calm air, so
    the ground track is the calm track shifted by wind * t."""
    params = ac.nominal_params(2)
    wind = np.array([6.0, -3.0, 0.0])
    calm = _level_state(params)
    windy = _level_state(params, wind=wind)
    a = np.array([[0.4, 1 / np.cos(0.4), 0.5], [-0.2, 1.1, 0.8]])
    T = 1500
    _run(calm, params, a, T)
    _run(windy, params, a, T, wind=wind)
    t = T * 0.01
    assert np.allclose(windy.pos - calm.pos, wind * t, atol=1e-6)
    assert np.allclose(windy.tas, calm.tas)


def test_random_actions_never_nan():
    rng = np.random.default_rng(7)
    n = 512
    params = ac.sample_aircraft_params(rng, n)
    vel = rng.normal(0, 12, (n, 3))
    vel[:4] = [[0, 0, 0], [0, 0, -20], [0, 0, 20], [1e-7, 0, -30]]      # degenerate cases
    s = ac.init_state(params, np.tile([0.0, 0.0, 200.0], (n, 1)), vel)
    wind = rng.normal(0, 8, (n, 3))
    wind[:4] = 0.0
    rho = rng.uniform(0.5, 1.45, n)
    temp = rng.uniform(240, 320, n)
    icing = rng.uniform(0, 0.03, n)
    for k in range(3000):
        if k % 10 == 0:
            a = np.stack([rng.uniform(-2, 2, n), rng.uniform(-3, 6, n), rng.uniform(-0.5, 1.5, n)], axis=1)
            if k == 50:
                a[:8] = np.nan
        ac.step(s, params, a, wind, rho, temp, icing, 0.01)
    for name in ("pos", "vel", "bank", "load_cmd", "throttle", "soc", "ice", "tas", "ias", "cl", "load_factor"):
        assert np.all(np.isfinite(getattr(s, name))), name
    assert np.all((s.ice >= 0) & (s.ice <= 1)) and np.all((s.soc >= 0) & (s.soc <= 1))
    # commanded bank is limited to bank_max; a stall wing drop may roll further, up to the upset limit
    assert np.all(np.abs(s.bank) <= ac.BANK_UPSET_MAX + 1e-12)
    for name in ("dalpha", "wing_drop", "cl_demand", "stall_depth", "power_w"):
        assert np.all(np.isfinite(getattr(s, name))), name


def test_roll_rate_limit():
    params = ac.nominal_params(1)
    s = _level_state(params)
    ac.step(s, params, np.array([[1.0, 1.0, 0.4]]), np.zeros((1, 3)), np.full(1, 1.225), np.full(1, 288.0), 0, 0.01)
    assert s.bank[0] <= np.deg2rad(120) * 0.01 + 1e-12


def test_ground_effect_reduces_drag():
    params = ac.nominal_params(2)
    s = ac.init_state(params, np.array([[0, 0, 0.3], [0, 0, 100.0]]), np.array([[15.0, 0, 0]] * 2))
    ac.step(s, params, np.array([[0, 1, 0]] * 2), np.zeros((2, 3)), np.full(2, 1.225), np.full(2, 288.0), 0, 0.01)
    # induced drag (~22 % of the total here) is cut by k_ge = (16h/b)^2 / (1 + (16h/b)^2) ~ 0.86 at 0.3 m
    r = (16 * 0.3 / 1.9) ** 2
    cl = s.cl[1]
    qS = s.drag[1] / (params.cd0[1] + params.k_induced[1] * cl ** 2)
    expected_gap = qS * params.k_induced[1] * cl ** 2 * (1 - r / (1 + r))
    assert s.drag[0] < s.drag[1]
    assert abs((s.drag[1] - s.drag[0]) - expected_gap) < 1e-6


def test_icing_and_cold_battery():
    params = ac.nominal_params(2)
    assert ac.stall_speed_ias(params, ice=1.0)[0] > 1.2 * ac.stall_speed_ias(params, ice=0.0)[0]
    s = _level_state(params, throttle=1.0)
    ac.step(s, params, np.array([[0, 1, 1]] * 2), np.zeros((2, 3)), np.full(2, 1.225),
            np.array([288.15, 253.15]), 0.0, 0.01)
    assert s.thrust[1] < 0.7 * s.thrust[0]                           # -20 C battery
    s2 = _level_state(params)
    for _ in range(100):
        ac.step(s2, params, np.array([[0, 1, 0.4]] * 2), np.zeros((2, 3)), np.full(2, 1.225),
                np.full(2, 268.0), np.array([0.0, 0.05]), 0.01)
    assert s2.ice[0] == 0 and abs(s2.ice[1] - 0.05) < 1e-9
    assert s2.drag[1] > s2.drag[0]


def test_battery_drains():
    params = ac.nominal_params(1)
    s = _level_state(params, throttle=1.0)
    _run(s, params, np.array([[0, 1, 1.0]]), 1000)
    assert 0.97 < s.soc[0] < 0.999


# ---------------------------------------------------------------- stall consequences (fix-stall audit)
def _hold(params, action, seconds, z0=200.0, v=18.0, rng=None, wind=None):
    n = params.n
    s = ac.init_state(params, np.tile([0.0, 0.0, z0], (n, 1)), np.tile([v, 0.0, 0.0], (n, 1)))
    w = np.zeros((n, 3)) if wind is None else wind
    stalled = np.zeros(n)
    for _ in range(int(round(seconds / 0.01))):
        a = action(s) if callable(action) else action
        ac.step(s, params, a, w, np.full(n, 1.225), np.full(n, 288.0), 0.0, 0.01, rng)
        stalled += s.stalled
    return s, stalled * 0.01


def test_held_full_aft_stick_full_throttle_loses_altitude():
    """Sustained aft stick keeps the wing stalled: big drag, low lift, wing drop -> the aircraft SINKS,
    even at full throttle (it used to climb 78 m in 30 s)."""
    n = 16
    params = ac.sample_aircraft_params(np.random.default_rng(3), n, {"soc_start": 1.0})
    a = np.tile([0.0, 4.0, 1.0], (n, 1))                            # wings-level command, full aft, full power
    s, t_st = _hold(params, a, 20.0, rng=np.random.default_rng(0))
    assert np.all(t_st > 18.0)                                       # stays stalled the whole time
    assert np.all(s.pos[:, 2] < 200.0 - 30.0), s.pos[:, 2]           # lost altitude (>= 1.5 m/s average sink)
    # same in a 60 deg banked turn (it used to GAIN 59 m)
    a[:, 0] = np.deg2rad(60.0)
    s2, _ = _hold(params, a, 20.0, rng=np.random.default_rng(1))
    assert np.all(s2.pos[:, 2] < 200.0 - 50.0)


def test_stalled_steady_state_sinks_and_power_off_is_worse():
    """A stalled glide (aft stick held, throttle idle) sinks much faster than a normal glide."""
    params = ac.nominal_params(2)

    def a(st):  # env 0: aft stick held; env 1: normal glide (pitch for 15 m/s), both throttle idle
        n1 = np.clip(1.0 + 0.1 * (st.tas[1] - 15.0), 0.5, 1.5)
        return np.array([[0.0, 4.0, 0.0], [0.0, n1, 0.0]])
    s, t_st = _hold(params, a, 20.0, rng=np.random.default_rng(0))
    vz_stall = (s.vel[0, 2])
    assert t_st[0] > 19.0 and t_st[1] == 0.0
    assert vz_stall < -4.0                                           # >4 m/s sink rate while stalled
    assert s.pos[0, 2] < s.pos[1, 2] - 40.0


def test_stall_post_stall_lift_drag_and_wing_drop():
    params = ac.nominal_params(64)
    s = ac.init_state(params, np.tile([0.0, 0.0, 200.0], (64, 1)), np.tile([18.0, 0.0, 0.0], (64, 1)))
    rng = np.random.default_rng(5)
    for _ in range(100):                                             # 1 s of full aft stick
        ac.step(s, params, np.tile([0.0, 4.0, 0.5], (64, 1)), np.zeros((64, 3)), np.full(64, 1.225),
                np.full(64, 288.0), 0.0, 0.01, rng)
    assert s.stalled.all() and np.all(s.stall_events == 1)
    assert np.all(s.cl <= 0.56 * params.cl_max)                       # lift collapsed to <= 0.55 CLmax
    # uncommanded roll despite a wings-level command; both wings can drop (random side, seeded)
    assert np.all(s.wing_drop != 0.0) and np.mean(np.abs(s.bank)) > np.deg2rad(5.0)
    assert (s.bank > np.deg2rad(2)).any() and (s.bank < -np.deg2rad(2)).any()
    # deterministic for a given rng seed
    s_b = ac.init_state(params, np.tile([0.0, 0.0, 200.0], (64, 1)), np.tile([18.0, 0.0, 0.0], (64, 1)))
    rng_b = np.random.default_rng(5)
    for _ in range(100):
        ac.step(s_b, params, np.tile([0.0, 4.0, 0.5], (64, 1)), np.zeros((64, 3)), np.full(64, 1.225),
                np.full(64, 288.0), 0.0, 0.01, rng_b)
    assert np.array_equal(s.bank, s_b.bank)


def test_ice_makes_wing_drop_worse():
    params = ac.nominal_params(2)
    s = ac.init_state(params, np.tile([0.0, 0.0, 200.0], (2, 1)), np.tile([18.0, 0.0, 0.0], (2, 1)))
    s.ice[:] = [0.0, 1.0]
    for _ in range(80):
        ac.step(s, params, np.tile([0.0, 4.0, 0.5], (2, 1)), np.zeros((2, 3)), np.full(2, 1.225),
                np.full(2, 250.0), 0.0, 0.01)                         # no rng: deterministic 65 % rate
    assert s.stalled.all()
    assert abs(s.wing_drop[1]) > 2.5 * abs(s.wing_drop[0]) > 0
    assert abs(s.bank[1]) > abs(s.bank[0])


def test_stall_recovery_needs_unloading_and_airspeed():
    params = ac.nominal_params(2)
    s = ac.init_state(params, np.tile([0.0, 0.0, 300.0], (2, 1)), np.tile([18.0, 0.0, 0.0], (2, 1)))
    rng = np.random.default_rng(2)
    for _ in range(150):                                             # stall both
        ac.step(s, params, np.tile([0.0, 4.0, 0.3], (2, 1)), np.zeros((2, 3)), np.full(2, 1.225),
                np.full(2, 288.0), 0.0, 0.01, rng)
    assert s.stalled.all()
    # env 0 keeps pulling; env 1 unloads (n=0.5) -> recovers within a few seconds, then flies normally
    a = np.array([[0.0, 4.0, 0.3], [0.0, 0.5, 0.3]])
    t_rec = None
    for k in range(500):
        ac.step(s, params, a, np.zeros((2, 3)), np.full(2, 1.225), np.full(2, 288.0), 0.0, 0.01, rng)
        if t_rec is None and not s.stalled[1]:
            t_rec = k * 0.01
            assert s.ias[1] >= 0.95 * ac.stall_speed_ias(params)[1] - 1e-9     # needed flying speed
    assert s.stalled[0] and t_rec is not None and t_rec < 4.0


def test_stall_near_ground_crashes():
    """A deep stall at 25 m AGL cannot be recovered before hitting the ground."""
    params = ac.nominal_params(4)
    s = ac.init_state(params, np.tile([0.0, 0.0, 25.0], (4, 1)), np.tile([12.0, 0.0, 0.0], (4, 1)))
    rng = np.random.default_rng(0)

    def pilot(st):   # pulls for 1.5 s, then does a textbook recovery (unload, wings level, full power)
        return np.where(t[0] < 1.5, [[0.0, 4.0, 1.0]], [[0.0, 0.3, 1.0]]).repeat(4, 0)
    t = [0.0]
    z_min = np.full(4, np.inf)
    for _ in range(600):
        ac.step(s, params, pilot(s), np.zeros((4, 3)), np.full(4, 1.225), np.full(4, 288.0), 0.0, 0.01, rng)
        t[0] += 0.01
        z_min = np.minimum(z_min, s.pos[:, 2])
    assert np.all(z_min <= 0.0)


# ---------------------------------------------------------------- gust angle of attack
def _gust_run(v, w_up, n=1, seconds=1.5, ramp_s=0.3):
    """Level 1-g flight at IAS v; at t=0.2 s a vertical gust ramps up to w_up within ramp_s."""
    params = ac.nominal_params(n)
    s = ac.init_state(params, np.tile([0.0, 0.0, 200.0], (n, 1)), np.tile([v, 0.0, 0.0], (n, 1)))
    qS = 0.5 * 1.225 * v ** 2 * params.wing_area_m2
    thr = np.clip(qS * (params.cd0 + params.k_induced * (params.mass_kg * G / qS) ** 2) / (24 * (1 - v / 35)), 0, 1)
    a = np.stack([np.zeros(n), np.ones(n), thr], axis=1)
    nz, stalled = [], False
    for k in range(int(seconds / 0.01)):
        t = k * 0.01
        w = np.zeros((n, 3))
        w[:, 2] = w_up * np.clip((t - 0.2) / ramp_s, 0.0, 1.0)
        ac.step(s, params, a, w, np.full(n, 1.225), np.full(n, 288.0), 0.0, 0.01)
        nz.append(s.load_factor[0])
        stalled |= bool(s.stalled[0])
    return np.array(nz), stalled, s


def test_vertical_gust_raises_load_factor_and_can_stall():
    nz, stalled, _ = _gust_run(18.0, 4.0)
    assert nz.max() > 1.5 and not stalled                 # +4 m/s sharp-edged-ish gust at 18 m/s: ~ +0.8 g
    nz_dn, _, _ = _gust_run(18.0, -4.0)
    assert nz_dn.min() < 0.6                              # a downward gust unloads the wing
    # the same gust at low speed (1.15 Vs) exceeds CLmax -> stall
    _, stalled_slow, s = _gust_run(10.5, 4.0)
    assert stalled_slow and s.stall_events[0] >= 1


def test_steady_wind_has_no_aoa_effect():
    """Constant (even strong, vertical) wind at the aircraft: dalpha stays 0 -> no change in CL/load factor."""
    params = ac.nominal_params(2)
    wind = np.array([[0.0, 0.0, 0.0], [5.0, -3.0, 2.0]])
    s = ac.init_state(params, np.tile([0.0, 0.0, 200.0], (2, 1)), np.array([[18.0, 0, 0], [23.0, -3.0, 2.0]]), wind)
    for _ in range(300):
        ac.step(s, params, np.tile([0.0, 1.0, 0.4], (2, 1)), wind, np.full(2, 1.225), np.full(2, 288.0), 0.0, 0.01)
    assert np.all(s.dalpha == 0.0)
    assert abs(s.load_factor[0] - s.load_factor[1]) < 1e-9


def test_power_model_static_vs_cruise():
    """P = T (V + v_induced) / eta: static full-power draw is the largest, cruise far below it."""
    params = ac.nominal_params(3)
    s = ac.init_state(params, np.tile([0.0, 0.0, 100.0], (3, 1)), np.array([[0.0, 0, 0], [18.0, 0, 0], [18.0, 0, 0]]))
    thr = _trim_throttle(params, 18.0)[0]
    s.throttle[:] = [1.0, 1.0, thr]                                  # skip the motor spool-up lag
    ac.step(s, params, np.array([[0, 1, 1.0], [0, 1, 1.0], [0, 1, thr]]), np.zeros((3, 3)), np.full(3, 1.225),
            np.full(3, 288.15), 0.0, 0.01)
    p_static, p_full, p_cruise = s.power_w
    assert p_static > p_full > p_cruise
    assert 250 < p_static < 450 and 60 < p_cruise < 160
    # at speed the induced term is small: P ~ T V / eta
    assert abs(p_cruise - (s.thrust[2] * s.tas[2] / params.prop_eff[2] + 5.0)) / p_cruise < 0.15
