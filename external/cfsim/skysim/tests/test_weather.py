import numpy as np
import pytest

from skysim.config import default_conditions, sample_conditions
from skysim.weather import (
    FT, Gusts, Thermals, Turbulence, Weather, dryden_low_altitude, mean_wind, mean_wind_speed,
)

CALM = {"wind_speed_mps": 0.0, "turbulence_scale": 1.0, "gust_rate_per_min": 0.0, "gust_max_mps": 0.0,
        "thermal_strength_mps": 0.0, "n_thermals": 0, "veer_deg_per_100m": 0.0}


def at(n, z, x=0.0, y=0.0):
    pos = np.zeros((n, 3))
    pos[:, 0], pos[:, 1], pos[:, 2] = x, y, z
    return pos


# ---------------------------------------------------------------- mean wind
def test_shear_profile_values():
    c = default_conditions(4, {**CALM, "wind_speed_mps": 5.0, "shear_exponent": 0.14})
    z = np.array([10.0, 100.0, 400.0, 0.0])
    u = mean_wind_speed(z, c)
    np.testing.assert_allclose(u[:3], 5.0 * (z[:3] / 10.0) ** 0.14)
    assert u[1] == pytest.approx(6.90, abs=0.01)          # 10^0.14 = 1.380
    assert u[3] == pytest.approx(5.0 * 0.1 ** 0.14)       # z floored at 1 m, no zero/negative power


def test_wind_direction_convention_and_veer():
    # wind FROM north blows TOWARD south (-y); from west (270) blows toward +x
    c = default_conditions(2, {**CALM, "wind_speed_mps": 4.0, "shear_exponent": 0.2})
    c.wind_from_deg[:] = [0.0, 270.0]
    w = mean_wind(at(2, 10.0), c)
    np.testing.assert_allclose(w, [[0, -4, 0], [4, 0, 0]], atol=1e-12)
    # veer: 10 deg/100 m -> at 110 m the from-direction is 10 deg clockwise of the 10 m direction
    c2 = default_conditions(1, {**CALM, "wind_speed_mps": 4.0, "wind_from_deg": 0.0, "veer_deg_per_100m": 10.0})
    w110 = mean_wind(at(1, 110.0), c2)[0]
    from_deg = np.rad2deg(np.arctan2(-w110[0], -w110[1])) % 360
    assert from_deg == pytest.approx(10.0)


# ---------------------------------------------------------------- thermals
def make_one_thermal(strength=3.0, radius=80.0, x=0.0, y=0.0):
    th = Thermals(1)
    th.x[0, 0], th.y[0, 0], th.radius[0, 0], th.strength[0, 0] = x, y, radius, strength
    th.active[0, 0] = True
    th._update_env_sink(np.array([0]))
    return th


def test_thermal_peak_and_sink_ring():
    s, R = 3.0, 80.0
    th = make_one_thermal(s, R)
    assert th.env_sink[0] == 0.0  # no double-counted environmental sink: the ring IS the compensation
    w = lambda r, z=200.0: th.updraft(at(1, z, x=r))[0]
    assert w(0.0) == pytest.approx(s)
    assert w(R) == pytest.approx(0.0, abs=1e-12)                          # zero crossing at r = R
    assert w(np.sqrt(2) * R) == pytest.approx(-s * np.exp(-2))            # strongest sink in the ring
    assert w(np.sqrt(2) * R) < w(1.2 * R) < 0 and w(np.sqrt(2) * R) < w(2.5 * R) < 0
    assert w(600.0) == pytest.approx(0.0, abs=1e-9)                       # still air far away
    # grows from the ground: zero at z=0, partial at 30 m, full by 60 m
    assert w(0.0, z=0.0) == 0.0 and 0 < w(0.0, z=30.0) < w(0.0, z=60.0) == pytest.approx(s)


def test_thermal_profile_has_zero_net_flux():
    # Allen-style (1-x^2)exp(-x^2) profile: core lift balanced by the sink ring (mass conservation)
    r = np.linspace(0, 10, 200001)
    integrand = (1 - r**2) * np.exp(-r**2) * 2 * np.pi * r
    assert np.trapezoid(integrand, r) == pytest.approx(0.0, abs=1e-6)


def test_thermal_field_net_flux_is_zero():
    """The whole thermal FIELD (several thermals, as the env samples them) has ~zero net vertical flux over
    the domain: the ring sinks balance the cores, no extra subsidence is added on top."""
    rng = np.random.default_rng(3)
    c = default_conditions(4, {**CALM, "thermal_strength_mps": 3.5, "n_thermals": 4})
    th = Thermals(4)
    th.reset(None, c, rng)
    # keep the thermals well inside the integration box so their rings are fully counted
    th.x[:] = rng.uniform(-250, 250, th.x.shape)
    th.y[:] = rng.uniform(-250, 250, th.y.shape)
    g = np.linspace(-700, 700, 561)
    X, Y = np.meshgrid(g, g)
    dA = (g[1] - g[0]) ** 2
    up_flux = []
    for i in range(4):
        pos = np.zeros((X.size, 3))
        pos[:, 0], pos[:, 1], pos[:, 2] = X.ravel(), Y.ravel(), 200.0
        sub = Thermals(X.size)
        for f in ("x", "y", "radius", "strength", "active", "env_sink"):
            getattr(sub, f)[:] = getattr(th, f)[i]
        w = sub.updraft(pos)
        net = w.sum() * dA
        core = np.sum(th.active[i] * Thermals.core_flux(th.strength[i], th.radius[i]))
        up_flux.append(core)
        assert core > 1e4                                  # strong thermals: lots of updraft flux ...
        assert abs(net) < 1e-3 * core                      # ... but the field's net flux is ~0
        assert abs(w.mean()) < 1e-3                        # domain-mean vertical wind ~0 m/s


def test_thermals_reset_and_drift():
    rng = np.random.default_rng(0)
    c = default_conditions(500, {**CALM, "thermal_strength_mps": 2.0, "n_thermals": 3,
                                 "wind_speed_mps": 5.0, "wind_from_deg": 270.0})
    wx = Weather(500, rng)
    wx.reset(None, c)
    th = wx.thermals
    assert np.all(th.active.sum(1) == 3)
    act = th.active
    assert np.all((th.radius[act] >= 30) & (th.radius[act] <= 120))
    assert np.all((th.strength[act] >= 1.0) & (th.strength[act] <= 2.0))
    lst = wx.thermal_list(0)
    assert len(lst) == 3 and set(lst[0]) == {"x", "y", "radius", "strength"}
    x0 = th.x.copy()
    wx.advance(1.0)  # drifts east with wind at 100 m: 5 * 10^0.14 m/s (modulo wrap)
    dx = (th.x - x0 + 600) % 1200 - 600
    np.testing.assert_allclose(dx, 5.0 * 10 ** 0.14, atol=1e-9)


# ---------------------------------------------------------------- gusts
def test_gust_one_minus_cosine_shape():
    D = 2.0
    tau = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, -0.1])
    np.testing.assert_allclose(Gusts.shape(tau, np.full(7, D)), [0, 0.5, 1, 0.5, 0, 0, 0], atol=1e-12)


def test_gust_time_history():
    n, dt = 1, 0.01
    c = default_conditions(n, {**CALM, "gust_rate_per_min": 6000.0, "gust_max_mps": 6.0})  # starts ~at once
    g = Gusts(n)
    rng = np.random.default_rng(3)
    g.reset(None, c, rng)
    g.advance(dt, rng)
    assert g.active[0]
    g.rate[:] = 0.0  # no further onsets, watch this single gust
    D, amp = g.duration[0], g.amp[0].copy()
    assert 1.0 <= D <= 4.0 and 0.25 * 6 <= np.linalg.norm(amp) <= 6.0 + 1e-9
    hist = []
    pos = at(n, 200.0)
    while g.active[0]:
        hist.append(np.linalg.norm(g.velocity(pos)[0]))
        g.advance(dt, rng)
    hist = np.array(hist)
    t = np.arange(len(hist)) * dt
    np.testing.assert_allclose(hist, np.linalg.norm(amp) * 0.5 * (1 - np.cos(2 * np.pi * t / D)), atol=1e-9)
    assert hist.max() == pytest.approx(np.linalg.norm(amp), rel=1e-3)


def test_gust_poisson_rate_and_mostly_horizontal():
    n, dt, T = 2000, 0.05, 120.0
    c = default_conditions(n, {**CALM, "gust_rate_per_min": 2.0, "gust_max_mps": 5.0})
    g = Gusts(n)
    rng = np.random.default_rng(4)
    g.reset(None, c, rng)
    onsets, idle, vert, horiz = 0, 0.0, [], []
    for _ in range(int(T / dt)):
        was = g.active.copy()
        idle += (~was).sum() * dt
        g.advance(dt, rng)
        new = g.active & ((~was) | (g.tau == 0))
        onsets += new.sum()
        vert.append(np.abs(g.amp[new, 2]))
        horiz.append(np.hypot(g.amp[new, 0], g.amp[new, 1]))
    # onsets happen at rate/s while no gust is running
    assert onsets / idle == pytest.approx(2.0 / 60.0, rel=0.08)
    assert np.mean(np.concatenate(vert)) < 0.4 * np.mean(np.concatenate(horiz))
    assert np.all(np.linalg.norm(g.amp, axis=1) <= 5.0 + 1e-9)


# ---------------------------------------------------------------- turbulence
def test_dryden_parameters():
    (su, sv, sw), (lu, lv, lw) = dryden_low_altitude(np.array([1000 * FT, 10 * FT, 0.0]), np.full(3, 10.0))
    assert sw[0] == pytest.approx(1.0) and su[0] == pytest.approx(sw[0], rel=1e-3)   # isotropic at 1000 ft
    assert lu[0] == pytest.approx(1000 * FT, rel=1e-3) and lw[0] == pytest.approx(1000 * FT)
    assert su[1] / sw[1] == pytest.approx(1 / 0.18523 ** 0.4)                      # ≈ 1.96 at 10 ft
    assert lw[1] == pytest.approx(10 * FT) and lu[1] == pytest.approx(10 / 0.18523 ** 1.2 * FT)
    assert su[2] == su[1]  # clamped below 10 ft


def run_turbulence(n=4000, steps=600, dt=0.02, z=100.0, V=18.0, seed=0, **over):
    c = default_conditions(n, {**CALM, "wind_speed_mps": 8.0, "wind_from_deg": 270.0,
                               "shear_exponent": 0.14, **over})
    rng = np.random.default_rng(seed)
    tb = Turbulence(n)
    tb.reset(None, c, rng)
    pos = at(n, z)
    out = np.empty((steps, n, 3))
    for k in range(steps):
        out[k] = tb.step(dt, pos, np.full(n, V), c, rng)
    return out, tb.last_sigma[0], tb.last_length[0]


def test_turbulence_long_run_std_matches_sigma():
    out, sigma, length = run_turbulence()
    # wind from 270 -> u axis = +x (east), lateral-left = +y (north)
    std = out.reshape(-1, 3).std(axis=0)
    np.testing.assert_allclose(std, sigma, rtol=0.03)
    w20 = 8.0 * (20 * FT / 10) ** 0.14
    assert sigma[2] == pytest.approx(0.1 * w20)
    assert np.all(np.abs(out.reshape(-1, 3).mean(axis=0)) < 0.03 * sigma)


def test_turbulence_correlation_time_is_L_over_V():
    dt, V = 0.02, 18.0
    out, sigma, length = run_turbulence(dt=dt, V=V, steps=300)
    lag = 25  # 0.5 s
    for ax in range(3):
        x = out[:, :, ax]
        rho = np.mean(x[:-lag] * x[lag:]) / np.mean(x * x)
        assert rho == pytest.approx(np.exp(-V * lag * dt / length[ax]), abs=0.03)


def test_turbulence_scale_and_convective_part():
    _, s1, _ = run_turbulence(n=8, steps=2)
    _, s2, _ = run_turbulence(n=8, steps=2, turbulence_scale=2.0)
    np.testing.assert_allclose(s2, 2 * s1)
    _, s3, _ = run_turbulence(n=8, steps=2, wind_speed_mps=0.0, thermal_strength_mps=3.0)
    assert np.all(s3 > 0) and s3[2] == pytest.approx(0.4 * 3.0)  # pure convective turbulence
    _, s0, _ = run_turbulence(n=8, steps=2, wind_speed_mps=0.0)
    np.testing.assert_allclose(s0, 0.0)


# ---------------------------------------------------------------- facade
def run_weather(seed, n=64, steps=200, dt=0.02, cond_seed=7):
    c = sample_conditions(np.random.default_rng(cond_seed), n)
    wx = Weather(n)
    wx.reset(None, c, np.random.default_rng(seed))
    pos = np.random.default_rng(1).uniform([-500, -500, 0], [500, 500, 400], (n, 3))
    out = [wx.step(dt, pos, np.full(n, 18.0), k * dt) for k in range(steps)]
    return np.array(out), wx


def test_determinism_by_seed():
    a, _ = run_weather(11)
    b, _ = run_weather(11)
    c, _ = run_weather(12)
    assert np.array_equal(a, b)
    assert not np.allclose(a, c)


def test_calm_is_zero_and_components_sum():
    n = 8
    c = default_conditions(n, CALM)
    wx = Weather(n, np.random.default_rng(0))
    wx.reset(None, c)
    w = wx.step(0.02, at(n, 100.0), np.full(n, 18.0), 0.0)
    np.testing.assert_allclose(w, 0.0)
    out, wx = run_weather(3)
    comp = wx.components()
    np.testing.assert_allclose(comp["mean"] + comp["thermal"] + comp["gust"] + comp["turb"], comp["total"])
    assert np.array_equal(comp["total"], out[-1])
    assert comp["turb_sigma"].shape == (64, 3)


def test_partial_reset_only_touches_masked_envs():
    out, wx = run_weather(5, n=10)
    x_before, eta_before = wx.thermals.x.copy(), wx.turbulence.eta.copy()
    mask = np.zeros(10, bool)
    mask[[2, 7]] = True
    wx.reset(mask, wx.cond, np.random.default_rng(99))
    assert np.array_equal(wx.thermals.x[~mask], x_before[~mask])
    assert np.array_equal(wx.turbulence.eta[~mask], eta_before[~mask])
    assert not np.array_equal(wx.thermals.x[mask], x_before[mask])


def test_second_aircraft_shares_fields_but_not_turbulence():
    n = 16
    c = sample_conditions(np.random.default_rng(2), n, {"wind_speed_mps": 8.0, "n_thermals": 4})
    wx = Weather(n, np.random.default_rng(0))
    turb2 = wx.new_turbulence()
    wx.reset(None, c, extra_turbulence=[turb2])
    pos = at(n, 150.0)
    wx.advance(0.02)
    a = wx.sample(0.02, pos, np.full(n, 18.0))
    b = wx.sample(0.02, pos, np.full(n, 25.0), turb2)
    for k in ("mean", "thermal", "gust"):
        assert np.array_equal(a[k], b[k])
    assert not np.allclose(a["turb"], b["turb"])


def test_no_nan_with_extreme_inputs():
    n = 512
    c = sample_conditions(np.random.default_rng(0), n, {"turbulence_scale": 2.5, "gust_rate_per_min": 4.0})
    wx = Weather(n, np.random.default_rng(1))
    wx.reset(None, c)
    rng = np.random.default_rng(2)
    for k in range(300):
        pos = rng.uniform([-700, -700, -10], [700, 700, 600], (n, 3))
        v = rng.uniform(-5, 40, n)
        v[:3] = [0.0, np.nan, np.inf]
        w = wx.step(0.01, pos, v, k * 0.01)
        assert np.all(np.isfinite(w))
    assert np.all(np.abs(w) < 60)
