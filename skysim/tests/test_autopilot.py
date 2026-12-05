"""Tests for skysim.sensors and skysim.autopilot (closed loop in constant air via tests/_harness.py)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _harness import fly  # noqa: E402
from skysim import aircraft as ac  # noqa: E402
from skysim.sensors import OBS_VECTOR_FIELDS, SensorConfig, SensorSuite, to_vector  # noqa: E402


# ---------------------------------------------------------------- sensors
def _sea_level_air(z):
    p = 101325.0 * (1 - 0.0065 * z / 288.15) ** 5.25588
    return {"pressure_pa": p, "temp_k": 288.15 - 0.0065 * z, "rho": np.full_like(z, 1.225)}


def test_gps_latency_and_rate_without_noise():
    cfg = SensorConfig(gps_sigma_h_m=0, gps_sigma_v_m=0, gps_vel_sigma_mps=0, qnh_error_max_pa=0, baro_sigma_m=0)
    n = 4
    params = ac.nominal_params(n)
    s = ac.init_state(params, np.tile([0, 0, 100.0], (n, 1)), np.tile([18.0, 0, 0], (n, 1)))
    sens = SensorSuite(n, np.random.default_rng(0), cfg)
    cond = {"qnh_pa": np.full(n, 101325.0), "field_elevation_m": np.zeros(n)}
    hist_x = []
    for k in range(200):
        t = k * 0.02
        hist_x.append(s.pos[:, 0].copy())
        obs = sens.read(s, _sea_level_air(s.pos[:, 2]), cond, t, params.pitot_heater)
        if k > 30:
            age = obs["gps_age_s"]
            assert np.all((age >= 0.2 - 1e-9) & (age <= 0.4 + 1e-9))
            idx = np.rint((t - age) / 0.02).astype(int)
            truth_then = np.array(hist_x)[idx, np.arange(n)]
            assert np.allclose(obs["gps_pos"][:, 0], truth_then)
            assert np.allclose(obs["baro_alt_agl"], s.pos[:, 2], atol=0.05)   # ISA day, exact QNH
        for _ in range(2):
            ac.step(s, params, np.array([[0, 1, 0.35]] * n), np.zeros((n, 3)), np.full(n, 1.225),
                    np.full(n, 288.0), 0.0, 0.01)


def test_baro_error_on_hot_day():
    """On a hot day the air column is expanded: the ISA altimeter UNDER-reads height above the field."""
    n = 1
    params = ac.nominal_params(n)
    s = ac.init_state(params, np.array([[0, 0, 300.0]]), np.array([[18.0, 0, 0]]))
    cfg = SensorConfig(qnh_error_max_pa=0, baro_sigma_m=0)
    sens = SensorSuite(n, np.random.default_rng(0), cfg)
    t_s = 288.15 + 25
    p_s = 101325.0
    T = t_s - 0.0065 * 300
    p = p_s * (T / t_s) ** (9.80665 / (287.058 * 0.0065))
    obs = sens.read(s, {"pressure_pa": np.array([p]), "temp_k": np.array([T]), "rho": np.array([1.1])},
                    {"qnh_pa": np.array([p_s]), "field_elevation_m": np.zeros(1)}, 0.0)
    assert 300 * 0.9 < obs["baro_alt_agl"][0] < 300 - 10


def test_pitot_blocks_with_ice_only_without_heater():
    n = 2
    params = ac.nominal_params(n, {"pitot_heater": np.array([False, True])})
    s = ac.init_state(params, np.tile([0, 0, 100.0], (n, 1)), np.tile([18.0, 0, 0], (n, 1)))
    sens = SensorSuite(n, np.random.default_rng(0))
    cond = {"qnh_pa": np.full(n, 101325.0), "field_elevation_m": np.zeros(n)}
    s.ice[:] = 0.5
    for k in range(1000):
        obs = sens.read(s, _sea_level_air(s.pos[:, 2]), cond, k * 0.02, params.pitot_heater)
    assert obs["ias"][0] < 1.0 and sens.pitot_blocked[0]
    assert abs(obs["ias"][1] - 18.0) < 1.5 and not sens.pitot_blocked[1]


def test_to_vector_shape_and_finite():
    n = 5
    params = ac.nominal_params(n)
    s = ac.init_state(params, np.tile([0, 0, 100.0], (n, 1)), np.tile([18.0, 0, 0], (n, 1)))
    sens = SensorSuite(n, np.random.default_rng(0))
    obs = sens.read(s, _sea_level_air(s.pos[:, 2]), {"qnh_pa": np.full(n, 101325.0), "field_elevation_m": np.zeros(n)},
                    0.0, marker=np.tile([100.0, 50.0, 80.0], (n, 1)))
    v = to_vector(obs)
    assert v.shape == (n, len(OBS_VECTOR_FIELDS)) and v.dtype == np.float32 and np.all(np.isfinite(v))
    assert np.allclose(SensorSuite.to_vector(obs), v)


# ---------------------------------------------------------------- autopilot (closed loop)
def test_autopilot_calm_success():
    r = fly(n=128, seed=11)
    assert r["success"] >= 0.95, r
    assert r["crash"] == 0.0


def test_autopilot_crosswind():
    r = fly(n=128, seed=12, wind=(0.0, 8.0, 0.0))
    assert r["success"] >= 0.85
    assert r["crash"] == 0.0


def test_autopilot_hot_and_high():
    r = fly(n=128, seed=13, rho=0.9, temp_k=303.15)
    assert r["success"] >= 0.9
    assert r["crash"] == 0.0


def test_autopilot_synthetic_airspeed_when_pitot_blocks():
    r = fly(n=128, seed=14, ice_at=(5.0, 0.45), params_overrides={"pitot_heater": False})
    assert r["ever_pitot_blocked"].mean() > 0.9
    assert r["success"] >= 0.85
    assert r["crash"] == 0.0


def test_autopilot_deterministic():
    a = fly(n=32, seed=3, t_max=20.0)
    b = fly(n=32, seed=3, t_max=20.0)
    assert np.array_equal(a["min_d"], b["min_d"])


def test_baro_over_reads_on_cold_day():
    """Cold air column is compressed: pressure falls faster with height, so an ISA altimeter OVER-reads.
    True 300 m AGL above a 500 m field at -20 C (correct QNH dialled in) reads well above 300 m."""
    from skysim.atmosphere import air_properties
    from skysim.config import default_conditions
    cond = default_conditions(1, {"field_elevation_m": 500.0, "surface_temp_c": -20.0, "qnh_pa": 101325.0,
                                  "lapse_rate_k_per_m": 0.0065, "surface_rh": 0.3})
    params = ac.nominal_params(1)
    s = ac.init_state(params, np.array([[0, 0, 300.0]]), np.array([[18.0, 0, 0]]))
    sens = SensorSuite(1, np.random.default_rng(0), SensorConfig(qnh_error_max_pa=0, baro_sigma_m=0))
    air = air_properties(np.array([300.0]), cond)
    obs = sens.read(s, air, cond, 0.0)
    assert obs["baro_alt_agl"][0] > 300.0 + 15.0          # ~ +12 % (T_ISA/T_actual) -> ~+35 m
    # and at the field itself it reads ~0 (QNH correct): the error grows with height above the field
    air0 = air_properties(np.array([0.0]), cond)
    s.pos[:, 2] = 0.0
    assert abs(sens.read(s, air0, cond, 0.0)["baro_alt_agl"][0]) < 1.0


def test_new_sensors_load_factor_ice_detector_battery():
    n = 3
    params = ac.nominal_params(n)
    s = ac.init_state(params, np.tile([0, 0, 100.0], (n, 1)), np.tile([18.0, 0, 0], (n, 1)))
    s.load_factor[:] = [1.0, 2.0, 0.5]
    s.soc[:] = [1.0, 0.5, 0.2]
    sens = SensorSuite(n, np.random.default_rng(0))
    cond = {"qnh_pa": np.full(n, 101325.0), "field_elevation_m": np.zeros(n)}
    nz, det, soc = [], [], []
    for k in range(500):
        t = k * 0.02
        if 2.0 <= t < 6.0:
            s.ice[1] += 0.015 * 0.02          # env 1 accretes ice between t=2 and 6 s
        obs = sens.read(s, _sea_level_air(s.pos[:, 2]), cond, t, params.pitot_heater)
        nz.append(obs["load_factor"])
        det.append(obs["ice_detected"])
        soc.append(obs["battery_soc"])
    nz, det, soc = map(np.array, (nz, det, soc))
    assert np.allclose(nz.mean(0), [1.0, 2.0, 0.5], atol=0.02) and 0.02 < nz.std(0).mean() < 0.1
    tt = np.arange(500) * 0.02
    assert det[:, 0].max() == 0.0 and det[:, 2].max() == 0.0           # never trips without icing
    icing = (tt > 2.1) & (tt < 6.0)
    assert det[icing, 1].mean() > 0.9                                  # trips while accreting (few dropouts)
    assert det[tt > 8.5, 1].max() == 0.0                               # clears ~2 s after accretion stops
    assert np.allclose(soc.mean(0), [1.0, 0.5, 0.2], atol=0.02)


def test_obs_vector_has_density_battery_and_stall_cues():
    n = 2
    params = ac.nominal_params(n)
    s = ac.init_state(params, np.tile([0, 0, 100.0], (n, 1)), np.tile([18.0, 0, 0], (n, 1)))
    s.soc[:] = [0.9, 0.3]
    sens = SensorSuite(n, np.random.default_rng(0), SensorConfig(soc_sigma=0.0, soc_sag_per_w=0.0))
    air = _sea_level_air(s.pos[:, 2])
    air["pressure_pa"] = np.array([95000.0, 80000.0])                  # sea level-ish vs. high field
    obs = sens.read(s, air, {"qnh_pa": np.full(n, 101325.0), "field_elevation_m": np.zeros(n)}, 0.0,
                    marker=np.tile([100.0, 50.0, 80.0], (n, 1)))
    v = to_vector(obs)
    f = list(OBS_VECTOR_FIELDS)
    assert len(f) == 20 and v.shape == (n, 20) and f[-1] == "baro_minus_gps/10"
    for name in ("static_p/101325", "oat_c/30", "battery_soc", "load_factor/2", "ice_detected"):
        assert name in f
    sp = v[:, f.index("static_p/101325")]
    assert sp[0] > sp[1] and abs(sp[1] - obs["static_pressure_pa"][1] / 101325) < 1e-6
    assert np.allclose(v[:, f.index("battery_soc")], [0.9, 0.3])


# ---------------------------------------------------------------- autopilot: sensor obs only
SENSOR_KEYS = {"t", "gps_pos", "gps_vel", "gps_age_s", "baro_alt_agl", "static_pressure_pa", "ias", "oat_k",
               "bank", "heading", "gamma", "load_factor", "ice_detected", "battery_soc", "marker"}


def _hand_obs(n, **kw):
    """An obs dict built by hand - no aircraft state / truth object anywhere."""
    obs = {"t": np.zeros(n), "gps_pos": np.tile([0.0, 0.0, 100.0], (n, 1)), "gps_vel": np.tile([18.0, 0, 0], (n, 1)),
           "gps_age_s": np.full(n, 0.2), "baro_alt_agl": np.full(n, 100.0), "static_pressure_pa": np.full(n, 100129.0),
           "ias": np.full(n, 18.0), "oat_k": np.full(n, 287.5), "bank": np.zeros(n), "heading": np.zeros(n),
           "gamma": np.zeros(n), "load_factor": np.ones(n), "ice_detected": np.zeros(n), "battery_soc": np.ones(n),
           "marker": np.tile([300.0, 100.0, 120.0], (n, 1))}
    obs.update(kw)
    return obs


class _KeyRecorder(dict):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.seen = set()

    def __getitem__(self, k):
        self.seen.add(k)
        return super().__getitem__(k)

    def get(self, k, default=None):
        self.seen.add(k)
        return super().get(k, default)


def test_autopilot_uses_sensor_obs_only():
    from skysim.autopilot import Autopilot
    n = 4
    ap = Autopilot(n)
    obs = _KeyRecorder(_hand_obs(n))
    for _ in range(50):
        a = ap.act(obs, 0.02)
    assert a.shape == (n, 3) and np.all(np.isfinite(a))
    assert obs.seen <= SENSOR_KEYS, obs.seen - SENSOR_KEYS          # only sensor readings were read


def test_autopilot_action_independent_of_unobserved_truth():
    """Same sensor readings -> same action, whatever the (unobserved) true ice / mass / stall state is."""
    from skysim.autopilot import Autopilot
    n = 2
    params = ac.nominal_params(n, {"mass_kg": np.array([2.6, 3.6])})
    s = ac.init_state(params, np.tile([0, 0, 100.0], (n, 1)), np.tile([18.0, 0, 0], (n, 1)))
    s.ice[:] = [0.0, 0.8]
    s.stalled[:] = [False, True]
    cfg = SensorConfig(gps_sigma_h_m=0, gps_sigma_v_m=0, gps_vel_sigma_mps=0, qnh_error_max_pa=0, baro_sigma_m=0,
                       ias_sigma_mps=0, oat_sigma_k=0, bank_sigma_rad=0, heading_sigma_rad=0, gamma_sigma_rad=0,
                       nz_sigma_g=0, soc_sigma=0, ice_detect_dropout=0)
    sens = SensorSuite(n, np.random.default_rng(0), cfg)
    obs = sens.read(s, _sea_level_air(s.pos[:, 2]), {"qnh_pa": np.full(n, 101325.0), "field_elevation_m": np.zeros(n)},
                    0.0, np.array([True, True]), marker=np.tile([300.0, 100.0, 120.0], (n, 1)))
    for k, v in obs.items():                                       # truth differs, readings identical
        assert np.allclose(v[0], v[1]), k
    a = Autopilot(n).act(obs, 0.02)
    assert np.allclose(a[0], a[1])


def test_autopilot_stall_speed_adapts_to_ice_detector_and_low_speed_margins():
    from skysim.autopilot import Autopilot
    n = 2
    ap = Autopilot(n)
    det = np.array([0.0, 1.0])
    for k in range(int(40 / 0.02)):                                # 40 s; env 1 flies in icing conditions
        ap.act(_hand_obs(n, ice_detected=det, oat_k=np.full(n, 268.0), t=np.full(n, k * 0.02)), 0.02)
    vs = ap.debug["vs1_est"]
    assert 8.8 < vs[0] < 9.4                                        # clean nominal airframe ~9.1 m/s
    assert ap.ice_est[1] > 0.5 and vs[1] > 1.15 * vs[0]             # iced: estimated stall speed up
    # at low IAS the bank and load-factor commands keep a stall margin (marker far to the right)
    ap2 = Autopilot(n)
    obs = _hand_obs(n, ias=np.array([18.0, 11.5]), marker=np.tile([0.0, -300.0, 100.0], (n, 1)))
    for _ in range(5):
        a = ap2.act(obs, 0.02)
    assert abs(a[1, 0]) < abs(a[0, 0])                              # less bank when slow
    n_avail = 0.85 * (11.5 / ap2.debug["vs1_est"][1]) ** 2
    assert a[1, 1] <= n_avail + 1e-9 and a[1, 1] <= 1.0 / np.cos(a[1, 0]) * 1.2
