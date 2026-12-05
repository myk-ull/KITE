import numpy as np
import pytest

from skysim.atmosphere import (
    air_properties, cloud_base_agl, dewpoint_k, icing_rate, isa_density_altitude,
    saturation_vapour_pressure,
)
from skysim.config import (
    CONDITION_SPECS, Conditions, default_conditions, sample_conditions,
)

ISA = {"field_elevation_m": 0.0, "surface_temp_c": 15.0, "qnh_pa": 101325.0,
       "lapse_rate_k_per_m": 0.0065, "surface_rh": 0.0}


def isa(n=1, **kw):
    return default_conditions(n, {**ISA, **kw})


# ---------------------------------------------------------------- config
def test_sample_conditions_ranges_and_overrides():
    rng = np.random.default_rng(0)
    c = sample_conditions(rng, 2000)
    for s in CONDITION_SPECS:
        v = getattr(c, s.name)
        assert v.shape == (2000,)
        assert v.min() >= s.lo and v.max() <= s.hi, s.name
    assert set(np.unique(c.n_thermals)) == set(range(7))
    c2 = sample_conditions(np.random.default_rng(0), 2000, {"wind_speed_mps": 3.0})
    assert np.all(c2.wind_speed_mps == 3.0)
    # other fields unaffected by the override (same seed)
    assert np.array_equal(c2.surface_temp_c, c.surface_temp_c)
    with pytest.raises(KeyError):
        sample_conditions(rng, 2, {"bogus": 1})


def test_conditions_subset_assign_to_dict():
    c = sample_conditions(np.random.default_rng(1), 5)
    mask = np.array([True, False, True, False, False])
    new = sample_conditions(np.random.default_rng(2), 2)
    c.assign(mask, new)
    assert c.surface_temp_c[0] == new.surface_temp_c[0] and c.surface_temp_c[2] == new.surface_temp_c[1]
    sub = c.subset(mask)
    assert sub.n == 2 and sub.qnh_pa[1] == new.qnh_pa[1]
    full = sample_conditions(np.random.default_rng(3), 5)
    c.assign(mask, full)  # same-N form
    assert c.qnh_pa[2] == full.qnh_pa[2] and c.qnh_pa[1] != full.qnh_pa[1]
    d = c.to_dict(0)
    assert set(d) == set(Conditions.field_names()) and isinstance(d["n_thermals"], int)
    assert all(isinstance(v, (int, float)) for v in d.values())


# ---------------------------------------------------------------- atmosphere
def test_isa_sea_level():
    a = air_properties(0.0, isa())
    assert a["rho"][0] == pytest.approx(1.225, abs=1e-3)
    assert a["pressure_pa"][0] == pytest.approx(101325.0, rel=1e-9)
    assert a["temp_k"][0] == pytest.approx(288.15)
    assert a["speed_of_sound"][0] == pytest.approx(340.3, abs=0.2)
    assert a["density_altitude_m"][0] == pytest.approx(0.0, abs=1.0)


@pytest.mark.parametrize("z,p_ref,rho_ref", [(1000, 89876, 1.1117), (2000, 79501, 1.0066), (3000, 70121, 0.9093)])
def test_isa_table(z, p_ref, rho_ref):
    a = air_properties(float(z), isa())
    assert a["pressure_pa"][0] == pytest.approx(p_ref, rel=5e-4)
    assert a["rho"][0] == pytest.approx(rho_ref, rel=1e-3)
    assert a["temp_k"][0] == pytest.approx(288.15 - 0.0065 * z)


def test_field_elevation_equivalent_to_height():
    # ISA field at 1000 m MSL: surface air == ISA air at 1000 m.
    a = air_properties(0.0, isa(field_elevation_m=1000.0, surface_temp_c=15.0 - 6.5))
    assert a["rho"][0] == pytest.approx(1.1117, rel=1e-3)
    assert a["altitude_msl_m"][0] == 1000.0


def test_density_altitude_isa_equals_geometric():
    z = np.array([0.0, 100.0, 400.0])
    a = air_properties(z, isa(3))
    np.testing.assert_allclose(a["density_altitude_m"], z, atol=1.0)
    np.testing.assert_allclose(a["pressure_altitude_m"], z, atol=1.0)


def test_hot_and_high_density_altitude():
    # 2500 m field at 40 °C: ISA temp there is -1.25 °C, so ~41 K hotter -> ~+1500 m (≈36 m/K rule).
    a = air_properties(0.0, isa(field_elevation_m=2500.0, surface_temp_c=40.0))
    assert 3800 < a["density_altitude_m"][0] < 4200
    assert a["rho"][0] < 0.85
    # cold, dense day: density altitude below sea level
    b = air_properties(0.0, isa(surface_temp_c=-20.0, qnh_pa=104000.0))
    assert b["density_altitude_m"][0] < -1000 and b["rho"][0] > 1.4


def test_humid_air_less_dense():
    dry = air_properties(0.0, isa(surface_temp_c=30.0, surface_rh=0.0))
    wet = air_properties(0.0, isa(surface_temp_c=30.0, surface_rh=1.0))
    assert wet["rho"][0] < dry["rho"][0]
    # saturated 30 °C air (e ≈ 4.25 kPa) is ~1.6 % lighter: drho = e (1/R_d - 1/R_v) / T ≈ 0.0185
    assert (dry["rho"][0] - wet["rho"][0]) / dry["rho"][0] == pytest.approx(0.0158, rel=0.05)


def test_saturation_vapour_pressure_known_values():
    es = saturation_vapour_pressure(np.array([273.15, 293.15, 303.15, 263.15]))
    np.testing.assert_allclose(es, [611.2, 2338.8, 4246.0, 286.5], rtol=6e-3)
    # dewpoint inverts e_sat
    t = np.array([250.0, 280.0, 300.0])
    np.testing.assert_allclose(dewpoint_k(saturation_vapour_pressure(t)), t, atol=1e-9)


def test_cloud_base_125m_per_degree():
    for t_c, rh in [(20.0, 0.5), (10.0, 0.8), (30.0, 0.3)]:
        c = isa(surface_temp_c=t_c, surface_rh=rh)
        spread = t_c + 273.15 - dewpoint_k(rh * saturation_vapour_pressure(t_c + 273.15))
        assert cloud_base_agl(c)[0] == pytest.approx(125.0 * spread, rel=1e-9)
    # 20 °C, 50 % RH: dewpoint ≈ 9.3 °C -> base ≈ 1340 m
    assert cloud_base_agl(isa(surface_temp_c=20.0, surface_rh=0.5))[0] == pytest.approx(1340, abs=30)


def test_cloud_flag_and_saturation():
    c = isa(2, surface_temp_c=5.0, surface_rh=0.9)  # spread ≈ 1.5 K -> base ≈ 190 m
    base = cloud_base_agl(c)[0]
    below = air_properties(np.array([base - 20, base - 1]), c)
    above = air_properties(np.array([base + 1, base + 100]), c)
    assert not below["in_cloud"].any() and above["in_cloud"].all()
    assert np.all(below["rh"] < 1.0) and np.all(below["rh"] > 0.9)  # RH rises with height
    np.testing.assert_allclose(above["rh"], 1.0)
    np.testing.assert_allclose(above["dewpoint_k"], above["temp_k"])
    fog = air_properties(0.0, isa(surface_rh=1.0))
    assert fog["in_cloud"][0] and fog["cloud_base_agl_m"][0] == pytest.approx(0.0, abs=1e-6)


def test_mixing_ratio_conserved_below_cloud():
    c = isa(3, surface_temp_c=25.0, surface_rh=0.3)
    a = air_properties(np.array([0.0, 200.0, 400.0]), c)
    assert not a["in_cloud"].any()
    np.testing.assert_allclose(a["mixing_ratio"], a["mixing_ratio"][0], rtol=1e-9)
    assert np.all(np.diff(a["rh"]) > 0)


def test_icing_rate():
    temps = np.array([5.0, 0.0, -5.0, -10.0, -20.0])
    air = {"temp_c": temps, "in_cloud": np.ones(5, bool)}
    r = icing_rate(air)
    assert r[0] == 0 and r[4] == 0
    assert r[2] == r.max() and 1 / 130 < r[2] <= 1 / 55       # full icing in ~60 s at the peak
    assert 0 < r[1] < r[2] and 0 < r[3] < r[2]
    assert np.all(icing_rate({"temp_c": temps, "in_cloud": np.zeros(5, bool)}) == 0)
    # end-to-end: freezing cloud at 300 m AGL
    c = isa(surface_temp_c=-2.0, surface_rh=0.95, lapse_rate_k_per_m=0.0065)
    a = air_properties(300.0, c)
    assert a["in_cloud"][0] and icing_rate(a)[0] > 0


def test_random_conditions_no_nan():
    c = sample_conditions(np.random.default_rng(5), 4000)
    for z in [-5.0, 0.0, 50.0, 400.0]:
        a = air_properties(z, c)
        for k, v in a.items():
            assert np.all(np.isfinite(v)), k
        assert np.all((a["rho"] > 0.6) & (a["rho"] < 1.6))
        assert np.all(a["rh"] <= 1.0 + 1e-12)


def test_isa_density_altitude_inverse():
    assert isa_density_altitude(1.225)[()] == pytest.approx(0.0, abs=1.0)
    assert isa_density_altitude(0.9093)[()] == pytest.approx(3000, abs=5)
