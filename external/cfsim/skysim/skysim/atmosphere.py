"""Atmosphere: temperature, pressure, humidity, air density, cloud and icing — batched over N envs.

Why it matters for flight: lift, drag and propeller thrust all scale with air density rho.
Hot air, high airfields and low pressure ("hot & high") make thin air, so the aircraft needs a
higher true airspeed to fly and the motor produces less thrust. Humid air is slightly LESS dense
than dry air (water vapour, M=18 g/mol, is lighter than dry air, M=29 g/mol). When rising air
cools to its dewpoint it condenses into cloud; flying through cloud at temperatures a little below
freezing makes supercooled droplets freeze onto the airframe (icing).

Model summary (all formulas standard meteorology):
- Temperature falls linearly with height: T(z) = T_s - lapse * z.
- Surface pressure from QNH with the ISA barometric formula; aloft the hydrostatic equation
  integrated with the local lapse rate: p = p_s (T/T_s)^(g / (R_d lapse)).
- Saturation vapour pressure: Magnus/Tetens form with Alduchov & Eskridge (1996) coefficients.
- Water vapour mixing ratio is conserved with height below cloud base (no mixing in/out).
- Cloud base = lifting condensation level (Espy / Lawrence 2005: ≈125 m per °C of surface
  temperature-dewpoint spread). Above it the air is saturated (RH = 100 %, in_cloud = True).
- Moist-air density from Dalton's law: rho = (p - e)/(R_d T) + e/(R_v T).
"""
from __future__ import annotations

import numpy as np

from .config import Conditions

# --- physical constants (SI) ---
G0 = 9.80665            # standard gravity, m/s^2
R_D = 287.058           # specific gas constant of dry air, J/(kg K)
R_V = 461.495           # specific gas constant of water vapour, J/(kg K)
EPS = R_D / R_V         # ≈ 0.622, ratio of molar masses water/dry air
GAMMA = 1.4             # ratio of specific heats for air
T0_C = 273.15           # 0 °C in K

# --- International Standard Atmosphere (troposphere) ---
ISA_T0 = 288.15         # K
ISA_P0 = 101325.0       # Pa
ISA_LAPSE = 0.0065      # K/m
ISA_RHO0 = ISA_P0 / (R_D * ISA_T0)          # ≈ 1.225 kg/m^3
ISA_EXP = G0 / (R_D * ISA_LAPSE)            # ≈ 5.2559 (barometric exponent)

LCL_M_PER_K = 125.0     # cloud base height per K of temperature-dewpoint spread (Lawrence 2005)

# --- Magnus/Tetens saturation vapour pressure over liquid water (Alduchov & Eskridge 1996) ---
# Over water (not ice) on purpose: cloud droplets stay liquid ("supercooled") well below 0 °C.
_MAG_A, _MAG_B, _MAG_C = 610.94, 17.625, 243.04   # Pa, -, °C

# --- icing ---
PEAK_ICING_RATE = 1.0 / 60.0   # ice fraction per second at the worst temperature (-5 °C)
ICING_T_WARM_C = 1.0           # no icing above this (droplets don't freeze)
ICING_T_PEAK_C = -5.0          # worst: lots of supercooled liquid water that freezes on impact
ICING_T_COLD_C = -15.0         # colder clouds are mostly ice crystals that bounce off
ICING_REF_TAS = 18.0           # m/s, airspeed at which the nominal rate applies


def saturation_vapour_pressure(temp_k):
    """Saturation vapour pressure over liquid water, Pa (Magnus/Tetens; <0.4 % error -40..50 °C)."""
    tc = np.asarray(temp_k, dtype=np.float64) - T0_C
    return _MAG_A * np.exp(_MAG_B * tc / (tc + _MAG_C))


def dewpoint_k(vapour_pressure_pa):
    """Dewpoint (K): temperature at which the given vapour pressure would saturate (Magnus inverted)."""
    e = np.maximum(np.asarray(vapour_pressure_pa, dtype=np.float64), 1e-3)  # guard log(0)
    g = np.log(e / _MAG_A)
    return _MAG_C * g / (_MAG_B - g) + T0_C


def isa_density_altitude(rho):
    """ISA altitude (m MSL) at which the standard atmosphere has density `rho`.

    Pilots use this as the 'performance altitude': at 3000 m density altitude the aircraft flies
    and climbs like it would at 3000 m on a standard day, whatever the real height.
    """
    ratio = np.clip(np.asarray(rho, dtype=np.float64) / ISA_RHO0, 1e-6, None)
    return ISA_T0 / ISA_LAPSE * (1.0 - ratio ** (1.0 / (ISA_EXP - 1.0)))


def isa_pressure_altitude(p):
    """ISA altitude (m MSL) at which standard pressure equals `p` (what an altimeter set to 1013.25 shows)."""
    ratio = np.clip(np.asarray(p, dtype=np.float64) / ISA_P0, 1e-6, None)
    return ISA_T0 / ISA_LAPSE * (1.0 - ratio ** (1.0 / ISA_EXP))


def surface_pressure(cond: Conditions):
    """Pressure at the ground, Pa: QNH reduced to field elevation with the ISA barometric formula."""
    return cond.qnh_pa * (1.0 - ISA_LAPSE * cond.field_elevation_m / ISA_T0) ** ISA_EXP


def cloud_base_agl(cond: Conditions):
    """Cloud base height above ground (m) ≈ 125 m per °C of surface temperature–dewpoint spread.

    This is the lifting condensation level: a parcel lifted from the ground cools dry-adiabatically
    (~9.8 K/km) while its dewpoint drops only ~1.8 K/km, so they meet after spread / 8 K/km ≈ 125 m/K.
    RH = 100 % at the surface gives 0 m = fog.
    """
    t_s = cond.surface_temp_c + T0_C
    e_s = np.clip(cond.surface_rh, 0.0, 1.0) * saturation_vapour_pressure(t_s)
    spread = np.maximum(t_s - dewpoint_k(e_s), 0.0)
    return LCL_M_PER_K * spread


def air_properties(z_agl, cond: Conditions) -> dict:
    """Air state at height `z_agl` (m above ground; scalar or (N,)) for every env.

    Returns a dict of (N,) arrays:
      temp_k, temp_c, pressure_pa, vapour_pressure_pa, mixing_ratio, rh, dewpoint_k, in_cloud (bool),
      rho (kg/m^3), speed_of_sound (m/s), density_altitude_m (MSL), pressure_altitude_m (MSL),
      cloud_base_agl_m, altitude_msl_m.
    """
    n = cond.n
    z = np.maximum(np.broadcast_to(np.asarray(z_agl, dtype=np.float64), (n,)), 0.0)  # no air below ground
    lapse = cond.lapse_rate_k_per_m

    # Temperature: linear lapse; floor at 150 K only as a NaN guard (never reached in the arena).
    t_s = cond.surface_temp_c + T0_C
    t = np.maximum(t_s - lapse * z, 150.0)

    # Pressure: hydrostatic balance dp/dz = -rho g with linear T(z) gives a power law.
    # For a (near) isothermal layer the power law degenerates to the exponential p_s exp(-g z / (R T)).
    p_s = surface_pressure(cond)
    safe_lapse = np.where(lapse > 1e-6, lapse, 1.0)
    p_power = p_s * (t / t_s) ** (G0 / (R_D * safe_lapse))
    p_iso = p_s * np.exp(-G0 * z / (R_D * t_s))
    p = np.where(lapse > 1e-6, p_power, p_iso)

    # Humidity: surface vapour pressure from RH, then conserve the mixing ratio w = eps e / (p - e).
    e_sat_s = saturation_vapour_pressure(t_s)
    e_s = np.clip(cond.surface_rh, 0.0, 1.0) * e_sat_s
    w = EPS * e_s / np.maximum(p_s - e_s, 1.0)
    e_unsat = w * p / (EPS + w)               # vapour pressure aloft if no condensation
    e_sat = saturation_vapour_pressure(t)

    # Cloud: above the condensation level (or wherever the ambient air would supersaturate) the air
    # is saturated — excess vapour has condensed into droplets.
    cloud_base = cloud_base_agl(cond)
    in_cloud = (z >= cloud_base) | (e_unsat >= e_sat)
    e = np.where(in_cloud, e_sat, np.minimum(e_unsat, e_sat))
    rh = e / e_sat
    td = np.minimum(dewpoint_k(e), t)

    # Moist air density (Dalton): partial pressures of dry air and vapour, each an ideal gas.
    rho = (p - e) / (R_D * t) + e / (R_V * t)

    # Speed of sound uses virtual temperature (the temperature dry air would need for the same density).
    t_virtual = p / (rho * R_D)
    a = np.sqrt(GAMMA * R_D * t_virtual)

    return {
        "temp_k": t,
        "temp_c": t - T0_C,
        "pressure_pa": p,
        "vapour_pressure_pa": e,
        "mixing_ratio": EPS * e / np.maximum(p - e, 1.0),
        "rh": rh,
        "dewpoint_k": td,
        "in_cloud": in_cloud,
        "rho": rho,
        "speed_of_sound": a,
        "density_altitude_m": isa_density_altitude(rho),
        "pressure_altitude_m": isa_pressure_altitude(p),
        "cloud_base_agl_m": cloud_base,
        "altitude_msl_m": cond.field_elevation_m + z,
    }


def icing_temperature_factor(temp_c):
    """0..1 icing severity vs temperature: 0 above +1 °C, peak 1 at -5 °C, back to 0 at -15 °C.

    Above freezing droplets don't freeze; around -5 °C clouds hold the most supercooled liquid
    water, which freezes on impact; below ~-15 °C clouds are mostly ice crystals that don't stick.
    """
    tc = np.asarray(temp_c, dtype=np.float64)
    warm_side = (ICING_T_WARM_C - tc) / (ICING_T_WARM_C - ICING_T_PEAK_C)
    cold_side = (tc - ICING_T_COLD_C) / (ICING_T_PEAK_C - ICING_T_COLD_C)
    return np.clip(np.minimum(warm_side, cold_side), 0.0, 1.0)


def icing_rate(air: dict, tas=None):
    """Airframe ice accretion rate (fraction of 'fully iced' per second), shape (N,).

    Non-zero only in cloud with T in [-15, +1] °C. At the -5 °C peak the airframe is fully iced in
    ~60 s; typical moderate conditions (-2..-10 °C) take ~70-120 s. Optionally pass the true airspeed
    `tas` (N,): faster flight sweeps up more droplets (rate ∝ TAS, relative to 18 m/s, clipped 0.3-2x).
    """
    rate = PEAK_ICING_RATE * icing_temperature_factor(air["temp_c"]) * air["in_cloud"]
    if tas is not None:
        rate = rate * np.clip(np.asarray(tas, dtype=np.float64) / ICING_REF_TAS, 0.3, 2.0)
    return rate
