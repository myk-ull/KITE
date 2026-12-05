"""Named environment presets for demos, tests and the UI.

Each scenario fixes some condition fields (and optionally aircraft fields such as `mass_kg` or
`pitot_heater`); every field it does not mention is still sampled at random per episode, so a batch
of flights in one scenario covers a realistic spread of situations around the preset.

`CONDITION_RANGES` = the weather/atmosphere ranges from `config` plus the aircraft parameters the
user may adjust (mass, pitot heater, starting battery charge). `skysim.env.split_overrides` routes
each override key to the right sampler.
"""
from __future__ import annotations

from .config import CONDITION_RANGES as _COND_RANGES

AIRCRAFT_RANGES: dict[str, dict] = {
    "mass_kg": {"min": 2.6, "max": 3.6, "default": 3.0, "unit": "kg", "integer": False, "type": "float",
                "description": "Take-off mass incl. payload (heavier = higher stall speed, slower climb)"},
    "pitot_heater": {"min": 0, "max": 1, "default": 0.5, "unit": "bool", "integer": True, "type": "bool",
                     "description": "Electrically heated pitot tube (prevents the airspeed sensor icing over); "
                                    "random 50/50 when not set"},
    "soc_start": {"min": 0.2, "max": 1.0, "default": 0.8, "unit": "-", "integer": False, "type": "float",
                  "description": "Battery state of charge at take-off (low charge = voltage sag, less thrust)"},
}

CONDITION_RANGES: dict[str, dict] = {**_COND_RANGES, **AIRCRAFT_RANGES}

_CALM = {"wind_speed_mps": 1.0, "turbulence_scale": 0.3, "gust_rate_per_min": 0.0, "gust_max_mps": 0.0,
         "thermal_strength_mps": 0.0, "n_thermals": 0}

SCENARIOS: dict[str, dict] = {
    "calm_standard": {
        "description": "A textbook standard-atmosphere day at sea level (15 °C, 1013 hPa) with almost no wind, "
                       "the baseline every other scenario is compared against.",
        "overrides": {"field_elevation_m": 0.0, "surface_temp_c": 15.0, "qnh_pa": 101325.0,
                      "lapse_rate_k_per_m": 0.0065, "surface_rh": 0.5, **_CALM},
    },
    "hot_and_high": {
        "description": "A summer afternoon at a 2300 m mountain airstrip at 36 °C, where the thin air "
                       "(density altitude ~3.6 km) leaves the motor and wing with little performance margin.",
        "overrides": {"field_elevation_m": 2300.0, "surface_temp_c": 36.0, "qnh_pa": 101000.0,
                      "lapse_rate_k_per_m": 0.0095, "surface_rh": 0.15, "wind_speed_mps": 4.0,
                      "turbulence_scale": 1.0, "thermal_strength_mps": 2.0, "n_thermals": 2},
    },
    "cold_dense": {
        "description": "A clear, still winter high-pressure day at -18 °C: dense air gives lots of lift, "
                       "but the cold Li-ion battery delivers noticeably less power.",
        "overrides": {"field_elevation_m": 100.0, "surface_temp_c": -18.0, "qnh_pa": 103500.0,
                      "lapse_rate_k_per_m": 0.005, "surface_rh": 0.3, "wind_speed_mps": 3.0,
                      "turbulence_scale": 0.5, "gust_rate_per_min": 0.5, "gust_max_mps": 2.0,
                      "thermal_strength_mps": 0.0, "n_thermals": 0},
    },
    "strong_crosswind": {
        "description": "A blustery day with a steady 9 m/s wind at 10 m (about 13 m/s at flight height), "
                       "so the aircraft must crab hard and fight a headwind on some legs.",
        "overrides": {"wind_speed_mps": 9.0, "shear_exponent": 0.16, "veer_deg_per_100m": 4.0,
                      "turbulence_scale": 1.0, "gust_rate_per_min": 1.0, "gust_max_mps": 3.0,
                      "thermal_strength_mps": 0.5, "n_thermals": 0, "surface_rh": 0.5},
    },
    "gusty_turbulent": {
        "description": "Flying in the lee of hills or buildings on a windy day: moderate wind with strong "
                       "turbulence and frequent sharp gusts that bump airspeed and altitude around.",
        "overrides": {"wind_speed_mps": 7.0, "shear_exponent": 0.25, "turbulence_scale": 2.2,
                      "gust_rate_per_min": 3.5, "gust_max_mps": 7.0, "thermal_strength_mps": 1.0,
                      "n_thermals": 1, "surface_rh": 0.5},
    },
    "thermals": {
        "description": "A hot, sunny, light-wind day where the heated ground sends up six strong thermals "
                       "with sinking air around them, the kind of day glider pilots love.",
        "overrides": {"surface_temp_c": 32.0, "surface_rh": 0.25, "lapse_rate_k_per_m": 0.0095,
                      "wind_speed_mps": 2.0, "turbulence_scale": 1.0, "gust_rate_per_min": 0.5,
                      "gust_max_mps": 2.0, "thermal_strength_mps": 3.5, "n_thermals": 6},
    },
    "icing_cloud": {
        "description": "A raw, overcast late-autumn day at -4 °C with a cloud base around 50 m: the aircraft "
                       "flies through supercooled cloud that ices the airframe, and with the pitot heater off "
                       "the airspeed sensor freezes over.",
        "overrides": {"field_elevation_m": 200.0, "surface_temp_c": -4.0, "surface_rh": 0.96,
                      "lapse_rate_k_per_m": 0.0065, "qnh_pa": 101000.0, "wind_speed_mps": 4.0,
                      "turbulence_scale": 0.6, "gust_rate_per_min": 0.5, "gust_max_mps": 2.0,
                      "thermal_strength_mps": 0.0, "n_thermals": 0, "pitot_heater": False},
    },
    "storm": {
        "description": "An approaching frontal storm: strong sheared wind, severe turbulence and gusts, "
                       "low pressure and a humid low cloud base: conditions where small drones are grounded.",
        "overrides": {"wind_speed_mps": 12.0, "shear_exponent": 0.22, "veer_deg_per_100m": 8.0,
                      "turbulence_scale": 2.5, "gust_rate_per_min": 4.0, "gust_max_mps": 8.0,
                      "surface_temp_c": 12.0, "surface_rh": 0.92, "qnh_pa": 98800.0,
                      "lapse_rate_k_per_m": 0.0065, "thermal_strength_mps": 2.0, "n_thermals": 2},
    },
    "random": {
        "description": "Every weather, atmosphere and airframe parameter drawn at random from its full range, "
                       "a stress test across everything the simulator can produce.",
        "overrides": {},
    },
}

__all__ = ["SCENARIOS", "CONDITION_RANGES", "AIRCRAFT_RANGES"]
