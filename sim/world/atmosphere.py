"""ISO 2533 ISA troposphere density as a function of altitude above mean sea level."""

from math import pow

import torch

# ISO 2533 / standard dry air at sea level (plan-sim §6.6).
_RHO0 = 1.225  # kg/m³
_T0 = 288.15  # K
_LAPSE = 0.0065  # K/m
_G0 = 9.80665  # m/s²
_R = 287.05287  # J/(kg·K)
_DENSITY_EXPONENT = _G0 / (_R * _LAPSE) - 1.0


def rho(altitude_msl_m: torch.Tensor) -> torch.Tensor:
    """Return density in kg/m³ on the input device using the ISA troposphere equation."""
    temperature_ratio = 1.0 - altitude_msl_m * (_LAPSE / _T0)
    return _RHO0 * temperature_ratio.pow(_DENSITY_EXPONENT)


def isa_rho(altitude_msl_m: float) -> float:
    """Scalar form of :func:`rho` for setup and deck construction."""
    temperature_ratio = 1.0 - altitude_msl_m * (_LAPSE / _T0)
    return _RHO0 * pow(temperature_ratio, _DENSITY_EXPONENT)
