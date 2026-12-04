"""Batched DC equivalent motor and APC propeller torque match (§4.2).

The operating point is on the motoring branch of an ideal PWM ESC with a
Thevenin battery. Propeller torque is in N·m, positive shaft load. Multiply
by -rotation for the reaction moment in body x for the nominal layout.
"""

from functools import lru_cache
import math

import numpy as np
import torch

from aerodeck.grammar.design import FIELD_INDEX
from aerodeck.schema import V_MS

# 1976 U.S. Standard Atmosphere, sea level. Runtime can supply its own density.
SEA_LEVEL_RHO = 1.225
# Project choice, a static point plus the deck airspeeds. Eleven evenly spaced
# duty requests resolve slopes for trim without a separate high-speed cap.
POWERTRAIN_V = np.r_[0., V_MS]
THROTTLE = np.linspace(0., 1., 11)
# Native APC RPM stations in the supplied 2026-02 files, verified when packed.
RPM_STEP = 1000.
# Project choice, 20 steps resolve 0.1 RPM across the catalogue motor envelope.
BISECTION_STEPS = 20


@lru_cache(maxsize=4)
def _curve_arrays(cat, device, dtype):
    native = [cat.prop_curve(i) for i in range(len(cat.props))]
    max_rpm_count = max(map(len, native))
    max_j_count = max(len(curve) for curves in native for curve in curves.values())
    values = np.zeros((len(native), max_rpm_count, max_j_count, 3))
    j_counts = np.zeros(values.shape[:2], dtype=np.int64)
    counts = np.array([len(row) for row in native], dtype=np.int64)
    for p, curves in enumerate(native):
        for i, (rpm, curve) in enumerate(curves.items()):
            if rpm != RPM_STEP * (i + 1):
                raise ValueError(f"Unexpected RPM sampling at {cat.props[p]['id']}")
            values[p, i, :len(curve)] = curve
            j_counts[p, i] = len(curve)
    return (
        torch.as_tensor(values, device=device, dtype=dtype),
        torch.as_tensor(counts, device=device),
        torch.as_tensor(j_counts, device=device),
    )


def _prop_coefficients(arrays, prop, rpm, j):
    coeffs, counts, j_counts = arrays
    # APC ends each forward motoring sweep at its final tabulated advance
    # ratio. Hold the terminal dimensionless coefficients outside the
    # sampled J/RPM domain and return an explicit coverage flag.
    station = rpm / RPM_STEP - 1
    count = counts[prop]
    bounded = torch.minimum(station.clamp_min(0), count - 1)
    low = torch.minimum(bounded.long(), count - 2)
    high = low + 1
    stations = torch.stack((low, high), dim=-1)
    prop_pair = prop[..., None]
    last = j_counts[prop_pair, stations] - 1
    j_end = coeffs[prop_pair, stations, last, 0]
    j_query = torch.minimum(j[..., None], j_end)
    # The APC J knots are evenly spaced up to printed rounding. Correct the
    # estimated bracket by comparing to the two actual bounding knots.
    index = torch.minimum((j_query / j_end * last).long(), last - 1)
    a = coeffs[prop_pair, stations, index, 0]
    b = coeffs[prop_pair, stations, index + 1, 0]
    index = torch.where((j_query < a) & (index > 0), index - 1, index)
    index = torch.where((j_query > b) & (index + 1 < last), index + 1, index)
    a = coeffs[prop_pair, stations, index]
    b = coeffs[prop_pair, stations, index + 1]
    advance_weight = (j_query - a[..., 0]) / (b[..., 0] - a[..., 0])
    at_rpm = torch.lerp(a[..., 1:], b[..., 1:], advance_weight[..., None])
    rpm_weight = bounded - low
    result = torch.lerp(at_rpm[..., 0, :], at_rpm[..., 1, :], rpm_weight[..., None])
    valid_j = ((j[..., None] <= j_end) | (torch.stack((1 - rpm_weight, rpm_weight), dim=-1) == 0)).all(-1)
    valid = valid_j & (station >= 0) & (station <= count - 1)
    return result[..., 0], result[..., 1], valid


def tables(raw, cat, *, V=None, throttle=None, rho=SEA_LEVEL_RHO):
    """Return device-local maps for thrust, shaft torque, pack current and power."""
    if raw.ndim != 2:
        raise ValueError("raw must be a batch of design vectors")
    v_grid = torch.as_tensor(POWERTRAIN_V if V is None else V, device=raw.device, dtype=raw.dtype)
    duties = torch.as_tensor(THROTTLE if throttle is None else throttle, device=raw.device, dtype=raw.dtype)
    V = v_grid[None, :, None]
    requested_duty = duties[None, None, :]
    prop_index = raw[:, FIELD_INDEX["prop"]].long()[:, None, None]
    # Using the batched leading dimension keeps all curve selection inside
    # the torch kernel. Catalogue metadata does not depend on the airframe.
    n_series = raw[:, FIELD_INDEX["battery_series"]]
    n_parallel = raw[:, FIELD_INDEX["battery_parallel"]]
    kv = cat.select(raw, "motor", "motors", "kv_rpm_v")
    i0 = cat.select(raw, "motor", "motors", "idle_a")[:, None, None]
    rm = cat.select(raw, "motor", "motors", "resistance_ohm")
    # Project choice, use an ideal switch when a datasheet omits path resistance.
    r_esc = cat.select(raw, "esc", "escs", "resistance_ohm", missing=0.)
    motor_limit = cat.select(raw, "motor", "motors", "current_a")
    esc_limit = cat.select(raw, "esc", "escs", "current_a")
    cell_limit = cat.select(raw, "cell", "cells", "current_a") * n_parallel
    cell_nominal_v = cat.select(raw, "cell", "cells", "nominal_v")
    nominal_v = n_series * cell_nominal_v
    max_pack_v = n_series * cat.select(raw, "cell", "cells", "charge_v")
    minimum_v = torch.maximum(n_series * cat.select(raw, "cell", "cells", "cutoff_v"),
                              cat.select(raw, "esc", "escs", "min_v"))
    max_esc_v = cat.select(raw, "esc", "escs", "max_v")
    # Motor LiPo ratings translate at the manufacturer standard 4.2 V per
    # cell. A current limit may apply only for a stated peak duration.
    motor_voltage_limit = 4.2 * cat.select(raw, "motor", "motors", "max_lipo_s")
    motor_min_series = cat.select(raw, "motor", "motors", "min_lipo_s", missing=0.)
    compatible = (max_pack_v <= max_esc_v) & (max_pack_v <= motor_voltage_limit) & (n_series >= motor_min_series)
    compatible &= nominal_v >= minimum_v
    dc_r = cat.select(raw, "cell", "cells", "resistance_ohm")
    ac_r = cat.select(raw, "cell", "cells", "ac_resistance_ohm")
    # Project choice, when a cell publishes only AC IR, expose a separate
    # approximation flag and use the published value as an impedance proxy.
    pack_r = torch.where(torch.isfinite(dc_r), dc_r, ac_r) * n_series / n_parallel
    pack_r = pack_r[:, None, None]
    voltage = nominal_v[:, None, None]
    resistance = (rm + r_esc)[:, None, None]
    kt = (60 / (2 * math.pi * kv))[:, None, None]  # SI back-EMF/torque reciprocity.
    kv = kv[:, None, None]
    diameter = cat.select(raw, "prop", "props", "diameter_m")[:, None, None]
    rpm_limit = cat.select(raw, "prop", "props", "rpm_max", missing=float("inf"))
    density = torch.as_tensor(rho, device=raw.device, dtype=raw.dtype)
    if density.ndim == 1:
        density = density[:, None, None]
    prop_arrays = _curve_arrays(cat, raw.device, raw.dtype)
    # Zero-load, zero-loss speed is a physical upper bracket for motoring.
    full_shape = (len(raw), len(v_grid), len(duties))
    upper = torch.minimum(kv * voltage * requested_duty, rpm_limit[:, None, None]).expand(full_shape)
    lower = torch.zeros_like(upper)

    def point(rpm):
        rev = rpm / 60
        j = V / (torch.where(rev > 0, rev, 1.) * diameter)
        ct, cp, covered = _prop_coefficients(prop_arrays, prop_index, rpm, j)
        t = density * rev.square() * diameter ** 4 * ct
        tq = density * rev.square() * diameter ** 5 * cp / (2 * math.pi)
        # This is the motoring model. Windmilling/regen torque is flagged.
        phase_current = i0 + tq.clamp_min(0) / kt
        motor_v = rpm / kv + resistance * phase_current
        # Solve d*(Voc - Rpack*d*Im) = Vm for d on the low-current branch.
        disc = voltage.square() - 4 * pack_r * phase_current * motor_v
        duty = 2 * motor_v / (voltage + disc.clamp_min(0).sqrt())
        pack_current = duty * phase_current
        terminal_v = voltage - pack_r * pack_current
        feasible = (
            (disc >= 0) & (duty <= requested_duty) &
            (phase_current <= motor_limit[:, None, None]) &
            (pack_current <= torch.minimum(esc_limit, cell_limit)[:, None, None]) &
            (terminal_v >= minimum_v[:, None, None])
        )
        return feasible, t, tq, pack_current, terminal_v, covered, duty, phase_current

    for _ in range(BISECTION_STEPS):
        center = (lower + upper) / 2
        feasible, *_ = point(center)
        lower, upper = torch.where(feasible, center, lower), torch.where(feasible, upper, center)
    rpm = lower
    _, thrust, torque, current, terminal_v, covered, duty, phase_current = point(rpm)
    motoring = (rpm > 0) & compatible[:, None, None] & (torque >= 0)
    zero_when_off = lambda values: torch.where(motoring, values, 0.)
    limits = dict(
        motor_current_a=motor_limit, esc_current_a=esc_limit, battery_current_a=cell_limit,
        prop_rpm=rpm_limit, nominal_v=nominal_v, compatible=compatible,
        capacity_ah=cat.select(raw, "cell", "cells", "capacity_ah") * n_parallel,
        cell_ac_impedance_proxy=~torch.isfinite(dc_r),
        motor_peak_rating_only=raw[:, FIELD_INDEX["motor"]].long().new_tensor([
            row["current_basis"] != "continuous" for row in cat.motors
        ])[raw[:, FIELD_INDEX["motor"]].long()].bool(),
    )
    return dict(V=v_grid, throttle=duties, thrust=zero_when_off(thrust), torque=zero_when_off(torque),
                current=zero_when_off(current), power=zero_when_off(terminal_v * current),
                rpm=zero_when_off(rpm), duty=zero_when_off(duty), phase_current=zero_when_off(phase_current),
                terminal_v=torch.where(motoring, terminal_v, voltage), prop_data_covered=covered | (rpm == 0),
                windmilling=(torque < 0), limits=limits,
                rotation=cat.select(raw, "prop", "props", "rotation"))
