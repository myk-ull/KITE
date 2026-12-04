"""Section 5.2 gate checks. Flags report the tables as computed."""

import math

import numpy as np

from aerodeck import schema
from aerodeck.grammar.design import FIELD_INDEX
from aerodeck.grammar.geometry import _lifting_surfaces

# Project choices, guard thresholds relative to flight-mechanics scale.
# Use a local 6-degree interval around zero for slope and near 3° for
# control direction. The nominal speed is Appendix A.2's central speed.
_ATTACHED = np.abs(schema.ALPHA_DEG) <= 4
_CONTROL_ALPHA = int(np.argmin(np.abs(schema.ALPHA_DEG - 3)))
_BETA_ZERO = int(np.flatnonzero(schema.BETA_DEG == 0)[0])
_DELTA_ZERO = int(np.flatnonzero(schema.DELTA_NORM == 0)[0])
_NOMINAL_V = len(schema.V_MS) // 2
_GATE_FLAGS = ("finite", "symmetry", "aileron_sign", "elevator_sign", "lift_slope", "smoothness")
# Bit order is part of the shard schema. Low Reynolds number is a validity
# domain warning (§10). It does not by itself fail the §5.2 sanity gate.
BIT_FIELDS = (*_GATE_FLAGS, "low_reynolds", "generator_error")
GATE_MASK = (1 << len(_GATE_FLAGS)) - 1 | (1 << BIT_FIELDS.index("generator_error"))
LOW_REYNOLDS = 50_000  # plan-aerodeck.md §10.


def flag_bits(flags):
    result = 0
    for i, key in enumerate(BIT_FIELDS):
        if (key in _GATE_FLAGS and not flags[key]) or (key not in _GATE_FLAGS and flags.get(key, False)):
            result |= 1 << i
    return result


def _isolated_spike(table, alpha_axis, alpha_rad=None):
    values = np.moveaxis(table, alpha_axis, -1)
    # Compare gradients in radians even on O3's unequal grid. A peak is
    # isolated when both flanking slopes are steep against the two outer
    # slopes. Require two neighbors on both sides so ordinary one-sided
    # boundary curvature is not labeled a resolved impulse.
    steps = np.diff(schema.ALPHA_RAD if alpha_rad is None else alpha_rad)
    slopes = np.diff(values, axis=-1) / steps
    d_before, d_after = slopes[..., 1:-2], slopes[..., 2:-1]
    outer = np.maximum(abs(slopes[..., :-3]), abs(slopes[..., 3:]))
    left_jump = np.abs(d_before * steps[1:-2])
    right_jump = np.abs(d_after * steps[2:-1])
    amplitude = np.ptp(values, axis=-1, keepdims=True)
    # Project choice, an isolated excursion must reverse direction and exceed
    # a quarter of the curve's entire range on both sides. The 1e-4 floor
    # ignores roundoff in structurally zero channels.
    cutoff = np.maximum(.25 * amplitude, 1e-4)
    # Project choice, a factor of four distinguishes an impulse from an
    # ordinary resolved peak with comparably steep neighboring gradients.
    return np.any(
        (d_before * d_after < 0) & (np.minimum(left_jump, right_jump) > cutoff)
        & (np.minimum(abs(d_before), abs(d_after)) > 4 * outer)
    )


def smoothness_on_alpha_subset(static, rates, controls, alpha_indices):
    """Check one deck on an increasing subset of the schema's alpha indices.

    A slice, integer index sequence, or boolean mask can select the subset.
    Both the gradients and the channel ranges use only the selected samples.
    """
    if isinstance(alpha_indices, tuple):
        alpha_indices = list(alpha_indices)
    alpha = schema.ALPHA_RAD[alpha_indices]
    if alpha.ndim != 1 or np.any(np.diff(alpha) <= 0):
        raise ValueError("alpha indices must select samples in increasing order")
    for table, axis in ((static[:, alpha_indices], 1), (rates[:, alpha_indices], 1),
                        (controls[:, :, :, alpha_indices], 3)):
        if not np.isfinite(table).all():
            return False
        # The existing detector requires two neighbors on each side.
        if len(alpha) >= 5 and _isolated_spike(table, axis, alpha):
            return False
    return True


def check(row, airplane, static, rates, controls, mask, refs):
    finite = all(np.isfinite(data).all() for data in (static, rates, controls, refs))
    if not finite:
        return dict.fromkeys(_GATE_FLAGS, False) | {"low_reynolds": False}
    longitudinal = static[:, :, _BETA_ZERO, _NOMINAL_V]
    yc = [schema.COEFFS.index(c) for c in ("CY", "Cl", "Cn")]
    # Project choice, 1e-6 covers fit and float32 cancellation residuals.
    symmetry = np.max(np.abs(static[yc, :, _BETA_ZERO])) <= 1e-6

    def deflection_slope(channel, moment):
        data = controls[channel, schema.COEFFS.index(moment), :, _CONTROL_ALPHA, _NOMINAL_V]
        return data[_DELTA_ZERO + 1] - data[_DELTA_ZERO - 1]

    # AeroSandbox 4.2.10 WingXSec convention: the right aileron goes down,
    # so positive deflection should increase right-wing lift (negative Cl).
    aileron = not mask[1] or deflection_slope(1, "Cl") < 0
    main, second = _lifting_surfaces(row)
    elevator = True
    if mask[2]:
        # Geometry axes x is aft-positive. The forward canard pitches up.
        second_x = second[0][0] + second[2] / 4
        arm = second_x - airplane.xyz_ref[0]
        elevator = deflection_slope(2, "Cm") * arm < 0

    alpha = schema.ALPHA_RAD[_ATTACHED]
    centered_alpha = alpha - alpha.mean()
    slope = centered_alpha @ longitudinal[schema.COEFFS.index("CL"), _ATTACHED] / (centered_alpha @ centered_alpha)
    area, span, _, _ = refs
    main_ar = span ** 2 / area
    second_ratio = row[FIELD_INDEX["second_area_ratio"]]
    second_ar = row[FIELD_INDEX["second_ar"]]
    # DATCOM/Helmbold slope for each lifting surface, combined on main-wing
    # reference area. Project choice, 30% margin for section/nonlinear and
    # fuselage contributions, with no negative attached lift slope.
    def helmbold(ar):
        return 2 * math.pi * ar / (2 + math.hypot(2, ar))

    upper_slope = 1.30 * (helmbold(main_ar) + second_ratio * helmbold(second_ar))
    lift_ok = 0 < slope <= upper_slope
    spike_static = _isolated_spike(static, 1)
    spike_rates = _isolated_spike(rates, 1)
    spike_controls = _isolated_spike(controls, 3)
    # 1976 U.S. Standard Atmosphere at sea level, consistent with the
    # default AeroSandbox OperatingPoint used here.
    smallest_chord = min(section.chord for wing in airplane.wings for section in wing.xsecs)
    reynolds_low = 1.225 * schema.V_MS[0] * smallest_chord / 1.7894e-5 < LOW_REYNOLDS
    return dict(finite=True, symmetry=bool(symmetry), aileron_sign=bool(aileron), elevator_sign=bool(elevator),
                lift_slope=bool(lift_ok), smoothness=not (spike_static or spike_rates or spike_controls),
                low_reynolds=bool(reynolds_low))
