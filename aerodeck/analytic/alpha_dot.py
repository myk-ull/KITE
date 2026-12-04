"""Quasi-steady tail downwash-lag derivatives, plan-aerodeck.md §15 O4."""

import math

import torch

from aerodeck.grammar.design import FIELD_INDEX
from aerodeck.grammar.geometry import mean_chord

# Etkin & Reid, Dynamics of Flight, 3rd ed., §5.2–5.3, and O4.
TAIL_DYNAMIC_PRESSURE_RATIO = .9


def helmbold(aspect_ratio):
    """Subsonic unswept finite-wing lift-curve slope, US Air Force DATCOM."""
    return 2 * math.pi * aspect_ratio / (2 + (4 + aspect_ratio.square()).sqrt())


def _quarter_mac(x, span, sweep, root_chord, taper):
    mac = mean_chord(root_chord, taper)
    # Spanwise centroid of the trapezoidal planform.
    y_mac = span * (1 + 2 * taper) / (6 * (1 + taper))
    return x + y_mac * torch.tan(torch.deg2rad(sweep)) + mac / 4


def alpha_dot(raw, refs):
    """Return CLad and Cmad for the nondimensional rate alpha_dot * c / 2V."""
    d = {name: raw[..., FIELD_INDEX[name]] for name in (
        "wing_span", "wing_x", "wing_root_chord", "wing_taper", "wing_sweep", "wing_dihedral",
        "second_x", "second_area_ratio", "second_ar", "second_taper", "second_sweep", "second_dihedral",
    )}
    if isinstance(refs, dict):
        area, chord = refs["S"], refs["c"]
    else:
        area, chord = refs[..., 0], refs[..., 2]
    second_area = d["second_area_ratio"] * area
    present = second_area > 0
    span_second = torch.sqrt(torch.where(present, second_area, 1.) * d["second_ar"])
    root_second = 2 * second_area / (span_second * (1 + d["second_taper"]))
    x_main = _quarter_mac(d["wing_x"], d["wing_span"], d["wing_sweep"], d["wing_root_chord"], d["wing_taper"])
    x_second = _quarter_mac(d["second_x"], span_second, d["second_sweep"], root_second, d["second_taper"])
    arm = (x_main - x_second).abs()
    second_aft = x_second > x_main
    main_ar = d["wing_span"].square() / area
    front_ar = torch.where(second_aft, main_ar, d["second_ar"])
    aft_ar = torch.where(second_aft, d["second_ar"], main_ar)
    # Project choice, project the aft surface onto the horizontal plane for
    # the downwash contribution of a V-tail. A small-angle projection also
    # projects its local effective incidence into that plane.
    aft_dihedral = torch.where(second_aft, d["second_dihedral"], d["wing_dihedral"])
    aft_area = torch.where(second_aft, second_area, area) * torch.cos(torch.deg2rad(aft_dihedral)).square()
    tail_volume = aft_area * arm / (area * chord)
    downwash_gradient = 2 * helmbold(front_ar) / (math.pi * front_ar)
    cl = 2 * TAIL_DYNAMIC_PRESSURE_RATIO * tail_volume * helmbold(aft_ar) * downwash_gradient
    cl = torch.where(present, cl, 0.)
    return {"CLad": cl, "Cmad": -cl * arm / chord}
