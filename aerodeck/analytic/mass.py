"""Structural build-up, battery placement and body-axis inertia (§15 O2)."""

import math

import numpy as np
import torch

from aerodeck.schema import CHANNELS
from aerodeck.grammar.design import FIELD_INDEX, FOIL_SLICES, channel_mask
from aerodeck.grammar.geometry import FIN_TAPER, fuselage_profile, reference_values

# JSP ARPRO EPP grade 30 g/L:
# https://www.arpro.com/contentassets/6d4b0cc91dc74ce9aca7be96f4e3c39a/techdoc_genphysprop-epp-20to90gl_2018.pdf
FOAM_DENSITY = 30.
# O2 solid section approximation; absolute thickness is t/c * chord.
CORE_SECTION_FACTOR = .68
# West System 740-5 glass, https://eu.westsystem.com/price-list/
# Project choice, a 1:1 hand lay-up resin/glass mass ratio.
SKIN_AREAL_MASS = .135 * (1 + 1.)
# Project choice, two shell plies and one quarter-ply equivalent for
# internal bulkheads and longerons. Same sourced cloth as lifting surfaces.
FUSE_AREAL_MASS = 2 * SKIN_AREAL_MASS + .25 * SKIN_AREAL_MASS
# Zoltek PX35 pultruded 62% epoxy plate, manufacturer data republished at
# https://matweb.com/search/datasheet.aspx?MatGUID=c24d239f9072433ea5fd266d394d53dc
SPAR_DENSITY = 1600.
# Project choice, halve coupon compressive strength to represent installation
# and knockdowns. Aircraft structure is sized at the prescribed ultimate load.
SPAR_ALLOWABLE = .5 * 1450e6
# Project choice, leave 10% of section depth above and below cap centers.
SPAR_CAP_SEPARATION = .80
# O2, 14 CFR 23.337(a) and 23.303 before Amendment 23-64. Standard gravity:
# BIPM SI Brochure, conventional value of standard acceleration of gravity.
ULTIMATE_ACCELERATION = 3.8 * 1.5 * 9.80665
# CASA CASR Dictionary, small RPA upper bound, §15 O1.
CLASS_MTOW_KG = 25.
# Fin section from grammar/geometry.py. Regenerate offline with the aero extra:
# uv run python -c 'from aerodeck.grammar.airfoils import fitted_foil, thickness_profile; \
# print(float(thickness_profile(fitted_foil("naca0010")).max()))'
_FIN_THICKNESS_RATIO = 0.1000242911786781
# Project choice, quadrature resolves taper and moment distributions.
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(12)
_NODES, _WEIGHTS = (_NODES + 1) / 2, _WEIGHTS / 2


def _airfoil_thickness(raw, name):
    from aerodeck.grammar.airfoils import FOIL_WEIGHTS, FOIL_X, _THICKNESS_BASIS

    w = raw[..., FOIL_SLICES[name]]
    delta = w[..., FOIL_WEIGHTS:2 * FOIL_WEIGHTS] - w[..., :FOIL_WEIGHTS]
    z = delta @ raw.new_tensor(_THICKNESS_BASIS) + w[..., -1, None] * raw.new_tensor(FOIL_X)
    return z.amax(dim=-1)


def mass_properties(raw, x_np, cat):
    """Evaluate mass and full inertia about the CG for each raw design.

    x_np, cg and battery_x are forward-positive body stations measured from
    the nose. Empty mass excludes mission payload and includes the battery.
    The shape-and-contents model resolves an all-up structural mass implicitly.
    """
    if raw.ndim != 2:
        raise ValueError("raw must be a batch of design vectors")
    x_np = torch.as_tensor(x_np, device=raw.device, dtype=raw.dtype).reshape(-1)
    d = {field: raw[..., i] for field, i in FIELD_INDEX.items()}
    nodes, weights = raw.new_tensor(_NODES), raw.new_tensor(_WEIGHTS)
    area, span, mac, _ = reference_values(raw)
    second_area = area * d["second_area_ratio"]
    lift_area = area + second_area
    second_span = torch.sqrt(torch.where(second_area > 0, second_area, 1.) * d["second_ar"])
    second_span = torch.where(second_area > 0, second_span, 0.)
    second_root = 2 * second_area / (torch.where(second_span > 0, second_span, 1.) * (1 + d["second_taper"]))
    g = torch.deg2rad
    zero = torch.zeros_like(span)
    primary_rt = _airfoil_thickness(raw, "wing_root")
    primary_tt = _airfoil_thickness(raw, "wing_tip")
    second_t = _airfoil_thickness(raw, "second")
    fin_t = zero + _FIN_THICKNESS_RATIO
    masses, positions, variances, spar_coefficients, spar_positions = [], [], [], [], []

    def xyz(x, y, z):
        return torch.stack(torch.broadcast_tensors(x, y, z), dim=-1)

    def add(mass, location, variance=None):
        masses.append(mass)
        positions.append(location)
        variances.append(torch.zeros_like(location) if variance is None else variance)

    def span_values(value):
        return value[:, None]

    def lifting_surface(semispan, root_x, root_z, root_chord, taper, rt, tt, sweep, dihedral, ratio):
        dx_per_y, dz_per_y = torch.tan(g(sweep)), torch.tan(g(dihedral))
        dy = span_values(semispan) * weights
        y = span_values(semispan) * nodes
        chord = span_values(root_chord) * (1 - span_values(1 - taper) * nodes)
        thick = (span_values(rt) + span_values(tt - rt) * nodes) * chord
        physical_ds = dy / span_values(torch.cos(g(dihedral)))
        half_shell_mass = 2 * SKIN_AREAL_MASS * chord * physical_ds
        half_core_mass = FOAM_DENSITY * CORE_SECTION_FACTOR * thick * chord * physical_ds
        # Approximation for the local wetted area and mass distribution: flat
        # chord faces and a chord-uniform projected centroid and variance.
        leading_x = span_values(root_x) + y * span_values(dx_per_y)
        z = span_values(root_z) + y * span_values(dz_per_y)
        chord_variance = xyz(chord.square() / 12, zero[:, None], thick.square() / 12)

        # Integral of an elliptic span load from y to tip, normalized by
        # total lift. At y=0 this gives L * b / (3π) for each root.
        semicircle = torch.sqrt(1 - nodes.square())
        moment_per_kg = (
            ULTIMATE_ACCELERATION * span_values(ratio * semispan) / math.pi
            * (2 / 3 * semicircle ** 3 - nodes * (torch.acos(nodes) - nodes * semicircle))
        )
        cap_arm = SPAR_CAP_SEPARATION * torch.where(thick > 0, thick, 1.)
        each_cap_per_kg = SPAR_DENSITY * moment_per_kg * physical_ds / (SPAR_ALLOWABLE * cap_arm)
        # Project choice, the spar follows the 30% chord line. Place its
        # tension and compression caps on opposite faces for inertia.
        spar_x = -(leading_x + .30 * chord)
        for side in (-1, 1):
            add(half_shell_mass + half_core_mass, xyz(-(leading_x + chord / 2), side * y, -z), chord_variance)
            for cap_side in (-1, 1):
                spar_coefficients.append(each_cap_per_kg)
                spar_positions.append(xyz(spar_x, side * y, -(z + cap_side * cap_arm / 2)))

    lifting_surface(span / 2, d["wing_x"], zero, d["wing_root_chord"], d["wing_taper"], primary_rt, primary_tt,
                    d["wing_sweep"], d["wing_dihedral"], area / lift_area)
    lifting_surface(second_span / 2, d["second_x"], zero, second_root, d["second_taper"], second_t, second_t,
                    d["second_sweep"], d["second_dihedral"], second_area / lift_area)

    length, diameter = d["fus_length"], d["fus_diameter"]
    profile = fuselage_profile(length, diameter, d["fus_nose_fineness"], d["fus_tail_fineness"])
    xs = torch.stack([x for x, _ in profile], dim=-1)
    rs = torch.stack([radius for _, radius in profile], dim=-1)
    dx, dr = (values.diff(dim=-1)[..., None] for values in (xs, rs))
    x = xs[:, :-1, None] + dx * nodes
    radii = rs[:, :-1, None] + dr * nodes
    dm = 2 * math.pi * radii * torch.sqrt(dx.square() + dr.square()) * weights * FUSE_AREAL_MASS
    shell_var = radii.square() / 2
    add(dm.flatten(1), xyz(-x, zero[:, None, None], zero[:, None, None]).flatten(1, 2),
        xyz(torch.zeros_like(shell_var), shell_var, shell_var).flatten(1, 2))

    fin_count = d["fin_count"]
    fin_area = d["fin_area"] / torch.where(fin_count > 0, fin_count, 1.)
    fin_span = torch.sqrt(fin_area * d["fin_ar"])
    fin_root = 2 * fin_area / (fin_span * (1 + FIN_TAPER))
    wing_tip = d["wing_x"] + span / 2 * torch.tan(g(d["wing_sweep"]))
    wing_tip_chord = d["wing_root_chord"] * d["wing_taper"]
    wing_tip_z = span / 2 * torch.tan(g(d["wing_dihedral"]))
    wingtip_mount = d["fin_mount"] > 0
    fin_x = torch.where(wingtip_mount, wing_tip + wing_tip_chord - fin_root, length - fin_root)
    fin_y = torch.where(wingtip_mount, span / 2, diameter / 4)
    fin_z = torch.where(wingtip_mount, wing_tip_z, 0.)
    fin_along = span_values(fin_span) * nodes
    fin_chord = span_values(fin_root) * (1 - (1 - FIN_TAPER) * nodes)
    fin_thick = fin_chord * span_values(fin_t)
    fin_dm = (
        2 * SKIN_AREAL_MASS * fin_chord + FOAM_DENSITY * CORE_SECTION_FACTOR * fin_thick * fin_chord
    ) * span_values(fin_span) * weights
    for fin_index, side in ((0, 1), (1, -1)):
        y_sign = torch.where(fin_count == 1, 0., float(side))
        x_geo = span_values(fin_x) + fin_along * span_values(torch.tan(g(d["fin_sweep"]))) + fin_chord / 2
        y_geo = span_values(y_sign) * (span_values(fin_y) + fin_along * span_values(torch.sin(g(d["fin_cant"]))))
        z_geo = span_values(fin_z) + fin_along * span_values(torch.cos(g(d["fin_cant"])))
        add(fin_dm * span_values(fin_count > fin_index), xyz(-x_geo, y_geo, -z_geo),
            xyz(fin_chord.square() / 12, fin_thick.square() / 12, zero[:, None]))

    def point(m, x_body, y_body=zero, z_body=zero):
        add(m[:, None], xyz(x_body, y_body, z_body)[:, None, :])

    motor_mass = cat.select(raw, "motor", "motors", "mass_kg")
    prop_mass = cat.select(raw, "prop", "props", "mass_kg")
    esc_mass = cat.select(raw, "esc", "escs", "mass_kg")
    avionics_mass = cat.select(raw, "avionics", "avionics", "mass_kg")
    servo_mass = cat.select(raw, "servo", "servos", "mass_kg")
    cell_mass = cat.select(raw, "cell", "cells", "mass_kg")
    battery_mass = cell_mass * d["battery_series"] * d["battery_parallel"]
    pusher = d["pusher"] > 0
    thrust_station = torch.where(pusher, -length, 0.)
    point(motor_mass + prop_mass, thrust_station, z_body=d["thrust_offset"])
    # Project choice, ESC sits inward from the motor. The avionics are
    # near the wing spar and the two supply wires follow the fuselage.
    point(esc_mass, torch.where(pusher, -.9 * length, -.1 * length))
    point(avionics_mass, -(d["wing_x"] + .30 * d["wing_root_chord"]))
    wire_mass = (2 * length + span + second_span) * cat.wiring[0]["mass_kg_per_m"]
    point(wire_mass, -length / 2)
    point(d["payload_mass"], -d["payload_x"])

    mask = channel_mask(raw)
    # Mixed surfaces reuse the same two servos. Project choice, the spatial
    # locations match the midpoint of the active control intervals.
    for primary, secondary, root_x, semispan, sweep, dihedral, rc in (
        (0, 1, d["wing_x"], span / 2, d["wing_sweep"], d["wing_dihedral"], d["wing_root_chord"]),
        (2, 3, d["second_x"], second_span / 2, d["second_sweep"], d["second_dihedral"], second_root),
        (5, 5, d["wing_x"], span / 2, d["wing_sweep"], d["wing_dihedral"], d["wing_root_chord"]),
    ):
        def midpoint(index):
            channel = CHANNELS[index]
            return (d[f"{channel}_start"] + d[f"{channel}_end"]) / 2

        center = torch.where(mask[:, primary], midpoint(primary), midpoint(secondary))
        y = semispan * center
        m = servo_mass * (mask[:, primary] | mask[:, secondary])
        for side in (-1, 1):
            point(m, -(root_x + y * torch.tan(g(sweep)) + rc / 2), side * y, -y * torch.tan(g(dihedral)))
    for i, side in ((0, 1), (1, -1)):
        present = (fin_count > i) & mask[:, 4]
        fin_servo_y = torch.where(fin_count == 1, 0., side * fin_y)
        point(servo_mass * present, -(fin_x + fin_root / 2), fin_servo_y, -fin_z)

    spar_scale = torch.cat(spar_coefficients, dim=-1)
    base_mass = torch.cat(masses, dim=-1).sum(dim=-1) + battery_mass
    fraction = spar_scale.sum(dim=-1)
    structural_ok = fraction < 1
    takeoff_mass = torch.where(structural_ok, base_mass / torch.where(structural_ok, 1 - fraction, 1.), torch.nan)
    for coeff, position in zip(spar_coefficients, spar_positions):
        add(coeff * takeoff_mass[:, None], position)

    nonbattery_mass = torch.cat(masses, dim=-1)
    nonbattery_position = torch.cat(positions, dim=-2)
    target_cg = x_np + d["static_margin"] * mac
    required_body_x = (
        target_cg * takeoff_mass - (nonbattery_mass * nonbattery_position[..., 0]).sum(dim=-1)
    ) / battery_mass
    # Pack cells stack axially along their smaller cross-section dimension,
    # with parallel strings across the bay. The fuselage barrel is the bay.
    pack_length = cat.select(raw, "cell", "cells", "thickness_m") * d["battery_series"]
    pack_width = cat.select(raw, "cell", "cells", "width_m") * d["battery_parallel"]
    pack_height = cat.select(raw, "cell", "cells", "length_m")
    bay_front, bay_aft = xs[:, len(profile) // 2 - 1], xs[:, len(profile) // 2]
    front = bay_front + pack_length / 2
    aft = bay_aft - pack_length / 2
    fits = (front <= aft) & (torch.hypot(pack_width, pack_height) <= diameter)
    mid = -(bay_front + bay_aft) / 2
    requested = torch.where(torch.isfinite(required_body_x), required_body_x, mid)
    battery_x = torch.where(fits, torch.maximum(-aft, torch.minimum(-front, requested)), mid)
    balance_ok = fits & torch.isfinite(required_body_x) & (required_body_x >= -aft) & (required_body_x <= -front)
    point(battery_mass, battery_x)

    component_mass = torch.cat(masses, dim=-1)
    component_position = torch.cat(positions, dim=-2)
    component_var = torch.cat(variances, dim=-2)
    cg = (component_mass[..., None] * component_position).sum(dim=-2) / takeoff_mass[:, None]
    relative_position = component_position - cg[:, None, :]
    second_moment = torch.einsum("nk,nki,nkj->nij", component_mass, relative_position, relative_position)
    second_moment = second_moment + torch.diag_embed((component_mass[..., None] * component_var).sum(dim=-2))
    inertia = second_moment.diagonal(dim1=-2, dim2=-1).sum(dim=-1)[:, None, None] * torch.eye(
        3, device=raw.device, dtype=raw.dtype,
    ) - second_moment
    return dict(mass=takeoff_mass, empty_mass=takeoff_mass - d["payload_mass"], cg=cg, inertia=inertia,
                battery_x=battery_x, balance_ok=balance_ok, battery_fits=fits,
                structural_ok=structural_ok, part_data_ok=torch.isfinite(base_mass),
                within_mtow=takeoff_mass <= CLASS_MTOW_KG,
                spar_mass=fraction * takeoff_mass)
