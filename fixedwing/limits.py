"""Fixed-wing model envelope and aircraft-relative ground contact geometry."""

import torch

from aerodeck import schema
from aerodeck.grammar.design import FIELD_INDEX
from aerodeck.grammar.geometry import FIN_TAPER

SPEED_MIN, SPEED_MAX = float(schema.V_MS[0]), float(schema.V_MS[-1])  # Aerodeck A.2.
ALPHA_MAX = float(schema.ALPHA_RAD[-1])  # Aerodeck A.2.
BETA_MAX = float(schema.BETA_RAD[-1])  # Aerodeck A.2.
LOAD_MIN, LOAD_MAX = -1.52, 3.8  # 14 CFR 23.337(a)(b), agreed S7.
MODEL_EXIT_NAMES = ("speed", "alpha", "beta")


def model_exit(speed, alpha, beta):
    return torch.stack((speed > SPEED_MAX, alpha.abs() > ALPHA_MAX, beta.abs() > BETA_MAX), dim=-1)


def contact_points(raw, cg):
    """Build body FRD offsets from the main-wing, fin and fuselage geometry."""

    def field(name):
        return raw[:, FIELD_INDEX[name]]

    zero = torch.zeros_like(cg[:, 0])
    length = field("fus_length")
    half_span = field("wing_span") / 2
    wing_x = field("wing_x") + half_span * field("wing_sweep").deg2rad().tan()
    wing_z = half_span * field("wing_dihedral").deg2rad().tan()
    count = field("fin_count")
    fin_area = field("fin_area") / count.clamp_min(1)  # One area divisor per present fin.
    fin_span = (fin_area * field("fin_ar")).sqrt()
    fin_root_chord = 2 * fin_area / torch.where(fin_span > 0, fin_span * (1 + FIN_TAPER), 1)
    at_tip = field("fin_mount").bool()
    twin = count == 2  # Aerodeck geometry._fin_surfaces twin-fin convention.
    root_x = torch.where(at_tip, wing_x + field("wing_root_chord") * field("wing_taper"), length)
    root_y = torch.where(at_tip, half_span, torch.where(twin, field("fus_diameter") / 4, zero))
    root_z = torch.where(at_tip, wing_z, zero)
    cant = field("fin_cant").deg2rad()
    fin_x = root_x - fin_root_chord + fin_span * field("fin_sweep").deg2rad().tan()
    fin_y = root_y + torch.where(twin, fin_span * cant.sin(), zero)
    fin_z = root_z + fin_span * cant.cos()

    # Geometry stations run aft/up. Rigid-body coordinates run forward/down.
    def body(x, y, z):
        return torch.stack((-x, y, -z), -1)

    nose = body(zero, zero, zero)
    fin_right = torch.where((count > 0)[:, None], body(fin_x, fin_y, fin_z), nose)
    fin_left = torch.where(twin[:, None], body(fin_x, -fin_y, fin_z), nose)
    return (
        torch.stack(
            (
                body(wing_x, half_span, wing_z),
                body(wing_x, -half_span, wing_z),
                nose,
                body(length, zero, zero),
                fin_right,
                fin_left,
            ),
            dim=1,
        )
        - cg[:, None, :]
    )
