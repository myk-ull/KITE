"""Planform, hinge and fuselage geometry shared by the tools."""

import numpy as np

from aerodeck.schema import CHANNELS

from .airfoils import _THICKNESS_BASIS, FOIL_X, fitted_foil, make_foil, thickness_profile
from .design import FIELD_INDEX, FOIL_SLICES, FOIL_WEIGHTS, N_RAW, channel_mask

# Project choice, fixed moderate fin taper to keep the vertical grammar compact.
FIN_TAPER = .65
# Project choice, a cosine-like nose and tail defined by piecewise-linear
# sections. Fractions are in each shaped region, not in fuselage length.
FUS_SHAPE = ((0, 0), (.25, .66), (.6, .92), (1, 1))
CHANNEL_PARENT = ("main", "main", "second", "second", "fin", "main")
ANTISYMMETRIC = (False, True, False, True, False, False)
# Use the existing airfoil validity stations and include both chord endpoints.
_OUTLINE_X = np.r_[0., FOIL_X, 1.]
_OUTLINE_BASIS = np.pad(_THICKNESS_BASIS, ((0, 0), (1, 1)))
_LE_CAMBER = _OUTLINE_X * (1 - _OUTLINE_X) ** (FOIL_WEIGHTS + 0.5)


def mean_chord(root, taper):
    """Mean aerodynamic chord of a trapezoidal planform."""
    return 2 * root * (1 + taper + taper ** 2) / (3 * (1 + taper))


def reference_values(raw):
    """Return S, b, c and forward-positive x_ref for NumPy or torch."""
    station = raw[..., FIELD_INDEX["wing_x"]]
    span = raw[..., FIELD_INDEX["wing_span"]]
    root = raw[..., FIELD_INDEX["wing_root_chord"]]
    taper = raw[..., FIELD_INDEX["wing_taper"]]
    area = span * root * (1 + taper) / 2
    return area, span, mean_chord(root, taper), -(station + root / 4)


def _lifting_surfaces(row):
    """Return geometry-axis root/tip, chords and twist for each trapezoid."""
    d = dict(zip(FIELD_INDEX, row))
    area, span, _, _ = reference_values(row)
    main = _lifting_surface(d, "wing", span, d["wing_root_chord"])
    secondary_area = d["second_area_ratio"] * area
    second_span = np.sqrt(secondary_area * d["second_ar"])
    if secondary_area > 0:
        second_chord = 2 * secondary_area / (second_span * (1 + d["second_taper"]))
        return main, _lifting_surface(d, "second", second_span, second_chord)
    return main, None


def _lifting_surface(d, prefix, span, chord):
    root_xyz = np.array([d[f"{prefix}_x"], 0., 0.])
    half = span / 2
    dx = half * np.tan(np.deg2rad(d[f"{prefix}_sweep"]))
    dz = half * np.tan(np.deg2rad(d[f"{prefix}_dihedral"]))
    tip_xyz = root_xyz + [dx, half, dz]
    twist = d[f"{prefix}_incidence"]
    return (root_xyz, tip_xyz, chord, chord * d[f"{prefix}_taper"],
            twist, twist + d.get(f"{prefix}_twist", 0))


def _fin_surfaces(d, main):
    count = int(d["fin_count"])
    if count == 0:
        return []
    area = d["fin_area"] / count
    length = np.sqrt(area * d["fin_ar"])
    root_chord = 2 * area / (length * (1 + FIN_TAPER))
    tip_chord = FIN_TAPER * root_chord
    sides = (1, -1) if count == 2 else (0,)
    fins = []
    for side in sides:
        if int(d["fin_mount"]):
            # Wingtip installation, trailing edges align at the joint.
            root = main[1].copy()
            root[0] += main[3] - root_chord
            root[1] *= side
        else:
            # Project choice, aft fin starts at the beginning of the tail cone.
            root = np.array([d["fus_length"] - root_chord, side * d["fus_diameter"] / 4, 0.])
        sweep, cant = np.deg2rad([d["fin_sweep"], d["fin_cant"]])
        tip = root + [length * np.tan(sweep), side * length * np.sin(cant), length * np.cos(cant)]
        fins.append((root, tip, root_chord, tip_chord, 0., 0.))
    return fins


def fuselage_profile(length, diameter, nose_fineness, tail_fineness):
    """Piecewise-linear profile in aft stations and radii, works in batches."""
    nose = diameter * nose_fineness
    tail = diameter * tail_fineness
    nose_stations = [(fraction * nose, factor * diameter / 2) for fraction, factor in FUS_SHAPE]
    tail_stations = [(length - fraction * tail, factor * diameter / 2) for fraction, factor in FUS_SHAPE[::-1]]
    return nose_stations + tail_stations


def _surface(name, geometry, symmetric, controls, foil_root, foil_tip):
    import aerosandbox as asb

    root, tip, chord_root, chord_tip, twist_root, twist_tip = geometry
    breaks = sorted({0., 1.} | {x for control in controls for x in control[:2]})
    sections = []
    for lo, hi in zip(breaks, breaks[1:] + [1.]):
        local_controls = [
            asb.ControlSurface(name=channel, symmetric=sym, deflection=deflection, hinge_point=hinge)
            for start, end, channel, sym, deflection, hinge in controls if start <= lo < end and hi <= end
        ]
        sections.append(asb.WingXSec(
            xyz_le=root + lo * (tip - root), chord=chord_root + lo * (chord_tip - chord_root),
            twist=twist_root + lo * (twist_tip - twist_root),
            airfoil=foil_root if foil_root is foil_tip else
            make_foil((1 - lo) * foil_root + lo * foil_tip), control_surfaces=local_controls,
        ))
    return asb.Wing(name=name, symmetric=symmetric, xsecs=sections)


def build_airplane(raw_row, deflections=None, *, deflections_deg=None):
    """Build an AeroSandbox airplane for six physical deflections in radians.

    The optional deflections_deg keyword accepts the units of AeroSandbox
    directly. Positive main antisymmetric deflection lowers the right surface.
    """
    import aerosandbox as asb

    row = np.asarray(raw_row, dtype=float)
    if row.shape != (N_RAW,):
        raise ValueError(f"expected a raw design with shape ({N_RAW},)")
    if deflections is not None and deflections_deg is not None:
        raise ValueError("supply deflections in either radians or degrees")
    if deflections_deg is None:
        deflections_deg = np.zeros(len(CHANNELS)) if deflections is None else np.rad2deg(deflections)
    deflections_deg = np.asarray(deflections_deg)
    if deflections_deg.shape != (len(CHANNELS),):
        raise ValueError("expected one deflection per channel")

    d = dict(zip(FIELD_INDEX, row))
    main, second = _lifting_surfaces(row)
    controls = {parent: [] for parent in CHANNEL_PARENT}
    for i, present in enumerate(channel_mask(row)):
        if present:
            channel = CHANNELS[i]
            controls[CHANNEL_PARENT[i]].append((
                d[f"{channel}_start"], d[f"{channel}_end"], channel, not ANTISYMMETRIC[i],
                deflections_deg[i], 1 - d[f"{channel}_chord"],
            ))
    wings = [_surface("main", main, True, controls["main"],
                      row[FOIL_SLICES["wing_root"]], row[FOIL_SLICES["wing_tip"]])]
    if second is not None:
        secondary_foil = make_foil(row[FOIL_SLICES["second"]])
        wings.append(_surface("second", second, True, controls["second"], secondary_foil, secondary_foil))
    fin_foil = make_foil(fitted_foil("naca0010"))
    for i, fin in enumerate(_fin_surfaces(d, main)):
        wings.append(_surface(f"fin_{i}", fin, False, controls["fin"], fin_foil, fin_foil))
    fuselage = asb.Fuselage(name="fuselage", xsecs=[
        asb.FuselageXSec(xyz_c=[x, 0, 0], radius=radius)
        for x, radius in fuselage_profile(d["fus_length"], d["fus_diameter"],
                                         d["fus_nose_fineness"], d["fus_tail_fineness"])
    ])
    area, span, chord, x_ref = reference_values(row)
    return asb.Airplane(name="design", xyz_ref=[-x_ref, 0, 0], wings=wings, fuselages=[fuselage],
                        s_ref=area, b_ref=span, c_ref=chord)


def _secondary_enclosed(row, d, second):
    if second is None:
        return False
    root, tip, cr, ct, incidence, _ = second
    radial_tip = np.hypot(tip[1], tip[2])
    if radial_tip >= d["fus_diameter"] / 2:
        return False

    # Kulfan section ordinates and the AeroSandbox WingXSec frame. The
    # secondary has no twist or foil variation along its span.
    weights = row[FOIL_SLICES["second"]]
    z = weights[:-2].reshape(2, FOIL_WEIGHTS) @ _OUTLINE_BASIS
    z += weights[-2] * _LE_CAMBER
    z += np.array([[-0.5], [0.5]]) * weights[-1] * _OUTLINE_X
    sin_i, cos_i = np.sin(np.deg2rad(incidence)), np.cos(np.deg2rad(incidence))
    normal = np.array([0., -tip[2], tip[1]]) / radial_tip
    chord_x = cos_i * _OUTLINE_X + sin_i * z
    chord_normal = -sin_i * _OUTLINE_X + cos_i * z
    outline = chord_x[..., None] * [1., 0., 0.] + chord_normal[..., None] * normal
    x, y, z = np.concatenate((root + cr * outline, tip + ct * outline)).T
    stations, radii = np.array(fuselage_profile(d["fus_length"], d["fus_diameter"],
                                              d["fus_nose_fineness"], d["fus_tail_fineness"])).T
    # FUS_SHAPE gives a concave radius profile. The resulting body is convex,
    # so the sampled root and tip outlines also cover the interpolated panels.
    return bool(np.all(np.hypot(y, z) < np.interp(x, stations, radii, left=0., right=0.)))


def _lifting_overlap(row, main, second):
    if second is None:
        return False
    # On each side, the nominal trapezoid section positions and chords vary
    # linearly in y. Reject any shared planform area, including where dihedral
    # separates the two surfaces. For edge contact, retain the physical
    # intersection check using the thickness and incidence/twist envelope.
    slopes = []
    bounds = []
    for planform, root_foil, tip_foil in (
        (main, "wing_root", "wing_tip"), (second, "second", "second"),
    ):
        root, tip, cr, ct, ir, it = planform
        xr, yr, zr = root
        xt, yt, zt = tip
        tr = np.max(thickness_profile(row[FOIL_SLICES[root_foil]]))
        tt = np.max(thickness_profile(row[FOIL_SLICES[tip_foil]]))
        inc_r, inc_t = np.sin(np.deg2rad([ir, it]))
        b = np.array([xr, xr + cr, zr + cr * min(0, -inc_r) - cr * tr / 2,
                      zr + cr * max(0, -inc_r) + cr * tr / 2])
        end = np.array([xt, xt + ct, zt + ct * min(0, -inc_t) - ct * tt / 2,
                        zt + ct * max(0, -inc_t) + ct * tt / 2])
        bounds.append(b)
        slopes.append((end - b) / (yt - yr))
    lo, hi = 0., min(main[1][1], second[1][1])
    shared_area = True
    for a, b in ((0, 1), (2, 3)):
        for i, j in ((0, 1), (1, 0)):
            intercept = bounds[j][b] - bounds[i][a]
            slope = slopes[j][b] - slopes[i][a]
            if slope > 0:
                lo = max(lo, -intercept / slope)
            elif slope < 0:
                hi = min(hi, -intercept / slope)
            elif intercept < 0:
                return False
            elif a == 0 and intercept == 0:
                shared_area = False
        if lo > hi:
            return False
        if a == 0 and lo < hi and shared_area:
            return True
    return lo <= hi


def _fin_overlap(fin, planform, *, mounting_joint=False, root_joint=False):
    """Check the thin midsurfaces by intersecting their spanwise sections."""
    if planform is None or mounting_joint:
        return False
    fr, ft, fc, fct, _, _ = fin
    wr, wt, wc, wct, _, _ = planform
    fin_delta = ft - fr
    wing_delta = wt - wr
    # In the y-z plane, y changes on a canted fin. Convert the wing's
    # projected span to the fraction of the fin at the same y.
    span_z_slope = wing_delta[2] / wing_delta[1]
    sign = np.copysign(1., fr[1])
    denominator = fin_delta[2] - span_z_slope * sign * fin_delta[1]
    if denominator == 0:
        return False
    t = (wr[2] + span_z_slope * abs(fr[1]) - fr[2]) / denominator
    if not 0 <= t <= 1 or (root_joint and t == 0):
        return False
    y = abs(fr[1] + t * fin_delta[1])
    fraction = y / wing_delta[1]
    if not 0 <= fraction <= 1:
        return False
    x_fin = fr[0] + t * fin_delta[0]
    x_wing = wr[0] + fraction * wing_delta[0]
    return (x_fin < x_wing + wc + fraction * (wct - wc)
            and x_wing < x_fin + fc + t * (fct - fc))


def geometric_validity(raw):
    """Return one geometric validity bit and a reason string per input row."""
    rows = np.asarray(np.atleast_2d(raw), dtype=float)
    if rows.shape[-1] != N_RAW:
        raise ValueError(f"expected {N_RAW} fields")
    reasons = []
    for row in rows:
        d = dict(zip(FIELD_INDEX, row))
        reasons.append(_reason(row, d))
    return np.array([not reason for reason in reasons], dtype=bool), reasons


def _reason(row, d):
    if not np.isfinite(row).all():
        return "nonfinite_input"
    if min(d[name] for name in ("wing_span", "wing_root_chord", "wing_taper", "fus_diameter",
                                "fus_length", "fus_nose_fineness", "fus_tail_fineness")) <= 0:
        return "nonpositive_dimension"
    if d["second_area_ratio"] < 0 or (d["second_area_ratio"] > 0 and min(d["second_ar"], d["second_taper"]) <= 0):
        return "nonpositive_secondary"
    if d["fin_count"] not in (0, 1, 2) or d["fin_mount"] not in (0, 1):
        return "invalid_fin_mount"
    if d["fin_count"] and (min(d["fin_ar"], d["fin_area"]) <= 0 or (d["fin_mount"] and d["fin_count"] != 2)):
        return "invalid_fin_geometry"
    if d["fus_diameter"] * (d["fus_nose_fineness"] + d["fus_tail_fineness"]) >= d["fus_length"]:
        return "fuselage_tapers_overlap"
    for i, channel in enumerate(CHANNELS):
        chord = d[f"{channel}_chord"]
        start, end = d[f"{channel}_start"], d[f"{channel}_end"]
        limit = d[f"{channel}_max"]
        if not 0 <= chord < 1 or not 0 <= start <= end <= 1 or not 10 <= limit <= 30:
            return "invalid_control_geometry"
        if chord > 0 and start == end and channel_mask(row)[i]:
            return "zero_control_span"
    if d["main_inboard_sym_chord"] > 0:
        end = d["main_inboard_sym_end"]
        for channel in CHANNELS[:2]:
            if d[f"{channel}_chord"] > 0 and end > d[f"{channel}_start"]:
                return "overlapping_main_hinges"
    for foil, sl in FOIL_SLICES.items():
        if foil != "second" or d["second_area_ratio"] > 0:
            if row[sl][-1] < 0 or np.any(thickness_profile(row[sl]) <= 0):
                return "airfoil_surfaces_cross"
    main, second = _lifting_surfaces(row)
    for lifting in (main, second):
        if lifting is not None:
            root_x = lifting[0][0]
            if root_x >= d["fus_length"] or root_x + lifting[2] <= 0:
                return "lifting_surface_detached"
    if _secondary_enclosed(row, d, second):
        return "secondary_enclosed_by_fuselage"
    if _lifting_overlap(row, main, second):
        return "lifting_surfaces_intersect"
    for fin in _fin_surfaces(d, main):
        if _fin_overlap(fin, main, mounting_joint=bool(d["fin_mount"])) or _fin_overlap(
            fin, second, root_joint=not d["fin_mount"]
        ):
            return "fin_intersects_lifting_surface"
    return ""


def layout_family(raw):
    """Tag the dominant geometry so dataset coverage is easy to inspect."""
    result = []
    for row in np.atleast_2d(raw):
        d = dict(zip(FIELD_INDEX, row))
        # Project choice, threshold labels are descriptive rather than filters.
        if d["second_area_ratio"] == 0:
            family = "tailless"
        elif d["second_x"] < d["wing_x"]:
            family = "canard"
        elif abs(d["second_dihedral"]) >= 30:
            family = "v-tail"
        elif d["second_area_ratio"] >= .55:
            family = "tandem"
        elif d["fin_count"] == 2:
            family = "twin-fin"
        else:
            family = "conventional"
        result.append(family)
    return result


def with_deflections(airplane, channel, deflection_deg):
    """Copy the affected geometry only, sharing immutable panel airfoils."""
    from copy import copy

    plane = copy(airplane)
    plane.wings = []
    for source in airplane.wings:
        if not any(surf.name == channel for section in source.xsecs for surf in section.control_surfaces):
            plane.wings.append(source)
            continue
        wing = copy(source)
        wing.xsecs = []
        for source_section in source.xsecs:
            section = copy(source_section)
            section.control_surfaces = []
            for source_surf in source_section.control_surfaces:
                surf = source_surf
                if source_surf.name == channel:
                    surf = copy(source_surf)
                    surf.deflection = deflection_deg
                section.control_surfaces.append(surf)
            wing.xsecs.append(section)
        plane.wings.append(wing)
    return plane
