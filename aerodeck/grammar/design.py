"""Raw fields and the public geometry encoding.

Raw longitudinal stations are measured aft from the fuselage nose. Deck
positions (including x_ref, x_np and CG) use the forward-positive body axes.
Angles in raw vectors are degrees to make designs directly inspectable.
"""

from dataclasses import dataclass
from hashlib import blake2b
from pathlib import Path

import numpy as np

from aerodeck.schema import CHANNELS, RAW_FIELDS

ROOT = Path(__file__).resolve().parents[2]
UIUC = "https://m-selig.ae.illinois.edu/ads/coord_database.html"
APC = "https://www.apcprop.com/technical-information/performance-data/"
FOIL_WEIGHTS = 8  # NeuralFoil 0.3.3 input format.
FOIL_NAMES = ("wing_root", "wing_tip", "second")


@dataclass(frozen=True)
class Variable:
    name: str
    group: str
    kind: str
    bounds: tuple[float, float]
    unit: str
    source: str


def _fields():
    def group_fields(group, rows):
        for name, low, high, unit, reason in rows:
            yield Variable(name, group, "continuous", (low, high), unit, reason)

    deliberate = "Project choice, sampling envelope around the anchor geometries"
    ratio = "Project choice, tapered planforms including the anchor reconstructions"
    yield from group_fields("main", [
        ("wing_span", .4, 6, "m", "plan-aerodeck.md §15 O1"),
        ("wing_root_chord", .055, 1.2, "m", deliberate),
        ("wing_taper", .2, 1, "ratio", ratio),
        ("wing_sweep", -15, 50, "deg", deliberate),
        ("wing_dihedral", -12, 18, "deg", deliberate),
        ("wing_twist", -9, 5, "deg", deliberate),
        ("wing_incidence", -7, 9, "deg", deliberate),
        ("wing_x", -1, 5, "m", deliberate),
    ])
    yield from group_fields("second", [
        ("second_area_ratio", 0, 1.25, "ratio", "plan-aerodeck.md §3.1, project choice for tandem coverage"),
        ("second_ar", 1, 12, "ratio", deliberate),
        ("second_taper", .25, 1, "ratio", ratio),
        ("second_sweep", -15, 50, "deg", deliberate),
        ("second_dihedral", -12, 72, "deg", "Project choice, includes V-tail geometries"),
        ("second_incidence", -12, 12, "deg", deliberate),
        ("second_x", -1, 6, "m", deliberate),
    ])
    yield Variable("fin_count", "vertical", "count", (0, 2), "count", "plan-aerodeck.md §3.1")
    yield Variable("fin_mount", "vertical", "choice", (0, 1), "index", "plan-aerodeck.md §3.1, aft or wingtip")
    yield from group_fields("vertical", [
        ("fin_area", .004, .50, "m²", deliberate),
        ("fin_ar", .35, 3.5, "ratio", deliberate),
        ("fin_sweep", -15, 60, "deg", deliberate),
        ("fin_cant", 0, 40, "deg", deliberate),
    ])
    for channel in CHANNELS:
        yield from group_fields("controls", [
            (f"{channel}_chord", 0, .55, "ratio", "Project choice, zero denotes absence, other values describe trailing-edge hinges"),
            (f"{channel}_start", 0, 1, "ratio", "plan-aerodeck.md §3.3, fraction of semispan"),
            (f"{channel}_end", 0, 1, "ratio", "plan-aerodeck.md §3.3, fraction of semispan"),
            (f"{channel}_max", 10, 30, "deg", "plan-aerodeck.md Appendix A.3"),
        ])
    yield from group_fields("fuselage", [
        ("fus_length", .22, 5, "m", deliberate),
        ("fus_diameter", .025, .70, "m", deliberate),
        ("fus_nose_fineness", .25, 6, "diameters", "Project choice, nose length relative to diameter"),
        ("fus_tail_fineness", .25, 12, "diameters", "Project choice, taper length relative to diameter"),
    ])
    for foil in FOIL_NAMES:
        # Wide normalization envelope for CST fits. Sampling follows UIUC
        # shapes and never samples these weights as independent uniform inputs.
        for side in ("lower", "upper"):
            for i in range(FOIL_WEIGHTS):
                yield Variable(f"{foil}_{side}_{i}", "airfoils", "continuous",
                               (-2, 2), "CST", f"{UIUC}, project choice for the normalization envelope")
        yield Variable(f"{foil}_le", "airfoils", "continuous", (-2, 2), "CST", UIUC)
        yield Variable(f"{foil}_te", "airfoils", "continuous", (0, .04), "chord", UIUC)

    # Catalogue index order is generated from the cited manifest. The lazy
    # callable in part_counts avoids loading any propeller curves at import.
    from aerodeck.grammar.parts import part_counts
    for name, count, source in part_counts():
        yield Variable(name, "powertrain", "choice", (0, count - 1), "index", source)
    yield Variable("battery_series", "powertrain", "count", (1, 14), "count",
                   "Project choice, spans common model-aircraft ESC pack configurations")
    yield Variable("battery_parallel", "powertrain", "count", (1, 8), "count",
                   "Project choice, spans small packs through larger packs in the 25 kg class")
    yield Variable("pusher", "powertrain", "choice", (0, 1), "index", "plan-aerodeck.md §3.1")
    yield from group_fields("powertrain", [
        ("thrust_offset", -.25, .25, "m", "Project choice, vertical range about fuselage axis"),
        ("thrust_angle", -10, 10, "deg", "Project choice, thrust inclination relative to fuselage axis"),
    ])
    yield from group_fields("balance", [
        ("static_margin", -.20, .30, "MAC", "Project choice, relaxed and stable target margins (§3.1)"),
    ])
    yield from group_fields("mission", [
        ("payload_mass", 0, 25, "kg", "plan-aerodeck.md §3.1 and §15 O1, supplied per study"),
        ("payload_x", 0, 5, "m", "plan-aerodeck.md §3.1, supplied per study"),
    ])


DESIGN_SPEC = tuple(_fields())
RAW_FIELDS[:] = [variable.name for variable in DESIGN_SPEC]
FIELD_INDEX = {name: i for i, name in enumerate(RAW_FIELDS)}
RAW_INDEX = FIELD_INDEX
N_RAW = len(RAW_FIELDS)
AERO_GROUPS = frozenset(("main", "second", "vertical", "controls", "fuselage", "airfoils"))
AERO_SPEC = tuple(variable for variable in DESIGN_SPEC if variable.group in AERO_GROUPS)
N_FEATURES = sum(1 if v.kind == "continuous" else int(v.bounds[1] - v.bounds[0] + 1) for v in AERO_SPEC)

FOIL_SLICES = {
    name: slice(FIELD_INDEX[f"{name}_lower_0"], FIELD_INDEX[f"{name}_te"] + 1)
    for name in FOIL_NAMES
}


def design_hash(raw) -> list[str]:
    """Hash the canonical little-endian float32 representation used on disk."""
    rows = np.array(np.atleast_2d(raw), dtype="<f4", order="C", copy=True)
    rows[rows == 0] = 0  # Make signed zero canonical.
    return [blake2b(row.tobytes(), digest_size=8).hexdigest() for row in rows]


def aero_features(raw):
    """Normalize aero fields and one-hot encode the small geometry categories."""
    import torch

    continuous = tuple(v for v in AERO_SPEC if v.kind == "continuous")
    values = raw[..., [FIELD_INDEX[v.name] for v in continuous]]
    lower = raw.new_tensor([v.bounds[0] for v in continuous])
    width = raw.new_tensor([v.bounds[1] - v.bounds[0] for v in continuous])
    features = [(values - lower) / width]
    for v in AERO_SPEC:
        if v.kind != "continuous":
            category = raw[..., FIELD_INDEX[v.name]].long() - int(v.bounds[0])
            features.append(torch.nn.functional.one_hot(category, int(v.bounds[1] - v.bounds[0] + 1)).to(raw.dtype))
    return torch.cat(features, dim=-1)


def control_max_deg(raw):
    return raw[..., [FIELD_INDEX[f"{channel}_max"] for channel in CHANNELS]]


def channel_mask(raw):
    """Boolean channel availability on either NumPy arrays or torch tensors."""
    chord = raw[..., [FIELD_INDEX[f"{channel}_chord"] for channel in CHANNELS]]
    second = raw[..., FIELD_INDEX["second_area_ratio"]] > 0
    vertical = raw[..., FIELD_INDEX["fin_count"]] > 0
    present = chord > 0
    present[..., 2] &= second
    present[..., 3] &= second
    present[..., 4] &= vertical
    return present
