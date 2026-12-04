"""Generate the M0 aerodynamic and mass anchor comparison."""

from argparse import ArgumentParser
import math
from pathlib import Path
import subprocess

import numpy as np
import torch

from aerodeck import schema
from aerodeck.analytic import catalogue
from aerodeck.analytic.mass import mass_properties
from aerodeck.grammar import build_airplane, design_hash
from aerodeck.grammar.design import FIELD_INDEX
from aerodeck.grammar.geometry import with_deflections
from aerodeck.grammar.sampling import anchor_designs
from aerodeck.truth.generator import _case, generate, linear_point
from aerodeck.truth.vlm import spot_check

from .anchors_data import PUBLISHED

DEFAULT_REPORT = Path(__file__).parent / "reports" / "anchors.md"
# Project choice, centered 0.1 degree differences for local control powers.
DELTA_DEG = .1


def _control_powers(row, alpha, speed, x_cg, mask):
    plane = build_airplane(row)
    plane.xyz_ref = np.array([-x_cg, 0., 0.])
    result = {}
    for name, idx, sign in (("de", 2 if mask[2] else 0, 1), ("da", 1, -1), ("dr", 4, 1)):
        if not mask[idx]:
            continue
        plus, minus = [
            _case(with_deflections(plane, schema.CHANNELS[idx], sign * DELTA_DEG * side), alpha, speed).run()
            for side in (1, -1)
        ]
        result.update({key + name: (plus[key] - minus[key]) / (2 * math.radians(DELTA_DEG))
                       for key in schema.COEFFS})
    return result


def _renormalize(key, result, native, published):
    s, b, c = (a / ref for a, ref in zip(native[:3], published))
    multiplier = s
    if key.startswith(("Cl", "Cn")):
        multiplier *= b
    elif key.startswith("Cm"):
        multiplier *= c
    if key.endswith(("p", "r")):
        multiplier *= b
    elif key.endswith("q"):
        multiplier *= c
    return np.asarray(result[key]).item() * multiplier


def _shown(value):
    return f"{value:.5g}" if value is not None else "—"


def _geometry(row, cat):
    d = dict(zip(FIELD_INDEX, map(float, row)))
    items = {
        "Main wing": ("wing_span", "wing_root_chord", "wing_taper", "wing_sweep", "wing_dihedral",
                      "wing_twist", "wing_incidence", "wing_x"),
        "Second surface": ("second_area_ratio", "second_ar", "second_taper", "second_sweep",
                           "second_dihedral", "second_incidence", "second_x"),
        "Fins": ("fin_count", "fin_mount", "fin_area", "fin_ar", "fin_sweep", "fin_cant"),
        "Fuselage": ("fus_length", "fus_diameter", "fus_nose_fineness", "fus_tail_fineness"),
    }
    lines = [f"- {label} — " + ", ".join(f"`{key}` {_shown(d[key])}" for key in keys) + "."
             for label, keys in items.items()]
    for channel in schema.CHANNELS:
        chord, start, end, limit = (d[f"{channel}_{part}"] for part in ("chord", "start", "end", "max"))
        if chord > 0 and (not channel.startswith("second") or d["second_area_ratio"] > 0):
            lines.append(f"- `{channel}` — chord fraction {chord:.2f}, span {start:.2f}–{end:.2f}, limit {limit:.0f}°.")
    components = ", ".join(getattr(cat, group)[int(d[field])]["id"] for field, group in (
        ("motor", "motors"), ("prop", "props"), ("cell", "cells"), ("esc", "escs"),
        ("servo", "servos"), ("avionics", "avionics"),
    ))
    lines.append(f"- Electric mass proxies — {components}, {int(d['battery_series'])}S"
                 f"{int(d['battery_parallel'])}P, {'pusher' if d['pusher'] else 'tractor'}.")
    return lines


def build_report(device="cpu"):
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    cat = catalogue.load()
    lines = [
        "# M0 validation anchors", "",
        f"Checkout commit `{commit or 'unavailable'}` with working-tree changes. "
        f"Generator `{schema.GENERATOR_VERSION}`.", "",
        f"Reproduce with `.venv/bin/python -m aerodeck.validate.anchors --device {device}`.", "",
        "The analysis linearizes AeroBuildup at representative angle and speed, with the controls neutral. "
        "Angles and speeds are fixed comparison conditions. Pitch moments use a fixed "
        "comparison CG and are renormalized to each source’s reference area and lengths. "
        "Static zero subscripts in the table are tangent intercepts at the stated angle. "
        "X8 drag slope includes both published angle terms. Positive aileron in the comparison convention "
        "raises the right trailing edge, the opposite sign of raw channel 1. Rudder sense follows the unmirrored "
        "vertical-surface convention in AeroSandbox.", "",
        "Sources are [the supplied anchor transcriptions](../../../refs/aerodeck_anchor_sources.md) "
        "and [Gryte et al., ICUAS 2018, Table V](https://folk.ntnu.no/torarnj/icuasX8.pdf). "
        "A dash means the source or reconstruction does not provide a comparable value.", "",
        "Geometry stations are aft of the nose and angles are in degrees. Chords, span and diameter are in "
        "metres, fin area is in m² and fuselage fineness is in diameters. "
        "Two wingtip fins mount at the main tip with trailing edges aligned. Fin taper is 0.65. "
        "Fuselages use the grammar’s round cross-sections, pointed ends and no discrete protrusions. "
        "Every model has zero mission payload and neutral thrust-line angle and offset. Parts stand in for "
        "the published aircraft hardware and never feed back into their aerodynamic comparisons.", "",
    ]
    section_notes = {
        "Aerosonde": "The book’s span and area are prescribed. Main section NACA 2412, tail NACA 0012 and fins "
                     "NACA 0010 are project choices. The 0.55 m comparison CG is a geometry-based assumption "
                     "near the main wing’s quarter chord. The source provides an 11 kg simulator airframe and "
                     "notes the real aircraft at about 25 kg. The reconstructed electric system has a different mass basis.",
        "Skywalker X8": "The 2.10 m span, 0.75 m² area and 0.44 m CG are from the authors’ sources. Main MH60 "
                        "and fin NACA 0010 sections, taper, tip twist, winglet and center-body dimensions "
                        "are project choices. Gryte et al. did not identify the actual section. The 28.3° "
                        "reported sweep is interpreted as leading-edge sweep. The paper’s "
                        "reference chord differs from the simple trapezoid MAC. WT pitch Cma is −0.126, "
                        "XFLR5 gives −0.227 and the flight-adjusted repo gives −0.4629. The repo’s listed Jxz is "
                        "excluded from mass comparison because the principal moments violate the rigid-body triangle inequality. "
                        "[Løw-Hansen et al., Table 1](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/AD3B5D4E758CCF5A87B07ECF1C23EA0A/S0001924026102346a.pdf/div-class-title-uav-icing-system-identification-of-leading-edge-rime-ice-effects-on-a-small-fixed-wing-drone-div.pdf#page=4)",
        "Zagi": "Span, area and nominal 10° sweep come from the supplied sources. The MH45 main and NACA 0010 "
                "winglets, taper, twist and small modeled center body are project choices. The published 0.3302 m "
                "reference chord exceeds this reconstruction’s root chord. The moment origin assumes a "
                "station 0.145 m aft of the nose. The book’s negative Cnβ and the alternate Clβ sign are shown directly.",
    }

    for name, row in anchor_designs().items():
        expected = PUBLISHED[name]
        x_cg = -expected["cg_aft"]
        alpha, speed = expected["alpha"], expected["speed"]
        deck = generate(row)
        result = linear_point(row, alpha_deg=alpha, speed=speed, x_ref_body=x_cg)
        x_np = -np.asarray(result["x_np"]).item()
        mass = mass_properties(torch.tensor(row[None, :], device=device),
                               torch.tensor([x_np], device=device), cat)
        empty = float(mass["empty_mass"][0])
        controls = _control_powers(row, alpha, speed, x_cg, deck["mask"])
        result.update(controls)
        for coeff in schema.COEFFS:
            result[coeff + "0"] = result[coeff] - result[coeff + "a"] * math.radians(alpha)

        lines.extend([f"## {name}", "", section_notes[name], ""])
        lines.extend(_geometry(row, cat))
        lines.extend([
            "",
            f"Design `{design_hash(row)[0]}` uses α {alpha:g}°, V {speed:g} m/s and CG "
            f"{expected['cg_aft']:.3f} m aft of the nose for comparison. "
            f"Model S {deck['refs'][0]:.4f} m², b {deck['refs'][1]:.4f} m and MAC {deck['refs'][2]:.4f} m. "
            f"Neutral point {(-x_np):.3f} m aft of the nose.", "",
            f"Model empty mass **{empty:.3f} kg** vs **{expected['mass']:g} kg** published "
            f"({empty - expected['mass']:+.3f} kg). "
            f"Mass-model CG is {-float(mass['cg'][0, 0]):.3f} m aft, "
            f"battery fit {bool(mass['battery_fits'][0])}, target balance {bool(mass['balance_ok'][0])}.", "",
            "Generator flags — " + ", ".join(f"{key} {value}" for key, value in deck["flags"].items()) + ".", "",
        ])
        versions = expected["versions"]
        headers = [item[0] for item in versions]
        lines.extend([
            "| Coefficient | Model | " + " | ".join(headers) + " |",
            "|:--|--:|" + "--:|" * len(headers),
        ])
        keys = tuple(dict.fromkeys(key for _, _, vals in versions for key in vals if key not in ("CDa1", "CDa2")))
        if any("CDa1" in vals for _, _, vals in versions):
            keys += ("CDa",)
        for key in keys:
            benchmark = []
            for _, _, vals in versions:
                value = vals.get(key)
                if key == "CDa" and "CDa1" in vals:
                    value = vals["CDa1"] + 2 * vals["CDa2"] * math.radians(alpha)
                benchmark.append(_shown(value))
            model = _renormalize(key, result, deck["refs"], versions[0][1]) if key in result else None
            lines.append(f"| {key} | {_shown(model)} | " + " | ".join(benchmark) + " |")
        if name == "Skywalker X8":
            lines.extend(["", "WT longitudinal drag uses a quadratic elevator term "
                          "(0.0633 per rad²). The authors’ repo gives 0.063347397, and XFLR5 gives "
                          "0.0196. A first derivative at zero deflection is zero for all three."])
        if len(versions) > 1 and versions[0][1] != versions[-1][1]:
            lines.extend(["", "Model coefficients use the first source’s normalization. Differences between "
                          "source reference lengths are rounding-scale for this comparison."])
        vlm = spot_check(row, alpha, speed)
        lines.extend([
            "",
            "| Spot check | AeroBuildup | VLM |",
            "|:--|--:|--:|",
            *[f"| {key} | {_shown(vlm['aerobuildup'][key])} | {_shown(vlm['vlm'][key])} |"
              for key in ("CLa", "Cnb", "Clb", "x_np_body")],
            "",
        ])
    lines.extend([
        "## Interpretation", "",
        "Differences include uncertain geometry, reference CG, wing-body coupling, the simplified hinge model "
        "and the source measurement or identification method. VLM is a separate inviscid check with fuselage "
        "and viscous effects omitted. The AeroBuildup control model shifts section incidence and drag "
        "with the direct section pitching-moment increment from hinge deformation omitted.", "",
        "The AeroBuildup curves and the component masses are retained as computed. The formal anchor gate "
        "requires review of these comparisons.", "",
    ])
    return "\n".join(lines)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(build_report(args.device))
    print(args.out)


if __name__ == "__main__":
    main()
