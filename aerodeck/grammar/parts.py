"""Catalogue identities for design vectors, without propeller performance data."""

from functools import lru_cache
import json
from pathlib import Path

DIRECTORY = Path(__file__).resolve().parents[1] / "analytic"
APC = "https://www.apcprop.com/technical-information/performance-data/"
PART_TYPES = {
    "motor": "motors", "prop": "props", "cell": "cells", "servo": "servos",
    "esc": "escs", "avionics": "avionics",
}


@lru_cache(maxsize=1)
def part_manifest():
    parts = json.loads((DIRECTORY / "parts.json").read_text())
    parts["props"] = json.loads((DIRECTORY / "props.json").read_text())
    return parts


def part_counts():
    for name, kind in PART_TYPES.items():
        rows = part_manifest()[kind]
        yield name, len(rows), APC if name == "prop" else "Manufacturer datasheets in analytic/parts.json"
