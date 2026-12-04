"""Read APC PER3 data and extract a provenance-bearing propeller manifest."""

from argparse import ArgumentParser
from functools import lru_cache
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np

SOURCE = "https://www.apcprop.com/technical-information/performance-data/"
MASS_SOURCE = "https://www.apcprop.com/technical-information/file-downloads/"
RPM_SOURCE = "https://www.apcprop.com/technical-information/rpm-limits/"
REFS = Path(__file__).resolve().parents[2] / "refs" / "apc_perfiles_202602"
MANIFEST = Path(__file__).with_name("props.json")
INCH_M = .0254  # International inch, NIST SP 811 Appendix B.
_XLSX_NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def _products(path):
    """Read typed product cells from the APC workbook's PRODUCT LIST tab."""
    with ZipFile(path) as book:
        strings = ["".join(si.itertext()) for si in ET.fromstring(book.read("xl/sharedStrings.xml"))]
        sheet = ET.fromstring(book.read("xl/worksheets/sheet2.xml"))
    for row in sheet.findall("s:sheetData/s:row", _XLSX_NS)[1:]:
        values = {}
        for cell in row:
            value = cell.findtext("s:v", namespaces=_XLSX_NS)
            if value is not None:
                column = cell.get("r").rstrip("0123456789")
                values[column] = strings[int(value)] if cell.get("t") == "s" else float(value)
        if isinstance(values.get("A"), str) and isinstance(values.get("H"), float):
            yield int(row.get("r")), values


def _key(name):
    return re.sub(r"[.\s]", "", name.casefold())


def _rpm_limit(diameter, categories, description):
    cat = categories.casefold()
    desc = description.casefold()
    if "electric carbon" in cat or "electric carbon" in desc:
        return 225000 / diameter
    if "slow fly" in cat or "slow flyer" in desc:
        return 65000 / diameter
    if "folding electric" in cat or "folding electric" in desc:
        return 120000 / diameter
    if "thin electric" in cat or "thin electric" in desc or "durable fpv" in cat:
        return 150000 / diameter
    if "speed 400" in cat or "speed 400" in desc:
        return 190000 / diameter
    if "multi rotor" in cat or "multi-rotor" in desc:
        return 105000 / diameter
    if "sport" in cat:
        return 225000 / diameter  # Table's rating for Sport used on electric motors.
    return None


def extract_manifest(directory=REFS):
    """Join performance filenames to model dimensions and masses, including aliases."""
    columns = _products(directory / "PROP-DATA-FILE_202602.xlsx")
    products = {_key(row["A"]): (number, row) for number, row in columns}
    result = []
    unmatched = []
    for path in sorted(directory.glob("PER3_*.dat")):
        filename_id = path.stem.removeprefix("PER3_")
        with path.open(encoding="ascii", errors="replace") as handle:
            header = handle.readline().split()[0]
        product = products.get(_key(filename_id)) or products.get(_key(header))
        if product is None:
            unmatched.append(filename_id)
            # Retain electric release files with published dimensions in
            # their own headers even when APC's product list lacks that SKU.
            # Keep weight and RPM limit explicitly missing rather than copy
            # them from a similar-looking sibling or a retail bundle.
            parsed = re.match(r"^(\d+(?:\.\d+)?)x(\d+(?:\.\d+)?)(.*)$", header, re.I)
            if parsed is not None:
                dia, pitch, suffix = parsed.groups()
                dia, pitch = float(dia), float(pitch)
                family = suffix.upper()
                if 5 <= dia <= 22 and family.startswith(("E", "MR", "SF", "F")):
                    result.append(dict(
                        id=header, file=path.name, sku=None, categories="Electric inferred from PER3 model suffix",
                        diameter_m=dia * INCH_M, pitch_m=pitch * INCH_M, mass_kg=None, rpm_max=None,
                        rotation=-1 if family.startswith(("EP", "MRP")) or family.endswith("-LH") else 1,
                        source=SOURCE, mass_source=MASS_SOURCE, workbook_row=None,
                        provenance="APC computed performance; original SKU not in product workbook",
                    ))
            continue
        line, row = product
        diameter = row["H"]
        categories = row.get("D", "")
        description = row.get("B", "")
        if not 5 <= diameter <= 22:  # plan-aerodeck.md §15 O6.
            continue
        labels = (categories + " " + description).casefold()
        if not any(kind in labels for kind in ("sport", "electric", "slow flyer")):
            continue
        grams = row.get("P")
        mass = grams / 1000 if isinstance(grams, float) and grams > 0 else None
        result.append(dict(
            id=row["A"].strip(), file=path.name, sku=row.get("C"), categories=categories,
            diameter_m=diameter * INCH_M, pitch_m=row["G"] * INCH_M, mass_kg=mass,
            rpm_max=_rpm_limit(diameter, categories, description),
            rotation=-1 if "reverse rotation" in labels or "sport pusher" in labels else 1,
            source=SOURCE, mass_source=MASS_SOURCE, workbook_row=line, provenance="APC computed performance",
        ))
    return result, unmatched


@lru_cache(maxsize=None)
def read_per3(path):
    """Map RPM to a matrix of J, Ct and Cp using the native APC knots."""
    groups = {}
    rows = None
    with Path(path).open(encoding="ascii", errors="replace") as handle:
        for line in handle:
            match = re.search(r"PROP RPM\s*=\s*(\d+)", line)
            if match:
                rows = groups.setdefault(int(match.group(1)), [])
                continue
            words = line.split()
            if rows is not None and len(words) >= 5:
                try:
                    values = tuple(float(words[i]) for i in (1, 3, 4))
                except ValueError:
                    continue
                rows.append(values)
    if not groups or any(len(rows) < 2 for rows in groups.values()):
        raise ValueError(f"incomplete APC curve {path}")
    result = {}
    for rpm, rows in sorted(groups.items()):
        data = np.array(rows, dtype=np.float64)
        if not np.isfinite(data).all() or np.any(np.diff(data[:, 0]) <= 0):
            raise ValueError(f"invalid advance-ratio knots at {rpm} RPM in {path}")
        result[rpm] = data
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate props.json from the bundled APC workbook")
    args = parser.parse_args()
    props, unmatched = extract_manifest()
    print(f"{len(props)} propeller tables, {sum(p['mass_kg'] is None for p in props)} masses missing")
    print("Release files without exact product joins:", ", ".join(unmatched))
    if args.write:
        lines = ",\n".join("  " + json.dumps(row, ensure_ascii=False) for row in props)
        MANIFEST.write_text("[\n" + lines + "\n]\n")


if __name__ == "__main__":
    main()
