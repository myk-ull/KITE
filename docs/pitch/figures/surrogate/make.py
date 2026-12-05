"""Render deck figures from the recorded aero-deck benchmarks and validation data."""

import argparse
import gzip
import io
import json
from pathlib import Path
import re

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
AERODECK = ROOT / "aerodeck"
V2 = AERODECK / "validate/reports/production_v2"
BANK = ROOT / "fixedwing/bank"
PAIR_SNAPSHOT = OUT / "max-ld-pairs.csv.gz"

WIDTH, HEIGHT, DPI = 1920, 1080, 120
BG, TEXT, BLUE, GREEN, BAD, NEUTRAL = "#0f1115", "#e8e6e1", "#4aa3ff", "#3ccf91", "#ff5c5c", "#8a8f98"
PANEL, LINE = "#171b22", "#2c323b"

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "text.color": TEXT,
    "axes.facecolor": BG,
    "axes.edgecolor": LINE,
    "axes.labelcolor": TEXT,
    "axes.labelsize": 18,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
    "xtick.labelsize": 17,
    "ytick.labelsize": 17,
    "axes.axisbelow": True,
    "grid.color": LINE,
    "svg.hashsalt": "airleague-surrogate-figures",
})


def field(text, pattern):
    match = re.search(pattern, text, re.MULTILINE)
    if match is None:
        raise ValueError(f"Expected a source field matching {pattern!r}")
    return match.group(1)


def table(report):
    for line in report.splitlines():
        if line.startswith("|") and line.rstrip().endswith("|"):
            yield [cell.strip().strip("*") for cell in line.strip()[1:-1].split("|")]


def row(report, name):
    return next(cells[1:] for cells in table(report) if cells[0] == name)


def count(value):
    return int(value.replace(",", "").strip())


def fraction(value):
    return tuple(count(part) for part in value.split("/"))


def pair_data(parquet, refresh):
    if parquet is None:
        with gzip.open(PAIR_SNAPSHOT, "rt") as snapshot:
            metadata = json.loads(snapshot.readline())
            pairs = np.loadtxt(snapshot, delimiter=",", dtype=np.float32, ndmin=2)
        return metadata, pairs

    import pyarrow.parquet as pq

    profile = pq.ParquetFile(parquet)
    metadata = profile.schema_arrow.metadata or {}
    if metadata.get(b"split") != b"test_random" or set(
        metadata.get(b"profile_sources", b"").split(b",")
    ) != {b"truth", b"surrogate"}:
        raise ValueError("Expected a paired truth/surrogate test_random profile parquet.")
    names = ["truth.max_ld", "surrogate.max_ld"]
    columns = profile.read(columns=names).flatten()
    pairs = np.column_stack([columns[name].to_numpy() for name in names])
    metadata = {
        "checkpoint": Path(metadata[b"checkpoint"].decode()).stem,
        "designs": len(pairs),
    }
    pairs = pairs[np.isfinite(pairs).all(axis=1)]
    if not len(pairs):
        raise ValueError(f"No finite maximum L/D pairs in {parquet}")

    if refresh:
        with gzip.GzipFile(PAIR_SNAPSHOT, "wb", mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8") as snapshot:
                snapshot.write(json.dumps(metadata) + "\n")
                np.savetxt(snapshot, pairs, fmt="%.9g", delimiter=",")
    return metadata, pairs


def label(canvas, x, y, value, size=32, color=TEXT, weight="normal", align="left"):
    canvas.text(x, y, value, fontsize=size * 72 / DPI, color=color, weight=weight,
                ha=align, va="top", linespacing=1.28)


def line(canvas, x1, y1, x2, y2, color=LINE, width=1.4):
    canvas.plot([x1, x2], [y1, y2], color=color, lw=width, solid_capstyle="round")


def card(canvas, x, y, width, height):
    canvas.add_patch(FancyBboxPatch(
        (x, y), width, height, boxstyle="round,pad=0,rounding_size=16",
        facecolor=PANEL, edgecolor=LINE, lw=1,
    ))


def arrow(canvas, x1, y, x2):
    canvas.add_patch(FancyArrowPatch(
        (x1, y), (x2, y), arrowstyle="-|>", color=NEUTRAL, lw=1.7, mutation_scale=16,
    ))


def slide(title, subtitle, sources):
    fig = plt.figure(figsize=(WIDTH / DPI, HEIGHT / DPI), dpi=DPI, facecolor=BG)
    canvas = fig.add_axes([0, 0, 1, 1], frameon=False)
    canvas.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    canvas.set_axis_off()
    line(canvas, 104, 72, 166, 72, BLUE, 2.5)
    label(canvas, 104, 96, title, 65, weight="bold")
    label(canvas, 106, 183, subtitle, 34)
    line(canvas, 104, 985, 1816, 985)
    label(canvas, 104, 1005, sources, 28, color=NEUTRAL)
    return fig, canvas


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=DPI)
    fig.savefig(OUT / f"{name}.svg", metadata={"Date": None})
    plt.close(fig)


def track(canvas, x, y, width, share, color=BLUE):
    canvas.add_patch(Rectangle((x, y), width, 12, facecolor=LINE, linewidth=0))
    canvas.add_patch(Rectangle((x, y), width * share, 12, facecolor=color, linewidth=0))


def pipeline_icon(canvas, kind, x, y):
    """Schematic glyphs for the four elements of the deck pipeline."""
    if kind == "design":
        silhouette = np.array([
            (0, -42), (5, -32), (8, -10), (55, 8), (55, 17), (8, 10),
            (6, 28), (20, 36), (20, 42), (0, 37), (-20, 42), (-20, 36),
            (-6, 28), (-8, 10), (-55, 17), (-55, 8), (-8, -10), (-5, -32),
        ])
        canvas.add_patch(Polygon(silhouette + [x, y], facecolor=BLUE, edgecolor=BLUE))
    elif kind == "model":
        for a, b in ((-36, -36), (-24, -24), (-12, -12), (0, 0), (12, 12)):
            canvas.add_patch(Rectangle(
                (x + a, y + b), 48, 48, facecolor=PANEL, edgecolor=BLUE, linewidth=1.8,
            ))
        line(canvas, x + 24, y + 24, x + 48, y + 24, BLUE)
        line(canvas, x + 24, y + 36, x + 43, y + 36, BLUE)
    elif kind == "deck":
        canvas.add_patch(Rectangle(
            (x - 53, y - 40), 106, 80, facecolor=PANEL, edgecolor=BLUE, linewidth=2,
        ))
        for offset in (-20, 0, 20):
            line(canvas, x - 51, y + offset, x + 51, y + offset, BLUE)
        for offset in (-17, 17):
            line(canvas, x + offset, y - 38, x + offset, y + 38, BLUE)
    elif kind == "sim":
        canvas.add_patch(Circle((x, y), 39, facecolor=PANEL, edgecolor=BLUE, linewidth=2))
        line(canvas, x, y - 25, x, y, BLUE, 2.5)
        line(canvas, x, y, x + 19, y + 9, BLUE, 2.5)


def pipeline():
    report = (AERODECK / "REPORT.md").read_text()
    total = count(field(report, r"Dataset `bulk1`: \*\*([\d,]+) designs"))
    checkpoint = (AERODECK / "checkpoints/README.md").read_text()
    members = count(field(checkpoint, r"ensemble \((\d+) members\)"))
    trained = count(row((V2 / "trust_region.md").read_text(), "All")[0])
    sim_rate = count(field((ROOT / "docs/plan-sim.md").read_text(), r"\| S1 \| Tick rate \| (\d+) Hz"))
    fig, canvas = slide(
        "From a design vector to a flight model",
        "The learned model supplies aerodynamic coefficients for each fixed-wing geometry.",
        "Sources   aerodeck/REPORT.md  ·  checkpoints/README.md  ·  trust_region.md  ·  plan-aerodeck §2, §5–6  ·  plan-sim S1",
    )
    stages = [
        ("design", "Design vector", "Geometry, surfaces\nand hardware parts"),
        ("model", "Surrogate model", f"{members} neural networks\nmap geometry to\naero coefficients"),
        ("deck", "Full aero deck", "Static, rate and\ncontrol tables, mass\nand propulsion"),
        ("sim", f"{sim_rate} Hz physics", "Table lookup gives\nforces and moments\nfor the next step"),
    ]
    left, width, stride = 104, 390, 440
    for i, (kind, title, body) in enumerate(stages):
        x = left + i * stride
        card(canvas, x, 268, width, 382)
        pipeline_icon(canvas, kind, x + 93, 351)
        label(canvas, x + 29, 435, title, 34, weight="bold")
        label(canvas, x + 29, 496, body, 30)
        if i < len(stages) - 1:
            arrow(canvas, x + width + 8, 451, x + stride - 8)

    line(canvas, 104, 720, 1816, 720)
    label(canvas, 104, 761, f"{total:,}", 91, BLUE, "bold")
    label(canvas, 108, 865, "designs in the Bulk1 corpus", 32)
    label(canvas, 108, 912, f"{trained:,} used to train the deployed model", 28, color=NEUTRAL)
    label(canvas, 855, 783, "Reference aerodynamic solver", 34, weight="bold")
    label(canvas, 855, 839, "AeroSandbox AeroBuildup + NeuralFoil", 33)
    label(canvas, 855, 891, "Generated the coefficient tables used as training targets.", 30)
    save(fig, "01-design-to-deck")


def chart(fig, x, y, width, height):
    return fig.add_axes([x / WIDTH, 1 - (y + height) / HEIGHT, width / WIDTH, height / HEIGHT])


def accuracy(metadata, pairs):
    truth, predicted = pairs.T
    error = predicted - truth
    median, p95 = np.percentile(np.abs(error), [50, 95])
    fig, canvas = slide(
        "Lift-to-drag tracks the reference model",
        f"Maximum L/D on the random holdout · {len(pairs):,} finite pairs from {metadata['designs']:,} designs",
        f"Source   bulk1-test-random-paired profiles  ·  {metadata['checkpoint']} checkpoint",
    )

    label(canvas, 139, 258, "Maximum lift-to-drag ratio", 37, weight="bold")
    label(canvas, 139, 312, "Brighter bins contain more designs.", 29)
    ax = chart(fig, 212, 369, 525, 482)
    domain = (-1 + np.floor(pairs.min()), 1 + np.ceil(pairs.max()))
    colors = LinearSegmentedColormap.from_list("pair_density", ["#234361", BLUE, TEXT])
    ax.hexbin(truth, predicted, gridsize=40, mincnt=1, cmap=colors, bins="log",
              extent=(*domain, *domain), linewidths=0.15)
    ax.plot(domain, domain, color=TEXT, linewidth=1.7, linestyle=(0, (5, 4)))
    ax.set(xlim=domain, ylim=domain, xlabel="AeroBuildup reference", ylabel="Surrogate")
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.grid(True)
    label(canvas, 759, 405, "Dashed line\nmarks parity", 28, color=NEUTRAL)

    line(canvas, 960, 265, 960, 929)
    label(canvas, 1020, 258, "Absolute L/D error", 37, weight="bold")
    label(canvas, 1020, 312, f"Median {median:.2f}    ·    95th percentile {p95:.2f}", 31)
    ax = chart(fig, 1100, 369, 692, 482)
    ax.hist(np.abs(error), bins=36, range=(0, np.abs(error).max()),
            weights=np.ones(len(error)) / len(error), color=BLUE, histtype="stepfilled", alpha=0.83)
    for threshold in (median, p95):
        ax.axvline(threshold, color=TEXT, linewidth=1.6, linestyle=(0, (5, 4)))
    ax.set(xlabel="Absolute difference", ylabel="Share of pairs", xlim=(0, np.ceil(np.abs(error).max())))
    ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.grid(axis="y")
    save(fig, "02-accuracy-vs-reference")


def trust_region():
    calibration = json.loads((V2 / "trust_region.json").read_text())["calibration"]
    report = (V2 / "trust_region.md").read_text()
    audit = report.split("### Independent audit", 1)[1].split("## Coverage by layout", 1)[0]
    sign_rows = [cells for cells in table(audit) if cells[-1] in {"pass", "fail"} and cells[0] != "Tier 1"]
    misses = sum(cells[-1] == "fail" for cells in sign_rows)
    sign_bar = field(report, r"The sign bar is ([\d.]+%)")
    matches, total = fraction(row(audit, "Tier 1")[0])
    matrix = json.loads(field(audit, r"confusion matrix is `(\[\[.*?\]\])`"))
    fresh = calibration["fresh_trusted"] / calibration["fresh_count"]
    fig, canvas = slide(
        f"{fresh:.2%} of fresh designs pass the trust filter",
        "The filter checks design bounds, layout, control authority and ensemble confidence.",
        "Sources   production_v2/trust_region.md and .json  ·  deploy-all checkpoint  ·  plan-aerodeck §8.4–8.5",
    )

    label(canvas, 104, 275, "Share retained at calibration", 40, weight="bold")
    label(canvas, 104, 338, "Before the bank’s narrower layout allow-list", 31)
    cohorts = [
        ("Threshold fitting", "fit"),
        ("Independent audit", "audit"),
        ("Fresh global Sobol designs", "fresh"),
    ]
    for i, (name, key) in enumerate(cohorts):
        y = 439 + 143 * i
        passed, evaluated = calibration[f"{key}_trusted"], calibration[f"{key}_count"]
        label(canvas, 104, y, name, 32, weight="bold")
        label(canvas, 875, y - 5, f"{passed / evaluated:.2%}", 44, BLUE, "bold", align="right")
        track(canvas, 104, y + 52, 771, passed / evaluated)
        label(canvas, 104, y + 75, f"{passed:,} / {evaluated:,} designs", 28, color=NEUTRAL)

    line(canvas, 965, 278, 965, 917)
    x = 1041
    label(canvas, x, 275, "What the independent audit found", 40, weight="bold")
    label(canvas, x, 399, f"{misses} of {len(sign_rows)}", 74, BAD, "bold")
    label(canvas, x, 490, f"stability and control sign checks\nfell below {sign_bar} agreement.", 33)
    line(canvas, x, 604, 1816, 604)
    label(canvas, x, 637, f"{matches} / {total}", 74, TEXT, "bold")
    label(canvas, x, 728, f"paired Tier 1 labels agreed.\n{sum(matrix[1])} truth passes in those pairs.", 33)
    save(fig, "03-trust-region")


def confirmation():
    report = (BANK / "truth_check.md").read_text()
    section = report.split("### Bank snapshots", 1)[1]
    totals = row(section, "Total")
    maps = (BANK / "README.md").read_text()
    region = json.loads((V2 / "trust_region.json").read_text())
    layouts = [name.capitalize() for name in region["allowed_layouts"]]
    stages = [
        ("Screen candidates", "Geometry, control authority,\nmodel confidence and\nsurrogate flyability"),
        ("Rebuild with AeroBuildup", "At map density, check trim,\nLQR flight, battery fit, balance,\nvalidity and RK4 margin."),
        ("Load the confirmed deck", "Use the regenerated tables\nfor fixed-wing bank flights."),
    ]
    fig, canvas = slide(
        "Reference decks decide which designs fly",
        "The bank uses the surrogate to shortlist candidates and the reference solver to confirm them.",
        "Sources   fixedwing/bank/README.md and truth_check.md  ·  plan-aerodeck §8.5, §9.1",
    )

    for i, (title, body) in enumerate(stages):
        x = 104 + i * 585
        card(canvas, x, 270, 542, 290)
        color = BLUE if i < len(stages) - 1 else GREEN
        line(canvas, x + 27, 305, x + 79, 305, color, 2.4)
        label(canvas, x + 27, 333, title, 35, weight="bold")
        label(canvas, x + 27, 406, body, 30)
        if i < len(stages) - 1:
            arrow(canvas, x + 548, 419, x + 579)

    label(canvas, 104, 595, "Bank layouts", 30, weight="bold")
    label(canvas, 355, 595, " · ".join(layouts), 30)
    line(canvas, 104, 662, 1816, 662)
    label(canvas, 104, 693, "Confirmed designs in the published bank snapshots", 40, weight="bold")
    for x, name, density, cell in [
        (104, "Blue Mountains", row(maps, "Blue Mountains")[0], totals[1]),
        (1011, "Sea level", row(maps, "Flat")[0], totals[3]),
    ]:
        passed, checked = fraction(cell.split("→")[-1])
        label(canvas, x, 765, f"{name}  ·  {density} kg/m³", 32)
        label(canvas, x, 815, f"{passed:,} / {checked:,} checked", 38, GREEN, "bold")
        track(canvas, x, 871, 804, passed / checked, GREEN)
    label(canvas, 104, 916, "Each map has its own candidate set.", 28, color=NEUTRAL)
    save(fig, "04-truth-confirmation")


def speed():
    perf = (V2 / "perf.md").read_text()
    batch = count(field(perf, r", batch ([\d,]+), Torch"))
    gpu = field(perf, r"^Device (.+?), batch")
    build, lookup, rk4 = [
        float(row(perf, name)[0]) for name in (
            "Build including trim and labels", "Forces and moments", "Reference RK4 6-DOF step",
        )
    ]
    target = field(perf, r"build target \(< ([\d.]+) ms median\)")
    truth = (AERODECK / "validate/reports/production_v1/m1_aether.md").read_text()
    workers, _, _, truth_rate = [cells[2:] for cells in table(truth) if cells[0] == "`bulk1`"][-1]
    fig, canvas = slide(
        f"The GPU processes {batch:,} designs in {build:.0f} ms",
        f"Median batch time on aether’s {gpu} includes trim and labels.",
        "Sources   production_v1/m1_aether.md  ·  production_v2/perf.md  ·  sim/perf.md",
    )
    label(canvas, 104, 274, "Deck generation", 41, weight="bold")
    label(canvas, 104, 337, "Designs per second", 31)
    label(canvas, 104, 421, f"{float(truth_rate):.2f}", 82, TEXT, "bold")
    label(canvas, 108, 519, f"AeroBuildup reference tables · {workers} CPU workers", 30)
    line(canvas, 104, 596, 862, 596)
    label(canvas, 104, 631, f"{batch * 1_000 / build:,.0f}", 82, BLUE, "bold")
    label(canvas, 108, 729, "Surrogate deck build · RTX 3090", 30)
    label(canvas, 108, 852, f"Full build target was under {target} ms.", 30, color=NEUTRAL)

    line(canvas, 947, 275, 947, 915)
    x = 1014
    label(canvas, x, 274, "Flight evaluation", 41, weight="bold")
    label(canvas, x, 337, f"Median time per {batch:,}-airframe batch · RTX 3090", 31)
    for y, duration, name, color in [
        (438, lookup, "One force and moment lookup", BLUE),
        (638, rk4, "One full RK4 integration step", NEUTRAL),
    ]:
        label(canvas, x, y, name, 31, weight="bold")
        label(canvas, 1816, y - 4, f"{duration:.2f} ms", 36, TEXT, "bold", "right")
        track(canvas, x, y + 72, 802, duration / rk4, color)
    label(canvas, x, 852, "Each step uses multiple table evaluations.", 30, color=NEUTRAL)
    save(fig, "05-build-and-lookup-speed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path, help="Override the bundled pairs with a fresh paired Parquet report.")
    parser.add_argument("--refresh-pair-snapshot", action="store_true",
                        help="Save the maximum L/D columns from --profiles for future default runs.")
    args = parser.parse_args()
    if args.refresh_pair_snapshot and args.profiles is None:
        parser.error("--refresh-pair-snapshot requires --profiles")
    metadata, pairs = pair_data(args.profiles, args.refresh_pair_snapshot)
    pipeline()
    accuracy(metadata, pairs)
    trust_region()
    confirmation()
    speed()


if __name__ == "__main__":
    main()
