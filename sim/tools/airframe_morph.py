"""Render airframe histories as pitch animations and offline players."""

import argparse
import json
import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from functools import cache
from hashlib import file_digest
from html import escape
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from aerodeck.grammar.design import DESIGN_SPEC
from aerodeck.grammar.geometry import reference_values
from fixedwing.api import DEFAULT_BANK
from sim.tools import airframe_render as studio

ROOT = studio.ROOT
OUTPUT = ROOT / "docs/pitch/figures/morph"
CO_DESIGN = (
    ("tailless", "Tailless only · Mac", "codesign-mps-tailless"),
    ("all-layouts", "All layouts · Mac", "codesign-mps-all"),
    ("aether", "All layouts · Aether", "codesign-a"),
)
LEAGUE_LOG = ROOT / "runs/pres-data/aether-league-af/airframe.jsonl"
AETHER_SNAPSHOT = OUTPUT / "league/airframe.jsonl"
WIDTH, HEIGHT = 1920, 1080
FPS = 24
FRAMES_PER_STOP = FPS
START_HOLD, END_HOLD = FPS // 2, FPS
BG, TEXT, BLUE = "#0f1115", "#e8e6e1", "#4aa3ff"
NEUTRAL = "#8a8f98"
RULE = "#2b3039"
PART_COLORS = {"main": BLUE, "second": "#6bb4fc", "fin": "#6bb4fc", "fuselage": "#9baaba"}
CAMERA = np.array([-2.25, 1.85, 1.15])
CAMERA /= np.linalg.norm(CAMERA)
RIGHT = np.cross([0., 1., 0.], CAMERA)
RIGHT /= np.linalg.norm(RIGHT)
UP = np.cross(CAMERA, RIGHT)
VIEW = np.stack((RIGHT, UP, CAMERA), axis=1)
LIGHT = np.array([-.7, 1., .45])
LIGHT /= np.linalg.norm(LIGHT)
PROPELLER_SAMPLES = 64
# Refine the projected faces where the lifting surfaces meet the fuselage.
# These are display samples along the existing mesh, independent of the design.
ROOT_SUBDIVISIONS = 4
FUSELAGE_SUBDIVISIONS = 5
PARAMETERS = (
    ("Span", " m", 3), ("Wing area", " m²", 3), ("Aspect ratio", "", 2),
    ("Sweep", "°", 1), ("Mass", " kg", 3),
)


@dataclass
class Stop:
    number: int
    key: str | None
    raw: np.ndarray | None
    fitness: float | None = None
    reach: float | None = None
    population_best: float | None = None
    payoff: float | None = None
    proposal: tuple[int, int] | None = None
    sigma: float | None = None
    layout: str | None = None


@dataclass
class Run:
    slug: str
    title: str
    source: Path
    history: list[Stop]
    timeline: list[Stop]
    baseline: Stop | None = None
    league: bool = False
    missing_timeline: int = 0


@dataclass
class Airframe:
    layout: str
    metrics: tuple[float, ...]
    wings: dict
    fuselage: tuple
    propeller: np.ndarray


@dataclass
class Scene:
    frames: dict[str, np.ndarray]
    panels: np.ndarray
    colors: np.ndarray
    parts: list[dict]
    prop_start: int


@dataclass
class Viewport:
    center: np.ndarray
    box_center: tuple[float, float]
    scale: float


def source_path(path):
    return str(path.resolve().relative_to(ROOT)) if path.resolve().is_relative_to(ROOT) else str(path.resolve())


def checkpoint(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except FileNotFoundError:
        return {}


def json_lines(path):
    try:
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    except FileNotFoundError:
        return []
    rows = []
    for index, line in enumerate(lines):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                if index != len(lines) - 1 or line.endswith("\n"):
                    raise ValueError(f"Invalid JSON in {source_path(path)} on line {index + 1}") from None
                # A live sync can leave an unfinished trailing record.
                print(f"Ignoring unfinished trailing record in {source_path(path)}", flush=True)
    return rows


def raw_index(lookup, rows):
    if rows is not None and len(rows):
        raw = torch.atleast_2d(torch.as_tensor(rows)).to(torch.float32).numpy()
        lookup.update(zip(studio.design_hash(raw), raw, strict=True))


def checked_rows(bank):
    if "raw_fields" in bank and tuple(bank["raw_fields"]) != tuple(studio.RAW_FIELDS):
        raise ValueError("Checkpoint raw fields differ from the airframe grammar")
    return bank.get("raw")


@cache
def source_bank():
    if not DEFAULT_BANK.is_file():
        return None, {}
    with DEFAULT_BANK.open("rb") as stream:
        checksum = file_digest(stream, "sha256").hexdigest()
    raw = {}
    raw_index(raw, checked_rows(checkpoint(DEFAULT_BANK)))
    return checksum, raw


def read_codesign(path, slug, title):
    state = checkpoint(path / "state.pt")
    best_file = checkpoint(path / "best.pt")
    ledger = {row["generation"]: row for row in json_lines(path / "generations.jsonl")}
    # A live writer publishes state first, then the ledger and best.pt.
    ledger.update({row["generation"]: row for row in state.get("history", [])})
    if not ledger:
        return None
    metadata = state.get("metadata") or best_file.get("metadata", {})
    checksum, bank = source_bank()
    raw = dict(bank) if checksum and metadata.get("sha256", {}).get("bank") == checksum else {}
    for directory in sorted((path / "truth").glob("[0-9]*")):
        raw_index(raw, checked_rows(checkpoint(directory / "candidates.pt")))
    raw_index(raw, state.get("parents"))
    raw_index(raw, checked_rows(best_file))
    for best_key in ("baseline_best", "evolved_best"):
        if state.get(best_key):
            raw_index(raw, [state[best_key]["raw"].tolist()])

    def stop(number, record):
        if record is None:
            return Stop(number, None, None)
        key = record["hash"]
        return Stop(number, key, raw.get(key), record["fitness"], record["reach"])

    history, timeline = [], []
    running_best = None
    for number, row in sorted(ledger.items()):
        winner = row.get("best")
        history.append(stop(number, winner))
        # Strict improvement preserves the first design on tied fitness.
        for record in (row.get("evolved_best"), winner):
            if record is not None and (running_best is None or record["fitness"] > running_best["fitness"]):
                running_best = record
        if running_best is not None:
            timeline.append(stop(number, running_best))
    baseline = stop(history[-1].number, ledger[history[-1].number]["baseline"]["best"])
    available = [stop for stop in timeline if stop.raw is not None]
    return Run(slug, title, path, history, available, baseline, missing_timeline=len(timeline) - len(available))


def read_league(path, slug="league", title="League airframe policy · Aether"):
    timeline = []
    last_update = None
    for row in json_lines(path):
        update = row["update"]
        if last_update is not None and update <= last_update:
            # Appended runs restart at their initial mean, typically update zero.
            timeline.clear()
        last_update = update
        if row.get("mean_raw") is None:
            continue
        raw = np.asarray(row["mean_raw"], dtype=np.float32)
        if raw.shape != (studio.N_RAW,) or not np.isfinite(raw).all():
            raise ValueError(f"Invalid mean_raw at update {update} in {source_path(path)}")
        key = studio.design_hash(raw)[0]
        proposal = row.get("proposal") or {}
        passed = (proposal["passed"], proposal["submitted"]) if "passed" in proposal and "submitted" in proposal else None
        timeline.append(Stop(update, key, raw, studio.available_number(row.get("fitness_mean")),
                             population_best=studio.available_number(row.get("fitness_best")),
                             payoff=studio.available_number(row.get("mean_design_payoff")),
                             proposal=passed, sigma=studio.available_number(row.get("sigma_mean")),
                             layout=row.get("layout")))
    if not timeline:
        return None
    return Run(slug, title, path, timeline, timeline, league=True)


def propeller_outline(raw, catalogue):
    prop = studio.propeller(raw, catalogue)
    normal = np.array(prop["normal"])
    vertical = np.cross(normal, [0., 0., 1.])
    angle = 2 * np.pi * np.arange(PROPELLER_SAMPLES) / PROPELLER_SAMPLES
    return prop["origin"] + prop["diameter"] / 2 * (
        np.cos(angle)[:, None] * vertical + np.sin(angle)[:, None] * [0., 0., 1.]
    )


def fuselage_mesh(fuselage):
    points, _ = fuselage.mesh_body(tangential_resolution=studio.FUSELAGE_SAMPLES)
    rings = studio.world_coords(points).reshape(-1, studio.FUSELAGE_SAMPLES, 3)
    fractions = (np.arange(FUSELAGE_SUBDIVISIONS) / FUSELAGE_SUBDIVISIONS)[None, :, None, None]
    segments = rings[:-1, None] + fractions * (rings[1:] - rings[:-1])[:, None]
    points = np.concatenate((segments.reshape(-1, 3), rings[-1]))
    rows = np.arange(len(points)).reshape(-1, studio.FUSELAGE_SAMPLES)
    next_vertex = np.roll(rows, -1, axis=1)
    quads = np.stack((rows[:-1], next_vertex[:-1], next_vertex[1:], rows[1:]), axis=-1).reshape(-1, 4)
    return points, quads


@torch.no_grad()
def reconstruct(raw, catalogue):
    plane = studio.build_airplane(raw)
    wings = {}
    for wing in plane.wings:
        # Retain the renderer's AeroSandbox chord samples in their original order.
        # The static renderer welds vertices by coordinate, which loses correspondence.
        points, _ = wing.mesh_body(chordwise_resolution=studio.CHORD_SAMPLES - 1, mesh_tips=False,
                                   mesh_trailing_edge=False, mesh_symmetric=False)
        rings = studio.world_coords(points).reshape(-1, len(wing.xsecs), 3).transpose(1, 0, 2)
        leading_edges = np.stack([section.xyz_le for section in wing.xsecs])
        span_direction = leading_edges[-1] - leading_edges[0]
        fractions = (leading_edges - leading_edges[0]) @ span_direction / (span_direction @ span_direction)
        wings[wing.name] = (fractions, rings, wing.symmetric)
    mass = studio.mass_properties(torch.tensor(raw[None]), torch.tensor([-plane.xyz_ref[0]], dtype=torch.float32),
                                  catalogue)["mass"][0]
    area, span, _, _ = reference_values(raw.astype(float))
    sweep = float(raw[studio.FIELD_INDEX["wing_sweep"]])
    layout = studio.LAYOUTS[studio.layout_family(raw)[0]]
    return Airframe(layout, (span, area, span**2 / area, sweep, float(mass)), wings,
                    fuselage_mesh(plane.fuselages[0]), propeller_outline(raw, catalogue))


def split_spans(fractions, rings, count):
    """Insert samples on the existing skin while preserving every physical section."""
    grid = fractions.copy()
    for _ in range(ROOT_SUBDIVISIONS):
        grid = np.insert(grid, 1, (grid[0] + grid[1]) / 2)
    while len(grid) < count:
        widest = np.argmax(np.diff(grid))
        grid = np.insert(grid, widest + 1, (grid[widest] + grid[widest + 1]) / 2)
    return np.stack([np.interp(grid, fractions, column) for column in rings.reshape(len(rings), -1).T],
                    axis=1).reshape(count, -1, 3)


def wing_panels(count, chord, symmetric):
    ids = np.arange(count * chord).reshape(count, chord)
    panels = [np.stack((ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]), axis=-1).reshape(-1, 4)]
    half = chord // 2
    root, tip = ids[0], ids[-1]
    if not symmetric:
        panels.append(np.stack((root[half + 1:][::-1], root[:half], root[1:half + 1], root[half:-1][::-1]), axis=-1))
    panels.append(np.stack((tip[:half], tip[1:half + 1], tip[half:-1][::-1], tip[half + 1:][::-1]), axis=-1))
    panels.append(np.stack((ids[1:, 0], ids[1:, -1], ids[:-1, -1], ids[:-1, 0]), axis=-1))
    panels = np.concatenate(panels)
    if symmetric:
        panels = np.concatenate((panels, panels[:, ::-1] + ids.size))
    return panels


def make_scene(airframes):
    """Pack corresponding surfaces for every snapshot into the same vertex layout."""
    parts, panels, colors = [], [], []
    frames = {key: [] for key in airframes}
    offset = 0

    def add(name, quads, vertices):
        nonlocal offset
        color = PART_COLORS.get(name, PART_COLORS["fin"])
        size = len(next(iter(vertices.values())))
        parts.append({"first": offset, "size": size, "color": color,
                      "indices": quads[:, [0, 1, 3, 1, 2, 3]].ravel().tolist()})
        colors.extend([tuple(bytes.fromhex(color[1:]))] * len(quads))
        panels.append(quads + offset)
        for key, points in vertices.items():
            frames[key].append(points)
        offset += size

    names = sorted({name for model in airframes.values() for name in model.wings})
    for name in names:
        existing = [model.wings[name] for model in airframes.values() if name in model.wings]
        # Extra subdivisions keep depth ordering clean at wing/body intersections.
        count = max(9, *(len(fractions) for fractions, _, _ in existing)) + ROOT_SUBDIVISIONS
        _, example, symmetric = existing[0]
        vertices = {}
        for key, frame in airframes.items():
            if name in frame.wings:
                fractions, rings, _ = frame.wings[name]
                points = split_spans(fractions, rings, count).reshape(-1, 3)
            else:
                # A surface that appears/disappears grows from/collapses to its root.
                points = np.tile(example[0].mean(axis=0), (count * example.shape[1], 1))
            if symmetric:
                points = np.concatenate((points, points * [1., 1., -1.]))
            vertices[key] = points
        add(name, wing_panels(count, example.shape[1], symmetric), vertices)
    sample = next(iter(airframes.values()))
    add("fuselage", sample.fuselage[1], {key: frame.fuselage[0] for key, frame in airframes.items()})
    return Scene({key: np.concatenate((*points, airframes[key].propeller)) for key, points in frames.items()},
                 np.concatenate(panels), np.asarray(colors), parts, offset)


def viewport(points, box, fill=.92):
    bounds = np.concatenate(points) @ VIEW[:, :2]
    low, high = bounds.min(axis=0), bounds.max(axis=0)
    x, y, width, height = box
    return Viewport((low + high) / 2, (x + width / 2, y + height / 2),
                    float(fill * min(np.array([width, height]) / np.maximum(high - low, 1e-9))))


@cache
def typeface(size, bold):
    avenir = Path("/System/Library/Fonts/Avenir Next.ttc")
    if avenir.is_file():
        return ImageFont.truetype(str(avenir), size, index=2 if bold else 5)
    from matplotlib import get_data_path

    file = Path(get_data_path()) / "fonts/ttf" / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    return ImageFont.truetype(str(file), size)


class Slide:
    """Draw one composition to the PNG and SVG formats using shared coordinates."""

    def __init__(self, vector=False, resolution=1):
        self.resolution = resolution
        self.image = Image.new("RGB", (WIDTH * resolution, HEIGHT * resolution), BG)
        self.raster = ImageDraw.Draw(self.image)
        self.vector = [f'<rect width="{WIDTH}" height="{HEIGHT}" fill="{BG}"/>'] if vector else None

    def line(self, points, color=RULE, width=2):
        points = np.asarray(points)
        self.raster.line([tuple(xy) for xy in points * self.resolution], color, width * self.resolution)
        if self.vector is not None:
            values = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
            self.vector.append(f'<polyline points="{values}" fill="none" stroke="{color}" stroke-width="{width}"/>')

    def text(self, x, y, text, size, color=TEXT, bold=False, anchor="left"):
        anchor_svg, anchor_pil = {"left": ("start", "ls"), "center": ("middle", "ms"),
                                  "right": ("end", "rs")}[anchor]
        scale = self.resolution
        self.raster.text((x * scale, y * scale), text, font=typeface(size * scale, bold), fill=color, anchor=anchor_pil)
        if self.vector is not None:
            self.vector.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                               f'font-weight="{600 if bold else 500}" text-anchor="{anchor_svg}">'
                               f'{escape(text)}</text>')

    def comparison(self, x, y, before, after):
        size = 36
        self.text(x, y, before, size, bold=True)
        arrow = x + typeface(size, True).getlength(before) + 11
        self.line([(arrow, y - 12), (arrow + 23, y - 12)], TEXT, 2)
        self.line([(arrow + 16, y - 19), (arrow + 23, y - 12), (arrow + 16, y - 5)], TEXT, 2)
        self.text(arrow + 34, y, after, size, bold=True)

    def model(self, scene, vertices, view):
        xyz = vertices @ VIEW
        xy = (xyz[:, :2] - view.center) * [view.scale, -view.scale] + view.box_center
        face = vertices[scene.panels]
        normal = np.cross(face[:, 1] - face[:, 0], face[:, 3] - face[:, 0])
        # Tip quads can collapse to triangles. Use both triangle normals.
        normal += np.cross(face[:, 3] - face[:, 2], face[:, 1] - face[:, 2])
        magnitude = np.linalg.norm(normal, axis=1)
        valid = np.flatnonzero((normal @ CAMERA) > 1e-12)
        normal = normal[valid] / magnitude[valid, None]
        luminance = .39 + .58 * np.maximum(0, normal @ LIGHT)
        color = np.clip(scene.colors[valid] * luminance[:, None] + 17, 0, 255).astype(int)
        polygons = xy[scene.panels[valid]]
        depths = xyz[scene.panels[valid], 2].mean(axis=1)
        for i in np.argsort(depths, kind="stable"):
            poly = polygons[i]
            rgb = tuple(color[i])
            self.raster.polygon((poly * self.resolution).ravel().tolist(), fill=rgb)
            if self.vector is not None:
                stroke = "#%02x%02x%02x" % rgb
                coordinates = " ".join(f"{x:.2f},{y:.2f}" for x, y in poly)
                self.vector.append(f'<polygon points="{coordinates}" fill="{stroke}" stroke="{stroke}" '
                                   'stroke-width=".45" stroke-linejoin="round"/>')
        ring = xy[scene.prop_start:]
        self.line(np.vstack((ring, ring[:1])), NEUTRAL)

    def save(self, stem):
        self.image.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS).save(stem.with_suffix(".png"))
        if self.vector is not None:
            svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
                   f'viewBox="0 0 {WIDTH} {HEIGHT}" font-family="Avenir Next, Arial, sans-serif">\n'
                   + "\n".join(self.vector) + "\n</svg>\n")
            stem.with_suffix(".svg").write_text(svg, encoding="utf-8")


def percent(value):
    return "—" if value is None else f"{value:.1%}"


def fitness(value):
    return "—" if value is None else f"{value:.3f}".replace("-", "−")


def difference(value, digits):
    # Suppress negative zero at the displayed precision.
    rounded = round(value, digits)
    return (f"{rounded:+.{digits}f}" if rounded else f"{0:.{digits}f}").replace("-", "−")


def parameter(value, unit, digits):
    return f"{value:.{digits}f}{unit}"


def header(slide, title, subtitle):
    slide.text(80, 111, title, 60, bold=True)
    slide.text(80, 170, subtitle, 32, NEUTRAL)
    slide.line([(80, 208), (1840, 208)])


def telemetry(run, stop):
    if run.league:
        return [("Population mean", fitness(stop.fitness)), ("Population best", fitness(stop.population_best))]
    return [("Fitness", fitness(stop.fitness)), ("Reach", percent(stop.reach))]


def hero_title(run, before, after):
    if run.league:
        return "The fixed-wing’s mean design during league training"
    name = "tailless design" if run.slug == "tailless" else "evolved design"
    if after.reach > before.reach:
        return f"The {name} reached the marker more often"
    if after.reach == before.reach:
        return f"The {name} matched the baseline’s reach rate"
    return f"The {name} reached the marker less often"


def render_hero(out, run, before, after, scene, models):
    title = hero_title(run, before, after)
    slide = Slide(vector=True, resolution=2)
    subtitle = f"{run.title}  /  " + ("Logged policy means" if run.league else "Matched search starts")
    header(slide, title, subtitle)
    slide.line([(960, 246), (960, 742)])
    boxes = [(80, 337, 840, 396), (1000, 337, 840, 396)]
    shared = viewport([scene.frames[before.key], scene.frames[after.key]], boxes[0], fill=.88)
    for index, (stop, box) in enumerate(zip((before, after), boxes, strict=True)):
        x, y, width, height = box
        if run.league:
            label = f"Update {stop.number}"
        else:
            label = "Before  /  Best bank baseline" if index == 0 else f"After  /  Evolved best · Generation {stop.number}"
        slide.text(x, 268, label, 35, BLUE if index else TEXT, bold=True)
        data = telemetry(run, stop)
        slide.text(x, 316, "   ·   ".join(f"{label} {value}" for label, value in data), 29, NEUTRAL)
        slide.model(scene, scene.frames[stop.key], Viewport(shared.center, (x + width / 2, y + height / 2),
                                                          shared.scale))
    slide.text(960, 769, "Same scale and camera", 28, NEUTRAL, anchor="center")
    slide.line([(80, 797), (1840, 797)])
    for i, ((label, unit, digits), a, b) in enumerate(zip(PARAMETERS, models[before.key].metrics,
                                                        models[after.key].metrics, strict=True)):
        x = 80 + 354 * i
        slide.text(x, 850, label, 30, NEUTRAL)
        slide.comparison(x, 912, f"{a:.{digits}f}", parameter(b, unit, digits))
        slide.text(x, 966, difference(b - a, digits) + unit, 32, BLUE)
    footer = "Population scores describe samples drawn before each update." if run.league else (
        "Fitness = reach rate − own-crash rate."
    )
    slide.text(80, 1035, footer + " Mass is estimated. Deltas use unrounded values.", 28, NEUTRAL)
    slide.save(out / "hero")
    return title


def render_strips(out, run, scene):
    per_page = 12
    total_pages = math.ceil(len(run.history) / per_page)
    points = [scene.frames[stop.key] for stop in run.history if stop.key in scene.frames]
    if not points:
        return []
    x0, gap, width = 80, 25, 421
    strip_view = viewport(points, (0, 0, width, 152), fill=.92)
    title = "The league’s mean airframe at each update" if run.league else (
        "The best new fixed-wing designs by generation"
    )
    slides = []
    for page, first in enumerate(range(0, len(run.history), per_page), 1):
        stops = run.history[first:first + per_page]
        slide = Slide(vector=True, resolution=2)
        kind = "Update" if run.league else "Generation"
        scope = f"{kind}s {stops[0].number}–{stops[-1].number}" if len(stops) > 1 else f"{kind} {stops[0].number}"
        header(slide, title, f"{run.title}  /  {scope}")
        for index, stop in enumerate(stops):
            row, col = divmod(index, 4)
            x, y = x0 + col * (width + gap), 250 + 247 * row
            slide.text(x, y + 26, f"{kind} {stop.number}", 33, bold=True)
            if stop.key in scene.frames:
                slide.model(scene, scene.frames[stop.key], Viewport(strip_view.center, (x + width / 2, y + 120),
                                                                  strip_view.scale))
            else:
                reason = "Raw geometry unavailable" if stop.key else "No new design passed"
                slide.text(x, y + 113, reason, 28, NEUTRAL)
            if stop.key:
                description = f"Population mean {fitness(stop.fitness)}" if run.league else (
                    f"Fitness {fitness(stop.fitness)}   ·   Reach {percent(stop.reach)}"
                )
                slide.text(x, y + 223, description, 28, NEUTRAL)
            slide.line([(x, y + 235), (x + width, y + 235)])
        footer = "Shared scale  /  Logged policy means" if run.league else (
            "Shared scale  /  Fitness = reach rate − own-crash rate"
        )
        slide.text(80, 1035, footer, 28, NEUTRAL)
        if total_pages > 1:
            slide.text(1840, 1035, f"{page} / {total_pages}", 28, NEUTRAL, anchor="right")
        stem = "generations" if page == 1 else f"generations-{page:02d}"
        slide.save(out / stem)
        scored = [stop for stop in stops if stop.fitness is not None]
        if run.league:
            takeaway = "Each small multiple shows the logged mean design over this part of league training."
        elif len(scored) > 1:
            best = max(scored, key=lambda stop: stop.fitness)
            takeaway = (f"The highest new fitness on this slide was {fitness(best.fitness)}, first recorded "
                        f"at generation {best.number}.")
        elif scored:
            winner = scored[0]
            takeaway = (f"The generation {winner.number} winner scored {fitness(winner.fitness)} fitness "
                        f"with {percent(winner.reach)} reach.")
        else:
            takeaway = "The saved generations on this slide had no scored new proposals."
        slides.append((stem, scope, takeaway))
    return slides


def animation_title(run):
    return "The league tracks the fixed-wing’s mean design" if run.league else (
        "The fixed-wing morphs through its best designs"
    )


def smoothstep(amount):
    return amount * amount * (3 - 2 * amount)


def draw_frame(run, scene, models, view, positions, record, progress):
    slide = Slide()
    subtitle = "Logged policy means" if run.league else "Running best by search fitness"
    header(slide, animation_title(run), f"{run.title}  /  {subtitle}")
    slide.model(scene, positions, view)
    slide.line([(1370, 245), (1370, 962)])
    kind = "Update" if run.league else "Generation"
    slide.text(1420, 295, f"{kind} {record.number}", 49, bold=True)
    slide.text(1420, 343, models[record.key].layout, 33, BLUE)
    for i, (label, value) in enumerate(telemetry(run, record)):
        y = 414 + i * 56
        slide.text(1420, y, label, 32, NEUTRAL)
        slide.text(1840, y, value, 38, bold=True, anchor="right")
    slide.line([(1420, 508), (1840, 508)])
    for i, ((label, unit, digits), value) in enumerate(zip(PARAMETERS, models[record.key].metrics, strict=True)):
        y = 571 + i * 64
        slide.text(1420, y, label, 30, NEUTRAL)
        slide.text(1840, y, parameter(value, unit, digits), 34, bold=True, anchor="right")
    slide.line([(80, 956), (1318, 956)], RULE, 4)
    if progress:
        slide.line([(80, 956), (80 + 1238 * progress, 956)], BLUE, 4)
    footer = "Geometry interpolated between snapshots. Population scores are from the samples before each update."
    if not run.league:
        footer = "Geometry interpolated between snapshots. Fitness = reach rate − own-crash rate. Mass is estimated."
    slide.text(80, 1035, footer, 28, NEUTRAL)
    return slide.image


def animation_frames(run, scene, models):
    stops = run.timeline
    keys = dict.fromkeys(stop.key for stop in stops)
    view = viewport([scene.frames[key] for key in keys], (100, 261, 1220, 630), fill=.93)
    start = draw_frame(run, scene, models, view, scene.frames[stops[0].key], stops[0], 0.)
    for _ in range(START_HOLD):
        yield start
    for i, (left, right) in enumerate(zip(stops, stops[1:])):
        a, b = scene.frames[left.key], scene.frames[right.key]
        for frame in range(FRAMES_PER_STOP):
            fraction = frame / FRAMES_PER_STOP
            blend = smoothstep(fraction)
            points = a if left.key == right.key else a + (b - a) * blend
            record = left if fraction < .5 else right
            yield draw_frame(run, scene, models, view, points, record, (i + fraction) / (len(stops) - 1))
    end = draw_frame(run, scene, models, view, scene.frames[stops[-1].key], stops[-1], 1.)
    for _ in range(END_HOLD):
        yield end


def write_gif(path, frames):
    from PIL import GifImagePlugin

    # Write each adaptive palette as it arrives so long live runs stay bounded in memory.
    with path.open("wb") as stream:
        elapsed = 0
        for index, (_, hold) in enumerate(groupby(frames, key=id)):
            frame = next(hold)
            count = 1 + sum(1 for _ in hold)
            indexed = frame.quantize(colors=256)
            if not index:
                header_data, _ = GifImagePlugin.getheader(indexed, info={"loop": 0})
                stream.writelines(header_data)
            duration = 10 * (round((elapsed + count) * 100 / FPS) - round(elapsed * 100 / FPS))
            stream.writelines(GifImagePlugin.getdata(indexed, duration=duration, include_color_table=bool(index)))
            elapsed += count
        stream.write(b";")


def video_command(ffmpeg, path, size):
    width, height = size
    return [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{width}x{height}", "-framerate", str(FPS), "-i", "pipe:0",
            "-an", "-c:v", "libx264", "-threads", "2", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]


def write_video(path, frames, ffmpeg):
    if not ffmpeg:
        write_gif(path, frames)
        return
    with subprocess.Popen(video_command(ffmpeg, path, (WIDTH, HEIGHT)), stdin=subprocess.PIPE) as encoder:
        try:
            for frame in frames:
                encoder.stdin.write(frame.tobytes())
        finally:
            encoder.stdin.close()
        if encoder.wait():
            raise ValueError(f"ffmpeg failed to write {path.name}")


def write_player(path, run, scene, models):
    library = (studio.THREE / "build/three.module.js").read_text(encoding="utf-8")
    controls = (studio.THREE / "examples/jsm/controls/OrbitControls.js").read_text(encoding="utf-8")
    # Both vendored modules share one inline module scope, as in airframe_render.
    controls = controls.split("from 'three';", 1)[1].replace("export { OrbitControls };", "return OrbitControls;")
    keys = dict.fromkeys(stop.key for stop in run.timeline)
    data = {
        "title": animation_title(run),
        "subtitle": run.title + ("  /  Logged policy means" if run.league else "  /  Running best by search fitness"),
        "kind": "Update" if run.league else "Generation",
        "note": "Population scores describe the samples before each update." if run.league else (
            "Fitness = reach rate − own-crash rate."
        ),
        "source": source_path(run.source if run.league else run.source / "generations.jsonl"),
        "camera": CAMERA.tolist(),
        "secondsPerStop": FRAMES_PER_STOP / FPS,
        "parts": scene.parts,
        "propStart": scene.prop_start,
        "frames": {key: scene.frames[key].round(5).ravel().tolist() for key in keys},
        "stops": [{
            "number": stop.number,
            "key": stop.key,
            "layout": models[stop.key].layout,
            "metrics": telemetry(run, stop) + [(label, parameter(value, unit, digits))
                                                for (label, unit, digits), value in zip(PARAMETERS,
                                                                                    models[stop.key].metrics,
                                                                                    strict=True)],
        } for stop in run.timeline],
    }
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    license_text = studio.PAGE[:studio.PAGE.index("<html")]
    page = PLAYER.replace("/*THREE*/", library).replace("/*CONTROLS*/", controls).replace("/*DATA*/", payload)
    path.write_text(license_text + page, encoding="utf-8")


PLAYER = r'''<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Airframe morph · Airleague</title>
<style>
:root {
  color-scheme: dark; --bg: #0f1115; --text: #e8e6e1; --blue: #4aa3ff;
  --muted: #8a8f98; --rule: #2b3039;
  font: 500 clamp(16px, 1.46vw, 28px)/1.35 "Avenir Next", "Trebuchet MS", sans-serif;
  color: var(--text); background: var(--bg);
}
* { box-sizing: border-box; }
body { margin: 0 auto; max-width: 1920px; padding: clamp(20px, 4vw, 76px) clamp(20px, 4vw, 80px) 24px; }
h1, h2, p, dl, dd { margin: 0; }
header { padding-bottom: .92rem; border-bottom: 1px solid var(--rule); }
h1 { font-size: clamp(1.7rem, 3.2vw, 60px); font-weight: 600; letter-spacing: -.045em; line-height: 1.08; }
#subtitle { margin-top: .55rem; color: var(--muted); }
main { display: grid; grid-template-columns: minmax(0, 1fr) minmax(255px, 26%); margin-top: 1.28rem; }
.stage { min-width: 0; padding-right: 1.4rem; }
#viewport { position: relative; width: 100%; height: clamp(280px, 55vh, 660px); }
#viewport canvas { display: block; width: 100%; height: 100%; cursor: grab; touch-action: none; }
#viewport canvas:active { cursor: grabbing; }
#status { position: absolute; inset: auto .25rem .15rem; color: var(--muted); pointer-events: none; font-size: .9rem; }
#controlbar {
  display: grid; grid-template-columns: auto minmax(40px, 1fr) auto;
  align-items: center; gap: .8rem; padding: .75rem 0; border-top: 1px solid var(--rule);
}
button {
  font: inherit; font-weight: 600; color: var(--text); background: var(--bg);
  border: 1px solid var(--muted); padding: .27rem .72rem; min-height: 2.15rem; cursor: pointer; border-radius: .2rem;
}
#play { min-width: 5.15em; border-color: var(--blue); }
button:hover:not(:disabled) { background: #1a2330; }
button:disabled { opacity: .45; cursor: default; }
#scrub { width: 100%; accent-color: var(--blue); min-height: 2rem; margin: 0; cursor: pointer; }
#scrub:disabled { cursor: default; }
#steps { display: flex; gap: .25rem; }
:focus-visible { outline: 2px solid var(--blue); outline-offset: 4px; }
aside { border-left: 1px solid var(--rule); padding: 0 0 .6rem 1.3rem; }
h2 { font-size: clamp(1.65rem, 2.65vw, 49px); font-weight: 600; line-height: 1; letter-spacing: -.035em; }
#layout { margin-top: .3rem; color: var(--blue); }
#metrics { margin-top: 1.15rem; font-variant-numeric: tabular-nums; }
#metrics div { display: flex; gap: .5rem; align-items: baseline; justify-content: space-between; padding: .24rem 0; }
#metrics div:nth-child(3) { border-top: 1px solid var(--rule); margin-top: .45rem; padding-top: .6rem; }
dt { color: var(--muted); }
dd { font-weight: 600; white-space: nowrap; }
footer { color: var(--muted); border-top: 1px solid var(--rule); margin-top: .5rem; padding: .7rem 0; font-size: .9rem; }
#source { margin-top: .35rem; overflow-wrap: anywhere; }
#error { color: #ff5c5c; }
@media (max-width: 720px) {
  main { grid-template-columns: 1fr; }
  .stage { padding-right: 0; }
  aside { border-left: 0; border-top: 1px solid var(--rule); padding: .8rem 0; }
  #viewport { height: min(47vh, 380px); }
}
</style>
</head>
<body>
<header><h1 id="title"></h1><p id="subtitle"></p></header>
<main>
  <section class="stage" aria-label="Airframe morph">
    <div id="viewport"><p id="status"></p><p id="error" role="alert" hidden></p></div>
    <div id="controlbar">
      <button id="play" type="button">Play</button>
      <input id="scrub" type="range" min="0" step="0.001" value="0" aria-label="Scrub design timeline">
      <div id="steps" aria-label="Recorded snapshots" role="group">
        <button id="prev" type="button" aria-label="Previous snapshot">‹</button>
        <button id="next" type="button" aria-label="Next snapshot">›</button>
      </div>
    </div>
  </section>
  <aside aria-label="Recorded snapshot measurements">
    <h2 id="snapshot"></h2>
    <p id="layout"></p>
    <dl id="metrics"></dl>
  </aside>
</main>
<footer>
  <p id="note"></p>
  <p id="source"></p>
</footer>
<noscript>Enable JavaScript to play or scrub the morph.</noscript>
<script type="application/json" id="morph-data">/*DATA*/</script>
<script type="module">
/*THREE*/
const MorphOrbitControls = (() => {
/*CONTROLS*/
})();
const data = JSON.parse(document.getElementById("morph-data").textContent);
const $ = id => document.getElementById(id);
$("title").textContent = data.title;
$("subtitle").textContent = data.subtitle;
$("note").textContent = data.note + " Mass is an AeroDeck estimate.";
$("source").textContent = data.source;
const entries = data.stops[0].metrics.map(([label]) => {
  const row = document.createElement("div");
  const dt = document.createElement("dt");
  const dd = document.createElement("dd");
  dt.textContent = label;
  row.append(dt, dd);
  $("metrics").append(row);
  return dd;
});
let lastLabel;
function annotate(index, between) {
  const stop = data.stops[index];
  const label = `${data.kind} ${stop.number}`;
  if (lastLabel !== label) {
    $("snapshot").textContent = label;
    $("layout").textContent = stop.layout;
    stop.metrics.forEach(([, value], i) => entries[i].textContent = value);
    $("scrub").setAttribute("aria-valuetext", label);
    lastLabel = label;
  }
  const motion = data.stops.length === 1 ? "Single recorded snapshot" :
    between ? "Interpolated geometry · data from the labeled snapshot" : "Drag to orbit · Scroll to zoom";
  if ($("status").textContent !== motion) $("status").textContent = motion;
}
annotate(0, false);

try {
  const host = $("viewport");
  const renderer = new WebGLRenderer({alpha: true, antialias: true});
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.domElement.setAttribute("aria-label", "3D airframe");
  host.prepend(renderer.domElement);
  const scene = new Scene();
  scene.add(new HemisphereLight(0xe8f3ff, 0x596879, 1.8));
  const lamp = new DirectionalLight(0xf1f7ff, 2.05);
  lamp.position.set(-.7, 1, .45);
  scene.add(lamp);

  const frames = Object.fromEntries(Object.entries(data.frames).map(([key, values]) => [key, Float32Array.from(values)]));
  const bounds = new Box3();
  const vertex = new Vector3();
  for (const geometry of Object.values(frames)) {
    for (let i = 0; i < geometry.length; i += 3) bounds.expandByPoint(vertex.fromArray(geometry, i));
  }
  const center = bounds.getCenter(new Vector3());
  const extent = bounds.getSize(new Vector3()).length();
  const camera = new OrthographicCamera(-1, 1, 1, -1, .01, 100);
  const viewpoint = new Vector3().fromArray(data.camera);
  camera.position.copy(center).addScaledVector(viewpoint, Math.max(5, 2 * extent));
  const right = new Vector3(0, 1, 0).cross(viewpoint).normalize();
  const up = viewpoint.clone().cross(right);
  let width = 0, height = 0;
  for (const geometry of Object.values(frames)) {
    for (let i = 0; i < geometry.length; i += 3) {
      vertex.fromArray(geometry, i).sub(center);
      width = Math.max(width, 2 * Math.abs(vertex.dot(right)));
      height = Math.max(height, 2 * Math.abs(vertex.dot(up)));
    }
  }
  const controls = new MorphOrbitControls(camera, renderer.domElement);
  controls.target.copy(center);
  controls.enablePan = false;
  controls.minZoom = .45;
  controls.maxZoom = 4;
  controls.update();

  const surfaces = data.parts.map(part => {
    const mesh = new BufferGeometry();
    const position = new BufferAttribute(new Float32Array(part.size * 3), 3).setUsage(DynamicDrawUsage);
    mesh.setAttribute("position", position);
    mesh.setIndex(part.indices);
    const material = new MeshStandardMaterial({color: part.color, side: DoubleSide, roughness: .76});
    const object = new Mesh(mesh, material);
    object.frustumCulled = false;
    scene.add(object);
    return {geometry: mesh, position, offset: part.first * 3};
  });
  const prop = new BufferGeometry();
  const ring = new BufferAttribute(new Float32Array(frames[data.stops[0].key].length - data.propStart * 3), 3);
  ring.setUsage(DynamicDrawUsage);
  prop.setAttribute("position", ring);
  const loop = new LineLoop(prop, new LineBasicMaterial({color: 0x8a8f98}));
  loop.frustumCulled = false;
  scene.add(loop);

  const range = $("scrub");
  const play = $("play");
  const prev = $("prev");
  const next = $("next");
  const last = data.stops.length - 1;
  range.max = last;
  play.disabled = range.disabled = last === 0;
  let progress = 0;
  let request = null;
  let lastTime;
  function render() { renderer.render(scene, camera); }
  function resize() {
    const w = host.clientWidth;
    const h = host.clientHeight;
    if (!w || !h) return;
    const aspect = w / h;
    const half = Math.max(height, width / aspect) / 1.82;
    renderer.setSize(w, h, false);
    camera.left = -half * aspect;
    camera.right = half * aspect;
    camera.top = half;
    camera.bottom = -half;
    camera.updateProjectionMatrix();
    render();
  }
  function place(attribute, offset, a, b, amount) {
    const target = attribute.array;
    for (let i = 0; i < target.length; i++) {
      const start = a[i + offset];
      target[i] = start + (b[i + offset] - start) * amount;
    }
    attribute.needsUpdate = true;
  }
  function draw(value) {
    progress = value;
    range.value = value;
    const i = Math.floor(value);
    const j = Math.min(i + 1, last);
    const fraction = value - i;
    const blend = fraction * fraction * (3 - 2 * fraction);
    const left = data.stops[i];
    const rightStop = data.stops[j];
    const a = frames[left.key];
    const b = frames[rightStop.key];
    for (const shape of surfaces) {
      place(shape.position, shape.offset, a, b, blend);
      shape.geometry.computeVertexNormals();
    }
    place(ring, data.propStart * 3, a, b, blend);
    annotate(fraction < .5 ? i : j, fraction > 0 && left.key !== rightStop.key);
    prev.disabled = value === 0;
    next.disabled = value === last;
    render();
  }
  function pause() {
    if (request !== null) cancelAnimationFrame(request);
    request = null;
    play.textContent = "Play";
  }
  function advance(time) {
    const elapsed = lastTime === undefined ? 0 : (time - lastTime) / 1000;
    lastTime = time;
    draw(Math.min(last, progress + elapsed / data.secondsPerStop));
    if (progress === last) pause();
    else request = requestAnimationFrame(advance);
  }
  play.addEventListener("click", () => {
    if (request !== null) return pause();
    if (progress === last) draw(0);
    play.textContent = "Pause";
    lastTime = undefined;
    request = requestAnimationFrame(advance);
  });
  range.addEventListener("input", () => { pause(); draw(Number(range.value)); });
  prev.addEventListener("click", () => { pause(); draw(Math.max(0, Math.ceil(progress) - 1)); });
  next.addEventListener("click", () => { pause(); draw(Math.min(last, Math.floor(progress) + 1)); });
  controls.addEventListener("change", render);
  new ResizeObserver(resize).observe(host);
  resize();
  draw(0);
  document.documentElement.dataset.render = "ready";
} catch (error) {
  $("error").hidden = false;
  $("error").textContent = "The 3D view requires WebGL. Open the accompanying video to see the morph.";
  document.documentElement.dataset.render = "error";
  console.error(error);
}
</script>
</body>
</html>
'''


def render_run(out, run, ffmpeg, cache_models):
    records = run.history + run.timeline + ([run.baseline] if run.baseline is not None else [])
    raw = {record.key: record.raw for record in records if record.raw is not None}
    if not raw:
        return None
    models = {key: cache_models(key, values) for key, values in raw.items()}
    scene = make_scene(models)
    hero = None
    prefix = run.slug + "/"
    entries = []
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".morph-", dir=out) as directory:
        temporary = Path(directory)
        if run.timeline:
            media = "morph.mp4" if ffmpeg else "morph.gif"
            write_player(temporary / "morph.html", run, scene, models)
            first, last = run.timeline[0], run.timeline[-1]
            if run.league:
                takeaway = f"The mean airframe is shown from logged update {first.number} through {last.number}."
                if len(run.timeline) == 1:
                    takeaway = f"The saved log exposes one mean airframe, at update {first.number}."
            else:
                takeaway = (f"The running-best airframe goes from {fitness(first.fitness)} to "
                            f"{fitness(last.fitness)} fitness across generations {first.number}–{last.number}.")
            entries.append((f"[Video]({prefix}{media}) · [3D player]({prefix}morph.html)", takeaway))
            before = first if run.league and len(run.timeline) > 1 else run.baseline
            if before is not None and before.raw is not None:
                # Credit the generation that first recorded the final running-best score.
                after = last if run.league else next(stop for stop in run.timeline
                                                     if stop.key == last.key and stop.fitness == last.fitness)
                hero = render_hero(temporary, run, before, after, scene, models)
                if run.league:
                    takeaway = (f"The shared-scale pair compares recorded mean geometry at updates "
                                f"{before.number} and {after.number}.")
                else:
                    takeaway = (f"The evolved design reached in {percent(after.reach)} of matched search games "
                                f"versus {percent(before.reach)} for the best bank baseline.")
                entries.append((f"[Hero PNG]({prefix}hero.png) · [SVG]({prefix}hero.svg)", takeaway))
        for stem, scope, takeaway in render_strips(temporary, run, scene):
            entries.append((f"[{scope} PNG]({prefix}{stem}.png) · [SVG]({prefix}{stem}.svg)", takeaway))
        if run.timeline:
            print(f"Encoding {run.title}", flush=True)
            write_video(temporary / media, animation_frames(run, scene, models), ffmpeg)
        written = {file.name for file in temporary.iterdir()}
        for file in temporary.iterdir():
            file.replace(out / file.name)
    for pattern in ("morph.*", "hero.*", "generations*.png", "generations*.svg"):
        for old in out.glob(pattern):
            if old.name not in written:
                old.unlink()
    return entries, hero


def link(path, directory, label):
    return f"[{label}]({os.path.relpath(path, directory)})"


def write_readme(out, runs, summaries, league_log):
    lines = ["# Airframe morphing figures", "", "Regenerate from the repository root with "
             "`uv run --no-sync python -m sim.tools.airframe_morph`. The script uses the locally saved run data, "
             "AeroDeck geometry dependencies and vendored three.js. It exports MP4 with ffmpeg or GIF when ffmpeg "
             "is unavailable. The 3D players open offline in a WebGL browser.", "",
             "## Default pitch figure", ""]
    if "tailless" in summaries and summaries["tailless"][1]:
        lines.append("Use the [tailless hero PNG](tailless/hero.png) or [SVG](tailless/hero.svg) for the pitch.")
    else:
        lines.append("The tailless hero is pending saved baseline and evolved geometry.")
    lines += ["", "Co-design scores are from the matched search starts used to select the designs. The main-wing "
             "parameters come from the raw design vectors. Area is trapezoidal planform area, aspect ratio is "
             "span squared divided by area, and sweep is the main-wing leading-edge angle. Mass is the AeroDeck "
             "all-up estimate. " + " · ".join(link(path, out, label) for path, label in (
                 (ROOT / "train/codesign/evaluation.py", "Search scores"),
                 (ROOT / "aerodeck/grammar/geometry.py", "Geometry"),
                 (ROOT / "aerodeck/analytic/mass.py", "Mass model"),
                 (ROOT / "sim/tools/airframe_render.py", "Mesh renderer"),
             )), ""]
    for run in runs:
        lines.extend([f"## {run.title}", ""])
        summary = summaries.get(run.slug)
        if summary is None:
            lines.extend(["Waiting for saved raw design vectors.", ""])
            continue
        if run.league:
            sources = link(run.source, out, "Airframe policy log") + " · " + link(
                ROOT / "train/league/airframe.py", out, "Fitness fields")
            if run.source.resolve() == AETHER_SNAPSHOT:
                sources += " · " + link(LEAGUE_LOG.with_name("training.log"), out, "Aether training log")
        else:
            names = (("generations.jsonl", "Generation ledger"), ("state.pt", "Search state"),
                     ("best.pt", "Best-design checkpoint"), ("truth", "Per-generation candidate checkpoints"))
            files = [(run.source / name, label) for name, label in names if (run.source / name).exists()]
            checksum, _ = source_bank()
            if checksum and checkpoint(run.source / "state.pt").get("metadata", {}).get("sha256", {}).get("bank") == checksum:
                files.append((DEFAULT_BANK, "Input bank"))
            sources = " · ".join(link(path, out, label) for path, label in files)
        lines += ["| Figure | Takeaway | Data sources |", "| --- | --- | --- |"]
        for figure, takeaway in summary[0]:
            lines.append(f"| {figure} | {takeaway} | {sources} |")
        lines.append("")
        if run.missing_timeline:
            lines += [f"The running-best morph omits {run.missing_timeline} generations whose raw vectors are unavailable.", ""]
        if run.league:
            lines += ["The geometry is the policy mean after each update. Population fitness is logged for the "
                      "samples drawn before the update. The log has no per-mean reach rate. "
                      + link(ROOT / "train/league/__main__.py", out, "Logging order"), ""]
            if run.source.resolve() == AETHER_SNAPSHOT:
                lines += ["This snapshot came from `aether:~/airleague-league/runs/league-af/airframe.jsonl`. "
                          "Regeneration prefers the live local pull when it contains a usable snapshot.", ""]
    if not any(run.league for run in runs):
        lines += ["## League airframe policy", "", f"Waiting for usable records in `{source_path(league_log)}`. "
                  "The league outputs regenerate as soon as the log has a `mean_raw` snapshot.", ""]
    lines += ["The animations interpolate corresponding vertices between reconstructed airframes and carry "
              "the running best forward on tied search scores. The co-design small multiples show the best "
              "new eligible proposal per generation. Each visual uses a shared scale across its designs.", ""]
    (out / "README.md").write_text("\n".join(lines), encoding="utf-8")


MORPH_STEPS = 12  # OPEN: frames between logged rows at 24 fps.
MORPH_SINGLE = (1280, 720)
MORPH_TILE = (480, 432)
# Match the orthographic hero camera, key direction and materials in airframe_render.VIEWER.
MORPH_CAMERA = np.array([-1.26, 1.39, 1.68])
MORPH_CAMERA /= np.linalg.norm(MORPH_CAMERA)
MORPH_RIGHT = np.cross([0., 1., 0.], MORPH_CAMERA)
MORPH_RIGHT /= np.linalg.norm(MORPH_RIGHT)
MORPH_VIEW = np.stack((MORPH_RIGHT, np.cross(MORPH_CAMERA, MORPH_RIGHT), MORPH_CAMERA), axis=1)
MORPH_LIGHT = np.array([-2.5, 6., 3.5])
MORPH_LIGHT /= np.linalg.norm(MORPH_LIGHT)
MORPH_COLORS = {name: tuple(bytes.fromhex(code)) for name, code in (
    ("wing", "e1d9c6"), ("tail", "73a99e"), ("fin", "73a99e"),
    ("fuselage", "b2c7c8"), ("control", "c56c3d"),
)}
MORPH_CONTINUOUS = np.array([field.kind == "continuous" for field in DESIGN_SPEC])
MORPH_DISCRETE = [studio.FIELD_INDEX[name] for name in ("fin_count", "fin_mount", "prop", "pusher")]
MORPH_AMPLIFY = np.array([
    field.kind == "continuous" and (
        field.group in {"main", "second", "vertical", "controls", "fuselage", "airfoils"}
        or field.name in {"thrust_angle", "thrust_offset"}
    ) for field in DESIGN_SPEC
])
MORPH_LOWER, MORPH_UPPER = np.array([field.bounds for field in DESIGN_SPEC])[MORPH_AMPLIFY].T


@dataclass
class MorphSample:
    raw: np.ndarray
    record: Stop
    target: Stop
    blend: float = 0.
    alternate: np.ndarray | None = None
    clipped: bool = False

    def vectors(self):
        return (self.raw,) if self.alternate is None else (self.raw, self.alternate)


@dataclass
class MorphTrack:
    run: Run
    samples: list[MorphSample]
    low: np.ndarray
    high: np.ndarray


def read_morph_source(path):
    codesign = path.is_dir()
    name = path.name if codesign else path.stem
    if not codesign and name == "airframe":
        name = path.resolve().parent.name
    if codesign:
        run = read_codesign(path, name, name)
        if run and run.missing_timeline:
            print(f"{name}: raw vectors unavailable for {run.missing_timeline} generations. "
                  "Using the recoverable checkpoints.", flush=True)
        elif run and not run.timeline and run.baseline and run.baseline.raw is not None:
            run.timeline = [run.baseline]
            run.title += " · Bank baseline"
    else:
        run = read_league(path, name, name)
    if not run or not run.timeline:
        raise ValueError(f"No usable raw airframe snapshots in {source_path(path)}")
    return run


def raw_morph_samples(run, steps, exaggerate):
    stops = run.timeline
    anchor = stops[0].raw[MORPH_AMPLIFY].astype(float)

    def amplify(raw):
        if exaggerate == 1:
            return raw, False
        values = raw[MORPH_AMPLIFY]
        expanded = anchor + exaggerate * (values - anchor)
        # Preserve exact logged endpoints within float32 roundoff.
        lower = np.minimum(MORPH_LOWER, values)
        upper = np.maximum(MORPH_UPPER, values)
        bounded = expanded.clip(lower, upper)
        raw = raw.copy()
        raw[MORPH_AMPLIFY] = bounded
        return raw, bool(np.any(bounded != expanded))

    for left, right in zip(stops, stops[1:]):
        raw, clipped = amplify(left.raw)
        yield MorphSample(raw, left, left, clipped=clipped)
        a, b = left.raw.astype(float), right.raw.astype(float)
        delta = b - a
        switches = np.any(delta[MORPH_DISCRETE] != 0)
        for phase in range(1, steps):
            blend = smoothstep(phase / steps)
            raw = a + delta * blend
            raw[~MORPH_CONTINUOUS] = (a if blend < .5 else b)[~MORPH_CONTINUOUS]
            raw, clipped = amplify(raw)
            alternate = None
            if switches:
                # Both images use the same continuous geometry. Cross-fade the
                # catalogue choices without choosing intermediate part indices.
                alternate = raw.copy()
                raw[MORPH_DISCRETE] = a[MORPH_DISCRETE]
                alternate[MORPH_DISCRETE] = b[MORPH_DISCRETE]
            yield MorphSample(raw, left, right, blend, alternate, clipped)
    raw, clipped = amplify(stops[-1].raw)
    yield MorphSample(raw, stops[-1], stops[-1], clipped=clipped)


def morph_geometry(raw, catalogue):
    plane = studio.build_airplane(raw)
    meshes = [studio.wing_data(wing) for wing in plane.wings]
    for fuselage in plane.fuselages:
        points, quads = fuselage.mesh_body(tangential_resolution=studio.FUSELAGE_SAMPLES)
        meshes.append(studio.mesh_data(points, quads, np.full(len(quads), "fuselage")))
    return meshes, propeller_outline(raw, catalogue)


def prepare_morph(run, steps, exaggerate, catalogue):
    samples = list(raw_morph_samples(run, steps, exaggerate))
    low = np.full(2, np.inf)
    high = -low
    measured = set()
    for sample in samples:
        for raw in sample.vectors():
            key = studio.design_hash(raw)[0]
            if key in measured:
                continue
            measured.add(key)
            meshes, prop = morph_geometry(raw, catalogue)
            for points in [*(mesh["positions"] for mesh in meshes), prop]:
                projected = np.asarray(points).reshape(-1, 3) @ MORPH_VIEW[:, :2]
                low = np.minimum(low, projected.min(axis=0))
                high = np.maximum(high, projected.max(axis=0))
    return MorphTrack(run, samples, low, high)


def project_morph(raw, catalogue):
    meshes, prop = morph_geometry(raw, catalogue)
    polygons, brightness, colors = [], [], []
    for mesh in meshes:
        xyz = np.asarray(mesh["positions"]).reshape(-1, 3)
        faces = np.asarray(mesh["indices"]).reshape(-1, 3)
        corners = xyz[faces]
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        vertex_normal = np.zeros_like(xyz)
        np.add.at(vertex_normal, faces.ravel(), np.repeat(normal, 3, axis=0))
        magnitude = np.linalg.norm(vertex_normal, axis=1)
        lit = np.divide(vertex_normal @ MORPH_LIGHT, magnitude,
                        out=np.zeros_like(magnitude), where=magnitude > 0)
        side = np.where(normal @ MORPH_CAMERA >= 0, 1, -1)
        brightness.append(.62 + .42 * np.maximum(lit[faces] * side[:, None], 0))
        material = np.zeros((len(faces), 3))
        for start, count, name in mesh["groups"]:
            material[start // 3:(start + count) // 3] = MORPH_COLORS[name]
        polygons.append((xyz @ MORPH_VIEW)[faces])
        colors.append(material)
    return np.concatenate(polygons), np.concatenate(brightness), np.concatenate(colors), prop @ MORPH_VIEW


@cache
def morph_stage(size):
    width, height = size
    y, x = np.ogrid[:height, :width]
    radius = np.hypot((x / width - .47) * 1.35, y / height - .35).clip(0, 1)
    center, edge = np.array([73, 99, 103]), np.array([27, 48, 55])
    return Image.fromarray((center + radius[..., None] * (edge - center)).astype(np.uint8))


def paint_morph_stage(projected, stage, center, scale):
    triangles, brightness, colors, prop = projected
    pivot = np.array(stage.size) / 2
    view_scale = np.array([scale, -scale])
    xy = (triangles[:, :, :2] - center) * view_scale + pivot
    pixels = np.asarray(stage).copy()
    depth = np.full(pixels.shape[:2], -np.inf, dtype=np.float32)
    pixel_x, pixel_y = (np.arange(d) + .5 for d in stage.size)
    low = np.floor(xy.min(axis=1)).astype(int).clip(0, stage.size)
    high = np.ceil(xy.max(axis=1)).astype(int).clip(0, stage.size)
    a, b, c = xy.transpose(1, 0, 2)
    ab, ac = b - a, c - a
    ab_x, ab_y = ab.T
    ac_x, ac_y = ac.T
    determinant = ab_x * ac_y - ab_y * ac_x
    usable = np.flatnonzero((determinant != 0) & (high > low).all(axis=1))
    for i in usable:
        x0, y0 = low[i]
        x1, y1 = high[i]
        dx = pixel_x[None, x0:x1] - a[i, 0]
        dy = pixel_y[y0:y1, None] - a[i, 1]
        u = (dx * ac_y[i] - dy * ac_x[i]) / determinant[i]
        v = (dy * ab_x[i] - dx * ab_y[i]) / determinant[i]
        w = 1 - u - v
        za, zb, zc = triangles[i, :, 2]
        z = w * za + u * zb + v * zc
        depth_region = depth[y0:y1, x0:x1]
        visible = (u >= 0) & (v >= 0) & (w >= 0) & (z > depth_region)
        if not visible.any():
            continue
        depth_region[visible] = z[visible]
        la, lb, lc = brightness[i]
        light = w[visible] * la + u[visible] * lb + v[visible] * lc
        color_region = pixels[y0:y1, x0:x1]
        color_region[visible] = (colors[i] * light[:, None] + 8).clip(0, 255)

    rim = (prop[:, :2] - center) * view_scale + pivot
    start = np.maximum(0, np.floor(rim.min(axis=0)).astype(int) - 1)
    end = np.minimum(stage.size, np.ceil(rim.max(axis=0)).astype(int) + 2)
    x0, y0 = start
    x1, y1 = end
    if x1 > x0 and y1 > y0:
        local_rim = rim - start
        disc = Image.new("L", (x1 - x0, y1 - y0))
        draw = ImageDraw.Draw(disc)
        draw.polygon(local_rim.ravel().tolist(), fill=32)
        draw.line(np.concatenate((local_rim, local_rim[:1])).ravel().tolist(), fill=220, width=2)
        # Depth varies across the tilted disc just as it does across the skin.
        cardinal = [0, len(prop) // 4, len(prop) // 2]
        dz_x, dz_y, z0 = np.linalg.solve(np.c_[rim[cardinal], np.ones(3)], prop[cardinal, 2])
        z = dz_x * pixel_x[None, x0:x1] + dz_y * pixel_y[y0:y1, None] + z0
        alpha = np.asarray(disc) / 255 * (z > depth[y0:y1, x0:x1])
        region = pixels[y0:y1, x0:x1]
        region[:] = region + alpha[:, :, None] * (np.array([241, 186, 132]) - region)
    return Image.fromarray(pixels)


def morph_panel_layout(size):
    width, height = size
    factor = 1 if size == MORPH_TILE else 1.5
    margin = round(20 * factor)
    top = round(76 * factor)
    return factor, margin, top, (width - 2 * margin, height - top - round(115 * factor))


def morph_panel(track, size, scale, exaggerate, catalogue):
    width, _ = size
    size_factor, margin, stage_y, stage_size = morph_panel_layout(size)
    # Two raster samples per output pixel keep wing edges and the disc clean.
    sample_size = tuple(2 * d for d in stage_size)
    stage = morph_stage(sample_size)
    center = (track.low + track.high) / 2
    last_key, last_art = None, None
    last_caption, last_image = None, None
    font_size = round(24 * size_factor)
    while font_size > 1 and typeface(font_size, True).getlength(track.run.title) > stage_size[0]:
        font_size -= 1

    for sample in track.samples:
        vectors = sample.vectors()
        key = tuple(studio.design_hash(raw)[0] for raw in vectors), sample.blend if sample.alternate is not None else 0
        caption = (sample.record.number, sample.target.number, sample.clipped)
        if key == last_key and caption == last_caption:
            yield last_image
            continue
        if key != last_key:
            art = [paint_morph_stage(project_morph(raw, catalogue), stage, center, 2 * scale) for raw in vectors]
            last_art = (art[0] if len(art) == 1 else Image.blend(*art, sample.blend)).resize(
                stage_size, Image.Resampling.LANCZOS
            )
            last_key = key

        image = Image.new("RGB", size, "#172729")
        image.paste(last_art, (margin, stage_y))
        draw = ImageDraw.Draw(image)

        def label(x, y, value, points, color="#f5eee1", bold=False, anchor="ls"):
            draw.text((x, y), value, fill=color, font=typeface(round(points * size_factor), bold), anchor=anchor)

        draw.text((margin, round(32 * size_factor)), track.run.title, fill="#f5eee1",
                  font=typeface(font_size, True), anchor="ls")
        displayed = sample.alternate if sample.alternate is not None and sample.blend >= .5 else sample.raw
        family = sample.record.layout if sample.target is sample.record and exaggerate == 1 else None
        family = family or studio.layout_family(displayed)[0]
        label(margin, round(60 * size_factor), studio.LAYOUTS.get(family, family), 17, "#a6d0be", True)
        step_kind = "Update" if track.run.league else "Generation"
        step = f"{step_kind} {sample.record.number}"
        if sample.target is not sample.record:
            step += f" → {sample.target.number}"
        label(width - margin, round(60 * size_factor), step, 17, anchor="rs")
        if exaggerate != 1:
            text = f"Exaggerated ×{exaggerate:g}" + (" · grammar bounds" if sample.clipped else "")
            label(margin + 10, stage_y + round(22 * size_factor), text, 15, "#ffd3a6", True)

        area, span, _, _ = reference_values(displayed)
        sweep = displayed[studio.FIELD_INDEX["wing_sweep"]]
        metric_names = ("Span", "Wing area", "Aspect ratio", "Sweep")
        metric_values = (f"{span:.3f} m", f"{area:.3f} m²", f"{span**2 / area:.2f}", f"{sweep:.1f}°")
        record = sample.record
        if track.run.league:
            telemetry_names = ("Mean fitness", "Mean payoff", "Passed", "Mean σ")
            proposals = "—" if record.proposal is None else f"{record.proposal[0]}/{record.proposal[1]}"
            telemetry_values = (fitness(record.fitness), fitness(record.payoff), proposals, fitness(record.sigma))
        else:
            telemetry_names = ("Best fitness", "Reach")
            telemetry_values = (fitness(record.fitness), percent(record.reach))

        for names, values, y in (
            (metric_names, metric_values, stage_y + stage_size[1] + round(20 * size_factor)),
            (telemetry_names, telemetry_values, stage_y + stage_size[1] + round(69 * size_factor)),
        ):
            for i, (name, value) in enumerate(zip(names, values, strict=True)):
                x = margin + stage_size[0] * i / 4
                label(x, y, name, 13, "#b4c8c9")
                label(x, y + round(21 * size_factor), value, 18, bold=True)
        last_caption, last_image = caption, image
        yield image


def morph_frame_size(tracks, grid):
    if not grid:
        return MORPH_SINGLE
    return MORPH_TILE[0] * len(tracks), MORPH_TILE[1]


def morph_frames(tracks, grid, exaggerate, catalogue):
    size = MORPH_TILE if grid else MORPH_SINGLE
    _, _, _, stage_size = morph_panel_layout(size)
    # The studio renderer's hero view uses 86% of the fitted viewport.
    scale = .86 * min(np.min(stage_size / (track.high - track.low)) for track in tracks)
    panels = [morph_panel(track, size, scale, exaggerate, catalogue) for track in tracks]
    frames = [next(panel) for panel in panels]

    def composite():
        if not grid:
            return frames[0]
        image = Image.new("RGB", morph_frame_size(tracks, grid))
        for i, frame in enumerate(frames):
            image.paste(frame, (i * size[0], 0))
        return image

    still = composite()
    transition_count = max(len(track.samples) for track in tracks)
    if transition_count == 1:
        for _ in range(FPS):
            yield still
        return
    for _ in range(START_HOLD):
        yield still
    for index in range(1, transition_count):
        changed = False
        for i, (track, panel) in enumerate(zip(tracks, panels, strict=True)):
            if index < len(track.samples):
                frame = next(panel)
                changed |= frame is not frames[i]
                frames[i] = frame
        if changed:
            still = composite()
        yield still
    for _ in range(END_HOLD):
        yield still


def export_morph(out, tracks, grid, exaggerate, catalogue):
    out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    with TemporaryDirectory(dir=out.parent, prefix=".morph-") as directory:
        gif = Path(directory) / out.name
        frames = morph_frames(tracks, grid, exaggerate, catalogue)
        if ffmpeg:
            mp4 = gif.with_suffix(".mp4")
            command = video_command(ffmpeg, mp4, morph_frame_size(tracks, grid))
            with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
                def tee():
                    for frame in frames:
                        encoder.stdin.write(frame.tobytes())
                        yield frame

                try:
                    write_gif(gif, tee())
                finally:
                    encoder.stdin.close()
                if encoder.wait():
                    raise ValueError(f"ffmpeg failed to write {mp4.name}")
            mp4.replace(out.with_suffix(".mp4"))
        else:
            write_gif(gif, frames)
        gif.replace(out)
    paths = [source_path(out)]
    if ffmpeg:
        paths.append(source_path(out.with_suffix(".mp4")))
    print("Wrote " + " and ".join(paths), flush=True)


def morph_index(path, cards):
    def asset_url(file):
        return f"{escape(file.name)}?v={file.stat().st_mtime_ns}"

    sections = []
    for title, status, file in cards:
        media = ""
        if file is not None:
            gif = asset_url(file)
            links = f'<a href="{gif}">GIF</a>'
            mp4 = file.with_suffix(".mp4")
            if mp4.is_file():
                links += f' · <a href="{asset_url(mp4)}">MP4</a>'
            media = f'<img src="{gif}" alt="{escape(title)} airframe morph"><p>{links}</p>'
        sections.append(f'<section><h2>{escape(title)}</h2><p>{escape(status)}</p>{media}</section>')
    html = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="120">
<title>Airframe morphs · Airleague</title>
<style>
  body { margin: 24px auto; max-width: 1440px; padding: 0 18px; background: #f3f0e8;
         color: #172729; font: 16px/1.45 "Avenir Next", system-ui, sans-serif; }
  h1 { margin: 0 0 12px; border-top: 3px solid; padding-top: 12px; }
  h2 { margin: 0; font-size: 1.14rem; overflow-wrap: anywhere; }
  p { margin: 3px 0 9px; color: #4d5e5f; }
  main { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 410px), 1fr)); gap: 16px; }
  section { border-top: 1px solid #bdc3ba; padding-top: 10px; }
  section:first-child { grid-column: 1 / -1; }
  img { display: block; width: 100%; }
  a { color: #315d53; }
</style>
<h1>Airframe morphs</h1>
<main>
""" + "\n".join(sections) + "\n</main>\n</html>\n"
    with TemporaryDirectory(dir=path.parent, prefix=".index-") as directory:
        temporary = Path(directory) / path.name
        temporary.write_text(html, encoding="utf-8")
        temporary.replace(path)


def refresh_morphs(index, sources, stale, steps, exaggerate, catalogue):
    index.parent.mkdir(parents=True, exist_ok=True)
    tracks, cards = [], []
    failed = False
    for path in sources:
        out = index.parent / f"{path.stem}.gif"
        title = path.stem
        try:
            run = read_morph_source(path)
            title = run.title
            out = index.parent / f"{run.slug}.gif"
            track = prepare_morph(run, steps, exaggerate, catalogue)
            export_morph(out, [track], False, exaggerate, catalogue)
        except (OSError, ValueError) as error:
            previous = out if out.is_file() else None
            detail = str(error) + (" · Previous export shown" if previous else "")
            cards.append((title, detail, previous))
            if path.is_file():
                print(error, flush=True)
                failed = True
            continue
        tracks.append(track)
        rows = run.timeline
        update_range = f"Update {rows[0].number}" if len(rows) == 1 else f"Updates {rows[0].number}–{rows[-1].number}"
        status = update_range + (" · Cached copy" if path in stale else "")
        cards.append((run.title, status, out))
    out = index.parent / "grid.gif"
    if tracks:
        export_morph(out, tracks, True, exaggerate, catalogue)
        count = len(tracks)
        grid_card = ("Side by side", f"{count} available {'run' if count == 1 else 'runs'} · Shared camera and scale", out)
    else:
        grid_card = ("Side by side", "Waiting for the first saved airframe.", None)
    morph_index(index, [grid_card, *cards])
    print(f"Wrote {source_path(index)}", flush=True)
    return int(failed or not tracks)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", nargs="+", action="extend", type=Path,
                        help="League airframe JSONL or co-design run directory. May be repeated.")
    parser.add_argument("--out", type=Path, help="Output GIF path with --source, otherwise the pitch bundle directory.")
    parser.add_argument("--grid", action="store_true", help="Put sources side by side at the same scale.")
    parser.add_argument("--frames-per-step", type=int,
                        help=f"OPEN interpolation frames per step (default {MORPH_STEPS} at {FPS} fps).")
    parser.add_argument("--exaggerate", type=float,
                        help="Amplify continuous geometry changes from the first design by this factor.")
    parser.add_argument("--refresh-index", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--stale", type=Path, action="append", default=[], help=argparse.SUPPRESS)
    bundle = parser.add_argument_group("Pitch bundle", "Omit --source to regenerate the existing pitch figures.")
    bundle.add_argument("--runs", type=Path, help="Directory containing the pitch co-design runs")
    bundle.add_argument("--league-log", type=Path, help="Override the pitch league log or its archived Aether snapshot")
    args = parser.parse_args(argv)
    if args.source is None:
        if (args.grid or args.refresh_index or args.frames_per_step is not None or args.exaggerate is not None
                or (args.out and args.out.suffix.lower() == ".gif")):
            parser.error("--source is required for a history export")
        args.out = args.out or OUTPUT
        args.runs = args.runs or ROOT / "runs"
        pitch_main(args)
        return 0

    if args.runs is not None or args.league_log is not None:
        parser.error("--runs and --league-log are for the pitch bundle")
    if args.frames_per_step is None:
        args.frames_per_step = MORPH_STEPS
    if args.exaggerate is None:
        args.exaggerate = 1.
    if args.frames_per_step < 1:
        parser.error("--frames-per-step must be positive")
    if not math.isfinite(args.exaggerate) or args.exaggerate < 1:
        parser.error("--exaggerate must be finite and at least 1")
    if args.refresh_index is None:
        if args.out is None or args.out.suffix.lower() != ".gif":
            parser.error("--out must name a .gif file")
        if len(args.source) > 1 and not args.grid:
            parser.error("Use --grid with multiple sources")

    catalogue = studio.load_catalogue()
    try:
        if args.refresh_index is not None:
            return refresh_morphs(args.refresh_index, args.source, set(args.stale), args.frames_per_step,
                                  args.exaggerate, catalogue)
        tracks = [prepare_morph(read_morph_source(path), args.frames_per_step, args.exaggerate, catalogue)
                  for path in args.source]
        export_morph(args.out, tracks, args.grid, args.exaggerate, catalogue)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    return 0


def pitch_main(args):
    args.out.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    catalogue = studio.load_catalogue()
    model_cache = {}

    def find_model(key, raw):
        if key not in model_cache:
            model_cache[key] = reconstruct(raw, catalogue)
        return model_cache[key]

    runs = []
    for slug, title, name in CO_DESIGN:
        run = read_codesign(args.runs / name, slug, title)
        if run is not None:
            runs.append(run)
        else:
            print(f"No completed generations in {source_path(args.runs / name)}", flush=True)
    league_log = args.league_log or LEAGUE_LOG
    league = read_league(league_log)
    if league is None and args.league_log is None:
        league = read_league(AETHER_SNAPSHOT)
    if league is not None:
        runs.append(league)
    else:
        print(f"Waiting for usable records in {source_path(league_log)}", flush=True)
    summaries = {}
    for run in runs:
        summary = render_run(args.out / run.slug, run, ffmpeg, find_model)
        if summary is not None:
            summaries[run.slug] = summary
            print(f"Wrote {source_path(args.out / run.slug)}", flush=True)
    write_readme(args.out, runs, summaries, league_log)


if __name__ == "__main__":
    raise SystemExit(main())
