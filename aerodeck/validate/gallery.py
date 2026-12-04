"""Render a CPU-only aircraft gallery from O7 shards and profile Parquet files."""

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import shlex
import sys
from time import perf_counter

import aerosandbox as asb
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from aerodeck import schema
from aerodeck.analytic.catalogue import load as load_catalogue
from aerodeck.analytic.mass import mass_properties
from aerodeck.grammar import FIELD_INDEX, N_RAW, build_airplane, design_hash, layout_family, sample
from aerodeck.grammar.geometry import reference_values
from aerodeck.grammar.sampling import anchor_designs

RUNS = Path.home() / "aerodeck-runs"
REPORT = Path(__file__).parent / "reports" / "gallery"
PAIRED = "bulk1-test-random-paired.parquet"
SURROGATE = "bulk1-plus-100k-fresh-surrogate.parquet"
LAYOUTS = {
    "conventional": "Conventional", "v-tail": "V-tail", "tailless": "Tailless",
    "tandem": "Tandem", "canard": "Canard", "twin-fin": "Twin-fin",
}
PROFILE_FIELDS = (
    "mass_kg", "wing_loading_n_m2", "tier1", "max_ld", "stall_speed_m_s",
    "stall_outside_grid", "max_level_speed_m_s", "max_level_speed_censored",
    "max_level_speed_lower_bound_m_s", "endurance_s", "static_margin_mac",
    "tier1_envelope_censored",
)

# BIPM SI Brochure, conventional standard gravity. O3 and profiles.py use the
# middle airspeed knot for balance and the scalar static margin.
GRAVITY = 9.80665
BALANCE_SPEED = schema.V_MS[len(schema.V_MS) // 2]
# BIPM SI Brochure, Table 8.
SECONDS_PER_HOUR = 3600
# Project choices for the report's palette, mesh resolution, page and views.
PAPER, CARD, INK, MUTED = "#f6f4ee", "#ecefe9", "#172f32", "#456066"
WING, FIN, FUSELAGE, CONTROL = "#86b4b6", "#72969f", "#a2adb0", "#cb6029"
CG_COLOR, NP_COLOR = "#176a54", "#784486"
WING_CHORD_SAMPLES, FUSELAGE_SAMPLES = 23, 28
PAGE_DPI = 120
HERO_BOX = (.049, .457, .576, .421)

# AeroSandbox geometry axes are aft, right, up. Columns map them to screen
# right, screen up and depth toward the viewer. The top view has nose up.
EYE = np.array([-1., -1.5, 1.7])
EYE /= np.linalg.norm(EYE)
RIGHT = np.cross([0, 0, 1], EYE)
RIGHT /= np.linalg.norm(RIGHT)
HERO = np.column_stack((RIGHT, np.cross(EYE, RIGHT), EYE))
TOP = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
FRONT = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])
SIDE = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])


@dataclass
class Selection:
    slug: str
    title: str
    reason: str
    raw: np.ndarray
    key: str
    layout: str
    origin: str
    source: str | None = None
    profile: dict | None = None


@dataclass
class Balance:
    mass: float
    cg: np.ndarray | None
    np_xyz: np.ndarray | None


def recover_raw(table, folder, metadata):
    """Resolve accessible profiles against O7 raw rows or the original Sobol sequence."""
    raw = np.empty((len(table), N_RAW), dtype=np.float32)
    hashes = table["hash"].to_pylist()
    fresh_rows = np.flatnonzero(pc.is_valid(table["fresh_sample_index"]).to_numpy())
    if fresh_rows.size:
        indices = table["fresh_sample_index"].cast("double").to_numpy()[fresh_rows].astype(int)
        start = int(indices.min())
        count = int(indices.max()) - start + 1
        # profiles.py writes all three parameters. Recover their exact values
        # so a gallery also works for non-default mission payloads.
        generated = sample(
            count, int(metadata[b"fresh_seed"]), "global", start=start,
            payload_mass=float(metadata[b"fresh_payload_mass_kg"]),
            payload_x=float(metadata[b"fresh_payload_x_m"]),
        )
        raw[fresh_rows] = generated[indices - start]

    groups = {}
    for i, shard in enumerate(table["shard"].to_pylist()):
        if shard is not None:
            groups.setdefault(shard, []).append(i)
    indices = table["index"].to_pylist()
    for name, rows in groups.items():
        with np.load(folder / name, allow_pickle=False) as archive:
            start = int(archive["start"].item())
            offsets = np.array([indices[i] - start for i in rows])
            shard_hashes = archive["hash"].astype(str)
            if (np.any(offsets < 0) or np.any(offsets >= len(shard_hashes))
                    or not np.array_equal(shard_hashes[offsets], [hashes[i] for i in rows])):
                raise ValueError(f"profile indices and shard hashes disagree in {folder / name}")
            raw[rows] = archive["raw"][offsets]

    recovered = design_hash(raw)
    for i, (actual, expected) in enumerate(zip(recovered, hashes)):
        if actual != expected:
            raise ValueError(f"reconstructed design hash for profile row {i} is {actual}, expected {expected}")
    return raw


def read_profiles(path, folder, sources):
    """Project only gallery columns and retain designs whose raw vectors are available."""
    parquet = pq.ParquetFile(path)
    columns = ["hash", "layout", "index", "shard", "fresh_sample_index", "span_m"]
    columns.extend(f"{source}.{field}" for source in sources for field in PROFILE_FIELDS)
    table = parquet.read(columns=columns)
    names = {p.name for p in folder.glob("shard_*.npz")}
    available = np.fromiter((name in names for name in table["shard"].to_pylist()), dtype=bool)
    table = table.filter(available | pc.is_valid(table["fresh_sample_index"]).to_numpy())
    return table, recover_raw(table, folder, parquet.schema_arrow.metadata)


def best_row(scores, hashes, eligible):
    """Rank finite values descending and break ties by the stable design hash."""
    candidates = np.flatnonzero(eligible & np.isfinite(scores))
    if candidates.size:
        return int(candidates[np.lexsort((hashes[candidates], -scores[candidates]))[0]])
    return None


def select_designs(paired, paired_raw, surrogate, surrogate_raw):
    """Choose truth-first layout leaders and five illustrative extremes."""
    sources = {}
    for source, table, raw in (("truth", paired, paired_raw), ("surrogate", surrogate, surrogate_raw)):
        profiles = table[source].combine_chunks()
        sources[source] = (
            table, raw, np.array(table["layout"].to_pylist()), np.array(table["hash"].to_pylist()),
            profiles.field("max_ld").to_numpy(zero_copy_only=False),
            profiles.field("tier1").fill_null(False).to_numpy(zero_copy_only=False),
        )

    selections = []
    used = set()

    def add(source, row_index, slug, title, reason):
        table, raw, _, _, _, _ = sources[source]
        profile = table[source][row_index].as_py()
        fresh = table["fresh_sample_index"][row_index].as_py()
        index = table["index"][row_index].as_py()
        origin = f"Fresh index {fresh}" if fresh is not None else f"O7 index {index}"
        selection = Selection(slug, title, reason, raw[row_index], table["hash"][row_index].as_py(),
                              table["layout"][row_index].as_py(), origin, source, profile)
        selections.append(selection)
        used.add(selection.key)

    for layout, name in LAYOUTS.items():
        for source, (_, _, layouts, hashes, ld, tier1) in sources.items():
            winner = best_row(ld, hashes, (layouts == layout) & tier1)
            if winner is not None:
                add(source, winner, layout, name, f"Top {source} Tier 1 pass by maximum L/D")
                break
        else:
            print(f"No accessible Tier 1 pass for {name}", flush=True)

    table, raw, layouts, hashes, _, _ = sources["surrogate"]
    endurance = table["surrogate"].combine_chunks().field("endurance_s").to_numpy(zero_copy_only=False)
    sweep = raw[:, FIELD_INDEX["wing_sweep"]]
    dihedral = raw[:, FIELD_INDEX["second_dihedral"]]
    ratio = raw[:, FIELD_INDEX["second_area_ratio"]]
    all_rows = np.ones(len(table), dtype=bool)
    # Project choice for the illustration: the tail tip must be at least a
    # fuselage diameter from the centerline, so a steep buried tail cannot win.
    second_area = reference_values(raw)[0] * ratio
    second_span = np.sqrt(second_area * raw[:, FIELD_INDEX["second_ar"]])
    tip_radius = second_span / (2 * np.cos(np.deg2rad(dihedral)))
    visible_tail = tip_radius >= raw[:, FIELD_INDEX["fus_diameter"]]
    # §3.1 describes tandem surfaces as roughly equal in area.
    extremes = (
        ("largest-span", "Largest span", table["span_m"].to_numpy(), all_rows,
         lambda i: f"{raw[i, FIELD_INDEX['wing_span']]:.4f} m main-wing span"),
        ("swept-wing", "Most swept flying wing", sweep, layouts == "tailless",
         lambda i: f"{sweep[i]:.2f}° leading-edge sweep"),
        ("endurance", "Highest endurance", endurance, all_rows,
         lambda i: f"{endurance[i] / SECONDS_PER_HOUR:.2f} h surrogate endurance estimate"),
        ("high-dihedral", "High-dihedral V-tail", dihedral, (layouts == "v-tail") & visible_tail,
         lambda i: f"{dihedral[i]:.2f}° second-surface dihedral"),
        ("equal-wing-tandem", "Equal-area tandem", -abs(ratio - 1), layouts == "tandem",
         lambda i: f"{ratio[i]:.4f} second-to-main wing area ratio"),
    )
    for slug, title, metric, eligible, reason in extremes:
        winner = best_row(metric, hashes, eligible)
        if winner is None:
            print(f"No accessible candidate for {title}", flush=True)
        elif hashes[winner] in used:
            original = next(item for item in selections if item.key == hashes[winner])
            original.reason += f" · {title.lower()}, {reason(winner)}"
        else:
            add("surrogate", winner, slug, title, reason(winner))

    for name, raw in anchor_designs().items():
        selections.append(Selection(
            name.lower().replace(" ", "-"), name, "Published aircraft rebuilt with the grammar",
            raw, design_hash(raw)[0], layout_family(raw)[0], "Grammar anchor",
        ))
    return selections


def reference_balance(raw, plane):
    """Recompute geometry-based marker stations, independent of the profile model."""
    # §2 and runtime/envelope.py neutral_points(): x_np = x_ref + c Cmα/CLα
    # in body axes. Use the same two knots bracketing α=0 as alpha_slopes.
    right = np.searchsorted(schema.ALPHA_DEG, 0)
    op = asb.OperatingPoint(velocity=BALANCE_SPEED, alpha=schema.ALPHA_DEG[right - 1:right + 1])
    result = asb.AeroBuildup(plane, op, include_wave_drag=False).run()
    lift, moment = (np.diff(result[name]).item() for name in ("CL", "Cm"))
    if np.isfinite([lift, moment]).all() and lift != 0:
        x_np = float(-plane.xyz_ref[0] + plane.c_ref * moment / lift)
    else:
        x_np = np.nan
    # As in DeckBuilder, fall back to the reference station for mass only.
    # CG depends on where that fallback places the battery, so suppress both
    # markers if the actual neutral point is undefined.
    balance_x = x_np if np.isfinite(x_np) else -plane.xyz_ref[0]
    with torch.no_grad():
        mass = mass_properties(torch.as_tensor(raw[None], dtype=torch.float32, device="cpu"),
                               [balance_x], load_catalogue())
    cg = mass["cg"][0].numpy()
    # Body x is forward and z is down, whereas AeroSandbox x is aft and z up.
    cg = cg * [-1, 1, -1] if np.isfinite(cg).all() and np.isfinite(x_np) else None
    neutral = np.array([-x_np, 0., 0.]) if np.isfinite(x_np) else None
    return Balance(float(mass["mass"][0]), cg, neutral)


def wing_mesh(wing):
    """Mesh the complete AeroSandbox wing and color physical control patches."""
    segments = wing.xsecs[:-1]
    hinges = [float(c.hinge_point) for s in segments for c in s.control_surfaces]
    # Insert every neutral hinge into the cosine-spaced airfoil grid so that
    # color boundaries land exactly on hinges, including overlapping channels.
    grid = np.unique(np.r_[.5 * (1 - np.cos(np.linspace(0, np.pi, WING_CHORD_SAMPLES))), hinges])

    def spacing(start, end, _):
        return grid if start < end else grid[::-1]

    points, faces = wing.mesh_body(chordwise_resolution=len(grid) - 1,
                                  chordwise_spacing_function_per_side=spacing)
    mids = (grid[1:] + grid[:-1]) / 2
    # Per Wing.mesh_body face order: upper TE to LE, lower LE to TE, then
    # trailing edge and alternating root/tip caps.
    path = np.r_[mids[::-1], mids]
    first_hinge = [min((c.hinge_point for c in s.control_surfaces), default=np.inf) for s in segments]
    hinge = np.asarray(first_hinge)
    surface = (path[None, :] >= hinge[:, None]).ravel()
    trailing = np.isfinite(hinge)
    caps = (mids[::-1, None] >= hinge[[0, -1]]).ravel()
    control = np.r_[surface, trailing, caps]
    if wing.symmetric:
        control = np.tile(control, 2)
    base = FIN if wing.name.startswith("fin_") else WING
    colors = np.where(control[:, None], to_rgb(CONTROL), to_rgb(base))
    return points[faces], colors


def secondary_inside_fuselage(plane):
    """Check whether the grammar's secondary surface is hidden inside its circular body."""
    wing = next((wing for wing in plane.wings if wing.name == "second"), None)
    if wing is None:
        return False
    points, _ = wing_mesh(wing)
    x, y, z = points.reshape(-1, 3).T
    sections = plane.fuselages[0].xsecs
    radius = np.interp(x, [s.xyz_c[0] for s in sections], [s.width / 2 for s in sections],
                       left=0, right=0)
    return bool(np.all(np.hypot(y, z) < radius))


def airplane_mesh(plane):
    parts = [wing_mesh(wing) for wing in plane.wings]
    for fuselage in plane.fuselages:
        points, faces = fuselage.mesh_body(tangential_resolution=FUSELAGE_SAMPLES)
        parts.append((points[faces], np.tile(to_rgb(FUSELAGE), (len(faces), 1))))
    faces = np.concatenate([part[0] for part in parts])
    colors = np.concatenate([part[1] for part in parts])
    normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, -1] - faces[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    normals /= np.where(lengths > 0, lengths, 1)[:, None]
    # Project choice, a soft key light that reads in every projection.
    light = np.array([-.39, -.23, .89])
    shade = .69 + .31 * np.abs(normals @ (light / np.linalg.norm(light)))
    return faces, colors * shade[:, None]


def draw_view(fig, box, mesh, view, balance=None, *, scales=False, markers=True):
    """Draw a depth-sorted orthographic projection, preserving aspect ratio."""
    ax = fig.add_axes(box)
    ax.set_axis_off()
    ax.set_aspect("equal")
    faces, colors = mesh
    projected = faces @ view
    order = np.argsort(projected[:, :, 2].mean(axis=1), kind="stable")
    xy = projected[:, :, :2]
    ax.add_collection(PolyCollection(xy[order], facecolors=colors[order], edgecolors="none",
                                     antialiased=False))
    points = [xy.reshape(-1, 2)]
    if markers and balance:
        # Draw the hollow diamond first so both markers remain readable even
        # when a zero static margin projects them to the same position.
        for position, marker, fill, color, size in (
            (balance.np_xyz, "D", "none", NP_COLOR, 65),
            (balance.cg, "o", CG_COLOR, PAPER, 27),
        ):
            if position is not None:
                pt = (position @ view)[:2]
                points.append(pt[None])
                ax.scatter(*pt, marker=marker, facecolors=fill, edgecolors=color,
                           s=size, linewidths=1.4, zorder=5)
    points = np.concatenate(points)
    lower, upper = points.min(axis=0), points.max(axis=0)
    center = (lower + upper) / 2
    aspect = box[2] * fig.get_figwidth() / (box[3] * fig.get_figheight())
    span = upper - lower
    width = max(span[0], span[1] * aspect) * 1.12
    height = width / aspect
    if scales:
        # Project choice, reserve a strip under the silhouette for an SI scale
        # bar and choose a familiar 1/2/5 decade increment.
        height *= 1.2
        width *= 1.2
        center[1] -= .055 * height
        target = width / 5
        decade = 10. ** np.floor(np.log10(target))
        length = decade * max(n for n in (1, 2, 5) if n * decade <= target)
        start = center[0] - width * .43
        transform = ax.get_xaxis_transform()
        ax.plot([start, start + length], [.105, .105], transform=transform, color=MUTED, lw=1.2)
        ax.text(start, .06, f"{length:g} m", transform=transform, fontsize=8, color=MUTED, va="top")
    ax.set_xlim(center[0] - width / 2, center[0] + width / 2)
    ax.set_ylim(center[1] - height / 2, center[1] + height / 2)
    return ax


def number(value, suffix="", precision=2):
    return f"{value:.{precision}f}{suffix}" if value is not None and np.isfinite(value) else "—"


def profile_metrics(profile):
    speed = number(profile.get("max_level_speed_m_s"), " m/s", 1)
    if profile.get("max_level_speed_censored"):
        bound = number(profile.get("max_level_speed_lower_bound_m_s"), " m/s", 1)
        speed = f"≥{bound}" if bound != "—" else "Censored"
    label = profile.get("tier1")
    tier = "Pass" if label is True else "Fail" if label is False else "Unevaluated"
    if label is not None and profile.get("tier1_envelope_censored"):
        tier += "*"
    stall = number(profile.get("stall_speed_m_s"), " m/s", 1)
    if stall != "—" and profile.get("stall_outside_grid"):
        stall += "†"
    margin = profile.get("static_margin_mac")
    endurance = profile.get("endurance_s")
    return (
        ("Tier 1", tier), ("Maximum L/D", number(profile.get("max_ld"), precision=1)),
        ("Stall speed", stall), ("Max level speed", speed),
        ("Endurance", number(None if endurance is None else endurance / SECONDS_PER_HOUR, " h")),
        ("Static margin", number(None if margin is None else 100 * margin, "% MAC", 1)),
    )


def part_labels(raw):
    cat = load_catalogue()
    motor = cat.motors[int(raw[FIELD_INDEX["motor"]])]["id"]
    prop = cat.props[int(raw[FIELD_INDEX["prop"]])]["id"]
    cell = cat.cells[int(raw[FIELD_INDEX["cell"]])]["id"]
    series = int(raw[FIELD_INDEX["battery_series"]])
    parallel = int(raw[FIELD_INDEX["battery_parallel"]])
    drive = "pusher" if raw[FIELD_INDEX["pusher"]] else "tractor"
    return motor, f"APC {prop} · {drive}", f"{series}S{parallel}P · {cell}"


def make_page(size):
    fig = Figure(figsize=size, dpi=PAGE_DPI, facecolor=PAPER)
    FigureCanvasAgg(fig)
    return fig


def label(fig, x, y, text, *, size=10, color=INK, weight="normal", **kwargs):
    return fig.text(x, y, text, fontsize=size, color=color, fontweight=weight, va="top", **kwargs)


def draw_caption(fig, raw, plane, layout, balance, profile, source):
    left = .657
    label(fig, left, .861, layout, size=15, weight="bold")
    mass = balance.mass
    loading = mass * GRAVITY / plane.s_ref
    if profile is not None:
        mass = profile.get("mass_kg") if profile.get("mass_kg") is not None else mass
        prof_loading = profile.get("wing_loading_n_m2")
        loading = prof_loading if prof_loading is not None else loading
    label(fig, left, .823, f'{plane.b_ref:.2f} m span   ·   {number(mass, " kg")} mass', size=12)
    label(fig, left, .791, f'{number(loading, " N/m²", 1)} wing loading', size=11)
    for y, title, value in zip((.750, .717, .684), ("Motor", "Prop", "Battery"), part_labels(raw)):
        label(fig, left, y, title, size=9, color=MUTED)
        label(fig, .724, y, value, size=10)
    if secondary_inside_fuselage(plane):
        label(fig, left, .652, "Secondary surface sits inside the fuselage", size=8.5, color=MUTED)
    if profile is None:
        label(fig, left, .616, "Geometry and analytic mass", size=10, color=MUTED)
        return
    label(fig, left, .621, f"{source.capitalize()} profile" if source else "Flight profile",
          size=12, weight="bold")
    for i, (name, value) in enumerate(profile_metrics(profile)):
        x = left if i % 2 == 0 else .826
        y = .583 - .061 * (i // 2)
        label(fig, x, y, name, size=8.5, color=MUTED)
        label(fig, x, y - .020, value, size=12)
    notes = []
    if profile.get("tier1") is not None and profile.get("tier1_envelope_censored"):
        notes.append("* Tier 1 tested on the covered envelope")
    if profile.get("stall_outside_grid") and profile.get("stall_speed_m_s") is not None:
        notes.append("† Stall estimate outside the aero speed grid")
    for i, note in enumerate(notes):
        label(fig, left, .398 - .019 * i, note, size=8, color=MUTED)


def render_aircraft(raw, output, *, title=None, subtitle=None, profile=None, profile_source=None):
    """Write a four-view PNG for one raw vector and optionally one profile struct."""
    raw = np.asarray(raw)
    plane = build_airplane(raw)
    layout = LAYOUTS[layout_family(raw)[0]]
    mesh = airplane_mesh(plane)
    balance = reference_balance(raw, plane)
    fig = make_page((12.5, 9.5))
    label(fig, .045, .959, title or layout, size=28, weight="bold")
    if subtitle:
        label(fig, .047, .895, subtitle, size=11, color=MUTED)
    label(fig, .955, .938, design_hash(raw)[0], size=9, color=MUTED, ha="right", family="monospace")
    draw_view(fig, HERO_BOX, mesh, HERO, balance)
    draw_caption(fig, raw, plane, layout, balance, profile, profile_source)

    label(fig, .050, .437, "■  Control surfaces", color=CONTROL)
    if balance.cg is not None:
        label(fig, .195, .437, f"●  CG  {balance.cg[0]:.3f} m", color=CG_COLOR)
    if balance.np_xyz is not None:
        label(fig, .318, .437, f"◇  Neutral point  {balance.np_xyz[0]:.3f} m", color=NP_COLOR)
    if balance.cg is not None or balance.np_xyz is not None:
        label(fig, .050, .408, f"Stations aft of nose · AeroBuildup balance at {BALANCE_SPEED:g} m/s",
              size=8.5, color=MUTED)

    for i, (name, view) in enumerate((("TOP", TOP), ("FRONT", FRONT), ("SIDE", SIDE))):
        x = .045 + .308 * i
        fig.patches.append(Rectangle((x, .070), .294, .281, facecolor=CARD,
                                     edgecolor="none", transform=fig.transFigure, zorder=-1))
        label(fig, x + .013, .334, name, size=9, color=MUTED, weight="bold")
        draw_view(fig, (x + .012, .078, .270, .231), mesh, view, balance,
                  scales=True, markers=view is not FRONT)
    fig.savefig(output, dpi=PAGE_DPI)
    fig.clear()
    return mesh, balance


def write_contact_sheet(output, cards):
    # Project choice, four columns fit the family leaders and anchor mix
    # while allowing clear labels at normal browser width.
    columns = 4
    rows = (len(cards) + columns - 1) // columns
    fig = make_page((16, 2.45 * rows + 1.0))
    label(fig, .034, .975, "Aero-deck geometry gallery", size=26, weight="bold")
    label(fig, .968, .958, f"{len(cards)} aircraft", ha="right", size=12, color=MUTED)
    row_height = .89 / rows
    col_width = .936 / columns
    for i, (selection, mesh, balance) in enumerate(cards):
        row, column = divmod(i, columns)
        x = .033 + column * col_width
        y = .905 - row * row_height
        label(fig, x, y, selection.title, size=13, weight="bold")
        detail = selection.origin if selection.profile is None else f"{selection.source.capitalize()} profile"
        span = selection.raw[FIELD_INDEX["wing_span"]]
        label(fig, x, y - .025, f"{span:.2f} m span   ·   {detail}", size=9, color=MUTED)
        draw_view(fig, (x, y - row_height + .012, col_width - .016, row_height - .062),
                  mesh, HERO, balance, markers=False)
    fig.savefig(output, dpi=PAGE_DPI)
    fig.clear()


def write_index(output, cards, opts, paired_count, surrogate_count, elapsed):
    command = shlex.join((sys.executable, "-m", "aerodeck.validate.gallery", *sys.argv[1:]))
    digest = sha256(Path(__file__).read_bytes()).hexdigest()
    lines = [
        "# Aero-deck geometry gallery", "", "[Contact sheet](gallery.png)", "", f"`{command}`", "",
        f"Gallery source SHA-256 `{digest}`.", "",
        f"Ranked {paired_count:,} accessible paired profiles from `{opts.paired.name}` and "
        f"{surrogate_count:,} accessible surrogate profiles from `{opts.surrogate.name}` "
        f"in {elapsed:.1f} s including reconstruction and rendering.", "",
        f"Raw vectors come from the O7 shards in `{opts.shards}` and the fresh Sobol sequence "
        "recorded in the surrogate Parquet metadata. Every reconstructed vector was checked against its profile hash.", "",
        "Layout leaders maximize L/D among Tier 1 passes. Truth takes priority when the accessible paired sample "
        "contains a passing design. Extremes use the wider surrogate table, including designs that failed Tier 1. "
        "The high-dihedral example requires the tail tips to extend at least one fuselage diameter from the centerline. "
        "The tandem example minimizes the difference between secondary and primary wing areas relative to primary area.", "",
        f"CG and neutral-point markers use a fresh AeroBuildup calculation at {BALANCE_SPEED:g} m/s "
        "with the analytic mass model. Static margin in a profile caption comes from that profile. "
        "Anchor powertrains and masses are grammar reconstructions. Each figure uses its own scale.", "",
        "| Aircraft | Layout | Selection | Profile | Max L/D | Span (m) | Raw provenance | Hash |",
        "| --- | --- | --- | --- | ---: | ---: | --- | --- |",
    ]
    for selection, _, _ in cards:
        span = selection.raw[FIELD_INDEX["wing_span"]]
        source = selection.source or "—"
        ld = number((selection.profile or {}).get("max_ld"), precision=1)
        lines.append(f"| [{selection.title}]({selection.slug}.png) | {LAYOUTS[selection.layout]} | "
                     f"{selection.reason} | {source.capitalize()} | {ld} | {span:.3f} | "
                     f"{selection.origin} | `{selection.key}` |")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--paired", type=Path, default=RUNS / "profiles" / PAIRED)
    parser.add_argument("--surrogate", type=Path, default=RUNS / "profiles" / SURROGATE)
    parser.add_argument("--shards", type=Path, default=RUNS / "snap1" / "data" / "bulk1")
    parser.add_argument("--out", type=Path, default=REPORT)
    parser.add_argument("--device", choices=("cpu",), default="cpu", help="gallery rendering and balance are CPU-only")
    opts = parser.parse_args(argv)
    if not opts.shards.is_dir():
        parser.error(f"shard directory does not exist: {opts.shards}")
    start = perf_counter()
    paired, paired_raw = read_profiles(opts.paired, opts.shards, ("truth",))
    print(f"Verified {len(paired):,} accessible paired design hashes", flush=True)
    surrogate, surrogate_raw = read_profiles(opts.surrogate, opts.shards, ("surrogate",))
    print(f"Verified {len(surrogate):,} accessible surrogate design hashes", flush=True)
    selections = select_designs(paired, paired_raw, surrogate, surrogate_raw)
    opts.out.mkdir(parents=True, exist_ok=True)
    cards = []
    for selection in selections:
        output = opts.out / f"{selection.slug}.png"
        mesh, balance = render_aircraft(
            selection.raw, output, title=selection.title, subtitle=selection.reason,
            profile=selection.profile, profile_source=selection.source,
        )
        cards.append((selection, mesh, balance))
        print(f"Rendered {output.name} ({selection.key})", flush=True)
    write_contact_sheet(opts.out / "gallery.png", cards)
    elapsed = perf_counter() - start
    write_index(opts.out / "gallery.md", cards, opts, len(paired), len(surrogate), elapsed)
    print(f"Wrote {len(cards)} aircraft and contact sheet to {opts.out} in {elapsed:.1f} s", flush=True)


if __name__ == "__main__":
    main()
