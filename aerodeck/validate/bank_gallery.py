"""Render an offline PNG and 3D gallery from a gated fixed-wing design bank."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import file_digest
from html import escape
from itertools import cycle
from pathlib import Path
from random import Random
from shlex import join
from time import perf_counter

import numpy as np
import plotly.graph_objects as go
import torch
import trimesh
from trimesh.exchange.gltf import export_glb
from trimesh.visual import TextureVisuals
from trimesh.visual.color import srgb_to_linear, to_rgba
from trimesh.visual.material import PBRMaterial

from aerodeck.analytic.catalogue import load as load_catalogue
from aerodeck.analytic.mass import mass_properties
from aerodeck.grammar import FIELD_INDEX, RAW_FIELDS, design_hash, layout_family
from aerodeck.grammar.geometry import reference_values
from aerodeck.validate import gallery

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BANK = ROOT / "fixedwing/bank/bank_v0.pt"
DEFAULT_OUT = ROOT / "aerodeck/validate/reports/bank_gallery"
RUN = ("uv", "run", "--no-sync", "--extra", "aero", "--extra", "data", "--with", "plotly==7.2.0",
       "--with", "trimesh==5.2.2", "python", "-m", "aerodeck.validate.bank_gallery")
# Job E requests about 16 airframes, including two random rows, under 20 MB.
CARD_TARGET, RANDOM_COUNT, REPORT_BYTES = 16, 2, 20_000_000
EXTREMES = ("Largest span", "Highest wing loading", "Most swept", "Smallest span")
# Job E allows these four extremes. Spread the choices across the families.
FAMILY_EXTREME = {"conventional": 0, "v-tail": 1, "tailless": 2, "tandem": 3, "canard": 3, "twin-fin": 1}


def load_bank(path):
    bank = torch.load(path, map_location="cpu", weights_only=True)
    raw = bank["raw"]
    if bank["raw_fields"] != list(RAW_FIELDS) or raw.ndim != 2 or raw.shape[1] != len(RAW_FIELDS):
        raise ValueError("Bank raw fields must match the current geometry grammar")
    keys = bank["design_hash"]
    layouts = bank["layout_family"]
    if len(layouts) != len(raw) or len(keys) != len(raw) or len(set(keys)) != len(keys):
        raise ValueError("Bank hashes and layout families must align with raw rows, with unique hashes")
    flags = list(bank["gate_flags"].values())
    if not flags or any(flag.shape != (len(raw),) or flag.dtype != torch.bool for flag in flags):
        raise ValueError("Bank must have Boolean gate flags aligned with raw rows")
    keep = torch.stack(flags).all(dim=0)
    if not keep.any():
        raise ValueError("No fixed-wing designs pass all stored gates")
    raw = raw[keep]
    keys = np.asarray(keys)[keep.numpy()]
    layouts = np.asarray(layouts)[keep.numpy()]
    if design_hash(raw.numpy()) != keys.tolist():
        raise ValueError("Passing bank hashes disagree with their raw vectors")
    return bank, raw, keys, layouts


@torch.no_grad()
def select_designs(raw, keys, layouts, seed):
    area, span, _, x_ref = reference_values(raw)
    # The O2 takeoff-mass model is independent of the battery station. The
    # reference station suffices for ranking mass without rebuilding decks.
    mass = mass_properties(raw, x_ref, load_catalogue())["mass"].numpy()
    area, span = area.numpy(), span.numpy()
    raw = raw.numpy()
    loading = mass * gallery.GRAVITY / area
    sweep = np.abs(raw[:, FIELD_INDEX["wing_sweep"]])
    scores = (span, loading, sweep, -span)
    if not np.isfinite(np.stack(scores)).all():
        raise ValueError("A passing bank row has a non-finite selection metric")

    selected = []
    remaining = np.ones(len(raw), dtype=bool)

    def add(index, reason):
        family = layouts[index]
        key = keys[index]
        title = f"{gallery.LAYOUTS.get(family, family)} · {key[:8]}"
        caption = reason.removesuffix(" across remaining bank")
        selected.append(gallery.Selection(
            f"{family}-{key}", title, reason, raw[index], key, family,
            f"{mass[index]:.2f} kg · {caption}",
        ))
        remaining[index] = False

    families = dict.fromkeys((*gallery.LAYOUTS, *sorted(set(layouts))))
    for family in families:
        eligible = layouts == family
        rows = np.flatnonzero(eligible)
        if not rows.size:
            continue
        ordered = rows[np.lexsort((keys[rows], span[rows]))]
        add(ordered[(len(ordered) - 1) // 2], "Median span")
        metric = FAMILY_EXTREME.get(family, 0)
        extreme = gallery.best_row(scores[metric], keys, eligible & remaining)
        if extreme is not None:
            add(extreme, EXTREMES[metric])

    # Reserve the requested random slots. Fill any gap with distinct extremes
    # across the remaining bank, in the order given in Job E.
    reserve = min(RANDOM_COUNT, int(remaining.sum()))
    extra = min(CARD_TARGET - len(selected) - reserve, int(remaining.sum()) - reserve)
    metrics = cycle(range(len(EXTREMES)))
    for _ in range(extra):
        metric = next(metrics)
        index = gallery.best_row(scores[metric], keys, remaining)
        add(index, f"{EXTREMES[metric]} across remaining bank")

    random_pool = sorted(np.flatnonzero(remaining), key=keys.__getitem__)
    for index in Random(seed).sample(random_pool, reserve):
        add(index, "Random sample")
    return selected


def triangulate(mesh):
    quads, colors = mesh
    vertices = quads.reshape(-1, 3).astype(np.float32)
    # Match AeroSandbox's split across the second and fourth quad vertices.
    offsets = np.arange(0, len(vertices), 4, dtype=np.int32)
    faces = (offsets[:, None, None] + [[0, 1, 3], [1, 2, 3]]).reshape(-1, 3).astype(np.int32)
    a, b, c = vertices[faces].transpose(1, 0, 2)
    # Nose and tail point sections yield zero-area triangles in the quad mesh.
    keep = np.any(np.cross(b - a, c - a) != 0, axis=1)
    return vertices, faces[keep], np.repeat(colors, 2, axis=0)[keep]


def write_glb(path, vertices, faces, quad_colors):
    # AeroSandbox (aft, right, up) to glTF Y-up by a right-handed rotation.
    positions = vertices[:, (0, 2, 1)] * [1, 1, -1]
    # Keep patches flat-colored and use two-sided materials for reflected wings.
    visual = TextureVisuals(material=PBRMaterial(doubleSided=True, metallicFactor=0.0, roughnessFactor=1.0))
    visual.vertex_attributes["color"] = to_rgba(np.repeat(srgb_to_linear(quad_colors), 4, axis=0))
    mesh = trimesh.Trimesh(vertices=positions, faces=faces, visual=visual, process=False)
    path.write_bytes(export_glb(mesh, include_normals=False))


def viewer_trace(selection, vertices, faces, colors, visible):
    x, y, z = vertices.T
    i, j, k = faces.T
    rgb = np.rint(colors * 255).astype(int)
    return go.Mesh3d(
        x=x, y=y, z=z, i=i, j=j, k=k,
        facecolor=[f"#{r:02x}{g:02x}{b:02x}" for r, g, b in rgb],
        name=selection.title, visible=visible, hoverinfo="skip", flatshading=True,
        lighting={"ambient": 0.94, "diffuse": 0.12, "specular": 0},
    )


def measurements(selection, balance):
    area, span, _, _ = reference_values(selection.raw)
    return span, balance.mass, balance.mass * gallery.GRAVITY / area


def write_viewer(path, traces, cards, rho, counts):
    fig = go.Figure(traces)
    fig.update_layout(
        template="none", paper_bgcolor=gallery.PAPER, margin={"l": 0, "r": 0, "t": 0, "b": 0},
        scene={
            "bgcolor": gallery.PAPER, "aspectmode": "data", "dragmode": "orbit",
            "xaxis": {"visible": False}, "yaxis": {"visible": False}, "zaxis": {"visible": False},
            "camera": {"eye": {"x": -1.15, "y": -1.55, "z": 1.10}, "projection": {"type": "orthographic"}},
        },
    )
    plot = fig.to_html(
        full_html=False, include_plotlyjs=True, div_id="airframe", default_height="100%",
        config={"displaylogo": False, "responsive": True, "scrollZoom": True},
        post_script="""
const plot = document.getElementById('airframe');
const picker = document.getElementById('design');
const camera = structuredClone(plot.layout.scene.camera);
picker.addEventListener('change', () => {
    const current = picker.selectedIndex;
    document.querySelectorAll('.specs').forEach((entry, i) => entry.hidden = i !== current);
    Plotly.update(plot, {visible: plot.data.map((_, i) => i === current)}, {
        'scene.camera': structuredClone(camera),
        'scene.xaxis.autorange': true, 'scene.yaxis.autorange': true, 'scene.zaxis.autorange': true
    });
});
picker.disabled = false;
""",
    )
    options, entries = [], []
    for index, (selection, _, balance) in enumerate(cards):
        span, mass, loading = measurements(selection, balance)
        options.append(f'<option>{escape(selection.title)}</option>')
        entries.append(f"""<section class="specs"{' hidden' if index else ''}>
  <h2>{escape(selection.title)}</h2>
  <p>{escape(selection.reason)}</p>
  <dl><dt>Span</dt><dd>{span:.2f} m</dd><dt>Takeoff mass</dt><dd>{mass:.2f} kg</dd>
  <dt>Wing loading</dt><dd>{loading:.1f} N/m²</dd></dl>
</section>""")
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fixed-wing design bank</title>
<style>
  :root {{ color: {gallery.INK}; background: {gallery.PAPER}; font: 16px/1.45 Georgia, serif; }}
  * {{ box-sizing: border-box; }}
  body {{ max-width: 1536px; margin: auto; padding: clamp(16px, 4vw, 56px); }}
  header {{ border-top: 4px solid currentColor; padding-top: 12px; }}
  h1 {{ margin: 0; font-size: clamp(2.1rem, 5.5vw, 4.5rem); line-height: 1.05; letter-spacing: -.045em; }}
  header p, aside p, dt, figcaption {{ color: {gallery.MUTED}; }}
  header p, label, select, dl, figcaption {{ font-family: ui-monospace, Menlo, monospace; font-size: .85rem; }}
  main {{ border-block: 1px solid {gallery.MUTED}; display: grid; grid-template-columns: minmax(0, 310px) 1fr; }}
  aside {{ padding: 24px; background: {gallery.CARD}; }}
  label {{ display: block; font-weight: bold; margin-bottom: 6px; }}
  select {{ width: 100%; padding: 9px; color: inherit; background: {gallery.PAPER}; border: 1px solid currentColor; }}
  h2 {{ font-size: 1.3rem; margin: 28px 0 0; }}
  aside p {{ margin: 3px 0 16px; }}
  dl {{ display: grid; grid-template-columns: 1fr auto; margin: 0; }}
  dt, dd {{ margin: 0; padding: .5em 0; border-top: 1px solid #cbd2cd; }}
  dd {{ text-align: right; }}
  figure {{ margin: 0; min-width: 0; }}
  .viewport {{ height: clamp(340px, 58vh, 680px); }}
  figcaption {{ padding: 8px 16px 12px; }}
  @media (max-width: 740px) {{ main {{ grid-template-columns: minmax(0, 1fr); }} aside {{ padding: 16px; }} }}
</style>
</head><body>
<header><h1>Fixed-wing design bank</h1>
<p>{len(cards)} airframes from {sum(counts.values()):,} gated designs · {rho:g} kg/m³</p></header>
<main>
<aside><label for="design">Choose an airframe</label><select id="design" disabled>{''.join(options)}</select>
<div aria-live="polite">{''.join(entries)}</div></aside>
<figure><div class="viewport">{plot}</div><figcaption>Drag to orbit · Scroll or pinch to zoom</figcaption></figure>
</main>
</body></html>
"""
    path.write_text(page, encoding="utf-8")


def repo_path(path):
    absolute = path.resolve()
    return str(absolute.relative_to(ROOT) if absolute.is_relative_to(ROOT) else path)


def write_readme(path, opts, bank, counts, cards):
    with opts.bank.open("rb") as file:
        digest = file_digest(file, "sha256").hexdigest()
    bank_path = repo_path(opts.bank)
    retrieve = ""
    if bank_path == "runs/bank_v0.pt":
        retrieve = "mkdir -p runs\nscp aether:airleague/fixedwing/bank/bank_v0.pt runs/bank_v0.pt\n"
    command = join((*RUN, "--bank", bank_path, "--out", repo_path(opts.out), "--seed", str(opts.seed)))
    rows = []
    for selection, _, balance in cards:
        span, mass, loading = measurements(selection, balance)
        family = gallery.LAYOUTS.get(selection.layout, selection.layout)
        stem = selection.slug
        rows.append(f"| {family} | `{selection.key}` | {selection.reason} | {span:.3f} | {mass:.3f} | "
                    f"{loading:.1f} | [PNG]({stem}.png) · [GLB]({stem}.glb) |")
    path.write_text(f"""# Fixed-wing design bank gallery

[Contact sheet](gallery.png) · [Interactive 3D viewer](viewer.html)

The bank at `{bank_path}` contains {len(bank['raw']):,} rows at {bank['rho']:g} kg/m³. The gallery draws from
{sum(counts.values()):,} rows that pass every stored gate. The bank SHA-256 is `{digest}`.

The gallery shows each present family's lower median by main-wing span and an extreme from its remaining
rows. It also shows two seeded random rows and, where needed, bank-wide extremes from the remaining
rows. Wing loading uses standard gravity, O2 analytic takeoff mass, and main-wing reference area.
Sweep is the absolute main-wing leading-edge angle. Design hashes break ties.

Each PNG uses its own scale. The individual PNGs include scale bars and show the estimated center of
gravity and neutral point using an AeroBuildup calculation at {gallery.BALANCE_SPEED:g} m/s. The meshes
show the grammar's neutral airframe and control-surface patches. GLB coordinates are in meters with Y up.
Open `viewer.html` directly in a browser to orbit and zoom every model offline.

## Airframes

| Family | Design hash | Selection | Span (m) | Mass (kg) | Wing loading (N/m²) | Files |
| --- | --- | --- | ---: | ---: | ---: | --- |
{chr(10).join(rows)}

## Regenerate

From the repo root, set up the Python environment with `uv sync --extra aero --extra data --extra dev`.
Use the exact bank identified above. The generator reads the design vectors and saved gate flags directly.
See the [design bank build instructions](../../../../fixedwing/bank/README.md) for how the bank was made.

```sh
{retrieve}{command}
```
""", encoding="utf-8")


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=0, help="Seed for the two random selections")
    opts = parser.parse_args(argv)

    started = perf_counter()
    bank, raw, keys, layouts = load_bank(opts.bank)
    counts = Counter(layouts)
    print(f"Loaded {len(raw):,} passing airframes from {opts.bank}: {dict(counts)}", flush=True)
    selections = select_designs(raw, keys, layouts, opts.seed)
    if layout_family(np.stack([item.raw for item in selections])) != [item.layout for item in selections]:
        raise ValueError("Selected bank layout labels disagree with their raw vectors")
    opts.out.mkdir(parents=True, exist_ok=True)
    cards, traces = [], []
    for selection in selections:
        png = opts.out / f"{selection.slug}.png"
        mesh, balance = gallery.render_aircraft(selection.raw, png, title=selection.title, subtitle=selection.reason)
        vertices, faces, colors = triangulate(mesh)
        write_glb(opts.out / f"{selection.slug}.glb", vertices, faces, mesh[1])
        traces.append(viewer_trace(selection, vertices, faces, colors, visible=not cards))
        cards.append((selection, mesh, balance))
        print(f"Rendered {selection.title} · {selection.reason} · {len(faces):,} triangles", flush=True)

    gallery.write_contact_sheet(opts.out / "gallery.png", cards)
    write_viewer(opts.out / "viewer.html", traces, cards, bank["rho"], counts)
    write_readme(opts.out / "README.md", opts, bank, counts, cards)
    size = sum(path.stat().st_size for path in opts.out.rglob("*") if path.is_file())
    if size >= REPORT_BYTES:
        raise ValueError(f"Gallery exceeds the requested size budget: {size:,} B in {opts.out}")
    print(f"Wrote {len(cards)} airframes to {opts.out} ({size:,} B, {perf_counter() - started:.1f} s)", flush=True)


if __name__ == "__main__":
    main()
