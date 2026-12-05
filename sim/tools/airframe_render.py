"""Render AeroDeck bank rows as an offline 3D viewer and 2400 × 1350 PNGs."""

import argparse
import json
import platform
import re
import shutil
import subprocess
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image

from aerodeck.analytic.catalogue import load as load_catalogue
from aerodeck.analytic.mass import mass_properties
from aerodeck.grammar import FIELD_INDEX, N_RAW, RAW_FIELDS, build_airplane, design_hash, layout_family
from fixedwing.api import LOAD_MAX

ROOT = Path(__file__).resolve().parents[2]
THREE = ROOT / "external/cfsim/viz/vendor/three-0.170.0"
MAC_CHROME = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
SHOTS = ("hero", "top", "side")
PNG_SIZE = (2400, 1350)
LAYOUTS = {
    "conventional": "Conventional",
    "tailless": "Tailless",
    "tandem": "Tandem",
    "canard": "Canard",
    "v-tail": "V-tail",
    "twin-fin": "Twin-fin",
}

# Render sampling only. The dimensions and section placements come from AeroDeck.
CHORD_SAMPLES = 49
FUSELAGE_SAMPLES = 64


def world_coords(points):
    """Rotate AeroSandbox's aft/right/up frame into three.js Y-up, in metres."""
    return np.asarray(points)[..., (0, 2, 1)] * [1, 1, -1]


def mesh_data(points, quads, surfaces):
    """Retain shared vertices for smooth normals, with separate face materials."""
    faces = quads[:, [[0, 1, 3], [1, 2, 3]]].reshape(-1, 3)
    tags = np.repeat(surfaces, 2)
    # Point sections and zero-thickness edges can generate degenerate triangles.
    a, b, c = points[faces].transpose(1, 0, 2)
    keep = np.any(np.cross(b - a, c - a) != 0, axis=1)
    points, remap = np.unique(points, axis=0, return_inverse=True)
    faces = remap[faces[keep]]
    tags = tags[keep]
    order = np.argsort(tags, kind="stable")
    names, starts, counts = np.unique(tags[order], return_index=True, return_counts=True)
    return {
        "positions": world_coords(points).round(7).ravel().tolist(),
        "indices": faces[order].ravel().tolist(),
        "groups": [(3 * int(start), 3 * int(count), str(name))
                   for name, start, count in zip(names, starts, counts, strict=True)],
    }


def wing_data(wing):
    hinges = np.array([min((c.hinge_point for c in s.control_surfaces), default=np.inf)
                       for s in wing.xsecs[:-1]])
    # Include every physical hinge in the grid so paint follows its geometry.
    all_hinges = [c.hinge_point for s in wing.xsecs[:-1] for c in s.control_surfaces]
    grid = np.unique(np.r_[.5 * (1 - np.cos(np.linspace(0, np.pi, CHORD_SAMPLES))), all_hinges])

    def spacing(start, end, _):
        return grid if start < end else grid[::-1]

    points, faces = wing.mesh_body(
        chordwise_resolution=len(grid) - 1,
        chordwise_spacing_function_per_side=spacing,
        mesh_symmetric=False,
    )
    mids = (grid[1:] + grid[:-1]) / 2
    # AeroSandbox 4.2.10 emits upper/lower skins, alternating root/tip
    # caps, then trailing edges. Discard the interior root caps at the mirror.
    skins = (np.r_[mids[::-1], mids][None, :] >= hinges[:, None]).ravel()
    caps = (mids[::-1, None] >= hinges[[0, -1]]).ravel()
    trailing = np.isfinite(hinges)
    controls = np.r_[skins, caps, trailing]
    if wing.symmetric:
        root_caps = len(skins) + 2 * np.arange(len(mids))
        faces = np.delete(faces, root_caps, axis=0)
        controls = np.delete(controls, root_caps)
        # Reflection reverses winding. Put both halves in one indexed mesh.
        faces = np.concatenate((faces, faces[:, ::-1] + len(points)))
        points = np.concatenate((points, points * [1, -1, 1]))
        controls = np.tile(controls, 2)
    base = "fin" if wing.name.startswith("fin_") else ("tail" if wing.name == "second" else "wing")
    return mesh_data(points, faces, np.where(controls, "control", base))


def propeller(raw, catalogue):
    """Describe the exact swept disc using the DeckBuilder thrust convention."""
    field = FIELD_INDEX
    part = catalogue.props[int(raw[field["prop"]])]
    pusher = bool(raw[field["pusher"]])
    angle = np.deg2rad(float(raw[field["thrust_angle"]]))
    return {
        "part": f"APC {part['id']}",
        "mount": "Pusher" if pusher else "Tractor",
        "diameter": part["diameter_m"],
        "origin": world_coords([float(raw[field["fus_length"]]) if pusher else 0.0,
                                0.0, -float(raw[field["thrust_offset"]])]).tolist(),
        "normal": world_coords([-np.cos(angle), 0.0, np.sin(angle)]).tolist(),
    }


@cache
def load_bank(path):
    bank = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(bank, torch.Tensor):
        bank = {"raw": bank}
    if not isinstance(bank, dict) or not isinstance(bank.get("raw"), torch.Tensor):
        raise TypeError(f"{path} must contain a raw tensor or a mapping with a 'raw' tensor")
    if "raw_fields" in bank and list(bank["raw_fields"]) != list(RAW_FIELDS):
        raise ValueError(f"{path} raw fields do not match the geometry grammar")
    rows = torch.atleast_2d(bank["raw"])
    if rows.ndim != 2 or rows.shape[1] != N_RAW:
        raise ValueError(f"{path} raw tensor must have {N_RAW} columns")
    return bank, rows


def available_number(value):
    return float(value) if value is not None and np.isfinite(float(value)) else None


@torch.no_grad()
def read_design(path, row):
    bank, rows = load_bank(path)
    if not 0 <= row < len(rows):
        raise ValueError(f"row {row} is outside {path} (0–{len(rows) - 1})")
    raw = rows[row].to(torch.float32)
    if not raw.isfinite().all():
        raise ValueError(f"{path} row {row} contains non-finite raw fields")
    layout = layout_family(raw.numpy())[0]
    plane = build_airplane(raw.numpy())
    catalogue = load_catalogue()
    # O2 gross mass is independent of battery placement, so x_ref suffices.
    x_ref = raw.new_tensor([-plane.xyz_ref[0]])
    mass = mass_properties(raw[None], x_ref, catalogue)["mass"][0]
    # A truth bank can contain both sets of results. Report the truth value
    # when present, including its NaN sentinel for an unknown stall speed.
    truth = bank.get("truth_diagnostics", {})
    speed_source = "Truth" if "v_s" in truth else "Surrogate"
    speeds = truth.get("v_s", bank.get("diagnostics", {}).get("v_s"))
    speed = available_number(speeds[row]) if speeds is not None else None
    prop = propeller(raw, catalogue)
    meshes = [wing_data(wing) for wing in plane.wings]
    for fuselage in plane.fuselages:
        points, quads = fuselage.mesh_body(tangential_resolution=FUSELAGE_SAMPLES)
        meshes.append(mesh_data(points, quads, np.full(len(quads), "fuselage")))
    return {
        "source": path.name,
        "row": row,
        "hash": design_hash(raw.numpy())[0],
        "layout": LAYOUTS[layout],
        "slug": f"row-{row}-{layout}",
        "span": float(plane.b_ref),
        "mass": available_number(mass),
        "stall": speed,
        "stallSource": speed_source if speed is not None else None,
        "maxLoad": LOAD_MAX,
        "rho": available_number(bank.get("rho")),
        "meshes": meshes,
        "prop": prop,
    }


def write_viewer(path, designs, compare=False):
    library = (THREE / "build/three.module.js").read_text(encoding="utf-8")
    controls = (THREE / "examples/jsm/controls/OrbitControls.js").read_text(encoding="utf-8")
    # OrbitControls is inlined into the vendored three.js module's scope.
    controls = re.sub(r"^import\s+\{[^}]+\}\s+from 'three';", "", controls, count=1)
    controls = controls.replace("export { OrbitControls };", "return OrbitControls;")
    data = json.dumps({"designs": designs, "compare": compare}, separators=(",", ":"), allow_nan=False)
    page = PAGE.replace("/*THREE*/", library)
    page = page.replace("/*CONTROLS*/", controls).replace("/*VIEWER*/", VIEWER)
    path.write_text(page.replace("/*DATA*/", data.replace("<", "\\u003c")), encoding="utf-8")


def chrome_command():
    if MAC_CHROME.is_file():
        if platform.machine() == "arm64":
            # An Intel uv launcher can make a universal Chrome select Rosetta
            # even when the resolved uv Python interpreter is arm64.
            return ("/usr/bin/arch", "-arm64", str(MAC_CHROME))
        return (str(MAC_CHROME),)
    for name in ("google-chrome", "chromium", "chromium-browser"):
        executable = shutil.which(name)
        if executable:
            return (executable,)
    raise ValueError("PNG export requires Google Chrome or Chromium")


def write_shots(viewer, designs, chrome):
    width, height = PNG_SIZE
    with TemporaryDirectory(prefix="airframe-chrome-") as profile:
        # Use a fresh profile and the software GPU so PNG export is repeatable
        # on a Mac without disturbing an existing Chrome session.
        for index, design in enumerate(designs):
            for view in SHOTS:
                output = viewer.with_name(f"{design['slug']}-{view}.png").resolve()
                url = f"{viewer.resolve().as_uri()}?shot={view}&design={index}"
                result = subprocess.run([
                    *chrome, "--headless", "--no-first-run", "--no-default-browser-check", "--disable-default-apps",
                    "--enable-unsafe-swiftshader", "--use-angle=swiftshader",
                    f"--user-data-dir={profile}", f"--window-size={width // 2},{height // 2}",
                    "--force-device-scale-factor=2", "--hide-scrollbars", "--timeout=5500",
                    "--dump-dom", f"--screenshot={output}", url,
                ], check=False, capture_output=True, text=True, timeout=40)
                if result.returncode or 'data-render="ready"' not in result.stdout or not output.is_file():
                    status = re.search(r'data-render="([^"]+)"', result.stdout)
                    detail = status.group(1) if status else result.stderr.strip()[-500:]
                    raise ValueError(f"Chrome could not render {output.name}: {detail}")
                with Image.open(output) as image:
                    if image.size != PNG_SIZE:
                        raise ValueError(f"{output.name} is {image.size}, expected {PNG_SIZE}")
                print(output, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--bank", type=Path, help="Bank containing raw design rows")
    mode.add_argument("--compare", nargs=4, metavar=("BANK_A", "ROW_A", "BANK_B", "ROW_B"),
                      help="Write a linked before/after viewer for two bank rows")
    parser.add_argument("--rows", nargs="+", type=int, help="Zero-based row indices for --bank")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    args = parser.parse_args(argv)
    if (args.bank is None) != (args.rows is None):
        parser.error("--bank and --rows must be used together")
    try:
        if args.compare:
            bank_a, row_a, bank_b, row_b = args.compare
            designs = [read_design(Path(bank_a).resolve(), int(row_a)),
                       read_design(Path(bank_b).resolve(), int(row_b))]
        else:
            chrome = chrome_command()
            designs = [read_design(args.bank.resolve(), row) for row in dict.fromkeys(args.rows)]
        args.out.mkdir(parents=True, exist_ok=True)
        viewer = args.out / ("compare.html" if args.compare else "viewer.html")
        write_viewer(viewer, designs, compare=bool(args.compare))
        print(viewer, flush=True)
        if args.bank is not None:
            write_shots(viewer, designs, chrome)
    except (OSError, TypeError, ValueError, subprocess.TimeoutExpired) as exc:
        parser.exit(1, f"airframe_render: {exc}\n")


PAGE = """<!doctype html>
<!-- three.js r170 and OrbitControls
Copyright 2010-2024 Three.js Authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE. -->
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Airframes / Airleague</title>
<style>
  :root {
    color-scheme: light;
    --ink: #172729;
    --muted: #4d5e5f;
    --paper: #f3f0e8;
    --rule: #bdc3ba;
    --accent: #315d53;
    --lit: #f5eee1;
    --mono: "IBM Plex Mono", "SF Mono", Menlo, monospace;
    font: 16px/1.4 "Avenir Next", "Trebuchet MS", sans-serif;
    color: var(--ink);
    background: var(--paper);
  }
  * { box-sizing: border-box; }
  [hidden] { display: none !important; }
  body { margin: 0 auto; max-width: 1600px; padding: 28px clamp(16px, 4vw, 60px); }
  h1, h2, p, dl, dd { margin: 0; }
  h1, h2 { font-family: "Iowan Old Style", Palatino, Georgia, serif; font-weight: 500; }
  header { border-top: 3px solid var(--ink); padding: 16px 0 17px; }
  .masthead, .card-head, .ident, footer, dt, .ruler, #shot-view { font: .72rem/1.45 var(--mono); }
  .masthead { text-transform: uppercase; letter-spacing: .2em; color: var(--accent); }
  h1 { font-size: clamp(3rem, 7.1vw, 6rem); letter-spacing: -.065em; line-height: .97; }
  .toolbar { display: flex; flex-wrap: wrap; align-items: end; justify-content: space-between; gap: 14px; }
  .actions, .presets { display: flex; flex-wrap: wrap; gap: 5px; align-items: center; }
  button, select {
    color: inherit; background: var(--paper); border: 1px solid var(--rule); border-radius: 3px;
    padding: 8px 11px; font: 600 .84rem/1.2 "Avenir Next", "Trebuchet MS", sans-serif;
  }
  button, select { cursor: pointer; }
  button:hover, select:hover { border-color: var(--accent); }
  button[aria-pressed="true"] { background: var(--ink); border-color: var(--ink); color: var(--lit); }
  :focus-visible { outline: 2px solid #427865; outline-offset: 3px; }
  main { border-top: 1px solid var(--rule); padding-top: 14px; }
  #panes { display: grid; gap: 12px; grid-template-columns: minmax(0, 1fr); }
  #panes.paired { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .pane { min-width: 0; }
  .card-head { display: flex; align-items: center; justify-content: space-between; min-height: 40px; gap: 8px; }
  .role { text-transform: uppercase; letter-spacing: .12em; color: var(--accent); }
  .card-head select { max-width: 100%; text-overflow: ellipsis; }
  .stage {
    position: relative; isolation: isolate; overflow: hidden; height: clamp(320px, 48vh, 665px);
    background: radial-gradient(ellipse at 47% 35%, #4d676b 0%, #324d53 42%, #1a3037 100%);
  }
  .viewport { position: absolute; inset: 0; }
  .viewport canvas { display: block; width: 100%; height: 100%; cursor: grab; touch-action: none; }
  .viewport canvas:active { cursor: grabbing; }
  .ruler { position: absolute; right: 20px; bottom: 17px; color: var(--lit); text-align: center; pointer-events: none; }
  .ruler span { display: block; border: 1px solid currentColor; border-top: 0; height: 5px; margin-top: 4px; }
  .caption { padding: 15px 0 12px; }
  .caption h2 { font-size: clamp(1.8rem, 3vw, 2.7rem); line-height: 1.1; letter-spacing: -.035em; }
  .ident { margin-top: 5px; color: var(--muted); overflow-wrap: anywhere; }
  .metrics { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; margin-top: 14px; }
  .metric { border-top: 1px solid var(--rule); padding-top: 7px; }
  dt { color: var(--muted); }
  dd { font-family: "Iowan Old Style", Palatino, Georgia, serif; font-size: clamp(1.12rem, 2.5vw, 1.7rem); white-space: nowrap; }
  footer {
    display: flex; flex-wrap: wrap; justify-content: space-between; gap: 7px 22px; color: var(--muted);
    border-top: 1px solid var(--rule); padding-top: 12px;
  }
  .prop { margin-top: 6px; font-size: .8rem; color: var(--muted); }
  #error { padding: 18px; background: #fff7e5; }
  #shot-view { display: none; }
  @media (max-width: 760px) {
    body { padding-top: 16px; }
    #panes.paired { grid-template-columns: minmax(0, 1fr); }
    .card-head { min-height: 42px; }
    .stage { height: clamp(300px, 52vh, 440px); }
    .ident { font-size: .64rem; }
  }
  body.shot { max-width: none; margin: 0; padding: 0; color: var(--lit); background: #1a3037; }
  .shot header, .shot footer, .shot .card-head { display: none; }
  .shot main { border: 0; padding: 0; }
  .shot .pane { position: relative; height: 100vh; }
  .shot .stage { height: 100%; }
  .shot .viewport { inset: 66px 42px 100px; }
  .shot .caption { position: absolute; inset: 25px 44px 20px; pointer-events: none; padding: 0; }
  .shot .caption h2 { font-size: 40px; }
  .shot .ident, .shot .prop, .shot dt { color: #dce3d9; }
  .shot .ident { margin-top: 5px; }
  .shot .prop { position: absolute; top: 0; right: 0; text-align: right; }
  .shot .metrics { position: absolute; left: 0; bottom: 0; width: 56%; gap: 19px; }
  .shot .metric { border-color: #6e8a8c; }
  .shot .ruler { right: 44px; bottom: 29px; }
  .shot #shot-view {
    display: block; position: absolute; top: 48px; right: 44px;
    color: #f4bd8e; text-transform: uppercase; letter-spacing: .12em;
  }
</style>
</head>
<body>
<header>
  <div class="masthead">Airleague / AeroDeck</div>
  <div class="toolbar">
    <h1 id="title">Airframes</h1>
    <div class="actions">
      <div class="presets" role="group" aria-label="Camera view">
        <button type="button" data-view="hero" aria-pressed="true">3/4</button>
        <button type="button" data-view="top" aria-pressed="false">Top</button>
        <button type="button" data-view="side" aria-pressed="false">Side</button>
      </div>
      <button type="button" id="compare" aria-pressed="false" hidden>Compare</button>
    </div>
  </div>
</header>
<main>
  <p id="error" role="alert" hidden></p>
  <noscript>Enable JavaScript to view the airframes.</noscript>
  <div id="panes"></div>
</main>
<footer>
  <p id="instructions">Drag to orbit · Scroll or pinch to zoom</p>
  <p>Copper surfaces indicate control patches. The outlined disc shows propeller sweep.</p>
</footer>
<div id="shot-view" aria-hidden="true"></div>
<template id="pane">
  <article class="pane">
    <div class="card-head">
      <span class="role"></span>
      <select aria-label="Airframe"></select>
    </div>
    <div class="stage">
      <div class="viewport"></div>
      <div class="ruler" aria-label="Scale"><output></output><span></span></div>
    </div>
    <section class="caption">
      <h2></h2>
      <p class="ident"></p>
      <dl class="metrics" aria-live="polite">
        <div class="metric"><dt>Main span</dt><dd data-metric="span"></dd></div>
        <div class="metric"><dt>Takeoff mass</dt><dd data-metric="mass"></dd></div>
        <div class="metric"><dt>Stall speed V<sub>S</sub></dt><dd data-metric="stall"></dd></div>
        <div class="metric"><dt>Max load</dt><dd data-metric="maxLoad"></dd></div>
      </dl>
      <p class="prop"></p>
    </section>
  </article>
</template>
<script type="application/json" id="airframes">/*DATA*/</script>
<script type="module">
/*THREE*/
const StudioOrbitControls = (() => {
/*CONTROLS*/
})();
try {
/*VIEWER*/
} catch (error) {
  document.documentElement.dataset.render = error.message;
  const output = document.getElementById("error");
  output.hidden = false;
  output.textContent = "Unable to open the 3D viewer. " + error.message;
  console.error(error);
}
</script>
</body>
</html>
"""


VIEWER = r"""
const data = JSON.parse(document.getElementById("airframes").textContent);
const params = new URLSearchParams(location.search);
const angles = {
  hero: new Vector3(-1.26, 1.39, 1.68).normalize(),
  top: new Vector3(.0001, 1, 0).normalize(),
  side: new Vector3(0, 0, 1),
};
const shot = Object.hasOwn(angles, params.get("shot")) ? params.get("shot") : null;
const selected = Number(params.get("design"));
const firstIndex = Number.isInteger(selected) && selected >= 0 && selected < data.designs.length ? selected : 0;
const directions = {hero: "Three-quarter", top: "Top / orthographic", side: "Side / orthographic"};
const wrapper = document.getElementById("panes");
const toggle = document.getElementById("compare");
const template = document.getElementById("pane");
const buttons = [...document.querySelectorAll("[data-view]")];

let preset = shot || "hero";
let paired = data.compare && !shot;
let views = [];
let syncing = false;
let pixelsPerMeter = 1;

const colors = {wing: 0xe1d9c6, tail: 0x73a99e, fin: 0x73a99e, fuselage: 0xb2c7c8, control: 0xc56c3d};
const materials = Object.fromEntries(Object.entries(colors).map(([name, color]) => [
  name, new MeshStandardMaterial({color, roughness: .50, metalness: .07, side: DoubleSide}),
]));
const glass = new MeshBasicMaterial({
  color: 0xf1ba84, opacity: .12, transparent: true, side: DoubleSide, depthWrite: false,
});
const rim = new LineBasicMaterial({color: 0xf1ba84, opacity: .9, transparent: true});

function makeModel(design) {
  const model = new Group();
  const points = [];
  for (const source of design.meshes) {
    const geometry = new BufferGeometry();
    geometry.setAttribute("position", new Float32BufferAttribute(source.positions, 3));
    geometry.setIndex(source.indices);
    geometry.computeVertexNormals();
    const paint = source.groups.map(([start, count, name], index) => {
      geometry.addGroup(start, count, index);
      return materials[name];
    });
    const mesh = new Mesh(geometry, paint);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    model.add(mesh);
    for (let i = 0; i < source.positions.length; i += 3) {
      points.push(new Vector3().fromArray(source.positions, i));
    }
  }
  const prop = design.prop;
  const disc = new Group();
  const discGeometry = new CircleGeometry(prop.diameter / 2, 96);
  disc.add(new Mesh(discGeometry, glass));
  const discPoints = discGeometry.getAttribute("position");
  const edge = [];
  for (let i = 1; i < discPoints.count - 1; i++) {
    edge.push(new Vector3().fromBufferAttribute(discPoints, i));
  }
  disc.add(new LineLoop(new BufferGeometry().setFromPoints(edge), rim));
  disc.position.fromArray(prop.origin);
  disc.quaternion.setFromUnitVectors(new Vector3(0, 0, 1), new Vector3().fromArray(prop.normal).normalize());
  model.add(disc);
  points.push(...edge.map(p => p.clone().applyQuaternion(disc.quaternion).add(disc.position)));

  const bounds = new Box3().setFromPoints(points);
  const center = bounds.getCenter(new Vector3());
  model.position.copy(center).negate();
  for (const point of points) point.sub(center);
  return {model, points, bottom: bounds.min.y - center.y, radius: bounds.getBoundingSphere(new Sphere()).radius};
}

const models = new Map();
function selectModel(view, index) {
  const design = data.designs[index];
  if (!models.has(index)) models.set(index, makeModel(design));
  if (view.model) view.scene.remove(view.model.instance);
  const source = models.get(index);
  view.model = {...source, instance: source.model.clone(true)};
  view.scene.add(view.model.instance);
  view.card.querySelector("h2").textContent = design.layout;
  view.card.querySelector(".ident").textContent = `${design.source} · row ${design.row} · ${design.hash}`;
  const metrics = {
    span: design.span.toFixed(2) + " m",
    mass: design.mass === null ? "—" : design.mass.toFixed(2) + " kg",
    stall: design.stall === null ? "—" : design.stall.toFixed(1) + " m/s",
    maxLoad: "+" + design.maxLoad.toFixed(1) + " g",
  };
  for (const [field, value] of Object.entries(metrics)) {
    view.card.querySelector(`[data-metric="${field}"]`).textContent = value;
  }
  view.card.querySelector('[data-metric="stall"]').title = design.stallSource === null
    ? "Stall speed unavailable for this row"
    : `${design.stallSource} envelope${design.rho === null ? "" : " at " + design.rho + " kg/m³"}`;
  view.card.querySelector('[data-metric="maxLoad"]').title = "Positive simulator structural limit";
  view.card.querySelector(".prop").textContent =
    `${design.prop.mount} · ${design.prop.part} · Ø ${(1000 * design.prop.diameter).toFixed(0)} mm sweep`;
  view.picker.value = index;
}

function makePane(index) {
  const card = template.content.firstElementChild.cloneNode(true);
  const viewport = card.querySelector(".viewport");
  const picker = card.querySelector("select");
  data.designs.forEach((design, i) => {
    const label = data.compare
      ? `${design.layout} / ${design.source} / row ${design.row}`
      : `${design.layout} / row ${design.row}`;
    picker.add(new Option(label, i));
  });
  picker.hidden = data.designs.length === 1;
  wrapper.append(card);

  const renderer = new WebGLRenderer({alpha: true, antialias: true});
  renderer.setPixelRatio(shot ? devicePixelRatio : Math.min(devicePixelRatio, 2));
  renderer.toneMapping = ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.08;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = PCFShadowMap;
  viewport.append(renderer.domElement);
  renderer.domElement.setAttribute("aria-label", "3D airframe. Drag to orbit and scroll to zoom.");
  if (!shot) renderer.domElement.tabIndex = 0;

  const scene = new Scene();
  scene.add(new HemisphereLight(0xf7f3e8, 0x67848e, 2.15));
  const light = new DirectionalLight(0xffeed5, 2.7);
  light.castShadow = true;
  light.shadow.mapSize.set(2048, 2048);
  light.shadow.radius = 5;
  light.shadow.bias = -.00025;
  scene.add(light);
  const fill = new DirectionalLight(0xb6e6ff, 1.6);
  fill.position.set(2, 2, -3);
  scene.add(fill);

  const ground = new Mesh(new PlaneGeometry(), new ShadowMaterial({opacity: .42, depthWrite: false}));
  ground.rotation.x = -Math.PI / 2;
  ground.receiveShadow = true;
  scene.add(ground);

  const camera = new OrthographicCamera(-1, 1, 1, -1, .01, 100);
  const controls = new StudioOrbitControls(camera, renderer.domElement);
  controls.enableDamping = false;
  controls.minZoom = .4;
  controls.maxZoom = 5;
  controls.enabled = !shot;
  if (!shot) controls.listenToKeyEvents(renderer.domElement);
  const view = {card, viewport, picker, renderer, camera, controls, scene, light, ground};
  selectModel(view, index);
  picker.addEventListener("change", () => {
    selectModel(view, Number(picker.value));
    fit();
  });
  controls.addEventListener("change", () => syncFrom(view));
  renderer.domElement.addEventListener("webglcontextlost", event => {
    event.preventDefault();
    const output = document.getElementById("error");
    output.hidden = false;
    output.textContent = "WebGL was interrupted. Reload to reopen the 3D viewer.";
  });
  return view;
}

function activeViews() {
  return paired ? views : views.slice(0, 1);
}

function draw(view) {
  view.renderer.render(view.scene, view.camera);
  const scale = pixelsPerMeter * view.camera.zoom;
  const goal = 96 / scale;
  const decade = 10 ** Math.floor(Math.log10(goal));
  const metres = [5, 2, 1].find(step => step * decade <= goal) * decade;
  view.card.querySelector(".ruler output").textContent = `${+metres.toPrecision(3)} m`;
  view.card.querySelector(".ruler span").style.width = `${metres * scale}px`;
}

function syncFrom(source) {
  if (syncing) return;
  syncing = true;
  for (const view of activeViews()) {
    if (view !== source) {
      // A single camera pose and zoom make both projections share metres/pixel.
      view.camera.position.copy(source.camera.position);
      view.camera.quaternion.copy(source.camera.quaternion);
      view.camera.zoom = source.camera.zoom;
      view.camera.updateProjectionMatrix();
      view.controls.target.copy(source.controls.target);
      view.controls.update();
    }
    draw(view);
  }
  syncing = false;
}

function fit() {
  const active = activeViews();
  const forward = angles[preset];
  const right = new Vector3(0, 1, 0).cross(forward).normalize();
  const up = forward.clone().cross(right);
  const radius = Math.max(...active.map(view => view.model.radius));
  const sizes = active.map(view => [view.viewport.clientWidth, view.viewport.clientHeight]);
  if (sizes.some(([w, h]) => w <= 0 || h <= 0)) return;

  // Take one screen-space fit across both designs, without resizing either mesh.
  const scales = active.map((view, i) => {
    let extentX = 0;
    let extentY = 0;
    for (const point of view.model.points) {
      extentX = Math.max(extentX, Math.abs(point.dot(right)));
      extentY = Math.max(extentY, Math.abs(point.dot(up)));
    }
    const [w, h] = sizes[i];
    return Math.min(w / (2 * extentX), h / (2 * extentY));
  });
  pixelsPerMeter = Math.min(...scales) * (shot ? .86 : .76);

  syncing = true;
  active.forEach((view, i) => {
    const [w, h] = sizes[i];
    view.renderer.setSize(w, h, false);
    const {camera, light, ground, model} = view;
    camera.left = -w / (2 * pixelsPerMeter);
    camera.right = -camera.left;
    camera.bottom = -h / (2 * pixelsPerMeter);
    camera.top = -camera.bottom;
    camera.position.copy(forward).multiplyScalar(4 * radius);
    camera.near = radius / 100;
    camera.far = 12 * radius;
    camera.zoom = 1;
    view.controls.target.set(0, 0, 0);
    camera.updateProjectionMatrix();
    view.controls.update();

    ground.position.y = model.bottom - .075 * radius;
    ground.scale.setScalar(16 * radius);
    light.position.set(-2.5, 6, 3.5).multiplyScalar(radius);
    const shadow = light.shadow.camera;
    shadow.left = shadow.bottom = -2.5 * radius;
    shadow.right = shadow.top = 2.5 * radius;
    shadow.near = radius;
    shadow.far = 12 * radius;
    shadow.updateProjectionMatrix();
    draw(view);
  });
  syncing = false;
  buttons.forEach(button => button.setAttribute("aria-pressed", String(button.dataset.view === preset)));
}

const observer = new ResizeObserver(fit);
function displayMode() {
  if (paired && !views[1]) {
    const second = makePane(1);
    views.push(second);
    observer.observe(second.viewport);
  }
  if (views[1]) views[1].card.hidden = !paired;
  wrapper.classList.toggle("paired", paired);
  views[0].card.querySelector(".role").textContent = paired ? "Before" : "Design";
  if (views[1]) views[1].card.querySelector(".role").textContent = "After";
  toggle.setAttribute("aria-pressed", String(paired));
  document.getElementById("title").textContent = paired ? "Airframe comparison" : "Airframes";
  document.getElementById("instructions").textContent = paired
    ? "Linked camera · Same scale" : "Drag to orbit · Scroll or pinch to zoom · Right-drag to pan";
  fit();
}

if (shot) {
  document.body.classList.add("shot");
  document.getElementById("shot-view").textContent = directions[shot];
}
const first = makePane(firstIndex);
views.push(first);
if (!shot) observer.observe(first.viewport);
toggle.hidden = shot !== null || data.designs.length < 2;
toggle.addEventListener("click", () => {
  paired = !paired;
  displayMode();
});
buttons.forEach(button => button.addEventListener("click", () => {
  preset = button.dataset.view;
  fit();
}));
displayMode();
document.documentElement.dataset.render = "ready";
"""


if __name__ == "__main__":
    main()
