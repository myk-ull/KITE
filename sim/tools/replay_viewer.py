"""Build an offline 3D replay and optional MP4 from native GameEnv Parquet logs."""

import argparse
import json
import math
import re
from bisect import bisect_right
from functools import cache
from pathlib import Path

import torch

from contracts.api import room_to_game
from sim.replay import read_episode
from sim.world.terrain import FlatGround

ROOT = Path(__file__).resolve().parents[2]
THREE = ROOT / "external/cfsim/ui/static/vendor/three-0.170.0"
TRACKS = {
    ("fixedwing", "truth"): "wing",
    ("quad", "truth"): "quad",
    ("quad", "estimate"): "estimate",
    ("marker", "truth"): "marker",
}
POSITION = ("x", "y", "z")
ATTITUDE = ("qw", "qx", "qy", "qz")
COLORS = {"quad": "#53e2d0", "estimate": "#c6a7f9", "marker": "#ffe07a"}
SPEED_LOW, SPEED_HIGH = "#63aaf8", "#ffd56c"
# Display glyph in body forward/right/down coordinates, scaled by the logged reach radius.
WING_SHAPE = [
    (1.25, 0, 0),
    (-0.24, 0.20, 0),
    (-0.57, 1.07, 0),
    (-0.84, 1.07, 0),
    (-0.63, 0.16, 0),
    (-1.02, 0.33, 0),
    (-1.24, 0, 0),
    (-1.02, -0.33, 0),
    (-0.63, -0.16, 0),
    (-0.84, -1.07, 0),
    (-0.57, -1.07, 0),
    (-0.24, -0.20, 0),
]


def numeric(values):
    return [round(value, 5) for value in values] if all(v is not None and math.isfinite(v) for v in values) else None


def load_episode(path, label):
    header, streams = read_episode(path)
    config = header["manifest"]["config"]
    series = {key: {} for key in TRACKS.values()}
    for row in streams:
        name = TRACKS.get((row["body"], row["kind"]))
        if name is None:
            continue
        position = numeric([row[field] for field in POSITION])
        value = position
        if name == "wing" and position is not None:
            attitude = numeric([row[field] for field in ATTITUDE])
            speed = numeric([row["airspeed"]])
            value = [*position, attitude, speed[0] if speed is not None else None]
        series[name][row["t"]] = value

    times = sorted(series["wing"])
    if not times or any(series[key].keys() != series["wing"].keys() for key in series):
        raise ValueError(f"{path}: expected synchronized fixed-wing, quad and marker tracks")
    marker = series["marker"][times[0]]
    if marker is None:
        raise ValueError(f"{path}: missing finite marker")
    room = config["world"]["room"]
    terrain = terrain_for(
        header["terrain_id"],
        header["terrain_hash"],
        header["terrain_datum_m"],
        config["world"]["terrain_path"],
    )
    return {
        "label": label,
        "terrain": header["terrain_id"],
        "terrain_key": header["terrain_hash"],
        "datum": header["terrain_datum_m"],
        "step": 1 / config["clock"]["hz"],
        "t_end": header["t_end"],
        "outcome": header["outcome"],
        "reason": header["reason"],
        "times": times,
        "marker": marker,
        "tracks": {key: [series[key][t] for t in times] for key in ("wing", "quad", "estimate")},
        "half_width": room_to_game(room["half_width_m"]),
        "band": [room_to_game(room[key]) for key in ("min_z_m", "max_z_m")],
        "reach": config["rules"]["reach_m"],
        "tag": config["rules"]["tag_m"],
    }, terrain


@cache
def terrain_for(name, digest, datum, terrain_path):
    if name == "flat" and FlatGround(datum).sha256 == digest:
        return None
    candidates = dict.fromkeys((ROOT / terrain_path, ROOT / "sim" / "terrain" / f"{name}.pt"))
    for path in candidates:
        if not path.is_file():
            continue
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["sha256"] == digest and data["datum_m"] == datum:
            return data
    raise ValueError(f"terrain {name} ({digest[:12]}) is unavailable at {', '.join(map(str, candidates))}")


def find_episodes(root):
    if (root / "header.parquet").is_file():
        return [root]
    paths = sorted(path.parent for path in root.rglob("header.parquet") if path.parent.parent.name == "episodes")
    if not paths:
        raise ValueError(f"{root}: no simulator episode directories found")
    return paths


def visible_bounds(episode):
    half = episode["half_width"]
    points = [
        episode["marker"],
        [-half, -half, 0],
        [half, half, episode["band"][1]],
        *(p[:3] for track in episode["tracks"].values() for p in track if p is not None),
    ]
    axes = list(zip(*points, strict=True))
    return [(min(axis), max(axis)) for axis in axes]


def terrain_mesh(data, close_m):
    if data is None:
        return None
    heights = data["heights"]
    mid = len(heights) // 2
    cell = data["cell_m"]
    # Keep source resolution around the recorded flights. Outside that view sample
    # every fourth row/column to fit the requested offline artifact size budget.
    detail = min(mid, math.ceil(close_m / cell))
    indices = sorted({0, len(heights) - 1, *range(0, len(heights), 4), *range(mid - detail, mid + detail + 1)})
    sampled = heights[indices][:, indices] - data["datum_m"]
    return {
        "axis": [(index - mid) * cell for index in indices],
        "height": (sampled * 100).round().to(torch.int32).flatten().tolist(),  # Centimetres, sub-DEM precision.
        "credit": data.get("credit", ""),
    }


def build_html(output, episodes, terrains):
    library = (THREE / "build/three.module.js").read_text()
    controls = (THREE / "examples/jsm/controls/OrbitControls.js").read_text()
    # The vendor's sole bare import becomes the surrounding three.js module scope.
    controls = re.sub(r"^import\s+\{[^}]+\}\s+from 'three';", "", controls, count=1)
    controls = controls.replace("export { OrbitControls };", "return OrbitControls;")
    data = json.dumps(
        {
            "episodes": episodes,
            "terrains": terrains,
            "colors": COLORS,
            "speed": [SPEED_LOW, SPEED_HIGH],
            "wingShape": WING_SHAPE,
        },
        separators=(",", ":"),
        allow_nan=False,
    ).replace("<", "\\u003c")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        PAGE.replace("/*VENDOR*/", library)
        .replace("/*ORBIT*/", controls)
        .replace("/*APP*/", APP)
        .replace("/*DATA*/", data),
        encoding="utf-8",
    )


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
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Flight replay · Airleague</title>
<style>
  :root{color-scheme:dark;--ink:#edf3ef;--muted:#a1b0ac;--ground:#0d161b;--panel:#152126;
    --line:#34434a;--gold:#ffe07a;--quad:#53e2d0;--estimate:#c6a7f9;--mono:Menlo,Consolas,monospace}
  *{box-sizing:border-box}
  body{margin:0;background:var(--ground);color:var(--ink);font:15px/1.45 "Trebuchet MS",sans-serif}
  main{max-width:1560px;margin:auto;padding:clamp(16px,3vw,42px)}
  header{display:flex;align-items:end;justify-content:space-between;gap:18px;padding-bottom:20px}
  .identity{margin:0 0 6px;color:var(--gold);font:12px var(--mono);text-transform:uppercase;letter-spacing:.14em}
  h1{font-size:clamp(31px,5vw,57px);letter-spacing:-.055em;line-height:1;margin:0;font-weight:700}
  label{font-size:13px;color:var(--muted)}
  select,button{font:inherit;color:var(--ink);border:1px solid var(--line);border-radius:4px;background:#1d2a30;
    min-height:36px;padding:6px 10px}
  select{margin-left:8px;max-width:100%}
  button{cursor:pointer} button:hover,select:hover{border-color:var(--muted)}
  :focus-visible{outline:2px solid var(--gold);outline-offset:3px}
  .layout{display:grid;grid-template-columns:minmax(0,1fr) minmax(215px,245px);border:1px solid var(--line)}
  .viewport{position:relative;min-height:clamp(380px,62vh,760px);overflow:hidden;background:#101e26}
  #view{position:absolute;inset:0}
  canvas{display:block;touch-action:none;cursor:grab} canvas:active{cursor:grabbing}
  .scene-tools{position:absolute;top:12px;left:12px;right:12px;display:flex;align-items:start;
    justify-content:space-between;gap:8px;pointer-events:none}
  .scene-tools button{pointer-events:auto;background:#111d23ec;font-size:13px}
  #location{margin:0;padding:8px 10px;background:#111d23ec;border:1px solid var(--line);border-radius:4px;
    color:var(--muted);font:12px var(--mono)}
  #error{position:absolute;left:12px;right:12px;bottom:40px;background:var(--panel);padding:12px;color:var(--gold)}
  .hint{position:absolute;bottom:10px;left:12px;right:12px;margin:0;color:#e4ede9;font:11px var(--mono);
    text-shadow:0 1px 4px #000;pointer-events:none}
  aside{background:var(--panel);border-left:1px solid var(--line);padding:19px 17px}
  h2{margin:0;color:var(--muted);font:11px var(--mono);letter-spacing:.09em;text-transform:uppercase}
  dl{margin:12px 0 20px}
  dl div{display:flex;justify-content:space-between;gap:8px;margin:0 0 7px}
  dt{color:var(--muted)} dd{margin:0;text-align:right;font-variant-numeric:tabular-nums}
  #outcome{color:var(--gold);font-weight:bold}
  .block{padding-top:16px;margin-top:16px;border-top:1px solid var(--line)}
  .legend{list-style:none;padding:0;margin:12px 0 0}
  .legend li{display:flex;align-items:center;gap:8px;margin:7px 0}
  .swatch{width:22px;flex:none;border-top:3px solid var(--quad)}
  .estimate{border-color:var(--estimate);border-top-style:dashed}
  .marker{border-color:var(--gold)}
  .box{border-color:#a2c6c2;border-top-width:1px}
  .tag{border-color:var(--quad);border-top-style:dotted}
  .gradient{height:4px;margin-top:8px;background:linear-gradient(90deg,#63aaf8,#ffd56c);border-radius:2px}
  .numbers{display:flex;justify-content:space-between;font:11px var(--mono);margin:6px 0 9px;color:var(--muted)}
  .transport{display:flex;align-items:center;gap:12px;padding:12px;background:var(--panel);border:1px solid var(--line);
    border-top:0}
  #play{min-width:82px;background:var(--gold);color:#1b211d;border-color:var(--gold);font-weight:bold}
  #clock{font:12px var(--mono);min-width:126px;text-align:right}
  #timeline{margin:0;flex:1;min-width:40px;accent-color:var(--gold)}
  footer{font-size:11px;color:var(--muted);margin-top:9px}
  @media(max-width:720px){
    header{align-items:start;flex-direction:column}.layout{grid-template-columns:1fr}
    aside{border-left:0;border-top:1px solid var(--line);display:grid;grid-template-columns:1fr 1fr;gap:14px}
    .block{padding:0;margin:0;border:0} dl{margin-bottom:0}
  }
  @media(max-width:440px){.transport{gap:7px;flex-wrap:wrap}#timeline{order:3;flex-basis:100%}#clock{margin-left:auto}}
</style>
</head>
<body>
<main>
<header>
  <div><p class="identity">Airleague / Simulator</p><h1>Flight replay</h1></div>
  <label>Episode <select id="episode"></select></label>
</header>
<div class="layout">
  <section class="viewport" aria-label="Interactive 3D flight replay">
    <div id="view"></div>
    <div class="scene-tools">
      <p id="location"></p>
      <div><button id="frame" type="button">Frame flight</button> <button id="map" type="button">Terrain overview</button></div>
    </div>
    <p id="error" role="alert" hidden></p>
    <p class="hint">Drag to orbit · Scroll to zoom · Right-drag to pan</p>
  </section>
  <aside aria-label="Episode details and legend">
    <section>
      <h2>Result</h2>
      <dl>
        <div><dt>Outcome</dt><dd id="outcome"></dd></div>
        <div><dt>End reason</dt><dd id="reason"></dd></div>
        <div><dt>Duration</dt><dd id="duration"></dd></div>
      </dl>
    </section>
    <section class="block">
      <h2>Flight paths</h2>
      <ul class="legend" aria-label="Track and geometry colors">
        <li>Fixed-wing airspeed</li>
      </ul>
      <div class="gradient"></div><div class="numbers"><span id="speed-low"></span><span id="speed-high"></span></div>
      <ul class="legend">
        <li><span class="swatch"></span>Quad truth</li>
        <li><span class="swatch estimate"></span>Quad estimate</li>
        <li><span class="swatch marker"></span>Marker reach radius</li>
        <li><span class="swatch box"></span>Quad box</li>
        <li><span class="swatch tag"></span>Tag cylinder</li>
      </ul>
    </section>
    <section class="block">
      <h2>At playhead</h2>
      <dl>
        <div><dt>Airspeed</dt><dd id="speed"></dd></div>
        <div><dt>Fixed-wing altitude</dt><dd id="altitude"></dd></div>
      </dl>
    </section>
  </aside>
</div>
<div class="transport">
  <button id="play" type="button">Play</button>
  <select id="rate" aria-label="Playback speed"><option value="1">1×</option><option value="4">4×</option></select>
  <input id="timeline" type="range" min="0" value="0" aria-label="Simulation time">
  <output id="clock" for="timeline"></output>
</div>
<footer id="credit"></footer>
</main>
<script type="application/json" id="recording">/*DATA*/</script>
<script type="module">
/*VENDOR*/
(() => {
  const Orbit = (() => {
/*ORBIT*/
  })();
/*APP*/
})();
</script>
</body>
</html>
"""

APP = r"""
  const byId = (id) => document.getElementById(id);
  const data = JSON.parse(byId("recording").textContent);
  const view = byId("view");
  const picker = byId("episode");
  const timeline = byId("timeline");
  const play = byId("play");
  const rate = byId("rate");
  const v3 = (p) => new Vector3(p[0], p[1], p[2]);
  const title = (name) => ({
    crash_fw: "Fixed-wing crash", crash_quad: "Quad crash", crash_both: "Both crashed",
    fw_ground: "Fixed-wing ground contact", fw_structural: "Fixed-wing structural limit",
    fw_model_exit: "Fixed-wing model exit", quad_ground: "Quad ground contact",
  }[name] ?? name.replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase()));
  const terrainName = (name) => name === "blue_mountains" ? "Blue Mountains" : title(name);
  const error = byId("error");
  let renderer;
  try {
    renderer = new WebGLRenderer({antialias: true});
  } catch {
    error.hidden = false;
    error.textContent = "This replay needs a browser with WebGL 2 enabled.";
    return;
  }
  view.append(renderer.domElement);
  renderer.domElement.setAttribute("aria-label", "Flight paths over the terrain");
  renderer.setClearColor(0x102028);
  renderer.setPixelRatio(window.devicePixelRatio);
  const scene = new Scene();
  scene.add(new HemisphereLight(0xd8ebea, 0x707247, 2.3));
  const sun = new DirectionalLight(0xffeed0, 2.1);
  sun.position.set(-3, -2, 5);
  scene.add(sun);
  const camera = new PerspectiveCamera(43, 1, 1, 1000);
  camera.up.set(0, 0, 1);
  const orbit = new Orbit(camera, renderer.domElement);
  orbit.enableDamping = true;
  orbit.maxPolarAngle = Math.PI / 2;
  let episode, group, wing, quad, estimate, tag, flightBox, mapBox, speeds, tagBase;
  let time = 0;
  let playing = false;
  let previous = null;

  function frame(box) {
    const focus = box.getCenter(new Vector3());
    const sphere = box.getBoundingSphere(new Sphere());
    const vertical = camera.fov * Math.PI / 360;
    const horizontal = Math.atan(Math.tan(vertical) * camera.aspect);
    const distance = sphere.radius / Math.sin(Math.min(vertical, horizontal));
    camera.near = episode.reach / 20;
    camera.far = Math.max(distance * 4, mapBox.getSize(new Vector3()).length() * 4);
    camera.updateProjectionMatrix();
    orbit.minDistance = camera.near * 2;
    orbit.target.copy(focus);
    camera.position.copy(new Vector3(1, -1.35, 1.05).normalize().multiplyScalar(distance).add(focus));
    orbit.update();
  }

  function buildGround(terrain) {
    if (!terrain) {
      const span = Math.max(...flightBox.min.toArray().map(Math.abs), ...flightBox.max.toArray().map(Math.abs))
        + episode.half_width * 2;
      const plane = new Mesh(new PlaneGeometry(span * 2, span * 2), new MeshStandardMaterial({color: 0x283938}));
      group.add(plane);
      const grid = new GridHelper(span * 2, Math.ceil(span * 2 / episode.half_width), 0x627d75, 0x45615b);
      grid.rotation.x = Math.PI / 2;
      grid.position.z = episode.reach / 100;
      group.add(grid);
      return new Box3(new Vector3(-span, -span, 0), new Vector3(span, span, flightBox.max.z));
    }

    const axis = terrain.axis;
    const n = axis.length;
    const vertices = [], colors = [], indices = [];
    let lo = Infinity, hi = -Infinity;
    for (const h of terrain.height) {
      lo = Math.min(lo, h / 100);
      hi = Math.max(hi, h / 100);
    }
    const valley = new Color("#263c34"), plateau = new Color("#586b50"), ridge = new Color("#9a9875");
    const color = new Color();
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        const i = y * n + x;
        const height = terrain.height[i] / 100;
        const f = (height - lo) / (hi - lo || 1);
        vertices.push(axis[x], axis[y], height);
        if (f < 0.65) color.copy(valley).lerp(plateau, f / 0.65);
        else color.copy(plateau).lerp(ridge, (f - 0.65) / 0.35);
        colors.push(color.r, color.g, color.b);
        if (x + 1 < n && y + 1 < n) indices.push(i, i + 1, i + n, i + 1, i + n + 1, i + n);
      }
    }
    const geometry = new BufferGeometry();
    geometry.setAttribute("position", new Float32BufferAttribute(vertices, 3));
    geometry.setAttribute("color", new Float32BufferAttribute(colors, 3));
    geometry.setIndex(indices);
    geometry.computeVertexNormals();
    group.add(new Mesh(geometry, new MeshStandardMaterial({vertexColors: true, roughness: 1})));
    return new Box3(new Vector3(axis[0], axis[0], lo), new Vector3(axis[n - 1], axis[n - 1], hi));
  }

  function groundRing(radius, color, opacity) {
    const geometry = new EllipseCurve(0, 0, radius, radius).getPoints(64);
    return new LineLoop(new BufferGeometry().setFromPoints(geometry),
      new LineBasicMaterial({color, opacity, transparent: true, depthTest: false}));
  }

  function volume() {
    const half = episode.half_width;
    const [low, high] = episode.band;
    const box = new BoxGeometry(2 * half, 2 * half, high - low);
    const edges = new LineSegments(new EdgesGeometry(box),
      new LineBasicMaterial({color: 0xa2c6c2, transparent: true, opacity: 0.7}));
    box.dispose();
    edges.position.z = (low + high) / 2;
    group.add(edges);

    const marker = new Group();
    marker.position.copy(v3(episode.marker));
    const reach = groundRing(episode.reach, data.colors.marker, 1);
    reach.renderOrder = 3;
    const pin = new Mesh(new OctahedronGeometry(episode.reach / 3),
      new MeshBasicMaterial({color: data.colors.marker, depthTest: false}));
    pin.renderOrder = 3;
    marker.add(pin, reach);
    group.add(marker);

    // The rule is horizontal-only. Draw the vertical footprint across the visible altitude span.
    tagBase = Math.min(flightBox.min.z, episode.marker[2]);
    const tagTop = flightBox.max.z + episode.reach;
    tag = new Group();
    const height = tagTop - tagBase;
    const wall = new CylinderGeometry(episode.tag, episode.tag, height, 48, 1, true);
    wall.rotateX(Math.PI / 2);
    wall.translate(0, 0, height / 2);
    tag.add(new Mesh(wall, new MeshBasicMaterial({
      color: data.colors.quad, opacity: 0.12, transparent: true, depthWrite: false, side: DoubleSide,
    })));
    const lower = groundRing(episode.tag, data.colors.quad, 0.6);
    const upper = groundRing(episode.tag, data.colors.quad, 0.45);
    upper.position.z = height;
    tag.add(lower, upper);
    group.add(tag);
  }

  function trackLine(rows, kind) {
    const positions = [], colors = [];
    const isWing = kind === "wing";
    const dashed = kind === "estimate";
    const low = new Color(data.speed[0]), high = new Color(data.speed[1]), shade = new Color();
    for (let i = 1; i < rows.length; i++) {
      const a = rows[i - 1], b = rows[i];
      if (!a || !b) continue;
      positions.push(...a.slice(0, 3), ...b.slice(0, 3));
      if (isWing) {
        for (const point of [a, b]) {
          const f = point[4] === null ? 0 : (point[4] - speeds[0]) / (speeds[1] - speeds[0] || 1);
          shade.copy(low).lerp(high, f);
          colors.push(shade.r, shade.g, shade.b);
        }
      }
    }
    const geometry = new BufferGeometry();
    geometry.setAttribute("position", new Float32BufferAttribute(positions, 3));
    if (isWing) geometry.setAttribute("color", new Float32BufferAttribute(colors, 3));
    const material = dashed
      ? new LineDashedMaterial({color: data.colors.estimate, dashSize: episode.reach / 2, gapSize: episode.reach / 3})
      : new LineBasicMaterial({color: isWing ? 0xffffff : data.colors[kind], vertexColors: isWing});
    const line = new LineSegments(geometry, material);
    if (dashed) line.computeLineDistances();
    group.add(line);
  }

  function aircraft() {
    const perimeter = data.wingShape.map(([x, y]) => new Vector2(x * episode.reach, y * episode.reach));
    const shape = new Shape(perimeter);
    shape.closePath();
    const symbol = new Group();
    symbol.add(new Mesh(new ShapeGeometry(shape), new MeshBasicMaterial({color: 0xffe1a1, side: DoubleSide})));
    const border = new LineLoop(new BufferGeometry().setFromPoints(perimeter), new LineBasicMaterial({color: 0x463936}));
    symbol.add(border);
    const tail = new BufferGeometry();
    const r = episode.reach;
    tail.setAttribute("position", new Float32BufferAttribute([-1.18*r, 0, 0, -0.6*r, 0, 0, -1.08*r, 0, -0.45*r], 3));
    symbol.add(new Mesh(tail, new MeshBasicMaterial({color: 0xffe1a1, side: DoubleSide})));
    return symbol;
  }

  function select(index) {
    if (group) {
      scene.remove(group);
      group.traverse((object) => {
        object.geometry?.dispose();
        object.material?.dispose();
      });
    }
    episode = data.episodes[index];
    const terrain = data.terrains[episode.terrain_key];
    byId("location").textContent = `${terrainName(episode.terrain)} · ENU metres`;
    byId("credit").textContent = terrain?.credit ?? "";
    byId("outcome").textContent = title(episode.outcome);
    byId("reason").textContent = title(episode.reason);
    byId("duration").textContent = `${episode.t_end.toFixed(2)} s`;
    timeline.max = episode.t_end;
    timeline.step = episode.step;

    trackSpeeds();
    const half = episode.half_width;
    flightBox = new Box3(new Vector3(-half, -half, episode.marker[2]), new Vector3(half, half, episode.band[1]));
    for (const track of Object.values(episode.tracks)) {
      for (const p of track) if (p) flightBox.expandByPoint(v3(p));
    }
    flightBox.expandByPoint(v3(episode.marker));
    group = new Group();
    scene.add(group);
    mapBox = buildGround(terrain);
    volume();
    for (const [kind, samples] of Object.entries(episode.tracks)) trackLine(samples, kind);
    wing = aircraft();
    quad = new Mesh(new OctahedronGeometry(episode.reach / 2), new MeshBasicMaterial({color: data.colors.quad}));
    estimate = new Mesh(new OctahedronGeometry(episode.reach / 3),
      new MeshBasicMaterial({color: data.colors.estimate, wireframe: true}));
    group.add(wing, quad, estimate);
    frame(flightBox);
    setPlaying(false);
    seek(0);
  }

  function trackSpeeds() {
    let min = Infinity, max = -Infinity;
    for (const p of episode.tracks.wing) {
      if (p?.[4] == null) continue;
      min = Math.min(min, p[4]);
      max = Math.max(max, p[4]);
    }
    speeds = [min, max];
    byId("speed-low").textContent = Number.isFinite(min) ? `${min.toFixed(1)} m/s` : "—";
    byId("speed-high").textContent = Number.isFinite(max) ? `${max.toFixed(1)} m/s` : "—";
  }

  function sample(rows, i, j, mix, body) {
    const a = rows[i], b = rows[j];
    const current = mix === 1 ? b : a;
    body.visible = current !== null;
    if (!current) return null;
    body.position.copy(v3(current));
    if (a && b) body.position.lerpVectors(v3(a), v3(b), mix);
    return [a ?? b, b ?? a];
  }

  function seek(target) {
    time = Math.min(episode.t_end, Math.max(0, target));
    timeline.value = time;
    timeline.setAttribute("aria-valuetext", `${time.toFixed(2)} seconds`);
    byId("clock").textContent = `${time.toFixed(2)} / ${episode.t_end.toFixed(2)} s`;
    const times = episode.times;
    let i = 0, j = times.length - 1;
    while (j - i > 1) {
      const mid = Math.floor((i + j) / 2);
      if (times[mid] <= time) i = mid;
      else j = mid;
    }
    const mix = i === j ? 0 : MathUtils.clamp((time - times[i]) / (times[j] - times[i]), 0, 1);
    const state = sample(episode.tracks.wing, i, j, mix, wing);
    if (state && state.every((p) => p[3] !== null)) {
      const orientation = ([w, x, y, z]) => new Quaternion(x, y, z, w).normalize();
      wing.quaternion.copy(orientation(state[0][3])).slerp(orientation(state[1][3]), mix);
    } else {
      wing.visible = false;
    }
    const speed = state && state.every((p) => p[4] !== null) ? MathUtils.lerp(state[0][4], state[1][4], mix) : null;
    byId("speed").textContent = speed === null ? "—" : `${speed.toFixed(1)} m/s`;
    byId("altitude").textContent = state ? `${wing.position.z.toFixed(1)} m` : "—";
    sample(episode.tracks.quad, i, j, mix, quad);
    sample(episode.tracks.estimate, i, j, mix, estimate);
    tag.visible = quad.visible;
    tag.position.set(quad.position.x, quad.position.y, tagBase);
  }

  function setPlaying(value) {
    playing = value;
    previous = null;
    play.textContent = value ? "Pause" : "Play";
  }

  data.episodes.forEach((ep, i) => picker.add(new Option(`${terrainName(ep.terrain)} · ${ep.label}`, i)));
  picker.addEventListener("change", () => select(Number(picker.value)));
  byId("frame").addEventListener("click", () => frame(flightBox));
  byId("map").addEventListener("click", () => frame(mapBox));
  timeline.addEventListener("input", () => { setPlaying(false); seek(Number(timeline.value)); });
  play.addEventListener("click", () => {
    if (playing) return setPlaying(false);
    if (time >= episode.t_end) seek(0);
    setPlaying(true);
  });
  renderer.domElement.addEventListener("webglcontextlost", () => {
    setPlaying(false);
    error.hidden = false;
    error.textContent = "The browser lost the 3D context. Reload to resume the replay.";
  });
  function resize() {
    const width = view.clientWidth;
    const height = view.clientHeight;
    if (!width || !height) return;
    renderer.setSize(width, height);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
  }
  resize();
  select(0);
  new ResizeObserver(resize).observe(view);
  renderer.setAnimationLoop((now) => {
    if (playing) {
      if (previous !== null) seek(time + (now - previous) * 0.001 * Number(rate.value));
      previous = now;
      if (time >= episode.t_end) setPlaying(false);
    }
    orbit.update();
    renderer.render(scene, camera);
  });
"""


def sample_at(times, rows, t):
    i = max(0, bisect_right(times, t) - 1)
    j = min(i + 1, len(times) - 1)
    mix = (t - times[i]) / (times[j] - times[i]) if i != j else 0
    return rows[i], rows[j], mix


def render_video(output, episode, terrain):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.animation import FFMpegWriter
    from matplotlib.colors import LightSource, LinearSegmentedColormap
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

    if not FFMpegWriter.isAvailable():
        raise RuntimeError("MP4 export requires ffmpeg on PATH")

    output.parent.mkdir(parents=True, exist_ok=True)
    background = "#102028"
    fig = plt.figure(figsize=(10, 5.625), facecolor=background)
    ax = fig.add_axes([0, 0.08, 1, 0.80], projection="3d", computed_zorder=False, facecolor=background)
    ax.set_axis_off()
    ax.view_init(elev=32, azim=-62)
    half = episode["half_width"]
    bounds = visible_bounds(episode)
    extent = max(abs(v) for axis in bounds[:2] for v in axis) + half
    if terrain is None:
        axis = np.linspace(-extent, extent, math.ceil(2 * extent / half) + 1)
        ground = np.zeros((len(axis), len(axis)))
    else:
        axis = np.asarray(terrain["axis"])
        i = max(0, np.searchsorted(axis, -extent) - 1)
        j = min(len(axis), np.searchsorted(axis, extent, side="right") + 1)
        ground = np.asarray(terrain["height"]).reshape(len(axis), len(axis))[i:j, i:j] / 100
        axis = axis[i:j]
    x, y = np.meshgrid(axis, axis)
    palette = LinearSegmentedColormap.from_list("land", ["#2a4139", "#607353", "#a8a480"])
    shaded = LightSource(azdeg=245, altdeg=55).shade(ground, cmap=palette, vert_exag=0.8)
    ax.plot_surface(x, y, ground, facecolors=shaded, linewidth=0, antialiased=False, shade=False, zorder=1)

    angles = np.linspace(0, math.tau, 65)
    circle = np.stack((np.cos(angles), np.sin(angles)))
    marker = np.asarray(episode["marker"])
    ax.plot(*(marker[:2, None] + episode["reach"] * circle), zs=marker[2], color=COLORS["marker"], zorder=8)
    ax.scatter(*marker, color=COLORS["marker"], s=14, zorder=8)
    square = np.asarray([[-half, -half], [half, -half], [half, half], [-half, half], [-half, -half]])
    for height in episode["band"]:
        ax.plot(*square.T, zs=height, color="#a2c6c2", linewidth=0.8, alpha=0.7, zorder=2)
    for corner in square[:-1]:
        ax.plot([corner[0]] * 2, [corner[1]] * 2, episode["band"], color="#a2c6c2", linewidth=0.8, zorder=2)

    tracks = episode["tracks"]
    wing_segments, airspeeds = [], []
    for a, b in zip(tracks["wing"], tracks["wing"][1:]):
        if a is not None and b is not None:
            wing_segments.append([a[:3], b[:3]])
            airspeeds.append(a[4] if a[4] is not None else np.nan)
    if wing_segments:
        path = Line3DCollection(
            wing_segments,
            cmap=LinearSegmentedColormap.from_list("speed", [SPEED_LOW, SPEED_HIGH]),
            linewidth=2,
            zorder=5,
        )
        path.set_array(np.asarray(airspeeds))
        ax.add_collection3d(path)
    dots = {}
    for key, style in (("quad", "-"), ("estimate", "--")):
        positions = [p if p is not None else [np.nan] * 3 for p in tracks[key]]
        ax.plot(*np.asarray(positions).T, style, color=COLORS[key], linewidth=1.5, zorder=4)
        (dots[key],) = ax.plot([], [], [], marker="o", markersize=4, color=COLORS[key], zorder=9)

    tag_levels = [min(0, bounds[2][0]), bounds[2][1] + episode["reach"]]
    rings = [ax.plot([], [], [], color=COLORS["quad"], alpha=0.75, linewidth=0.9, zorder=4)[0] for _ in tag_levels]
    risers = [ax.plot([], [], [], color=COLORS["quad"], alpha=0.4, linewidth=0.8, zorder=4)[0] for _ in range(4)]
    craft = Poly3DCollection([], facecolor="#ffe1a1", edgecolor="#54483b", linewidth=0.5, zorder=10)
    ax.add_collection3d(craft)
    vertices = np.asarray(WING_SHAPE) * episode["reach"]
    ax.set(xlim=(-extent, extent), ylim=(-extent, extent), zlim=(min(ground.min(), tag_levels[0]), tag_levels[1]))
    ax.set_box_aspect((2 * extent, 2 * extent, np.ptp(ax.get_zlim())))

    label = episode["terrain"].replace("_", " ").title() + "  /  " + episode["label"]
    fig.text(0.045, 0.94, "AIRLEAGUE   /   FLIGHT REPLAY", color="#ffe07a", fontfamily="monospace", fontsize=11)
    fig.text(0.045, 0.87, label, color="#edf3ef", fontsize=20, weight="bold")
    result = f"{episode['outcome'].replace('_', ' ').title()}  ·  {episode['t_end']:.2f} s"
    fig.text(0.955, 0.94, result, ha="right", color="#ffe07a", fontfamily="monospace", fontsize=11)
    clock = fig.text(0.955, 0.865, "", ha="right", color="#edf3ef", fontfamily="monospace", fontsize=15)
    fig.text(0.045, 0.077, "Fixed-wing airspeed", color=SPEED_HIGH, fontsize=10)
    fig.text(0.27, 0.077, "Quad truth", color=COLORS["quad"], fontsize=10)
    fig.text(0.40, 0.077, "Quad estimate", color=COLORS["estimate"], fontsize=10)
    fig.text(0.58, 0.077, "Game ENU · metres", color="#a1b0ac", fontsize=10)
    if terrain and terrain["credit"]:
        fig.text(0.045, 0.035, terrain["credit"], color="#a1b0ac", fontsize=6)

    def draw(t):
        for kind, rows in tracks.items():
            a, b, mix = sample_at(episode["times"], rows, t)
            present = a is not None
            if present:
                position = np.asarray(a[:3])
                if b is not None:
                    position = position + mix * (np.asarray(b[:3]) - position)
            if kind == "wing":
                craft.set_visible(present and a[3] is not None)
                if not craft.get_visible():
                    continue
                quat = np.asarray(a[3])
                if b is not None and b[3] is not None:
                    other = np.asarray(b[3])
                    quat = (1 - mix) * quat + mix * (other if quat @ other >= 0 else -other)
                quat /= np.linalg.norm(quat)
                w, vector = quat[0], quat[1:]
                rotated = vertices + 2 * np.cross(vector, np.cross(vector, vertices) + w * vertices)
                craft.set_verts([rotated + position])
            else:
                dots[kind].set_visible(present)
                if present:
                    dots[kind].set_data_3d(*position[:, None])
                if kind == "quad":
                    for line in rings + risers:
                        line.set_visible(present)
                    if present:
                        footprint = position[:2, None] + episode["tag"] * circle
                        for ring, height in zip(rings, tag_levels, strict=True):
                            ring.set_data_3d(*footprint, np.full_like(angles, height))
                        for line, corner in zip(risers, footprint[:, :-1:16].T, strict=True):
                            line.set_data_3d([corner[0]] * 2, [corner[1]] * 2, tag_levels)
        clock.set_text(f"{t:05.2f} s")

    # Video presentation rate. Reserve headroom below the requested 10 MB cap.
    fps = 24
    frame_count = math.ceil(episode["t_end"] * fps) + 1
    kbps = math.floor(9000 * 8 / (frame_count / fps))
    writer = FFMpegWriter(
        fps=fps,
        codec="libx264",
        extra_args=[
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "22",
            "-maxrate",
            f"{kbps}k",
            "-bufsize",
            f"{kbps}k",
            "-movflags",
            "+faststart",
        ],
    )
    try:
        with writer.saving(fig, str(output), dpi=96):
            for i in range(frame_count):
                draw(min(i / fps, episode["t_end"]))
                writer.grab_frame()
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="run, episodes, or individual episode directory")
    parser.add_argument("--out", type=Path, required=True, help="offline HTML output")
    parser.add_argument("--video", type=Path, help="also render one episode as MP4")
    parser.add_argument("--video-episode", type=int, default=1, help="one-based index in the episode picker")
    args = parser.parse_args()
    paths = find_episodes(args.run)
    if not 1 <= args.video_episode <= len(paths):
        parser.error(f"--video-episode must be between 1 and {len(paths)}")

    episodes = []
    terrain_data = {}
    for path in paths:
        episode, terrain = load_episode(path, path.name)
        if path != args.run and path.parent.parent != args.run and path.parent != args.run:
            source = path.parent.parent.relative_to(args.run)
            if source != Path(episode["terrain"]):
                episode["label"] = f"{source} / {episode['label']}"
        episodes.append(episode)
        terrain_data[episode["terrain_key"]] = terrain

    close_m = {}
    for episode in episodes:
        key = episode["terrain_key"]
        bounds = visible_bounds(episode)
        extent = max(abs(v) for axis in bounds[:2] for v in axis) + episode["half_width"]
        close_m[key] = max(close_m.get(key, 0), extent)
    terrains = {key: terrain_mesh(terrain, close_m[key]) for key, terrain in terrain_data.items()}
    build_html(args.out, episodes, terrains)
    print(f"Wrote {args.out} with {len(episodes)} episodes ({args.out.stat().st_size / 1e6:.2f} MB)", flush=True)
    if args.video:
        episode = episodes[args.video_episode - 1]
        render_video(args.video, episode, terrains[episode["terrain_key"]])
        print(f"Wrote {args.video} ({args.video.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
