"""Build an offline 3D replay and optional MP4 from native GameEnv Parquet logs."""

import argparse
import json
import math
import re
from bisect import bisect_right
from functools import cache
from pathlib import Path

import torch

from aerodeck.grammar import FIELD_INDEX
from contracts.api import room_to_game
from sim.config import QUAD_COLLISION_RADIUS_M
from sim.replay import read_episode
from sim.rules import fixedwing_collision_radius_m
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
COLORS = {"wing": "#8ec2ff", "quad": "#53e2d0", "estimate": "#c6a7f9", "marker": "#ffe07a", "hit": "#ff806d"}
SPEED_LOW, SPEED_HIGH = "#63aaf8", "#ffd56c"
# Display glyph in body forward/right/down coordinates, scaled to the design span.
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


def collision_radii(header):
    fixedwing = header.get("fixedwing_collision_radius_m")
    quad = header.get("quad_collision_radius_m")
    if fixedwing is None:
        fixedwing = fixedwing_collision_radius_m(header["design"][FIELD_INDEX["wing_span"]])
    if quad is None:
        quad = QUAD_COLLISION_RADIUS_M
    return {"wing": fixedwing, "quad": quad}


CRASH_EVENTS = {
    "fw_ground", "fw_structural", "fw_model_exit", "quad_fence", "quad_nogo", "quad_status", "nonfinite", "quad_ground",
    "tripwire",
}


def replay_events(path, header, times, tracks, radii, legacy_tag):
    import pyarrow.parquet as pq

    event_path = path / "events.parquet"
    records = pq.read_table(event_path, columns=["t", "event"]).to_pylist() if event_path.is_file() else []
    terminal = header["outcome"]
    if terminal in ("reached", "tagged") or terminal.startswith("crash_"):
        records.append({"t": header["t_end"], "event": header["reason"]})

    kinds = {"reached": "reach", "tagged": "legacy" if legacy_tag else "hit"}
    kinds.update(dict.fromkeys(CRASH_EVENTS, "crash"))
    events = {}
    previous = {}
    hz = header["manifest"]["config"]["clock"]["hz"]
    for row in sorted(records, key=lambda row: row["t"]):
        reason = row["event"]
        if reason not in kinds:
            continue
        tick = round(row["t"] * hz)
        last = previous.get(reason, -2)
        previous[reason] = tick
        if tick <= last + 1:
            continue  # A tick-level flag can stay set until the vehicles clear the zone.
        events.setdefault((row["t"], kinds[reason]), []).append(reason)

    closest = (math.inf, 0.0)
    previous_offset = None
    contact = sum(radii.values())
    for i, (t, wing, quad) in enumerate(zip(times, tracks["wing"], tracks["quad"], strict=True)):
        offset = [a - b for a, b in zip(wing[:3], quad, strict=True)] if wing is not None and quad is not None else None
        if offset is not None:
            separation = math.hypot(*offset)
            closest = min(closest, (separation, t))
            if previous_offset is not None:
                # Both tracks are linear between samples. Minimize the squared
                # length of their relative offset over that segment.
                delta = [b - a for a, b in zip(previous_offset, offset, strict=True)]
                length2 = math.sumprod(delta, delta)
                if length2:
                    projection = math.sumprod(previous_offset, delta)
                    mix = min(1.0, max(0.0, -projection / length2))
                    sep = math.hypot(*(a + mix * d for a, d in zip(previous_offset, delta, strict=True)))
                    start = times[i - 1]
                    closest = min(closest, (sep, start + mix * (t - start)))
                    start_gap2 = math.sumprod(previous_offset, previous_offset) - contact**2
                    if legacy_tag and start_gap2 > 0 and sep <= contact:
                        # First intersection of the relative segment with the combined sphere.
                        discriminant = max(0.0, projection**2 - length2 * start_gap2)
                        entry = start_gap2 / (-projection + math.sqrt(discriminant))
                        events[(start + entry * (t - start), "inferred")] = []
            elif legacy_tag and separation <= contact:
                events[(t, "inferred")] = []
        previous_offset = offset

    separation, t = closest
    if math.isfinite(separation):
        events[(t, "closest")] = []
    return [{"t": t, "kind": kind, "reasons": reasons} for (t, kind), reasons in sorted(events.items())]


def load_episode(path, label):
    header, streams = read_episode(path)
    config = header["manifest"]["config"]
    series = {key: {} for key in TRACKS.values()}
    for row in streams:
        name = TRACKS.get((row["body"], row["kind"]))
        if name is None:
            continue
        xyz = [row[field] for field in POSITION]
        position = xyz if all(v is not None and math.isfinite(v) for v in xyz) else None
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
    tracks = {key: [series[key][t] for t in times] for key in ("wing", "quad", "estimate")}
    radii = collision_radii(header)
    legacy_tag = "tag_m" in config["rules"] and header.get("quad_collision_radius_m") is None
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
        "tracks": tracks,
        "half_width": room_to_game(room["half_width_m"]),
        "reach": config["rules"]["reach_m"],
        "reach_in_3d": config["rules"].get("reach_in_3d", False),
        "radii": radii,
        "legacy_tag": legacy_tag,
        "events": replay_events(path, header, times, tracks, radii, legacy_tag),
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
    paths = sorted(path.parent for path in root.rglob("header.parquet") if (path.parent / "streams.parquet").is_file())
    if not paths:
        raise ValueError(f"{root}: no simulator episode directories found")
    return paths


def visible_bounds(episode):
    half = episode["half_width"]
    reach = episode["reach"] if episode["reach_in_3d"] else 0
    marker = episode["marker"]
    points = [
        [v - reach for v in marker],
        [v + reach for v in marker],
        [-half, -half, 0],
        [half, half, 0],
    ]
    for key, track in episode["tracks"].items():
        radius = episode["radii"].get(key, 0)
        for p in track:
            if p is not None:
                points.extend(([v - radius for v in p[:3]], [v + radius for v in p[:3]]))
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
  .layout{display:grid;grid-template-columns:minmax(0,1fr) minmax(245px,265px);border:1px solid var(--line)}
  .viewport{position:relative;min-height:clamp(380px,62vh,760px);overflow:hidden;background:#101e26}
  #view{position:absolute;inset:0}
  canvas{display:block;touch-action:none;cursor:grab} canvas:active{cursor:grabbing}
  .scene-tools{position:absolute;top:12px;left:12px;right:12px;display:flex;align-items:start;
    justify-content:space-between;gap:8px;pointer-events:none}
  .scene-tools button{pointer-events:auto;background:#111d23ec;font-size:13px}
  .camera-tools{display:flex;flex-wrap:wrap;justify-content:flex-end;gap:6px}
  button[aria-pressed="true"]{border-color:var(--gold);color:var(--gold)}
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
  .live dd{white-space:nowrap}
  #outcome{color:var(--gold);font-weight:bold}
  .note{font-size:12px;color:var(--muted);margin:8px 0 0}
  .contact{color:#ff806d;font-weight:bold}
  .block{padding-top:16px;margin-top:16px;border-top:1px solid var(--line)}
  .legend{list-style:none;padding:0;margin:12px 0 0}
  .legend li{display:flex;align-items:center;gap:8px;margin:7px 0}
  .swatch{width:22px;flex:none;border-top:3px solid var(--quad)}
  .estimate{border-color:var(--estimate);border-top-style:dashed}
  .marker{border-color:var(--gold)}
  .box{border-color:#a2c6c2;border-top-width:1px}
  .sphere{border-color:#8ec2ff;border-top-style:dotted}
  .ghost{border-color:#d9e1e5;border-top-style:dashed}
  .gradient{height:4px;margin-top:8px;background:linear-gradient(90deg,#63aaf8,#ffd56c);border-radius:2px}
  .numbers{display:flex;justify-content:space-between;font:11px var(--mono);margin:6px 0 9px;color:var(--muted)}
  .transport{display:flex;align-items:center;gap:12px;padding:12px;background:var(--panel);border-top:1px solid var(--line)}
  #play{min-width:82px;background:var(--gold);color:#1b211d;border-color:var(--gold);font-weight:bold}
  #clock{font:12px var(--mono);min-width:126px;text-align:right}
  .scrubber{flex:1;min-width:60px;--thumb:14px}
  #timeline{display:block;width:100%;height:20px;margin:0;appearance:none;background:transparent}
  #timeline::-webkit-slider-runnable-track{height:4px;background:#43565c;border-radius:2px}
  #timeline::-moz-range-track{height:4px;background:#43565c;border-radius:2px}
  #timeline::-webkit-slider-thumb{appearance:none;width:var(--thumb);height:var(--thumb);margin-top:-5px;
    background:var(--gold);border:0;border-radius:50%}
  #timeline::-moz-range-thumb{width:var(--thumb);height:var(--thumb);background:var(--gold);border:0;border-radius:50%}
  #ticks{position:relative;height:28px;margin:0 calc(var(--thumb) / 2)}
  .event{--event:#8ec2ff}
  .event[data-kind="reach"]{--event:var(--gold)}
  .event[data-kind="hit"],.event[data-kind="inferred"]{--event:#ff806d}
  .event[data-kind="crash"]{--event:#eca3d2}
  .event[data-kind="legacy"]{--event:#c5b9a3}
  .tick{position:absolute;top:0;transform:translateX(-50%);width:14px;height:7px;min-height:0;
    padding:0;border:0;background:transparent}
  .tick[data-kind="reach"]{top:7px}
  .tick[data-kind="hit"],.tick[data-kind="legacy"],.tick[data-kind="inferred"]{top:14px}
  .tick[data-kind="crash"]{top:21px}
  .tick::before{content:"";display:block;width:4px;height:6px;margin:auto;border-radius:1px;background:var(--event)}
  .tick:hover::before,.tick[aria-pressed="true"]::before{width:8px}
  .event-bar{display:flex;align-items:center;flex-wrap:wrap;gap:8px;padding:10px 12px;background:var(--panel);
    border-top:1px solid var(--line)}
  #events{display:flex;gap:6px;flex-wrap:wrap}
  .jump{min-height:30px;padding:4px 8px;border-left:3px solid var(--event);font:12px var(--mono)}
  #clear-ghost{font-size:12px;min-height:30px;padding:4px 8px}
  footer{font-size:11px;color:var(--muted);margin-top:9px}
  @media(max-width:720px){
    header{align-items:start;flex-direction:column}.layout{grid-template-columns:1fr}
    .viewport{min-height:clamp(350px,49vh,550px)}
    aside{border-left:0;border-top:1px solid var(--line);display:grid;grid-template-columns:1fr 1fr;gap:14px}
    .block{padding:0;margin:0;border:0} dl{margin-bottom:0}
    .block.live{grid-column:1 / -1;grid-row:1;padding-bottom:12px;border-bottom:1px solid var(--line)}
  }
  @media(max-width:440px){
    .scene-tools{display:grid;justify-content:start}.camera-tools{justify-content:start}#location{width:max-content}
    .transport{gap:7px;flex-wrap:wrap}.scrubber{order:3;flex-basis:100%}#clock{margin-left:auto}
  }
</style>
</head>
<body>
<main>
<header>
  <div><p class="identity">Airleague / Simulator</p><h1>Flight replay</h1></div>
  <label>Episode <select id="episode"></select></label>
</header>
<div class="layout">
  <div class="viewer">
    <section class="viewport" aria-label="Interactive 3D flight replay">
      <div id="view"></div>
      <div class="scene-tools">
        <p id="location"></p>
        <div class="camera-tools">
          <button id="frame" type="button">Frame flight</button>
          <button id="map" type="button">Terrain overview</button>
          <button id="top" type="button" aria-pressed="false">Top-down</button>
        </div>
      </div>
      <p id="error" role="alert" hidden></p>
      <p class="hint" id="camera-hint">Drag to orbit · Scroll to zoom · Right-drag to pan</p>
    </section>
    <div class="transport">
      <button id="play" type="button">Play</button>
      <select id="rate" aria-label="Playback speed"><option value="1">1×</option><option value="4">4×</option></select>
      <div class="scrubber">
        <input id="timeline" type="range" min="0" value="0" aria-label="Simulation time">
        <div id="ticks" role="group" aria-label="Timeline markers"></div>
      </div>
      <output id="clock" for="timeline"></output>
    </div>
    <div class="event-bar" aria-label="Replay events">
      <h2>Jump to event</h2><div id="events"></div>
      <button id="clear-ghost" type="button" hidden>Clear ghost</button>
    </div>
  </div>
  <aside aria-label="Episode details and legend">
    <section>
      <h2>Recorded result</h2>
      <dl>
        <div><dt>Outcome</dt><dd id="outcome"></dd></div>
        <div><dt>End reason</dt><dd id="reason"></dd></div>
        <div><dt>Duration</dt><dd id="duration"></dd></div>
      </dl>
      <p id="legacy-note" class="note" hidden>Recorded under the earlier horizontal tag rule. The spheres show 3D contact.</p>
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
        <li><span class="swatch marker"></span><span id="reach-legend"></span></li>
        <li><span class="swatch box"></span>Quad Goal footprint</li>
        <li id="collision-legend"><span class="swatch sphere"></span>Collision spheres</li>
        <li><span class="swatch ghost"></span>Event ghosts</li>
      </ul>
    </section>
    <section class="block live">
      <h2>At playhead</h2>
      <dl>
        <div><dt>Airspeed</dt><dd id="speed"></dd></div>
        <div><dt title="3D centre separation minus the sum of both radii">3D sphere gap</dt><dd id="gap"></dd></div>
        <div><dt id="reach-distance-label"></dt><dd id="reach-distance"></dd></div>
        <div><dt>Fixed-wing above terrain</dt><dd id="wing-agl"></dd></div>
        <div><dt>Quad above terrain</dt><dd id="quad-agl"></dd></div>
        <div><dt>Quad above room floor</dt><dd id="quad-floor"></dd></div>
        <div><dt>Quad estimate error (3D)</dt><dd id="estimate-error"></dd></div>
      </dl>
    </section>
  </aside>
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
  const topToggle = byId("top");
  const clearGhost = byId("clear-ghost");
  const craftKeys = ["wing", "quad"];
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
  const topCamera = new OrthographicCamera();
  topCamera.up.copy(camera.up);
  const topOrbit = new Orbit(topCamera, renderer.domElement);
  topOrbit.enabled = false;
  topOrbit.enableRotate = false;
  topOrbit.enableDamping = true;
  topOrbit.minPolarAngle = topOrbit.maxPolarAngle = 0;
  topOrbit.mouseButtons.LEFT = MOUSE.PAN;
  topOrbit.touches.ONE = TOUCH.PAN;
  let episode, terrain, group, wing, quad, estimate, collisions, ghosts, drops, flightBox, mapBox, speeds;
  let topDown = false, topSpan, framedBox, eventButtons;
  let time = 0;
  let playing = false;
  let previous = null;

  function frame(box) {
    framedBox = box;
    const focus = box.getCenter(new Vector3());
    const far = mapBox.getSize(new Vector3()).length() * 4;
    const near = Math.min(...Object.values(episode.radii)) / 10; // Camera clipping, from the smallest sphere.
    const radius = box.getBoundingSphere(new Sphere()).radius;
    if (topDown) {
      const size = box.getSize(new Vector3());
      topSpan = size;
      topCamera.near = near;
      topCamera.far = Math.max(far, 4 * radius);
      topCamera.zoom = 1;
      topOrbit.target.copy(focus);
      topCamera.position.set(focus.x, focus.y - near, focus.z + radius * 2);
      sizeTopCamera();
      topOrbit.update();
    } else {
      const vertical = camera.fov * Math.PI / 360;
      const horizontal = Math.atan(Math.tan(vertical) * camera.aspect);
      const distance = radius / Math.sin(Math.min(vertical, horizontal));
      camera.near = near;
      camera.far = Math.max(distance * 4, far);
      camera.updateProjectionMatrix();
      orbit.minDistance = near * 2;
      orbit.target.copy(focus);
      camera.position.copy(new Vector3(1, -1.35, 1.05).normalize().multiplyScalar(distance).add(focus));
      orbit.update();
    }
  }

  function sizeTopCamera() {
    if (!topSpan) return;
    const halfHeight = Math.max(topSpan.x / camera.aspect, topSpan.y) * 0.55; // Framing margin.
    topCamera.left = -halfHeight * camera.aspect;
    topCamera.right = -topCamera.left;
    topCamera.bottom = -halfHeight;
    topCamera.top = halfHeight;
    topCamera.updateProjectionMatrix();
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

  function groundHeight(x, y, rendered = false) {
    if (!terrain) return 0;
    const {axis, height} = terrain;
    const n = axis.length;
    if (Math.min(x, y) < axis[0] || Math.max(x, y) > axis[n - 1]) return null;
    function locate(value) {
      let low = 0, high = n - 1;
      while (high - low > 1) {
        const mid = (low + high) >>> 1;
        if (axis[mid] <= value) low = mid;
        else high = mid;
      }
      return [low, (value - axis[low]) / (axis[high] - axis[low])];
    }
    const [i, u] = locate(x), [j, v] = locate(y);
    const sw = height[j * n + i], se = height[j * n + i + 1];
    const nw = height[(j + 1) * n + i], ne = height[(j + 1) * n + i + 1];
    // The sim uses bilinear heights. Shadows land on the displayed triangles.
    const value = rendered
      ? (u + v <= 1 ? sw + u * (se - sw) + v * (nw - sw) : ne + (1 - u) * (nw - ne) + (1 - v) * (se - ne))
      : MathUtils.lerp(MathUtils.lerp(sw, se, u), MathUtils.lerp(nw, ne, u), v);
    return value / 100;
  }

  function ring(radius, color, opacity, dashed = false) {
    const points = new EllipseCurve(0, 0, radius, radius).getPoints(64);
    const style = {color, opacity, transparent: true, depthWrite: false};
    const material = dashed
      ? new LineDashedMaterial({...style, dashSize: radius / 5, gapSize: radius / 7})
      : new LineBasicMaterial(style);
    const line = new Line(new BufferGeometry().setFromPoints(points), material);
    if (dashed) line.computeLineDistances();
    return line;
  }

  function volume() {
    const half = episode.half_width;
    const corners = [[-half, -half, 0], [half, -half, 0], [half, half, 0], [-half, half, 0]];
    const footprint = new LineLoop(new BufferGeometry().setFromPoints(corners.map(v3)),
      new LineBasicMaterial({color: 0xa2c6c2, transparent: true, opacity: 0.55, depthTest: false, depthWrite: false}));
    group.add(footprint);

    const color = data.colors.marker;
    const pin = new Mesh(new OctahedronGeometry(episode.reach / 3),
      new MeshBasicMaterial({color, depthTest: false, depthWrite: false}));
    pin.renderOrder = 3;
    pin.position.copy(v3(episode.marker));
    group.add(pin);

    if (episode.reach_in_3d) {
      const sphere = sphereVolume(episode.reach, color);
      sphere.position.copy(pin.position);
      group.add(sphere);
      updateDrop(groundDrop("marker", episode.reach), pin.position);
      return;
    }

    // Historical horizontal reach applies at any altitude. Clip it to the flight view.
    const column = new Group();
    const [x, y] = episode.marker;
    const base = Math.min(episode.marker[2], groundHeight(x, y) ?? episode.marker[2]);
    const height = flightBox.max.z + episode.reach - base;
    const wall = new CylinderGeometry(episode.reach, episode.reach, height, 64, 1, true);
    wall.rotateX(Math.PI / 2);
    wall.translate(0, 0, height / 2);
    column.add(new Mesh(wall, new MeshBasicMaterial({
      color, opacity: 0.12, transparent: true, depthWrite: false, side: DoubleSide,
    })));
    const lower = ring(episode.reach, color, 1);
    lower.position.z = episode.marker[2] - base;
    lower.material.depthTest = false;
    const upper = ring(episode.reach, color, 0.7, true);
    upper.position.z = height;
    column.position.set(x, y, base);
    column.add(lower, upper);
    group.add(column);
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
    const r = episode.radii.wing / Math.max(...data.wingShape.map(([, y]) => Math.abs(y)));
    const perimeter = data.wingShape.map(([x, y]) => new Vector2(x * r, y * r));
    const shape = new Shape(perimeter);
    shape.closePath();
    const symbol = new Group();
    symbol.add(new Mesh(new ShapeGeometry(shape), new MeshBasicMaterial({color: 0xffe1a1, side: DoubleSide})));
    const border = new LineLoop(new BufferGeometry().setFromPoints(perimeter), new LineBasicMaterial({color: 0x463936}));
    symbol.add(border);
    const tail = new BufferGeometry();
    tail.setAttribute("position", new Float32BufferAttribute([-1.18*r, 0, 0, -0.6*r, 0, 0, -1.08*r, 0, -0.45*r], 3));
    symbol.add(new Mesh(tail, new MeshBasicMaterial({color: 0xffe1a1, side: DoubleSide})));
    return symbol;
  }

  function sphereVolume(radius, color, ghost = false) {
    const sphere = new Group();
    const shell = new Mesh(new SphereGeometry(radius, 32, 16),
      new MeshBasicMaterial({color, transparent: true, opacity: ghost ? 0.04 : 0.13, depthWrite: false}));
    sphere.add(shell);
    for (let axis = 0; axis < 3; axis++) {
      const outline = ring(radius, color, ghost ? 0.65 : 0.9, ghost);
      if (axis === 1) outline.rotation.x = Math.PI / 2;
      if (axis === 2) outline.rotation.y = Math.PI / 2;
      outline.renderOrder = ghost ? 5 : 4;
      sphere.add(outline);
    }
    return sphere;
  }

  function collisionSphere(key, ghost = false) {
    const color = ghost ? "#d9e1e5" : data.colors[key];
    const sphere = sphereVolume(episode.radii[key], color, ghost);
    sphere.visible = false;
    group.add(sphere);
    return sphere;
  }

  function groundDrop(key, radius = episode.radii[key]) {
    const color = data.colors[key];
    const shadow = new Group();
    shadow.add(new Mesh(new CircleGeometry(radius, 24),
      new MeshBasicMaterial({color: 0x080f12, opacity: 0.55, transparent: true, depthWrite: false, depthTest: false})));
    const edge = ring(radius, color, 0.58);
    edge.material.depthTest = false;
    shadow.add(edge);
    const line = new Line(new BufferGeometry().setAttribute("position", new Float32BufferAttribute(new Float32Array(6), 3)),
      new LineBasicMaterial({color, opacity: 0.55, transparent: true, depthWrite: false}));
    line.frustumCulled = false;
    group.add(shadow, line);
    return {shadow, line};
  }

  function updateDrop({shadow, line}, pos) {
    const ground = pos ? groundHeight(pos.x, pos.y, true) : null;
    shadow.visible = line.visible = ground !== null;
    if (ground === null) return null;
    shadow.position.set(pos.x, pos.y, ground);
    const vertices = line.geometry.getAttribute("position");
    vertices.setXYZ(0, pos.x, pos.y, ground);
    vertices.setXYZ(1, pos.x, pos.y, pos.z);
    vertices.needsUpdate = true;
    return pos.z - groundHeight(pos.x, pos.y);
  }

  function eventLabel(event) {
    return ({
      closest: "Closest approach", reach: "Reach", hit: "Hit", inferred: "Interpolated contact",
      crash: "Crash", legacy: "Legacy tag",
    })[event.kind];
  }

  function buildEvents() {
    const list = byId("events"), ticks = byId("ticks");
    list.replaceChildren();
    ticks.replaceChildren();
    eventButtons = episode.events.map((event) => {
      const label = eventLabel(event);
      const t = `${event.t.toFixed(3)} s`;
      const detail = event.kind === "closest" ? ["Interpolated truth tracks"] : event.reasons.map(title);
      const hint = [label, t, ...detail].join(" · ");
      const jump = document.createElement("button"), tick = document.createElement("button");
      for (const button of [jump, tick]) {
        button.type = "button";
        button.dataset.kind = event.kind;
        button.title = hint;
        button.setAttribute("aria-pressed", "false");
        button.addEventListener("click", () => jumpTo(event));
      }
      jump.className = "event jump";
      jump.textContent = `${label} ${t}`;
      tick.className = "event tick";
      tick.tabIndex = -1;
      tick.setAttribute("aria-label", hint);
      tick.style.left = `${episode.t_end ? 100 * event.t / episode.t_end : 0}%`;
      list.append(jump);
      ticks.append(tick);
      return {event, jump, tick};
    });
    if (!episode.events.length) list.textContent = "No replay events";
    showGhost(null);
  }

  function showGhost(event) {
    const bounds = new Box3();
    const sample = event ? bracket(event.t) : null;
    for (const key of craftKeys) {
      const ghost = ghosts[key];
      const pose = sample ? sampleTrack(key, sample) : null;
      ghost.visible = pose !== null;
      if (pose) {
        ghost.position.copy(pose.pos);
        const margin = new Vector3().setScalar(episode.radii[key] + episode.reach);
        bounds.expandByPoint(pose.pos.clone().sub(margin)).expandByPoint(pose.pos.clone().add(margin));
      }
    }
    for (const item of eventButtons) {
      for (const button of [item.jump, item.tick]) button.setAttribute("aria-pressed", String(item.event === event));
    }
    clearGhost.hidden = !event;
    return bounds;
  }

  function jumpTo(event) {
    setPlaying(false);
    seek(event.t);
    const bounds = showGhost(event);
    if (!bounds.isEmpty()) frame(bounds);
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
    terrain = data.terrains[episode.terrain_key];
    byId("location").textContent = `${terrainName(episode.terrain)} · ENU metres`;
    byId("credit").textContent = terrain?.credit ?? "";
    byId("outcome").textContent = episode.legacy_tag && episode.outcome === "tagged" ? "Legacy tag" : title(episode.outcome);
    byId("reason").textContent = title(episode.reason);
    byId("legacy-note").hidden = !episode.legacy_tag;
    byId("reach-legend").textContent = episode.reach_in_3d ? "Marker reach sphere" : "Marker reach cylinder";
    byId("reach-distance-label").textContent = episode.reach_in_3d ? "Marker distance (3D)" : "Marker distance (XY)";
    byId("collision-legend").title = `Fixed-wing radius ${episode.radii.wing.toFixed(3)} m · Quad radius ${episode.radii.quad.toFixed(3)} m`;
    byId("duration").textContent = `${episode.t_end.toFixed(2)} s`;
    timeline.max = episode.t_end;
    timeline.step = episode.step;

    trackSpeeds();
    const half = episode.half_width;
    flightBox = new Box3(new Vector3(-half, -half, 0), new Vector3(half, half, 0));
    for (const [key, track] of Object.entries(episode.tracks)) {
      const radius = new Vector3().setScalar(episode.radii[key] ?? 0);
      for (const p of track) {
        if (!p) continue;
        flightBox.expandByPoint(v3(p).sub(radius)).expandByPoint(v3(p).add(radius));
        const ground = groundHeight(p[0], p[1]);
        if (ground !== null) flightBox.min.z = Math.min(flightBox.min.z, ground);
      }
    }
    const center = v3(episode.marker);
    const reach = new Vector3().setScalar(episode.reach_in_3d ? episode.reach : 0);
    flightBox.expandByPoint(center.clone().sub(reach)).expandByPoint(center.clone().add(reach));
    flightBox.min.z = Math.min(flightBox.min.z, groundHeight(center.x, center.y) ?? center.z);
    group = new Group();
    scene.add(group);
    mapBox = buildGround(terrain);
    volume();
    for (const [kind, samples] of Object.entries(episode.tracks)) trackLine(samples, kind);
    wing = aircraft();
    quad = new Mesh(new OctahedronGeometry(episode.radii.quad / 3), new MeshBasicMaterial({color: data.colors.quad}));
    estimate = new Mesh(new OctahedronGeometry(episode.radii.quad / 3),
      new MeshBasicMaterial({color: data.colors.estimate, wireframe: true}));
    group.add(wing, quad, estimate);
    collisions = Object.fromEntries(craftKeys.map((key) => [key, collisionSphere(key)]));
    ghosts = Object.fromEntries(craftKeys.map((key) => [key, collisionSphere(key, true)]));
    drops = Object.fromEntries(craftKeys.map((key) => [key, groundDrop(key)]));
    buildEvents();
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

  function bracket(target) {
    const times = episode.times;
    let i = 0, j = times.length;
    while (j - i > 1) {
      const mid = Math.floor((i + j) / 2);
      if (times[mid] <= target) i = mid;
      else j = mid;
    }
    if (j === times.length || target <= times[i]) return {i, j: i, mix: 0};
    return {i, j, mix: (target - times[i]) / (times[j] - times[i])};
  }

  function sampleTrack(key, {i, j, mix}) {
    const rows = episode.tracks[key];
    const a = rows[i], b = rows[j];
    if (!a || !b) return null;
    return {a, b, mix, pos: v3(a).lerp(v3(b), mix)};
  }

  function place(object, pos) {
    object.visible = pos != null;
    if (pos) object.position.copy(pos);
  }

  function readout(id, value, unit = "m", digits = 2) {
    byId(id).textContent = value == null ? "—" : `${value.toFixed(digits)} ${unit}`;
  }

  function seek(target) {
    time = Math.min(episode.t_end, Math.max(0, target));
    timeline.value = time;
    timeline.setAttribute("aria-valuetext", `${time.toFixed(3)} seconds`);
    byId("clock").textContent = `${time.toFixed(3)} / ${episode.t_end.toFixed(2)} s`;
    const sample = bracket(time);
    const fw = sampleTrack("wing", sample), q = sampleTrack("quad", sample), est = sampleTrack("estimate", sample);
    const speed = fw?.a[4] != null && fw.b[4] != null ? MathUtils.lerp(fw.a[4], fw.b[4], fw.mix) : null;
    place(wing, fw?.a[3] && fw.b[3] ? fw.pos : null);
    if (wing.visible) {
      const orientation = ([w, x, y, z]) => new Quaternion(x, y, z, w).normalize();
      wing.quaternion.copy(orientation(fw.a[3])).slerp(orientation(fw.b[3]), fw.mix);
    }
    place(quad, q?.pos);
    place(estimate, est?.pos);
    const gap = fw && q ? fw.pos.distanceTo(q.pos) - (episode.radii.wing + episode.radii.quad) : null;
    const touching = gap !== null && gap <= 0;
    const positions = {wing: fw?.pos, quad: q?.pos};
    for (const key of craftKeys) {
      const sphere = collisions[key];
      place(sphere, positions[key]);
      for (const part of sphere.children) part.material.color.set(touching ? data.colors.hit : data.colors[key]);
      sphere.children[0].material.opacity = touching ? 0.4 : 0.13;
      readout(`${key}-agl`, updateDrop(drops[key], positions[key]), "m", 1);
    }
    readout("speed", speed, "m/s", 1);
    readout("gap", gap);
    byId("gap").classList.toggle("contact", touching);
    if (touching) byId("gap").append(" · contact");
    const marker = v3(episode.marker);
    const markerDz = episode.reach_in_3d ? (fw?.pos.z ?? marker.z) - marker.z : 0;
    readout("reach-distance", fw ? Math.hypot(fw.pos.x - marker.x, fw.pos.y - marker.y, markerDz) : null);
    readout("quad-floor", q?.pos.z, "m", 1); // Plan-sim §8.1 room floor is z = 0.
    readout("estimate-error", q && est ? q.pos.distanceTo(est.pos) : null);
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
  topToggle.addEventListener("click", () => {
    topDown = !topDown;
    orbit.enabled = !topDown;
    topOrbit.enabled = topDown;
    topToggle.setAttribute("aria-pressed", String(topDown));
    byId("camera-hint").textContent = topDown
      ? "North up · Drag to pan · Scroll to zoom"
      : "Drag to orbit · Scroll to zoom · Right-drag to pan";
    frame(framedBox);
  });
  clearGhost.addEventListener("click", () => {
    eventButtons.find(({jump}) => jump.getAttribute("aria-pressed") === "true")?.jump.focus();
    showGhost(null);
  });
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
    sizeTopCamera();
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
    (topDown ? topOrbit : orbit).update();
    renderer.render(scene, topDown ? topCamera : camera);
  });
"""


def sample_at(times, rows, t):
    i = max(0, bisect_right(times, t) - 1)
    j = i if t <= times[i] else min(i + 1, len(times) - 1)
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
    unit_rings = [np.insert(circle, axis, 0, axis=0) for axis in range(3)]
    marker = np.asarray(episode["marker"])
    reach = episode["reach"]
    reach_height = bounds[2][1] + reach
    color = COLORS["marker"]
    reach_outline = marker[:2, None] + reach * circle
    if episode["reach_in_3d"]:
        for ring in unit_rings:
            ax.plot(*(marker[:, None] + reach * ring), color=color, alpha=0.8, zorder=8)
        east, north = np.column_stack((reach_outline, marker[:2]))
        # Project the outline and drop line onto the displayed terrain grid.
        j = (np.searchsorted(axis, east, side="right") - 1).clip(0, len(axis) - 2)
        i = (np.searchsorted(axis, north, side="right") - 1).clip(0, len(axis) - 2)
        u = (east - axis[j]) / (axis[j + 1] - axis[j])
        v = (north - axis[i]) / (axis[i + 1] - axis[i])
        low = ground[i, j] * (1 - u) + ground[i, j + 1] * u
        high = ground[i + 1, j] * (1 - u) + ground[i + 1, j + 1] * u
        z = low * (1 - v) + high * v
        ax.plot(east[:-1], north[:-1], z[:-1], color=color, linestyle="--", alpha=0.6, zorder=3)
        ax.plot([marker[0]] * 2, [marker[1]] * 2, [z[-1], marker[2]], color=color, alpha=0.6, zorder=3)
    else:
        ax.plot(*reach_outline, zs=marker[2], color=color, zorder=8)
        ax.plot(*reach_outline, zs=reach_height, color=color, alpha=0.65, zorder=3)
        for east, north in reach_outline[:, :-1:16].T:
            ax.plot([east] * 2, [north] * 2, [marker[2], reach_height], color=color, alpha=0.45, zorder=3)
    ax.scatter(*marker, color=color, s=14, zorder=8)
    square = np.asarray([[-half, -half], [half, -half], [half, half], [-half, half], [-half, -half]])
    ax.plot(*square.T, zs=0, color="#a2c6c2", linewidth=0.8, alpha=0.7, zorder=2)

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

    sphere_rings = {
        key: [ax.plot([], [], [], color=COLORS[key], alpha=0.85, linewidth=1, zorder=11)[0] for _ in range(3)]
        for key in episode["radii"]
    }
    craft = Poly3DCollection([], facecolor="#ffe1a1", edgecolor="#54483b", linewidth=0.5, zorder=10)
    ax.add_collection3d(craft)
    vertices = np.asarray(WING_SHAPE) * (episode["radii"]["wing"] / max(abs(y) for _, y, _ in WING_SHAPE))
    ax.set(xlim=(-extent, extent), ylim=(-extent, extent), zlim=(min(ground.min(), bounds[2][0]), reach_height))
    ax.set_box_aspect((2 * extent, 2 * extent, np.ptp(ax.get_zlim())))

    label = episode["terrain"].replace("_", " ").title() + "  /  " + episode["label"]
    fig.text(0.045, 0.94, "AIRLEAGUE   /   FLIGHT REPLAY", color="#ffe07a", fontfamily="monospace", fontsize=11)
    fig.text(0.045, 0.87, label, color="#edf3ef", fontsize=20, weight="bold")
    outcome = episode["outcome"].replace("_", " ").title()
    if episode["legacy_tag"] and episode["outcome"] == "tagged":
        outcome = "Legacy tag"
    result = f"{outcome}  ·  {episode['t_end']:.2f} s"
    fig.text(0.955, 0.94, result, ha="right", color="#ffe07a", fontfamily="monospace", fontsize=11)
    clock = fig.text(0.955, 0.865, "", ha="right", color="#edf3ef", fontfamily="monospace", fontsize=15)
    fig.text(0.045, 0.077, "Fixed-wing airspeed", color=SPEED_HIGH, fontsize=10)
    fig.text(0.27, 0.077, "Quad truth", color=COLORS["quad"], fontsize=10)
    fig.text(0.40, 0.077, "Quad estimate", color=COLORS["estimate"], fontsize=10)
    fig.text(0.58, 0.077, "Game ENU · metres", color="#a1b0ac", fontsize=10)
    if terrain and terrain["credit"]:
        fig.text(0.045, 0.035, terrain["credit"], color="#a1b0ac", fontsize=6)

    def draw(t):
        poses = {}
        for kind, rows in tracks.items():
            a, b, mix = sample_at(episode["times"], rows, t)
            present = a is not None and b is not None
            if present:
                position = np.asarray(a[:3])
                position = position + mix * (np.asarray(b[:3]) - position)
                poses[kind] = position
            if kind == "wing":
                craft.set_visible(present and a[3] is not None)
                if not craft.get_visible():
                    continue
                quat = np.asarray(a[3])
                if b[3] is not None:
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
        touching = (
            "wing" in poses and "quad" in poses
            and np.linalg.norm(poses["wing"] - poses["quad"]) <= sum(episode["radii"].values())
        )
        for key, rings in sphere_rings.items():
            for line, unit in zip(rings, unit_rings, strict=True):
                line.set_visible(key in poses)
                if key in poses:
                    line.set_data_3d(*(poses[key][:, None] + episode["radii"][key] * unit))
                    line.set_color(COLORS["hit"] if touching else COLORS[key])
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
