"""CAD-style film of an airframe evolving inside the league (airframe.jsonl from --airframe-rl).

Each league update's mean design is reconstructed with sim/tools/airframe_render.py, aligned at the main-wing root
leading edge and morphed in a fixed oblique perspective view. Headless Chrome renders the frames and ffmpeg encodes
the film.

    uv run --no-sync python -m sim.tools.morph_film \
        --airframe train/results/2026-12-05/antioch_final/league-af/airframe.jsonl \
        --out sim/replays/morph/airframe_evolution_film.mp4
"""

import argparse
import json
import shutil
import subprocess
import time
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import sim.tools.airframe_render as ar

HERE = Path(__file__).resolve().parent


def mesh_keep_order(points, quads, _surfaces, *, origin):
    """Like airframe_render.mesh_data, but keeps AeroSandbox's vertex order so designs of one layout share topology."""
    faces = quads[:, [[0, 1, 3], [1, 2, 3]]].reshape(-1, 3)
    return {"points": ar.world_coords(points - origin).round(6), "faces": faces}


def wing_lines(wing, points, chord_axis, chord_origin):
    """Skin lines on the same section tracks as wing_data's mesh."""
    sections = wing.xsecs
    n = len(sections)
    # Each track runs root to tip. Around the foil they run upper TE -> LE -> lower TE.
    tracks = points.reshape(2 if wing.symmetric else 1, -1, n, 3)[0]
    mid = len(tracks) // 2
    chord_fractions = (tracks[:, 0] - chord_origin) @ chord_axis / sections[0].chord
    upper = chord_fractions[:mid + 1][::-1]
    spar_hi = int(np.searchsorted(upper, .25))
    f = (.25 - upper[spar_hi - 1]) / (upper[spar_hi] - upper[spar_hi - 1])
    ribs = [tracks[:, 0], tracks[:, -1]]
    edges = [tracks[0], tracks[mid], tracks[-1], *ribs]
    spar = [(1 - f) * tracks[mid - spar_hi + 1] + f * tracks[mid - spar_hi],
            (1 - f) * tracks[mid + spar_hi - 1] + f * tracks[mid + spar_hi]]
    hinge_lines = []
    hinge_marker = None
    for i, section in enumerate(sections[:-1]):
        for control in section.control_surfaces:
            upper_hinge = mid - int(np.argmin(np.abs(upper - control.hinge_point)))
            lower_hinge = 2 * mid - upper_hinge
            hinge_lines.extend(tracks[j, i:i + 2] for j in (upper_hinge, lower_hinge))
            for station, adjacent in ((i, i - 1), (i + 1, i + 1)):
                neighbors = sections[adjacent].control_surfaces if 0 <= adjacent < n - 1 else ()
                if not any(c.name == control.name and c.hinge_point == control.hinge_point for c in neighbors):
                    # A moving hinge can cross a cosine sample between rounds. Use corresponding
                    # chord stations on the existing skin for every control end rib.
                    chord_samples = np.linspace(upper[mid - upper_hinge], upper[-1], ar.CHORD_SAMPLES)
                    for skin in (tracks[mid::-1, station], tracks[mid:, station]):
                        hinge_lines.append(np.stack([np.interp(chord_samples, upper, axis) for axis in skin.T], axis=1))
            hinge_marker = tracks[upper_hinge, i:i + 2].mean(axis=0)
    features = {"edge": edges, "panel": spar + hinge_lines}
    if wing.symmetric:
        for paths in features.values():
            paths.extend([path * [1, 1, -1] for path in paths])
        if hinge_marker is not None:
            hinge_marker = hinge_marker * [1, 1, -1]
    # Place the leader on an actual spar segment, inboard of the tip.
    stations = (tracks[mid] - tracks[mid, 0]) @ (tracks[mid, -1] - tracks[mid, 0])
    marker = np.array([np.interp(.6 * stations[-1], stations, axis) for axis in spar[0].T])
    return features, {"spar": marker, "hinge": hinge_marker}


def design_meshes(raw):
    plane = ar.build_airplane(np.asarray(raw, dtype=np.float32))
    main = plane.wings[0]
    root, tip = main.xsecs[0], main.xsecs[-1]
    mesh_for_design = partial(mesh_keep_order, origin=root.xyz_le)

    def world(points):
        return ar.world_coords(np.asarray(points) - root.xyz_le)

    original, ar.mesh_data = ar.mesh_data, mesh_for_design
    try:
        meshes = [ar.wing_data(wing) for wing in plane.wings]
    finally:
        ar.mesh_data = original
    drafting = {"edge": [], "panel": []}
    for wing, mesh in zip(plane.wings, meshes, strict=True):
        le = world(wing.mesh_line(0, add_camber=False))
        te = world(wing.mesh_line(1, add_camber=False))
        lines, markers = wing_lines(wing, mesh["points"], (te[0] - le[0]) / wing.xsecs[0].chord, le[0])
        for kind, paths in drafting.items():
            paths.extend(lines[kind])
        if wing is main:
            anchors = {"rootLE": le[0], "rootTE": te[0], "tipLE": le[-1], "tipTE": te[-1],
                       **{name: point for name, point in markers.items() if point is not None}}
    for fuselage in plane.fuselages:
        points, quads = fuselage.mesh_body(tangential_resolution=ar.FUSELAGE_SAMPLES)
        mesh = mesh_for_design(points, quads, None)
        meshes.append(mesh)
        rings = mesh["points"].reshape(-1, ar.FUSELAGE_SAMPLES, 3)[1:-1]
        drafting["panel"].extend(np.concatenate((rings, rings[:, :1]), axis=1))
    fuselage = plane.fuselages[0]
    anchors.update(nose=world(fuselage.xsecs[0].xyz_c), tail=world(fuselage.xsecs[-1].xyz_c))
    return meshes, {
        "span": float(plane.b_ref),
        "chord": float(root.chord),
        "tipChord": float(tip.chord),
    }, {**{kind: line_segments(paths) for kind, paths in drafting.items()},
        "anchors": {name: point.round(6).tolist() for name, point in anchors.items()}}


def line_segments(paths):
    return np.concatenate([np.stack((path[:-1], path[1:]), axis=1) for path in paths]).round(6).ravel().tolist()


def load_rounds(path):
    rows = {}
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        rows[row["update"]] = row  # a restarted run rewrites update 0: keep the last copy of each update
    return [rows[k] for k in sorted(rows)]


def build_data(rounds, fps, width, height):
    keys, stats, drafting = [], [], []
    for row in rounds:
        meshes, dimensions, drawings = design_meshes(row["mean_raw"])
        keys.append(meshes)
        stats.append({**dimensions, "update": row["update"], "payoff": row.get("mean_design_payoff")})
        drafting.append(drawings)
    base = keys[0]
    for meshes in keys[1:]:
        if [m["points"].shape for m in meshes] != [m["points"].shape for m in base] or \
                any(not np.array_equal(m["faces"], b["faces"]) for m, b in zip(meshes, base, strict=True)):
            raise ValueError("league rounds do not share one mesh topology; cannot morph vertex-wise")
    for drawings in drafting[1:]:
        if any(len(drawings[kind]) != len(drafting[0][kind]) for kind in ("edge", "panel")) or \
                drawings["anchors"].keys() != drafting[0]["anchors"].keys():
            raise ValueError("league rounds do not share one set of CAD features")
    return {
        "fps": fps, "width": width, "height": height,
        "topology": [m["faces"].ravel().tolist() for m in base],
        "keys": [[m["points"].ravel().tolist() for m in meshes] for meshes in keys],
        "stats": stats, "drafting": drafting,
    }


class Handler(BaseHTTPRequestHandler):
    def __init__(self, assets, frames, state, *args, **kwargs):
        self.assets, self.frames, self.state = assets, frames, state
        super().__init__(*args, **kwargs)

    def log_message(self, *_):
        pass

    def reply(self, data, kind="text/plain", status=200):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        asset = self.assets.get(self.path.split("?")[0])
        self.reply(*asset) if asset else self.reply(b"missing", status=404)

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.state["activity"] = time.monotonic()
        if self.path.startswith("/frame/"):
            (self.frames / f"{int(self.path.rsplit('/', 1)[1]):05d}.jpg").write_bytes(body)
        elif self.path == "/status":
            message = json.loads(body)
            if message.get("line"):
                print(message["line"], flush=True)
            self.state.update(message)
        self.reply(b"OK")


def render(data, out, workdir):
    assets = {
        "/": (b'<!doctype html><meta charset="utf-8"><body style="margin:0;background:#000">'
              b'<script type="module" src="/film.js"></script>', "text/html"),
        "/data.json": (json.dumps(data, separators=(",", ":")).encode(), "application/json"),
        "/three.js": ((ar.THREE / "build/three.module.js").read_bytes(), "text/javascript"),
        "/film.js": ((HERE / "morph_film.js").read_bytes(), "text/javascript"),
    }
    frames = workdir / "frames"
    frames.mkdir()
    state = {"activity": time.monotonic()}
    log = (workdir / "chrome.log").open("wb")
    with HTTPServer(("127.0.0.1", 0), partial(Handler, assets, frames, state)) as server:
        server.timeout = 1
        command = [*ar.chrome_command(), "--headless", "--no-first-run", "--disable-background-networking",
                   "--disable-background-timer-throttling", "--disable-renderer-backgrounding",
                   "--enable-unsafe-swiftshader", "--use-angle=metal", f"--user-data-dir={workdir / 'profile'}",
                   f"--window-size={data['width']},{data['height']}", f"http://127.0.0.1:{server.server_port}/"]
        with subprocess.Popen(command, stdout=log, stderr=log) as chrome:
            try:
                while "done" not in state and "error" not in state and chrome.poll() is None:
                    server.handle_request()
                    if time.monotonic() - state["activity"] > 120:
                        raise RuntimeError("renderer stalled")
            finally:
                if chrome.poll() is None:
                    chrome.terminate()
    if "error" in state:
        raise RuntimeError(state["error"])
    if state.get("done") != len(list(frames.glob("*.jpg"))) or not state.get("done"):
        raise RuntimeError("renderer exited before all frames were collected")
    subprocess.run([shutil.which("ffmpeg") or "/usr/local/bin/ffmpeg", "-loglevel", "error", "-y",
                    "-framerate", str(data["fps"]), "-i", str(frames / "%05d.jpg"),
                    "-c:v", "libx264", "-preset", "slow", "-crf", "15", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(out)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--airframe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--size", type=int, default=1080, help="square side in pixels (LinkedIn-friendly)")
    args = parser.parse_args()
    started = time.monotonic()
    data = build_data(load_rounds(args.airframe), args.fps, args.size, args.size)
    print(f"built {len(data['keys'])} rounds of geometry in {time.monotonic() - started:.1f} s", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="morph-film-") as folder:
        render(data, args.out, Path(folder))
    print(f"wrote {args.out} in {time.monotonic() - started:.1f} s")


if __name__ == "__main__":
    main()
