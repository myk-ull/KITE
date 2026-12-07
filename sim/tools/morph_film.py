"""Studio-style film of an airframe evolving inside the league (airframe.jsonl from --airframe-rl).

Each league update's mean design is rebuilt with the real reconstructed geometry (sim/tools/airframe_render.py) and
morphed smoothly in three.js; frames are rendered deterministically in headless Chrome and encoded with ffmpeg.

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


def mesh_keep_order(points, quads, surfaces):
    """Like airframe_render.mesh_data, but keeps AeroSandbox's vertex order so designs of one layout share topology."""
    faces = quads[:, [[0, 1, 3], [1, 2, 3]]].reshape(-1, 3)
    # Faces stay in mesh order (not sorted by paint): control-surface paint boundaries move between designs, but the
    # connectivity does not, so every round can share round 0's face order and paint groups.
    return {"positions": ar.world_coords(points).round(6).ravel().tolist(), "faces": faces, "tags": np.repeat(surfaces, 2)}


def paint_groups(mesh):
    order = np.argsort(mesh["tags"], kind="stable")
    names, starts, counts = np.unique(mesh["tags"][order], return_index=True, return_counts=True)
    return {"indices": mesh["faces"][order].ravel().tolist(),
            "groups": [(3 * int(s), 3 * int(c), str(n)) for n, s, c in zip(names, starts, counts, strict=True)]}


def design_meshes(raw):
    plane = ar.build_airplane(np.asarray(raw, dtype=np.float32))
    original, ar.mesh_data = ar.mesh_data, mesh_keep_order
    try:
        meshes = [ar.wing_data(wing) for wing in plane.wings]
    finally:
        ar.mesh_data = original
    for fuselage in plane.fuselages:
        points, quads = fuselage.mesh_body(tangential_resolution=ar.FUSELAGE_SAMPLES)
        meshes.append(mesh_keep_order(points, quads, np.full(len(quads), "fuselage")))
    return meshes, float(plane.b_ref)


def load_rounds(path):
    rows = {}
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        rows[row["update"]] = row  # a restarted run rewrites update 0: keep the last copy of each update
    return [rows[k] for k in sorted(rows)]


def build_data(rounds, fps, width, height):
    keys, spans = [], []
    for row in rounds:
        meshes, span = design_meshes(row["mean_raw"])
        keys.append(meshes)
        spans.append(span)
    base = keys[0]
    for meshes in keys[1:]:
        if [len(m["positions"]) for m in meshes] != [len(m["positions"]) for m in base] or \
                any(not np.array_equal(m["faces"], b["faces"]) for m, b in zip(meshes, base, strict=True)):
            raise ValueError("league rounds do not share one mesh topology; cannot morph vertex-wise")
    stats = []
    for row, span in zip(rounds, spans, strict=True):
        f = row.get("fields", {})
        stats.append({
            "update": row["update"], "span": span,
            "sweep": f.get("wing_sweep"), "chord": f.get("wing_root_chord"),
            "fuselage": f.get("fus_length"),
            "payoff": row.get("mean_design_payoff"), "population": row.get("fitness_mean"),
            "passed": (row.get("proposal") or {}).get("passed"), "submitted": (row.get("proposal") or {}).get("submitted"),
        })
    return {
        "fps": fps, "width": width, "height": height,
        "layout": rounds[0].get("layout", "tailless"),
        "topology": [paint_groups(m) for m in base],
        "keys": [[m["positions"] for m in meshes] for meshes in keys],
        "stats": stats,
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
