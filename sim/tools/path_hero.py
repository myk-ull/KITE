"""Render slide-ready flight paths from recorded GameEnv episodes."""

import argparse
from dataclasses import dataclass
from functools import cache
import math
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from contourpy import contour_generator
from matplotlib.collections import LineCollection, TriMesh
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Circle, Polygon, Rectangle
from matplotlib.ticker import MaxNLocator
from matplotlib.tri import Triangulation
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from sim.tools.replay_viewer import collision_radii
from sim.world.terrain import Heightmap


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "docs/pitch/figures/paths"
PREPOST = ROOT / "runs/prepost-paths"
CODESIGN = ROOT / "sim/replays/codesign_ab/episodes"
CAPTURE_ARCHIVE = ROOT / "runs/check-v4/blue_mountains/recorded"
BLUE = "blue_mountains"
WIDTH, HEIGHT, DPI = 1920, 1080, 100
BG, TEXT, NEUTRAL = "#0f1115", "#e8e6e1", "#8a8f98"
WING, QUAD, GOOD, BAD = "#4aa3ff", "#ff8a3d", "#3ccf91", "#ff5c5c"
PANEL, EDGE = "#151a21", "#303743"
TRACKS = ("fixedwing", "quad", "marker")
XYZ = ("x", "y", "z")
RESULTS = {
    "reached": "Reached",
    "tagged": "Tagged",
    "timeout": "Timed out",
    "crash_fw": "Fixed-wing ended",
    "crash_quad": "Quad ended",
    "crash_both": "Both ended",
}
HERO = {
    "tagged": ("capture", "The quad tags the fixed-wing", "Tag"),
    "reached": ("reach", "The fixed-wing reaches the marker", "Reach"),
}


def pt(px):
    return px * 72 / DPI


@dataclass
class Episode:
    path: Path
    header: dict
    times: np.ndarray
    wing: np.ndarray
    quad: np.ndarray
    marker: np.ndarray
    events: list

    @property
    def rules(self):
        return self.header["manifest"]["config"]["rules"]

    @property
    def reach(self):
        return self.rules["reach_m"]

    @property
    def nogo(self):
        if self.rules.get("enforce_quad_nogo"):
            return self.rules["start_nogo_m"]
        return 0.0

    @property
    def end(self):
        return self.header["t_end"]

    @property
    def outcome(self):
        return self.header["outcome"]

    def event_index(self):
        # The recorder always includes the terminal sample. Prefer a recorded
        # event at a compatible truth sample when the flag precedes termination.
        event_times = {row["t"] for row in self.events if row["event"] == self.outcome}
        if self.header["reason"] == self.outcome:
            event_times.add(self.end)
        if self.outcome == "tagged":
            distance = np.linalg.norm(self.wing - self.quad, axis=1)
            radius = sum(collision_radii(self.header).values())
        else:
            distance = np.linalg.norm(self.wing - self.marker, axis=1)
            radius = self.reach
        # Native judgement compares float32 distances and radii.
        eligible = np.flatnonzero(
            np.isin(self.times, list(event_times)) & (distance.astype(np.float32) <= np.float32(radius))
        )
        return int(eligible[0]) if len(eligible) else None


def relative(path):
    return os.path.relpath(path, OUTPUT)


def short_path(path):
    return os.path.relpath(path, ROOT)


def discover(roots):
    paths = set()
    for root in roots:
        if (root / "header.parquet").is_file():
            paths.add(root.resolve())
        else:
            paths.update(path.parent.resolve() for path in root.rglob("header.parquet"))
    return sorted(
        path for path in paths
        if (path / "streams.parquet").is_file() and (path / "events.parquet").is_file()
    )


def read_episode(path, header):
    streams = pq.read_table(
        path / "streams.parquet",
        columns=["body", "t", *XYZ],
        filters=[("frame", "=", "game"), ("kind", "=", "truth"), ("body", "in", list(TRACKS))],
    )
    tracks = {}
    for body in TRACKS:
        table = streams.filter(pc.equal(streams["body"], body)).sort_by("t")
        tracks[body] = (table["t"].to_numpy(), np.column_stack([table[field].to_numpy() for field in XYZ]))
    times, wing = tracks["fixedwing"]
    quad_times, quad = tracks["quad"]
    marker_times, marker = tracks["marker"]
    if len(times) < 2 or not (np.array_equal(times, quad_times) and np.array_equal(times, marker_times)):
        raise ValueError("expected synchronized game-frame truth tracks")
    if (
        not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
        or times[-1] != header["t_end"]
        or not np.isfinite(marker).all()
        or not np.all(marker == marker[0])
    ):
        raise ValueError("expected increasing truth times through the terminal sample and a stationary marker")
    events = pq.read_table(path / "events.parquet", columns=["t", "event"]).to_pylist()
    return Episode(path, header, times, wing, quad, marker[0], events)


@cache
def dem_for(digest, datum, terrain_path):
    for candidate in dict.fromkeys((ROOT / terrain_path, ROOT / "sim/terrain/blue_mountains.pt")):
        if candidate.is_file():
            terrain = Heightmap.load(candidate, "cpu")
            if terrain.name == BLUE and terrain.sha256 == digest and terrain.datum_m == datum:
                return candidate, terrain
    raise ValueError(f"Blue Mountains DEM matching the recording ({digest[:12]}) is unavailable")


def terrain_for(ep):
    header = ep.header
    return dem_for(header["terrain_hash"], header["terrain_datum_m"], header["manifest"]["config"]["world"]["terrain_path"])


def ring_xy(point, radius, samples=144):
    angles = np.linspace(0, math.tau, samples + 1)
    return point[:2] + radius * np.column_stack((np.cos(angles), np.sin(angles)))


def ground(terrain, xy):
    return terrain.height(torch.as_tensor(xy, dtype=torch.float32)).numpy()


def on_ground(terrain, xy):
    return np.concatenate((xy, ground(terrain, xy)[..., None]), axis=-1)


@dataclass
class Camera:
    eye: np.ndarray
    basis: np.ndarray
    scale: float = 1.0
    offset: tuple = (0.0, 0.0)

    def coordinates(self, xyz):
        return (xyz - self.eye) @ self.basis

    def project(self, xyz):
        view = self.coordinates(xyz)
        return view[..., :2] / view[..., 2, None] * self.scale + self.offset


def scene_camera(ep, terrain, index):
    wing, quad = ep.wing[:index + 1], ep.quad[:index + 1]
    paths = np.vstack((wing, quad))
    paths = paths[np.isfinite(paths).all(axis=1)]
    marker_base = on_ground(terrain, ep.marker[None, :2])
    bounds = np.vstack((
        paths, ep.marker - ep.reach, ep.marker + ep.reach, marker_base,
        on_ground(terrain, ring_xy(ep.marker, ep.nogo)),
    ))
    center = (bounds.max(axis=0) + bounds.min(axis=0)) / 2
    span = np.linalg.norm(np.ptp(bounds, axis=0))
    best = None
    # Look northward from the south so the higher regional ridges sit behind
    # the flight paths. Scan angles in that sector for readable traces.
    for bearing in np.radians(np.linspace(195, 345, 16)):
        elev = math.radians(27)
        look = np.array([math.cos(bearing) * math.cos(elev), math.sin(bearing) * math.cos(elev), math.sin(elev)])
        forward = -look
        right = np.cross(forward, [0, 0, 1])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        camera = Camera(center + look * 4 * span, np.column_stack((right, up, forward)))
        window = camera.project(bounds)
        lo, hi = window.min(axis=0), window.max(axis=0)
        camera.scale = min(1120 / (hi[0] - lo[0]), 470 / (hi[1] - lo[1]))
        camera.offset = np.array([960, 510]) - (lo + hi) / 2 * camera.scale
        samples = np.linspace(0, index, 24, dtype=int)
        separation = np.linalg.norm(camera.project(wing[samples]) - camera.project(quad[samples]), axis=1)
        finite = separation[np.isfinite(separation)]
        if not len(finite):
            continue
        subject = (wing[index] + quad[index]) / 2 if ep.outcome == "tagged" else wing[index]
        reference = ep.marker if ep.outcome == "tagged" else quad[index]
        event_space = np.linalg.norm(camera.project(subject) - camera.project(reference))
        # Score screen-space separation before the event and keep an opening
        # between the outcome and the other subject in the shot.
        score = np.median(finite) + event_space / 4
        if best is None or score > best[0]:
            best = (score, camera)
    return best[1], best[0], center, span


@dataclass
class Hero:
    episode: Episode
    terrain_path: Path
    terrain: Heightmap
    index: int
    camera: Camera
    clarity: float
    center: np.ndarray
    span: float

    @property
    def t(self):
        return self.episode.times[self.index]

    @property
    def measure(self):
        ep = self.episode
        if ep.outcome == "tagged":
            separation = np.linalg.norm(ep.wing[:self.index + 1] - ep.quad[:self.index + 1], axis=1)
            return float(np.nanmin(separation) - sum(collision_radii(ep.header).values()))
        return float(np.linalg.norm(ep.wing[self.index] - ep.marker))


def load_candidates(paths, *, archive=False):
    tags, reaches, paired = [], [], {}
    for path in paths:
        try:
            header = pq.read_table(path / "header.parquet").to_pylist()[0]
            if header["terrain_id"] != BLUE:
                continue
            start, _, phase = path.name.rpartition("-")
            is_pair = phase in {"BEFORE_RL", "AFTER_RL"}
            if header["outcome"] not in HERO and not is_pair:
                continue
            ep = read_episode(path, header)
            if is_pair and not archive:
                paired.setdefault((path.parent, start), {})[phase] = ep
            if ep.outcome not in HERO or (archive and ep.outcome != "tagged"):
                continue
            if not ep.rules.get("reach_in_3d"):
                continue
            index = ep.event_index()
            if index is None:
                if ep.outcome == "tagged":
                    print(f"Skipped tag without a recorded 3D contact sample in {short_path(path)}", flush=True)
                continue
            if index == 0:
                continue
            terrain_path, terrain = terrain_for(ep)
            camera, clarity, center, span = scene_camera(ep, terrain, index)
            hero = Hero(ep, terrain_path, terrain, index, camera, clarity, center, span)
            (tags if ep.outcome == "tagged" else reaches).append(hero)
        except (ValueError, KeyError, IndexError, OSError) as exc:
            print(f"Skipped {short_path(path)} ({exc})", flush=True)
    return tags, reaches, paired


def choose_pair(pairs):
    options = []
    for pair in pairs.values():
        before, after = pair.get("BEFORE_RL"), pair.get("AFTER_RL")
        if before is None or after is None or before.outcome != "reached" or after.outcome == "reached":
            continue
        if before.header["terrain_hash"] != after.header["terrain_hash"] or before.nogo != after.nogo:
            continue
        starts = [(before.wing[0], after.wing[0]), (before.quad[0], after.quad[0]), (before.marker, after.marker)]
        if before.times[0] != after.times[0] or not all(np.array_equal(a, b) for a, b in starts):
            continue
        position = path_prefix(after.wing, after.times, before.end)[-1]
        divergence = np.linalg.norm(position[:2] - before.wing[-1, :2])
        if np.isfinite(divergence):
            options.append((float(divergence), before, after))
    if not options:
        raise ValueError("no matched Blue Mountains BEFORE_RL / AFTER_RL pair with a before-RL reach")
    _, before, after = min(options, key=lambda item: (-item[0], str(item[1].path)))
    return before, after


def slide(headline, context):
    fig = plt.figure(figsize=(WIDTH / DPI, HEIGHT / DPI), dpi=DPI, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(0, HEIGHT), facecolor=BG)
    ax.set_axis_off()
    label(ax, 96, 1024, context, 29, color=NEUTRAL, weight="bold")
    label(ax, 92, 949, headline, 68, weight="bold")
    return fig, ax


def label(ax, x, y, content, size=32, color=TEXT, **kwargs):
    return ax.text(x, y, content, fontsize=pt(size), color=color, va="center", **kwargs)


def legend(ax, *, nogo=True):
    entries = [(WING, "Fixed-wing", "-"), (QUAD, "Quad", "-"), (TEXT, "Marker", "o")]
    if nogo:
        entries.append((BAD, "Quad no-go ring", "--"))
    for i, (color, content, style) in enumerate(entries):
        x = 98 + i * 330
        if style == "o":
            ax.add_patch(Circle((x + 23, 63), 8, fill=False, color=color, lw=pt(3)))
        else:
            ax.plot([x, x + 46], [63, 63], style, color=color, lw=pt(4), solid_capstyle="round")
        label(ax, x + 64, 63, content, 30)


def terrain_faces(hero):
    camera, terrain = hero.camera, hero.terrain
    extent = hero.span * 4
    cell = terrain.cell_m
    lo = np.maximum(np.floor((hero.center[:2] - extent) / cell) * cell, -terrain.half_width_m)
    hi = np.minimum(np.ceil((hero.center[:2] + extent) / cell) * cell, terrain.half_width_m)
    east = np.linspace(lo[0], hi[0], int(round((hi[0] - lo[0]) / cell)) * 2 + 1)
    north = np.linspace(lo[1], hi[1], int(round((hi[1] - lo[1]) / cell)) * 2 + 1)
    xy = np.stack(np.meshgrid(east, north), axis=-1)
    vertices = on_ground(terrain, xy)
    indices = np.arange(xy.shape[0] * xy.shape[1]).reshape(xy.shape[:2])
    sw, se = indices[:-1, :-1], indices[:-1, 1:]
    nw, ne = indices[1:, :-1], indices[1:, 1:]
    faces = np.concatenate([np.stack((sw, se, nw), axis=-1), np.stack((nw, se, ne), axis=-1)]).reshape(-1, 3)
    points = vertices.reshape(-1, 3)
    depth = camera.coordinates(points)[:, 2]
    camera_distance = np.linalg.norm(camera.eye - hero.center)
    faces = faces[(depth[faces] > camera_distance / 4).all(axis=1)]
    used, faces = np.unique(faces, return_inverse=True)
    faces = faces.reshape(-1, 3)
    points, depth = points[used], depth[used]
    projected = camera.project(points)
    lo = projected[faces].min(axis=1)
    hi = projected[faces].max(axis=1)
    visible = (hi[:, 0] > 0) & (lo[:, 0] < WIDTH) & (hi[:, 1] > 100) & (lo[:, 1] < 893)
    faces = faces[visible]

    dz_dn, dz_de = np.gradient(vertices[..., 2], north, east)
    normal = np.column_stack((-dz_de.ravel()[used], -dz_dn.ravel()[used], np.ones(len(used))))
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    light = np.array([-0.71, -0.35, 0.61])
    intensity = np.clip((normal @ light - 0.05) / 0.95, 0, 1)
    elevation = points[:, 2]
    lo, hi = np.percentile(elevation[faces], [5, 95])
    height = np.clip((elevation - lo) / max(hi - lo, np.finfo(float).eps), 0, 1)
    x, y = projected.T
    edge = np.minimum.reduce([x, WIDTH - x, y - 100, 893 - y])
    screen_fade = np.clip(edge / 125, 0, 1)
    distance = np.max(np.abs(points[:, :2] - hero.center[:2]), axis=1) / extent
    map_fade = np.clip((1 - distance) * 4, 0, 1)
    haze = np.clip(2 - depth / camera_distance, 0.35, 1)
    brightness = (0.19 + 0.23 * height + 0.58 * intensity) * screen_fade * map_fade * haze
    order = np.argsort(-depth[faces].mean(axis=1))
    mesh = TriMesh(Triangulation(x, y, faces[order]), rasterized=True)
    mesh.set_cmap(LinearSegmentedColormap.from_list("relief", [BG, "#202a36", "#566570"]))
    mesh.set_clim(0, 1)
    mesh.set_array(brightness)

    # Sparse elevation contours carry terrain shape through the muted hillshade.
    contours = contour_generator(x=east, y=north, z=vertices[..., 2])
    levels = MaxNLocator(nbins=10).tick_values(lo, hi)[1:-1]
    segments = []
    for level in levels:
        for line in contours.lines(level):
            xyz = np.column_stack((line, np.full(len(line), level)))
            lines = np.stack((xyz[:-1], xyz[1:]), axis=1)
            near = (camera.coordinates(lines)[..., 2] > camera_distance / 4).all(axis=1)
            segments.extend(camera.project(lines[near]))
    segments = np.asarray(segments).reshape(-1, 2, 2)
    x, y = segments.mean(axis=1).T
    opacity = 0.22 * np.clip(np.minimum.reduce([x, WIDTH - x, y - 100, 893 - y]) / 125, 0, 1)
    strokes = LineCollection(segments, colors=[(*to_rgb(NEUTRAL), a) for a in opacity],
                             linewidths=pt(1.1), rasterized=True)
    return mesh, strokes


def path_prefix(track, times, t):
    stop = np.searchsorted(times, t, side="right")
    if stop == 0:
        return track[:0]
    if stop == len(times) or t == times[stop - 1]:
        return track[:stop]
    mix = (t - times[stop - 1]) / (times[stop] - times[stop - 1])
    point = track[stop - 1] + mix * (track[stop] - track[stop - 1])
    return np.vstack((track[:stop], point))


def draw_marker(ax, hero):
    ep, camera = hero.episode, hero.camera
    marker = camera.project(ep.marker)
    drop = camera.project(on_ground(hero.terrain, ep.marker[None, :2]))[0]
    ax.plot(*np.vstack((marker, drop)).T, color=TEXT, lw=pt(1.8), alpha=0.45, dashes=(3, 4), zorder=2)
    # These great circles use the episode radius in world coordinates.
    right, up, forward = camera.basis.T
    angles = np.linspace(0, math.tau, 145)
    for index, (a, b) in enumerate(((right, up), (right, forward), (up, forward))):
        xyz = ep.marker + ep.reach * (np.cos(angles[:, None]) * a + np.sin(angles[:, None]) * b)
        points = camera.project(xyz)
        if index == 0:
            ax.add_patch(Polygon(points, facecolor=TEXT, edgecolor="none", alpha=0.11, zorder=2))
        ax.plot(*points.T, color=TEXT, lw=pt(2.5 if index == 0 else 1.4), alpha=0.95 if index == 0 else 0.55,
                zorder=3)
    ax.plot(*marker, marker="+", color=TEXT, mew=pt(2), ms=pt(10), zorder=3)


def hero_background(hero):
    ep = hero.episode
    _, headline, _ = HERO[ep.outcome]
    fig, ax = slide(headline, "BLUE MOUNTAINS  /  SIMULATED FLIGHT")
    window = Rectangle((0, 100), WIDTH, 793, transform=ax.transData)
    for relief in terrain_faces(hero):
        ax.add_collection(relief).set_clip_path(window)
    if ep.nogo:
        ring = hero.camera.project(on_ground(hero.terrain, ring_xy(ep.marker, ep.nogo)))
        ax.plot(*ring.T, color=BG, lw=pt(5), alpha=0.65, zorder=2)
        ax.plot(*ring.T, color=BAD, lw=pt(2.8), alpha=0.9, dashes=(6, 5), zorder=3)
    draw_marker(ax, hero)
    legend(ax, nogo=bool(ep.nogo))
    for track, color in ((ep.wing, WING), (ep.quad, QUAD)):
        if np.isfinite(track[0]).all():
            start = hero.camera.project(track[0])
            ax.plot(*start, marker="o", ms=pt(12), mfc=BG, mec=color, mew=pt(3), zorder=5)
    return fig, ax


def add_trails(ax, *, animated=False):
    artists = []
    for color in (WING, QUAD):
        halo, = ax.plot([], [], lw=pt(11), color=BG, alpha=0.82, solid_capstyle="round", zorder=4, animated=animated)
        trail, = ax.plot([], [], lw=pt(5.5), color=color, solid_capstyle="round", zorder=5, animated=animated)
        tip, = ax.plot([], [], ls="", marker="o", ms=pt(12), mfc=color, mec=BG, mew=pt(2),
                       zorder=6, animated=animated)
        artists.append((halo, trail, tip))
    return artists


def update_trails(hero, trails, t):
    ep = hero.episode
    for track, (halo, trail, tip) in zip((ep.wing, ep.quad), trails, strict=True):
        projected = hero.camera.project(path_prefix(track, ep.times, t))
        halo.set_data(*projected.T)
        trail.set_data(*projected.T)
        tip.set_data(*projected[-1:, :].T)


def mark_event(ax, hero, *, animated=False):
    ep = hero.episode
    xyz = ep.wing[hero.index]
    if ep.outcome == "tagged":
        xyz = (xyz + ep.quad[hero.index]) / 2
    x, y = hero.camera.project(xyz)
    align_right = x + 420 > WIDTH - 96
    side = -1 if align_right else 1
    _, _, result = HERO[ep.outcome]
    caption = f"{result}  ·  {hero.t:.2f} s"
    p = np.array([[x + side * 20, y + 14], [x + side * 63, y + 57], [x + side * 109, y + 57]])
    leader, = ax.plot(*p.T, color=GOOD, lw=pt(2), zorder=8, animated=animated)
    rings = [
        ax.add_patch(Circle((x, y), radius, fill=False, edgecolor=color, lw=pt(weight),
                            alpha=alpha, zorder=8, animated=animated))
        for radius, color, weight, alpha in ((25, BG, 6, 0.8), (25, GOOD, 3, 1), (34, GOOD, 1.5, 0.5))
    ]
    txt = label(ax, p[-1, 0] + side * 15, p[-1, 1], caption, 34, GOOD, weight="bold",
                ha="right" if align_right else "left", zorder=8, animated=animated,
                bbox={"facecolor": BG, "edgecolor": "none", "alpha": 0.88, "pad": 5})
    return [leader, *rings, txt]


def save_still(fig, folder, stem):
    for suffix in ("png", "svg"):
        fig.savefig(folder / f"{stem}.{suffix}", dpi=DPI, facecolor=BG)
    plt.close(fig)


def render_hero(hero, folder):
    fig, ax = hero_background(hero)
    update_trails(hero, add_trails(ax), hero.t)
    mark_event(ax, hero)
    save_still(fig, folder, HERO[hero.episode.outcome][0])


def render_animation(hero, folder, fps):
    fig, ax = hero_background(hero)
    trails = add_trails(ax, animated=True)
    event = mark_event(ax, hero, animated=True)
    moving = sorted((artist for trio in trails for artist in trio), key=lambda artist: artist.get_zorder())
    fig.canvas.draw()
    background = fig.canvas.copy_from_bbox(fig.bbox)
    start = hero.episode.times[0]
    end_frame = math.ceil((hero.t - start) * fps)
    path = folder / "capture.mp4"
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
        "-pixel_format", "rgba", "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(fps),
        "-i", "-", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        try:
            for frame in range(end_frame + 1):
                fig.canvas.restore_region(background)
                update_trails(hero, trails, min(hero.t, start + frame / fps))
                for artist in moving:
                    ax.draw_artist(artist)
                if frame == end_frame:
                    for artist in event:
                        ax.draw_artist(artist)
                encoder.stdin.write(fig.canvas.buffer_rgba())
            # Hold the final annotation long enough to read on a slide.
            for _ in range(fps):
                encoder.stdin.write(fig.canvas.buffer_rgba())
        finally:
            encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("ffmpeg failed to encode the capture animation")
    plt.close(fig)


def render_grid(before, after, folder):
    _, terrain = terrain_for(before)
    fig, canvas = slide("After RL, the fixed-wing misses the marker", "BLUE MOUNTAINS  /  SAME SIMULATED START")
    panel_x, panel_y = (266, 658, 1050, 1442), (537, 159)
    panel_width, panel_height = 382, 324
    joined = np.vstack((before.wing, before.quad, after.wing, after.quad))
    xy = joined[np.isfinite(joined).all(axis=1), :2]
    xy = np.vstack((xy, ring_xy(before.marker, max(before.nogo, before.reach))))
    center = (xy.min(axis=0) + xy.max(axis=0)) / 2
    ratio = panel_width / panel_height
    height = max(np.ptp(xy[:, 0]) / ratio, np.ptp(xy[:, 1])) * 1.13
    half = np.array([height * ratio, height]) / 2
    (left, bottom), (right, top) = center - half, center + half
    extent = (left, right, bottom, top)
    map_xy = np.stack(np.meshgrid(np.linspace(left, right, 90), np.linspace(bottom, top, 90)), axis=-1)
    relief = ground(terrain, map_xy)
    shade = (relief - relief.min()) / max(float(np.ptp(relief)), np.finfo(float).eps)
    colors = np.array(to_rgb(PANEL)) + shade[..., None] * (np.array(to_rgb("#282f39")) - np.array(to_rgb(PANEL)))
    t0 = before.times[0]
    checkpoints = (*np.linspace(t0, before.end, 4)[1:], max(before.end, after.end))
    captions = ("Early flight", "Approach", "Before RL ends", "Final state")
    for x, t, caption in zip(panel_x, checkpoints, captions, strict=True):
        label(canvas, x + panel_width / 2, 887, f"{caption}  ·  {t:.1f} s", 29, ha="center", weight="bold")

    for row, (ep, phase) in enumerate(((before, "Before RL"), (after, "After RL"))):
        y = panel_y[row]
        label(canvas, 92, y + 181, phase, 30, weight="bold")
        label(canvas, 92, y + 140, RESULTS.get(ep.outcome, ep.outcome), 29,
              GOOD if ep.outcome == "reached" else NEUTRAL)
        for x, t in zip(panel_x, checkpoints, strict=True):
            ax = fig.add_axes([x / WIDTH, y / HEIGHT, panel_width / WIDTH, panel_height / HEIGHT])
            ax.imshow(colors, origin="lower", extent=extent, interpolation="bilinear", zorder=0)
            ax.set(xlim=(left, right), ylim=(bottom, top), xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set(color=EDGE, linewidth=pt(1.5))
            if ep.nogo:
                ax.plot(*ring_xy(ep.marker, ep.nogo).T, color=BAD, lw=pt(2.5), dashes=(4, 4), alpha=0.85)
            ax.plot(*ring_xy(ep.marker, ep.reach).T, color=TEXT, lw=pt(2.5))
            for track, color in ((ep.wing, WING), (ep.quad, QUAD)):
                route = path_prefix(track, ep.times, min(t, ep.end))[:, :2]
                ax.plot(*route.T, color=BG, lw=pt(7), solid_capstyle="round")
                ax.plot(*route.T, color=color, lw=pt(4), solid_capstyle="round")
                ax.plot(*route[0], marker="o", ms=pt(8), mfc=PANEL, mec=color, mew=pt(2))
                ax.plot(*route[-1], marker="o", ms=pt(10), mfc=color, mec=BG, mew=pt(1.5))

    legend(canvas, nogo=bool(before.nogo))
    label(canvas, 1824, 63, "Top-down view", 30, NEUTRAL, ha="right")
    save_still(fig, folder, "before-after")


def episode_links(ep):
    return " · ".join(
        f"[{name}]({relative(ep.path / (name + '.parquet'))})" for name in ("header", "streams", "events")
    )


def write_readme(folder, capture, reach, before, after, used_archive):
    cap, goal = capture.episode, reach.episode
    terrain_path, _ = terrain_for(before)
    before_key = before.path.name.removesuffix("-BEFORE_RL")
    archive_note = (
        " The requested folders had no Blue Mountains tag with sampled contact at generation time. "
        "The capture and video use the [check-v4 archive]("
        + relative(CAPTURE_ARCHIVE.parent / "blue_mountains.log") + ")."
        if used_archive else ""
    )
    content = f"""# Flight-path figures

Each figure shows recorded simulator truth in game-frame ENU metres. The views use the
same dark presentation palette and the PNG and MP4 canvases are {WIDTH} × {HEIGHT}.

| Figure | Takeaway | Episode inputs |
| --- | --- | --- |
| Capture · [PNG](capture.png) · [SVG](capture.svg) | The quad tags the fixed-wing at {capture.t:.2f} s, outside the marker's no-go ring. | `{short_path(cap.path)}` · {episode_links(cap)} |
| Reach · [PNG](reach.png) · [SVG](reach.svg) | The fixed-wing enters the marker sphere at {reach.t:.2f} s. | `{short_path(goal.path)}` · {episode_links(goal)} |
| Before vs after RL · [PNG](before-after.png) · [SVG](before-after.svg) | From the same start, the fixed-wing reaches the marker before the original RL run and misses it afterward. | `{before_key}` · Before {episode_links(before)} · After {episode_links(after)} |
| Capture replay · [MP4](capture.mp4) | Growing trails show how the aircraft converge on the recorded tag point. | Same capture as the still · {episode_links(cap)} |

The tag and reach highlights use the sampled truth positions at the event times.
The capture highlight lies midway between the aircraft centres. The smallest sampled
3D surface gap through that event was {capture.measure:+.2f} m using the sphere radii
from the replay header or the [replay viewer's legacy radius reconstruction]({relative(ROOT / 'sim/tools/replay_viewer.py')}).
The marker radius and quad no-go radius come from the episode headers. The no-go
ring follows the terrain directly below the altitude-independent boundary. Terrain
comes from the simulator's heightmap loader and is checked against the recorded
hash and datum. [Capture DEM]({relative(capture.terrain_path)}) ·
[Reach DEM]({relative(reach.terrain_path)}) · [Comparison DEM]({relative(terrain_path)}) ·
[Copernicus DEM credit]({relative(ROOT / 'sim/terrain/blue_mountains.json')}).

The comparison uses a shared map extent and elapsed time in every column.
The first two views show thirds of the before-RL reach time. The last two show the
before-RL reach and the later terminal time. Completed tracks hold at their
recorded endpoints. The top-down view shows the horizontal footprint of the
3D marker sphere. See the [paired-flight analysis]({relative(ROOT / 'train/league/paths_before_after.md')}).

## Regenerate

From the repository root with Matplotlib, PyArrow and ffmpeg available:

```sh
uv run --no-sync python -m sim.tools.path_hero
uv run --no-sync python -m sim.tools.path_hero --episodes runs/paths-live /path/to/recorded-episode
```

`--episodes` adds individual recordings or parent folders to the defaults
(`runs/prepost-paths`, `sim/replays/codesign_ab/episodes`, `runs/live-*` and `runs/paths-live`).
Capture candidates need a recorded tag and a truth sample that satisfies the 3D
contact rule. The renderer ranks them by smallest sampled surface gap, then by
projected track separation. Reach candidates favour projected track separation.
The comparison picks the matching before/after start with the greatest horizontal
separation at the before-RL finish and uses full recorded paths in the final column.
The camera and map styling use display settings only.{archive_note}
"""
    (folder / "README.md").write_text(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", nargs="+", type=Path, default=[], help="Additional episode folders or parents")
    parser.add_argument("--fps", type=int, default=30, help="Output video frame rate")
    args = parser.parse_args()
    if args.fps < 1:
        parser.error("--fps must be positive")
    if shutil.which("ffmpeg") is None:
        parser.error("ffmpeg is required to render capture.mp4")
    for path in args.episodes:
        if not discover([path]):
            parser.error(f"{path} has no complete episode recordings")
    roots = [PREPOST, CODESIGN, *sorted((ROOT / "runs").glob("live-*")), ROOT / "runs/paths-live", *args.episodes]
    tags, reaches, pairs = load_candidates(discover(roots))
    used_archive = not tags
    if used_archive:
        tags, _, _ = load_candidates(discover([CAPTURE_ARCHIVE]), archive=True)
    if not tags or not reaches:
        parser.error("a confirmed 3D tag and a reach on the Blue Mountains map are required")
    capture = min(tags, key=lambda hero: (hero.measure, -hero.clarity, str(hero.episode.path)))
    reach = min(reaches, key=lambda hero: (-hero.clarity, str(hero.episode.path)))
    before, after = choose_pair(pairs)
    for name, ep in (("Capture", capture.episode), ("Reach", reach.episode), ("Before RL", before), ("After RL", after)):
        print(f"{name} — {short_path(ep.path)}", flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".path-hero-", dir=OUTPUT) as temporary:
        folder = Path(temporary)
        render_hero(capture, folder)
        render_hero(reach, folder)
        render_grid(before, after, folder)
        render_animation(capture, folder, args.fps)
        write_readme(folder, capture, reach, before, after, used_archive)
        for artifact in folder.iterdir():
            artifact.replace(OUTPUT / artifact.name)
    print(f"Wrote slide figures and capture video to {short_path(OUTPUT)}", flush=True)


if __name__ == "__main__":
    main()
