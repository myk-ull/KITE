# Simulator replay

Open [`demo.html`](demo.html) in a browser with WebGL 2. It contains all five episodes, both terrain surfaces,
and the three.js renderer. Drag to orbit, scroll to zoom, or right-drag to pan. Use **Frame flight** to return
to the trajectories and **Terrain overview** to see the whole heightmap. Scrub the timeline or play at 1× or 4×.
[`demo.mp4`](demo.mp4) shows the first Blue Mountains episode at 1×.

The paths and outcomes come from `GameEnv`'s 10 Hz Parquet streams and episode headers. The aircraft glyph uses
the recorded body-to-ENU quaternion. The quad box shows its configured Goal volume, and the tag cylinder shows
the horizontal tag radius across the visible altitude range. The heightmap keeps source resolution near the
flights and is coarser farther away. Altitudes in the viewer are metres above the simulation datum.

## Regenerate

From the repository root, install the project and assemble the surrogate checkpoint if needed. MP4 export also
requires `ffmpeg` on `PATH`.

```sh
uv sync --extra aero --extra data --extra dev
cat aerodeck/checkpoints/deploy-all.pt.part-* > aerodeck/checkpoints/deploy-all.pt

uv run python -m sim.tools.demo_episodes --device cpu --terrain blue_mountains --n 4 \
  --fallback-bank --out runs/demo/
uv run python -m sim.tools.demo_episodes --device cpu --terrain flat --n 1 \
  --fallback-bank --out runs/demo/flat
uv run python -m sim.tools.replay_viewer runs/demo/ --out sim/replays/demo.html --video sim/replays/demo.mp4
```

The samples use the portable surrogate proposal. Omit `--fallback-bank` to use each terrain's truth bank when
available. The fixed-wing approaches the marker with a terrain-aware altitude Goal. The quad follows an
independent waypoint through the simulator's `goal_guard`. The simulator records the resulting outcomes.

The viewer also accepts a single episode directory. Omit `--video` for HTML-only output, or pass
`--video-episode 2` to render the second episode in the picker. When recording a different set of episodes,
use a new run directory so the viewer does not also pick up older logs.

Terrain credit and provenance are in the [terrain README](../terrain/README.md). The HTML bundles the repository's
vendored three.js r170 and OrbitControls under the MIT license.
