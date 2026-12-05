# Flight-path figures

Each figure shows recorded simulator truth in game-frame ENU metres. The views use the
same dark presentation palette and the PNG and MP4 canvases are 1920 × 1080.

| Figure | Takeaway | Episode inputs |
| --- | --- | --- |
| Capture · [PNG](capture.png) · [SVG](capture.svg) | The quad tags the fixed-wing at 5.07 s, outside the marker's no-go ring. | `runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/13-0` · [header](../../../../runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/13-0/header.parquet) · [streams](../../../../runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/13-0/streams.parquet) · [events](../../../../runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/13-0/events.parquet) |
| Reach · [PNG](reach.png) · [SVG](reach.svg) | The fixed-wing enters the marker sphere at 6.79 s. | `runs/prepost-paths/blue-start2-BEFORE_RL` · [header](../../../../runs/prepost-paths/blue-start2-BEFORE_RL/header.parquet) · [streams](../../../../runs/prepost-paths/blue-start2-BEFORE_RL/streams.parquet) · [events](../../../../runs/prepost-paths/blue-start2-BEFORE_RL/events.parquet) |
| Before vs after RL · [PNG](before-after.png) · [SVG](before-after.svg) | From the same start, the fixed-wing reaches the marker before the original RL run and misses it afterward. | `blue-start4` · Before [header](../../../../runs/prepost-paths/blue-start4-BEFORE_RL/header.parquet) · [streams](../../../../runs/prepost-paths/blue-start4-BEFORE_RL/streams.parquet) · [events](../../../../runs/prepost-paths/blue-start4-BEFORE_RL/events.parquet) · After [header](../../../../runs/prepost-paths/blue-start4-AFTER_RL/header.parquet) · [streams](../../../../runs/prepost-paths/blue-start4-AFTER_RL/streams.parquet) · [events](../../../../runs/prepost-paths/blue-start4-AFTER_RL/events.parquet) |
| Capture replay · [MP4](capture.mp4) | Growing trails show how the aircraft converge on the recorded tag point. | Same capture as the still · [header](../../../../runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/13-0/header.parquet) · [streams](../../../../runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/13-0/streams.parquet) · [events](../../../../runs/check-v4/blue_mountains/recorded/blue_mountains/episodes/13-0/events.parquet) |

The tag and reach highlights use the sampled truth positions at the event times.
The capture highlight lies midway between the aircraft centres. The smallest sampled
3D surface gap through that event was -0.40 m using the sphere radii
from the replay header or the [replay viewer's legacy radius reconstruction](../../../../sim/tools/replay_viewer.py).
The marker radius and quad no-go radius come from the episode headers. The no-go
ring follows the terrain directly below the altitude-independent boundary. Terrain
comes from the simulator's heightmap loader and is checked against the recorded
hash and datum. [Capture DEM](../../../../sim/terrain/blue_mountains.pt) ·
[Reach DEM](../../../../sim/terrain/blue_mountains.pt) · [Comparison DEM](../../../../sim/terrain/blue_mountains.pt) ·
[Copernicus DEM credit](../../../../sim/terrain/blue_mountains.json).

The comparison uses a shared map extent and elapsed time in every column.
The first two views show thirds of the before-RL reach time. The last two show the
before-RL reach and the later terminal time. Completed tracks hold at their
recorded endpoints. The top-down view shows the horizontal footprint of the
3D marker sphere. See the [paired-flight analysis](../../../../train/league/paths_before_after.md).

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
The camera and map styling use display settings only. The requested folders had no Blue Mountains tag with sampled contact at generation time. The capture and video use the [check-v4 archive](../../../../runs/check-v4/blue_mountains/blue_mountains.log).
