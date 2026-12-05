# Varied-height marker reach

The unopposed evaluation used `train.sanity.evaluate` on a Mac CPU with seed 2, the gated truth banks, and a
parked quad. The fixed-wing used the bandwidth-tuned LQR. The marker was uniform from **82.5 to 93.5 game m**
above the datum on both maps. Across the 192 episode IDs, the sampled heights were 82.501–93.496 m.

| Map | Episodes | Distinct designs | Reached | Reach time, median (min–max) | Deadline |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blue Mountains | 192 | 192 | 190 (98.96%) | 10.37 s (5.90–23.78 s) | 29.43 s |
| Flat | 192 | 173 | 191 (99.48%) | 11.00 s (6.34–16.85 s) | 30.19 s |

Flat cycled through its 173 gated designs to fill 192 lanes. Every miss ended at the fixed-wing sideslip
limit of 20°. The 100 Hz judge measured sphere entry. Closest distances below use the 10 Hz truth streams
and their terminal samples. The evaluator's JSON `closest_m` field reports XY distance.
[Evaluation JSON](../../runs/sanity/marker-sphere/episodes.jsonl)

| Map and lane | Closest 3D distance | Cause |
| --- | ---: | --- |
| Blue Mountains 13 | 14.14 m | Started 21.94 m above the marker. At the first pass, the fixed-wing was 1.07 m away in XY and 14.20 m high. The descent Goal was at the deck estimate of 1.43 m/s, and truth lost altitude at about 0.95 m/s on average to that pass. The return turn hit 20.06° sideslip at 9.03 s. |
| Blue Mountains 14 | 12.31 m | Started 18.73 m high. At the first pass, it was 0.74 m away in XY and 12.32 m high. The descent Goal was at 1.40 m/s and truth averaged about 0.88 m/s downward to the pass. The return turn hit −20.13° sideslip at 8.58 s. |
| Flat 2 | 129.58 m | Sideslip reached 20.37° at 2.88 s during the initial trim transition. This lane also exited on sideslip in the prior horizontal-reach run at 2.73 s. |

The two Blue Mountains runs needed more altitude change than their descent envelopes delivered on the direct
approach. Both went past the marker before trying to turn back. [Lane 13 replay](../../runs/sanity/marker-sphere/blue-mountains-lane-13.html)
· [Prior horizontal-reach results](../../runs/sanity/teacher-final2/episodes.jsonl)

## Bounds

The lower bound is the greatest of the quad Goal floor, the 90 m nominal launch AGL less the 7.5 m
reach radius, and the terrain clearance calculation. That calculation uses the highest grid vertex
around the sphere and the bank's contact footprint, plus the reach radius, largest contact radius, and
37.29 m of vertical pull-up radius at the 32 m/s model limit and 3.8 g structural limit. The launch term
sets the lower bound on both maps. The upper bound uses the 100 m quad fence top less 6.5 m of estimate
margin (0.13 room m, the cfsim mean in plan-quad §2). The quad no-go judge uses a 40 m XY radius.
[Simulator spec](../../docs/plan-sim.md#84-start-geometry-and-episode-length)

**OPEN.** The lower bound depends on the pre-existing S4 nominal launch AGL, currently 90 m. The range
and heading spread also use existing S4 estimates. The fixed-wing teacher uses its pre-existing open
turn-load fraction and terrain fan. The 6.5 m quad reserve is a mean-error estimate. A guaranteed
estimate-error bound under Flow drift is open.

## Reproduce

The measurement ran the normal evaluator with an in-process `GameEnv` reset change. The standard
entry point needs the same hookup in `sim/env.py`, which is outside Job Y's listed files.

1. Resolve `marker_height_band(cfg, self.terrain, self.pool)` during construction.
2. In `_reset_lanes`, call `sample_marker(self.seed, state.env, state.episode, pos, height_band)` after
   `sample_start` and store the result in `state.marker` under the reset mask before the initial log sample.
3. Default fresh configuration to `reach_in_3d=True` and interpret replay manifests that lack this field
   as horizontal reach. The new flag is carried in the side views and in the replay config.

Once the reset is wired, run from the repository root after assembling the surrogate checkpoint.

```bash
uv sync --extra aero --extra data --extra dev
uv run --no-sync python -m train.sanity.evaluate --device cpu --seed 2 \
  --episodes 192 --record 192 --out runs/sanity/marker-sphere-repro
```

The recorded miss renders with this command.

```bash
uv run --no-sync python -m sim.tools.replay_viewer \
  runs/sanity/marker-sphere/recorded/blue_mountains/episodes/13-0 \
  --out runs/sanity/marker-sphere/blue-mountains-lane-13.html \
  --video runs/sanity/marker-sphere/blue-mountains-lane-13.mp4
```
