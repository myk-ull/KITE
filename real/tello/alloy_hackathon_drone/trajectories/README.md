# Tello paths from the simulator

Six complete fixed-wing flights from the flat stage scenario, generated at seed 0 with the fixed-wing and quad
teachers, the sea-level truth-confirmed deck bank, and the fitted quad. The offline replay contains exactly these
episodes. [Stage replay](../../../../sim/replays/tello_paths.html)

| File | Profile | Duration (s) | Height (room m) | Speed (room m/s) | Horizontal turn | Sim outcome | Example axes, method A |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| [flat-0-34-0.json](flat-0-34-0.json) | Steady reach | 2.22 | 1.649–1.650 | 0.346–0.347 | 1.8° | Reached | One `go` |
| [flat-0-59-0.json](flat-0-59-0.json) | Steady reach | 1.22 | 1.641–1.650 | 0.560–0.561 | 0.2° | Reached | One `go` |
| [flat-0-13-0.json](flat-0-13-0.json) | Close pass at 0.187 m | 4.94 | 1.604–1.650 | 0.276–0.304 | 5.6° | Reached | Segment rejected |
| [flat-0-23-0.json](flat-0-23-0.json) | Close pass at 0.206 m, climbing turn | 11.27 | 1.647–1.842 | 0.203–0.345 | 17.0° | Timeout | Segment rejected |
| [flat-0-41-0.json](flat-0-41-0.json) | Longer turn | 11.27 | 1.621–1.650 | 0.215–0.255 | 10.2° | Timeout | Segment rejected |
| [flat-0-63-0.json](flat-0-63-0.json) | Rising turn into the marker | 3.26 | 1.650–1.804 | 0.285–0.339 | 7.8° | Reached | Segment rejected |

The heights and speeds describe the exported fixed-wing samples. Horizontal turn is the sum of absolute changes
in the velocity bearing between those samples. Close-pass distances are the minimum simulated centre-to-centre
separation across the 100 Hz truth log, shown in room units. The log records motion and outcomes. Evasion intent
was unrecorded. The JSON header’s `quad_outcome` is the simulator’s estimate-based outcome.

## Stage geometry

Flat indoor terrain uses an ISA sea-level datum of 1.225 kg/m³. The room fence is ±85 game m (±1.7 room m) and
the simulated top is 100 game m (2.0 room m). The fixed-wing launches at 82.5 game m (1.65 room m), midway
between the P2 Tello floor and simulator top. The quad launches within its P2 height band of 15–50 game m.
The resulting minimum vertical launch separation of 32.5 game m exceeds the combined collision radii even at
the 6 m design span limit (6.475 game m for both radii). [Scenario](../../../../sim/scenarios/stage.json) ·
[Simulator spec](../../../../docs/plan-sim.md) · [Design span source](../../../../docs/plan-aerodeck.md)

The fixed-wing starts in the annulus from the 40 m no-go radius, used here as a launch landmark, to 85 m minus
the coordinated limit-load turn radius at its sampled trim speed. The run sampled launch ranges of 40.45–81.45
game m and turn radii of 2.45–23.68 game m. The marker centre is 72.5–92.5 game m high, with a 7.5 m reach
sphere inside the 65–100 m playback band. The 10° launch heading spread and 0.5 load reserve are inherited
OPEN calibration values. [Start geometry](../../../../sim/start.py) · [Configuration](../../../../sim/config.py)

## Batch results

**56 of 64** paths passed with the current `room.json`. The simulator recorded 52 reaches, 10 timeouts, and
two fixed-wing model exits. Eight timeouts missed the 7.5 m marker sphere by 0.11–2.02 game m and then crossed
the horizontal fence during recovery. Those eight accounted for 2,780 out-of-fence physics samples and 284
out-of-fence exported-rate samples. All 64 stayed at or above the player floor and below the sim top and had
method A speeds within the current file check. The starter selection uses only reaches and timeouts that
cleared the collision spheres.

Ceiling, clearance, and axis mapping in `room.json` are OPEN. The measured ceiling and SDK segment checks
therefore did not run during the 56 passes. The README’s example axis map was used separately to assess the SDK
segment builder. It compiled 10 of the 56, all reaches with at most 3.9° of total horizontal turn. Method A’s
planner splits a proposed `go` on a change in rounded speed or a bend outside its chord tolerance. This can leave
less than the SDK’s minimum move even when a path fits the room and every sample speed is legal. The player checks
are identical for sim files and other input files. [Player check instructions](../README.md#paths-from-the-sim)

## Regenerate

From the repo root, using the local environment, record a new batch and write the starter set and replay.
Use a fresh run directory for each recording and a fresh output folder for other seeds or room setups.

```bash
mkdir -p runs/tello-stage-assets
cat aerodeck/checkpoints/deploy-all.pt.part-* > runs/tello-stage-assets/deploy-all.pt
.venv/bin/python -m sim.tools.export_tello_path --n 64 --seed 0 \
  --run-dir runs/tello-stage-0 --aero-checkpoint runs/tello-stage-assets/deploy-all.pt \
  --starter-set --replay sim/replays/tello_paths.html
```

Use `--recorded runs/tello-stage-0` instead of `--n 64` to export from existing Parquet logs. Omit `--starter-set`
to export all paths accepted by the checks. For a new recording, `--checkpoint` takes a single `policy.api` brain
checkpoint and replaces the teacher for the side stored in that checkpoint. `--room` selects a measured setup.
