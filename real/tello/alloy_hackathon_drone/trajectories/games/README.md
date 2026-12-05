# Stage games

Open the [offline simulation replay](../../../../../sim/replays/stage_games.html) for the full games. The two stage streams share an episode clock and end together at `stage_end_s`. A simulated hit means the two collision spheres touched in the original game. A stage guard cut means the shared S21 guard predicted centre-to-centre separation below 0.5 m within its 0.438641 s stop horizon. S21 scores that prediction as the stage hit and ends playback there.

## Shipped set

All 960 new recordings replayed bit-for-bit. Fifteen passed the stage checks and eight are included here. The rejection reasons overlap. The quad target exceeded 1.0 m in 916 games, quad truth exceeded 1.0 m in 913, Method A could not segment 743, the Tello path left the room footprint in 93, and quad truth left its footprint in 14. Separately, all 64 older job AC recordings diverged in fixed-wing truth after the Goal limiter changed how climbs and turns share normal load.

Four shipped games end early at the stage guard and score as stage hits. Two of those are listed as near misses because the original simulation avoided sphere contact. All six original sim tags in the new set failed stage or player validation. The four reaches with a turn are ranked by heading change. The native recording contains no dodge event.

| Game | Selection | Sim outcome | Stage end (s) | Closest on stage (m) |
|---|---|---|---:|---:|
| [flat-5-158-0](flat-5-158-0/game.json) | stage guard cut | reached at 6.78 s | 1.65 | 0.744 |
| [flat-3-94-0](flat-3-94-0/game.json) | stage guard cut | reached at 6.11 s | 1.41 | 0.697 |
| [flat-4-2-0](flat-4-2-0/game.json) | reach with a turn | reached at 1.54 s | 1.54 | 1.318 |
| [flat-4-222-0](flat-4-222-0/game.json) | reach with a turn | reached at 1.50 s | 1.50 | 1.313 |
| [flat-5-23-0](flat-5-23-0/game.json) | closest non-contact pass | reached at 5.11 s | 1.43 | 0.723 |
| [flat-5-196-0](flat-5-196-0/game.json) | closest non-contact pass | timeout at 11.27 s | 1.41 | 0.734 |
| [flat-4-20-0](flat-4-20-0/game.json) | reach with a turn | reached at 1.37 s | 1.37 | 1.413 |
| [flat-5-159-0](flat-5-159-0/game.json) | reach with a turn | reached at 1.38 s | 1.38 | 1.300 |

## Files in each game

| File | Contents |
|---|---|
| `game.json` | Simulation provenance, seed and lane/counter, design hash, outcome and time, marker and reach sphere, collision radii, scales, frames, and stage validation measurements. The event times are in episode seconds. The 3D closest approach covers the complete original game and includes the gap to the sum of the simulation collision radii. A negative gap indicates that the spheres overlap. |
| `fixedwing.csv` | 100 Hz truth from reset through the simulation outcome. After `t` in seconds, each `game_` and `room_` block contains XYZ, velocity XYZ, the body-to-ENU quaternion in WXYZ order, airspeed, alpha, beta, load factor, and the six actual surface deflections in deck order followed by throttle. Positions and velocities use the block's metres and metres per second. Airspeed uses metres per second in that block, angles and deflections are radians, and load factor and throttle are dimensionless. |
| `quad.csv` | 100 Hz rows through `stage_end_s`, inclusive. The leading columns match Ethan's [`flight.csv`](../../../../logs/README.md) schema, followed by `truth_x/y/z`, `truth_vx/vy/vz`, and `truth_roll_deg/pitch_deg/yaw_deg`. All rows represent the simulated policy phase. Tick zero is the reset and hover snapshot. For subsequent ticks, the target, telemetry and raw MLP action pertain to the preceding interval, and truth is sampled at its end. |
| `tello.json` | The Tello player trajectory, starting at reset and including the exact stage endpoint. It stores game-frame position and velocity so the player applies the shared scale once. |

Game and room axes are aligned, with a shared origin at floor centre. Length scales by 50 game metres per room metre, and time runs at 1×. Quad CSV positions use takeoff-relative XY with Z above the room floor, matching the runner. Add `quad_takeoff_xy_room_m` from `game.json` to reconstruct room XY. The fitted model reports estimate Z relative to its airborne reset, so the exporter adds `quad_sim_reset_room_z_m` to that telemetry field to restore the floor datum. Velocity uses room-aligned m/s. The estimate attitude uses the legacy nose-up-positive pitch sign. Truth pitch is nose-down positive. Gyros are body rates in deg/s and battery is volts. The four `cmd_*` columns preserve the simulated raw action, with thrust in u16 command units before packet packing.

## Use with the existing players

**Tello.** From the repository root, run the existing method A dry-run with the measured room setup.

```sh
cd real/tello/alloy_hackathon_drone
game=flat-5-158-0
../../../.venv/bin/python player.py --trajectory "trajectories/games/$game/tello.json" --method A --dry-run
```

The shipped file checks cover the footprint, 1.3 m floor, SDK speed and segment geometry, and simulator ceiling. Method A compiles the geometry at yaw zero. Its SDK displacement limits are invariant under the supported signed axis permutations, so the exporter can check geometry in the room axes while the measured map is OPEN. The actual ceiling and clearance are OPEN. See [Tello room setup](../../README.md) for the measurements needed before a flight.

**Crazyflie.** [`FlightRunner`](../../../../../external/cfsim/deploy/runner.py) already accepts a target callable `f(t_policy, logs) -> (1, 6)` for the velocity-aware MLP #2. The existing [`--targets` JSON loader](../../../../../external/cfsim/deploy/targets.py) accepts XYZ schedules from JSON. The stage integration needs a CSV-backed callable that reads the six `target_*` fields, holds the recorded target for each 10 ms interval, and exposes `points(n)` for runner preflight. Start with the target from the row at 0.01 s for the first interval, since the row at 0 s is the reset snapshot. Use the recorded XY takeoff mark and room-aligned heading, and check the runner fence in that takeoff frame. Synchronize the two policy streams at stage time zero and end the runner's policy phase at `stage_end_s`. The runner computes its own action from live telemetry. The simulated commands are available for analysis.

The stage bridge still applies the independent S21 proximity interlock during the live run. The measured takeoff marks, heading alignment, coordinated start and end, and stop margin for the measured tracking error remain to be verified on stage.

## Regenerate

From the worktree root, with the dependencies and the [assembled aero checkpoint](../../../../../aerodeck/checkpoints/README.md):

```sh
.venv/bin/python -m sim.tools.export_stage_games \
  --recorded runs/stage-games-seed-{0,1,2,3,4,5} \
  --out runs/stage-games-reexport --replay runs/stage-games-reexport.html
```

To recreate the input runs, use `sim.tools.export_tello_path` with the seed and original lane count for each run, as in this shell example.

```sh
for pair in 0:64 1:96 2:96 3:192 4:256 5:256; do
  seed=${pair%:*}
  n=${pair#*:}
  .venv/bin/python -m sim.tools.export_tello_path --n "$n" --seed "$seed" \
    --run-dir "runs/stage-games-seed-$seed" --out "runs/stage-games-seed-$seed-paths" --starter-set
done
```

To record and re-flight a fresh run in one invocation, use `--n`, `--seed` and `--run-dir` with `export_stage_games`. The default is teacher versus teacher. Add `--checkpoint path/to/fixedwing.pt` or `--checkpoint path/to/quad.pt` to use a compatible league brain for that side. The recorder writes native GameEnv Parquet. Replay uses the recorded raw Goals, seed, lane and episode counter, design, and timeout. Keep the original recording device and batch width for bitwise replay. If the input run has missing lane directories, supply the original width with `--batch-size`.

The exporter compares the fixed-wing truth, quad truth and estimate, and marker against every recorded sample before accepting any re-flight. It checks the scoring events and terminal record too. It then applies the stage height and room bounds to quad truth and targets, the Goal speed bound to the target velocities, the Tello loader's method A checks, and the 0.5 m separation check over the stage tracks including between adjacent samples. The stage paths use the original positions and velocities.
