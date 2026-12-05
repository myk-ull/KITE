# MLP #2 "track": follow a moving marker

*impl-track-ml, 2026-12-04. Spec, user decisions, the pre-registered protocol and the amendments: `plan-track.md`
(sections "Decisions", "Build contract", "Pre-registration", "Amendments"). This file: what was built, how to run it,
and the results against T1-T5.*

## In plain words
* **MLP #1 can't keep up with a moving marker.** On the moving-marker test it stays on average **10.6 cm** from the
  marker (by its own position estimate), and **14 cm** on circles and figure-8s, because it only steers toward where
  the marker *is* and lags behind by speed / 2.
* **MLP #2 can.** It was taught by a teacher that also moves *with* the marker (velocity feed-forward), and it sees
  the marker's velocity as 3 extra inputs. It stays **3.2 cm** from the marker on average, the same as its teacher
  (3.2 cm), on every path type (straight runs 3.6, circles/8s 3.5, wander 2.9, replayed MLP #1 flights 2.9 cm).
* **It still flies to a marker that stands still exactly as well as MLP #1** (MLP #1's own test: 98.5 % on its own
  estimate, 25.9 % on true position; both identical to MLP #1).
* **It also works in the two other simulators** (Crazyflow, gym-pybullet-drones): 1.4-1.8 cm, the same as the
  teacher there (MLP #1: 9-10 cm).
* **All five pre-registered criteria T1-T5 PASS.**
* **Warm start vs from scratch:** with the planned amount of teacher data (8192 episodes) both end up exactly at the
  teacher's level already after plain behaviour cloning, so on the main runs the warm start made no visible difference
  in flight (it does halve the offline copying error). With very little teacher data it clearly helps (diagnostic, not
  pre-registered): trained on only 8 teacher episodes, the warm-started net tracks like the teacher and keeps MLP #1's
  fixed-marker skill (98 %), the from-scratch net is 13 % worse at tracking and drops to 63 %. This is not an
  equal-data comparison: the warm-started net also inherits everything MLP #1 learned from its own teacher data.
* **Watch out — faster than 0.5 m/s:** MLP #2 never saw a marker faster than 0.5 m/s. In a stretch test with MLP #1
  flights replayed at full speed (up to ~2 m/s), the first version **crashed into the floor in 18 % of the episodes**
  (the teacher 0.7 %). The runtime now caps the marker velocity it feeds to MLP #2 at 0.5 m/s (amendment A2); with
  the cap: 0.2 % crashes, 12.3 cm error (teacher 12.0 cm). The UI also caps the marker at 0.5 m/s. Following the
  *second Crazyflie* at its full speed is therefore not covered by MLP #2; it is a job for MLP #3 or a speed-limited
  leader.
* As with MLP #1, everything above is measured on the drone's **own estimate**. The true position is ~13 cm off
  on average for every controller (teacher, MLP #1, MLP #2): Flow-deck drift, unchanged by any controller.

![learning curves](plots/track_learning_curves.png)
![per path type](plots/track_per_type.png)
![example](plots/track_example.png)

*Example (TrackTask seed 930001, illustration only): the same circle/figure-8 episode flown by MLP #1 and MLP #2. In
the top view the paths look alike; over time MLP #1 is 20-28 cm behind the marker, MLP #2 2-5 cm.*

## Results (test seeds 910001-910004, 4096 episodes, 3279 moving; full condition)

| | teacher | **MLP #2** (warm start) | MLP #2 from scratch (control) | MLP #1 ("before") |
|---|---|---|---|---|
| mean tracking error, estimate (T1/T2) | **3.23 cm** | **3.22 cm** | 3.22 cm | 10.58 cm |
| — straight runs / circles & 8s / wander / replays | 3.61 / 3.49 / 2.88 / 2.92 | 3.61 / 3.49 / 2.88 / 2.92 | 3.61 / 3.49 / 2.88 / 2.91 | 10.68 / 13.99 / 9.19 / 8.45 |
| p95 of the episode errors | 5.0 cm | 5.0 cm | 5.0 cm | 19.2 cm |
| mean tracking error, TRUE position | 13.3 cm | 13.3 cm | 13.3 cm | 17.2 cm |
| estimator off (diagnostic) | 2.15 cm | 2.15 cm | 2.14 cm | 10.36 cm |
| episode crash rate, all 5 types (T3) | 0.02 % (1) | 0.02 % (1) | 0.05 % (2) | 0.02 % (1) |
| MLP #1's fixed-marker test: success on estimate / true (T4) | — | 98.52 / 25.90 % | 98.55 / 25.94 % | 98.52 / 25.90 % |
| cross-sim, true error crazyflow / gpd-dyn, matched mass (T5) | 1.51 / 1.38 cm | 1.51 / 1.37 cm | 1.50 / 1.38 cm | 10.07 / 9.26 cm |
| stretch test (replays at full speed, up to ~2 m/s): error / crashes | 12.0 cm / 0.7 % | 12.3 cm / 0.2 % (A2 cap; 11.6 cm / **17.6 %** without) | 12.6 cm / 0.2 % (16.4 % without) | 20.4 cm / 0.1 % |

Paired (same episodes) MLP #2 − teacher: −0.003 cm (95 % CI −0.003 to −0.002 cm), ratio 0.999. MLP #1 − teacher:
+7.35 cm (ratio 3.28). The jump-type episodes inside the moving test (MLP #1's old task, 20 % of the episodes) give the
same picture: success on estimate 98.4 % teacher, 98.5 % MLP #2, 98.5 % MLP #1.

### Criteria (pre-registered in plan-track.md before training)
| | criterion | value | threshold | result |
|---|---|---|---|---|
| T1 | teacher mean tracking error (estimate) <= 10 cm | 3.23 cm | 10 cm | **PASS** |
| T2 | MLP #2 <= 10 cm and <= 1.2 x teacher | 3.22 cm | 3.87 cm | **PASS** |
| T3 | MLP #2 crashes <= teacher + 1 pp | 0.024 % | 1.024 % | **PASS** |
| T4 | MLP #1's fixed-marker test within 5 pp of MLP #1 (true AND on estimate) | 25.90 % / 98.52 % | 20.90 % / 93.52 % | **PASS** |
| T5 | cross-sim: MLP #2 <= 1.5 x teacher, crashes <= teacher + 1, every row | ratio 0.99-1.00, 0 crashes | 1.5 | **PASS** |

T5 rows (true error, 64 cases, 12 s each):

| sim | mass | teacher | MLP #2 | ratio | crashes T / M | result |
|---|---|---|---|---|---|---|
| crazyflow | matched | 1.51 cm | 1.51 cm | 1.00 | 0 / 0 | PASS |
| crazyflow | native | 1.56 cm | 1.56 cm | 1.00 | 0 / 0 | PASS |
| gpd-dyn | matched | 1.38 cm | 1.37 cm | 0.99 | 0 / 0 | PASS |
| gpd-dyn | native | 1.80 cm | 1.80 cm | 1.00 | 0 / 0 | PASS |

(cfsim-nominal, same cases: teacher 1.47, MLP #2 1.46, MLP #1 10.03 cm. Full table: `compare/out/xsim_track/results.md`.)
The scratch control passes the same T2-T5 thresholds (T2 3.22 cm, T3 0.05 %, T4 25.94 / 98.55 %, T5 ratios 0.99-1.00).

### Learning curves (validation seed 3000, 2048 episodes; `models/track/{warm,scratch}/log.json`)
| round | -1 (warm start, untrained¹) | 0 (BC) | 1 | 2 | 3 | 4 | 5 | teacher |
|---|---|---|---|---|---|---|---|---|
| warm, tracking error cm | 9.89 | 3.276 | **3.273** | 3.276 | 3.277 | 3.277 | 3.280 | 3.276 |
| scratch, tracking error cm | — | **3.273** | 3.277 | 3.274 | 3.276 | 3.277 | 3.275 | 3.276 |
| warm, offline val MSE roll/pitch (norm. units, ×1e-5) | | 3.4 / 3.6 | 4.7 / 5.3 | 5.0 / 5.3 | 4.0 / 5.0 | 4.2 / 5.2 | 5.2 / 5.6 | |
| scratch, same | | 7.1 / 7.3 | 9.3 / 9.9 | 10.9 / 9.8 | 8.9 / 10.7 | 7.3 / 7.2 | 7.0 / 7.1 | |

¹ Round -1 equals MLP #1's behaviour only for a still marker. For the same 26 inputs it gives MLP #1's outputs, but
its shadow controller is a TrackingExpert, so with a moving marker its integrator inputs (and so its actions) differ
from MLP #1's (docs/audit-track.md m6).

Round picks (pre-registered rule): warm round 1 → `models/track/student.npz`; scratch round 0 →
`models/track/student_scratch.npz`. Every round of both runs is within 0.01 cm of the teacher, so the pick is
essentially arbitrary. DAgger adds nothing measurable here: behaviour cloning already copies the teacher (the
copying error is two orders of magnitude below the Flow-deck noise in this task).

Warm-start diagnostic (`train/track_warmstart_curve.py`, `models/track/warmstart_curve.json`; NOT pre-registered;
BC only on the first k teacher episodes, >= 600 optimiser steps, validation seed 3000, 1024 episodes). This is a
transfer diagnostic, not an equal-data comparison: the warm run starts from MLP #1, which was trained on its own
teacher data, so "8 teacher episodes" leaves out that prior.

| teacher episodes | 8 | 32 | 128 | 512 | 2048 | 8192 |
|---|---|---|---|---|---|---|
| warm: tracking error cm / fixed-marker success on estimate | 3.27 / 98.2 % | 3.24 / 98.0 % | 3.23 / 97.7 % | 3.23 / 97.7 % | 3.22 / 97.7 % | 3.22 / 97.7 % |
| scratch: same | 3.70 / 63.4 % | 3.33 / 76.6 % | 3.31 / 94.7 % | 3.23 / 96.7 % | 3.22 / 97.7 % | 3.22 / 97.7 % |
| crashes warm / scratch (of 1024) | 0 / 4 | 0 / 8 | 0 / 3 | 0 / 2 | 0 / 2 | 0 / 0 |

## What was built
| file | content |
|---|---|
| `runtime/expert.py` | `TrackingExpert`: PositionExpert + marker velocity added to the position loop's velocity setpoint before the clamp (body-yaw x/y, world z; no x/y feed-forward below the takeoff guard). A laptop-side extension, not a firmware feature: enabling the firmware's `pos_kff` would not reproduce it (audit m2). `PositionExpert.act` now also accepts an (N, 6) target (ignores the velocity; outputs unchanged, tested) |
| `runtime/obs.py` | obs v3 = the 23 v2 features + marker velocity (takeoff frame, like dx/dy/dz) = 26; `split_target` |
| `runtime/mlp.py` | `MLPPolicy` loads v3 (shadow `TrackingExpert`, `task`, marker-speed cap at metadata `max_target_speed`), v1/v2 accept (N, 6) and ignore the velocity; `warm_start_v3` (MLP #1 → v3 with 3 zero rows); `file_sha256` |
| `cfsim/track_task.py` | `TrackTask` (FlyToTask subclass), `PathGen` (lines, circles/8s, wander, replays, speed planning), `summarize_track`, `flyto_summary` |
| `train/track_bank.py` | the MLP #1 replay banks (train/val/test seeds) |
| `train/track_rollout.py`, `track_train.py`, `track_eval.py`, `track_warmstart_curve.py`, `track_plots.py` | rollouts, collection + BC + DAgger (warm / scratch), the T1-T4 evaluation, the warm-start diagnostic, the plots |
| `train/bc.py` | additive `init=` argument (warm start); `init=None` is the unchanged MLP #1 recipe |
| `compare/xsim_track.py`, `refs/closed_loop_common.py`, `refs/crazyflow/closed_loop.py` | T5: moving-marker case sets ((C, K+1, 6) markers in `markers.npz`), `tracking_expert` policy spec, `target_at` |
| `models/track/` | `student.npz` (MLP #2), `student_scratch.npz`, `warm/` and `scratch/` (`round0-5.npz`, `log.json`, `warm_init.npz`), `eval/results.json`, stdout logs, `discarded_run1/` (A1), `warmstart_curve.json`, `run_train.sh` |
| tests | `tests/test_track_runtime.py` (MLP #1 file hash and golden outputs, TrackingExpert, obs v3, warm start, speed cap), `tests/test_track_task.py` (paths, volume, speed, replays, metrics, bank, T5 harness) |

### Task (`cfsim/track_task.py`)
12 s episodes, FlyToTask's spawn (50 % floor / 50 % air), five path types at 20 % each per batch: (1) straight runs
back and forth (0.5-3 m, stop at each end), (2) circles (r 0.3-1 m) and figure-8s (0.4-1 m), (3) smooth wander
(spline through random waypoints, varying speed), (4) MLP #1 flights replayed (true centre of mass, slowed down so
the marker never exceeds the episode speed, starting at a hover point), (5) MLP #1's old jumping targets. Speed per
episode U(0.1, 0.5) m/s, along-path acceleration 0.3-1.5 m/s², lateral acceleration <= 0.5-1.5 m/s², pauses
(0.5-2 s) in half of the type 1-3 episodes. Every moving path starts with the marker still at a hover point (the air
spawn point, or above the floor spawn at 0.5-1.2 m) for 0.5-1.5 s (air) / 2-3 s (floor). Allowed volume: x, y >= 0.8 m
from the walls (0.5 m fence + 0.3 m target margin), z 0.3-2.0 m; every sample is checked. Tracking error = |drone −
marker| at the same control time, averaged over t in [2, 12] s.

**MLP #1 replays peak at ~1.8 m/s (p95 2.2 m/s), not ~1 m/s** as guessed in the plan: the firmware cascade clamps
each axis to 1.1 m/s, so diagonal climbs reach ~1.9 m/s. Played at <= 0.5 m/s they are slowed down >= 3.6x.

## How to run
```
.venv/bin/python -m pytest -q tests/test_track_runtime.py tests/test_track_task.py
.venv/bin/python -m train.track_bank --split train      # also val, test (MLP #1 replay banks, ~10 s each)
models/track/run_train.sh                                # warm run, then scratch control (~5 min each on an M-series Mac)
.venv/bin/python -m compare.xsim_track --policies models/track/student.npz models/track/student_scratch.npz models/fly/student.npz
.venv/bin/python -m train.track_eval                     # T1-T4 + stretch -> models/track/eval/results.json (picks up T5)
.venv/bin/python -m train.track_warmstart_curve          # diagnostic
.venv/bin/python -m train.track_plots
```
Flying it: `MLPPolicy.load("models/track/student.npz").act(log, target)` with target (N, 6) `[x, y, z, vx, vy, vz]`
(takeoff frame, m, m/s) at 100 Hz, exactly like MLP #1 otherwise. An (N, 3) target means a still marker.

## Amendments and deviations (details in plan-track.md)
* **A1** (after the T1 check, during the first training run): replays now start only at hover points followed by
  motion (before, ~24 % of replay episodes were a marker that never moved). First run discarded, data re-collected,
  T1 re-checked (3.20 cm). Makes the task harder, not easier.
* **A2** (after the first full evaluation): the stretch test showed MLP #2 crashing in 17.6 % of the full-speed replay
  episodes (174 of 180 were floor crashes; the ones inspected happened while the marker was descending fast toward
  z 0.3-0.5 m). `MLPPolicy` v3 now scales a
  marker velocity above `max_target_speed` (0.5 m/s) down to it, for the network and its shadow controller. This is a
  no-op inside the training range, so T1-T5 are unchanged (re-run after the change: identical to the reported
  digits); the stretch numbers before the change are kept in `models/track/eval/stretch_before_A2.json` and
  `eval_stdout_before_A2.txt`.
* The warm-start diagnostic is post-hoc (added because both main runs were indistinguishable).
* Validation in `track_train.py` uses seed 3000 with the validation replay bank; DAgger rounds use the train bank.
* T3 counts crashes over all five types; tracking means exclude crashed episodes (1 of 4096 for teacher and MLP #2).

## Open issues
* Faster markers (> 0.5 m/s), e.g. following a Crazyflie at its own speed: out of scope for MLP #2 (capped); needs
  training data at those speeds (and a teacher that can follow them: the firmware clamp of 1.1 m/s per axis limits
  the teacher too, 12 cm error in the stretch test).
* The 10 cm bar was easy (teacher 3.2 cm); the relative bar (1.2 x teacher) is what actually tested the student.
* Real-drone performance is limited by the Flow-deck drift (13 cm true-position error in sim), not by tracking.
