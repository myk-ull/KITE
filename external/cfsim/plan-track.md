# plan-track.md: MLP #2, "follow a moving marker" (DRAFT, being specced with the user)

## Two separate models, side by side
| | MLP #1 "fly-to" (exists, unchanged) | MLP #2 "track" (new) |
|---|---|---|
| Job | fly to a marker that stands still | stay on a marker that keeps moving |
| File | `models/fly/student.npz` | `models/track/student.npz` |
| Inputs | where the marker is | where the marker is **and how fast it is moving** |
| Teacher | firmware position PID | same PID **plus velocity feed-forward** (below) |
| Trained on | targets that jump every 4 s | targets that glide along paths |

MLP #1 is never retrained or overwritten. Each model file records its own inputs (`obs_version`) and task in its
metadata, and the runner refuses to fly a model with the wrong inputs. So the two can't be mixed up by accident,
and the same evaluation can be run on both to show the progress from #1 to #2.

## Why MLP #1 can't simply follow a moving marker
The current teacher steers toward where the marker **is**, at a speed proportional to the distance. A marker
moving at a steady 0.5 m/s therefore ends up 0.5 / 2.0 = **25 cm behind** (pos_kp = 2). MLP #1 copies this teacher
exactly and has no idea the marker is moving, so it lags the same way.

## The fix: velocity feed-forward (the new teacher)
New teacher = old teacher + "also move at the marker's own velocity":
`velocity command = 2.0 x (marker - drone) + marker velocity`
Moving with the marker removes the steady lag; the distance term only corrects the remaining error. This is the
same idea as the firmware's own feed-forward terms (switched off in our gains). The new teacher is a new class in
`runtime/`; the existing expert (MLP #1's teacher) stays byte-for-byte the same.

> **Correction (2026-12-04, after the ML audit, docs/audit-track.md m2):** the "same idea as the firmware's own
> feed-forward terms" sentence above is wrong. At firmware tag 2026.08, absolute-position mode overwrites the setpoint
> velocity with the position-PID output, and `pos_kff` multiplies the desired *position*, not a velocity. Turning on
> `pos_kff` on the drone would NOT reproduce the teacher. The teacher is a laptop-side extension of the firmware
> cascade (it runs on the laptop and sends RPYT); no result changes.

## What MLP #2 sees (inputs, obs v3)
The 23 inputs of MLP #1, plus **marker velocity** (3 numbers) = 26. On the real drone the marker's velocity comes
from the UI or the path generator, never from a sensor. Open question D4: also feed the marker's acceleration?

## How the marker moves in training (D1, D2)
Per 12 s episode, the marker follows one generated path inside the safe volume (room minus margin, z 0.3-2.0 m):
- path types: see D1
- speeds: see D2
- the marker always starts at a hover point, so a takeoff hands over to a still target as it does today.

## What counts as success (D3)
Pre-registered before training, as with MLP #1. Measured by the drone's own estimate (true position is reported
too, but Flow-deck drift dominates it, as with MLP #1). Main metric: **tracking error** = distance between drone and
marker, averaged after a 2 s catch-up period.
- the teacher itself must reach the D3 bar (if the teacher can't, the task is too hard and we fix the task first)
- MLP #2 within 20 % of the teacher's tracking error, crashes no higher than the teacher's + 1 point
- MLP #2 must still pass MLP #1's own fixed-marker test within 5 points of MLP #1 (it shouldn't forget how to stop)
- cross-sim check in Crazyflow and gym-pybullet-drones, like MLP #1

## Warm start from MLP #1 (user's idea, 2026-12-04)
With the marker still (velocity 0) the new teacher's commands equal the old teacher's exactly, so everything MLP #1
learned stays correct. MLP #2 therefore starts as a copy of MLP #1:
- W0 (23x128) -> (26x128): MLP #1's rows copied, the 3 new rows (marker velocity x/y/z) set to **zero**, so at step 0
  MLP #2 outputs exactly what MLP #1 does (checked by a test).
- `obs_mean`/`obs_std` for the 23 old inputs are kept from MLP #1 (the copied weights depend on them); the 3 new
  ones are computed from the new training data.
- W1, W2 and all biases are copied unchanged; training then fine-tunes everything.
- **Control:** a second MLP #2 trained from random weights on the same collected data. Same evaluation; reported
  next to the warm-started one to show whether the warm start helped (speed of learning, T2, T4).

## Training pipeline (same as MLP #1)
1. Collect teacher flights on the new moving-marker episodes.
2. Behaviour cloning (warm-started from MLP #1, plus the from-scratch control), then DAgger rounds (the MLP flies,
   the teacher labels what it should have done).
3. Evaluate both teacher and MLP on fresh seeds; also evaluate **MLP #1 on the moving-marker test** = the
   "before" number that shows the progress.
Estimated a few hours on the Mac, unattended.

## Driving it on the drones (D5)
The flight code already accepts a target that changes every tick. The mission-control UI gets a "moving marker"
mode (see D5). The safety checks stay: every marker point is checked against the fence and the trained height
range, and the marker speed is capped at the trained maximum.

## Decisions (settled with the user, 2026-12-04)
- **D1 path types: a mix of five, 20 % each.** Each episode draws one type:
  1. straight runs (back and forth inside the room);
  2. circles and figure-8s (varied size and centre);
  3. smooth random wander (like a hand-dragged marker);
  4. **replayed MLP #1 flights** (user's idea, 2026-12-04): the marker rides on the true centre of mass of a cfsim
     drone flown by MLP #1 to random fixed markers (speed-up, braking, small overshoot, hold), i.e. how a real
     Crazyflie moves, and direct practice for chasing the second Crazyflie later. A bank of recorded flights is
     generated up front from separate seeds for training and for testing (the test replays come from MLP #1 flights
     the trainee never saw). They are **played back slowed down** so the marker stays under the 0.5 m/s top speed
     (same path shape, gentler motion); the full-speed versions (peaks about 1 m/s) are a reported stretch test, not
     pass/fail. In training the marker is virtual: no second body, no collision or downwash;
  5. MLP #1's old jumping targets, so it doesn't forget how to fly to a still marker.
  Types 1-3 include occasional pauses so it also learns to stop. The test set reports tracking error per path type.
- **D2 top speed: 0.5 m/s.** Each episode picks a speed from 0.1 to 0.5 m/s. On the drones the UI caps the marker
  at 0.5 m/s, the trained maximum.
- **D3 pass bar: 10 cm.** Pre-registered criteria:
  - T1 teacher: mean tracking error <= 10 cm (own estimate, after the 2 s catch-up) on moving-marker episodes
  - T2 MLP #2: mean tracking error <= 10 cm and no more than 20 % above the teacher's
  - T3 MLP #2 crashes <= teacher's + 1 point
  - T4 MLP #2 on MLP #1's fixed-marker test: within 5 points of MLP #1
  - T5 cross-sim (Crazyflow, gym-pybullet-drones): MLP #2 tracking error <= 1.5x the teacher's in that sim
  - reported, not pass/fail: MLP #1 on the moving-marker test (the "before" number); true-position error
- **D4 acceleration input: no** (orchestrator call). At 0.5 m/s velocity is enough; revisit if curves are sloppy.
- **D5 UI: both.** "Drag live" mode: while you drag, the marker's position and its velocity (smoothed from the drag)
  stream to the drone, speed-capped at 0.5 m/s. "Preset path" mode: pick line / circle / figure-8, size and speed,
  Preview, Go. Every point of a preset path is fence-checked before Go; dragged points are checked as they stream
  (out-of-fence points are clamped to the allowed volume).

## Later: the interceptor (MLP #3, not part of this plan)
Instead of matching the marker, the teacher aims where the target **will be** (lead pursuit), with a catch radius
of about 0.5 m (above the 0.4 m safety separation). The target can be the second Crazyflie, whose position comes
from its own drifting estimate. A "follow the other drone" demo with MLP #2 must aim at an offset point (about
0.7 m behind the leader), never at the leader itself: the safety layer lands both drones below 0.4 m apart, and
real props would collide.

## Build contract (orchestrator, 2026-12-04) — BINDING for both build agents
Top speed confirmed by the user: 0.5 m/s (teacher's 1.1 m/s velocity cap unchanged).

### Ownership
- **impl-track-ml** owns: `runtime/` additions (obs v3, TrackingExpert, MLPPolicy v3 support), new
  `cfsim/track_task.py`, new `train/track_*.py` (or flags on existing train scripts that leave MLP #1's code paths
  byte-identical in behaviour), `models/track/`, cross-sim adapters for tracking (`compare/` + `refs/*/closed_loop.py`
  additions only), `docs/track.md`, tests `tests/test_track*.py`.
- **impl-track-ui** owns: `deploy/runner.py` (the (N,6) target change below), `deploy/targets.py` additions,
  `ui/` (server, live, static), `tests/test_ui*.py`, `tests/test_deploy_track.py`, `docs/deploy.md` (append).
- Nobody modifies `models/fly/` or MLP #1's behaviour. A test must assert `models/fly/student.npz` is byte-identical
  (sha256 recorded before work starts) and that `runtime.expert.PositionExpert` outputs are unchanged.

### Shared interfaces (exact)
1. **Target array.** Everywhere a target is passed to a policy it may be `(N,3)` = position, or `(N,6)` =
   `[x, y, z, vx, vy, vz]` (takeoff frame, m and m/s). Position-only consumers use `[:, :3]`.
2. **`runtime.expert.TrackingExpert(n, hz=100, firmware="2026.08", **gains)`**: same API as `PositionExpert`
   (`reset(mask=None)`, `act(log (N,13), target (N,3)|(N,6)) -> (N,4)`, `integral_features()`), identical outputs to
   `PositionExpert` when target velocity is zero or absent (tested to float tolerance), and with velocity:
   position-loop velocity setpoint += target velocity (body-yaw frame for x/y, world z), before the velocity clamp.
3. **Obs v3** (`runtime.obs.build_obs(..., obs_version=3, integ=..., )` with target (N,6)): the 23 v2 features in the
   same order, then `tgt_vx, tgt_vy, tgt_vz` = target velocity rotated into the same frame as dx/dy/dz (check how
   v1 rotates dx,dy and match it). OBS_DIM_V3 = 26.
4. **`runtime.mlp.MLPPolicy`** loads v3 models (metadata `obs_version: 3`, `task: "track"`), `act(log, target)`
   accepts (N,3) (velocity treated as 0) or (N,6). v1/v2 models ignore columns 3:6. A v3 policy runs its own shadow
   `TrackingExpert` for the integral features (as v2 does with PositionExpert).
5. **Metadata** (`metadata_json`) for MLP #2 adds `task: "track"`, `obs_version: 3`, `max_target_speed: 0.5`,
   `warm_start_from: <sha256 of models/fly/student.npz>` (or null for the from-scratch control).
6. **Runner** (`deploy/runner.py`): the targets callable may return (N,3) or (N,6); the full array goes to
   `policy.act` and the fallback; geofence/static checks and records use positions; the flight record gains
   `target_vel` (T,N,3) (zeros for (N,3) schedules). Fallback selection: `TrackingExpert` when policy metadata
   `task == "track"`, else `PositionExpert` (unchanged). Same for the UI server's predictor.
7. Until impl-track-ml lands items 2-4, impl-track-ui may test against a local stand-in, but must switch to and
   test with the real runtime classes before finishing. impl-track-ml appends "RUNTIME v3 READY" to this file's
   Findings when items 2-4 are in and tested.

### UI behaviour (D5)
- **Drag live**: while the user drags the marker (gizmo or arrow keys/inputs held), the page streams
  `POST /api/stream {drone, xyz}` at ~20 Hz; the SERVER computes the marker velocity (smoothed finite difference,
  e.g. 0.2 s window), caps marker speed at 0.5 m/s (the streamed target moves toward the dragged point at <= 0.5
  m/s), clamps to the allowed target volume, enforces separation for n=2 (refuse/hold), and feeds (N,6) targets.
  Releasing the marker = the target velocity decays to zero within 0.3 s at the last point.
  Stream stops (no message for 0.5 s) = hold at the last point with zero velocity.
- **Preset path**: `POST /api/path {drone, kind: "line"|"circle"|"figure8", center:[x,y,z], size: m, speed: m/s,
  repeats}`; server builds a time-parameterised path (positions + analytic velocities), rejects it if ANY point is
  outside the allowed volume / z range / speed > 0.5 / separation with the other drone's position or path; `Preview`
  for a path runs the predictor with the moving target; `Go` starts it from the drone's current hover with a smooth
  2 s lead-in from the current position to the path start; `Stop path` = hold at the current marker point.
- Both modes work with MLP #1 too (it gets positions only) so the user can see MLP #1 lag vs MLP #2 track.
- Page shows live tracking error (estimate; plus truth in sim) and the marker's speed.
- All fix-round-1/2 security and safety rules stay (token, controller, e-stop, heartbeat, margins).

### Done =
- plan-track.md criteria T1-T5 evaluated and written to `models/track/eval/results.json` + `docs/track.md`
  (honest PASS/FAIL, warm-start vs from-scratch comparison, MLP #1 "before" numbers, per-path-type errors,
  full-speed MLP #1 replay stretch test).
- UI: both modes work in the browser against the real server with MLP #1 and MLP #2 (sim, n=1 and n=2).
- Full test suite passes (run when machine load is low; `uptime` first).

## Findings (agents append below)

### RUNTIME v3 READY (impl-track-ml, 2026-12-04)
Contract items 2-4 are in `runtime/` and tested (`tests/test_track_runtime.py`, 12 tests: MLP #1 file sha256,
PositionExpert / MLP #1 outputs equal to golden outputs of the pre-MLP-#2 code, TrackingExpert == PositionExpert at
zero velocity, feed-forward signs/clamp/takeoff guard, closed-loop lag removal in cfsim, obs v3 layout, warm start ==
MLP #1 for any marker velocity). Usage: `from runtime.expert import TrackingExpert` (same constructor/`reset`/`act`/
`integral_features` as PositionExpert; `act(log, target)` takes (N,3) or (N,6) `[x,y,z,vx,vy,vz]` takeoff frame;
`metadata["task"] == "track"`). `PositionExpert.act` now also ACCEPTS an (N,6) target and ignores columns 3:6 (outputs
for (N,3) unchanged, tested), so the runner may hand the full array to either fallback. `runtime.obs.build_obs(log,
target, last, obs_version=3, integ=...)` (26 features, `FEATURES_V3`, `OBS_DIM_V3`; marker velocity in the takeoff
frame, like dx/dy/dz which v1 does not rotate). `MLPPolicy.load(path)` loads v3 files (npz `obs_spec_version` 3,
metadata `task: "track"`, `obs_version: 3` (int, as in contract item 5; MLP #1 files keep `"v2"`), `max_target_speed:
0.5`, `warm_start_from`); `pol.task` is `"track"` for v3 and `"fly_to"` for v1/v2 (from metadata, defaulted by
version); `pol.act(log, target)` takes (N,3) (velocity 0) or (N,6) for every version (v1/v2 ignore 3:6); a v3 policy
runs a shadow `TrackingExpert`. Until `models/track/student.npz` exists, a stand-in v3 file that behaves exactly like
MLP #1 can be built with `np.savez(path, **runtime.mlp.warm_start_v3("models/fly/student.npz"))`.

### Pre-registration: T1-T5 evaluation protocol (impl-track-ml, 2026-12-04, written BEFORE any training and before any test-seed run)
Disclosed beforehand: while debugging the task code I ran ONE development rollout (TrackTask seed 101, 500 episodes,
validation replay bank, full condition): teacher mean tracking error by estimate 0.032 m, MLP #1 0.101 m. No task,
teacher or criterion parameter was changed after it. Development seeds 100-199 are never used for anything else.

**Task** (`cfsim/track_task.py`, `TrackTask`): 12 s episodes at 100 Hz, FlyToTask spawn (50 % floor / 50 % air,
random heading, default randomisation, extras "default", 2 drones per dongle), path types 1 line, 2 circle/figure-8,
3 wander, 4 replayed MLP #1 flight, 5 old jumping targets, balanced 20 % each per batch; speed U(0.1, 0.5) m/s per
episode; volume x, y >= 0.8 m from the walls (0.5 fence + 0.3 target margin), z 0.3-2.0 m. MLP #1 replays peak at
~1.8 m/s 3-D (median of the bank; the expert clamps each axis to 1.1 m/s), not ~1 m/s as guessed in the plan; they are
slowed down by f = peak / V (>= 3.6x at 0.5 m/s).
**Tracking error** of an episode = mean over every control step with t in [2.0 s, 12.0 s] of |p - marker(t)| (3-D,
drone and marker at the same control time), p = the drone's own state ESTIMATE (official) or TRUE position (reported).
**Mean tracking error** = mean of the episode values over the non-crashed episodes of the MOVING types 1-4. Crashes
are counted separately (episode crash rate, all types 1-5).

**Seeds** (never mixed): replay banks (FlyToTask air spawn, MLP #1 flies, `train/track_bank.py`): train 5000, 5001
(2 x 1024), validation 5500 (512), test 950001 (1024). TrackTask: round-0 teacher data 1000, 1001 (2 x 4096); DAgger
round r: 2000 + 100 r (4096 each, train bank); validation (round selection only): 3000, 2048 episodes, validation
bank; **test: 910001-910004 x 1024 episodes, test bank**; stretch test: 920001 x 1024, test bank; MLP #1's
fixed-marker test: FlyToTask 900001-900004 x 1024 (train/eval.py, unchanged). Cross-sim cases: seed 20261205.

**Training (both runs, same data recipe):** round 0 = teacher (`TrackingExpert`) data, BC; then 5 DAgger rounds
(beta 0, the round's student flies, the teacher labels, aggregate, retrain on everything, 30 epochs, the MLP #1 recipe
of train/bc.py). Warm run: every round starts from `warm_start_v3(models/fly/student.npz)` (MLP #1 weights, obs
mean/std of the 23 old inputs kept, the 3 new from the data). Scratch run: random init and data mean/std every round
(exactly MLP #1's recipe). The warm run's round-0 data file is shared with the scratch run; DAgger data are per run.
**Round selection** (each run separately, validation seed 3000 only, full condition): the round with the lowest
validation mean tracking error by estimate among the rounds whose validation crash rate <= the teacher's + 1 pp and
whose jump-type success on its own estimate >= the teacher's - 5 pp; if none qualifies, the lowest error. The
warm run's pick = `models/track/student.npz` = **MLP #2**; the scratch pick = `models/track/student_scratch.npz`
(control, reported against the same criteria, not pass/fail for MLP #2).

**Criteria** (test seeds 910001-910004, full condition, teacher and every policy on the same seeds):
- **T1** teacher mean tracking error (estimate) <= 0.100 m.
- **T2** MLP #2 mean tracking error (estimate) <= 0.100 m AND <= 1.2 x the teacher's.
- **T3** MLP #2 episode crash rate (all 5 types) <= the teacher's + 1 pp.
- **T4** MLP #1's fixed-marker test (train/eval.py protocol, FlyToTask 900001-900004 x 1024, full condition), MLP #2
  vs MLP #1 run fresh on the same seeds: success (true position, MLP #1's official metric) >= MLP #1's - 5 pp AND
  success on own estimate >= MLP #1's - 5 pp. Both must hold.
- **T5** cross-sim (`compare/xsim_track.py`): 64 cases (16 per moving type 1-4, seed 20261205, replays from the test
  bank), air spawn hovering at (0, 0, 1.0) yaw 0, 12 s, harness delay 1 step, noise 0; sims crazyflow and gpd-dyn, mass
  matched and native (4 rows). Per row: mean over non-crashed cases of the TRUE tracking error over [2, 12] s (these
  sims have no estimator model; the policy sees the truth one step late). PASS iff in every row MLP #2 <= 1.5 x the
  teacher's error AND MLP #2 crashes in at most 1 more case than the teacher (the crash clause is an addition that only
  makes T5 stricter).
- Reported, not pass/fail: true-position tracking errors; per path type and spawn; the estimator-off condition (extras
  default minus estimator); MLP #1 on the moving-marker test (the "before" number); the scratch control on T1-T5;
  learning curves (validation error per round, plus the warm start's round "-1" = MLP #1's behaviour); the full-speed
  replay stretch test (TrackTask types (4,), `replay_full_speed=True`, seed 920001 x 1024, test bank; teacher, MLP #1,
  MLP #2, scratch); paired episode-level bootstrap 95 % CI of MLP #2 - teacher error.
- **T1 check first:** the teacher is run on test seed 910001 (1024 episodes) before any data collection; if T1 fails
  there, training stops and this is reported. Any change after results is an amendment, labelled as such.
- *T1 check (impl-track-ml, 2026-12-04, after the pre-registration above, before any data collection):* teacher on test
  seed 910001 (1024 episodes, test bank): mean tracking error by estimate **0.0325 m** (line 0.037, circle/8 0.036,
  wander 0.029, replay 0.028), true position 0.137 m, 0 crashes -> T1 PASS on the modest eval; training proceeds.

### Amendments (post-hoc; criteria T1-T5, seeds and selection rule unchanged)
- **A1 (impl-track-ml, 2026-12-04): replay start point.** After the T1 check above and while the first warm training
  run was at DAgger round 4 (its validation numbers had been seen: every round ~0.032 m, = teacher), I found that the
  replay type started playback at t = 0, 4 or 8 s of the recording uniformly, but 35 % of the recordings do not move
  after t = 4 s or 8 s (FlyToTask episodes with fewer target switches), so ~24 % of the replay episodes were a marker
  that never moved. Fix: playback starts only at a hover point after which the recorded drone moves off within 2 s
  (t = 0 always qualifies). This makes the replay type harder, never easier. The first run was stopped and discarded
  (its log is kept in `models/track/discarded_run1/`), all training data were re-collected with the fixed task, and T1
  was re-checked on test seed 910001 (1024 episodes): teacher **0.0320 m** (line 0.037, circle/8 0.035, wander 0.028,
  replay 0.029), 0 crashes -> PASS. The replay banks (unaffected) were kept.

### Findings — impl-track-ui (2026-12-04)
Contract items 6-7 done. Files: `deploy/runner.py`, `ui/live.py`, `ui/server.py`, `ui/static/{index.html,app.js,
style.css}`, new `tests/test_deploy_track.py` (7) and `tests/test_ui_track.py` (12), `docs/deploy.md` "Moving marker".
- **Runner slicing.** The runner gives (N, 6) only to a velocity-aware consumer (`target_velocity_aware`: a
  TrackingExpert, an `accepts_target_vel` attribute, or metadata task "track") and `[:, :3]` to everything else.
  This is equivalent to the contract ("full array to the policy and the fallback"; v1/v2 MLPs and PositionExpert
  slice anyway). It keeps MLP #1's call path byte-identical: it gets exactly the (N, 3) it got before, tested.
- **Fallback** = TrackingExpert iff the policy's metadata task is "track" (MLP #2, expert-track), else
  PositionExpert. The flight record gains `target_vel`.
- **`--policy expert-track`** is added in `ui/live.load_policy` only (UI server and its predictor worker);
  `deploy/fly.py` is untouched.
- **Stream model.** The marker moves toward the latest point at min(0.5 m/s, d / 0.2 s); the server derives the
  velocity (no client velocity accepted). 0.5 s silence -> hold; `end` -> go there and stop. Points are clamped
  into the target box. Separation uses n=2 room-frame horizontal distances, including the other drone's remaining
  preset path; a refusal holds the marker.
- **Paths** start with a smoothstep lead-in (>= 2 s) from the CURRENT MARKER point, not the estimate, so the target
  never jumps. Lead-in included, the whole path is checked (volume, 0.5 m/s, separation) before it starts.
- **Deviation (logging).** Only the first and last /api/stream message of a drag are logged (not every 20 Hz POST),
  for the same reason as plan-ui R1: the 500-event ui log would fill in 25 s. Refusals are coalesced as for every
  endpoint.
- **Measured, real classes.** Loop while streaming 20 Hz + a path: 0 overruns, p99 lateness 0.09 ms (test; 0.012 ms, max 0.70 ms rerun on a quiet machine). Full suite 315 passed.
  Predictor, 0.5 m/s circle: MLP #2 (`models/track/student.npz`) 4.5 cm, TrackingExpert 4.5 cm, MLP #1 18.8 cm.
  Runner, 0.4 m/s circle: real MLP #2 6.2 cm vs TrackingExpert 4.2 cm *(CORRECTED in fix round 1: two different
  sim seeds; on the same seed they agree within 0.05 cm, see below)*. Browser (sim):
  - MLP #2: circle 0.4 m/s 4.9 cm mean (max 8.9); 0.3 m/s drag 0.5-2.4 cm.
  - expert-track: circle 4.2 cm; drag 1-5 cm.
  - MLP #1: circle 18.9 cm; drag 15-18 cm.
  - All landed ok, 0 overruns, no JS errors.
- **Open.**
  1. The error against the sim TRUTH stays ~10-20 cm for every policy (Flow-deck estimate drift; the cards show both
     numbers).
  2. `max_target_speed` in /api/config is the UI cap (0.5 m/s), also shown for MLP #1, which has no such metadata.
  3. Hardware: the 20 Hz stream adds no radio traffic (the marker lives in the server), but drag-live on real
     drones is untested.

### Amendment A2 (impl-track-ml, 2026-12-04, after the first full evaluation)
- **Marker-speed cap inside MLPPolicy v3.** The (reported, not pass/fail) stretch test — MLP #1 replays at full speed,
  up to ~2 m/s, seed 920001 — showed MLP #2 crashing in 17.6 % of the episodes (scratch 16.4 %, teacher 0.7 %),
  174 of 180 into the floor: the network extrapolates badly at marker speeds it never saw (> 0.5 m/s). `MLPPolicy`
  v3 now scales an (N, 6) target's velocity down to metadata `max_target_speed` (0.5 m/s, direction kept) before both
  the network and its shadow TrackingExpert (`tests/test_track_runtime.py::test_v3_marker_speed_clamp`). Inside
  the trained range it is a no-op: T1-T5 were re-run after the change and every printed digit is identical. Stretch
  test with the cap: MLP #2 0.2 % crashes, 12.3 cm (teacher 12.0 cm, 0.7 %). The pre-A2 stretch numbers are kept in
  `models/track/eval/stretch_before_A2.json` / `eval_stdout_before_A2.txt`. Callers (runner/UI) need no change;
  their own 0.5 m/s cap stays the primary limit.

### Findings — impl-track-ml (2026-12-04)
- **Built:** `TrackingExpert`, obs v3, `MLPPolicy` v3 (+ `warm_start_v3`, speed cap), `cfsim/track_task.py`
  (TrackTask, PathGen), `train/track_{bank,rollout,train,eval,warmstart_curve,plots}.py`, additive `init=` in
  `train/bc.py`, T5 harness (`compare/xsim_track.py`, track case sets + `tracking_expert` + `target_at` in
  `refs/closed_loop_common.py`, one equivalent line in `refs/crazyflow/closed_loop.py`), `models/track/`,
  `docs/track.md` (+ 3 plots), tests `tests/test_track_runtime.py` (14) and `tests/test_track_task.py` (9);
  full suite `.venv/bin/python -m pytest -q`: 315 passed (load ~2.5).
  MLP #1's file is unchanged (sha256 test) and PositionExpert / MLP #1 outputs equal golden outputs produced by the
  committed pre-MLP-#2 runtime (`tests/data/track_golden_mlp1.npz`).
- **Results (test seeds 910001-910004, 4096 episodes; all pre-registered criteria PASS):**
  T1 teacher 3.23 cm <= 10 cm; T2 MLP #2 3.22 cm <= 3.87 cm (1.2 x teacher); T3 crashes 0.024 % vs <= 1.024 %;
  T4 MLP #1's fixed-marker test 25.90 % true / 98.52 % on estimate, identical to MLP #1; T5 crazyflow / gpd-dyn,
  matched / native: ratio MLP #2 / teacher 0.99-1.00 (1.37-1.80 cm), 0 crashes.
  "Before": MLP #1 on the moving-marker test 10.58 cm (circles/8s 14.0 cm); in the other sims 9.3-10.1 cm.
  True-position error ~13.3 cm for teacher and MLP #2 (Flow-deck drift), 17.2 cm MLP #1.
- **Warm start vs scratch:** indistinguishable in flight on the main runs (both hit the teacher at BC round 0;
  DAgger rounds flat within 0.01 cm). Warm halves the offline imitation MSE (roll/pitch 3.4e-5 vs 7.1e-5 at
  round 0). Post-hoc diagnostic with scarce data: at 8 teacher episodes warm 3.27 cm / fixed-marker 98.2 % vs
  scratch 3.70 cm / 63.4 %; the gap closes by ~512-2048 episodes.
- **Surprises:** (1) MLP #1 replays peak at ~1.8 m/s (p95 2.2), not ~1 m/s (per-axis 1.1 m/s clamp). (2) The
  replay-offset bug fixed by A1. (3) The full-speed crash mode fixed by A2: MLP #2 must not be fed > 0.5 m/s, so
  following the second Crazyflie at its own speed is NOT covered. (4) BC alone suffices here; the 10 cm bar was
  loose (teacher 3.2 cm).
- **Open:** faster markers need new data and a teacher that can keep up (teacher itself 12 cm at full-speed replays);
  real-drone tracking is untested; the UI agent's runner measurement (0.4 m/s circle: MLP #2 6.2 cm vs teacher
  4.2 cm, single episode) is larger than the cfsim test averages and worth a repeated measurement.
  **CLOSED (ML audit m1):** that gap was a seed mismatch in the UI tests (teacher on seed 11, MLP #2 on seed 14). On
  the same seed the two are equal within 0.05 cm (3.5-6.7 cm across seeds 0-40).
- **Corrections after the ML audit (docs/audit-track.md, wording only, no behaviour change):** (m2) the teacher is NOT
  "the same idea as the firmware's feed-forward": at tag 2026.08 the firmware's absolute-position mode overwrites the
  setpoint velocity with the PID output, and `pos_kff` multiplies the desired position, so enabling `pos_kff` on the
  drone would not reproduce the teacher (fixed in `runtime/expert.py`, docs/track.md, and a note under "The fix").
  (m6) Learning-curve round -1 equals MLP #1's behaviour for still markers only. In the pre-registration above, read
  "round -1 = MLP #1's behaviour" that way. The scarce-data warm-start comparison is not equal-data, because the warm
  run inherits MLP #1's training.

### Findings — impl-track-ui fix round 1 (2026-12-04; audit "Audit — moving marker" in docs/audit-ui.md)
Files: `deploy/runner.py`, `ui/live.py`, `ui/server.py`, `ui/static/{index.html,app.js}`, `tests/test_deploy_track.py`
(9 tests), `tests/test_ui_track.py` (16), `docs/deploy.md` "Moving marker" (rewritten).
- **MM1 (fixed).** A drone's "path" for separation is now EVERY point its marker will still pass through:
  `LiveTarget.remaining`, covering the rest of a preset path, of a drag (incl. a released drag still gliding), or
  of a stop.
  - Go / drag points / preset paths of drone i are checked against it.
  - Drone i's own drag is checked by its PLANNED motion, from the current point and velocity, plus the dragged
    point, against j's estimate, target, approach and motion.
  - Test `test_two_drones_glide_gap_refused` reproduces glidegap.py: drone 0 releases 1.1 m from drone 1, then
    drone 1's Go to 0.35 m from the release point -> 400 ("where drone 0's marker is still going"). A preset path
    there -> 400. Drone 0 gliding to 0.85 m from drone 1 -> 400.
  - Same in the browser (n = 2, MLP #2): refused while drone 0's marker was still 1.28 m from drone 1's point.
  - Moving away is always allowed (`from_current`): a drag that starts too close may move away, never closer.
- **mm1 + mm7 (fixed).** `MAX_TARGET_ACCEL` = 1.5 m/s^2, in config as `max_target_accel`.
  - Preset paths are refused when the peak acceleration k v^2 / size > 1.5 (k: line 2, circle 2, figure-8 9.58),
    checked from the parameters, with the safe speed and size in the message. The client shows the same check and
    the peak acceleration.
  - Built paths are also checked by finite differences.
  - Every non-Go motion is acceleration-limited at 1.5 m/s^2: drag (`follow_traj`, a discrete-exact braking curve,
    no overshoot), release, silence, hold / Stop (`brake_traj`), and a path started while the marker moves (brake,
    then lead-in). From 0.5 m/s, stopping takes <= 0.33 s.
  - Flight records: marker acceleration max 1.50 m/s^2 (server test and browser flight).
  - Note: a 1 m figure-8 at 0.4 m/s (used in the audit and fix round 0) is now refused (1.53 m/s^2; max 0.39 m/s).
- **mm2 (fixed).**
  - n = 2 moving modes need a velocity-aware policy: MLP #1 / expert -> 400 with the reason (config
    `moving_modes_blocked`; the page shows it and blocks Go). n = 1 is still allowed, for comparison.
  - Every separation check that involves a moving marker uses +0.3 m (`MOVING_SEP_MARGIN`: 1.0 m point, 0.8 m path).
  - Moving modes show a drift notice; the cards show "In the air" mm:ss, amber after 60 s in a moving mode
    (`flight_s` in state, `flight_warn_s` in config).
  - Browser: after ~80 s the true error of a circle was 70.6 cm while the estimate said 4.6 cm. That is exactly
    what the notice is for.
- **mm3 (fixed).** `deploy.runner.policy_task_info` is the one source for the runner (velocity awareness, fallback)
  and the UI (`policy_info`), using MLPPolicy's rules (`.task`, else metadata, else by obs version / TrackingExpert).
  - Refused in `static_checks`, NOT overridable by --allow-metadata-mismatch: v3 with a task other than "track",
    v3 without `max_target_speed`, v1/v2 labelled "track".
  - Recorded in meta.json `policy_metadata.task_info`.
  - Tested with edited copies of both shipped files; a v3 file without "task" flies as "track".
- **mm4 (fixed).** `_num` requires a finite number with |v| <= 1e9, so NaN / Infinity / 400-digit integers
  anywhere -> 400, never 500 / 503. This covers xyz, centre, size, speed, repeats, predict `seconds`, drone and
  drones. Tested on every endpoint.
- **mm5 (fixed).** `path_params_problems` checks ranges, acceleration and duration before anything is built: the
  audit's 4879 s figure-8 is refused in < 0.5 s; tested with `build_path` patched to fail. `start_path` builds
  outside `_target_lock` (tested: the lock was never held during a build). It commits only if the drone's motion is
  still the one the path was planned from (else 409 "try again").
- **mm6 (fixed).** `split_target` decides by shape: 2-D (n, 3) / (n, 6), or 1-D (3,) / (6,) for n = 1; anything
  else raises. Tested.
- **mm8 (fixed).** In `type=number` inputs Space = E-STOP (Esc still only leaves the field; selects and other fields
  unchanged). The rest of the inline e-stop script is unchanged.
  - Browser, real key presses: Esc in the Size field -> field left, still flying.
  - Space in the x field -> "E-STOP sent (Space key)", acknowledged, both drones e-stopped, field value unchanged.
- **Correction (the 6.2 vs 4.2 cm runner numbers).** These were two different sim seeds (11 vs 14). On the same seed
  MLP #2 = TrackingExpert within 0.05 cm: test `test_real_mlp2_equals_teacher_on_the_same_seed`, seed 14:
  6.16 vs 6.17 cm.
  - The runner's ~5 cm vs the offline 3.2 cm is a different task: a constant 0.4 m/s on a 0.4 m radius, against
    the evaluation's speed and path mix.
  - Another ~0.4 cm comes from comparing a 13-19 ms old estimate with the current target.
  - This also answers impl-track-ml's note above ("6.2 cm vs teacher 4.2 cm ... worth a repeated measurement").
- **Also measured.** MLP #2 browser circle 1 m at 0.4 m/s: 4.6 cm mean, 9.1 cm max by estimate. A fast flick
  (marker ramps 0 -> 0.5 m/s in 0.33 s): MLP #2 error peaks at 9-15 cm while the marker accelerates.
- **Open.**
  1. The page's own separation mirror does not know the other drone's glide / path samples; it shows only the
     server's answer for those (the server is authoritative).
  2. A refused drag point is not re-sent until the marker moves (audit note, unchanged).
  3. Go still jumps the marker (fly-to task).

## MLP 2.5 (2026-12-05): markers up to 1.0 m/s, heights up to 3.5 m
**Ask (user):** retrain MLP #2 for a 1 m/s marker and 5 m altitude, keeping stationary and moving markers.
**Height decided with the user: 3.5 m, not 5 m.** The Flow deck v2's VL53L1x height sensor reads to ~4 m, and the
firmware's Kalman filter does not use the barometer (`KALMAN_USE_BARO_UPDATE` off). In the sim, a 4.5 m or 5 m target
froze the height estimate at ~3.9 m, so the drone climbed into the ceiling.
- **Sim fix (cfsim/estimator.py):** above TOF_MAX (4 m) there is no ToF update.
  - The height is dead-reckoned from the vertical velocity estimate, so it drifts instead of holding the last reading.
  - The x/y flow velocity is scaled by est h / true h.
  - Below 4 m the code path is unchanged.
- **Sim room 5 m tall:** sim-mode SimWorld, the Preview predictor (ui/server.py SIM_ROOM 6 x 6 x 5 m),
  viz/sim_replay.py and MLP 2.5's training.
- **MLP #2 unchanged.** The same seeds on the committed code (3 m room) and the new code (5 m room) give bit-identical
  trajectories: TrackTask 256 drones x 12 s on all 5 path types, and the mission-control Preview of a figure-8 and of
  a stationary marker. MLP #2's UI limits stay 0.5 m/s, 0.3-2.0 m, 1.5 m/s^2.
- **Training:** `models/track25/run_train.sh` (2 min on the Mac).
  - Command: `train.track_train --init mlp2 --max-speed 1.0 --z-max 3.5 --room-height 5.0 --a-lat-max 2.5 --a-long-max 2.5 --rounds 2`.
  - Warm start = MLP #2's own weights and normalisation; teacher = the same TrackingExpert (unchanged gains).
  - Marker speeds U(0.1, 1.0) m/s; turns <= 2.5 m/s^2 (the 20 deg tilt limit allows ~3.6).
  - Jump targets and paths up to 3.5 m.
  - The picked round = round 1.
  - The teacher's optional `ff_after_clamp` (add the marker velocity after the 1.1 m/s clamp) made no measurable
    difference (4.77 cm both), so it is off.
- **Held-out test** (`train/track25_eval.py`, models/track25/eval/results.json, seeds 910001-910004 x 1024):

| test | teacher | MLP 2.5 | MLP #2 |
|---|---|---|---|
| new: 1 m/s, <= 3.5 m: tracking error (estimate) | 4.90 cm | **4.90 cm** | 5.71 cm (circle/8: 8.3 vs 6.5) |
| new: crashes | 0.39 % | 0.39 % | 0.39 % |
| old MLP #2 test (0.5 m/s, <= 2 m) | 3.23 cm | **3.22 cm** | 3.22 cm |
| still marker, 0.3-2.0 m (reached and held, estimate) | 98.50 % | **98.54 %** | 98.52 % (MLP #1 98.52 %) |
| still marker, 0.3-3.5 m, 5 m room | 88.15 % | **88.18 %** | 87.96 % |

  T1-T4 PASS (teacher <= 10 cm; MLP 2.5 <= 1.2 x teacher; crashes <= teacher + 1 pp; old test <= 1.05 x MLP #2;
  stationary-marker test within 5 pp).
- **Findings:**
  - The crashes on the new test are all `crash_wall`, on the same episodes for every controller. They are stationary
    jump targets (FlyToTask allows them 0.5 m from a wall) plus height-scaled flow drift: one drone at 2.7 m was 0.4 m
    off its estimate. That is a sensor effect, not the policy. Mission control keeps markers 0.8 m from walls.
  - Stationary holds drop from 98.5 % to 88 % with targets up to 3.5 m, because ToF noise grows above 2.5 m (sigma
    ~5 cm at 3.5 m). This is equal for all controllers.
  - MLP #2 with its 0.5 m/s input clamp lifted already tracks 1 m/s markers at 4.88 cm (warm-start round -1). The main
    real gain of MLP 2.5 is a trained, metadata-declared envelope.
- **Mission control:** limits now come from the policy file's metadata (ui/live.py policy_info):
  - max_target_speed, capped at HARD_MAX_TARGET_SPEED 1.0;
  - z_range, capped at HARD_Z_MAX 3.5;
  - max_target_accel; policies without these keys keep MLP #2's values.
  - MLP 2.5: `--policy models/track25/student.npz` -> 1.0 m/s, 0.3-3.5 m, 2.5 m/s^2.
  - The fence top must be >= 3.8 m to use 3.5 m targets (target margin 0.3 m).
  - A figure-8 at 1 m/s needs size >= 3.8 m (9.58 v^2 / 2.5); a circle needs >= 0.8 m.
- **Not tested on the real drone.** Above ~2 m the real Flow deck's drift and the 1.71x over-read measured on this floor
  (2026-12-05 video fit) both grow with height.
