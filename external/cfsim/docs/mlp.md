# Fly-to-marker MLP: expert → BC → DAgger → evaluation

*impl-pipeline, 2026-12-04; fix round after the independent audit (docs/audit-ml.md) by fix-sim-ml, 2026-12-04.
Spec and pre-registered criteria: `plan-mlp.md` (its "Amendments (post-hoc)" section lists everything added after
results: A1–A4). This file: how to run, results against the criteria (PASS/FAIL), analysis. Cross-sim results
(criterion 5) are in the section "Cross-sim" below (impl-xsim). The v0 results (before the audit fixes) are kept,
dated, below the current ones.*

## Summary (fix round, 2026-12-04: fixed sim, obs-v2 student `models/fly/student.npz`)
* **What changed since v0** (amendment A3): the battery bat_kp sampling bug is fixed and R_int capped (audit M5);
  the Flow-deck model gets a slow velocity-bias term with the OU noise rebalanced so the expected **30 s** hover
  drift is unchanged, and a wider yaw drift (audit M4). Both are ASSUMPTIONS until calibration flights C1/C2/C4/C5.
  The rebalance makes the estimate *less* noisy over 4–12 s (bias grows ∝ T, OU ∝ √T), so every full-condition number
  below moved because the sim's error model moved, not because a controller improved.
* **Expert:** **criterion 1 still FAILS**: 25.8 % true-position success (gate 95 %). The estimator floor is 30.9 %.
  With the estimator off the expert gets 99.8 % (A1(a) PASS). On its own estimate it now gets 98.5 % (A1(b) PASS;
  it was 91.0 % FAIL in v0, entirely because of the rebalanced OU noise). As in v0, **data were collected and
  criteria 2–4 measured against an expert that fails its pre-registered gate** (criterion 1).
* **Student:** obs spec **v2** (the 19 v1 features + the expert's 4 PID integral terms, computed on the laptop from
  the telemetry history; amendment A2, chosen on VALIDATION over v1: on-estimate 98.1 % vs 93.4 %). On the test
  seeds it **passes criteria 2–4** in the official and estimator-off conditions and **criterion 5**.
* **On-estimate gap (not pre-registered, diagnostic; audit M1):** student − expert = **+0.02 pp (95 % CI −0.04 to
  +0.10)**, episode-clustered paired bootstrap; true position +0.06 pp (−0.04, +0.16). The v0 student was −6.25 pp
  (−6.95, −5.57), which would have FAILED a 5 pp margin. The integrator features close that gap; the sim change
  alone does not (the v1 student on the fixed sim is still −4.7 pp on estimate on validation).

## Summary — v0 (2026-12-04, before the audit fixes; superseded, kept for the record)
* The expert is the firmware PID position controller (crazyflie-firmware 2026.08) running on the laptop, plus three
  documented fixes. In cfsim it gets **18.8 %** true-position success under default randomisation.
  **Criterion 1 FAILS.** The cause is the Flow-deck estimate, not the controller: only 24.5 % of segments have
  |estimate − truth| ≤ 0.10 m over the hold window. With the estimator error model off the expert gets
  **99.8 %**.
* The student is a 19→128→128→4 MLP, BC followed by 5 DAgger rounds, about 4 min on an M5 Max. It **passes
  criteria 2–4** in both the official condition and the estimator-off diagnostic, *but* (added by fix-sim-ml after
  the audit, M1) against an expert that FAILED its own gate (criterion 1 and A1(b)), and on its own estimate it was
  **−6.25 pp (95 % CI −6.95 to −5.57)** behind the expert, which would FAIL a 5 pp margin: the true-position PASS is
  mostly the estimator floor. It is not a student that matches the expert. It also passes criterion 5
  (impl-xsim harness: 100 % in Crazyflow and gpd-dyn).
* There is still a measurable copying gap on the drone's **own estimate**: 84.8 % vs the expert's 91.0 %, worst at
  1.3–2.0 m height. With the estimator off the student gets 99.5 % vs 99.8 %.

## How to run
```
# tests (task, runtime, plus the existing suite)
.venv/bin/python -m pytest -q
# whole pipeline (2026-12-04 fix round: one run per obs spec, ~6 min each, can run in parallel):
#   round 0 = --n0 x --batches0 expert episodes (default 4096 x 2, seeds 1000/1001), BC, then 5 DAgger rounds of
#   --n x --batches episodes (default 4096 x 1), validation (seed 3000) each round -> <dir>/, best round -> <dir>/student.npz
.venv/bin/python -m train.collect --n 4096 --batches 2 --seed0 1000 --out models/fly/v1/data/data_r0.npz
ln -f models/fly/v1/data/data_r0.npz models/fly/v2/data/data_r0.npz         # round-0 data holds v1 + v2 features
.venv/bin/python -m train.dagger --rounds 5 --obs-version 1 --dir models/fly/v1
.venv/bin/python -m train.dagger --rounds 5 --obs-version 2 --dir models/fly/v2
cp models/fly/v2/student.npz models/fly/student.npz                          # the v1/v2 choice (A2) is on validation
#   train.dagger REUSES data/data_r*.npz and round0.npz already in --dir and prints "reusing ..."; delete them or use
#   a fresh --dir to regenerate. Pieces (reproduce round0.npz exactly; note --epochs 30, the bc CLI default is 12):
#   .venv/bin/python -m train.bc --data models/fly/v2/data/data_r0.npz --out models/fly/v2/round0.npz --epochs 30 --obs-version 2
# held-out evaluation, expert + student, full and estimator-off conditions (~2 min); also prints the paired
# student - expert gaps (true / on estimate) with episode-clustered 95 % CIs
.venv/bin/python -m train.eval --student models/fly/student.npz
# Flow-deck drift budget of the current estimator model (analytic + Monte-Carlo hover)
.venv/bin/python -m train.flow_drift
# cross-sim criterion 5 (impl-xsim harness; pre-registered last-1.0-s rule) and the fresh 128-case check
.venv/bin/python -m compare.xsim --policy models/fly/student.npz
.venv/bin/python -m compare.xsim --policy models/fly/student.npz --n-cases 128 --case-seed 777 --noise 1 --delay 2 \
    --sims cfsim,cfsim-nominal,crazyflow,gpd-dyn --out compare/out/xsim/fresh128_seed777
```
Using a policy anywhere (other simulators, the real drone) needs only `runtime/`, which is numpy-only:
```python
from runtime.mlp import MLPPolicy          # or runtime.expert.PositionExpert(n)
pol = MLPPolicy.load("models/fly/student.npz"); pol.reset()
roll, pitch, yawrate, thrust = pol.act(log, target)[0]   # log: (1, 13) cflib log values, target: (1, 3) takeoff frame
# cf.commander.send_setpoint(roll, pitch, yawrate, int(thrust)) at 100 Hz; send (0, 0, 0, 0) once first (unlock)
```

| file | content |
|---|---|
| `runtime/obs.py` | `build_obs(log, target, last_action, obs_version=1, integ=None)` → 19 features (spec v1) or 23 (spec v2: + `INTEG_FEATURES`), action normalisation (±20°, ±90°/s, 37500 ± 22500) |
| `runtime/expert.py` | `PositionExpert`: port of `position_controller_pid.c` + `pid.c` at 2026.08 (source lines cited); `FIRMWARE_GAINS` (pure firmware) and `DEFAULT_GAINS` (with the fixes below) |
| `runtime/mlp.py` | `MLPPolicy.load(npz)`: numpy inference, keeps its last action (and, for v2, a shadow `PositionExpert` for the integral features); `.metadata` (deploy contract, `{}` for pre-2026-12-04 files), `weights_hash` |
| `cfsim/task.py` | `FlyToTask` (episodes, targets, per-segment metrics, diagnostics), `summarize` |
| `cfsim/env.py` | additive: `spawn="mixed"` + `spawn_air_frac`, `env.spawned_air` |
| `train/rollout.py`, `collect.py`, `bc.py`, `dagger.py`, `eval.py` | pipeline |
| `models/fly/student.npz` | the selected student (= `models/fly/v2/round4.npz`, obs v2, with `metadata_json`) |
| `models/fly/v1/`, `models/fly/v2/` | fix-round DAgger runs per obs spec: `round*.npz`, `student.npz` (best round), `log.json` (incl. per-round val MSE), `dagger_stdout.txt`; `data/` (training data, ~2 GB each, the round-0 file is hard-linked; reproducible from the seeds, safe to delete) |
| `models/fly/eval/{expert,student}_{full,no_est}.npz`, `results.json`, `models/fly/eval_stdout.txt` | per-target-segment and per-episode metrics on the test seeds; criteria; paired gap CIs |
| `models/fly/student_v0_20261204.npz`, `models/fly/v0_20261204/` | v0 (pre-audit) student, rounds, log, eval and data, kept for the record (v0 files have no metadata) |
| `train/flow_drift.py` | Flow-deck drift budget (analytic + Monte-Carlo) of the current estimator model |

### Task and metric definitions (`cfsim/task.py`)
Each episode is 12 s: 3 blocks of 4 s at 100 Hz. Half the drones spawn on the floor and half in the air (z 0.5–2.0 m),
with a random heading. Spawn x, y is ≥ 0.5 m from the walls. Each episode has K ∈ {1, 2, 3} distinct targets, and the
target can only change at t = 4 s or 8 s; K = 2 picks one of the two boundaries at random. A **target segment** is a
maximal stretch with a constant target, so it lasts 4, 8 or 12 s. This is my reading of "1–3 targets, switching every
4 s"; it also tests holding, because a single target is held for 12 s.

Target placement:
* Targets are uniform over the room minus 0.5 m in x, y and z ∈ [0.3, 2.0] m (takeoff frame).
* Each target is ≤ 2.5 m from the previous one. This also applies to the first target, measured from the spawn point.

Success, crash rate and the other metrics:
* **Success:** the TRUE position (takeoff frame) is within 0.10 m of the target at every step of the last 1.0 s of
  the segment, and there was no crash or lock.
* **Crash rate:** a crash or lock fails the current segment and all later segments of that episode. Crash rate =
  share of episodes with a crash or supervisor lock.
* **Hover RMS:** RMS true distance over the last 1.5 s of each segment; the per-segment median is reported.
* **Time to target:** first entry within 0.10 m, counted from the segment start; the median over segments that
  entered is reported.
* **Max tilt** is the true tilt. **Thrust saturation** is the share of steps with thrust ≥ 60000 (the 2026.08 cap).

Diagnostics only, not criteria:
* Success measured on the drone's own estimate.
* The estimator floor: |est − truth| ≤ 0.10 m over the whole hold window.
* Success at 0.25 m.

### Seeds
| use | seeds |
|---|---|
| expert data | 1000, 1001 (2 × 4096 episodes) |
| DAgger round r | 2000 + 100 r (4096 episodes) |
| validation, used for round selection | 3000 (2048 episodes) |
| **test** | **900001–900004** (4 × 1024 = 4096 episodes, 8125 segments), never used for training or selection |
| cross-sim case lists | 20261204 (64 cases, criterion 5); 777 (128 cases, fresh check, audit m2) |
| Flow-deck drift Monte-Carlo (`train/flow_drift.py`) | 4242 |

## The expert (`runtime/expert.py`)
This is a port of `positionController` / `velocityController` (position_controller_pid.c L193–267) with `pidUpdate`
(pid.c L58–145) and the 2026.08 defaults (platform_defaults_cf2.h L132–175).

The cascade:
* **Position PID:** body-yaw frame, kp 2 (z: ki 0.5). Its output is a velocity setpoint, limited to |v| ≤ 1.1 m/s.
* **Velocity PID:** kp 25 (z: ki 15), with xy ki 1. It outputs pitch = −PID(vx) and roll = −PID(vy) in the legacy
  frame, limited to 20°.
* **Thrust:** PID·1000 + thrustBase, with a minimum of 20000. The 2026.08 RPYT cap of 60000 is applied on top.

The controller runs at 100 Hz on the received telemetry, so it sees the radio latency just as a student would.
Output signs follow cflib: cflib pitch = +PID(vx), which means nose down and moving forward.

**Thrust units.** Inside the firmware, the position controller writes `actuatorThrust`. That is the same variable
the RPYT path fills from `setpoint->thrust` (controller_pid.c L115–123). So the controller's thrust is the
send_setpoint u16 on the same firmware, and no rescaling is needed. On 2026.08 hover is about 41 000 at 30.6 g.

**Fixes (expert gate).** These three are the changes to the firmware controller's *gains and logic*. The pure firmware
values are still available as `FIRMWARE_GAINS`. They are not the only differences from running the firmware
position controller onboard (corrected 2026-12-04, audit-ml m3); the complete list also includes:
* the laptop yaw P loop (below), which is not part of the firmware position controller;
* the 60000 RPYT cap: the onboard position controller writes `actuatorThrust` uncapped up to 65535
  (`position_controller_pid.c` L266); the cap applies here only because the output goes through send_setpoint;
* the controller runs on the laptop on **delayed radio telemetry** (cflib log, ~12 ms median sample age in cfsim,
  p95 ~20 ms) instead of the onboard 100 Hz estimate.

| # | change | why | evidence (cfsim, 512 eps) |
|---|---|---|---|
| 1 | takeoff guard: below z_est 0.15 m the xy setpoint is the current xy (vertical takeoff, like the high-level commander's takeoff) | the full xy error tilts the drone up to 20° while it is still on the floor; the attitude and rate integrators wind up against the floor and the drone flips on lift-off | episode crash rate 21 % → 0 % (all floor crashes at takeoff; extras "none", half the drones floor-spawned) |
| 2 | `thrust_base` 36000 → 41000 | L56 documents thrustBase as "approximate throttle needed when in perfect hover"; hover on 2026.08 is 40 985 | together with 3: |
| 3 | integral limits pos-z 0.2, vz 0.5 (`pidSetIntegralLimit`; default 5000 = none) | with step targets (the firmware expects smooth high-level-commander trajectories) the z integrators wind up: 0.1–0.4 m z overshoot that is still there after 4 s | estimator off: 78 % → 100 % success |

Yaw is a laptop addition: P 3 /s on the estimated yaw, |yawrate| ≤ 90°/s, yaw target 0 in the takeoff frame.

**Constants justified only by the sim (audit-ml m6).** `thrust_base` 41000 is cfsim's own nominal hover
(`hover_thrust_u16`), and the vz integral limit 0.5 (±7500 u16) is sized for cfsim's mass and battery spread: both are
circular until measured. **Before the first student flight**, compare the hover thrust and its spread measured in
calibration flight C4 with 41000 ± 7500 (day-1 order, docs/deploy.md). cfsim also does not quantise telemetry
(stateEstimateZ is int16 mm, the compressed attitude/gyro are FP16) and `pm.vbat` is the instantaneous terminal
voltage (no firmware filtering); both are far below the estimator noise floor.
impl-xsim confirmed the fixes in the other sims: the expert gets 100 % in Crazyflow and gpd at both masses. With
firmware gains it got 84–94 %, and those failures were the same z overshoot.

## Results — fix round (2026-12-04; fixed sim, obs-v2 student; held-out test seeds 900001–900004, 4096 episodes, 8125 segments)
Same seeds, same task, same pre-registered criteria as v0; only the sim's battery/Flow-deck models changed
(amendment A3) and the student uses obs v2 (A2). `models/fly/eval/results.json`, `models/fly/eval_stdout.txt`.

### Official condition (extras "default", randomisation on, 2 drones per dongle)
| criterion | expert | student | threshold | result | v0 (expert / student → result) |
|---|---|---|---|---|---|
| 1. expert success ≥ 95 % | **25.8 %** | – | 95 % | **FAIL** | 18.8 % → FAIL |
| 2. student success ≥ expert − 5 pp | 25.8 % | 25.9 % | ≥ 20.8 % | PASS | 18.8 / 16.5 % → PASS |
| 3. student crash rate ≤ expert + 1 pp | 0.12 % | 0.12 % | ≤ 1.12 % | PASS | 0.32 / 0.34 % → PASS |
| 4a. student hover RMS ≤ 1.5 × expert | 0.1365 m | 0.1365 m | ≤ 0.205 m | PASS | 0.159 / 0.159 m → PASS |
| 4b. student median time-to-target ≤ 1.2 × expert | 1.82 s | 1.82 s | ≤ 2.18 s | PASS | 1.85 / 1.85 s → PASS |
| 5. cross-sim (pre-registered last-1-s rule, see "Cross-sim") | 100 % (crazyflow, gpd-dyn, both masses) | 100 % | ≥ 90 % | PASS | 100 / 100 % → PASS |
| *not pre-registered, diagnostic:* student − expert success **on own estimate**, paired, episode-clustered 95 % CI (a 5 pp margin here would be −5 pp) | 98.50 % | 98.52 % | (diagnostic) | **+0.02 pp (−0.04, +0.10)** | 91.0 / 84.8 %: −6.25 pp (−6.95, −5.57), would FAIL a 5 pp margin |
| *diagnostic:* student − expert, true position, same CI | | | | +0.06 pp (−0.04, +0.16) | −2.25 pp (−2.74, −1.78) |

Criteria 2–4 are measured against an expert that FAILS criterion 1 (its pre-registered gate; see A1 in plan-mlp.md).

| metric (official condition) | expert | student |
|---|---|---|
| success @ 0.10 m (true) | 25.8 % | 25.9 % |
| *diag:* success @ 0.25 m (true) | 74.9 % | 75.0 % |
| *diag:* success on own estimate @ 0.10 m (A1(b) gate 95 %: **PASS**, v0 91.0 % FAIL) | 98.5 % | 98.5 % |
| *diag:* estimator floor (|est − truth| ≤ 0.10 m over the hold window) | 30.9 % | 30.9 % |
| *diag:* median |est − truth| over the hold window | 0.129 m | 0.129 m |
| crash (episodes) / crash (segments); causes | 0.12 % / 0.06 %; 5 wall | 0.12 % / 0.06 %; 5 wall |
| hover RMS median (all) / successful segments | 0.137 / 0.062 m | 0.137 / 0.062 m |
| median time-to-target; share reached | 1.82 s; 71.7 % | 1.82 s; 71.7 % |
| max tilt median / p99 | 23.8° / 29.2° | 23.7° / 29.1° |
| thrust ≥ 60000 / ≤ 20000 share of steps | 3.0 % / 0.9 % | 2.8 % / 0.4 % |
| success floor-spawn / air-spawn episodes | 27.2 / 24.4 % | 27.4 / 24.4 % |
| success first / later segments | 33.8 / 17.7 % | 33.9 / 17.8 % |
| clustered-bootstrap ratios student/expert: hover RMS median, time-to-target median | | ×1.000 (0.996, 1.005), ×1.001 (0.994, 1.009) |

### Diagnostic condition: estimator error model off (everything else as above)
| criterion (same definitions) | expert | student | threshold | result | v0 |
|---|---|---|---|---|---|
| A1(a) expert success ≥ 95 % (*not* criterion 1) | 99.83 % | – | 95 % | PASS | 99.8 % PASS |
| 2. student ≥ expert − 5 pp | 99.83 % | 99.82 % | ≥ 94.8 % | PASS | 99.8 / 99.5 % PASS |
| 3. crash ≤ expert + 1 pp | 0 % | 0 % | ≤ 1 % | PASS | PASS |
| 4a. hover RMS ≤ 1.5 × expert | 0.0227 m | 0.0228 m | ≤ 0.0341 m | PASS | 0.0220 / 0.0259 m PASS |
| 4b. time-to-target ≤ 1.2 × expert | 1.72 s | 1.73 s | ≤ 2.06 s | PASS | PASS |
| *diag:* paired success difference, 95 % CI | | | | −0.01 pp (−0.04, 0.00) | −0.30 pp (−0.43, −0.17) |

### By target height (official condition, test seeds)
| target z | n | true success exp / stu | on-estimate exp / stu | v0 on-estimate exp / stu |
|---|---|---|---|---|
| 0.3–0.8 m | 2414 | 41.8 / 42.2 % | 99.3 / 99.3 % | 98.9 / 96.8 % |
| 0.8–1.3 m | 2581 | 25.6 / 25.6 % | 99.7 / 99.7 % | 96.8 / 91.8 % |
| 1.3–1.7 m | 1846 | 17.0 / 16.8 % | 98.7 / 98.8 % | 86.5 / 76.0 % |
| 1.7–2.0 m | 1284 | 8.8 / 8.8 % | 94.4 / 94.4 % | 70.9 / 60.8 % |

By segment length (4 / 8 / 12 s), on-estimate success is 98.1 / 99.2 / 99.3 % for both.

### v1 vs v2 on VALIDATION (seed 3000, 2048 episodes; the A2 selection, made before any test-seed run)
| | full: success | full: on own estimate | estimator off: success | estimator off: hover RMS | picked round |
|---|---|---|---|---|---|
| expert | 25.0 % | 98.14 % | 99.85 % | 0.0224 m | – |
| v1 student (19 features) | 22.5 % | 93.40 % | 99.66 % | 0.0256 m | 5 (of 5) |
| **v2 student (23 features)** | 25.2 % | **98.11 %** | 99.85 % | 0.0225 m | 4 (early stop: ≥ expert in both conditions) |

A2 rule: v2 on-estimate 98.11 % > v1 93.40 %, and v2 estimator-off 99.85 % is not lower than v1's 99.66 % → **v2**.
Only the v2 student was evaluated on the test seeds.

### DAgger rounds, fix round (validation seed 3000; `models/fly/v{1,2}/log.json`). Thrust RMS = validation fit of the thrust label
| round | v1: full success / on-est. | v1: est. off success | v1: thrust RMS | v2: full success / on-est. | v2: est. off success | v2: thrust RMS |
|---|---|---|---|---|---|---|
| 0 (BC, 4.9 M rows) | 4.3 / 22.7 % | 37.9 % | 294 u16 | 25.2 / 98.2 % | 99.85 % | 127 u16 |
| 1 | 18.6 / 84.6 % | 96.2 % | 3071 | 24.9 / 98.1 % | 99.85 % | 142 |
| 2 | 18.8 / 80.2 % | 96.3 % | 3943 | 25.0 / 98.2 % | 99.83 % | 126 |
| 3 | 21.6 / 92.5 % | 99.58 % | 4423 | 25.0 / 98.1 % | 99.83 % | 116 |
| 4 | 22.2 / 92.6 % | 99.63 % | 4691 | 25.2 / 98.1 % | 99.85 % | 109 |
| 5 | 22.5 / 93.4 % | 99.66 % | 4876 | – (stopped) | – | – |

v0 thrust-label fit for comparison (audit m5): 293 → 3100 → 4055 → 4463 → 4651 → 4879 u16 (rounds 0–5). For the
memoryless v1 net the thrust fit degrades every round, because on the states the student visits the expert's thrust
depends on its vz integrator (up to ±7500 u16), which v1 cannot see. With the integral terms as inputs (v2) the
thrust label is a near-deterministic function of the input: the fit stays at 110–140 u16, plain BC already matches
the expert (99.85 % estimator-off, 98.2 % on estimate), and DAgger adds little.

### Fix-round analysis
* **Why criterion 1 still fails.** The estimator floor (30.9 % of segments with |est − truth| ≤ 0.10 m over the hold
  window) caps true-position success; median hold-window |est − truth| is 0.129 m. The floor is path-dependent (σ
  scales with the true height, the scale error with distance flown), so it is not a hard bound for every controller,
  but a controller that acts only on the estimate cannot correct an error it cannot observe.
* **Why the numbers moved from v0.** Over a 4 s segment the rebalanced model drifts about 27 % less (per-axis population
  rms 3.6 vs 4.9 cm at 0.5 m, 14.4 vs 19.6 cm at 2 m; `train/flow_drift.py`), and the OU velocity jitter that made
  the expert fail A1(b) at height is 0.64× smaller. That is an ASSUMPTION about the *shape* of the Flow-deck error
  (how much is slow bias versus fast noise), chosen to keep the 30 s total. The real split is unknown until C1 is
  flown at two durations (10 s and 30 s) and the drift fit includes a bias term (fix-calib, audit M3). If the
  real error is mostly fast noise, the v0 numbers are the better guide; if mostly bias, these.
* **Student vs expert.** On the drone's own estimate the v2 student is indistinguishable from the expert at every
  height (paired CI ±0.1 pp). It inherits the expert's integrators exactly (same PID update on the same telemetry
  and targets), so it is a smooth function approximator of the full expert, including its windup behaviour. It uses
  the thrust cap slightly less (2.8 vs 3.0 %) and the 20000 floor half as often.

**Worries (fix round).**
1. Every truth-based number still depends on the Flow-deck model, now including an assumed bias/noise split. Treat
   truth-based success as provisional until C1/C2.
2. The v2 student depends on the laptop reproducing the expert's PID integrators from the same telemetry: if the
   real loop rate, gains, or reset timing differ from training (`metadata.cmd_hz`, `expert_gains`, `reset()` at the
   start of position control), its inputs are off-distribution. The deploy runner checks firmware and rate
   (plan-fixes.md "Shared interface").
3. Crash causes: 5 wall crashes per 4096 episodes for both policies, all from estimator drift near targets 0.5 m
   from a wall; keep a larger margin on the real drone.

## Results — v0 (2026-12-04, before the audit fixes; superseded, kept for the record; held-out test seeds 900001–900004, 4096 episodes, 8125 target segments)
*Files: `models/fly/v0_20261204/` (eval, log), `models/fly/student_v0_20261204.npz`. Sim: pre-fix battery and Flow-deck
models. The criteria-2–4 PASS below is against an expert that FAILED its gate, and the on-estimate gap (−6.25 pp,
95 % CI −6.95 to −5.57, episode-clustered; audit M1) would FAIL a 5 pp margin.*

### Official condition: `FlyToTask` defaults (extras "default", randomisation on, 2 drones per dongle)
| criterion | expert | student | threshold | result |
|---|---|---|---|---|
| 1. expert success ≥ 95 % | **18.8 %** | – | 95 % | **FAIL** |
| 2. student success ≥ expert − 5 pp | 18.8 % | 16.5 % | ≥ 13.8 % | PASS |
| 3. student crash rate ≤ expert + 1 pp | 0.32 % | 0.34 % | ≤ 1.32 % | PASS |
| 4a. student hover RMS ≤ 1.5 × expert | 0.159 m | 0.159 m | ≤ 0.239 m | PASS |
| 4b. student median time-to-target ≤ 1.2 × expert | 1.85 s | 1.85 s | ≤ 2.22 s | PASS |
| 5. cross-sim (impl-xsim, `compare/out/xsim/v0_20261204/results.md`; harness "any 1-s run" rule) | 100 % (crazyflow, gpd-dyn) | 100 % | ≥ 90 % | PASS |
| *diag (audit M1, added later):* on-estimate gap, paired, episode-clustered 95 % CI | 91.0 % | 84.8 % | would be −5 pp | −6.25 pp (−6.95, −5.57): would FAIL |

| metric (official condition) | expert | student |
|---|---|---|
| success @ 0.10 m (true) | 18.8 % | 16.5 % |
| *diag:* success @ 0.25 m (true) | 65.8 % | 65.6 % |
| *diag:* success on own estimate @ 0.10 m | 91.0 % | 84.8 % |
| *diag:* estimator floor (|est − truth| ≤ 0.10 m over the hold window) | 24.5 % | 24.6 % |
| *diag:* median |est − truth| over the hold window | 0.150 m | 0.149 m |
| crash (episodes) / crash (segments) | 0.32 % / 0.18 % | 0.34 % / 0.22 % |
| crash causes (episodes, of 4096) | 12 wall, 1 floor | 12 wall, 2 floor |
| hover RMS median (all) / successful segments | 0.159 / 0.064 m | 0.159 / 0.063 m |
| median time-to-target; share reached | 1.85 s; 68.3 % | 1.85 s; 68.8 % |
| max tilt median / p99 | 23.8° / 29.2° | 23.6° / 29.1° |
| thrust ≥ 60000 / ≤ 20000 share of steps | 3.4 % / 0.8 % | 1.8 % / 0.3 % |
| success floor-spawn / air-spawn episodes | 20.2 / 17.3 % | 18.9 / 13.9 % |
| success first / later segments | 23.4 / 14.0 % | 20.8 / 12.1 % |
| paired difference student − expert (per segment) | | −2.25 ± 0.23 pp (true); −6.25 ± 0.32 pp (on estimate) |

### Diagnostic condition: estimator error model off (everything else as above). Separates copying error from sensor drift
| criterion (same definitions) | expert | student | threshold | result |
|---|---|---|---|---|
| A1(a) expert success ≥ 95 % (amendment A1(a), *not* criterion 1) | 99.8 % | – | 95 % | PASS |
| 2. student ≥ expert − 5 pp | 99.8 % | 99.5 % | ≥ 94.8 % | PASS |
| 3. crash ≤ expert + 1 pp | 0 % | 0 % | ≤ 1 % | PASS |
| 4a. hover RMS ≤ 1.5 × expert | 0.0220 m | 0.0259 m | ≤ 0.0330 m | PASS |
| 4b. time-to-target ≤ 1.2 × expert | 1.72 s | 1.72 s | ≤ 2.06 s | PASS |

### Amendment A1 (post-hoc, 2026-12-04, orchestrator): supplementary expert gate, does NOT replace criterion 1
Criterion 1 measures true position against a 0.10 m threshold. That threshold is below the error floor of the
Flow-deck estimate in cfsim: a controller that tracked its estimate perfectly would succeed on only about 24 % of
segments. So criterion 1 measures sensor drift, and the real firmware position controller would fail it too.
Criterion 1 stays as written and is a FAIL. A1 adds two gates on the expert:

| gate | value | threshold | result |
|---|---|---|---|
| A1(a) true-position success, extras "default" minus the estimator (perfect estimate) | 99.8 % | ≥ 95 % | PASS |
| A1(b) success relative to its own estimate, full extras | 91.0 % | ≥ 95 % | **FAIL** |

### Per-segment breakdown by target height (test seeds; files `models/fly/eval/*.npz`, aligned by episode/segment)
| target z | n | true success exp / stu | on-estimate exp / stu | estimator floor | hover RMS exp / stu |
|---|---|---|---|---|---|
| 0.3–0.8 m | 2476 | 33.8 / 29.7 % | 98.9 / 96.8 % | 40.1 % | 0.117 / 0.118 m |
| 0.8–1.3 m | 2500 | 17.3 / 15.6 % | 96.8 / 91.8 % | 24.1 % | 0.153 / 0.154 m |
| 1.3–1.7 m | 1872 | 9.2 / 7.7 % | 86.5 / 76.0 % | 13.8 % | 0.198 / 0.199 m |
| 1.7–2.0 m | 1277 | 6.6 / 5.7 % | 70.9 / 60.8 % | 10.6 % | 0.209 / 0.210 m |

With the estimator off, every height bin is ≥ 99.2 % for both. By segment length (4 / 8 / 12 s), estimate-relative
success is 89.7 / 93.0 / 94.2 % (expert) and 83.8 / 86.0 / 87.1 % (student).

### DAgger rounds (validation seed 3000, 2048 episodes; `models/fly/v0_20261204/log.json`)
| round | rows | full: success / on-estimate | estimator off: success / hover RMS | thrust-label val RMS (audit m5) |
|---|---|---|---|---|
| expert | – | 17.7 / 89.9 % | 99.8 % / 0.022 m | – |
| 0 (BC) | 4.9 M | 2.2 / 16.3 % | 35.9 % / 0.094 m | 293 u16 |
| 1 | 7.4 M | 12.1 / 71.9 % | 95.1 % / 0.041 m | 3100 |
| 2 | 9.8 M | 13.3 / 72.1 % | 95.4 % / 0.034 m | 4055 |
| 3 | 12.3 M | 15.8 / 81.6 % | 99.1 % / 0.027 m | 4463 |
| 4 | 14.7 M | 16.0 / 82.9 % | 99.4 % / 0.026 m | 4651 |
| 5 (= student_v0_20261204.npz) | 17.2 M | 16.2 / 83.0 % | 99.6 % / 0.026 m | 4879 (≈ 12 % of hover) |

Training: each round trains a fresh net on the aggregate (AdamW 3e-3 → 5e-5 cosine, 30 epochs, batch 8192, MPS,
about 15–60 s). Plain BC flew badly, as in skysim: 36 % even with the estimator off. Its validation MSE was tiny
(roll RMS 0.45°, thrust RMS 290 u16), but small thrust and attitude offsets compound into a steady hold error
(0.094 m RMS) because the net cannot see the expert's integrator state. DAgger round 1 recovered most of it. The
early-stop rule (student ≥ expert on validation in both conditions) never triggered; round 5 was selected
(best on estimator-off validation success).

## Analysis — v0 (2026-12-04; wording corrected after the audit, m3)
**Criterion 1 fails because of the estimator model, not the controller.** cfsim's Flow-deck model builds up xy
position error in two ways:
* OU velocity noise σ 0.015–0.06 m/s, τ 0.2 s, multiplied by max(1, h/0.5). That is up to 4× at 2 m, which gives a
  dead-reckoning random walk of about 0.07 m per axis after 4 s at 1 m height.
* A flow-scale error s ~ N(0, 3 %) clipped at ±8 % (not "±3 %"), which gives 7.5 cm (1σ) over a 2.5 m move.

Over the hold window the median |est − truth| is 0.15 m, which is larger than the 0.10 m success radius. Everything
the policy sees comes from the estimate, which bounds what a controller acting on the estimate can reach at about the
estimator floor of 24 %. (Corrected after the audit, m3: the floor is path-dependent, not a hard bound for every
non-privileged controller: σ scales with the *true* height and the scale error with distance flown, so a controller
that flew its transits low or moved less would accumulate less drift.) The expert gets 18.8 % against that floor; with a perfect estimate it gets 99.8 %. The real firmware
position controller, flown with the Flow deck, would behave the same way. The criterion stays as written: FAIL.

**A1(b) also fails: 91 % success relative to the expert's own estimate.** I diagnosed this (2048 episodes,
seed 12345) before collecting data:
* The failures are not floor takeoffs (floor-spawn first segments 90.2 % vs air 93.6 %), not yaw, and not z:
  only 7 of 336 failures are z-dominated.
* They are xy failures at height. Estimate-relative success is 99.0 / 97.5 / 87.1 / 70.2 % for targets at
  0.3–0.8 / 0.8–1.3 / 1.3–1.7 / 1.7–2.0 m. 87 % of the failures have a target above 1.3 m.
* In failing segments the estimate itself moves 0.19 m (median span) during the last second, against 0.07 m in
  successful ones. That is the h/0.5-scaled velocity noise: at 2 m, σ_v reaches 0.06–0.24 m/s.
  The xy est−target RMS is 0.046/0.049 m (x/y) in failures vs 0.018 m in successes.
* Long moves cost a little at low height: 4-s segments with 2–2.6 m distance and target < 1.3 m get 95.7 %,
  against 99.5 % for < 1 m.

Gain changes do not fix it (seed 12345, 2048 eps): pos kp 3 → 82 %, vel kp 15 → 81 %, vel kp 35 → 93.2 %
(true success 17.4 vs 18.1 %), vel xy ki 3 → 91 %. So I kept the firmware gains. It is estimate jitter, not an
expert flaw.

**Student vs expert.** Criteria 2–4 pass in both conditions. With the estimator off the student is
essentially the expert: −0.3 ± 0.07 pp success, hover RMS 0.026 vs 0.022 m, the same time-to-target, no crashes.
It also uses the thrust cap half as often (1.8 vs 3.4 %) because tanh regression smooths the bang-bang
saturation. In the official condition the gap is −2.3 pp on true position, but −6.3 pp relative to its own
estimate, and that gap grows with height: −2 pp at 0.3–0.8 m, −10 pp at 1.7–2.0 m. At height the inputs are noisy
(estimate velocity jitter) and the expert's labels respond to that noise through its velocity integrator, which the
memoryless MLP cannot represent. The true-position gap is small only because the estimator error masks it. A
student that matches the expert more closely at height would need more DAgger data at height, the previous-action
history the plan already allows, or memory. skysim found that memory did not help there, but its failure mode was
different.

**Worries.**
1. Every truth-based number in the full condition depends on the Flow-deck error model. Its height multiplier
   max(1, h/0.5) and the N(0, 3 %) (clipped ±8 %) scale error are ASSUMPTIONS (research.md §4.4), calibrated only to "±10 cm after a 30 s
   hover". Calibrating them is the **top real-drone item**: hover 30 s at 0.5, 1.0 and 2.0 m, and fly a 2 m
   out-and-back, measuring drift with a tape or camera. That would tell us whether the 0.10 m target is achievable at
   all on the real Flow deck, and whether the height scaling is real.
2. All wall crashes (12 per 4096 episodes for both policies) come from estimator drift near targets 0.5 m from the
   wall. On the real drone, keep a larger margin.
3. Most of the 1.9 GB in `models/fly/data/` is round-0 data at stride 2. It can be regenerated from the seeds.
4. The student was selected on validation seed 3000, never on the test seeds. Its estimator-off success (99.5 %) is
   slightly below the expert's. The cross-sim results suggest it transfers (100 % in Crazyflow and gpd, where
   telemetry is exact), but those sims have no estimator, so they do not test the student's behaviour under
   estimate noise.

## Cross-sim

*impl-xsim, 2026-12-04. Pre-registered criterion 5 (plan-mlp.md): in Crazyflow `first_principles` and gpd `gpd-dyn`,
on the same case list with air spawn, student success ≥ that sim's expert success − 10 pp. The expert's own success
in each sim measures the sim gap, not the student.*

### What it does
A closed-loop harness flies any `runtime/` policy (`reset(mask=None)`, `act(log (N,13), target (N,3)) -> (N,4)`)
inside two independent reference simulators and in cfsim, with identical cases, log vector, crash and success
definitions:

```
.venv/bin/python -m compare.xsim --policy expert                         # expert baselines, all default sims
.venv/bin/python -m compare.xsim --policy models/fly/student.npz        # student + expert, criterion 5 table
   [--sims cfsim,cfsim-nominal,crazyflow,gpd-dyn,gpd-dmeas  (+ crazyflow-id, gpd-pyb)]
   [--mass matched,native] [--delay 1] [--noise 0] [--n-cases 64] [--reuse]
.venv/bin/python -m pytest -q tests/test_xsim.py                          # ~12 s
```
Outputs in `compare/out/xsim/`: `cases.json`, `traj_<policy>_<sim>_<mass>.npz` (true trajectory, the log vector the
policy saw, actions, targets, crash step/reason, meta), `results[_expert].json` and `.md`.

| file | role |
|---|---|
| `compare/xsim_cases.py` | deterministic case list: 64 cases (seed 20261204), 127 segments; spawn hovering at (0, 0, 1.0) m yaw 0; 1–3 targets (balanced), x, y = start ± 1.5 m, z ∈ [0.3, 2.0] m, successive distance ≤ 2.5 m, 4 s per target |
| `refs/closed_loop_common.py` | NumPy-only shared part: log vector, telemetry delay/noise, crash detector, policy loader (by file path from `runtime/`), segment metrics |
| `refs/crazyflow/closed_loop.py` | Crazyflow venv; all cases as parallel worlds; RK4 1 kHz, attitude controller 500 Hz, policy 100 Hz |
| `refs/gpd/closed_loop.py` | gpd venv; one drone per process (pycffirmware keeps PID state in C globals), cases spread over 8 worker processes; reuses `Firmware` from `refs/gpd/run.py` |
| `compare/xsim.py` | driver: runs cfsim in-process and the references as subprocesses, metrics, table, criterion 5 |

**Log vector** (= `CFEnv` obs, `cfsim/state.py` OBS_FIELDS): true position/velocity in the takeoff frame (sim world,
since every case starts at (0, 0, z0) yaw 0; gpd-pyb subtracts its 12.5 mm resting CoM height), roll/pitch/yaw in deg
with the legacy pitch sign (log pitch = −θ), gyro deg/s body FLU (Crazyflow: true body rate; gpd: the firmware's
lpf2p-filtered gyro, which is what the CF logs), `pm.vbat` = 3.8 V constant (no battery model in either reference).
Default link: one 10 ms telemetry delay, no noise (`--noise 1` = σ 5 mm / 0.02 m/s / 0.5° / 2 °/s / 0.01 V).
**Setpoints** are applied with the same cflib semantics as the open-loop adapters (`run.py`): +pitch = nose down,
+roll = right side down, +yawrate = clockwise, firmware 2026.08 legacy thrust decode (< 1000 → 0, cap 60000).
`tests/test_xsim.py` checks these signs in every sim (+pitch → +x and log pitch < 0, +roll → −y and log roll > 0,
+yawrate → yaw < 0).
**Crash** (all sims, on truth): tilt > 80°, CoM within 10 mm of its resting height at > 0.5 m/s or > 45° tilt
("floor"; slower = "landed", also ends the case), outside a 6 × 6 × 3 m room centred on the start, non-finite
state; cfsim additionally ends a case on its own crash/lock status. A crash fails its segment and all later ones.
**Success** per segment (since 2026-12-04, amendment A4 / audit m1): true 3-D distance ≤ 0.10 m on **every one of the
last 100 samples (1.0 s) of the 4 s segment**, no crash, which is the pre-registered rule. Until 2026-12-04 the harness
counted ≥ 100 consecutive samples *anywhere* inside the segment; that rule is still reported as `success_any_pct`
(in brackets in the tables) and was NOT flagged as a deviation in the v0 results below. Also: success on the *estimate the policy saw* (separates estimator drift from control), crash % of cases,
median time-to-target (first entry), hover RMS (last 1.5 s of each segment), median max tilt, share of thrust ≥ cap.

### What each sim tests (be honest about it)
| sim | physics | onboard controller | what a transfer result means |
|---|---|---|---|
| `crazyflow` | Crazyflow 0.4.0 `first_principles` cf2x_P250 (identified 2.1+ thrust/torque curves, rotor lag, drag, prop inertia), RK4 1 kHz, no ground effect | **Crazyflow's Mellinger attitude controller, not the firmware PID** | physics transfer **plus** a change of the attitude/rate controller underneath the policy |
| `crazyflow-id` (extra) | identified closed-loop `so_rpy_rotor_drag` (fitted on real CF flights) | implicit in the fit | response of a real CF's closed attitude loop (yaw model cannot track an integrated yaw rate well, validation.md) |
| `gpd-dyn` | gym-pybullet-drones DYN explicit Euler, cf2x URDF, **instant motors**, g = 9.8, km/kf 3.6× ours | **real firmware `controllerPid` C code** (pycffirmware, 2021 fork, D on error) at 1 kHz/500 Hz on ground truth | same controller as the drone, different physics; the decode/mixer/battery compensation are our Python re-implementations (docs/validation.md §1.1) |
| `gpd-dmeas` (diagnostic) | as gpd-dyn | controllerPid patched to derivative on measurement (current firmware) | isolates the 2021-fork D-term difference |
| `gpd-pyb` (extra) | pybullet integrator + floor contact | as gpd-dyn | |
| `cfsim-nominal` | cfsim, `randomize=False, extras="none"` (perfect estimate, no radio model) + harness delay | cfsim firmware port | the training sim without randomisation |
| `cfsim` | cfsim default randomisation, `drones_on_dongle=2` (its own radio/estimator model, no harness delay) | cfsim firmware port | the training distribution |

`--mass matched` overrides the reference drone mass to 30.6 g (cfsim nominal); `native` keeps Crazyflow 31.8 g /
gpd 27 g. Only the mass is overridden (inertia, arm, motor constants stay native). cfsim runs once and its row
appears for both. Criterion 5 is evaluated per mass mode and passes only if **all** rows (2 sims × 2 masses) pass.
In cfsim the spawn is moved after `reset()` to exactly (0, 0, 1.0 + z_rest), yaw 0, by rebuilding the rows with
`cfsim.core.init_state` exactly as `CFEnv._reset` does for an air spawn (no cfsim code changed).

### Results — fix round (2026-12-04, obs-v2 student, fixed sim, pre-registered last-1.0-s rule)
`.venv/bin/python -m compare.xsim --policy models/fly/student.npz` → `compare/out/xsim/results.md`: original 64-case
list (seed 20261204, 127 segments), delay 10 ms, no noise. Success % with the "any 1-s run" rule in brackets; 95 %
Clopper-Pearson interval over segments (127/127 → lower bound 97.1 %).

| sim | mass | expert success % (any) | student success % (any) | student 95 % CI | on estimate exp / stu % | crash % | hover RMS m exp / stu |
|---|---|---|---|---|---|---|---|
| cfsim (default randomisation) | — | 36.2 (51.2) | 37.0 (50.4) | 28.6–46.0 | 98.4 / 98.4 | 0 / 0 | 0.138 / 0.138 |
| cfsim-nominal | — | 100 (100) | 100 (100) | 97.1–100 | 100 / 100 | 0 / 0 | 0.028 / 0.028 |
| crazyflow | matched / native | 100 / 100 | 100 / 100 | 97.1–100 | 100 / 100 | 0 / 0 | 0.029 / 0.029 |
| gpd-dyn | matched / native | 100 / 100 | 100 / 100 | 97.1–100 | 100 / 100 | 0 / 0 | 0.027–0.028 |
| gpd-dmeas | matched / native | 100 / 100 | 100 / 100 | 97.1–100 | 100 / 100 | 0 / 0 | 0.026–0.027 |

**Criterion 5: PASS** (4/4 rows: student 100 % ≥ expert 100 % − 10 pp in crazyflow and gpd-dyn at both masses).

**Fresh case list (audit m2: the expert's anti-windup fix was tuned on the original 64 cases).** `--n-cases 128
--case-seed 777 --noise 1 --delay 2` (telemetry noise ×1, 20 ms delay; `compare/out/xsim/fresh128_seed777/`),
255 segments:

| sim | mass | expert success % (any) | student success % (any) | 95 % CI (both) |
|---|---|---|---|---|
| cfsim (default randomisation) | — | 35.7 (47.8) | 35.3 (47.5) | student 29.4–41.5 |
| cfsim-nominal | — | 100 (100) | 100 (100) | 98.6–100 |
| crazyflow | matched / native | 100 / 100 | 100 / 100 | 98.6–100 |
| gpd-dyn | matched / native | 100 / 100 | 100 / 100 | 98.6–100 |

Criterion 5 replicates on the fresh list (4/4 PASS). Resolution: 255/255 has a 95 % lower bound of 98.6 %, so the
test discriminates at its 10 pp margin but cannot resolve differences below about 1.5–3 pp. The references are fed
truth with vbat fixed at 3.8 V, so they test neither estimate-noise robustness nor battery sag.

**v0 re-scored (audit, `audit/ml_xsim_recheck.py`) with the pre-registered rule:** every reference row stays at
100 % for both v0 policies (criterion 5 unchanged), the cfsim row falls from 30.7 → 18.1 % (expert) and 26.0 → 15.0 %
(student). The audit's fresh 128-case run of v0 (`audit/ml_xsim_fresh.py`) also gave 255/255 in every reference row.

### Results: expert — v0 (2026-12-04, harness "any 1-s run" rule; `compare/out/xsim/v0_20261204/`; `runtime/expert.py` with the anti-windup defaults: thrust_base 41000, i-limits pos-z 0.2 / vz 0.5)
64 cases / 127 segments, delay 1 step, no noise (`compare/out/xsim/results_expert.md`):

| sim | mass | success % | success on estimate % | crash % | median time-to-target s | hover RMS m |
|---|---|---|---|---|---|---|
| cfsim (default randomisation) | — | 30.7 | 92.9 | 0.0 | 1.42 | 0.176 |
| cfsim-nominal | — | 100.0 | 100.0 | 0.0 | 1.30 | 0.028 |
| crazyflow | matched / native | 100.0 / 100.0 | 100 / 100 | 0 / 0 | 1.34 / 1.35 | 0.029 / 0.029 |
| crazyflow-id | matched / native | 100.0 / 100.0 | 100 / 100 | 0 / 0 | 1.41 / 1.41 | 0.029 / 0.029 |
| gpd-dyn | matched / native | 100.0 / 100.0 | 100 / 100 | 0 / 0 | 1.24 / 1.26 | 0.027 / 0.028 |
| gpd-dmeas | matched / native | 100.0 / 100.0 | 100 / 100 | 0 / 0 | 1.24 / 1.25 | 0.026 / 0.027 |
| gpd-pyb | matched / native | 100.0 / 100.0 | 100 / 100 | 0 / 0 | 1.24 / 1.26 | 0.026 / 0.028 |

Also 100 % in cfsim-nominal / crazyflow / gpd-dyn (matched) with `--noise 1.0` and with `--delay 3` (30 ms)
(`compare/out/xsim/noise1/`, `delay3/`).

Reading: the expert transfers to both references with no loss, so the sim gap for this task is small, and the
student comparison is not limited by the expert. (Audit m2: this is an in-sample statement for the original 64
cases, on which the anti-windup fix was developed; the fresh 128-case run above confirms it out of sample.) With the firmware-default gains (before the anti-windup change) the
expert reached 89 % in cfsim-nominal, 86 % / 84 % in Crazyflow and 93 % / 94 % in gpd-dyn (matched / native). Every
failure was a z overshoot of 0.1–0.25 m after climbs or descents of more than about 0.8 m, which points to a property
of the controller, not of any one sim. In randomised cfsim the low true-position success is **estimator drift**, not
control: on the estimate the expert reaches 93 %, but mean |estimate − truth| per axis grows to about 0.06 m at 2 s,
0.10 m at 4 s and 0.14 m at 12 s (Flow-deck scale and yaw drift). Neither reference has an estimator, because the
harness feeds them truth.

### Results: student — v0 (harness "any 1-s run" rule; superseded)
`models/fly/student_v0_20261204.npz` (v0 DAgger round 5), run 2026-12-04 (`compare/out/xsim/v0_20261204/results.md`),
same 64 cases, delay 10 ms, no noise:

| sim | mass | student success % (expert) | on estimate % | crash % | median time-to-target s (expert) | hover RMS m (expert) |
|---|---|---|---|---|---|---|
| cfsim (default randomisation) | — | 26.0 (30.7) | 87.4 (92.9) | 0 | 1.42 (1.42) | 0.178 (0.176) |
| cfsim-nominal | — | 100 (100) | 100 | 0 | 1.30 (1.30) | 0.020 (0.028) |
| crazyflow | matched / native | 100 / 100 (100 / 100) | 100 / 100 | 0 | 1.35 / 1.34 (1.34 / 1.35) | 0.020 / 0.016 (0.029 / 0.029) |
| gpd-dyn | matched / native | 100 / 100 (100 / 100) | 100 / 100 | 0 | 1.25 / 1.34 (1.24 / 1.26) | 0.021 / 0.041 (0.027 / 0.028) |
| gpd-dmeas | matched / native | 100 / 100 (100 / 100) | 100 / 100 | 0 | 1.24 / 1.32 | 0.021 / 0.040 |

**Criterion 5: PASS** — student 100 % ≥ expert 100 % − 10 pp in crazyflow and gpd-dyn at both masses (4/4 rows).
Caveats: both policies saturate at 100 % on this case list, so the test shows transfer without degradation but has
no resolution above ~98 % (one segment = 0.8 pp). The only visible sim effect on the student is gpd at native mass
(27 g, instant motors): hover RMS 0.041 m vs 0.021 m matched and slower time-to-target (1.34 vs 1.25 s); still well
inside the 0.10 m radius. The references carry no estimator, so the student's weak point in randomised cfsim
(estimator drift, same as the expert) is not exercised by criterion 5.

### Limits
- Both references are fed ground truth (no estimator, no Flow-deck drift, no radio loss); the harness link is only a
  fixed delay plus optional white noise. Robustness to estimator drift is tested only in randomised cfsim.
- Crazyflow's setpoint path is Mellinger, not the firmware PID. gpd's controller is the 2021 fork, with no
  yawMaxDelta and no supervisor. The setpoint decode, mixer and battery compensation are our own Python copies
  (common-mode with cfsim).
- No ground effect, drafts or battery sag in either reference. vbat is fixed at 3.8 V, so a policy that leans on
  `pm.vbat` would not be tested.
- 64 cases is a small sample: one segment is 0.8 pp. The ±10 pp margin is about 2–3× the binomial standard error
  near 90 %.
