# Plan: fly-to-marker MLP (expert → behaviour cloning → DAgger → evaluation)

Source of truth for steps 1–5. Agents: read this first, append findings under "Findings" with your agent name and date.

## Goal
An MLP that runs on the laptop at 100 Hz, reads the Crazyflie's cflib log telemetry (Flow-deck state estimate,
gyro, battery) plus a target position, and outputs `send_setpoint(roll_deg, pitch_deg, yawrate_deg_s, thrust_u16)`
to fly to the target and hold there. It is trained by copying a classic expert (the firmware's own cascaded
position → velocity PID), then corrected with DAgger. This is the stepping stone for later PPO (interception /
defend-the-target), so the pipeline must be reusable.

## Fixed decisions (do not change without telling the orchestrator)
- **Simulator:** `cfsim.CFEnv` (see `cfsim/env.py` docstring). Single-drone training uses
  `CFEnv(n, drones_per_world=1, drones_on_dongle=2, firmware="2026.08", randomize=True, extras="default")` —
  2 drones share 1 Crazyradio PA on the real setup. Policy runs at `cmd_hz=100`.
- **Observation source:** the env's obs (N,13) = cflib log values that reach the laptop
  (stateEstimate.x/y/z, vx/vy/vz, roll/pitch/yaw [deg, legacy pitch sign], gyro.x/y/z [deg/s], pm.vbat).
  The student NEVER sees `info["truth"]`. The expert also acts on the obs (like the real firmware position
  controller acts on its estimate) — no privileged expert.
- **Frames:** positions are in the takeoff frame (Flow deck is relative). Targets are given in that frame.
- **Task episodes (`cfsim/task.py`, `FlyToTask`):** 12 s; spawn 50 % floor (takeoff) / 50 % air;
  1–3 targets per episode, switching every 4 s; targets with x,y inside the room minus 0.5 m margin,
  z ∈ [0.3, 2.0] m; successive target distance ≤ 2.5 m. Hold yaw at the spawn yaw (yaw target 0 relative).
- **Success (per target segment):** 3-D distance from TRUE position to target ≤ 0.10 m continuously for 1.0 s
  before the segment ends, and no crash/lock in the segment. Also log: crash rate, time-to-target (first entry
  into 0.10 m), hover RMS position error over the last 1.5 s of each segment, max tilt, thrust saturation share.
- **Expert (`runtime/expert.py`):** port of crazyflie-firmware `position_controller_pid.c` (release 2026.08 —
  fetch with `gh api repos/bitcraze/crazyflie-firmware/contents/...?ref=2026.08`): position PID → velocity
  setpoint (with its xy/z velocity limits) → velocity PID → roll/pitch (rpLimit) + thrust (thrustBase/thrustMin,
  scaled to the 2026.08 thrust units), runs on the estimate at 100 Hz, emits send_setpoint values with cflib
  sign conventions (+pitch = forward). Yaw: P on yaw error → yawrate. If its success in cfsim is < 95 %, fix the
  expert (gains/rate/thrust base, documented with source) BEFORE collecting data.
- **Student inputs (`runtime/obs.py`, numpy only):** target − pos_est (3), vel_est (3), roll, pitch FLU rad (2),
  sin/cos yaw (2), gyro rad/s (3), z_est (1), vbat − 3.8 (1), previous action normalised (4) ≈ 19 features.
- **Action normalisation:** MLP output a ∈ [-1,1]^4 (tanh) → roll, pitch = 20°·a, yawrate = 90°/s·a,
  thrust = 37500 + 22500·a (15000…60000). Adjust only if the expert's range does not fit; document it.
- **Model:** 19 → 128 → 128 → 4 MLP (tanh/ReLU hidden), torch for training (CPU or MPS, whichever is faster),
  exported to `.npz` (weights + obs normalisation stats + action map + metadata incl. obs spec version) so that
  inference is numpy-only (`runtime/mlp.py`). No torch at inference.
- **DAgger:** round 0 = expert rollouts; rounds 1..K: student flies, expert labels the visited obs (β = 0),
  aggregate, retrain. K ≈ 5, stop early if student ≥ expert. Reference implementation: `~/skysim/skysim/dagger.py`,
  `~/skysim/skysim/bc_policy.py`.
- **Randomisation:** keep cfsim's default parameter randomisation (mass, inertia ±25 %, motor τ, battery,
  drafts, Flow deck drift/noise, radio).

## Shared runtime API (numpy-only, importable from refs venvs and the real-drone script)
`runtime/` is a top-level directory, **not** inside the `cfsim` package (which imports numba).
```
runtime/obs.py     OBS_DIM; build_obs(log (N,13), target (N,3), last_action (N,4) cflib units) -> (N, OBS_DIM) float32
runtime/expert.py  class PositionExpert(n, hz=100, firmware="2026.08", **gains): reset(mask=None); act(log, target) -> (N,4)
runtime/mlp.py     class MLPPolicy.load(path): reset(mask=None); act(log, target) -> (N,4)   (keeps last_action itself)
```
Every policy: `reset(mask=None)` and `act(log (N,13) cflib log units, target (N,3) takeoff-frame m) -> (N,4)
send_setpoint values`. Nothing else is needed to run a policy in another simulator or on the real drone.

## Pre-registered acceptance criteria (set BEFORE any results; do not loosen afterwards)
Evaluation on held-out seeds (not used in training), ≥ 1024 episodes, default randomisation:
1. Expert success ≥ 95 % of target segments in cfsim (sanity gate for the expert).
2. Final student success ≥ expert success − 5 pp.
3. Student crash rate ≤ expert crash rate + 1 pp.
4. Student hover RMS error ≤ 1.5 × expert; student median time-to-target ≤ 1.2 × expert.
5. Cross-sim (Crazyflow `first_principles` + Mellinger attitude stack; gym-pybullet-drones `gpd-dyn` + real
   firmware `controllerPid` C code), same case list, air spawn: student success ≥ that sim's expert success − 10 pp.
   The expert's own success in each sim is reported (it measures the sim gap, not the student).
If a criterion fails, report it as a FAIL with the analysis; do not change the criterion.

## Amendments (post-hoc)
Everything in this section was added AFTER results existed. None of it replaces or loosens criteria 1–5 above, which
stay exactly as pre-registered and are reported as written (PASS/FAIL).

- **A1 (2026-12-04, orchestrator, after criterion 1 FAILED at 18.8 %): supplementary expert gate.** Criterion 1's
  0.10 m true-position test sits below the Flow-deck estimate's error floor in cfsim (only ~24 % of segments have
  |est − truth| ≤ 0.10 m over the hold window), so two extra gates on the expert are reported next to it:
  - A1(a): expert true-position success with the estimator error model OFF (extras "default" minus the estimator)
    ≥ 95 %.
  - A1(b): expert success measured on its OWN estimate (same 0.10 m / 1.0 s rule), full extras, ≥ 95 %.
  Criterion 1 stays a FAIL. Results: A1(a) 99.8 % PASS, A1(b) 91.0 % FAIL (v0, test seeds). Note: the plan says
  "fix the expert BEFORE collecting data" if it fails its gate. Data were collected anyway (the failure is the
  estimator floor, and gain changes did not fix A1(b)); criteria 2–4 are therefore measured against an expert that
  failed its own gate.
- **A2 (2026-12-04, fix-sim-ml, written BEFORE any v1/v2 training on the fixed sim): obs spec v2 and its selection
  rule** (audit-ml m5). Obs v2 = the 19 v1 features + the 4 integral terms of the expert's PIDs (pos-z, vel-x/y/z),
  which the laptop computes from the telemetry history and the targets (runtime/obs.py). Both v1 and v2 are trained
  with the unchanged recipe (`train.dagger --rounds 5`, round pick "best" on validation). **v2 is selected iff, on
  the VALIDATION seed 3000 (2048 episodes), its full-condition success on its own estimate is higher than v1's AND
  its estimator-off success is not more than 0.5 pp lower; otherwise v1 is kept.** Only the selected student is
  evaluated on the test seeds 900001–900004.
  *Outcome (appended after the runs):* validation on-estimate v2 98.11 % vs v1 93.40 %, estimator-off 99.85 % vs
  99.66 % → **v2 selected** (`models/fly/v2/round4.npz` = `models/fly/student.npz`). Test seeds (v2 only): criteria
  2–4 PASS in both conditions, criterion 5 PASS; criterion 1 still FAILS (expert 25.8 %); A1(a) PASS 99.8 %, A1(b)
  now PASS 98.5 % (because of A3(ii), not a controller change). Paired on-estimate gap +0.02 pp (95 % CI −0.04,
  +0.10). Details: docs/mlp.md "Results — fix round".
- **A3 (2026-12-04, fix-sim-ml): simulator changes after the audit, results re-run.** (i) Battery bat_kp sampling
  re-centred on the nominal eta 1.10 (bug, audit-ml M5) and internal resistance range capped at 0.30 Ω
  (ASSUMPTION until C4/C5); (ii) Flow-deck model gets a slow per-axis velocity bias (OU, τ 5–30 s, sd 0–8 mm/s at
  h ≤ 0.5 m, × max(1, h/0.5)) with the OU noise rebalanced (est_vel_sigma × 0.6434) so the expected 30 s hover
  drift is unchanged, and yaw drift widened to N(0, 0.1°/s) (audit-ml M4; ASSUMPTIONS until C1/C2). Expert, criteria,
  seeds and case lists are unchanged; the v0 results (2026-12-04, before these changes) are kept, dated, in
  docs/mlp.md and models/fly/v0_20261204/.
- **A4 (2026-12-04, fix-sim-ml): cross-sim success rule (audit-ml m1).** The harness counted "any 1-s run inside the
  segment"; criterion 5 is re-scored with the pre-registered "last 1.0 s of the segment" rule
  (`refs/closed_loop_common.py`, `success_rule="last"`, now the default), and the old rule is still reported as
  `success_any`. A fresh 128-case list (seed 777) is reported next to the original 64-case list, with Clopper-Pearson
  95 % lower bounds (audit-ml m2: the expert's anti-windup fix was developed on the original list).

## Steps
- [x] 1. `runtime/expert.py` + `runtime/obs.py` + `cfsim/task.py` (FlyToTask, metrics) + tests — impl-pipeline
- [x] 2. Expert gate (criterion 1) — impl-pipeline (done; criterion 1 FAILS: estimator floor, see Findings)
- [x] 3. Data collection, BC training, export, `runtime/mlp.py` — impl-pipeline (scripts in `train/`)
- [x] 4. DAgger rounds; models in `models/fly/` with `log.json` — impl-pipeline
- [x] 5a. cfsim evaluation, criteria 2–4 — impl-pipeline (`train/eval.py`)
- [x] 5b. Closed-loop harness for Crazyflow and gpd (`refs/crazyflow/closed_loop.py`, `refs/gpd/closed_loop.py`,
      `compare/xsim.py`), criterion 5 — impl-xsim
- [x] 6. Independent audit — audit-ml (docs/audit-ml.md); fixes: fix-sim-ml (plan-fixes.md), amendments A2–A4 above
- [x] Docs: `docs/mlp.md` (how to train, evaluate, results table against the criteria)

## File ownership (avoid conflicts)
- impl-pipeline: `runtime/`, `cfsim/task.py`, `train/`, `models/fly/`, `tests/test_task.py`, `tests/test_runtime.py`,
  `docs/mlp.md`; may make small additive changes in `cfsim/` (e.g. spawn options) — never change physics/firmware.
- impl-xsim: `refs/*/closed_loop.py`, `compare/xsim.py`, `compare/xsim_cases.py`, `compare/out/xsim/`,
  `tests/test_xsim.py`, section "Cross-sim" in `docs/mlp.md` (append only). Reads `runtime/` only.

## Findings
(append below)

### Findings — impl-xsim (2026-12-04)
- Step 5b harness is built: `refs/closed_loop_common.py` (shared, NumPy-only), `refs/crazyflow/closed_loop.py`,
  `refs/gpd/closed_loop.py`, `compare/xsim_cases.py` (64 cases, 127 segments, seed 20261204), `compare/xsim.py`,
  `tests/test_xsim.py` (14 tests, ~12 s). Docs: `docs/mlp.md` "Cross-sim". Usage:
  `.venv/bin/python -m compare.xsim --policy models/fly/student.npz` (also runs the expert) → `compare/out/xsim/results.md`.
- Policies are loaded by file path from `runtime/` (imported as the `runtime` package). The refs venvs need nothing
  extra; a test checks that neither cfsim nor torch gets imported. Signs are checked in every sim: +pitch → +x with
  log pitch < 0, +roll → −y, +yawrate → yaw decreasing.
- Expert baselines (anti-windup defaults: thrust_base 41000, i-limits pos-z 0.2 / vz 0.5), delay 10 ms:
  **100 % success, 0 crashes** in crazyflow, crazyflow-id, gpd-dyn, gpd-dmeas and gpd-pyb at both matched (30.6 g) and
  native mass, and in cfsim-nominal. Still 100 % with noise ×1 or a 30 ms delay. Hover RMS 0.026–0.029 m; median
  time-to-target 1.24 s (gpd) to 1.41 s (crazyflow-id). With the earlier firmware-default gains the expert got
  86/84 % (Crazyflow), 93/94 % (gpd-dyn) and 89 % (cfsim-nominal). All of those failures were a z overshoot after
  large z changes, the same in every sim, so they were a controller property and not a sim gap. Reported to
  impl-pipeline, who fixed it.
- In randomised cfsim the expert gets 30.7 % on true position but 92.9 % on its own estimate. Estimator drift
  (|est − true| ≈ 0.10 m per axis after 4 s) dominates the 0.10 m success radius. This agrees with impl-pipeline's
  criterion-1 finding.
- Criterion 5: **PASS** (2026-12-04, `models/fly/student.npz` DAgger r5; `compare/out/xsim/results.md`, verified by
  impl-xsim): student 100 % vs expert 100 % in crazyflow and gpd-dyn at matched and native mass (threshold 90 %), 0
  crashes; also 100 % in gpd-dmeas and cfsim-nominal. Randomised cfsim: student 26.0 % true /
  87.4 % on estimate (expert 30.7 / 92.9). Both saturate at 100 %, so the margin is unresolved above ~98 %; gpd native
  mass gives the student a larger hover RMS (0.041 vs 0.021 m matched).

### Findings — impl-pipeline (2026-12-04)
- **Built:**
  - `runtime/obs.py`: 19 features, spec v1, action normalisation; the previous action resets to the (0, 0, 0, 0)
    unlock packet.
  - `runtime/expert.py`: port of position_controller_pid.c / pid.c / filter.c at 2026.08, source lines cited.
  - `runtime/mlp.py`: numpy `.npz` inference.
  - `cfsim/task.py` `FlyToTask`, plus an additive `CFEnv(spawn="mixed", spawn_air_frac)` and `env.spawned_air`.
  - `train/{rollout,collect,bc,dagger,eval}.py`.
  - `models/fly/round0..5.npz`, `student.npz` (= round 5), `log.json`, and `eval/` with per-segment metrics.
  - `tests/test_task.py` (6) and `tests/test_runtime.py` (8). Full suite: 93 passed, including impl-xsim's tests.
  - `docs/mlp.md`.
- **Thrust units:** none to convert. The position controller writes `actuatorThrust`, the same u16 the RPYT path
  sets, so it equals the send_setpoint thrust on the same firmware. I added the 2026.08 cap of 60000.
- **Expert fixes,** documented in expert.py and docs/mlp.md. `FIRMWARE_GAINS` keeps the pure firmware values.
  1. Vertical takeoff guard below z_est 0.15 m. It removes all floor-takeoff flips, which were 21 % of episodes
     with extras "none".
  2. thrust_base 36000 → 41000, the hover thrust at 2026.08.
  3. Integral limits pos-z 0.2 and vz 0.5. Together with (2) this stops the z windup on step targets: estimator
     off, 78 % → 100 %.
- **Criterion 1 FAIL (test seeds, 4096 episodes):** expert 18.8 %. The estimator floor is 24.5 %: median
  |est − truth| over the hold window is 0.15 m, from the h/0.5-scaled OU velocity noise and the ±3 % flow scale.
  With the estimator off the expert gets 99.8 %.
  - Amendment A1 (orchestrator): (a) 99.8 % PASS; (b) on-estimate 91.0 % FAIL.
  - The A1(b) failures are xy estimate jitter at height, not floor takeoffs, z, or yaw. On-estimate success is
    99/98/87/70 % for targets at 0.3–0.8 / 0.8–1.3 / 1.3–1.7 / 1.7–2.0 m.
  - In failing segments the estimate moves 0.19 m within the last second, against 0.07 m in successful ones.
  - Gain changes did not fix it.
- **BC → DAgger** (β = 0, retrain from scratch each round, 5 rounds, 17.2 M rows, about 4 min total):
  - Validation, estimator off: BC 35.9 % → round 1 95.1 % → round 5 99.6 % (expert 99.8 %).
  - Validation, full condition: 2.2 → 16.2 % (expert 17.7 %).
- **Student on test seeds:** criteria 2, 3, 4a and 4b PASS in the official condition (16.5 vs 18.8 %; crash 0.34 vs
  0.32 %; RMS 0.159 vs 0.159 m; time-to-target 1.85 vs 1.85 s). They also pass with the estimator off (99.5 vs
  99.8 %; RMS 0.026 vs 0.022 m). Criterion 5 PASS (compare.xsim: 100 % in crazyflow / gpd-dyn at both masses).
- **Remaining gap:** on its own estimate the student gets 84.8 % vs the expert's 91.0 %, and the gap grows with
  height (−10 pp at 1.7–2.0 m). The likely cause is noisy inputs at height plus expert integrator state the
  memoryless MLP cannot see.
- **Deviations from the plan:**
  - Target-segment interpretation: K targets over three 4-s blocks, so segments are 4, 8 or 12 s long.
  - The ≤ 2.5 m distance rule also applies to the first target, measured from the spawn point.
  - Crash rate is measured per episode.
  - Thrust-saturation share counts thrust ≥ 60000 (and ≤ 20000 separately).
  - Output uses a 1.05 tanh margin.
  - The loss weights each action by 1/max(std, 0.1)².
  - Round selection is by validation (seed 3000), not the last round. Round 5 was both.
  - Training data (1.9 GB) is kept in `models/fly/data/` and can be regenerated from the seeds.
- **Top real-drone calibration item (orchestrator item 4):** the Flow-deck drift model (height multiplier, scale
  error). Hover 30 s at 0.5, 1.0 and 2.0 m, and fly a 2 m out-and-back, measuring drift against a tape or camera.

