# Audit: MLP #2 "track" (follow a moving marker), ML side

*audit-track (independent auditor), 2026-12-04. Read-and-run only; no project code was changed. All scripts I ran live in
the session scratchpad (`scripts/{speeds,golden_old,golden_new,ablate,warm,circle,runner_circle,consist,stretch_fresh}.py`),
outputs quoted below. Runner-side questions (UI, SimWorld, separation, logging) belong to the other auditor.*

## Verdict

**No blocker, no major finding.** Every number in `models/track/eval/results.json` and the T5 table reproduces
**bit-for-bit** from the scripts. I found no leakage of test seeds, test cases or the test bank into training or round
selection. A2 is legitimate, honestly disclosed, and really is a no-op inside the trained range. It also holds up on a
fresh seed. MLP #2 really uses its marker-velocity input: with the input zeroed, its error goes back to MLP #1's level.

On the UI tester's "MLP #2 6.2 cm vs teacher 4.2 cm" through the real runner: **the two policies were flown with
different SimWorld seeds.** On the same seed they are identical: seed 14 gives 6.17 vs 6.16 cm, seed 11 gives 4.23 vs
4.20 cm. Over 38 seeds the paired difference is -0.05 to +0.03 cm. The ML side shows no train/deploy mismatch.

What I did find are minor issues: claims in the write-up, a wrong statement about the firmware, and how far the A2
evidence reaches. They are listed below.

## Findings, ranked by severity

### Blocker
None.

### Major
None.

### Minor
**m1. The "runner: MLP #2 6.2 cm vs TrackingExpert 4.2 cm" gap comes from comparing different seeds, not from the
policies.**
`tests/test_deploy_track.py::test_track_policy_gets_n6_and_tracking_fallback` flies the TrackingExpert stand-in
(`FakeTrack`) with `SimWorld(1, seed=11)`. `test_real_mlp2_gets_n6_and_tracking_fallback` flies MLP #2 with
`SimWorld(1, seed=14)`. The two printed numbers come from different worlds. I reran the same `Circle(1)` schedule
(hover 1 s, then a 0.4 m/s circle of radius 0.4 m) through the real `FlightRunner` and `SimWorld`, with both policies
on each seed 0-40. Seeds 1, 33 and 34 were refused by preflight because the circle leaves the geofence.
```
.venv/bin/python scratchpad/scripts/runner_circle.py $(seq 0 40)
seed 11: teacher 4.23 cm, mlp2 4.20 cm      seed 14: teacher 6.17 cm, mlp2 6.16 cm
seed 12: teacher 6.71 cm, mlp2 6.74 cm      seed 22: teacher 3.52 cm, mlp2 3.52 cm   ... (38 seeds)
```
Across seeds the error ranges from 3.5 to 6.7 cm. On each seed, MLP #2 minus the teacher is between -0.05 and
+0.03 cm (mean about -0.015 cm).
The browser numbers in plan-track.md (MLP #2 4.9 cm vs expert-track 4.2 cm) are also separate, unpaired single
flights. The plan-track.md findings (impl-track-ui "Measured, real classes" and impl-track-ml "Open") should say so, and
the open item can be closed. *Fix suggestion:* run both tests on the same seed, or print a paired comparison.

**m2. Wrong statement about the firmware's velocity feed-forward.**
Three places say the TrackingExpert is "the same idea as the firmware's own feed-forward terms (`pos_kff`, `velocity.x/y/z`
of a setpoint with modeAbs position; switched off in the gains used here)": the `TrackingExpert` docstring in
`runtime/expert.py`, plan-track.md ("The fix"), and docs/track.md implicitly. The firmware source at tag 2026.08 says
otherwise (`gh api repos/bitcraze/crazyflie-firmware/contents/src/modules/src/controller/position_controller_pid.c?ref=2026.08`):
```c
if (setpoint->mode.x == modeAbs) {
    setpoint_velocity.x = runPid(state_body_x, &this.pidX, setp_body_x, DT);   // setpoint->velocity is overwritten
} else if (!setpoint->velocity_body) { ...
```
`pid.c` L119 is `pid->outFF = pid->kff * pid->desired`. For the position PID, `desired` is the *position*, so
`pos_kff` is not a velocity feed-forward. In modeAbs the firmware PID position controller ignores the setpoint velocity
completely.
- This does not change any result: the teacher, MLP #2 and the TrackingExpert fallback all run on the laptop and send
  RPYT.
- It does mean that "turn on pos_kff in the firmware" would *not* reproduce the teacher.
- Calling the teacher "firmware-realistic" is a stretch. It is a sensible laptop-side extension: v_sp = PID + v_marker,
  clamped to 1.1 m/s per axis, the same as the pid.c output clamp, which includes outFF.

**m3. A2 is legitimate. But the post-A2 stretch numbers are not held out, and the cap covers only one input that can
go out of distribution.**
- *No-op in range: verified.*
  - No sample of any test path goes above 0.5 m/s. The maximum per test seed is 0.4992 / 0.4992 / 0.4994 / 0.4997
    m/s (`speeds.py`).
  - No row of the round-0 training data goes above 0.5 m/s either (0 of 4,915,086; max 0.49995).
  - The code multiplies in-range rows by exactly 1.0.
  - My re-run of the evaluation with the post-A2 code matches `results.json` with 0 differences. It also matches the
    moving and T4 lines of `eval_stdout_before_A2.txt` (`diff` is empty).
- *Disclosed honestly:* the pre-A2 numbers are kept in `stretch_before_A2.json` and `eval_stdout_before_A2.txt`.
- *Not held out:* the cap was designed after looking at stretch seed 920001, so "0.2 % crashes with the cap" on that
  seed is not an independent number. I ran a fresh seed, 920002 (`stretch_fresh.py`):

  | policy | error, estimate | crashes |
  |---|---|---|
  | teacher | 12.29 cm | 0.10 % |
  | MLP #2 with cap | 12.54 cm | 0.00 % |
  | MLP #2 without cap | 11.83 cm | **14.16 %** (144 of 145 with status 1) |
  | MLP #1 | 20.92 cm | 0 % |

  So the crash mode and the fix both replicate on a fresh seed.
- *Does the cap hide something that matters on hardware?* In the shipped UI, no: preset paths are capped at 0.5 m/s
  including the lead-in, and drag-live speed is capped by the server. A2 is defence in depth.
- *What it does show:* the network fails badly, with floor crashes, as soon as one input leaves the training envelope.
  The cap protects only the velocity input. Positions and heights are already range-checked elsewhere (`Z_RANGE`
  0.3-2.0, target box), so I see no other open path today.
- The docs already say clearly that "follow the second Crazyflie at its own speed" is out of scope.

**m4. The pre-registration cannot be verified independently.**
`plan-track.md`, `models/track/` and all the new code are untracked: the git repo has only the initial commit. Nothing
fixes in time when the T1-T5 protocol was written. File mtimes from bank creation to final evaluation all fall within
15:04-15:30. I found no contradiction:
- The protocol's seeds, thresholds and rules match the code exactly: `track_eval.py`, `track_train.py::pick_round` and
  `xsim_track.py` constants.
- The T1 numbers stated before and after A1 (3.25 cm, then 3.20 cm on test seed 910001) agree with my rerun of seed
  910001: 3.2048 cm.

But the timing of the pre-registration rests on the implementer's account. *Fix suggestion:* commit the pre-registration
(or record its hash) before training next time.

**m5. A1 changed the *test* task after a test-seed run of the teacher.** This is disclosed and harmless, but worth
stating plainly.
- A1 changed where replay playback starts. That changes the test distribution of path type 4, after the teacher's T1
  check on test seed 910001.
- No student had been evaluated on any test seed at that point.
- The change makes the task harder, not easier.
- T1 was re-checked.
- I see no way it could have favoured MLP #2.

**m6. Small wording issues in the warm-start write-up.**
- The learning-curve column "round -1 (warm start, untrained) = MLP #1's behaviour" (docs/track.md, `track_train.py`)
  is only true for a still marker. The warm-start network gives the same outputs as MLP #1 *for the same 26 features*:
  verified, max |diff| 0.0 for marker velocity inputs at scales 0 / 0.5 / 2 / 50. But its shadow controller is a
  TrackingExpert, so with a moving marker its integrator features, and therefore its actions, differ from MLP #1's.
  On the golden sequence with a 0.3 m/s target velocity the max action difference is 8043 (thrust units).
  The `warm_start_v3` docstring states this correctly; the table label should too.
- The scarce-data diagnostic is correctly labelled post-hoc and uses only validation seed 3000. "8 teacher episodes"
  leaves out the prior: the warm run inherits everything MLP #1 learned from its own teacher data. Fine as a transfer
  diagnostic, but it is not an equal-data comparison.

**m7. Replay clipping makes velocity and position disagree in a few episodes (about 0.5 % of replay episodes).**
`PathGen.replay` clips the shifted recording into the allowed volume (`np.clip(pos + shift, lo, hi)`) but keeps the
recorded velocity. A clipped stretch therefore says "moving" while the marker sits at the wall. In episodes with any
mismatch above 0.1 m/s: train seed 1000, 4 of 819 replay episodes (max 0.39 m/s); test seed 910001, 1 of 205 (max
0.11 m/s). Types 1-3 agree everywhere (max 0.027 m/s, `consist.py`). The effect is negligible.

### Informational (no action needed)
- **i1. Why MLP #2 equals the teacher to 0.003 cm.** Its inputs include the shadow TrackingExpert's integrator states,
  which the runtime computes exactly. So the teacher's action is an almost deterministic, piecewise-linear function of
  the inputs, and behaviour cloning copies it nearly perfectly (MLP #1 has the same design). It follows that MLP #2
  cannot beat the teacher, and inherits its limits:
  - There is no acceleration feed-forward (decision D4). On a radius-0.4 m circle the error rises from 4.7 cm at
    0.4 m/s to 6.7 cm at 0.5 m/s, the same for both.
  - It is limited by the per-axis 1.1 m/s clamp.
- **i2. In my circle experiments,** about 10 % of drones crash in every variant, the same count for teacher and MLP #2.
  I placed the circles at random air-spawn points without a volume check, so these are drones leaving the room. They
  are not a policy effect, and they are excluded from the means.

## What I checked, with the evidence

### 1. Reproduction (T1-T5): exact match
- `.venv/bin/python -m train.track_eval --out <scratch>/eval` takes 2 min 8 s for the full protocol: 4 test seeds x
  1024 episodes, both conditions, T4 on 4 x 1024, and the stretch test.
  - Recursive diff of the new `results.json` against `models/track/eval/results.json` (excluding metadata, learning
    curves and xsim, which are copied in): **0 differences**.
  - The per-episode npz files `{teacher,mlp2,mlp2_scratch,mlp1}_moving_full.npz` and `{mlp2,teacher}_stretch.npz`
    match array for array.
  - Stdout: T1 0.032255 <= 0.1 PASS; T2 0.032227 <= 0.038706 PASS; T3 0.000244 <= 0.010244 PASS; T4 25.90 / 98.52 %
    PASS.
- `.venv/bin/python -m compare.xsim_track --policies models/track/student.npz --out <scratch>/xsim` rebuilds the same
  `markers.npz` (array_equal True). Trajectories for teacher and MLP #2 in crazyflow and gpd-dyn (matched and native)
  and in cfsim-nominal all have pos max|diff| = 0.0. T5 rows are identical (ratios 1.00 / 1.00 / 0.99 / 1.00, 0
  crashes): PASS.
- Model files: `models/track/student.npz` = `warm/round1.npz` = `warm/student.npz` (sha256 edc8f3d2...), as the
  documented pick says. `student_scratch.npz` = `scratch/round0.npz` (93693fa7...).

### 2. Leakage and protocol
- `grep -rnE "9100|9200|9500|950001|900001|20261205|930001" train cfsim compare runtime tests ui deploy --include=*.py`
  finds the test seeds only in `track_eval.py` (evaluation), `track_bank.py` (the test-bank split),
  `train/eval.py` (MLP #1's test), `xsim_track.py` (T5 cases) and `track_plots.py` (an illustration seed, 930001).
- Training uses TrackTask seeds 1000/1001 and 2000+100r with the train bank (5000/5001). Round selection uses seed 3000
  with the validation bank (5500), in `track_train.py`. The warm-start diagnostic also uses seed 3000.
- The discarded run 1 logs show only training and validation seeds.
- Thresholds, seeds and the selection rule in code match the pre-registered text. A1 and A2: see m3 and m5.
- Crashes: the single crashed moving-test episode (id 7583, circle, t = 11.79 s) is the **same** episode for the
  teacher, MLP #2 and MLP #1, so it comes from the environment. The scratch control has one extra crash (a jump
  episode).

### 3. Metric, input frame, and whether the velocity input is used
- The metric is implemented as specified. `TrackTask.step` compares `est_pos` after the step with
  `paths[step_i]`: the marker at the drone's own time. It accumulates while `step_i >= 200` (t in [2, 12] s), excludes
  crashed episodes, and `summarize_track` averages over types 1-4. Nothing privileged enters the inputs: the log is the
  delayed estimate; the integrator features come from a shadow controller on that same log; the marker velocity is the
  analytic path velocity, which the UI also provides.
- Frame: paths are converted room → takeoff frame with Rz(-psi0) for both position and velocity
  (`_sample_targets`). In obs v3 the velocity is not rotated, exactly like dx/dy/dz. The TrackingExpert rotates the
  feed-forward into the body-yaw frame like the position error. Training, runtime, the runner (UI in the takeoff frame)
  and T5 all agree.
- Ablation on test seed 910001, 1024 episodes (`ablate.py`). The teacher, MLP #2 and MLP #1 runs reproduce the stored
  per-episode values bit for bit.

  | run | mean error, estimate | circles / 8s |
  |---|---|---|
  | teacher | 3.20 cm | |
  | MLP #2 | 3.20 cm | |
  | MLP #2, position-only target (network and shadow see v = 0) | **10.46 cm** | 13.88 cm |
  | MLP #2, only the 3 network inputs zeroed (shadow sees v) | 9.72 cm | |
  | teacher without feed-forward | 10.54 cm | |
  | MLP #1 | 10.48 cm | |

  So MLP #2 uses the velocity input, and without it falls back to MLP #1's level.

### 4. Teacher
- At zero velocity the TrackingExpert is identical to PositionExpert: max |diff| = **0.0** over 10 random 16-drone,
  400-step sequences that include takeoff-guard heights and the clamp (`golden_new.py`). The same holds for (N,3)
  targets and for (N,6) targets with v = 0 (repo test). With v = 0 the code path is `clip(PID_unclamped + 0)` ≡
  `PID(..., lim_pos)`.
- Feed-forward signs, yaw rotation, clamp after the sum, and xy feed-forward zeroed below `takeoff_z`: the code reads
  correctly and the repo tests cover it. z feed-forward is kept below the guard, which is harmless because markers stay
  at z >= 0.3 m.
- Firmware realism: see m2.

### 5. MLP #1 untouched
- `shasum -a 256 models/fly/student.npz` = 618f6dd3...55bd, the same as `git show HEAD:models/fly/student.npz`.
- **The goldens can be trusted:** `golden_old.py`.
  - I exported `runtime/` from git HEAD 0891582 (the pre-MLP-#2 code) and regenerated
    `tests/data/track_golden_mlp1.npz`. Expert actions and integrators for both gain sets come out array_equal, and the
    MLP #1 actions differ by max 0.0.
  - On 10 extra sequences, the new PositionExpert matches the old one with max |diff| 0.0, including (N,6) targets
    with random velocity. The new MLPPolicy with MLP #1 also matches with max |diff| 0.0.
- The `bc.py` `init=None` path does the same operations in the same order, so the MLP #1 recipe is unchanged.

### 6. Warm start
- `warm/warm_init.npz` is built as documented:
  - W0 rows 23-25 are all exactly 0.
  - W0[:23] and every other weight and bias equal MLP #1's.
  - obs_mean/std[:23] equal MLP #1's; the 3 new values come from the data (std ≈ 0.135 / 0.135 / 0.062).
  - The final `student.npz` still has MLP #1's obs mean/std for the 23 old inputs. Its velocity rows have learned
    weights up to |0.89|; the median |W0| of the old rows is 0.024.
- The outputs equal MLP #1's for any marker velocity *at the same features* (max |diff| 0.0). In closed loop that holds
  only while the marker is still: see m6.
- The scarce-data diagnostic is labelled "NOT pre-registered, post-hoc" in the script, in docs/track.md and in
  plan-track.md.

### 7. Train/deploy mismatch: 0.4 m/s circle in cfsim
`circle.py`: 512 air-spawn drones, full randomisation and estimator, seed 777001. Mean error by estimate over
[3.5, 12] s:

| variant | teacher | MLP #2 | MLP #1 | paired MLP #2 − teacher per episode |
|---|---|---|---|---|
| runner schedule (`Circle`: hover 1 s, then velocity **step** 0 → 0.4 m/s, r 0.4 m) | 4.75 cm | 4.74 cm | 20.1 cm | mean -0.008, max 0.26 cm |
| same plus a 0.2 m z step at hand-over (HL takeoff 0.4 m, marker at 0.6 m) | 4.92 cm | 4.91 cm | 20.1 cm | mean -0.004, max 0.41 cm |
| UI `build_path` circle (1.0 m, 0.4 m/s, ramps, smoothstep lead-in) | 4.17 cm | 4.16 cm | 20.4 cm | mean -0.008, max 0.15 cm |
| policy reset while the marker is **already moving** (0.5 m/s at step 0) | 6.66 cm | 6.65 cm | 24.4 cm | mean -0.007, max 0.13 cm |

The inputs MLP #2 never saw in training cause no mismatch: velocity steps (training paths are acceleration-limited), a
lead-in, a z step at hand-over, and a reset with a non-zero marker velocity. Together with m1, I find nothing on the ML
side behind the runner number.

### 8. Tests
- `uptime` before the runs: load 1.4-1.6.
- `.venv/bin/python -m pytest -q tests/test_track*.py`: **23 passed** in 4.2 s.
- `.venv/bin/python -m pytest -q -p no:cacheprovider` (full suite): **315 passed** in 5 min 20 s.
