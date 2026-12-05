# Independent audit: fly-to-target MLP pipeline and calibration tools

*audit-ml, 2026-12-04. Scope: `plan-mlp.md` (criteria 1–5 and amendment A1), `docs/mlp.md`, `models/fly/`,
`compare/out/xsim/`, `runtime/`, `cfsim/task.py`, `train/`, `compare/xsim.py` with `refs/closed_loop_common.py`
and `refs/*/closed_loop.py`, `calib/`, plus `plan-deploy.md` acceptance #4 and the Calibration section of
`docs/deploy.md`. I did not write any of this code and edited no source files. I checked claims by re-running
them. Firmware facts come from crazyflie-firmware tag 2026.08 (fetched into `audit/src/ml_fw2026.08/`).*

Scripts (all in `audit/`, run with `.venv/bin/python audit/<name>.py`):

| script | what it does |
|---|---|
| `ml_recompute_criteria.py` | Recomputes criteria 1–4 from the saved per-segment and per-episode arrays. Pairs the segments, runs an episode-clustered bootstrap for CIs, and builds the per-height table. |
| `ml_xsim_recheck.py` | Re-scores every cross-sim trajectory with the plan's success definition. Replays the logged policy inputs through `runtime/` and compares the result with the recorded actions. |
| `ml_xsim_fresh.py` | Runs criterion 5 on a fresh 128-case list (seed 777) with telemetry noise ×1 and a 20 ms delay. Writes to a scratch directory. |
| `ml_battery.py` | Checks hover vbat over the drawn parameters, the bat_kp sampling, the share of training data below 3.2 V, and success in the eval set by battery sag. |
| `ml_calib_fresh.py`, `ml_calib_noise.py` | Repeats the acceptance-#4 recoveries on fresh seeds. Adds a drift-τ mismatch probe and an accelerometer-noise sweep. |
| `ml_repro.py` | Re-collects the data, retrains round 0 and re-evaluates test seed 900001, then compares each with the stored files. |
| `ml_flow_drift.py` | Computes the drift implied by the Flow-deck model and compares it with the firmware's flow-noise model. Written by a research helper. |

After the audit, `.venv/bin/python -m pytest -q` reports **174 passed**.

## Verdict

- The numbers in `docs/mlp.md` and `results.json` reproduce exactly.
- The criteria are computed as pre-registered, and the seeds are disjoint.
- I found no leakage of truth or expert state to the student.
- Amendment A1 is clearly labelled post-hoc and does not replace criterion 1.
- `student.npz` can be regenerated bit for bit.

The weaknesses lie in interpretation and in the calibration tools:

- **Criteria 2–4.** These PASS only because the estimator floor compresses true-position success to about 18 %. The more sensitive measure, success on the drone's own estimate, shows a student−expert gap of −6.3 pp (95 % CI −7.0 to −5.6). That is larger than the 5 pp margin. The expert also failed its own gate (criterion 1, and A1(b)).
- **Motor-τ recovery (acceptance #4).** It fails on 2 of 20 fresh drones. It degrades quickly once accelerometer noise is above the synthetic 0.02 g.
- **Drift fit.** It is tested only against its own generating model (an inverse crime), so it cannot answer the question the MLP needs answered: does drift grow like √T or like T over 4–12 s?
- **Battery randomisation.** It has a sampling bug: bat_kp is always at or above nominal.

There are no BLOCKERS.

## Findings

| # | severity | finding | one-line fix |
|---|---|---|---|
| M1 | MAJOR | The criteria 2–4 PASS carries almost no information in the official condition. On its own estimate the student is −6.3 pp behind the expert (−10 pp at 1.7–2.0 m), and the expert failed its gate. | State the on-estimate gap with its CI and the failed expert gate next to the PASS rows and in the Summary. Do not describe the student as matching the expert. |
| M2 | MAJOR | Motor-τ recovery is not robust. On fresh seeds τ_up misses ±15 % on 2 of 20 drones (+20.8 %, +16.6 %), each flagged `identifiable`. With 0.05 g accelerometer noise the pass rate falls to 62 %. The test uses one seed. | Report the multi-seed pass rate. Measure the real acc.z noise in C4's quiet hover and re-run the synthetic test at that level. Add a bootstrap CI over steps to the τ output. |
| M3 | MAJOR | The drift-σ test fits exactly the structure that generated the data (OU, τ 0.2 s, h/0.5 multiplier, no bias). A 30-s landing-spot fit cannot tell √T growth from T growth, which is what matters for 4–12 s segments. Touchdown error is not simulated. The 24-flight design was a post-hoc change. | Fly C1 at two durations (10 s and 30 s), fit σ√τ and a bias term together, and test on synthetic data that contains a bias. Read the true position at the end of the hover, not after touchdown. Label the 24-flight design post-hoc. |
| M4 | MAJOR | The Flow-deck model has a plausible magnitude but an optimistic shape. There is no low-frequency or bias term, and yaw drift is about 6× smaller than measured. Every truth-based number depends on it. | Add a slow bias term (1–3 cm/s, τ 5–30 s, or one per episode) and rebalance σ so the 30-s total stays the same. Widen yaw drift to about 0.1°/s. Treat truth-based success as provisional until C1/C2 data exist. |
| M5 | MAJOR | The `bat_kp` sampling is off-centre (`cfsim/params.py:182-183`). All draws are at or above nominal, and `scale=0` gives 24.0 instead of 21.8 W/N. Combined with the R and SoC0 ranges, 4.5–5 % of drones hover at ≤ 3.2 V and 34 % of training episodes touch 3.2 V. | Use `eta = 1.10 + scale*(U(1.0,1.2) - 1.10)`. Cap the R × kp corner until C4/C5 measure it. |
| m1 | MINOR | The cross-sim success test is "any 1-s run inside the segment", not the pre-registered "last 1.0 s". Criterion 5 is unchanged, but the cfsim rows are inflated (30.7→18.1 %, 26.0→15.0 %). | Use the last-1-s test, or label the deviation and quote both. |
| m2 | MINOR | The expert's anti-windup fix was developed on the same 64-case list that criterion 5 uses, and 127/127 has a 95 % lower bound of 97.1 %. | Report a fresh-seed run and the binomial CIs. The fresh-seed run below confirms the result. |
| m3 | MINOR | Wording problems in `docs/mlp.md`: "±3 %" scale, "no controller can beat the floor", "only differences from the firmware", criterion 1 shown as PASS in the diagnostic table. A1's definition is missing from `plan-mlp.md`. | Apply the corrections listed under m3. |
| m4 | MINOR | The documented "pieces" commands do not reproduce round0.npz (bc defaults to 12 epochs, DAgger uses 30). `--n`/`--batches` are ignored for round 0. Existing files in `--dir` are reused silently. | Add `--epochs 30` to the docs, honour or document `--n`, and print when a file is reused. |
| m5 | MINOR | The DAgger thrust-label fit gets worse each round: val RMS goes from 290 to about 4 900 u16. The expert's integrator state cannot be seen, but it can be computed from observations. | Give the student laptop-computable integrator features (∫(target − p̂) dt, ∫(v_sp − v̂) dt), or memory. Log the per-round val MSE in docs. |
| m6 | MINOR | `thrust_base` 41000 and the vz i-limit (±7500 u16) are justified only by cfsim's own hover map (a circular argument). Telemetry quantisation and vbat filtering are not modelled. | Check them against C4's hover thrust before the first student flight. |

### M1. Criteria 2–4 pass, but carry little information in the official condition

I recomputed the criteria from `models/fly/eval/*_full.npz` and `*_no_est.npz`. Segments were paired by
(episode, segment), and I checked that drone, n_targets, spawn, length and target_z are identical between the expert
and student files. The CIs come from an episode-clustered paired bootstrap with B = 4000.

| condition | metric | expert | student | student − expert (95 % CI) |
|---|---|---|---|---|
| full (official) | success, true position | 18.77 % | 16.52 % | **−2.25 pp (−2.74, −1.78)** |
| full | success on own estimate | 91.03 % | 84.78 % | **−6.25 pp (−6.95, −5.57)** |
| full | crash rate (episodes) | 0.317 % | 0.342 % | +0.02 pp (−0.05, +0.12) |
| full | hover RMS, median ratio | 0.1592 m | 0.1595 m | ×1.00 (0.99, 1.02) |
| full | median time-to-target, ratio | 1.85 s | 1.85 s | ×1.00 (0.99, 1.02) |
| estimator off | success | 99.77 % | 99.47 % | −0.30 pp (−0.43, −0.17) |
| estimator off | hover RMS, median ratio | 0.0220 m | 0.0259 m | **×1.18 (1.06, 1.32)** |

- All five criterion values match `results.json` exactly. Criteria 1–4 are computed as pre-registered.
- The docs' "−2.25 ± 0.23 pp" is the iid paired SE. The clustered CI is about the same width, so it is not
  misreported.
- The rms and ttt ratio CIs come from 600-episode resamples, so they are conservative.

The problem is interpretation:

- **The margin is mostly floor.** True-position success is capped near the estimator floor (24.5 %). A
  5 pp margin at an 18.8 % base rate is a 27 % relative margin. The pre-registration assumed an expert at ≥ 95 %.
- **The sensitive measure is outside the margin.** The measure that shows copying fidelity, success on the
  drone's own estimate, has a gap of −6.25 pp, and its whole CI lies beyond −5 pp.
- **The gap grows with height** (recomputed from the per-segment data):

  | target height | expert, on estimate | student, on estimate |
  |---|---|---|
  | 0.3–0.8 m | 98.9 % | 96.8 % |
  | 0.8–1.3 m | 96.8 % | 91.8 % |
  | 1.3–1.7 m | 86.5 % | 76.0 % |
  | 1.7–2.0 m | 70.9 % | 60.8 % |

- **The expert failed its own gate.** Criterion 1 gave 18.8 % and A1(b) gave 91.0 % (gate 95 %).
  `plan-mlp.md` says "If its success in cfsim is < 95 %, fix the expert … BEFORE collecting data". Data were
  collected anyway.
- **What the docs already disclose.** The Analysis section says "The true-position gap is small only because the
  estimator error masks it".
- **What overclaims.** The Summary line "passes criteria 2–4 in both the official condition and the
  estimator-off diagnostic", and the PASS rows in the criteria table, carry no qualifier.

**Fix:**
- Put the on-estimate gap and its CI in the Summary and in the criteria table, as a row labelled "not
  pre-registered, diagnostic: would FAIL a 5 pp margin".
- State that criteria 2–4 are measured against an expert that failed its gate.

### M2. Motor-τ recovery (acceptance #4) is fragile

The pre-registered tolerances in `tests/test_calib_recovery.py` match `plan-deploy.md` #4: τ ±15 %, rise ±15 %,
hover thrust ±2 %, drift σ ±30 %. No tolerance was loosened. However:

- **The test uses one seed.** `tests/test_calib_recovery.py:26` uses SEED = 21 for 2 drones.
- **Fresh seeds** (`ml_calib_fresh.py`, seeds 7001–7010, same perturbations as the test, 20 drones):

  | quantity | sd | max error | pass rate |
  |---|---|---|---|
  | hover thrust | 0.2 % | 0.7 % | 100 % |
  | τ_up | 7.1 % | **20.8 %** | **90 %** |
  | τ_down | 4.5 % | 14.4 % | 100 % |
  | rise | 2.7 % | 8.8 % | 100 % |
  | t50 | 3.6 % | 14.6 % | 100 % |

  - Both τ_up failures are the slow-motor drone: seed 7006 gave +20.8 % and seed 7007 gave +16.6 %, and both
    returned `identifiable: True`.
  - This contradicts "τ_up max 12 % … (40/40)" in `plan-deploy.md:119-120`.
- **Accelerometer noise** (`ml_calib_noise.py`, 16 drones per level):

  | acc.z noise (white, after the 30 Hz LPF) | τ_up pass | τ_down pass | τ_up sd |
  |---|---|---|---|
  | 0.02 g (synthetic default) | 100 % | 100 % | 5.7 % |
  | 0.05 g | 62 % | 69 % | 13 % |
  | 0.10 g | 38 % | 31 % | 26 % |

  - The synthetic default of 0.02 g is an assumption. Real in-flight acc.z noise includes prop vibration that
    aliases through the 1 kHz sampling, and its level after the 30 Hz LPF is unmeasured.
  - The fit also has the same structure as the generator: a first-order √thrust lag, the same LPF, the same
    battery compensation, the same drag model, and the same nominal parameters.
- **Rise test.** It compares the rise measured from the log with the rise on the truth of the same flight. That
  is a test of measurement validity, not of recovering a perturbed parameter. The inertia recovery is not
  pre-registered and has a ±25 % tolerance.

**Fix:**
- Make the recovery test multi-seed, or report its pass rate (about 90 % at 0.02 g).
- Make C4 log a quiet-hover acc.z segment, and re-run the synthetic recovery at the measured noise before
  trusting τ.
- Use longer or more steps (the docs already note τ_down bias with 0.3 s steps).
- Report a bootstrap-over-steps CI next to `identifiable`.

### M3. The drift-σ fit is an inverse crime and cannot answer the key question

**What the fit assumes.** `calib/fit.py:357-431` models the landing error as N(0, σ²·2τ∫max(1, h/0.5)² dt +
tape²) with τ fixed at 0.2 s. That is exactly cfsim's generator (`cfsim/estimator.py:88-107`).

**Fresh seeds, model equal to generator:**

| flights | sd | max error | CI coverage |
|---|---|---|---|
| 24 C1 flights | 8.2 % | 16.8 % | 10/10 |
| 12 C1 flights | 12.7 % | 26 % | 10/10 |

The 12-flight result is better than impl-calib's "12 flights: max 42 %", so the 24-flight requirement may be
over-cautious.

**τ mismatch probe** (generator τ = 1.0 s at the same σ√τ, 24 flights): sd 11.8 %, max 28.7 %. The fit absorbs
τ, as the docs say.

The problems:

- **No bias in the generator.** Real Flow-deck error has a persistent, low-frequency component (see M4). A bias
  b grows the error like b·T, while the OU model grows it like √T. Calibrated on 30-s hovers, the √T model
  predicts a 4-s drift √(30/4) ≈ 2.7× larger than a pure-bias truth would give. The 4–12 s accuracy limit is what
  decides whether 0.10 m is achievable, and the planned C1 cannot distinguish the two.
- **The measurement includes touchdown.** It is "landing spot − final estimate". On hardware the flow
  measurements become invalid below about 8 cm (PMW3901 minimum distance 80 mm; `mm_flow.c` floors z at
  0.1 m), and landing skids add error. The synthetic landing has neither.
- **The flight design changed after a failure.** `plan-deploy.md:64` specifies C1 as 30 s at three heights. The
  24-flight design (8 per height) was adopted after 12 flights missed ±30 %. It is disclosed, but not labelled
  as a post-hoc change.

**Fix:**
- Fly C1 at two durations (for example 10 s and 30 s), or log a camera track.
- Fit σ√τ plus a bias (or slow-OU) term, and add a synthetic test whose generator contains a bias.
- Take the true position at the end of the hover (camera or plumb line), not after touchdown. Alternatively,
  use the last estimate above 0.15 m.

### M4. Flow-deck error model: plausible magnitude, optimistic shape

**Model as implemented** (`cfsim/estimator.py:88-107`, `cfsim/params.py:59-62`):

- Per-axis OU velocity noise with σ = `est_vel_sigma`·max(1, h/0.5), where `est_vel_sigma` ~ U(0.015, 0.06) and
  τ = 0.2 s.
- A per-drone scale `est_vel_scale` ~ N(0, 0.03) clipped at ±0.08. This is not "±3 %" as the docs say.
- Yaw drift ~ N(0, 1°/min).
- No velocity bias.

**Implied per-axis 1σ drift** (`ml_flow_drift.py`; analytic OU integral; nominal σ, with the randomised range in
brackets):

| h | 4 s | 8 s | 12 s |
|---|---|---|---|
| 0.5 m | 3.7 cm [1.9–7.4] | 5.3 [2.7–10.6] | 6.5 [3.3–13.0] |
| 1.0 m | 7.4 [3.7–14.8] | 10.6 [5.3–21.2] | 13.0 [6.5–26.1] |
| 2.0 m | 14.8 [7.4–29.6] | 21.2 [10.6–42.4] | 26.1 [13.0–52.1] |

- **Scale term:** 3 cm per metre flown (1σ), so a 2.5 m move gives about 7.5 cm. It is comparable to the OU term
  at 0.5 m and minor at 2 m.
- **Validation of the docs:** these match the docs' "0.07 m after 4 s at 1 m" and the median hold-window
  |est − truth| of 0.15 m.

**Primary evidence:**

- **Bitcraze documentation and blog.** They give no drift number. They describe dead-reckoning divergence over
  low-texture floors and drift with yaw:
  https://www.bitcraze.io/2023/11/go-with-the-flow-relative-positioning-with-the-flow-deck/ and
  https://www.bitcraze.io/documentation/tutorials/getting-started-with-flow-deck/
- **Discussion #2118** (https://github.com/orgs/bitcraze/discussions/2118, verified by me through the GitHub API).
  This is a Brushless with Flow deck v2. The user reports "approximately ±10 cm position error" against about
  1 cm with OptiTrack, and Bitcraze calls it "a reasonable gap".
- **Firmware 2026.08.** In `flowdeck_v1v2.c`, `flowStdFixed` = 2.0 counts at 100 Hz. In `mm_flow.c`, Npix = 35,
  thetapix = 0.717 and FLOW_RESOLUTION = 0.1. The Kalman filter's assumed flow noise is therefore equivalent to
  white velocity noise ∝ h. Treated as white, it gives 4.1, 8.2 and 16.4 cm at 4 s for 0.5, 1 and 2 m. That is
  almost identical to the sim's nominal values, and it supports the h-proportional multiplier.
- **Friess, Niculescu et al. 2023** (arXiv 2309.03678). Onboard EKF with Flow deck v2 against Vicon at
  h = 0.6 m: pose RMSE 20–45 cm over minute-long flights. The OU model gives an xy RMS of 18–39 cm over 60–300 s,
  which is consistent.
- **McGuire, TU Delft PhD (SGBA).** Flow-deck heading drift of about 0.1°/s. cfsim uses 1°/min, about 6× smaller.

These items were gathered by a research helper. I re-verified #2118 and the firmware constants myself, but not
the paper numbers.

**Assessment:**

- **Magnitude:** plausible, neither clearly pessimistic nor optimistic, at least at 0.5–1 m over 4–30 s.
- **Shape:** optimistic. A zero-mean OU with τ = 0.2 s is a √T random walk. Real errors include biased,
  low-frequency terms that this model cannot represent:
  - texture-dependent drift
  - ToF bias, which acts as a δh/h scale error
  - tilt and lever-arm errors
  - yaw coupling

  A policy trained on this model never sees a persistent velocity bias.
- **Effect on the comparison:** it is the same for the expert and the student, since both act only on the
  estimate. So it does not bias the student-vs-expert comparison. It does make every truth-based number
  provisional.

**Fix:**
- Add a slow bias term and rebalance `est_vel_sigma` so the 30-s budget stays at about 10 cm at 0.5 m.
- Raise the yaw-drift spread to about 0.1°/s.
- Calibrate with M3's two-duration C1.

### M5. Battery randomisation: bat_kp bug and a 3.2 V corner (`ml_battery.py`)

**The sampling bug.** In `cfsim/params.py:182`, `eta = 1.0 + scale*(U(1.0,1.2) - 1.10)` gives eta ~ U(0.9, 1.1)
centred on 1.0. The intended centre is the nominal 1.10 (`params.py:50`: `24/1.10`).

- The randomised bat_kp lies in [21.82, 26.67] W/N with mean 24.08.
- **100 % of draws are ≥ nominal** (21.82).
- `sample_params(scale=0)` returns 24.0 instead of the nominal value.

**Hover terminal voltage at the drawn parameters** (training seed 1000; test seed 900001 is within 0.5 pp):

| quantity | value |
|---|---|
| nominal drone | 3.81 V at full charge, 1.97 A. Plausible: about 2 A matches a 250 mAh pack giving about 7 min. |
| full battery, worst draw | 3.18–3.22 V |
| full battery, share ≤ 3.4 V | 8–9 % |
| drawn SoC0 U[0.75, 1], median | 3.55 V |
| drawn SoC0, share ≤ 3.2 V | **4.5–5.0 %** |
| drawn SoC0, share ≤ 3.3 V | 14 % |
| drawn SoC0, share ≤ 3.4 V | 27 % |
| corner R > 0.30 Ω and kp > 25 W/N | 6.3–6.9 % of drones, which hover at 3.18–3.49 V even when full |

**Training data** (`data_r0.npz`, vbat feature):

- 7.1 % of rows are ≤ 3.2 V, and 29 % are ≤ 3.4 V. The minimum is 2.67 V.
- **33.6 % of episodes touch ≤ 3.2 V** at least once, mostly during takeoff and climb thrust peaks.
- 5.6 % of episodes spend more than half their time ≤ 3.2 V.

The cfsim cross-sim run shows vbat down to 2.77 V.

**Physical plausibility.** 0.35 Ω combined with +22 % electrical power fits a worn pack, not a healthy 250 mAh
cell. impl-calib reports a real 2.1+ hovering at about 3.7 V on a full battery, which I did not verify.

**Effect on the ML results** (test seeds, drones whose hover vbat at SoC0 is ≤ 3.3 V, 12.8 % of segments):

| policy | true success, sag / rest | on-estimate success, sag / rest | thrust ≥ 60000 share, sag / rest |
|---|---|---|---|
| expert | 18.6 / 18.8 % | 88.4 / 91.4 % | 4.7 / 3.2 % |
| student | 15.5 / 16.7 % | 82.9 / 85.0 % | — |

The effect is small. The larger exposure is for `deploy`'s 3.2 V landing trigger.

**Fix:**
- Change the line to `eta = 1.10 + scale*(rng.uniform(1.0, 1.2) - 1.10)`.
- Narrow R to about U[0.10, 0.25] or cap R·kp until C4/C5 measure them.
- Re-check `deploy`'s low-battery thresholds on the corrected distribution.

### m1. Cross-sim success definition differs from the pre-registration

The plan specifies "≤ 0.10 m continuously for 1.0 s **before the segment ends**". `refs/closed_loop_common.py:303-325`
counts the longest 1-s run anywhere in the segment (`best >= hold`). The `results.md` header states this, but
`docs/mlp.md` does not flag it as a deviation.

Re-scored with the plan's test (`ml_xsim_recheck.py`):

- All reference rows stay at 100 % for both policies, so **criterion 5 is unchanged**.
- The cfsim rows fall: expert 30.7 → **18.1 %**, student 26.0 → **15.0 %**. The plan-definition numbers match the
  FlyToTask numbers (18.8 / 16.5 %).
- The cfsim paired difference has a case-clustered 95 % CI of [−7.2, 0] pp under the plan's test, and [−10.4, 0]
  pp under the harness's test.

**Fix:** use the last-1-s test in `segment_metrics`, or label the deviation and quote both.

### m2. Criterion 5: in-sample expert tuning and resolution

**In-sample tuning.** The expert's anti-windup fix (i-limits, thrust_base) was motivated by z-overshoot failures
on the same 64-case list (seed 20261204), as documented in `plan-mlp.md` "Findings — impl-xsim". So the sentence
"the expert transfers … with no loss" (`docs/mlp.md:324`) is an in-sample statement.

**Fresh-seed check** (`ml_xsim_fresh.py`: 128 new cases, seed 777, 255 segments, telemetry noise ×1, 20 ms
delay, crazyflow and gpd-dyn at both masses plus cfsim-nominal):

- Expert and student both reach **255/255 in every row** under both success definitions. Criterion 5 replicates.

**Resolution.**
- 127/127 has a 95 % Clopper-Pearson lower bound of 97.1 %, and 255/255 has 98.6 %.
- So criterion 5 does discriminate at its 10 pp margin. It cannot resolve differences below about 3 pp.
- The docs' "no resolution above ~98 %" is fair.

**What the references do not test.** They are fed truth, delayed by one step, with vbat fixed at 3.8 V. They do
not test the student's behaviour under estimate noise. The docs say so in "Limits", so this is not an overclaim.

**Fix:** add the fresh-seed run and the Clopper-Pearson bounds to the Cross-sim section.

### m3. Wording and labelling in `docs/mlp.md` and `plan-mlp.md`

- **Flow scale.** Lines 198 and 234 say "±3 % flow-scale error". It is N(0, 3 %) clipped at ±8 %
  (`params.py:61`).
- **"No non-privileged controller can do better than the estimator floor"** (line 201). The floor depends on the
  path: σ scales with the *true* height, and the scale error with distance flown. A controller that flies its
  transits low, or moves less, accumulates less drift.
- **"These are the only differences from the firmware"** (line 102). It omits three differences, two of which are
  mentioned elsewhere:
  - The laptop yaw P loop.
  - The 60000 RPYT cap. The onboard position controller writes `actuatorThrust` uncapped up to 65535
    (`position_controller_pid.c` L266); the cap applies only because the output goes through send_setpoint.
  - Control runs on delayed radio telemetry instead of the onboard 100 Hz estimate. This difference is not
    mentioned at all.
- **Criterion 1 shown as PASS.** In the diagnostic table (line 147), "1. expert success ≥ 95 % … PASS" is
  amendment A1(a). Label it "A1(a), not criterion 1".
- **A1 placement.** A1 is clearly labelled post-hoc in `docs/mlp.md:153`, which is good. But `plan-mlp.md` contains
  only its results (L133), not its definition and date. Add an "Amendments (post-hoc)" section to the plan.

### m4. Reproducibility nits

All of the following reproduce exactly (`ml_repro.py`, about 30 s):

- The round-0 data for seed 1000: 2 453 276 rows, obs and labels bit-identical.
- The `round0.npz` weights from `data_r0.npz` with the DAgger recipe on MPS: max |ΔW| = 0, closed-loop
  validation 35.92 %.
- The test-seed 900001 evaluation for both policies: 16.84 / 14.85 %, identical to the stored per-segment data.

A dry run of `train.dagger` and the documented pieces (`collect`, `bc`, `eval`) ran without errors. The nits:

- **Wrong epochs.** `python -m train.bc …` (`docs/mlp.md:25`) uses the CLI default of 12 epochs
  (`train/bc.py:152`). DAgger trains with 30, so the pieces command does not reproduce `round0.npz`. The commands
  also use a bare `python`.
- **Ignored flags.** `train/dagger.py:63` hard-codes round 0 to 4096 × 2 episodes with seed 1000, and ignores
  `--n`/`--batches`.
- **Silent reuse.** `data_r*.npz` and `round0.npz` already in `--dir` are reused without any message.

**Fix:** add `--epochs 30` and `.venv/bin/` to the docs, honour or document `--n` for round 0, and print a
"reusing …" line.

### m5. The thrust-label fit degrades over DAgger rounds

Per-round validation MSE for thrust, in normalised units (from `round{r}.npz` meta and `log.json`):

| round | MSE | RMS (u16) |
|---|---|---|
| 0 | 1.7e-4 | about 290 |
| 1 | 0.019 | about 3 100 |
| 5 | 0.047 | about 4 900, roughly 12 % of hover |

The docs quote only the round-0 value (line 188). On the states the student visits, the expert's thrust depends
on its vz integrator, which can reach ±7500 u16 and which the MLP cannot see. This matches the height-dependent
copying gap in M1.

The integrators are deterministic functions of the observation history (∫(target − p̂) dt in the body-yaw frame,
and ∫(v_sp − v̂) dt). The laptop can therefore compute them on hardware too, so adding them as features would not
leak anything.

**Fix:** add these as obs features (obs spec v2), or use a small recurrent policy. Put the per-round MSE table in
the docs.

### m6. Expert constants justified by the sim itself

- **thrust_base 41000** is "the 2026.08 hover" taken from cfsim's own thrust map (`cfsim/params.py`
  `hover_thrust_u16`). That is plausible, but it is circular.
- **The vz integral limit 0.5** (±7500 u16) is sized for cfsim's mass and battery spread.
- **Telemetry differences.** cfsim does not quantise telemetry (stateEstimateZ is int16 mm, FP16 attitude and
  gyro in the compressed layout, `deploy/logblocks.py`). `pm.vbat` is the instantaneous terminal voltage. Both are
  far below the noise floor.

**Fix:** compare C4's measured hover thrust and its spread with 41000 ± 7500 before the first student flight.

## Verified OK

- **Expert port** (`runtime/expert.py` against `position_controller_pid.c` L193–277, `pid.c` L58–157 and
  `platform_defaults_cf2.h` L132–175 at 2026.08). All of the following match:
  - Gains: pos kp 2 (z ki 0.5), vel kp 25 (xy ki 1, z ki 15), kd and kff 0.
  - Limits: |v_xy| ≤ 1.1, |v_z| ≤ max(1, 0.5)·1.1, rp output limit 22° then constrained to 20°.
  - Thrust: vz output limit 32.767 (UINT16_MAX/2/1000), thrust = raw·1000 + base, at least 20000, clipped to
    0–65535.
  - PID update: the integral step is error·dt, then clamped (unless iLimit is 0), then multiplied by ki.
    The derivative is taken on the measurement.
  - Frame: body-yaw rotation on the estimated yaw in degrees. Sign: pitch = −PID(vx), sent as cflib +PID(vx).
  - Rate: 100 Hz, matching POSITION_RATE.

  The D filter and the reset details differ only in terms multiplied by kd = 0, so they have no effect. The
  three documented deviations are justified and disclosed:
  - takeoff guard: removes 21 % floor flips;
  - thrust_base: base is the firmware's own "hover" semantics;
  - i-limits: anti-windup for step targets, also confirmed in Crazyflow and gpd.

  I found no other silent difference beyond the m3 omissions.
- **Seeds disjoint.** Every env is seeded with `SeedSequence(seed)` and the task with `default_rng([seed,
  0xF1F0])`. Seeds used:
  - data: 1000 and 1001;
  - DAgger: 2100–2500;
  - validation: 3000;
  - expert diagnostics: 12345;
  - test: 900001–900004.

  `pick best` uses validation only.
- **Success on TRUE position.** `cfsim/task.py:260-272,188` uses `truth_takeoff_frame(info["truth"])`, with the
  origin at the takeoff spot at z_rest (`core.py:35-37`), the same frame as the estimate. The test is "every step
  of the last hold_s", no crash, full segment length, exactly as pre-registered.
- **No leakage.**
  - The student's input is `build_obs(log, target, last_action)` only.
  - `log` is the env's delayed telemetry, not truth.
  - The previous action is the *executed* action, both in training (`rollout.py:46`) and at inference
    (`mlp.py:85`).
  - The expert also acts on the same obs.
  - No integrator or other expert state reaches the student.
- **Fair comparison.** Expert and student run on identical seeds, drones, parameters, targets and noise streams.
  The paired fields check out, and the estimator floor agrees in 99.0 % of segments.
- **Cross-sim uses the same code.** It loads `runtime/mlp.py` and `obs.py` by path.
  - Replaying the logged inputs reproduces the recorded actions exactly in cfsim, cfsim-nominal and Crazyflow.
  - In the gpd venv, which has a different numpy, the replay matches to ≤ 2e-3° and ≤ 172 u16, from round-off
    passed through the previous-action feedback.
  - The 13 log fields are all real cflib log variables. The references feed truth and a constant vbat, which is
    disclosed.
- **Statistics in the docs.** "−2.25 ± 0.23 pp" and "−6.25 ± 0.32 pp" are correct iid paired SEs. Clustered CIs
  are in M1.
- **Calibration tolerances.** The thresholds in `tests/test_calib_recovery.py` are identical to the
  pre-registered ones, and no tolerance was loosened. Fresh seeds pass for hover thrust, rise, t50, τ_down and
  drift (24 and 12 flights).
- **Full test suite:** 174 passed.
