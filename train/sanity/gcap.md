# Fixed-wing manoeuvring load calibration

## Measurement

The load sweep flies the bandwidth-tuned LQR with the production Goal limiter,
RK4 dynamics, servo lag and motor lag. It uses each truth bank at its own
density, 1.1705 kg/m³ for Blue Mountains and 1.225 kg/m³ for Flat. The isolated
sweep uses level terrain and constant density to hold those conditions fixed.
The unopposed waypoint runs use the map terrain and the simulator's ISA density.

Each airframe starts at its lower, middle and upper LQR trim speeds. A fourth
start probes its nominal `V_omax`. A supplemental sweep brackets a converged
trim just below `V_omax` and records the remaining speed gap. Profiles include
level flight, pull-up and pushover steps and ramps, banked turns, a descent to
climb reversal, and combined bank and pitch requests. The reversal is a
single-aircraft input. The sweep samples guarded commands at 10 Hz and body-z
loads at 100 Hz. It records the first structural crossing and continues the
trace for load peaks while the aerodynamic model is valid.

The Goal interface has no force setpoint. For each guarded velocity pair, the
sweep estimates the requested normal load from flight-path rotation, course
rotation and the projection of gravity. The positive error is the highest
measured load minus the highest requested load within a trial. The negative
error is the lowest requested load minus the lowest measured load. Positive
errors indicate overshoot in both columns. Model-exit trials are censored at
the exit, and nominal endpoint trials with failed trim solves are flagged.
[Simulator spec §6](../../docs/plan-sim.md#6-the-fixed-wing-requirement-2)

## Root cause and fix

The previous guard bounded the change in vertical velocity using level-flight
kinematics. As the flight path steepened, the same velocity change rotated the
flight path farther. In a Blue Mountains middle-trim pushover ramp, airframe
`b4bfa572fb4968d9` went from 18.08 m/s at launch to 22.57 m/s at the load
minimum. The guarded reference reached −6.85 g and the model reached −4.51 g
at 1.80 s. The measured load was within the magnitude of the faulty command.
The previous guard also applied the full vertical and lateral allowances
independently. A combined request could therefore exceed its nominal cap even
at level flight.

The limiter now budgets the rotation of the flight path against the gravity
projection and uses the remainder of that same normal-load budget for course
changes. A negative normal load uses the negative structural reserve. The
existing speed, sideslip and propulsion bounds still constrain the same Goal
path. The guard acts on the kinematic reference. The flight model continues
to measure the actual structural load from body-z specific force.
[Fixed-wing Goal limiter](../../fixedwing/goal_limiter.py)

## Scripted sweep

The Mac CPU admitted 229 Blue Mountains airframes and 173 Flat airframes
through the runtime truth gates. Four additional Blue Mountains bank rows
failed the local Tier 1 recheck. The nominal `V_omax` trim converged for 3 and
28 airframes, respectively. `V_omax` estimates the thrust boundary between
continuation samples. In an independent 24-airframe sample per density,
seeding the trim from the upper production trim put every failed solve at
full throttle and still left force residuals above the trim tolerance.
Bracketing produced a converged upper-speed launch for every admitted design.
The median gap below `V_omax` was approximately 0.0025 m/s on both maps. The
largest gaps were 0.1632 m/s on Blue Mountains and 0.0920 m/s on Flat.

The baseline at fraction 0.50 recorded 149 structural crossings in 8,244
Blue Mountains trials and 123 in 6,228 Flat trials. They were all on the
negative side. Actual extrema, including the nominal endpoint probes, were
[−5.105, +2.969] g and [−4.944, +3.103] g. The most negative guarded reference
was −6.874 g on Blue Mountains and −6.842 g on Flat.

The baseline error distribution uses completed, non-level manoeuvres from
converged starting trims. Each cell gives nearest-rank P50 / P95 / P99 / P100
in g.

| Map | Trials | Positive error | Negative error |
| --- | ---: | --- | --- |
| Blue Mountains | 5,517 | −0.004 / 0.274 / 0.340 / 0.463 | 0.015 / 0.328 / 0.435 / 0.557 |
| Flat | 4,373 | −0.004 / 0.293 / 0.374 / 1.300 | 0.014 / 0.345 / 0.484 / 1.402 |

The revised results below use the three production trims plus the bracketed
upper-speed trim and include the supplemental banked pushover. Error
percentiles use the completed, non-level manoeuvres. Load extrema include
every trial through the last valid sample. The matched 0.50 sweep with the
original nine profiles and nominal endpoint also had zero crossings on
both maps. The banked pushover and noisy waypoint reruns include the final
sign-specific limit on the combined load.

| Map | Fraction | Trials | Structural | Model exit | Measured interval (g) | Positive error P50 / P95 / P99 / P100 (g) | Negative error P50 / P95 / P99 / P100 (g) |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Blue Mountains | 0.50 | 9,160 | 0 | 3 | [−0.820, +2.832] | −0.004 / 0.271 / 0.330 / 0.454 | 0.019 / 0.424 / 0.528 / 0.672 |
| Flat | 0.50 | 6,920 | 0 | 1 | [−0.946, +2.916] | −0.004 / 0.300 / 0.367 / 0.516 | 0.021 / 0.442 / 0.559 / 1.397 |
| Blue Mountains | 0.65 | 9,160 | 0 | 10 | [−1.258, +3.368] | −0.005 / 0.318 / 0.402 / 0.584 | 0.016 / 0.535 / 0.678 / 0.841 |
| Flat | 0.65 | 6,920 | 0 | 9 | [−1.407, +3.460] | −0.005 / 0.351 / 0.445 / 0.640 | 0.025 / 0.554 / 0.710 / 1.257 |

At fraction 0.50, the descent-to-climb reversal peaked at +2.818 g on Blue
Mountains and +2.888 g on Flat over the production trims and the converged
nominal endpoint trims. The revised guard's requested load stayed within
[−0.260, +2.400] g. Fraction 0.65 widened that reference interval to
[−0.638, +2.820] g. A separate 0.75 sweep with the nominal endpoints recorded
17 Flat structural crossings across seven airframes, reaching −1.595 and
+4.563 g. Blue Mountains recorded zero structural crossings at 0.75 in the
same protocol.

## Per-airframe bounds

The 0.65 sweep leaves materially different headroom across airframes. The
P100-derived positive reference ceilings span +3.216 to +3.799 g on Blue
Mountains and +3.160 to +3.795 g on Flat. The negative reference floors span
−1.481 to −0.679 g and −1.498 to −0.263 g, respectively. P100 uses the largest
observed error for each airframe and sign because a lower percentile would
exclude measured excursions from a structural bound. The bounds apply to
the sampled profiles and speeds. The noisy waypoint failures rule out using
them as general LQR tracking bounds. [Per-airframe estimates](../../fixedwing/bank/load_sweep_p100.jsonl)

## Unopposed waypoint flights

Each row uses 192 episodes at seed 11 with the same starts and bank assignment
before and after. Noise is applied to the fixed-wing teacher's latent actions,
with the AA Gaussian standard deviations of 0.062718 on Blue Mountains and
0.064713 on Flat. The measured RMS in bounded action coordinates was
0.0487–0.0499. The parked quad's Track is masked for the fixed-wing. Closest
approach is to the marker in 3D, sampled at 10 Hz and at terminal states.
[AA noise calibration](safety.md#one-noisy-teacher-at-a-time)

| Map | Guard and fraction | Noise | Structural | Ground | Model exit | Reached | Closest approach p50 / p95 (m) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Blue Mountains | Before, 0.50 | Clean | 0 | 0 | 0 | 161 | 7.41 / 23.81 |
| Blue Mountains | Revised, 0.50 | Clean | 0 | 0 | 0 | 161 | 7.41 / 23.83 |
| Blue Mountains | Revised, 0.65 | Clean | 0 | 0 | 0 | 162 | 7.41 / 23.07 |
| Blue Mountains | Before, 0.50 | Gaussian | 2 | 4 | 1 | 107 | 7.49 / 35.66 |
| Blue Mountains | Revised, 0.50 | Gaussian | 2 | 11 | 1 | 99 | 7.50 / 37.41 |
| Blue Mountains | Revised, 0.65 | Gaussian | 11 | 3 | 2 | 125 | 7.46 / 35.84 |
| Flat | Before, 0.50 | Clean | 0 | 0 | 0 | 149 | 7.44 / 27.35 |
| Flat | Revised, 0.50 | Clean | 0 | 0 | 0 | 149 | 7.44 / 27.35 |
| Flat | Revised, 0.65 | Clean | 0 | 0 | 0 | 149 | 7.44 / 27.43 |
| Flat | Before, 0.50 | Gaussian | 7 | 0 | 9 | 88 | 8.61 / 42.65 |
| Flat | Revised, 0.50 | Gaussian | 5 | 0 | 3 | 84 | 8.84 / 35.89 |
| Flat | Revised, 0.65 | Gaussian | 12 | 0 | 7 | 97 | 7.50 / 38.01 |

Two Blue Mountains noisy flights crossed +3.8 g on the first 100 Hz tick
after a change of Goal. The guarded load reference was −0.26 g in both. The
actual loads reached +3.83 and +3.93 g, and the main outboard symmetric
surface moved about 0.10 rad in each lane on that tick. Re-evaluating those same
post-step rigid states with the previous actuators gave +1.99 and +1.59 g.
Replaying each LQR tick with horizontal Goal speed increased to match the
actual airspeed, while holding the Goal's vertical velocity, still crossed
the limit. The actuator transient is enough to explain those two crossings.
The angular guard caps the commanded flight path, while the airframe feels
the direct aerodynamic force of the LQR's surface motion.

The waypoint runs cover unopposed flight. Opposed outcomes and aircraft
contact measurements are outside this validation.

## Open decisions and handoff

- **OPEN** The shared 0.50 fraction remains provisional. A kinematic reference
  bound needs additional evidence for direct actuator-induced loads under
  rapid reversals before the teacher, limiter and soft guard can share a
  measured replacement. The 0.65 candidate increased structural failures in
  noisy waypoint flights.
- **OPEN** The sweep uses a five-interval ramp, 15 additional observation
  intervals and an offline batch size of 16 airframes. These are unsourced
  measurement settings in `SweepConfig`. The observed bounds cover this
  sweep and the tested noise level.
- **OPEN** The existing course-error to sideslip model, trim-based speed slew
  and zero-net-work descent estimate remain limitations of the reference
  guard. The exact thrust-limit launch could not be trimmed for every design.

`SimConfig.load_reserve_fraction` is still a scalar. `GameEnv` passes it to
the fixed-wing slots, teacher view and load-proximity cost. The per-airframe
results are keyed by bank density and design hash. Consuming them in all three
paths would require the simulator owner to expose the calibrated bounds on the
fixed-wing capability view and pass the negative rule bound into `limit_goal`.
The new argument defaults to the agreed −1.52 g structural limit.

## Reproduce

From the repository root, use the assembled surrogate checkpoint and both
checked-in truth banks.

```bash
uv sync --extra aero --extra data --extra dev
cat aerodeck/checkpoints/deploy-all.pt.part-* > aerodeck/checkpoints/deploy-all.pt
uv run --no-sync python -m fixedwing.load_sweep --trimmed-endpoint \
  --fraction 0.5 --fraction 0.65 --out runs/gcap/load_sweep.jsonl
uv run --no-sync python -m fixedwing.load_sweep --fraction 0.75 \
  --out runs/gcap/nominal_endpoint_075.jsonl
uv run --no-sync python -m train.sanity.evaluate --device cpu --seed 11 \
  --episodes 192 --out runs/gcap/unopposed
```

Each sweep line identifies the density, truth bank digest, design hashes,
profiles and speed cases. The flight arrays are indexed by design, profile
and speed. `positive_reference_p100_g` and `negative_reference_p100_g` align
with the design hashes. The P100 headroom estimate for each airframe subtracts
its maximum positive overshoot from +3.8 g and adds its maximum negative
overshoot to −1.52 g. Clamp each overshoot at zero before calculating the
bounds. The calculation uses the completed manoeuvres with converged
starting trims.

To repeat the noisy waypoint measurement, use AA's `bounded()` transform and
Gaussian perturbation with `train.sanity.common.make_env(..., opposed=False,
auto_reset=False)`. Reset the environment with `pool.bank[torch.arange(192)
% len(pool.bank)]`, seed the latent-noise generator with 11, and send the
perturbed fixed-wing Goal and `parked_goal(views)` at each step. Record the
distance from `env.fw.state.pos` to `views["fixedwing"]["marker"]` on reset
and after each step and retain the minimum per lane. For the candidate run,
pass a simulator config containing `{"load_reserve_fraction": 0.65}`.
[AA perturbation code](safety.md#reproduce)

The baseline uses the Goal limiter from commit `c0ff696`. To replay that
comparison in a separate Python process, load the historical limiter before the
sweep imports it. This leaves the working tree intact.

```bash
uv run --no-sync python - --fraction 0.5 --out runs/gcap/baseline.jsonl <<'PY'
import subprocess

import fixedwing.goal_limiter as limiter

source = subprocess.check_output(
    ["git", "show", "c0ff696:fixedwing/goal_limiter.py"], text=True,
)
exec(compile(source, "c0ff696:fixedwing/goal_limiter.py", "exec"), vars(limiter))

from fixedwing.load_sweep import main

main()
PY
```
