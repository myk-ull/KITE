# Fixed-wing LQR evaluation

**Verdict. LQR is not good enough as the frozen low level.** On the 24 historical
truth designs, tuning cut physical terminations from 173 to 68 across 576 flights
per pilot. Conventional curved tracking and tailless structural limits still
blocked the freeze.

## Run the evaluation

From the repository root, install `uv sync --extra aero --extra data --extra dev` and assemble
`aerodeck/checkpoints/deploy-all.pt` as described in the [checkpoint README](../../aerodeck/checkpoints/README.md).

```sh
uv run --no-sync python -m fixedwing.eval_pilot --device cuda --terrain blue_mountains \
  --out runs/pilot-blue-mountains.json
OMP_NUM_THREADS=2 uv run --no-sync python -m fixedwing.eval_pilot --device cpu --terrain flat \
  --designs-per-layout 2 --scenario 'level-*' --out runs/pilot-flat.json
```

The default compares both pilots on up to 50 candidates per family and source, with seed 0. The
pool applies its runtime gates before flight. `--truth-bank` and `--surrogate-bank` select
explicit artifacts at the map's density. If a legacy truth artifact lacks embedded decks, pack
it offline using `python -m aerodeck.validate.confirm --pack-bank`. The harness reports a
missing source and exits nonzero. Truth and surrogate rows run in separate batches.

Reproduce the historical site sample on aether using its isolated evaluation directory.

```sh
cd ~/airleague-job-n-historical
PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  ~/aerodeck-venv/bin/python -m fixedwing.eval_pilot --device cuda --terrain blue_mountains \
  --truth-bank runs/site-truth-cached.pt --surrogate-bank ~/airleague-job-d/runs/job-d/bank_v0.pt \
  --checkpoint ~/cfsim-aerodeck/data/bulk1/deploy-all.pt --designs-per-layout 8 \
  --out runs/site-reproduce.json
```

## Method

- Both variants start from the same trim, pose and charge. The harness advances the shipped
  `FixedWing` body with the simulator's density callback, terrain and 100 Hz clock. It holds
  each finite Goal for exactly ten physics ticks.
- Level picks each of the three trim probes. The climb and descend Goals step altitude by
  25 m. The moving-straight Goal begins 25 m cross-track. The moving turn is one 60 s lap
  at the middle trim speed. The figure-8 adds a lap of opposite curvature. The time windows
  use the 30 s Tier 1 reference flight as their base unit. Non-marker scenarios start 90 m
  above the map's highest sample on Blue Mountains and above ground on flat terrain.
- The waypoint grid crosses five clockwise bearings from an initial north heading with
  1, 2 and 3 km distances. The marker approach starts south of the marker at the configured
  maximum start range and normal starting AGL. The point-target budget follows plan-sim §8.4.
- Error is the 3D norm of position or velocity error at each 10 Hz sample. Point-target
  capture uses P2's 7.5 m horizontal radius at 100 Hz. A moving Goal enters the 7.5 m 3D
  radius at a 10 Hz sample. An aligned start is already captured at time zero. The
  last-half fraction inside the radius measures sustained moving-Goal tracking.
- Point Goals request zero velocity. The velocity error there is the aircraft's speed during
  the approach. Flight ends at first capture or a physical termination. The terminal counts
  preserve simultaneous physical events. The saturation denominator is active 100 Hz ticks.
  Stall margin is the neutral, zero-sideslip attached-flow lift-peak angle at current
  airspeed minus the actual angle of attack. It is sampled at 10 Hz.
- The run JSON includes a per-second median and p95 with live samples grouped by layout and
  scenario. Early terminations shorten the tracking samples, so compare these quantiles
  alongside the terminal rates. The game scale is 7.5 m to reach and 25 m to tag, both
  horizontal. A large 3D tracking error can still coincide with a horizontal reach.
  [P2](../../docs/plan-tasks.md)

## Guidance change

The baseline uses the historical 8 s position, 3 s heading and 8 s climb time constants.
The bandwidth variant forms the continuous closed-loop matrix `A - B K` at each trim
probe. It uses the largest left/right eigenvector participation in roll, pitch and forward
speed to select one pole for each channel. The pole's exponential decay rate, `-Re(λ)`,
is a bandwidth proxy. A singular modal basis uses the slowest decay. The pilot interpolates
the three rates at its current airspeed.

Beard and McLain describe each successive loop as having a “bandwidth a factor of 5 to 10
times smaller in frequency” (ch. 6, p. 96, with the design rule on p. 97). This candidate
uses 5× for course, height and along-track position and another 5× from course to
cross-track position. [Small Unmanned Aircraft, pp. 96–97](https://valeriyvan.com/assets/docs/Book%20Small%20unmanned%20aircraft%20Theory%20and%20Practice%20by%20Randal%20W%20Beard%20Timothy%20W%20McLain.pdf#page=113)

If the selected decay rates are σ_roll, σ_pitch and σ_speed, the time constants
are 5/σ_roll for course, 5/σ_pitch for height, 5/σ_speed along track and
25/σ_roll cross-track with the default separation.

The pilot schedules trim feedforward at the requested airspeed and the feedback gain at
current airspeed. It keeps requested airspeed between the first and last trim probes,
limits bank using the level-turn load and minimum trim speed, and includes the body
rates for a coordinated turn. It clamps each installed surface and throttle to the
deck's published control ranges. The pilot estimates course-rate feedforward from
the direction change between adjacent nonzero Goal velocities at 10 Hz. The
estimate expires after one brain interval without a new direction.

Pool integration requires a device-resident `DeckSlots.guidance_rates` row of shape
`(n_trim, 3)` per design. During registration,
`guidance_rates(deck.A[keep], deck.B[keep], deck.K[keep])` in `fixedwing.pilot`
computes that row. The harness supplies it through its evaluation pool. A runtime
pool without the field selects the historical guidance and clamps its commands.
The `baseline=True` comparison keeps the historical commands and uses the
body's existing actuator clamp. The controller version is `lqr-0.3`. Native
replay validation checks the pilot hash, so existing logs need the pilot
version recorded in their manifest.

## Open decisions

- The historical 8 s position, 3 s heading and 8 s climb constants have no source.
  They remain available for the baseline and for pools pending the slot rates.
- The moving-target curvature has no specified game envelope. The 60 s lap is
  an evaluation setting exposed as `--lap-s`. The figure-8 uses two laps.
- The harness inherits the simulator's provisional 90 m start AGL and 250 m
  maximum start range, which await the S4 calibration.

## Measured results

Blue Mountains runs used aether's RTX 3090 and PyTorch 2.15.0+cu132. The historical
deck builder and gate came from `f79233d5c8e4`. The remaining flight code and active
trust region were the same for the paired runs. The truth sample used regenerated tables
from the published historical site snapshot on aether. Its packed copy contained 417 cached
rows from the 1,227-row source. Candidates re-passed that gate before flight.
Both sources drew up to eight rows per family with seed 0.

An earlier sweep with the in-progress continuation builder and current pool admitted
0/24 historical candidates per source. All 48 failed the Tier 1 and legacy step gates.
The measured flight results below apply to the historical gate. The v0.3 bank and
pool gate still need a paired run after they agree on the Tier 1 fields. The first v0.3
truth snapshot inspected for this evaluation carried 19 embedded decks and the six
v0.3 truth flags. The current pool still indexes the removed `step_test_ok` flag.

| Blue Mountains source | Designs | Flights per pilot | Physical terminations | Waypoints captured | Marker captured |
| --- | ---: | ---: | ---: | ---: | ---: |
| truth | 24 | 576 | 173/576 → 68/576 | 209/360 → 261/360 | 24/24 → 20/24 |
| surrogate | 30 | 720 | 263/720 → 195/720 | 232/450 → 271/450 | 24/30 → 20/30 |

Across truth layouts, moving-turn position p95 was 51.9–279.0 m before and 1.2–56.8 m after. On the figure-8 it was 55.4–283.8 m before and 1.3–122.4 m after.
Climb-step capture was 8/24 → 5/24 and descend-step capture was 2/24 → 0/24.

Baseline truth event counts were 0 ground, 0 structural, 173 model exit and 0 non-finite.
Bandwidth truth event counts were 0 ground, 15 structural, 53 model exit and 0 non-finite.

The tuned tandem and tailless layouts held the moving turn inside 7.5 m throughout the
second half. Conventional truth reached that radius in 69% of late turn samples and
17.5% on the figure-8. Its figure-8 p95 rose to 122.4 m even as its model exits fell to zero.
Four tailless designs exceeded the structural limit on the marker approach. All eight
tailless designs hit that limit on the descent step and three did so on the climb.
Conventional and tandem altitude steps stayed about one tag radius from the Goal.
Waypoint captures improved while 53 flights across the suite still left the model.

The flat CPU smoke ran middle-trim level flight across 8 sea-level surrogate designs. Layout p95 position error was 0.4–7.3 m before and 0.4–4.9 m after, with 0 → 0 physical terminations.

The in-progress v0.3 site **surrogate** snapshot also ran the three level and three
moving scenarios. The runtime admitted 21 designs across four families. Physical
terminations rose from 13/126 to 16/126. Across families, moving-turn p95 fell from
45.3–556.8 m to 1.5–2.1 m among scored samples. Tandem flights accounted for all 16
tuned terminations. The source and time series are in
`aether:~/airleague-job-n/runs/current-site-surrogate.json`.

### Blue Mountains truth decks

Each cell lists baseline → bandwidth. Position, velocity and capture time show median/p95.
Capture lists the number of lanes that entered the radius and then the time quantiles in seconds.
Terminal rates are ground/structural/model-exit/non-finite percentages. Surface and throttle
are command-saturation percentages. Alpha margin is median/p05 in degrees. Late reach is the
percentage of live second-half samples inside the 7.5 m 3D radius.

<details><summary>conventional</summary>

| Scenario | N | Position m | Velocity m/s | Capture n (s) | Terminal rates % | Surface | Throttle | Alpha margin ° | Late reach |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| level-low | 8 | 1.4/3.0 → 1.3/3.2 | 0.10/0.16 → 0.10/0.16 | 8 (0.0/0.0) → 8 (0.0/0.0) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 14.3/13.0 → 14.3/12.7 | 100.0% → 100.0% |
| level-mid | 8 | 0.6/2.1 → 0.6/2.1 | 0.06/0.11 → 0.04/0.12 | 8 (0.0/0.0) → 8 (0.0/0.0) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 14.5/13.3 → 14.5/13.3 | 100.0% → 100.0% |
| level-high | 8 | 0.7/3.7 → 0.7/1.8 | 0.07/0.58 → 0.05/0.09 | 8 (0.0/0.0) → 8 (0.0/0.0) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 14.7/13.3 → 14.7/13.3 | 93.9% → 100.0% |
| waypoint-000-1000m | 8 | 529.1/953.3 → 501.3/950.6 | 10.33/16.40 → 10.34/16.36 | 4 (95.5/97.9) → 8 (96.2/97.9) | 0.0/0.0/50.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 14.7/13.4 → 14.7/13.4 | 0.0% → 0.0% |
| waypoint-000-2000m | 8 | 1172.4/1919.5 → 1002.0/1901.1 | 10.33/16.43 → 10.33/16.39 | 3 (193.3/196.8) → 8 (192.8/196.4) | 0.0/0.0/62.5/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 14.7/13.4 → 14.7/13.4 | 0.0% → 0.0% |
| waypoint-000-3000m | 8 | 1798.0/2888.0 → 1502.5/2851.3 | 10.33/16.61 → 10.33/16.39 | 2 (239.5/290.5) → 8 (289.5/294.9) | 0.0/0.0/75.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 14.7/13.4 → 14.7/13.4 | 0.0% → 0.0% |
| waypoint-045-1000m | 8 | 707.0/995.6 → 509.7/962.2 | 16.36/16.42 → 10.33/16.36 | 1 (63.5/63.5) → 8 (97.8/99.6) | 0.0/0.0/87.5/0.0 → 0.0/0.0/0.0/0.0 | 1.0% → 0.0% | 0.0% → 0.0% | 19.1/13.2 → 14.7/13.4 | 0.0% → 0.0% |
| waypoint-045-2000m | 8 | 1216.6/1992.6 → 1009.7/1915.4 | 16.42/16.62 → 10.33/16.39 | 1 (123.8/123.8) → 8 (194.4/198.1) | 0.0/0.0/87.5/0.0 → 0.0/0.0/0.0/0.0 | 0.6% → 0.0% | 0.0% → 0.0% | 19.2/13.5 → 14.7/13.4 | 0.0% → 0.0% |
| waypoint-045-3000m | 8 | 1726.0/2989.6 → 1510.8/2865.5 | 16.44/16.74 → 10.33/16.39 | 1 (183.6/183.6) → 8 (291.0/296.6) | 0.0/0.0/87.5/0.0 → 0.0/0.0/0.0/0.0 | 0.4% → 0.0% | 0.0% → 0.0% | 19.2/13.8 → 14.7/13.4 | 0.0% → 0.0% |
| waypoint-090-1000m | 8 | 594.0/1000.0 → 552.8/996.1 | 16.42/17.24 → 10.33/16.38 | 1 (65.2/65.2) → 3 (96.3/100.6) | 0.0/0.0/87.5/0.0 → 0.0/0.0/0.0/0.0 | 6.3% → 0.1% | 0.0% → 0.0% | 19.2/14.2 → 14.7/13.4 | 0.0% → 0.0% |
| waypoint-090-2000m | 8 | 1095.4/1999.8 → 1043.6/1968.7 | 16.42/16.92 → 10.33/16.39 | 1 (125.9/125.9) → 6 (198.0/201.1) | 0.0/0.0/87.5/0.0 → 0.0/0.0/0.0/0.0 | 3.5% → 0.0% | 0.0% → 0.0% | 19.2/14.5 → 14.7/13.4 | 0.0% → 0.0% |
| waypoint-090-3000m | 8 | 1601.0/2999.5 → 1541.5/2919.9 | 16.42/16.69 → 10.33/16.39 | 1 (186.0/186.0) → 6 (293.7/297.9) | 0.0/0.0/87.5/0.0 → 0.0/0.0/0.0/0.0 | 2.4% → 0.0% | 0.0% → 0.0% | 19.2/15.1 → 14.7/13.4 | 0.0% → 0.0% |
| waypoint-135-1000m | 8 | 602.2/1009.8 → 641.2/1041.3 | 16.42/18.65 → 10.33/16.39 | 1 (68.2/68.2) → 1 (65.4/65.4) | 0.0/0.0/87.5/0.0 → 0.0/0.0/0.0/0.0 | 9.7% → 0.1% | 0.0% → 0.0% | 19.2/13.7 → 14.7/13.4 | 0.6% → 0.0% |
| waypoint-135-2000m | 8 | 1102.7/2006.6 → 1122.0/2024.1 | 16.42/17.89 → 10.33/16.39 | 1 (128.9/128.9) → 2 (159.5/189.5) | 0.0/0.0/87.5/0.0 → 0.0/0.0/0.0/0.0 | 5.4% → 0.0% | 0.0% → 0.0% | 19.2/14.5 → 14.7/13.4 | 0.0% → 0.0% |
| waypoint-135-3000m | 8 | 1603.9/3004.2 → 1611.5/3003.6 | 16.42/17.25 → 10.33/16.39 | 1 (189.6/189.6) → 3 (279.9/296.3) | 0.0/0.0/87.5/0.0 → 0.0/0.0/0.0/0.0 | 3.8% → 0.0% | 0.0% → 0.0% | 19.2/15.4 → 14.7/13.4 | 0.0% → 0.0% |
| waypoint-180-1000m | 8 | 624.4/1036.3 → 755.5/1115.1 | 16.42/19.80 → 10.33/16.39 | 1 (71.2/71.2) → 1 (66.7/66.7) | 0.0/0.0/87.5/0.0 → 0.0/0.0/0.0/0.0 | 11.2% → 0.1% | 0.0% → 0.0% | 19.2/13.6 → 14.7/13.4 | 0.0% → 0.0% |
| waypoint-180-2000m | 8 | 1123.4/2014.2 → 1232.1/2090.0 | 16.41/18.73 → 10.33/16.39 | 1 (132.0/132.0) → 1 (127.5/127.5) | 0.0/0.0/87.5/0.0 → 0.0/0.0/0.0/0.0 | 6.4% → 0.0% | 0.0% → 0.0% | 19.2/14.4 → 14.7/13.4 | 0.0% → 0.0% |
| waypoint-180-3000m | 8 | 1624.6/3009.3 → 1713.5/3062.5 | 16.41/17.76 → 10.33/16.39 | 1 (192.8/192.8) → 2 (242.7/291.7) | 0.0/0.0/87.5/0.0 → 0.0/0.0/0.0/0.0 | 4.5% → 0.0% | 0.0% → 0.0% | 19.2/14.9 → 14.7/13.4 | 0.3% → 0.0% |
| climb-step | 8 | 25.7/26.5 → 25.4/26.1 | 0.15/0.30 → 0.05/0.16 | 0 (—) → 0 (—) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 14.6/13.4 → 14.5/13.3 | 0.0% → 0.0% |
| descend-step | 8 | 24.5/25.3 → 24.5/24.9 | 0.17/0.60 → 0.06/0.22 | 0 (—) → 0 (—) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 14.6/13.4 → 14.5/13.3 | 0.0% → 0.0% |
| moving-straight | 8 | 22.1/30.2 → 5.8/24.9 | 0.49/2.07 → 0.68/1.93 | 2 (14.0/16.4) → 8 (14.6/15.5) | 0.0/0.0/37.5/0.0 → 0.0/0.0/0.0/0.0 | 0.1% → 0.0% | 0.0% → 0.0% | 14.4/13.2 → 14.6/13.3 | 33.1% → 99.3% |
| moving-turn | 8 | 22.5/51.9 → 8.9/56.8 | 4.46/6.05 → 1.06/4.31 | 8 (0.0/0.0) → 8 (0.0/0.0) | 0.0/0.0/87.5/0.0 → 0.0/0.0/0.0/0.0 | 0.1% → 0.0% | 0.0% → 0.0% | 17.5/13.3 → 15.1/13.6 | 0.0% → 69.0% |
| moving-figure-8 | 8 | 48.9/55.4 → 19.4/122.4 | 4.68/6.69 → 1.81/9.78 | 8 (0.0/0.0) → 8 (0.0/0.0) | 0.0/0.0/87.5/0.0 → 0.0/0.0/0.0/0.0 | 0.1% → 0.0% | 0.0% → 0.0% | 19.2/13.3 → 15.0/13.3 | 2.8% → 17.5% |
| marker | 8 | 128.9/238.8 → 128.6/238.6 | 10.18/14.88 → 10.08/15.19 | 8 (23.9/24.3) → 8 (24.0/24.3) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 15.0/13.6 → 14.9/13.5 | 0.0% → 0.0% |

</details>

<details><summary>tandem</summary>

| Scenario | N | Position m | Velocity m/s | Capture n (s) | Terminal rates % | Surface | Throttle | Alpha margin ° | Late reach |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| level-low | 8 | 1.9/2.9 → 0.7/2.5 | 0.08/0.20 → 0.11/0.17 | 8 (0.0/0.0) → 8 (0.0/0.0) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 12.8/12.4 → 12.6/12.2 | 100.0% → 100.0% |
| level-mid | 8 | 0.6/1.0 → 0.2/0.5 | 0.03/0.10 → 0.02/0.05 | 8 (0.0/0.0) → 8 (0.0/0.0) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 16.8/16.8 → 16.8/16.8 | 100.0% → 100.0% |
| level-high | 8 | 0.5/1.6 → 0.9/3.2 | 0.05/0.09 → 0.09/0.21 | 8 (0.0/0.0) → 8 (0.0/0.0) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 18.6/18.4 → 18.6/18.3 | 100.0% → 100.0% |
| waypoint-000-1000m | 8 | 495.9/954.1 → 497.9/954.7 | 15.78/16.17 → 15.85/16.17 | 8 (64.7/66.0) → 8 (64.4/65.7) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 18.3/15.6 → 18.3/16.1 | 0.0% → 0.0% |
| waypoint-000-2000m | 8 | 998.4/1907.9 → 1000.2/1908.1 | 15.94/16.17 → 15.93/16.17 | 8 (127.3/129.4) → 8 (127.0/129.0) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 18.4/17.2 → 18.4/17.3 | 0.0% → 0.0% |
| waypoint-000-3000m | 8 | 1502.9/2860.1 → 1503.9/2859.9 | 15.97/16.25 → 15.96/16.17 | 8 (189.7/192.1) → 8 (189.3/191.5) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 18.4/17.8 → 18.4/17.8 | 0.0% → 0.0% |
| waypoint-045-1000m | 8 | 499.3/961.8 → 499.2/959.2 | 15.83/16.17 → 15.85/16.17 | 8 (65.2/66.3) → 8 (64.6/65.9) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.3% | 0.0% → 0.0% | 18.3/15.5 → 18.3/16.0 | 0.0% → 0.0% |
| waypoint-045-2000m | 8 | 1000.4/1915.8 → 1000.4/1911.9 | 15.94/16.17 → 15.93/16.17 | 8 (127.8/129.9) → 8 (127.3/129.4) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.1% | 0.0% → 0.0% | 18.4/17.3 → 18.4/17.2 | 0.0% → 0.0% |
| waypoint-045-3000m | 8 | 1505.0/2867.2 → 1504.8/2863.3 | 15.97/16.18 → 15.96/16.17 | 8 (190.2/192.6) → 8 (189.7/192.1) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.1% | 0.0% → 0.0% | 18.4/17.9 → 18.4/17.9 | 0.0% → 0.0% |
| waypoint-090-1000m | 8 | 511.7/985.8 → 509.7/982.1 | 15.97/16.93 → 15.93/16.17 | 8 (66.9/68.0) → 7 (65.6/66.9) | 0.0/0.0/0.0/0.0 → 0.0/0.0/12.5/0.0 | 0.1% → 1.3% | 0.0% → 0.0% | 18.4/15.2 → 18.3/15.6 | 0.1% → 0.0% |
| waypoint-090-2000m | 8 | 1011.3/1944.0 → 1008.4/1930.6 | 15.97/16.53 → 15.93/16.17 | 8 (129.7/131.7) → 8 (128.4/131.2) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.1% → 0.5% | 0.0% → 0.0% | 18.4/17.4 → 18.4/16.8 | 0.0% → 0.0% |
| waypoint-090-3000m | 8 | 1513.5/2893.8 → 1510.2/2881.0 | 15.97/16.30 → 15.93/16.17 | 8 (192.1/195.0) → 8 (191.0/194.7) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.1% → 0.4% | 0.0% → 0.0% | 18.4/18.1 → 18.4/18.0 | 0.0% → 0.0% |
| waypoint-135-1000m | 8 | 535.8/1012.9 → 519.9/1002.1 | 16.00/18.31 → 15.96/16.27 | 7 (70.2/71.1) → 7 (67.0/68.4) | 0.0/0.0/12.5/0.0 → 0.0/0.0/12.5/0.0 | 0.7% → 1.3% | 0.0% → 0.0% | 18.4/14.7 → 18.3/15.5 | 0.2% → 0.4% |
| waypoint-135-2000m | 8 | 1035.4/1995.5 → 1020.0/1955.4 | 15.97/17.52 → 15.96/16.17 | 7 (132.4/134.7) → 7 (129.6/132.0) | 0.0/0.0/12.5/0.0 → 0.0/0.0/12.5/0.0 | 0.3% → 0.7% | 0.0% → 0.0% | 18.4/17.4 → 18.4/16.6 | 0.1% → 0.1% |
| waypoint-135-3000m | 8 | 1535.6/2945.8 → 1520.6/2904.7 | 15.97/16.84 → 15.96/16.17 | 7 (195.2/198.5) → 7 (192.2/195.6) | 0.0/0.0/12.5/0.0 → 0.0/0.0/12.5/0.0 | 0.2% → 0.4% | 0.0% → 0.0% | 18.4/18.0 → 18.4/17.9 | 0.1% → 0.0% |
| waypoint-180-1000m | 8 | 565.0/1040.1 → 530.5/1012.5 | 15.97/19.10 → 15.96/16.52 | 6 (74.0/74.8) → 7 (68.5/69.9) | 0.0/0.0/25.0/0.0 → 0.0/0.0/12.5/0.0 | 1.2% → 1.2% | 0.0% → 0.0% | 18.4/15.0 → 18.4/15.4 | 0.0% → 0.6% |
| waypoint-180-2000m | 8 | 1063.9/2020.3 → 1030.6/1977.4 | 15.97/18.11 → 15.96/16.26 | 6 (136.2/138.1) → 7 (131.1/133.4) | 0.0/0.0/25.0/0.0 → 0.0/0.0/12.5/0.0 | 0.6% → 0.6% | 0.0% → 0.0% | 18.4/17.4 → 18.4/16.4 | 0.1% → 0.2% |
| waypoint-180-3000m | 8 | 1563.5/3001.3 → 1531.6/2926.0 | 15.97/17.16 → 15.96/16.18 | 6 (198.4/201.9) → 7 (193.6/197.1) | 0.0/0.0/25.0/0.0 → 0.0/0.0/12.5/0.0 | 0.4% → 0.4% | 0.0% → 0.0% | 18.4/18.0 → 18.4/17.8 | 0.0% → 0.0% |
| climb-step | 8 | 24.7/25.0 → 24.6/24.9 | 0.03/0.07 → 0.09/0.21 | 0 (—) → 0 (—) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 16.8/16.7 → 16.7/16.6 | 0.0% → 0.0% |
| descend-step | 8 | 24.7/25.7 → 23.9/24.7 | 0.17/0.73 → 0.15/0.42 | 0 (—) → 0 (—) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 17.0/16.7 → 17.0/16.8 | 0.0% → 0.0% |
| moving-straight | 8 | 2.6/24.5 → 2.4/23.7 | 0.79/2.03 → 0.40/2.68 | 8 (11.3/11.7) → 8 (9.0/9.1) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 16.9/16.8 → 16.8/16.8 | 100.0% → 100.0% |
| moving-turn | 8 | 49.7/66.9 → 1.1/1.2 | 4.74/5.99 → 0.10/0.14 | 8 (0.0/0.0) → 8 (0.0/0.0) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 18.6/17.0 → 16.8/16.8 | 0.0% → 100.0% |
| moving-figure-8 | 8 | 50.8/67.3 → 1.1/1.7 | 4.90/7.12 → 0.10/0.17 | 8 (0.0/0.0) → 8 (0.0/0.0) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 18.6/17.2 → 16.8/16.8 | 1.2% → 100.0% |
| marker | 8 | 122.7/239.3 → 124.4/239.3 | 14.64/16.24 → 15.03/16.45 | 8 (17.0/17.5) → 8 (16.7/17.4) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 18.1/15.1 → 18.2/14.9 | 0.0% → 0.0% |

</details>

<details><summary>tailless</summary>

| Scenario | N | Position m | Velocity m/s | Capture n (s) | Terminal rates % | Surface | Throttle | Alpha margin ° | Late reach |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| level-low | 8 | 1.4/3.2 → 0.5/1.5 | 0.08/0.29 → 0.04/0.14 | 8 (0.0/0.0) → 8 (0.0/0.0) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 7.0/5.3 → 7.1/5.1 | 98.3% → 100.0% |
| level-mid | 8 | 0.9/1.3 → 0.3/0.5 | 0.04/0.13 → 0.01/0.04 | 8 (0.0/0.0) → 8 (0.0/0.0) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 15.9/15.1 → 15.9/15.1 | 100.0% → 100.0% |
| level-high | 8 | 2.0/3.6 → 0.4/0.6 | 0.13/0.18 → 0.01/0.06 | 8 (0.0/0.0) → 8 (0.0/0.0) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 1.2% | 17.8/17.1 → 17.8/17.1 | 100.0% → 100.0% |
| waypoint-000-1000m | 8 | 510.6/959.5 → 502.7/959.7 | 28.64/30.28 → 29.61/30.65 | 8 (35.7/36.5) → 8 (34.5/35.1) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 30.1% | 17.6/16.0 → 17.6/16.1 | — → — |
| waypoint-000-2000m | 8 | 1012.8/1918.8 → 1003.2/1916.2 | 29.61/30.65 → 29.95/30.65 | 8 (68.9/70.3) → 8 (67.6/68.9) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 15.4% | 17.6/16.1 → 17.6/16.6 | — → — |
| waypoint-000-3000m | 8 | 1513.0/2874.9 → 1503.4/2869.2 | 29.95/30.65 → 30.10/30.65 | 8 (102.0/104.1) → 8 (100.7/102.7) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 10.3% | 17.6/16.3 → 17.6/17.0 | — → — |
| waypoint-045-1000m | 8 | 511.9/968.0 → 514.1/974.7 | 28.54/30.00 → 29.95/30.29 | 6 (36.5/37.4) → 4 (34.7/34.9) | 0.0/0.0/25.0/0.0 → 0.0/0.0/50.0/0.0 | 0.3% → 1.6% | 0.0% → 31.5% | 17.6/15.9 → 17.9/16.2 | — → — |
| waypoint-045-2000m | 8 | 1025.7/1932.0 → 1013.9/1932.8 | 29.59/30.42 → 30.10/30.29 | 7 (69.6/71.0) → 4 (67.8/68.3) | 0.0/0.0/12.5/0.0 → 0.0/0.0/50.0/0.0 | 0.1% → 0.8% | 0.0% → 16.2% | 17.8/16.1 → 17.9/16.5 | — → — |
| waypoint-045-3000m | 8 | 1526.2/2890.6 → 1513.7/2887.6 | 29.78/30.42 → 30.10/30.29 | 7 (102.8/104.8) → 4 (101.0/101.6) | 0.0/0.0/12.5/0.0 → 0.0/0.0/50.0/0.0 | 0.1% → 0.6% | 0.0% → 10.9% | 17.9/16.2 → 17.9/17.1 | — → — |
| waypoint-090-1000m | 8 | 547.7/993.4 → 527.2/992.8 | 28.90/29.61 → 29.95/30.29 | 3 (39.3/39.8) → 4 (35.4/35.6) | 0.0/0.0/62.5/0.0 → 0.0/0.0/50.0/0.0 | 1.3% → 2.1% | 0.0% → 31.9% | 17.8/15.9 → 17.9/15.8 | — → — |
| waypoint-090-2000m | 8 | 1075.4/1977.8 → 1027.6/1957.4 | 29.42/30.28 → 30.10/30.29 | 4 (72.1/73.6) → 4 (68.5/69.0) | 0.0/0.0/50.0/0.0 → 0.0/0.0/50.0/0.0 | 0.7% → 1.1% | 0.0% → 16.6% | 17.9/16.4 → 17.9/16.4 | — → — |
| waypoint-090-3000m | 8 | 1576.2/2950.4 → 1527.4/2911.0 | 29.95/30.29 → 30.10/30.29 | 4 (105.1/106.8) → 4 (101.7/102.3) | 0.0/0.0/50.0/0.0 → 0.0/0.0/50.0/0.0 | 0.5% → 0.7% | 0.0% → 11.2% | 17.9/16.8 → 17.9/16.9 | — → — |
| waypoint-135-1000m | 8 | 596.0/1015.7 → 539.4/1005.2 | 28.42/30.30 → 29.69/30.29 | 3 (44.8/44.8) → 5 (36.6/36.8) | 0.0/0.0/62.5/0.0 → 0.0/0.0/37.5/0.0 | 1.4% → 2.0% | 4.3% → 30.8% | 17.8/15.9 → 18.0/15.4 | — → — |
| waypoint-135-2000m | 8 | 1129.5/2009.7 → 1039.1/1979.7 | 29.44/30.28 → 29.95/30.29 | 4 (76.7/78.6) → 5 (69.8/70.5) | 0.0/0.0/50.0/0.0 → 0.0/0.0/37.5/0.0 | 0.8% → 1.1% | 2.6% → 16.2% | 17.9/16.8 → 18.0/16.3 | — → — |
| waypoint-135-3000m | 8 | 1630.5/3001.6 → 1539.2/2934.0 | 29.95/30.29 → 30.05/30.29 | 4 (109.6/111.7) → 5 (103.0/104.2) | 0.0/0.0/50.0/0.0 → 0.0/0.0/37.5/0.0 | 0.6% → 0.7% | 2.0% → 11.0% | 17.9/17.0 → 18.0/17.1 | — → — |
| waypoint-180-1000m | 8 | 662.8/1070.1 → 560.8/1020.5 | 28.08/30.63 → 29.95/30.29 | 3 (50.0/51.4) → 4 (37.7/37.8) | 0.0/0.0/62.5/0.0 → 0.0/0.0/50.0/0.0 | 1.3% → 2.8% | 3.7% → 31.2% | 17.8/16.0 → 17.9/15.0 | — → — |
| waypoint-180-2000m | 8 | 1200.5/2056.6 → 1060.4/2005.8 | 29.32/30.29 → 30.10/30.29 | 4 (82.6/83.4) → 4 (70.8/71.1) | 0.0/0.0/50.0/0.0 → 0.0/0.0/50.0/0.0 | 0.8% → 1.5% | 2.1% → 16.7% | 17.9/16.4 → 17.9/16.1 | — → — |
| waypoint-180-3000m | 8 | 1701.8/3046.5 → 1559.6/2973.4 | 29.95/30.29 → 30.10/30.29 | 4 (115.4/116.3) → 4 (103.9/104.4) | 0.0/0.0/50.0/0.0 → 0.0/0.0/50.0/0.0 | 0.6% → 1.0% | 1.5% → 11.4% | 17.9/16.4 → 17.9/16.5 | — → — |
| climb-step | 8 | 14.1/21.6 → 4.0/16.2 | 1.11/3.00 → 0.65/7.42 | 8 (21.3/23.5) → 5 (12.1/12.5) | 0.0/0.0/0.0/0.0 → 0.0/37.5/0.0/0.0 | 0.0% → 0.2% | 0.0% → 0.0% | 16.0/14.9 → 16.3/15.2 | 57.2% → 100.0% |
| descend-step | 8 | 25.2/43.1 → 25.0/25.0 | 3.04/4.71 → 0.32/0.32 | 2 (28.5/28.7) → 0 (—) | 0.0/0.0/0.0/0.0 → 0.0/100.0/0.0/0.0 | 0.0% → 31.1% | 0.0% → 0.0% | 15.9/14.4 → 19.7/19.7 | 2.7% → — |
| moving-straight | 8 | 3.2/24.4 → 1.2/22.6 | 0.86/1.96 → 0.24/3.36 | 8 (11.6/12.4) → 8 (6.8/7.5) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 15.9/15.1 → 15.9/15.1 | 100.0% → 100.0% |
| moving-turn | 8 | 122.9/279.0 → 0.9/1.3 | 12.35/22.76 → 0.09/0.14 | 8 (0.0/0.0) → 8 (0.0/0.0) | 0.0/0.0/25.0/0.0 → 0.0/0.0/0.0/0.0 | 0.1% → 0.0% | 20.6% → 0.0% | 17.6/15.7 → 15.9/15.0 | 0.0% → 100.0% |
| moving-figure-8 | 8 | 123.5/283.8 → 0.9/1.3 | 12.87/24.04 → 0.10/0.19 | 8 (0.0/0.0) → 8 (0.0/0.0) | 0.0/0.0/37.5/0.0 → 0.0/0.0/12.5/0.0 | 0.1% → 0.1% | 14.1% → 0.0% | 17.6/15.8 → 15.8/15.0 | 0.1% → 100.0% |
| marker | 8 | 129.1/240.4 → 125.5/241.2 | 25.32/26.73 → 27.65/31.45 | 8 (9.8/9.9) → 4 (9.0/9.1) | 0.0/0.0/0.0/0.0 → 0.0/50.0/0.0/0.0 | 0.0% → 0.2% | 0.0% → 30.0% | 17.0/15.9 → 17.7/16.3 | — → — |

</details>

### Blue Mountains surrogate decks

Each cell lists baseline → bandwidth. Position, velocity and capture time show median/p95.
Capture lists the number of lanes that entered the radius and then the time quantiles in seconds.
Terminal rates are ground/structural/model-exit/non-finite percentages. Surface and throttle
are command-saturation percentages. Alpha margin is median/p05 in degrees. Late reach is the
percentage of live second-half samples inside the 7.5 m 3D radius.

<details><summary>conventional</summary>

| Scenario | N | Position m | Velocity m/s | Capture n (s) | Terminal rates % | Surface | Throttle | Alpha margin ° | Late reach |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| level-low | 8 | 0.3/1.8 → 0.5/3.0 | 0.03/0.12 → 0.07/0.27 | 8 (0.0/0.0) → 8 (0.0/0.0) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 13.6/12.8 → 13.6/13.0 | 100.0% → 100.0% |
| level-mid | 8 | 0.4/0.8 → 0.5/0.9 | 0.03/0.09 → 0.03/0.08 | 8 (0.0/0.0) → 8 (0.0/0.0) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 14.1/13.7 → 14.1/13.7 | 100.0% → 100.0% |
| level-high | 8 | 0.5/1.0 → 0.6/1.3 | 0.05/0.16 → 0.05/0.11 | 8 (0.0/0.0) → 8 (0.0/0.0) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 14.4/14.0 → 14.4/14.0 | 100.0% → 100.0% |
| waypoint-000-1000m | 8 | 501.4/950.1 → 492.7/949.3 | 9.73/10.24 → 9.68/10.24 | 8 (101.4/104.9) → 8 (103.1/106.4) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 14.5/13.9 → 14.4/13.4 | 0.1% → 0.1% |
| waypoint-000-2000m | 8 | 1001.1/1900.3 → 992.6/1899.8 | 9.73/10.24 → 9.72/10.24 | 8 (203.0/210.3) → 8 (204.8/211.8) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 14.5/14.0 → 14.4/13.6 | 0.0% → 0.0% |
| waypoint-000-3000m | 8 | 1500.9/2850.3 → 1492.4/2849.7 | 9.73/10.24 → 9.72/10.24 | 8 (304.6/315.8) → 8 (306.5/317.2) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 14.5/14.0 → 14.5/13.7 | 0.0% → 0.0% |
| waypoint-045-1000m | 8 | 528.7/977.9 → 498.4/959.0 | 10.02/10.56 → 9.68/10.24 | 4 (100.8/104.2) → 8 (104.3/107.7) | 0.0/0.0/50.0/0.0 → 0.0/0.0/0.0/0.0 | 3.7% → 0.0% | 0.0% → 0.0% | 14.9/13.6 → 14.3/13.4 | 0.0% → 0.1% |
| waypoint-045-2000m | 8 | 1028.0/1941.4 → 998.5/1910.3 | 10.02/10.37 → 9.72/10.24 | 4 (200.4/206.8) → 8 (205.9/213.1) | 0.0/0.0/50.0/0.0 → 0.0/0.0/0.0/0.0 | 1.9% → 0.0% | 0.0% → 0.0% | 15.0/13.9 → 14.4/13.6 | 0.0% → 0.0% |
| waypoint-045-3000m | 8 | 1528.4/2902.2 → 1498.2/2860.7 | 10.02/10.29 → 9.72/10.24 | 4 (299.9/309.4) → 8 (307.6/318.4) | 0.0/0.0/50.0/0.0 → 0.0/0.0/0.0/0.0 | 1.3% → 0.0% | 0.0% → 0.0% | 15.0/14.1 → 14.5/13.6 | 0.0% → 0.0% |
| waypoint-090-1000m | 8 | 1000.0/1000.0 → 516.7/988.9 | 9.34/9.84 → 9.68/10.24 | 0 (—) → 8 (108.2/111.5) | 0.0/0.0/100.0/0.0 → 0.0/0.0/0.0/0.0 | 74.8% → 2.2% | 0.0% → 0.0% | 14.1/13.3 → 14.3/13.4 | — → 0.0% |
| waypoint-090-2000m | 8 | 2000.0/2000.0 → 1016.0/1943.8 | 9.34/9.84 → 9.72/10.24 | 0 (—) → 8 (209.5/216.8) | 0.0/0.0/100.0/0.0 → 0.0/0.0/0.0/0.0 | 74.8% → 1.1% | 0.0% → 0.0% | 14.1/13.3 → 14.4/13.5 | — → 0.0% |
| waypoint-090-3000m | 8 | 3000.0/3000.0 → 1516.1/2894.6 | 9.34/9.84 → 9.72/10.24 | 0 (—) → 8 (311.1/322.1) | 0.0/0.0/100.0/0.0 → 0.0/0.0/0.0/0.0 | 74.6% → 0.8% | 0.0% → 0.0% | 14.1/13.3 → 14.5/13.6 | — → 0.0% |
| waypoint-135-1000m | 8 | 1003.3/1005.8 → 576.8/1018.2 | 9.30/9.73 → 9.51/9.97 | 0 (—) → 1 (112.3/112.3) | 0.0/0.0/100.0/0.0 → 0.0/0.0/62.5/0.0 | 97.2% → 3.2% | 0.0% → 0.0% | 14.1/13.1 → 14.3/13.0 | — → 0.0% |
| waypoint-135-2000m | 8 | 2003.3/2005.8 → 1061.1/2005.3 | 9.30/9.73 → 9.68/9.97 | 0 (—) → 3 (219.6/222.8) | 0.0/0.0/100.0/0.0 → 0.0/0.0/62.5/0.0 | 97.2% → 1.7% | 0.0% → 0.0% | 14.1/13.1 → 14.3/13.1 | — → 0.0% |
| waypoint-135-3000m | 8 | 3003.3/3005.8 → 1561.0/2976.3 | 9.30/9.73 → 9.68/9.97 | 0 (—) → 3 (322.9/327.8) | 0.0/0.0/100.0/0.0 → 0.0/0.0/62.5/0.0 | 97.2% → 1.1% | 0.0% → 0.0% | 14.1/13.1 → 14.4/13.5 | — → 0.0% |
| waypoint-180-1000m | 8 | 1003.8/1007.3 → 641.9/1062.3 | 9.13/9.46 → 9.72/10.56 | 0 (—) → 0 (—) | 0.0/0.0/100.0/0.0 → 0.0/0.0/25.0/0.0 | 100.0% → 5.3% | 0.0% → 0.0% | 12.2/11.3 → 14.5/12.8 | — → 0.0% |
| waypoint-180-2000m | 8 | 2003.8/2007.3 → 1101.5/2040.7 | 9.13/9.46 → 9.72/10.24 | 0 (—) → 4 (221.8/223.5) | 0.0/0.0/100.0/0.0 → 0.0/0.0/25.0/0.0 | 100.0% → 2.7% | 0.0% → 0.0% | 12.2/11.3 → 14.5/13.5 | — → 0.0% |
| waypoint-180-3000m | 8 | 3003.8/3007.3 → 1596.4/3020.0 | 9.13/9.46 → 9.72/10.24 | 0 (—) → 5 (322.4/326.9) | 0.0/0.0/100.0/0.0 → 0.0/0.0/25.0/0.0 | 100.0% → 1.8% | 0.0% → 0.0% | 12.2/11.3 → 14.5/13.6 | — → 0.0% |
| climb-step | 8 | 25.5/25.8 → 25.2/25.5 | 0.11/0.39 → 0.04/0.08 | 0 (—) → 0 (—) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 14.3/13.8 → 14.1/13.7 | 0.0% → 0.0% |
| descend-step | 8 | 24.9/25.2 → 24.8/25.0 | 0.12/0.43 → 0.02/0.06 | 0 (—) → 0 (—) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 14.3/13.8 → 14.1/13.7 | 0.0% → 0.0% |
| moving-straight | 8 | 6.2/24.8 → 15.7/25.0 | 1.47/3.94 → 0.49/1.10 | 8 (8.4/9.9) → 2 (21.8/27.7) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 1.6% → 0.0% | 0.0% → 0.0% | 14.1/12.5 → 14.1/13.7 | 85.2% → 13.8% |
| moving-turn | 8 | 16.3/29.6 → 12.1/31.4 | 1.87/3.04 → 1.03/2.62 | 8 (0.0/0.0) → 8 (0.0/0.0) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 14.6/13.7 → 13.8/12.7 | 0.0% → 26.9% |
| moving-figure-8 | 8 | 17.2/30.7 → 22.6/75.9 | 1.96/4.52 → 1.42/6.70 | 8 (0.0/0.0) → 8 (0.0/0.0) | 0.0/0.0/75.0/0.0 → 0.0/0.0/12.5/0.0 | 3.7% → 2.0% | 0.0% → 0.0% | 14.6/13.2 → 13.9/12.6 | 0.7% → 1.6% |
| marker | 8 | 128.8/238.9 → 129.9/238.2 | 9.73/10.22 → 9.06/9.46 | 8 (25.1/25.8) → 8 (26.7/26.8) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 14.9/14.0 → 14.2/13.6 | 0.0% → 0.0% |

</details>

<details><summary>twin-fin</summary>

| Scenario | N | Position m | Velocity m/s | Capture n (s) | Terminal rates % | Surface | Throttle | Alpha margin ° | Late reach |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| level-low | 8 | 5.4/20.5 → 3.8/6.0 | 0.96/2.15 → 0.31/1.11 | 8 (0.0/0.0) → 8 (0.0/0.0) | 0.0/0.0/25.0/0.0 → 0.0/0.0/0.0/0.0 | 0.1% → 0.0% | 0.0% → 0.0% | 9.8/8.8 → 9.5/8.7 | 51.0% → 100.0% |
| level-mid | 8 | 15.3/44.0 → 4.4/10.2 | 1.21/2.93 → 0.51/1.42 | 8 (0.0/0.0) → 8 (0.0/0.0) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 14.1/13.6 → 14.6/13.9 | 0.0% → 70.0% |
| level-high | 8 | 2.8/9.0 → 3.3/9.9 | 0.26/0.67 → 0.41/0.64 | 8 (0.0/0.0) → 8 (0.0/0.0) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 13.8/13.7 → 14.3/13.8 | 81.2% → 63.1% |
| waypoint-000-1000m | 8 | 527.2/971.5 → 572.2/987.6 | 15.69/15.99 → 15.77/16.09 | 5 (65.1/65.2) → 2 (65.0/66.1) | 0.0/0.0/37.5/0.0 → 0.0/0.0/75.0/0.0 | 0.5% → 2.4% | 0.0% → 0.0% | 13.8/13.6 → 13.8/10.4 | 0.0% → 0.3% |
| waypoint-000-2000m | 8 | 1029.1/1942.1 → 1072.9/1968.3 | 15.85/16.09 → 15.85/16.09 | 5 (128.0/128.2) → 2 (127.6/129.1) | 0.0/0.0/37.5/0.0 → 0.0/0.0/75.0/0.0 | 0.3% → 1.3% | 0.0% → 0.0% | 13.8/13.6 → 13.8/11.6 | 0.0% → 0.2% |
| waypoint-000-3000m | 8 | 1528.9/2908.7 → 1572.7/2948.3 | 15.87/16.09 → 15.85/16.09 | 5 (190.9/191.2) → 2 (190.2/192.2) | 0.0/0.0/37.5/0.0 → 0.0/0.0/75.0/0.0 | 0.2% → 0.9% | 0.0% → 0.0% | 13.8/13.7 → 13.8/12.3 | 0.0% → 0.1% |
| waypoint-045-1000m | 8 | 558.0/983.4 → 997.1/999.3 | 15.62/15.96 → 11.34/12.81 | 4 (66.8/67.7) → 0 (—) | 0.0/0.0/50.0/0.0 → 0.0/0.0/100.0/0.0 | 1.1% → 100.0% | 0.0% → 0.0% | 13.8/13.6 → 5.6/-6.5 | 0.0% → — |
| waypoint-045-2000m | 8 | 1072.0/1957.0 → 1997.1/1999.3 | 15.83/16.09 → 11.35/12.81 | 4 (129.7/130.6) → 0 (—) | 0.0/0.0/50.0/0.0 → 0.0/0.0/100.0/0.0 | 0.6% → 100.0% | 0.0% → 0.0% | 13.8/13.6 → 5.6/-6.4 | 0.0% → — |
| waypoint-045-3000m | 8 | 1581.7/2924.4 → 2997.1/2999.3 | 15.85/16.09 → 11.35/12.81 | 4 (192.7/193.5) → 0 (—) | 0.0/0.0/50.0/0.0 → 0.0/0.0/100.0/0.0 | 0.4% → 100.0% | 0.0% → 0.0% | 13.8/13.6 → 5.6/-6.4 | 0.0% → — |
| waypoint-090-1000m | 8 | 702.2/1001.4 → 1001.0/1002.2 | 15.56/16.06 → 11.09/12.81 | 1 (69.2/69.2) → 0 (—) | 0.0/0.0/87.5/0.0 → 0.0/0.0/100.0/0.0 | 6.1% → 100.0% | 0.0% → 0.0% | 14.4/13.1 → 2.0/-35.8 | 0.0% → — |
| waypoint-090-2000m | 8 | 1215.7/2001.1 → 2000.9/2002.2 | 15.97/16.09 → 11.09/12.81 | 1 (131.3/131.3) → 0 (—) | 0.0/0.0/87.5/0.0 → 0.0/0.0/100.0/0.0 | 3.6% → 100.0% | 0.0% → 0.0% | 14.4/13.6 → 2.0/-35.8 | 0.0% → — |
| waypoint-090-3000m | 8 | 1718.3/3000.8 → 3000.9/3002.2 | 16.07/16.09 → 11.09/12.81 | 1 (193.4/193.4) → 0 (—) | 0.0/0.0/87.5/0.0 → 0.0/0.0/100.0/0.0 | 2.6% → 100.0% | 0.0% → 0.0% | 14.5/13.7 → 2.0/-35.8 | 0.0% → — |
| waypoint-135-1000m | 8 | 691.9/1020.9 → 1004.1/1008.5 | 15.00/17.08 → 11.04/12.81 | 1 (77.2/77.2) → 0 (—) | 0.0/0.0/87.5/0.0 → 0.0/0.0/100.0/0.0 | 7.8% → 100.0% | 0.0% → 0.0% | 14.5/12.6 → 1.8/-35.7 | 0.0% → — |
| waypoint-135-2000m | 8 | 1213.7/2017.5 → 2004.1/2008.5 | 15.89/16.83 → 11.04/12.81 | 1 (138.4/138.4) → 0 (—) | 0.0/0.0/87.5/0.0 → 0.0/0.0/100.0/0.0 | 4.7% → 100.0% | 0.0% → 0.0% | 14.5/13.9 → 1.8/-35.7 | 0.0% → — |
| waypoint-135-3000m | 8 | 1715.5/3013.9 → 3004.1/3008.5 | 16.06/16.17 → 11.04/12.81 | 1 (200.3/200.3) → 0 (—) | 0.0/0.0/87.5/0.0 → 0.0/0.0/100.0/0.0 | 3.3% → 100.0% | 0.0% → 0.0% | 14.5/14.1 → 1.8/-35.7 | 0.0% → — |
| waypoint-180-1000m | 8 | 581.3/1015.5 → 1011.0/1016.0 | 15.81/16.29 → 12.66/13.01 | 6 (71.0/71.5) → 0 (—) | 0.0/0.0/25.0/0.0 → 0.0/0.0/100.0/0.0 | 0.8% → 38.2% | 0.0% → 0.0% | 13.9/13.7 → 8.6/-18.2 | 0.0% → — |
| waypoint-180-2000m | 8 | 1080.2/2001.3 → 2011.0/2015.9 | 15.88/16.09 → 12.66/13.01 | 6 (133.9/134.3) → 0 (—) | 0.0/0.0/25.0/0.0 → 0.0/0.0/100.0/0.0 | 0.4% → 38.2% | 0.0% → 0.0% | 13.8/13.7 → 8.6/-18.2 | 0.0% → — |
| waypoint-180-3000m | 8 | 1579.5/2966.3 → 3011.0/3015.9 | 15.89/16.09 → 12.66/13.01 | 6 (196.9/197.3) → 0 (—) | 0.0/0.0/25.0/0.0 → 0.0/0.0/100.0/0.0 | 0.3% → 38.2% | 0.0% → 0.0% | 13.8/13.7 → 8.6/-18.2 | 0.0% → — |
| climb-step | 8 | 41.1/54.7 → 24.8/31.2 | 2.38/3.76 → 1.21/2.27 | 0 (—) → 0 (—) | 0.0/0.0/25.0/0.0 → 0.0/0.0/37.5/0.0 | 0.0% → 1.3% | 0.0% → 0.0% | 14.2/13.6 → 13.0/12.0 | 0.0% → 0.0% |
| descend-step | 8 | 32.9/42.5 → 28.4/47.0 | 1.17/3.43 → 1.45/2.58 | 0 (—) → 0 (—) | 0.0/0.0/12.5/0.0 → 0.0/0.0/12.5/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 14.2/13.7 → 15.9/14.5 | 0.0% → 0.0% |
| moving-straight | 8 | 30.3/54.9 → 15.9/27.7 | 1.74/3.67 → 1.12/2.37 | 0 (—) → 2 (16.0/17.4) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 14.1/13.6 → 15.0/13.8 | 0.0% → 9.0% |
| moving-turn | 8 | 62.9/111.0 → 13.9/21.2 | 6.75/10.59 → 1.37/1.94 | 8 (0.0/0.0) → 8 (0.0/0.0) | 0.0/0.0/75.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 14.2/13.6 → 14.6/13.8 | 0.0% → 2.3% |
| moving-figure-8 | 8 | 51.5/109.0 → 17.6/35.8 | 5.95/10.15 → 1.54/3.46 | 8 (0.0/0.0) → 8 (0.0/0.0) | 0.0/0.0/75.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 14.2/13.6 → 15.3/14.0 | 1.4% → 0.0% |
| marker | 8 | 119.0/241.1 → 130.4/245.0 | 14.66/16.93 → 14.22/16.57 | 2 (16.8/16.9) → 4 (17.6/18.0) | 0.0/0.0/75.0/0.0 → 0.0/0.0/50.0/0.0 | 1.5% → 4.1% | 0.0% → 0.0% | 14.5/14.0 → 14.3/10.9 | 0.0% → 0.0% |

</details>

<details><summary>tandem</summary>

| Scenario | N | Position m | Velocity m/s | Capture n (s) | Terminal rates % | Surface | Throttle | Alpha margin ° | Late reach |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| level-low | 6 | 2.5/5.4 → 3.1/15.4 | 0.25/0.65 → 0.59/1.85 | 6 (0.0/0.0) → 6 (0.0/0.0) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 8.1/7.8 → 8.1/7.7 | 100.0% → 71.4% |
| level-mid | 6 | 4.5/7.9 → 2.3/5.0 | 0.50/1.38 → 0.34/1.24 | 6 (0.0/0.0) → 6 (0.0/0.0) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 14.4/14.0 → 14.1/13.9 | 84.7% → 100.0% |
| level-high | 6 | 2.4/5.2 → 1.9/3.4 | 0.19/0.22 → 0.12/0.18 | 6 (0.0/0.0) → 6 (0.0/0.0) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 3.9% → 0.0% | 0.0% → 0.0% | 20.1/16.5 → 20.0/16.6 | 100.0% → 100.0% |
| waypoint-000-1000m | 6 | 495.3/960.9 → 497.9/956.7 | 23.25/24.40 → 25.01/25.93 | 5 (44.2/62.6) → 6 (41.0/60.4) | 0.0/0.0/16.7/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 14.6% | 0.0% → 1.3% | 18.0/11.9 → 19.8/13.0 | 0.0% → 0.0% |
| waypoint-000-2000m | 6 | 1003.9/1922.3 → 1001.3/1911.5 | 23.99/25.24 → 25.80/25.95 | 5 (85.5/122.1) → 6 (79.7/117.8) | 0.0/0.0/16.7/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 14.9% | 0.0% → 0.6% | 18.5/14.4 → 20.0/14.6 | 0.0% → 0.0% |
| waypoint-000-3000m | 6 | 1511.7/2876.3 → 1501.7/2865.3 | 23.99/25.76 → 25.81/25.95 | 5 (126.6/181.3) → 6 (118.4/175.2) | 0.0/0.0/16.7/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 14.9% | 0.0% → 0.4% | 18.5/15.5 → 20.1/16.2 | 0.0% → 0.0% |
| waypoint-045-1000m | 6 | 490.3/961.0 → 509.7/968.4 | 23.70/24.22 → 24.09/25.93 | 6 (44.8/62.1) → 5 (41.5/62.1) | 0.0/0.0/0.0/0.0 → 0.0/0.0/16.7/0.0 | 0.0% → 19.5% | 0.0% → 1.2% | 18.3/11.6 → 19.8/13.0 | 0.0% → 1.1% |
| waypoint-045-2000m | 6 | 998.2/1916.4 → 1014.3/1930.7 | 23.93/24.88 → 25.73/25.95 | 6 (86.1/120.5) → 5 (80.1/120.8) | 0.0/0.0/0.0/0.0 → 0.0/0.0/16.7/0.0 | 0.0% → 18.6% | 0.0% → 0.6% | 18.6/13.9 → 19.8/14.7 | 0.0% → 0.0% |
| waypoint-045-3000m | 6 | 1504.7/2869.2 → 1515.1/2885.5 | 23.97/25.65 → 25.82/25.95 | 6 (127.3/178.6) → 5 (118.7/179.4) | 0.0/0.0/0.0/0.0 → 0.0/0.0/16.7/0.0 | 0.0% → 18.3% | 0.0% → 0.4% | 18.8/16.0 → 19.8/16.2 | 0.0% → 0.0% |
| waypoint-090-1000m | 6 | 505.3/987.8 → 525.4/988.9 | 23.53/24.45 → 23.33/25.93 | 6 (47.0/63.9) → 5 (42.9/63.1) | 0.0/0.0/0.0/0.0 → 0.0/0.0/16.7/0.0 | 0.6% → 20.2% | 0.0% → 1.1% | 18.2/11.2 → 19.8/13.0 | 0.0% → 0.4% |
| waypoint-090-2000m | 6 | 1013.9/1948.0 → 1029.3/1954.8 | 23.73/24.55 → 25.65/25.95 | 6 (88.6/122.4) → 5 (81.5/122.2) | 0.0/0.0/0.0/0.0 → 0.0/0.0/16.7/0.0 | 0.3% → 19.0% | 0.0% → 0.6% | 18.5/13.7 → 19.8/14.7 | 0.0% → 0.6% |
| waypoint-090-3000m | 6 | 1523.9/2900.3 → 1532.1/2910.7 | 23.84/25.02 → 25.82/25.95 | 6 (130.0/180.5) → 5 (120.1/180.7) | 0.0/0.0/0.0/0.0 → 0.0/0.0/16.7/0.0 | 0.2% → 18.6% | 0.0% → 0.4% | 18.6/16.3 → 19.8/16.4 | 0.0% → 0.0% |
| waypoint-135-1000m | 6 | 579.8/1019.5 → 584.2/1013.5 | 15.60/24.57 → 21.70/25.93 | 2 (61.0/71.0) → 3 (45.2/67.0) | 0.0/0.0/66.7/0.0 → 0.0/0.0/50.0/0.0 | 2.2% → 32.0% | 0.0% → 1.6% | 16.4/13.0 → 17.4/13.5 | 0.0% → 0.7% |
| waypoint-135-2000m | 6 | 1089.9/2012.5 → 1087.9/2006.5 | 15.51/24.07 → 22.09/25.95 | 2 (114.0/134.6) → 3 (83.7/129.0) | 0.0/0.0/66.7/0.0 → 0.0/0.0/50.0/0.0 | 1.2% → 29.8% | 0.0% → 0.9% | 16.5/15.5 → 17.9/15.2 | 0.0% → 0.3% |
| waypoint-135-3000m | 6 | 1604.1/3006.0 → 1595.8/2992.9 | 15.69/24.26 → 22.63/25.95 | 2 (166.4/197.2) → 3 (122.3/190.0) | 0.0/0.0/66.7/0.0 → 0.0/0.0/50.0/0.0 | 0.9% → 29.1% | 0.0% → 0.6% | 16.6/16.3 → 19.0/16.4 | 0.0% → 0.0% |
| waypoint-180-1000m | 6 | 623.9/1032.9 → 626.3/1040.9 | 15.15/21.12 → 15.94/25.86 | 1 (74.8/74.8) → 2 (59.3/69.9) | 0.0/0.0/83.3/0.0 → 0.0/0.0/66.7/0.0 | 4.3% → 41.4% | 0.0% → 2.2% | 16.3/13.9 → 16.5/13.8 | 0.4% → 0.4% |
| waypoint-180-2000m | 6 | 1126.1/2024.9 → 1131.2/2029.1 | 15.15/18.98 → 15.52/25.88 | 1 (140.3/140.3) → 2 (111.1/133.6) | 0.0/0.0/83.3/0.0 → 0.0/0.0/66.7/0.0 | 2.4% → 39.6% | 0.0% → 1.2% | 16.3/16.1 → 16.5/15.3 | 0.0% → 0.2% |
| waypoint-180-3000m | 6 | 1638.5/3016.9 → 1641.8/3020.3 | 15.17/18.25 → 15.75/25.88 | 1 (204.5/204.5) → 2 (162.2/195.9) | 0.0/0.0/83.3/0.0 → 0.0/0.0/66.7/0.0 | 1.7% → 39.1% | 0.0% → 0.9% | 16.3/16.3 → 16.6/16.4 | 0.0% → 0.0% |
| climb-step | 6 | 19.7/24.7 → 18.7/24.7 | 0.60/3.02 → 1.21/3.91 | 0 (—) → 1 (19.9/19.9) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.1% | 0.0% → 0.0% | 14.2/13.3 → 14.7/13.9 | 0.0% → 11.3% |
| descend-step | 6 | 34.7/60.7 → 13.4/24.0 | 3.32/4.20 → 0.99/4.85 | 0 (—) → 2 (17.9/18.2) | 0.0/0.0/83.3/0.0 → 0.0/0.0/0.0/0.0 | 1.7% → 0.0% | 0.0% → 0.0% | 15.5/13.7 → 14.1/13.5 | 0.0% → 17.3% |
| moving-straight | 6 | 4.9/22.5 → 9.4/22.3 | 0.53/2.38 → 0.34/2.31 | 6 (8.5/10.4) → 3 (8.6/25.5) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 14.3/14.1 → 14.1/14.0 | 100.0% → 36.3% |
| moving-turn | 6 | 43.1/54.3 → 4.8/11.0 | 4.59/6.52 → 0.71/1.12 | 6 (0.0/0.0) → 6 (0.0/0.0) | 0.0/0.0/33.3/0.0 → 0.0/0.0/16.7/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 17.6/14.8 → 14.5/14.3 | 0.0% → 72.5% |
| moving-figure-8 | 6 | 47.4/58.8 → 8.3/19.7 | 4.80/7.31 → 0.91/1.99 | 6 (0.0/0.0) → 6 (0.0/0.0) | 0.0/0.0/33.3/0.0 → 0.0/0.0/16.7/0.0 | 0.0% → 0.1% | 0.0% → 0.0% | 17.6/15.1 → 14.6/14.2 | 0.3% → 23.9% |
| marker | 6 | 126.3/239.6 → 93.5/235.7 | 22.22/24.33 → 15.51/24.10 | 6 (10.8/15.8) → 4 (14.9/16.8) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.8% | 16.9/14.5 → 13.5/9.0 | 0.0% → 0.6% |

</details>

<details><summary>tailless</summary>

| Scenario | N | Position m | Velocity m/s | Capture n (s) | Terminal rates % | Surface | Throttle | Alpha margin ° | Late reach |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| level-low | 8 | 0.8/3.2 → 0.3/1.6 | 0.04/0.23 → 0.02/0.15 | 8 (0.0/0.0) → 8 (0.0/0.0) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 6.5/3.2 → 6.5/3.1 | 100.0% → 100.0% |
| level-mid | 8 | 1.0/1.3 → 0.3/0.6 | 0.05/0.14 → 0.01/0.04 | 8 (0.0/0.0) → 8 (0.0/0.0) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 14.4/13.5 → 14.4/13.5 | 100.0% → 100.0% |
| level-high | 8 | 2.3/4.2 → 0.4/1.1 | 0.15/0.44 → 0.01/0.14 | 8 (0.0/0.0) → 8 (0.0/0.0) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 2.3% | 17.8/15.1 → 17.7/15.1 | 100.0% → 100.0% |
| waypoint-000-1000m | 8 | 510.3/959.7 → 503.8/959.4 | 28.82/30.36 → 30.08/30.64 | 8 (35.6/36.2) → 8 (34.3/34.8) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 28.8% | 15.9/14.3 → 17.6/14.5 | — → — |
| waypoint-000-2000m | 8 | 1012.2/1918.4 → 1003.3/1916.1 | 30.07/30.62 → 30.33/30.65 | 8 (68.5/69.7) → 8 (67.2/68.3) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 14.7% | 17.6/14.4 → 17.7/14.9 | — → — |
| waypoint-000-3000m | 8 | 1512.4/2875.2 → 1503.8/2869.1 | 30.33/30.65 → 30.34/30.65 | 8 (101.5/103.2) → 8 (100.1/101.8) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 9.9% | 17.7/14.6 → 17.7/15.1 | — → — |
| waypoint-045-1000m | 8 | 552.6/969.9 → 507.2/965.1 | 28.98/30.30 → 30.08/30.64 | 7 (37.2/38.0) → 8 (34.5/35.1) | 0.0/0.0/12.5/0.0 → 0.0/0.0/0.0/0.0 | 0.1% → 0.6% | 3.6% → 29.5% | 16.0/14.4 → 17.6/14.4 | — → — |
| waypoint-045-2000m | 8 | 1070.5/1939.0 → 1007.2/1922.0 | 29.72/30.53 → 30.33/30.65 | 7 (69.6/71.0) → 8 (67.4/68.6) | 0.0/0.0/12.5/0.0 → 0.0/0.0/0.0/0.0 | 0.1% → 0.3% | 2.2% → 15.1% | 17.6/14.4 → 17.7/14.7 | — → — |
| waypoint-045-3000m | 8 | 1573.0/2905.0 → 1507.4/2874.9 | 30.31/30.64 → 30.34/30.65 | 7 (102.5/104.4) → 8 (100.4/102.1) | 0.0/0.0/12.5/0.0 → 0.0/0.0/0.0/0.0 | 0.1% → 0.2% | 1.6% → 10.1% | 17.7/14.5 → 17.7/15.1 | — → — |
| waypoint-090-1000m | 8 | 669.7/995.6 → 517.8/983.5 | 28.55/30.57 → 30.08/30.64 | 4 (41.2/44.5) → 8 (35.1/35.8) | 0.0/0.0/50.0/0.0 → 0.0/0.0/0.0/0.0 | 0.4% → 0.9% | 7.8% → 29.9% | 16.2/11.5 → 17.6/14.1 | 0.0% → — |
| waypoint-090-2000m | 8 | 1328.1/1981.7 → 1017.8/1941.1 | 29.31/30.51 → 30.33/30.65 | 5 (74.4/78.3) → 8 (68.1/69.3) | 0.0/0.0/37.5/0.0 → 0.0/0.0/0.0/0.0 | 0.3% → 0.5% | 3.9% → 15.4% | 17.6/14.8 → 17.7/14.5 | — → — |
| waypoint-090-3000m | 8 | 1891.0/2966.8 → 1517.5/2894.7 | 29.74/30.52 → 30.34/30.65 | 5 (106.6/110.5) → 8 (101.0/102.8) | 0.0/0.0/37.5/0.0 → 0.0/0.0/0.0/0.0 | 0.2% → 0.3% | 2.7% → 10.4% | 17.7/15.3 → 17.7/15.0 | — → — |
| waypoint-135-1000m | 8 | 795.4/1072.9 → 537.9/1006.3 | 28.81/30.73 → 30.05/30.64 | 3 (44.0/65.5) → 7 (36.3/37.1) | 0.0/0.0/62.5/0.0 → 0.0/12.5/0.0/0.0 | 0.7% → 1.1% | 9.5% → 30.4% | 16.6/12.0 → 17.5/13.5 | 0.0% → — |
| waypoint-135-2000m | 8 | 1455.4/2035.6 → 1037.0/1978.1 | 29.45/30.65 → 30.33/30.65 | 4 (82.5/91.5) → 7 (69.2/70.5) | 0.0/0.0/50.0/0.0 → 0.0/12.5/0.0/0.0 | 0.6% → 0.6% | 6.4% → 16.0% | 17.6/14.8 → 17.6/14.4 | — → — |
| waypoint-135-3000m | 8 | 1985.6/3023.3 → 1537.2/2931.7 | 30.16/30.55 → 30.33/30.65 | 4 (114.3/122.4) → 7 (102.2/104.0) | 0.0/0.0/50.0/0.0 → 0.0/12.5/0.0/0.0 | 0.4% → 0.4% | 4.6% → 10.8% | 17.7/14.8 → 17.8/14.7 | — → — |
| waypoint-180-1000m | 8 | 768.9/1212.1 → 557.0/1022.8 | 28.60/30.97 → 30.06/30.64 | 5 (46.7/78.2) → 7 (37.5/38.6) | 0.0/0.0/37.5/0.0 → 0.0/12.5/0.0/0.0 | 1.2% → 1.1% | 4.7% → 30.3% | 16.2/14.6 → 17.5/13.2 | 0.0% → — |
| waypoint-180-2000m | 8 | 1279.7/2118.7 → 1057.4/2006.0 | 29.61/30.74 → 30.33/30.65 | 5 (79.2/102.0) → 7 (70.5/72.0) | 0.0/0.0/37.5/0.0 → 0.0/12.5/0.0/0.0 | 0.8% → 0.6% | 2.6% → 16.2% | 17.6/14.8 → 17.6/14.3 | — → — |
| waypoint-180-3000m | 8 | 1778.8/3077.2 → 1557.1/2968.9 | 30.31/30.52 → 30.33/30.65 | 5 (112.0/132.7) → 7 (103.4/105.4) | 0.0/0.0/37.5/0.0 → 0.0/12.5/0.0/0.0 | 0.6% → 0.4% | 1.7% → 11.0% | 17.7/14.8 → 17.8/14.6 | — → — |
| climb-step | 8 | 14.4/21.7 → 3.7/16.4 | 1.06/2.92 → 0.65/7.27 | 8 (22.5/25.3) → 4 (11.0/13.6) | 0.0/0.0/0.0/0.0 → 0.0/50.0/0.0/0.0 | 0.0% → 0.3% | 0.0% → 0.0% | 14.4/13.4 → 15.1/14.5 | 50.7% → 100.0% |
| descend-step | 8 | 25.4/44.8 → — | 3.08/4.70 → — | 4 (29.6/30.0) → 0 (—) | 0.0/0.0/0.0/0.0 → 0.0/100.0/0.0/0.0 | 0.0% → 30.4% | 0.0% → 0.0% | 14.3/13.0 → — | 1.8% → — |
| moving-straight | 8 | 3.2/24.3 → 1.2/22.5 | 0.82/2.04 → 0.24/3.33 | 8 (11.1/12.4) → 8 (6.8/7.3) | 0.0/0.0/0.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 0.0% → 0.0% | 14.4/13.5 → 14.4/13.5 | 100.0% → 100.0% |
| moving-turn | 8 | 101.4/828.3 → 0.9/1.4 | 11.71/45.73 → 0.09/0.14 | 8 (0.0/0.0) → 8 (0.0/0.0) | 0.0/0.0/37.5/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 12.0% → 0.0% | 15.9/14.1 → 14.4/13.5 | 0.0% → 100.0% |
| moving-figure-8 | 8 | 108.4/967.0 → 0.9/1.4 | 11.85/46.28 → 0.09/0.16 | 8 (0.0/0.0) → 8 (0.0/0.0) | 0.0/0.0/50.0/0.0 → 0.0/0.0/0.0/0.0 | 0.0% → 0.0% | 7.8% → 0.0% | 15.8/14.3 → 14.3/13.5 | 0.0% → 100.0% |
| marker | 8 | 130.2/240.7 → 125.6/241.1 | 25.43/26.73 → 27.64/31.50 | 8 (9.8/9.9) → 4 (9.0/9.1) | 0.0/0.0/0.0/0.0 → 0.0/50.0/0.0/0.0 | 0.0% → 0.2% | 0.0% → 32.1% | 15.3/14.2 → 16.5/15.6 | — → — |

</details>

### Moving figure-8 time series on truth decks

Selected samples from the per-second record. Entries are baseline → bandwidth
median/p95. Missing entries indicate no live sample for that layout at that time.

| Layout | Time s | Position m | Velocity m/s |
| --- | ---: | ---: | ---: |
| conventional | 10 | 32.5/32.5 → 23.8/34.1 | 4.35/4.35 → 2.37/4.98 |
| conventional | 30 | 51.0/51.0 → 16.4/55.7 | 4.65/4.65 → 1.78/2.42 |
| conventional | 60 | 49.3/49.3 → 6.9/20.6 | 5.12/5.12 → 0.66/0.93 |
| conventional | 120 | 49.8/49.8 → 22.7/91.4 | 5.22/5.22 → 1.07/14.39 |
| tandem | 10 | 32.9/35.3 → 1.1/1.2 | 4.48/5.09 → 0.02/0.04 |
| tandem | 30 | 54.5/65.1 → 1.0/1.1 | 4.70/5.11 → 0.11/0.12 |
| tandem | 60 | 53.6/64.2 → 1.0/1.1 | 5.50/6.63 → 0.10/0.11 |
| tandem | 120 | 53.8/64.5 → 1.1/1.2 | 5.56/6.69 → 0.10/0.12 |
| tailless | 10 | 53.1/58.7 → 1.0/1.3 | 9.09/10.41 → 0.08/0.11 |
| tailless | 30 | 142.0/223.9 → 0.9/1.3 | 12.49/16.35 → 0.09/0.13 |
| tailless | 60 | 141.3/251.6 → 0.9/1.3 | 14.30/23.88 → 0.09/0.13 |
| tailless | 120 | 125.4/308.5 → 0.9/1.3 | 18.36/25.75 → 0.10/0.13 |

The per-second time series and exact deck hashes are saved as
`aether:~/airleague-job-n-historical/runs/site.json` for the baseline and first tuning pass,
`site-final.json` for the final tuning pass and `flat-cpu.json` for the flat smoke.
The site truth input was `runs/site-truth-cached.pt` and the site surrogate input was
`~/airleague-job-d/runs/job-d/bank_v0.pt`. The retained truth source snapshot SHA-256
was `f53af8e71a75701ffdb2e95cb77ef78f714f266040398fa0f5a5ec596637f91f`.
