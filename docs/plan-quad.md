# plan-quad.md: the real Crazyflie + MLP #2 as a PyTorch QuadModel (task E2)

Plan only. Claude writes it; Codex writes every line of code (AGENTS.md). Owner of `quadcopter/`: Ethan. Plugs into
[plan-sim.md](plan-sim.md) §5 (100 Hz clock, brains at 10 Hz), §7 (the `QuadModel` interface), §9 (`goal_guard`)
and decision S18. Flight logs for it: [flight-card-mlp2.md](flight-card-mlp2.md). Neutral names throughout: the
quad and the fixed-wing.

Sources: cfsim `origin/main` 4346615 and `origin/intercept/stage0` f6c0d47 (read at 11:40, Sat 5 Dec; no newer
flight logs pushed); airleague `michael/sim-spec` f37ed54 plus the uncommitted `contracts/` and `quadcopter/`
files in the main checkout (the sim session's work in progress).

## 0. Summary

- **Recommendation: a hybrid (section 5).** Run **MLP #2 itself** in torch (an exact port of its numpy runtime:
  observation builder, shadow TrackingExpert, the 26-128-128-4 network, the 0.5 m/s marker clamp) on a **reduced
  100 Hz plant** fitted from cfsim (attitude response, thrust and vertical, point-mass translation, yaw), with
  **cfsim's Flow-deck estimate model ported at its native 100 Hz** and its scale range refit from real logs.
  Fit the plant from cfsim rollouts; validate by matched rollouts against cfsim, then against the real flights.
- **Why not S18's per-axis ARX (option A) alone:** the real drone's biggest error is a Flow-deck scale error of
  1.2–2.25× (section 1.12). The controller closes its loop on the *estimate*, so the scale changes both the
  closed-loop dynamics and the true speed, and it sits between two saturations (the 1.1 m/s velocity clamp acts on
  the estimate, the 20° tilt limit on the physics). A target → truth ARX fitted on cfsim (where the scale is ±8 %)
  cannot represent that. The ARX is still fitted on the same data as the baseline and fallback.
- **Why not a full port (option B):** ~1,600 lines of numba at 1 kHz with int16 and 8-bit PWM quantisation, radio
  ring buffers and float64; on these GPUs float64 runs at 1/64 of float32 and in float32 matched rollouts diverge at
  the quantisation steps. About 10× the hybrid's GPU cost for fidelity (firmware internals) that is not where the
  sim-to-real gap is.
- **Now:** Ethan flies the card (blocks A–E at 0.5 m first). **Calls needed from you: section 8.**

## 1. cfsim, explored

### 1.1 Shape
| Item | What it is | Where |
|---|---|---|
| Kernel | One numba `@njit(parallel=True)` kernel, `prange` over drones; per 1 kHz tick: radio uplink → firmware → motor plant thrust → rigid body → battery → estimator (100 Hz) → telemetry downlink (100 Hz) | `cfsim/core.py` |
| State | float64 row per drone, 203 columns (rigid body, rotors, battery, firmware PIDs and filters, 4-slot radio rings, estimator internals, telemetry) | `cfsim/state.py` |
| Params | 53 per-drone columns, each with a cited source or marked ASSUMPTION, and a randomisation range | `cfsim/params.py` |
| Extras | switchable: sensor_noise, estimator, radio, battery, drafts, ground_effect, drag, rotor_inertia, pwm_quant, tumble_check, downwash | `cfsim/config.py` |
| RNG | per-drone splitmix64 counter RNG (deterministic under `prange`) | `cfsim/_rng.py` |

### 1.2 Dynamics and rotors (`dynamics.py`)
6-DOF rigid body, quaternion; semi-implicit second-order integrator at 1 kHz (RK2 rates, average-rate quaternion).
m = 30.6 g (29 g + 1.6 g Flow deck), J = diag(1.45, 1.45, 2.25)e-5 kg m², rotors at ±0.0325 m, X layout (M1 FR …
M4 FL). Thrust from the firmware's own 2.1+ thrust-stand cubic of motor voltage (duty × terminal voltage), max
0.12 N per motor; first-order lag on √thrust, τ_up 0.07 s / τ_down 0.09 s (randomised 0.045–0.12 / 0.06–0.25);
yaw torque κ = 0.00699 m; linear body drag diag(0.0135, 0.0135, 0.0168) N/(m/s); Li-form ground effect ρ = 4
(2–9); rotor gyroscopic terms; floor contact, walls and ceiling as crash events. Open-loop match to Crazyflow and
L2F with matched parameters: 36/36 manoeuvres within 1 % (`docs/validation.md`).

### 1.3 Firmware stabiliser port (`firmware.py`)
crazyflie-firmware 2026.08 legacy RPYT path: commander decode (min thrust, 60000 cap, thrust lock, yaw-rate sign),
supervisor state machine and watchdog (0.5 s level-out, 2 s lock), tumble lock, gyro 2-pole LPF 80 Hz, attitude and
rate PIDs at 500 Hz (rate 250/500/2.5, yaw rate 120/16.7; attitude 6/3/0, yaw 6/1/0.35), D on measurement, int16
saturation, legacy mixer, battery compensation (Vbat LPF + cubic inverse), cap by shifting, 8-bit PWM. Matches the
firmware C `controllerPid` (via a patched pycffirmware) to 0.002–0.01°. Hover command 40,985 u16 at 30.6 g.
Unresolved sim-to-real question: with true state the PID gives a 0.32 s roll rise; Crazyflow's model identified on
real flights gives 0.10 s (`plan.md` impl-compare). No real attitude-step flight (calib C3) has been flown yet.

### 1.4 Estimator and Flow-deck drift model (`estimator.py`)
Not a Kalman filter: a parameterised error model at 100 Hz on top of truth, in the takeoff frame:
`v_est,xy = Rz(−(ψ0 + ψ_err)) (1 + s) v_true,xy + n_v + max(1, h/0.5) b_v`, integrated to position; n_v OU
(τ 0.2 s, σ 0.0193 m/s × max(1, h/0.5)); b_v slow OU bias (τ 5–30 s, σ 0–8 mm/s); **s = velocity scale error
N(0, 3 %) clipped ±8 %**; yaw drift N(0, 0.1°/s); z from ToF at 40 Hz with distance-dependent noise and 20 ms
smoothing; attitude = truth + bias + OU noise. Expected 30 s hover drift (rms per axis): 13.7 / 27.4 / 54.8 cm at
0.5 / 1 / 2 m. Most numbers are ASSUMPTIONS calibrated to "±10 cm hover" reports; `calib/fit.py` can fit σ and
the bias from C1 hovers and the scale from C2 out-and-backs once real data exist.

### 1.5 Battery (`battery.py`)
1S LiPo OCV table, R_int 0.2 Ω (0.12–0.30), ~22 W/N → ~2 A, ~0.4 V sag at hover, ~7 min to 3.2 V. Battery
compensation in the firmware makes thrust linear in the command, so voltage mainly reaches MLP #2 as an input
feature (`vbat − 3.8`).

### 1.6 Radio and latency (`radio.py`)
Setpoint uplink and log downlink with base delay 1.5 ms + |N(0, 0.5 ms)| each way (randomised to 8–10 ms), 1 %
loss, one Crazyradio shared by k drones (+1 ms slot per extra drone). Real runner measurements on drone 1: sample
age at the policy p50 8.3 ms, p95 10.3 ms; MLP #2 was trained with p50 13 / p95 20 ms (`metadata_json`).

### 1.7 Drafts and downwash (`drafts.py`)
Per-room OU air velocity σ_h 0.05 m/s (ASSUMPTION), acting through drag. Downwash between drones off by default.

### 1.8 Env API and batching (`env.py`, `task.py`, `track_task.py`)
`CFEnv(n, seed, extras, randomize, param_overrides, cmd_hz=100, drones_per_world, drones_on_dongle, firmware,
spawn)`: `reset(mask)`, `step(action (N, 4) send_setpoint rows)` → `obs (N, 13)` = exactly the cflib log the laptop
sees (takeoff frame, delayed by the radio), `info["truth"]` (pos, vel, quat/rpy, rates). `param_overrides` sets
any parameter, including `est_vel_scale` outside its sampling range. `TrackTask` generates MLP #2's training paths
(lines, circles/figure-8s, wander, replayed MLP #1 flights, jumping targets; 0.1–0.5 m/s; z 0.3–2.0 m).

### 1.9 Parameter sampling and calibration (`params.py`, `calib/`)
`sample_params` draws every column from its range per episode. `calib/` has flight builders C1 hover drift (with
camera MARKs), C2 out-and-back (tape/camera far points), C3 roll/pitch steps, C4 thrust steps, C5 battery; a
`CalibPolicy` (expert + scheduled injections); `calib/fit.py` fits hover thrust, motor τ, attitude response,
battery R and capacity, Flow drift σ and bias, Flow velocity scale; `calib/replay.py` replays logs in cfsim. Flown so
far: C4 (drone 1 hover 38,797 ± 168 u16 at 1 m, −5.4 % vs 41,000, now in `deploy/drones.json`).

### 1.10 MLP #1 and MLP #2 (`runtime/`, `models/`, `plan-mlp.md`, `plan-track.md`, `docs/track.md`)
- Both are behaviour clones (BC + DAgger) of a laptop-side port of the firmware PID position controller
  (`runtime/expert.py`): position P (kp 2, z ki 0.5) → velocity PID (kp 25, ki 1/1/15) → roll/pitch (±20°) and
  thrust (base 41,000), yaw held by a P loop; per-axis velocity clamp 1.1 m/s (body-yaw frame x/y).
- **MLP #2** (`models/track/student.npz`, `git_free_hash d20cedfa…`): 26 inputs (obs v3 = target − estimate,
  velocity, attitude, gyro, z, vbat, previous action, 4 PID integral terms from a shadow TrackingExpert, target
  velocity), tanh 128-128, 4 outputs (roll, pitch, yaw rate, thrust u16). Teacher = TrackingExpert = the same
  cascade + target velocity feed-forward. 100 Hz. Marker velocity clamped to 0.5 m/s inside the policy (A2).
- Results (4,096 test episodes): tracking error by estimate 3.22 cm vs teacher 3.23 cm; **paired MLP #2 − teacher
  −0.003 cm**; equal in Crazyflow and gym-pybullet-drones; true-position error 13.3 cm (Flow drift). So MLP #2's
  closed-loop behaviour is, to measurement precision, the TrackingExpert law, inside its trained envelope.
- Never flown on hardware before today. MLP #1 flew 4 times yesterday (the `ui_student` flights below).

### 1.11 Deploy runner and flight logs (`deploy/`, `ui/`)
`FlightRunner` at 100 Hz with a safety layer (fence on the estimate, tilt, stale telemetry, battery, separation),
HL takeoff, handover, fallback expert. Mission control (`ui/server.py`) flies Go (point target), preset paths
(line along x/y/z, circle, figure-8: size, speed ≤ 0.5 m/s, repeats; marker acceleration ≤ 1.5 m/s²) and drag-live.
Each flight writes `flights/<stamp>_<name>/flight.npz` + `meta.json`:
| Key | Content |
|---|---|
| `t`, `phase` | 100 Hz loop time, runner phase (idle, hl_takeoff, policy, hold_level, hl_land, …) |
| `log` (T, N, 13) | the telemetry row the policy used: stateEstimate x/y/z, vx/vy/vz, roll/pitch/yaw, gyro, vbat |
| `target`, `target_vel` (T, N, 3) | marker position and velocity fed to the policy |
| `action`, `cmd` (T, N, 4) | policy output and the setpoint actually sent |
| `t_rx`, `t_fw`, `age`, `sample_age`, `transit_excess`, `send_*`, `lateness`, `policy_dt` | timing |
| `tel0_*` | every telemetry packet (100 Hz) with `tel0_extra` = `pm.state`, `supervisor.info`, plus with `--log-flow`: `motion.squal/shutter/deltaX/deltaY`, `range.zrange` |
| `event_*` | safety and phase events |
| `meta.json` | policy + metadata, room, fence, safety config, preflight, stats, drone config, firmware, and `measured` (tape landing spot) when entered |
There is no truth in the logs except tape-measured landing spots. `--log-flow` exists since commit 4346615.

### 1.12 Real flights so far (MLP #1, drone 1, 4 Dec)
| Flight | Target | Estimate at end | Landed (tape) | Landing ÷ estimate (x) |
|---|---|---|---|---|
| 223454 | (0.7, 0, 1.1) | 0.73, 0.03 | 0.90, 0.08 | 1.24 |
| 224529 | (0, 0, 1.1) straight up | −0.01, −0.10 | −0.19, −0.24 | drift 23 cm in 10.9 s |
| 224921 | (0.7, 0, 1.1) | 0.76, −0.02 | 1.19, 0.05 | 1.57 |
| 225220 | (0.7, 0, 0.5) | 0.73, 0.16 | 1.64, −0.02 | 2.25 |
The ratio includes the HL landing (Flow is blind below ~8 cm), so it is not a clean scale measurement; it is far
outside cfsim's ±8 % and looks worse lower down. Block A of the card measures it from hover holds with video.

### 1.13 Stage 0 game (`intercept/stage0`)
Two Crazyflies in a 5 × 5 m arena, rules (0.5 m horizontal tag cylinder, 0.15 m reach, 12 s rounds, fouls at 0.7 m/s
or 30° for 0.2 s), judged on truth, observations = obs v3 + game extras, replay viewer. Its measured relative estimate error between two drones (cfsim, horizontal):
p50 7.7 / 12 / 17 / 19 cm and p90 14 / 21 / 30 / 35 cm at 2 / 5 / 10 / 12 s; per drone, p90 26 cm at 12 s.

### 1.14 numba and speed
numba is used by every kernel module (`core`, `dynamics`, `firmware`, `estimator`, `radio`, `battery`, `_rng`,
`params`, `state`), `track_task`, `calib/fit.py`, `compare/xsim.py` and `ui/live.py`. The policy runtime
(`runtime/mlp.py`, `obs.py`, `expert.py`) is numpy only. Ethan's benchmark (M5 Max CPU, 18 cores): N = 4,096 at
**3.4 M env-steps/s** (34 M 1 kHz ticks/s), 4.2 M with extras off, N = 1 at 43 k/s. MLP #2 numpy inference adds
per-step cost on top. Plenty for offline data generation: 16 M steps of data in well under a minute of simulation.

## 2. What the QuadModel must reproduce

Interface (already drafted by the sim session, uncommitted `quadcopter/model.py`): `reset(mask, start_pos,
start_vel, rng) -> QuadOut`, `step(target (N, 6)) -> QuadOut` at 100 Hz, room metres and seconds, room frame;
`QuadOut(truth_pos, truth_vel, est_pos, est_vel, status, truth_rpy=None)`.

Input regime it will see: Goals from the 10 Hz brain through `contracts.goal_guard` (speed ≤ 0.5 m/s, position
integrated one brain interval from the quad's *estimate*, clamped to ±1.7 m, z 0.3–1.0 m) and `extrapolate` at 100 Hz.
So: target velocity steps of up to 1 m/s every 0.1 s, positions that move smoothly, heights 0.3–1.0 m.

What decides outcomes, in order of size (room units; ×50 in the game):
1. **Flow-deck scale k = 1/(1 + s)**: 1.2–2.25 measured. With k = 2.2 the quad's true speed at its 0.5 m/s Goal is
   1.1 m/s, over the 0.7 m/s speed foul, and its true position is off by metres within one round.
2. **Estimate drift**: 13 cm mean true-position error in cfsim (MLP #2), 23 cm real in one 11 s hover.
3. **Saturations**: 1.1 m/s per-axis clamp (estimate space), 20° tilt (≈ 3.6 m/s², physics), thrust.
4. **Closed-loop lag**: MLP #2 tracks its estimate to 3.2 cm.

**Finding on the current stub.** The uncommitted `StubQuad` makes the *true* velocity follow the TrackingExpert
command and sets `est_vel = scale × truth_vel`. On the drone the velocity loop runs on the estimate, so the
*estimate* follows the command and `truth_vel = est_vel / scale`. With the stub's ±8 % this changes little; with a
real k it is the difference between a quad that keeps its trained speed and one that flies k times faster than it
thinks. Job J1 fixes it (one line of physics plus the real k range).

## 3. Option A: fitted black-box model (S18 as proposed)

**Form.** Per axis, discrete ARX at 100 Hz from the target stream (position and velocity, estimate frame) to the
estimate's position, order chosen on validation; the teacher's 1.1 m/s clamp as an input saturation; truth =
estimate passed through an estimate-error process (per-episode scale, bias random walk, OU noise) fitted from the
truth − estimate residuals.

**Data.** cfsim rollouts of MLP #2 exactly as trained (`CFEnv(randomize=True, extras="default",
drones_on_dongle=2, firmware="2026.08")`, air spawn at 0.3–1.0 m), target streams: (a) the `TrackTask` path mix,
(b) random 10 Hz Goal walks through `goal_guard` + `extrapolate` (the sim's own regime), (c) point-target step
trains (saturation), (d) once the sim runs, quad-teacher Goal streams from game episodes. Separate seeds for fit,
validation and test.

**Validation.** As in section 6 (matched cfsim rollouts, then real flights).

**Effort.** Low: generator, fitter, torch module, report: ~3 Codex jobs, ~2 h.

**Test of S18.** In-distribution the ARX will fit well: the unsaturated closed loop is close to linear (MLP #2 ≈ a
linear PID cascade + feed-forward). It fails, structurally, on four things: (1) the scale error moves the plant gain
the controller sees by 1/k, so a model fitted at k ≈ 1 has the wrong dynamics at k = 1.5–2.2; making k an input turns
it into a grey-box anyway; (2) the tilt limit is an acceleration bound in truth space, not a clamp on the target;
(3) no attitude, so the tilt fouls of plan-sim §10.2 stay off; (4) the brain will push Goals at the edge of the
envelope (velocity steps, clamps), where an ARX extrapolates instead of reproducing what MLP #2 does. **Verdict:
keep S18's ARX as the baseline in the report, do not ship it as the model.**

## 4. Option B: full port of cfsim to PyTorch

| Module | numba lines | Port difficulty | Note |
|---|---|---|---|
| `dynamics.py` | 307 | medium | per-rotor thrust cubic, lag on √thrust, ground effect, contact |
| `firmware.py` | 392 | high | 1 kHz/500 Hz scheduling, int16 truncation, 8-bit PWM, supervisor state machine, lpf2p |
| `estimator.py` | 139 | low | already 100 Hz |
| `radio.py` | 152 | high | per-packet random delay, 4-slot ring buffers, loss, sequence numbers: branchy, not tensor-friendly; replace by a fixed delay |
| `battery.py` | 67 | low | |
| `core.py`, `state.py`, `_rng.py`, `params.py` | 582 | medium | tick loop, state layout, RNG (cannot reproduce cfsim's per-drone streams), sampling |
| `runtime/` (MLP #2, obs, TrackingExpert) | 630 numpy | low | needed by every option that runs MLP #2 |

**Cost on GPU (estimate).** Per 100 Hz sim tick: 10 firmware/physics ticks of ~300 small tensor ops each, i.e. ~3,000
kernel launches per sim tick and ~30,000 per brain step; at ~5 µs each that is ~150 ms per brain step regardless of
N, against ~75 ms for the fixed-wing's 10 RK4 steps at N = 4,096. CUDA graphs or `torch.compile` reduce the launch cost
but the 1 kHz work stays.
**Proof of equivalence.** Matched rollouts with all random extras off and the same parameter rows: trajectories
should agree to float tolerance. But cfsim is float64 and the firmware has integer truncation and PWM quantisation;
in float32 the two drift apart at quantisation boundaries, and float64 runs at 1/64 rate on both the RTX 3090 and the
RTX Pro 6000. So in practice only statistical equivalence (same distributions on the section 6 metrics), which is the
same bar the hybrid has to meet.
**Effort and risk.** ~1,600 lines to port and debug, 4–6 h of Codex plus equivalence debugging; high risk of missing
G3 and of a slow sim. And it ports cfsim's ±8 % scale assumption as faithfully as everything else: the real gap
still has to be fitted from flights.

## 5. Recommended: hybrid "exact MLP #2 + reduced plant + ported estimate model"

All torch, float32, batched, no numpy/numba/cfsim at run time (plan-sim H3, H4). One `step` = one 100 Hz tick:

1. **Telemetry row** (what MLP #2 sees, `log (N, 13)`): estimate position/velocity, estimate roll/pitch/yaw (legacy
   pitch sign), filtered body rates, vbat, delayed by one tick (measured sample age 8–13 ms at 100 Hz).
2. **MLP #2, exact**: obs v3 builder, shadow TrackingExpert (position and velocity PIDs with the 20 Hz lpf2p
   D filter, integral limits, takeoff guard, yaw hold) for the 4 integral features, the network (weights converted
   offline from `student.npz` to a `.pt`, hash recorded), the 0.5 m/s marker clamp, previous-action features.
   Output: roll, pitch, yaw rate, thrust u16 exactly as sent.
3. **Commander**: the 2026.08 legacy decode (thrust < 1000 → 0, cap 60,000, yaw-rate sign, pitch sign).
4. **Reduced plant, 100 Hz, fitted** (Codex picks the orders on validation data):
   attitude: commanded roll/pitch → true roll/pitch as a low-order discrete response with a delay (it lumps the
   500 Hz attitude/rate PIDs and motor lag); yaw: yaw-rate command → yaw rate, first order; thrust: u16 →
   collective force, linear (battery compensation, research.md) with first-order motor lag; translation: point
   mass m with the thrust vector from the attitude, gravity, linear drag (cfsim values as the starting point);
   optional drafts as cfsim's OU. Body rates for the gyro features come from the attitude response.
   Ground effect is negligible in the game band (Li form, ρ = 4, r = 0.0235 m: < 0.2 % at 0.3 m).
5. **Estimate model** = cfsim `est_update` ported line by line (it already runs at 100 Hz): scale s, OU noise, slow
   bias, height multiplier, yaw drift, ToF height, attitude noise; start offset N(0, 0.033 m) (Stage 0). Parameters
   drawn per episode from a **distribution that is fitted, not assumed**: cfsim's prior until the card's logs exist,
   then the real-log fit (s possibly a function of height).
6. **Outputs**: truth (room frame), estimate (takeoff frame → room frame through `contracts.frames`), `truth_rpy`
   (so the tilt rules can run), status (tilt > 45°, floor, non-finite).

**Swappable parts (requirement, user 11:55).** The model is three files, each loaded by path from config, none
hardcoded:
| Part | File | Swap by |
|---|---|---|
| Controller | `quadcopter/models/<name>.mlp.pt`, made by `python -m quadcopter.fit.convert_mlp --npz <cfsim student.npz>` | any cfsim `MLPPolicy` file: layer sizes, activation, obs version (1, 2, 3), action scaling, shadow-expert gains and `max_target_speed` are read from the file's own arrays and metadata, as `runtime/mlp.py` does |
| Plant | `quadcopter/models/<name>.plant.pt` (+ `.json` with how it was fitted) | refit with J5, or hand-set nominal |
| Estimate model | `quadcopter/models/<name>.estimate.json` (per-episode parameter distributions) | cfsim prior, or a real-log refit (J7) |
`FittedQuad(QuadConfig(mlp=..., plant=..., estimate=...), n, device)`. The version string carries all three hashes.
The plant and estimate model do not depend on which MLP flies them, so a new MLP needs no refit, only the V1 check
(`python -m quadcopter.fit.check_mlp --npz ... --pt ...`).

**Why this is the right split.**
- MLP #2 stays literally inside (A5): whatever Goal stream the brain invents, the network's own response is
  computed, not extrapolated by a fit. Its port is checkable to float32 precision against `runtime/mlp.py` on recorded
  logs (V1).
- The scale error sits where it is on the drone: between the plant and the estimate the controller closes on.
- The fitted parts are few and physical, so the same parameters can be refit on real logs: attitude response from
  every real flight (commanded vs `stateEstimate.roll/pitch`, already logged), thrust from C4 (done), estimate
  model from the card's video truth.
- Cost: ~200 elementwise ops per tick, ~2,000 launches per brain step (estimate ~10 ms eager, ~1 ms with a CUDA
  graph), about a tenth of the fixed-wing's cost. To be measured (J9).

**Effort.** ~6 Codex jobs (section 7), three of them in parallel at once; first fitted version ~1.5–2 h after
start, the real-log refit after the card's flights and their video truth.

## 6. Validation plan (bars proposed, written down before fitting, plan-sim §7.4.3)

| # | Check | Data | Pass (proposal) | Source of the bar |
|---|---|---|---|---|
| V1 | torch MLP #2 runtime = numpy runtime | recorded cfsim logs + the existing real flight logs used as inputs | max \|Δaction\| ≤ 1e-3 of the action scale (20°, 90°/s, 22,500 u16) | float32 vs float64 arithmetic only |
| V2a | tracking error, estimate space | matched cfsim rollouts, test seeds, same target streams and parameter rows | per path type, mean within ×1.2 of cfsim's | plan-track T2 relative bar |
| V2b | truth − estimate divergence, per drone | same | p50 and p90 at 2/5/10/12 s within ×1.2 of cfsim's | Stage 0 measured the same quantity; same relative bar |
| V2c | deterministic trajectory | random extras off, same parameters | truth RMSE ≤ 5 cm over 12 s | 10 % of the 0.5 m room tag radius (P2) |
| V2d | events | same | tilt/crash rates equal within binomial 95 % CI | |
| V2e | baseline | same data | the ARX of option A reported on V2a–V2c next to the hybrid | S18 test |
| V3a | real flights, estimate space | card flights: real target stream replayed into the model; parameters fitted on repeats 1–2, tested on the last repeat | tracking error within ×1.2 of the real one per card row | plan-track T2 |
| V3b | real flights, truth | video truth at holds and along paths, landing spots | ≥ 80 % of real hold points inside the model's 90 % band | calibration of the drift distribution |
| V4 | throughput | `sim.bench` with the fitted model | report ms per brain step at N = 1,024 / 4,096 / 16,384 on the 3090 | plan-sim §13.4 |

Reports: `quadcopter/reports/v1.md` (V1, V2, V4), `quadcopter/reports/v1r.md` (V3), each run also uploaded to Alloy
as `<flight>_simtwin` next to the real flight (E4).

Versioning: `fitted-1.0` (cfsim only), `fitted-1.1-cfgN` (estimate model refit on real logs from drone
configuration N, i.e. after each E0 change). The sim bumps `SIM_VERSION` on every swap (plan-sim SIM4).

## 7. Jobs for Codex

Every job runs as in AGENTS.md, from the repo root of the worktree it works in:
```bash
codex exec -m gpt-6.2-sol -c service_tier='"ultrafast"' -c model_reasoning_effort='"high"' -C /path/to/airleague "<brief>"
```
Briefs give goal, files owned, interfaces, data and acceptance; Codex decides implementation and fitting details.
No test files, no test suites; one end-to-end run to show it works. Long runs (data generation, fitting) in the
background. Jobs do not run state-changing git commands; the orchestrator commits. Offline tools may import
`external/cfsim` (numba, numpy) and run on the Mac or aether; nothing under `quadcopter/` that `sim` imports may.

| Job | What | Owns | Needs | Done when |
|---|---|---|---|---|
| **J1** (now, ~20 min) | **Fix `StubQuad`**: estimate velocity follows the command, `truth_vel = est_vel / scale`; scale range as an OPEN config defaulting to the cfsim prior, with a config switch for the measured range; τ_v from one cfsim TrackingExpert run (plan-sim S18) | `quadcopter/stub.py` (coordinate with the sim session, which drafted it) | — | stub runs in `sim.bench`; τ_v value and its run recorded in the config comment |
| **J2** (now) | **cfsim data generator** (offline): MLP #2 in `CFEnv` as trained, streams (a)–(c) of section 3 plus an `est_vel_scale` grid covering the measured k (via `param_overrides`), heights 0.3–1.0 m; records per tick target, sent action, telemetry row, truth (pos, vel, rpy, rates), parameter row, status; fit/val/test seeds; also a **replay mode**: given a target stream file and parameters, roll out the cfsim twin (V2, V3, Alloy `_simtwin`) | `quadcopter/fit/gen_cfsim.py`, data under `runs/quad/` (aether copy) | `external/cfsim` | shards written; data card (sizes, seeds, streams) printed |
| **J3** (now) | **MLP #2 runtime in torch**: obs v3, shadow TrackingExpert, network, clamp, commander decode; weight converter `student.npz` → `quadcopter/models/mlp2.pt` with the hash; V1 check script | `quadcopter/mlp2.py`, `quadcopter/fit/convert_mlp2.py`, `quadcopter/fit/check_mlp2.py` | `external/cfsim/runtime` (offline only) | V1 passes on cfsim and real logs |
| **J4** (now) | **Reduced plant + estimate model** in torch (section 5 items 3–6) with a parameter struct and per-episode sampling | `quadcopter/plant.py`, `quadcopter/estimate.py` | — | runs a hover and a step with nominal parameters |
| **J5** (after J2, J4) | **Fit the plant** to J2 data (multi-step prediction error through the differentiable plant with recorded commands, or what Codex prefers); also fit the option-A ARX baseline | `quadcopter/fit/fit_plant.py`, `quadcopter/fit/fit_arx.py`, `quadcopter/models/fitted_v1.pt` + `.json` | J2, J4 | fitted parameters with their validation errors |
| **J6** (after J3, J5) | **`FittedQuad`** = J3 + J4 with J5's parameters behind the `QuadModel` interface; matched-rollout report V2 + V4 | `quadcopter/fitted.py`, `quadcopter/api.py` (export), `quadcopter/fit/validate.py`, `quadcopter/reports/v1.md` | J2 replay mode | V2 bars met or failures stated; the sim can swap it in |
| **J7** (after the card's flights) | **Real-log ingest and refit**: read card flights (`flight.npz`, `meta.json` `card`, `truth.csv`), replay their target streams into `FittedQuad` and the cfsim twin, fit the estimate-model distribution (s per height, drift) and, if needed, the attitude response; V3 report; Parquet + Alloy upload of real, twin and model runs | `quadcopter/fit/real.py`, `quadcopter/reports/v1r.md` | J6, card flights, J8 | `fitted-1.1-cfgN` and V3 report |
| **J8** (with the flights) | **Video truth**: overhead video → `truth.csv` (drone track, floor-grid homography, parallax corrected with the logged height, sync on prop spin-up = `hl_takeoff`) | `real/logs/video_truth.py` (Ethan's folder) | card videos | truth at holds matches tape landing spots within a few cm |
| **J9** | Throughput of `FittedQuad` in `sim.bench` (V4) | sim session | J6 | numbers in the report |

Order: J1, J2, J3, J4 start together now; J5 → J6 (target: before G3 ~13:15, else at the SIM4 bump during the
league); J8 and J7 as the card's flights come in.

## 8. Calls needed (decisions, each with a proposal)

| # | Decision | Proposal | Why |
|---|---|---|---|
| Q1 | Model form (S18) | **Hybrid** (section 5); option A's ARX only as baseline/fallback; option B not built | sections 3–5 |
| Q2 | Who runs the `quadcopter/` Codex jobs | Michael's Claude orchestrates J1–J7 in `quadcopter/` while Ethan flies, with Ethan's OK as folder owner; J8 in `real/logs/` with Ethan | Ethan is on hardware all morning |
| Q3 | J1 stub fix touches the sim session's uncommitted file | send J1 to the sim session (it owns the draft) rather than editing it from here | one writer per file |
| Q4 | Which Flow-deck scale the league trains against | the distribution measured on the configuration that will fly on stage; if E0 is not fixed by then, the measured unfixed one (k ≈ 1.2–2.25) | the sim must match the stage drone, not an idealised one |
| Q5 | Speed rule with k > 1 | keep `goal_guard` at 0.5 m/s (MLP #2's bound, in the estimate frame) and judge the 0.7 m/s foul on truth; the model reproduces the true speed, so the brain learns the consequence | both bounds have sources; changing either hides the real hazard |
| Q6 | Validation bars | section 6 as written (×1.2 from plan-track T2, 5 cm = 10 % of the tag radius); Ethan confirms before J5 | plan-sim §7.4.3 asks for bars before fitting |
| Q7 | Truth camera | overhead phone video for every card flight (card §0); if the ceiling makes that impossible, hold points read by plumb line and tape | only truth source besides landing spots |
| Q8 | Requests R1–R4 to Ethan (card §4) | R1 (Goal-file mode, rows `[t, x, y, z, vx, vy, vz]`) first: the same file then flies on hardware and in `--sim` | gives exact matched pairs and game-like Goal streams on the real drone |
| Q9 | `truth_rpy` in `QuadOut` | yes, from the hybrid's attitude state | enables the tilt fouls of plan-sim §10.2 |
| Q10 | Where J2 runs | this Mac with `/Users/michaelshen/Desktop/cfsim/.venv` (numba works there); aether as the second host | H4 keeps cfsim offline; the Mac→aether uplink is slow, so generate where the data will be used |
