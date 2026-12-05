# cfsim — fast Crazyflie 2.1+ simulator, validated against proven sims

Source of truth for all agents. Append findings under "Findings — <agent-name>" at the end; don't rewrite other sections.

## Goal
A fast, batched, CPU-only (Apple M5 Max, 18 cores, 128 GB, no NVIDIA GPU) simulator of the **Crazyflie 2.1+** for training
neural-network pilots that will later fly real Crazyflies via `cflib`, plus a harness that **checks our physics against
known, proven simulators** (Crazyflow, gym-pybullet-drones with the real firmware controller via pycffirmware) and keeps
**L2F/RLtools** as a known-good sanity check/backup.

Setting: drones fly **inside a sealed indoor room** — no wind or weather; only slight drafts. Positioning comes from the
**Flow deck v2** (optical flow + ToF height fused by the onboard Kalman filter) — position is relative to the takeoff spot
and drifts. Later use: a two-drone attacker/interceptor game ("defend the target"), so the physics must batch many drones
and not assume one drone per world. Training pipeline (BC/DAgger/RL, 3D UI) will later be ported from ~/skysim
(read-only reference: /Users/ezo/skysim — fixed-wing predecessor; reuse its patterns, don't modify it).

Not in scope now: training policies, UI. Do build so they bolt on easily.

## Conventions
- SI units internally. World frame: x, y horizontal, **z up**, origin = takeoff spot on the floor. Body frame: **x forward,
  y left, z up** (Crazyflie firmware convention), so our state matches `stateEstimate.*` log variables.
- Batched NumPy: every state array has leading dim N (number of drones). No Python loops over drones in the hot path.
- Attitude: quaternion (w, x, y, z) or rotation matrix internally — agent's choice, documented; expose roll/pitch/yaw.
- Python: `/Users/ezo/cfsim/.venv` (Python 3.12, via `uv`). Reference sims get their own venvs under `refs/` because their
  dependency pins conflict (e.g. pybullet wheels only to Py3.10; JAX for Crazyflow).

## Control interface (what the network outputs — must match the real drone)
`cflib` legacy setpoint: `commander.send_setpoint(roll_deg, pitch_deg, yawrate_deg_s, thrust_uint16)` sent at up to
~100 Hz over Crazyradio. Firmware runs its stabiliser (attitude PID → rate PID → power distribution → motor PWM).
Our env's action = exactly these four numbers (normalised wrapper optional), passed through a port of the firmware
controller. Research must confirm sign conventions (the legacy commander's pitch sign quirk), units, limits, the
thrust-unit-to-PWM path, loop rates, PID gains and saturation for the current firmware.

## Architecture (package `cfsim/`)
| module | content |
|---|---|
| `params.py` | `CrazyflieParams` (batched arrays): mass, inertia, arm length, motor thrust/torque coefficients, PWM→thrust map, motor time constant(s), drag coefficients, battery model params, ground-effect params, controller gains. `nominal_params()` from measured sources (Crazyflow identified model, Bitcraze docs, firmware), `sample_params(rng, n)` with domain-randomisation ranges (2.1+ props/battery give up to ~15% more performance than 2.1 → randomise thrust ±20% unless research finds 2.1+-specific data). Every number has a cited source in `docs/research.md`. |
| `dynamics.py` | 6-DOF rigid body, 4 motors in X configuration with first-order spin-up/down lag, thrust & yaw torque per rotor, body drag (identified linear/rotor drag), gyroscopic terms if material, **ground effect**, floor contact (landed/crash), room walls/ceiling (sealed room, configurable size) → crash. Integrator at ~500–1000 Hz (choose & justify). |
| `firmware.py` | Port of the Crazyflie stabiliser for the legacy setpoint path: attitude PID, rate PID, yaw-rate mode, power distribution (quad X mixer), PWM limits/idle thrust, optional battery compensation — matching current crazyflie-firmware defaults. Loop rates as in firmware. |
| `battery.py` | 1S LiPo: open-circuit voltage vs SoC, internal resistance, sag under motor current, effect on achievable thrust; SoC drains over a ~7 min flight. |
| `estimator.py` | Flow-deck-like state estimate as seen by firmware/laptop: x/y drift (random walk growing with distance/speed), ToF height noise and range limits, velocity noise, attitude estimate noise, takeoff-relative frame. Not a full EKF — a parameterised error model, with numbers from research. |
| `radio.py` | Command uplink and telemetry downlink latency, jitter, packet loss (Crazyradio PA, cflib logging ~100 Hz). |
| `drafts.py` | Gentle indoor air movement: small, slowly varying velocity field (e.g. OU process, ≤ ~0.2–0.3 m/s, configurable, default small), plus optional prop-wash interaction between drones flying close vertically (stretch goal). No wind/weather. |
| `env.py` | `CFEnv(n, seed, ...)`: batched vector env. `reset(mask)`, `step(action (N,4))` at command rate (default 100 Hz) → obs, reward placeholder, done, info. Obs = what the laptop really sees (estimated state via radio), plus ground truth in info. Auto-reset like skysim. Designed so a multi-drone world (attacker + interceptor sharing a room/draft field) can be built on top. |
| `traj_io.py` | Common trajectory format for comparisons (below). |

Performance target: N=4096 drones, 100 Hz command rate with physics/controller substeps → report env-steps/s and
physics-steps/s. Goal ≥ 100k env-steps/s on CPU; optimise (vectorisation, float32/64 choice, fused ops, optional numba
if already available — don't add heavy deps without noting it).

## Validation against proven simulators (`refs/`, `compare/`)
Each reference sim lives in its own venv under `refs/<name>/` with a thin **adapter script** that reads a command file and
writes a trajectory file in the common format, so all comparisons run as separate processes.

Common format (`.npz`): `t` (T,), `pos` (T,3), `vel` (T,3), `quat` (T,4) wxyz, `rpy` (T,3), `omega` (T,3) body rates,
`motor` (T,4) motor command or thrust (documented), metadata json (sim name, version, params used, rates, frame
conventions). Input command file: either **motor-level** (per-motor PWM/thrust/rpm sequence) or **setpoint-level**
(roll, pitch, yawrate, thrust sequence) plus initial state.

Comparison levels:
1. **Open-loop rigid-body physics** (motor-level commands → state) vs **Crazyflow** and **gym-pybullet-drones**: same
   mass/inertia/coefficients where possible; isolates dynamics/integration/drag/ground-effect differences.
2. **Closed-loop stabiliser** (setpoint-level commands → state) vs **gym-pybullet-drones + pycffirmware** (real firmware
   controller code) and Crazyflow's attitude/setpoint mode if it has one.
3. **Sanity/backup: L2F** (`pip install l2f`): install, run its simulator and confirm a hover policy trains in seconds
   on this Mac; record its Crazyflie parameters and compare them with ours; optionally compare open-loop dynamics.

Test manoeuvres (scripts in `compare/manoeuvres.py`): hover; thrust step up/down; roll step ±10°, ±20°; pitch step;
yaw-rate step; roll/pitch doublets; aggressive random setpoint sequence; descent into ground effect; long hover (battery
sag over minutes — ours vs expectation, refs likely lack batteries). Disable our extras (drafts, sensor noise, radio
delay, battery sag) when matching refs that lack them; document each such toggle.

Metrics & report (`compare/report.py` → `docs/validation.md` + PNG plots in `docs/plots/`): per manoeuvre and per
reference, RMSE of position/attitude/body rates, step-response rise time/overshoot/settling, hover thrust/PWM,
divergence time. State a pass criterion up front (e.g. attitude RMSE < 2°, rate step rise time within 20%, hover PWM
within 5%) and report honestly where we differ and why (and whether the reference itself is the less trustworthy one —
e.g. if refs disagree with each other).

## Tests
`tests/` with pytest: hover equilibrium, free-fall, torque→rotation direction & sign conventions (body FLU, positive
roll = right wing down? — research decides and tests lock it), mixer signs, motor lag time constant, PID step
response, battery sag direction, estimator drift statistics, radio delay, batched reset(mask), determinism with seed.
Full suite should run < ~60 s.

## Acceptance criteria
- `cfsim` runs on this Mac, batched, meets/approaches the speed target with measured numbers.
- Every physical parameter has a cited source.
- Reference sims installed and runnable from adapters (or a clear, documented reason one couldn't be installed on macOS,
  with the fallback used).
- `docs/validation.md` shows our sim vs each reference on all manoeuvres with plots and pass/fail per criterion.
- L2F installed and a hover policy trained on this Mac (time reported).
- Tests pass.

## Agent log
- research-params: Crazyflie 2.1+ physics, firmware controller, Flow deck, radio, battery → `docs/research.md`.
- ref-setup: install Crazyflow, gym-pybullet-drones+pycffirmware, L2F; adapters → `refs/`.
- impl-sim: build `cfsim/` from research.
- impl-compare: harness + report.
- audit: independent check.

## Findings — ref-setup
All three reference sims install and run natively on the M5 Max (arm64 macOS, CPU only); details, exact recreate
commands and quirks in `refs/README.md`. Smoke test `refs/smoke_test.sh` (2 s hovers + cross-sim sign checks): ALL OK.

**Installed** (each its own uv venv, Python 3.12.15; no Homebrew packages needed — swig/cmake/ninja from PyPI):
- Crazyflow **0.4.0** (PyPI wheel; source tag 0.4.0 = c95f69b), jax/jaxlib 0.12.1 (CPU), mujoco/mjx 4.1.0. Install ~70 s.
- gym-pybullet-drones **2.2.0** (learnsyslab main @ 781e434) + pybullet **3.2.7 built from sdist** (~50 s; no macOS
  wheels exist) + **pycffirmware** (learnsyslab @ d8fe657; firmware fork of bitcraze master ~2021-01) built with Apple
  clang + PyPI swig 4.5.1 (~4 s, needs compat CFLAGS). Upstream gpd **removed** its CFAviary/cf.py firmware example in
  Aug 2026, so `refs/gpd/run.py` re-implements the firmware loop around `pycffirmware.controllerPid`.
- L2F: `l2f` **2.0.18** (pip sdist, ~20 s) for the Python simulator; paper code arplaboratory/learning-to-fly @
  d07592d + rl_tools @ 3a612e2 built with CMake/Ninja + Accelerate (~3 s; needed a 1-line CMake patch to make Boost
  optional and `CMAKE_POLICY_VERSION_MINIMUM=3.5`).

**L2F hover training on this Mac:** `training_benchmark` **14.4–14.5 s** (paper: 18 s on M1). Own
train+evaluate tool (`refs/l2f/hover_eval`): all 10 seeds give a stable hover from rest (tilt < 0.6°, no crash) but
with 5–49 cm steady position offset (median 0.19 m; 4/10 < 10 cm); recovery from random ≤90° initial states: 3–30 %
crash, best seed 56 % within 10 cm at 5 s. So "trains in seconds" reproduces; policy quality varies a lot by seed.

**Run** (`<venv>/bin/python refs/<sim>/run.py --commands in.npz --out out.npz [--override JSON] [--log-substeps]`,
`--print-params` dumps params):
- `refs/crazyflow/run.py [--drone cf2x_P250] [--dynamics first_principles|so_rpy|so_rpy_rotor|so_rpy_rotor_drag]
  [--integrator rk4] [--freq 1000]` — motor + setpoint (setpoint via Crazyflow's Mellinger attitude ctrl / identified
  so_rpy models, NOT the firmware PID).
- `refs/gpd/run.py [--physics pyb|dyn|pyb_gnd|pyb_drag|pyb_dw|pyb_gnd_drag_dw] [--pyb-freq 1000] [--damping zero]
  [--fw-chain current|cfaviary] [--vbat 3.8]` — motor + setpoint (real firmware `controllerPid`, 1 kHz tick).
- `refs/l2f/run.py [--model l2f|paper] [--dt 0.001]` — motor only (setpoint → exit 2).

**Command/output format & conventions** (implemented in `refs/refcommon.py`): world z-up (origin = takeoff), body FLU,
quat wxyz body→world, rpy ZYX rad (pitch>0 = nose down; firmware legacy pitch = −rpy[1]), omega body, vel world.
Motor order M1 FR, M2 BR, M3 BL, M4 FL; M1/M3 yaw reaction −z. **Canonical motor-level unit = per-motor thrust [N]**
(each adapter inverts its own thrust curve). Setpoint level = cflib legacy `(roll°, pitch°, yawrate°/s, thrust u16)`
with firmware rpyt semantics (u16<1000→0, cap 60000, cflib pitch>0 = nose up, yaw-rate inverted). Output: T+1 samples
at k·dt_cmd: `t, pos, vel, quat, rpy, omega, motor (actual N), motor_cmd (N), meta(json)` + extras (`pwm`, `rpm`,
`ctrl`, ...). Native frames: all three are already z-up/FLU with the same motor order; only conversions are quat
reordering (Crazyflow/gpd xyzw) and gpd's world-frame angular velocity → body (Rᵀω).
`--override '{"mass","J_diag","arm_xy","km_over_kf","motor_tau","g","drag_lin","prop_inertia"}'` runs refs with our
params: with matched params + no drag/prop inertia, Crazyflow ≈ L2F to 1e-4 and gpd-DYN within ~1 % on an aggressive
0.5 s manoeuvre — the three refs' rigid-body cores agree; differences come from parameters/extra effects.

**Each sim's Crazyflie parameters** (native defaults)
| | Crazyflow cf2x_P250 (2.1+ props) | gpd cf2x.urdf | L2F pip default | L2F paper |
|---|---|---|---|---|
| mass [kg] | 0.0318 | 0.027 | 0.0306 | 0.027 |
| J diag [1e-6 kg m²] | 16.8, 16.8, 29.8 | 14, 14, 21.7 | 9, 10, 17 | 3.85, 3.85, 5.97 |
| rotor offset x=y [m] | 0.03253 (L) | 0.028 (arm 0.0397) | 0.028 | 0.028 |
| thrust curve per motor | −3.62e-7·rpm + 1.606e-10·rpm² N, 0.0128–0.12 N clip | KF·rpm², KF = 3.16e-10, ≤0.149 N | 0.003525+0.014373u+0.09223u², ≤0.110 N | 3.16e-10·rpm², ≤0.149 N |
| yaw torque / thrust (km/kf) [m] | ≈0.0069 (rpm2torque quadratic) | **0.0251** | 0.004665 | 0.005965 |
| motor model | rotor-speed ODE ẇ = a1Δw + a2Δ(w²) (up a1=5.17, a2=8.1e-5; down a1=0, a2=2.1e-4) → τ ≈ 0.11 s up / 0.10 s down at hover | none (instant) | 1st order τ_up 0.055 s, τ_down 0.249 s | 1st order 0.15 s |
| drag | linear body drag −diag(0.0135, 0.0135, 0.0168) N/(m/s) | PYB_DRAG: 9.18e-7·Σω_rotor (≈0.0056 N/(m/s) at hover) | none | none |
| ground effect | none | PYB_GND: ×11.37·(r_p/(4h))², r_p=0.0231 m, h≥0.038 m | none | none |
| gyroscopic prop | prop_inertia 2.70e-8 kg m² | no | no | no |
| g [m/s²] | 9.81 | **9.8** | 9.81 | 9.81 |
| floor | clip z≥−1 mm | PYB contact (cyl r 6 cm) / DYN none | none | none |
Crazyflow also ships identified closed-loop models (so_rpy: rpy_coef −319/−284, rpy_rates_coef −20.9/−38.4,
cmd_rpy 263/503, cmd_f_coef 0.983) — a data-driven reference for setpoint-level response.
Firmware (pycffirmware) PID gains are identical to firmware 2026.08 CF2 defaults (rate 250/500/2.5, yaw-rate 120/16.7,
attitude 6/3/0, yaw 6/1/0.35).

**Limitations / risks for comparisons**
- Crazyflow's setpoint path is a Mellinger attitude controller (and identified models), not the firmware PID → only
  gpd+pycffirmware exercises real firmware code, and that code is a ~2021 fork (no yawMaxDelta, no setpoint-mode
  reinit, no supervisor/tumble lock), fed ground-truth state (no Kalman estimator, no sensor noise). Mixer + battery
  compensation are re-implemented in Python from current firmware (`--fw-chain current`); `cfaviary` reproduces the
  old gpd chain whose thrust map differs (hover u16 ≈ 26.6k vs ≈ 36k).
- gpd: instant motors; km/kf 3.6× larger than the firmware's THRUST2TORQUE (0.0070) → much stronger yaw authority;
  g = 9.8; **pybullet default damping 0.04** (~7 %/s velocity & rate decay) is removed by the adapter by default;
  PYB arm length cannot be overridden.
- L2F pip default params are internally inconsistent (hover throttle 0.726 vs actual 0.806; T/W only 1.47); L2F is
  float32, no floor/ground effect/drag.
- No ref models batteries/voltage sag, Flow-deck estimation, radio latency or room walls; ground effect only in gpd
  (an analytical model, not Crazyflie-identified). Crazyflow clips motor thrust to ≥ 0.0128 N (never fully off).
- macOS: everything CPU-only (no CUDA; JAX CPU; jax-mps not installed). pybullet GUI not tested (headless only).

## Findings — research-params

Full details, citations and pseudocode: `docs/research.md` (firmware pinned at crazyflie-firmware `2231bbf`, cflib `80842af`, Crazyflow `f33bdea`, gpd `fb26cc6` for CFAviary).
- Plant thrust: firmware's own 2.1+ thrust-stand cubic `f(V_motor)`, `V_motor = duty·V_bat_terminal` (c = −0.024765, 0.065238, −0.026793, 0.0067768; THRUST_MAX 0.12 N/motor, THRUST_MIN 0.0128 N, κ = 0.00699 m). Default firmware battery compensation makes the thrust command linear in force: per-motor f ≈ cmd/65535·0.12 N; cmd < 7000 → motors off; hover ≈ 41,000 at 30.6 g (logged PWM 40–51 k as the battery drains).
- Nominal drone: m = 30.6 g (29 g + 1.6 g Flow deck), J = diag(1.45, 1.45, 2.25)e-5 kg m², rotors at (±0.0325, ±0.0325), M1 FR CCW, M2 BR CW, M3 BL CCW, M4 FL CW; motor lag τ_up 0.07 s / τ_down 0.09 s; drag diag(0.0135, 0.0135, 0.0168) N s/m (Crazyflow P250); ground effect Li form ρ = 4.
- Firmware port: 1 kHz loop, attitude+rate PID at 500 Hz (rate 250/500/2.5, yaw-rate 120/16.7/0; attitude 6/3/0, yaw 6/1/0.35), gyro 2-pole LPF 80 Hz, D on measurement, legacy mixer with int16 r/2, p/2, battery compensation (Vbat LPF b = 0.01), cap by shifting all motors, 8-bit PWM. Watchdog 0.5 s level-out, 2 s lock (reboot). Run physics at 1 kHz.
- Signs: cflib sends −pitch; `stateEstimate.pitch` is −θ; firmware negates yawrate (cflib +yawrate = clockwise); with default cflib, + roll = right, + pitch = forward.
- Battery: firmware OCV table + R_int 0.2 Ω + power ∝ thrust (≈22 W/N) → ~2 A / 0.4 V sag at hover, ~7 min.
- Open uncertainties: motor τ (0.055–0.25 s across sources), inertia (±25 %), arm (0.0325 vs 0.028), Flow-deck drift statistics (only "±10 cm hover" anecdotes; error model is an assumption), battery R_int, ground-effect ρ (2–11), radio latency/loss (≈2 ms one-way nominal, unmeasured in our room), indoor draft magnitudes (assumption: OU σ 0.05 m/s).

## Findings — impl-compare

**refs fixes (2026-12-03)** — setpoint command files are **cflib-caller values** (`send_setpoint(roll, pitch, yawrate,
thrust)` arguments): `refs/gpd/run.py` now sets `sp.attitude.pitch = -pitch` (cflib packs −pitch; firmware legacy
pitch frame), `refs/crazyflow/run.py` uses `pitch = +rad(pitch)`; +pitch = nose down (θ>0, +x accel), +yawrate =
clockwise. Legacy-commander MIN_THRUST now defaults to the battery-compensated firmware value
`THRUST_MIN/THRUST_MAX·65535 = 7000` (`refcommon.FW_RPYT_MIN_THRUST_COMPENSATED`; `--rpyt-min-thrust legacy` → 1000)
in gpd and Crazyflow. `refs/smoke_test.py` expects pitch+10 → θ>0; `refs/smoke_test.sh` ALL OK (log in
`refs/logs/smoke_test.log`). README "Conventions" documents it.

**Harness** (`compare/`): `manoeuvres.py` (24 manoeuvres: 15 setpoint-level at 100 Hz, 9 motor-level at 200 Hz,
defined relative to hover), `sims.py` (registry: ours, ours-fast, ours-gnd, crazyflow, crazyflow-id = identified
`so_rpy_rotor_drag`, gpd-pyb, gpd-dyn, gpd-gnd, l2f, l2f-paper), `run.py` (parallel subprocesses, cache
`compare/out/<mode>/<sim>/<manoeuvre>.npz` keyed on command file + argv + adapter source), `metrics.py`, `report.py`
→ `docs/validation.md` + `docs/plots/*.png`. Entry: `.venv/bin/python -m compare.run_all [--sims] [--manoeuvres]
[--mode matched|native|both] [--force]`. Refs only, from scratch: 199 adapter runs in ~31 s, total ~35 s (16 parallel);
cached re-run ~5 s. All runs log every 1 ms physics step (`--log-substeps`).
Modes: **matched** = `--override` with research §9 nominal (m 0.0306, J 1.45/1.45/2.25e-5, arm 0.0325, κ 0.00699,
τ 0.07 s single, g 9.81, drag 0, prop inertia 0) — honoured: Crazyflow/L2F all; gpd all but motor_tau (instant
motors) and arm_xy in PYB; **native** = each sim's own params, commands scaled to each sim's hover.

**Pass criteria** (docs/validation.md §1): P1 open loop (matched, motor level) ours vs Crazyflow and L2F: max
pos/att error ≤ 1 % of the reference's excursion/rotation (0.5 s horizon). P2 closed loop (matched, setpoint) ours-fast
(τ = 1 ms, to match gpd's instant motors) vs gpd-dyn+pycffirmware controllerPid: attitude RMSE < 2°, rise time ±20 %.
P3 native hover command within 5 % of 40,985. Realism vs crazyflow-id and ground effect: informational.

**Refs vs refs (provisional, before cfsim adapter existed)**
- Matched open loop: Crazyflow ≡ L2F ≡ L2F-paper to ≤ 0.5 % (median 0.05 %) → P1 passes 18/18 for L2F vs Crazyflow;
  gpd fails (5/18) because of instant motors (20–60 % error on 0.5 s pulses) → gpd is not a physics reference.
- Matched closed loop: gpd-pyb vs gpd-dyn 0.015° RMSE (P2 19/19); Crazyflow (Mellinger) vs firmware PID 0.5–2° RMSE,
  P2 8/19: Mellinger rises faster (roll 0.27 vs 0.34 s), PID shows the PI slow-mode tail (10° → 10.6° after 1 s),
  yaw-rate: Mellinger overshoots 31 %, PID rises in 0.37 s without overshoot.
- Native: models disagree a lot — open-loop attitude median 18–148 % between sims (L2F-paper inertia 3.85e-6 ⇒ ~3×
  roll acceleration; gpd κ 0.025 ⇒ 3.6× yaw torque; motor τ 0–0.25 s). crazyflow-id (fitted on real flights): roll
  rise 0.10 s, 10 % overshoot, but only 82 % of the commanded angle; its yaw model is unusable for yaw-rate commands
  (DC gain 1.77) and it sinks 0.25 m in 3 s at the nominal hover command.
- Ground effect: only gpd-gnd among refs (ρ ≈ 11.4): from a 0.065 m hover it climbs to 0.52 m in 3 s.

**Final comparison including cfsim (2026-12-04)** — `python -m compare.run_all --force`: 281 adapter runs in 35 s,
40 s total wall-clock (16 parallel). Result: **P1 34/36, P2 16/19, P2b 19/19, P3 1/1** (docs/validation.md §2).
- P1 (open loop vs Crazyflow & L2F, matched): all pass (max 0.88 %) except `m_aggressive` position 1.6 % / 1.9 %:
  motor states identical, body rates agree; cfsim's semi-implicit Euler leads RK4 refs by ≈1 step (0.21 mm / 0.07° in
  0.5 s). Crazyflow with `symplectic_euler` vs ours: 1.23 %. Negligible physically; not forced to pass.
- P2 (closed loop vs unmodified gpd-dyn + pycffirmware): roll/pitch steps & doublets 0.08–0.19° RMSE, rise −5 %;
  fails only yaw-rate steps (2.12°) and the random sequence (2.84°). Cause found: pycffirmware (2021) PID uses
  derivative on ERROR, current firmware on MEASUREMENT → yaw kd 0.35 adds 21°/s feed-forward on a 60°/s ramp.
  New diagnostic ref `gpd-dmeas` (`refs/gpd/pycffirmware_dmeas`, `--pid-dterm measurement`): ours-fast vs gpd-dmeas
  0.002° (yaw steps), 0.01° (random), ≤ 0.002° (roll/pitch) → **the firmware port matches the firmware C code**.
- P3: hover command 40,985 (= research), PWM 42,601 at 3.8 V (= research).
- Realism (native, info): crazyflow-id (real-flight fit) roll rise 0.10 s / 82 % of command vs firmware PID with
  truth state (ours, gpd) 0.32 s / 106 % after 1 s → biggest open sim-to-real question; check with real logs.
- Ground effect (info): ours-gnd 0.06 → 0.28 m in 3 s; gpd-gnd 0.52 m (ρ 4 vs ≈11.4).

## Findings — impl-sim
`cfsim/` built per the architecture table (+ `state.py` row layout, `config.py` extras/Room, `core.py` numba kernel,
`adapter.py` comparison CLI, `_rng.py`); full description, equations, parameter table with sources: `docs/sim.md`.
- **Design**: one per-drone scalar kernel (numba `@njit(parallel=True, cache=True)`, `prange` over drones, all ticks
  of a command period inside one call), float64, fastmath off; state = row-major (N, 203) matrix, params (N, 53).
  Physics and firmware share the **1 kHz tick** (attitude/rate PID at 500 Hz, estimator/log 100 Hz). Integrator:
  semi-implicit Euler + quaternion exponential map; rotor lag exact-discretised on √thrust (τ = 1 ms stable).
- **Firmware port** = current master per research §2: decode (MIN_THRUST **7000** with battery compensation, cap
  60000, thrust lock until a 0 packet, yaw rate inverted), watchdog 0.5 s level-out / 2 s lock, tumble lock, gyro
  lpf2p 80 Hz, PID with D on measurement + int16 saturation, legacy int16 r/2 p/2 mixer, Vbat LPF 0.01 + Cardano
  cubic inverse, cap by shifting, 8-bit PWM (switchable). impl-compare confirmed: vs pycffirmware patched to D on
  measurement, yaw-step RMSE 0.002°, random 0.01°.
- **Signs locked by tests**: env action and adapter rows = cflib `send_setpoint` caller args, cflib pitch negation
  applied once (radio.uplink_send): +pitch → θ>0 nose down → +x; +roll → −y; +yawrate → ψ̇<0; stateEstimate.pitch = −θ.
- **Hardware (user)**: 2× CF2.1+ with Flow deck (30.6 g nominal) on ONE Crazyradio PA → `radio_share` drones share
  one dongle: +(k−1)·slot·U uplink and +k·slot·U downlink wait, slot 1 ms (ASSUMPTION), overload → extra loss.
- **Obs** = what cflib logs (stateEstimate x..vz, roll, pitch(−θ), yaw [deg], gyro [deg/s], pm.vbat) via radio, in the
  takeoff frame; truth in `info["truth"]`. Env world frame = room centre on the floor (spawns are random in the room).
- **Results**: hover u16 40 985 / PWM 42 601 @3.8 V; altitude-held hover drains to 3.2 V in 6.5 min with PWM 43k→50k;
  Flow-deck error model gives 0.10 m xy std after 30 s at 0.5 m. Benchmark (machine shared, load ~10):
  N=4096 **3.4 M env-steps/s = 34 M physics-steps/s** (default extras), 4.2 M with extras none; N=16384 3.7 M; N=1 43 k.
  46 tests pass in ~2 s (7 s cold numba cache).
- **Deviations from research.md**: (1) MIN_THRUST 7000 exactly (orchestrator quoted ≈6990; float32 and float64 both
  give 6999.99… → 7000); (2) attitude estimate noise is OU (τ 0.1 s) not white — white 0.2° at 1 kHz would put
  ~35 °/s noise into the yaw D-term; (3) gyro noise is specified pre-LPF (0.25 °/s raw ≈ 0.1 after); (4) floor
  contact model (z_rest 0.02 m, crash thresholds 2 m/s / 1 m/s / 45°) and wall/ceiling crash radius are
  ASSUMPTIONS; (5) the controller sees the 100 Hz sample-and-hold Kalman attitude when the estimator extra is on
  (Kalman predict rate), truth every tick when off; (6) yaw reaction torque uses pre-ground-effect thrust.
- **Open**: thrust lock possibly re-armed after a watchdog level-out in current firmware (commander priority reset)
  — not modelled; rotor τ / inertia / arm / κ uncertainty as research §11; radio slot time and PA sharing need a
  measurement with the real dongle; semi-implicit Euler leads RK4 refs by ~1 step (1.6–1.9 % pos error on the
  aggressive open-loop manoeuvre vs the 1 % criterion).

## Findings — fix-audit
Fixed the docs/audit.md findings (mapping table: docs/audit.md "Resolution").
- **Firmware version is a setting** (`firmware.FIRMWARE_VERSIONS`): `CFEnv(firmware="2026.08")` default = latest
  release (RPYT MIN_THRUST 1000, cap 60000); `"master"` (7000, no cap); `"2025.12"` (1000/60000, THRUST_MAX 0.1125,
  THRUST_MIN 0.02). Same table in `refs/refcommon.py`; `--firmware` on cfsim / gpd / Crazyflow adapters;
  `compare/sims.py FIRMWARE`; recorded in env.metadata / info / adapter meta. The earlier 7000 + 60000 combination
  matched no firmware.
- **Validation honesty**: docs/validation.md §1.1 lists which stages are checked against firmware C (controllerPid,
  lpf2p only) and which only against our own Python copies (decode, mixer, compensation, cap); P3 → **C3
  consistency check** (tautological). pycffirmware has no RPYT decoder / power distribution → open.
- **Robustness**: any NaN in an action row = no packet; closed-form `wrap180` (inf/NaN → 0); env
  `action_check="clip"|"raise"` via `cfsim/deploy.py` (`sanitize_actions`, `to_send_setpoint`, `unlock_packet`,
  `sim_firmware_for_tag`, `read_firmware_tag`).
- **Supervisor** = firmware state machine (GROUND/FLYING/LEVEL_OUT, isFlying 2 s hysteresis): a landed drone is no
  longer watchdog-locked; silence starting while flying still locks (as the firmware).
- **Radio**: `drones_on_dongle` (default drones_per_world; use 2 for the user's 2-drone/1-PA setup even with
  single-drone envs). Nominal base 1.5 ms + |N(0, 0.5 ms)| → round trip 4.7 ms (k=1) / 5.8 ms (k=2) vs cited ~4 ms
  (was ~8 / 10 ms); randomisation still reaches 8–10 ms base, 2 ms jitter.
- **Physics**: PWM duty CCR/256; second-order integrator (RK2 ω, average-rate quaternion, trapezoidal p) →
  torque-free energy drift 7e-3 → 2e-9, P1 m_aggressive 1.6/1.9 % → 0.05/0.47 %.
- **Results**: 65 tests pass (~2 s); smoke ALL OK; `compare.run_all --force`: P1 36/36, P2 16/19 (unchanged,
  2021-fork D-on-error), P2b 19/19, C3 1/1; bench N=4096 3.2 M env-steps/s (≈ −10 % vs before, A/B interleaved).
- **Docs**: docs/sim.md §3.2 (version table, supervisor, action semantics), §3.4, §3.8, §8, §10 "Deploying to the
  real drone" (how to read the firmware version with cfclient/cflib), §11 known simplifications (MINOR-4/9/10).
- **Open**: current-firmware C build for decode/mixer/supervisor validation; attitude-loop bandwidth vs real logs;
  dongle timing measurement; `read_firmware_tag` untested without cflib.
