# Plan: real-drone deployment path (laptop → Crazyradio PA → 2 × Crazyflie 2.1+ with Flow deck v2)

Source of truth for making any `runtime/` policy (firmware-copy expert or trained MLP) fly the real drones, and for
the calibration flights that check the simulator. Agents: read this, `plan-mlp.md`, `docs/sim.md` §10 (deployment
checklist) and `cfsim/deploy.py` first; append findings under "Findings" with your name and date.

## Goal
On the day the drones arrive: one command runs preflight checks, one command flies a policy, one command runs the
calibration flights, one command compares a real flight log with cfsim replaying the same commands. All of it is
tested end-to-end today without hardware by running the *same code* against a simulated link.

## Hardware and conventions
- 2 × Crazyflie 2.1+, each with Flow deck v2; 1 × Crazyradio PA shared by both; macOS laptop (libusb present at
  /opt/homebrew/lib). cflib is not installed yet: `uv pip install --python /Users/ezo/cfsim/.venv/bin/python cflib`.
- Control: `cf.commander.send_setpoint(roll_deg, pitch_deg, yawrate_deg_s, thrust_u16)` at the policy rate
  (trained at 100 Hz). Always convert with `cfsim.deploy.to_send_setpoint`; send `unlock_packet()` first.
- Telemetry: the policy consumes the 13-value vector of `CFEnv` obs (stateEstimate.x/y/z, vx/vy/vz,
  roll/pitch/yaw [deg, legacy pitch sign], gyro.x/y/z [deg/s], pm.vbat). Policy API: `reset(mask)`,
  `act(log (N,13), target (N,3)) -> (N,4)` (see plan-mlp.md "Shared runtime API").
- Firmware: assert the release tag at connect (`cfsim.deploy.read_firmware_tag` / `sim_firmware_for_tag`) equals the
  policy's training firmware ("2026.08"); refuse to fly otherwise.

## Architecture (`deploy/`, top-level, may import `runtime/` and `cfsim.deploy`; never edits `cfsim/` physics)
```
deploy/link.py        DroneLink protocol: connect(), preflight() -> dict, latest() -> (log13, t_rx, age_s),
                      send_setpoint(r,p,yr,thrust), send_stop(), notify_setpoint_stop(), hl_takeoff(h,s),
                      hl_land(s), emergency_stop(), close()
deploy/cflib_link.py  real backend (cflib SyncCrazyflie; log blocks; firmware/deck/param checks)
deploy/sim_link.py    cfsim backend behind the same protocol, 1 or 2 drones in one CFEnv world
                      (drones_per_world=2, drones_on_dongle=2), paced in real time or as fast as possible.
                      Command bytes must go through cflib's real packing (Commander with a fake link capturing CRTP
                      packets, decoded into the env) when cflib is installed, so packet layout is tested too.
deploy/runner.py      FlightRunner: fixed-rate loop for N links, policy, target schedule, safety, logging to
                      flights/<timestamp>_<name>/ (npz + json metadata: policy, firmware, params, uris)
deploy/safety.py      SafetyConfig + checks (see below)
deploy/preflight.py   CLI: connect each URI, print/verify firmware tag, deck.bcFlow2, stabilizer.estimator (Kalman),
                      stabilizer.controller (PID), battery, log rate, link quality; non-zero exit on any failure
deploy/fly.py         CLI: --uris ... | --sim, --policy expert|path.npz, --targets <preset|file>, --dry-run
calib/                calibration flights + replay/compare (see below)
```

## Things the real link must get right (each needs a test against sim_link or a unit test)
1. **Log bandwidth.** A log block carries ≤ 26 bytes; 13 floats = 52 bytes. Pick variables/types (e.g.
   `stateEstimateZ.*` int16 compressed groups, FP16) to fit 2 blocks per drone at 100 Hz, merge blocks by
   firmware timestamp, and model the resulting quantisation in sim_link. Compute the total packet budget for
   2 drones on one PA (uplink setpoints + log replies) and say whether 100 Hz each is realistic; if not, propose
   50 Hz (CFEnv supports `cmd_hz=50`) and report to the orchestrator — do not retrain anything yourself.
2. **Loop timing on macOS.** Fixed-rate loop with drift-free scheduling; measure jitter and the age of the newest
   telemetry when the policy acts; record both in every flight log. Compare with cfsim's radio model (~4.7 ms
   single, ~5.8 ms shared) and report.
3. **Takeoff/handover.** Default: firmware high-level commander takes off to a safe height, then the runner sends
   `notify_setpoint_stop`-aware handover to low-level setpoints, then back to the high-level commander to land
   (low-level setpoints override the HL commander; returning needs `commander.send_notify_setpoint_stop()`).
   Also support policy-only takeoff from the floor (what the policy was trained on) behind a flag.
4. **Safety (always on, cannot be disabled from the CLI):** keyboard kill (space/esc → emergency stop for all
   drones) ; geofence on the estimate (box, default 1.5 m margin inside the room the user configures) → land;
   tilt > 45° → stop motors; telemetry stale > 100 ms → hold-level then land; battery < 3.2 V under load → land;
   NaN/inf action → fallback to expert or land; max flight time. Every trigger is logged with its reason.
5. **Kalman reset** before each flight (`kalman.resetEstimation`) and wait for convergence (variance check).
6. **Two drones:** separate URIs/addresses on one radio channel; start/stop together; the kill switch hits both.

## Calibration kit (`calib/`)
Flights (each a FlightRunner script with the expert holding position and safety on):
- C1 hover drift: 30 s at 0.5, 1.0, 2.0 m — the top open sim question (Flow-deck drift model, plan-mlp.md).
  User measures true end position with a tape/camera; the script prompts for it and records it.
- C2 2 m out-and-back along x and y; user records true return error.
- C3 roll/pitch steps: while hovering under the expert, inject ±5° and ±10° 0.3 s attitude steps via
  send_setpoint, then hand back to the expert (settles the 0.10 s vs 0.32 s roll-response question).
- C4 thrust steps ±3000 u16 for 0.3 s (motor time constant, hover thrust).
- C5 battery: hover until 3.4 V or 4 min, logging vbat and thrust (battery model).
Tools:
- `calib/replay.py`: replay a flight's exact command stream in cfsim (`python -m cfsim.adapter` or CFEnv directly,
  nominal params, same firmware) from the logged initial state; overlay plots and metrics (attitude RMSE, rise time,
  hover thrust, vbat curve).
- `calib/fit.py`: fit motor τ, roll/pitch rise, hover thrust, battery R, Flow-deck drift σ from the logs; print
  suggested `param_overrides` / randomisation ranges next to current cfsim values. Suggests only; changes nothing.
- Test both against synthetic "real" logs produced by sim_link with KNOWN perturbed parameters: fit must recover
  them within stated tolerances.

## Acceptance (pre-registered)
1. `deploy/fly.py --sim` flies 2 drones with the expert and with `models/fly/student.npz` (when it exists) through a
   target preset, end-to-end through the same runner/safety/logging code as hardware, in real-time pacing.
2. Every safety trigger has a test that fires it in sim_link and checks the drone ends landed/stopped.
3. Preflight fails loudly on: wrong firmware tag, missing Flow deck, wrong estimator/controller (tested with fakes).
4. Calibration fit recovers known perturbations from synthetic logs: motor τ ±15 %, roll rise ±15 %, hover thrust
   ±2 %, drift σ ±30 %.
5. Packet budget and timing are written up in `docs/deploy.md` with a clear verdict for 2 drones at 100 Hz.
6. All existing tests still pass; nothing in `cfsim/`, `runtime/`, `train/`, `models/` is modified.

## Steps
- [x] D1 link protocol, sim_link, runner, safety, logging, fly CLI — impl-deploy
- [x] D2 cflib_link, preflight, bandwidth + timing analysis — impl-deploy (cflib_link untested on hardware)
- [x] D3 calibration flights C1–C5 on the runner — impl-calib (after D1's protocol exists)
- [x] D4 replay + fit tools and synthetic-recovery tests — impl-calib
- [ ] D5 `docs/deploy.md`: day-of runbook (install, radio address setup in cfclient, preflight, first flight
      expert only at low height, then student, then calibration) — both  [impl-deploy part done: §1-8]
- [ ] D6 independent audit

## File ownership
- impl-deploy: `deploy/`, `tests/test_deploy*.py`, `docs/deploy.md` (runbook + link sections)
- impl-calib: `calib/`, `tests/test_calib*.py`, `docs/deploy.md` section "Calibration" (append only)
- Neither touches `cfsim/`, `runtime/`, `train/`, `models/`, `refs/`, `compare/` (other agents own them).

## Findings
(append below)

### Findings — impl-calib (2026-12-04)
D3, D4 and the "Calibration" section of D5 (docs/deploy.md) are done. Files: `calib/{flights,run,synth,replay,fit,logio,runner_adapter}.py`,
`tests/test_calib.py` (13 tests: replay == `cfsim.adapter` bit for bit, policy schedule/skip/abort/vbat-stop,
prompts, I/O, metrics, lag model, **FlightRunner + sim_link end to end**), `tests/test_calib_recovery.py` (12 tests,
pre-registered tolerances, ~6 s). Full suite: 174 passed.
- **Design.** Each flight is a policy wrapper (`CalibPolicy` = `PositionExpert` + a scheduled single-channel
  override), so it flies unchanged in `FlightRunner` (hardware or sim_link) and in `calib.synth`. The synthetic
  "real" logs come from `calib.synth` (cfsim kernel tick by tick, all extras on, full nuisance randomisation, acc
  0.02 g / vbat 5 mV / tape 1 cm noise) and not from sim_link. Two reasons: the τ fit needs the firmware's 30 Hz
  filtered `acc.z`, and sim_link emulates only the raw value at the end of each env step; and tests need fast
  batched flights. sim_link is covered by the end-to-end test.
- **Recovery, acceptance #4** (20 seeds × 2 drones, perturbed as in the test: τ ×1.4 / ×0.75, mass +6 / −5 %,
  inertia ×1.6 / ×0.7, R 0.30 / 0.15). Hover thrust ±2 %: max error 0.7 %. Motor τ ±15 %: τ_up max 12 %,
  τ_down max 14.5 % (40/40). Roll/pitch rise ±15 % (log vs true attitude): max 6 %, t50 max 14 %. Drift σ ±30 %:
  **only with 24 C1 flights** (8 per height): sd 12 %, max 27 % (10/10). With 12 flights sd ~18 %, max 42 %, so
  the tolerance is not met. Not pre-registered: effective inertia ±25 % (90–98 %, max 32 %), battery R ±20 % (max
  10 %), flow scale ±0.03.
- **Not identifiable from these flights:** mass vs thrust_scale (weigh the drone); R vs bat_kp, and capacity vs
  bat_kp and SoC0 vs OCV offset; drift σ vs est_vel_tau (only σ√τ); inertia vs arm length vs thrust slope vs PID
  gains (only an "effective inertia"). Motor τ needs `acc.z`: from stateEstimate.vz alone it is weak (flagged in
  the output). τ_down ≳ 0.15 s is biased ~−15 % with 0.3 s steps; if the fit returns that, re-fly C4 with longer
  steps.
- **Model pieces the fit needed** (each was a 10–25 % τ bias when missing): the firmware battery compensation runs
  on a 100 ms filtered Vbat while the plant sees the instant sag (a slow extra lag after each thrust step); vertical
  drag (random ±40 %) correlates with the step response (now fitted); noisy vbat fed into that compensation model
  (errors in variables); latency in the attitude curves (radio + 100 Hz estimate hold), now fitted jointly with
  inertia.
- **Roll rise.** On a 0.3 s step, cfsim's firmware-PID response rises to ~0.92 of the command (rise to peak
  ~0.21 s, t50 ~0.10 s). Within cfsim's own randomisation (τ, inertia, arm) the rise-to-peak varies 0.09–0.22 s
  because the curve switches between overshoot and plateau shapes. Rise time alone is therefore a fragile
  discriminator; the fit also prints t50, peak and gain at the end of the step, plus the curve RMSE against the
  replay. The real C3 curve decides it.
- **Worry, cfsim battery randomisation.** In sim_link, a randomised drone (R 0.34 Ω, bat_kp 26.2 W/N) on a FULL
  battery hovers at ~3.2 V and the runner's 3.2 V trigger lands it within 15 s. The upper ends of `bat_r_int`
  U[0.12, 0.35] and the `bat_kp` efficiency range together give sag a real 2.1+ does not show (it hovers ~3.7 V
  when full). C4/C5 will measure this; until then those draws are pessimistic. Reported, not changed.
- **Requested from impl-deploy and implemented by them:** the `policy.finished` landing hook (C5) and extra log
  blocks. Open: sim_link's `acc.z` could apply the firmware lpf2p 30 Hz so sim logs match hardware (the fit
  currently switches on `acc_lpf_hz` in the log metadata).

### Findings — impl-deploy (2026-12-04)
- **D1/D2 built.** Code is in `deploy/`: link, logblocks, sim_link, cflib_link, runner, safety, targets, preflight,
  fly, budget. Tests: `tests/test_deploy_{blocks,sim,safety,cflib}.py`, 56 tests, ~14 s. Full suite: 174 passed. Docs:
  `docs/deploy.md` §1-8 (runbook, firmware facts, telemetry layout, packet budget, timing, sim fidelity,
  hardware-only list). cflib 0.1.34 is installed in `.venv`. Nothing in cfsim/, runtime/, train/ or models/ was
  modified.
- **Acceptance 1:** `python -m deploy.fly --sim --policy expert|models/fly/student.npz --targets step` flies 2
  drones in real-time pacing, through the same runner/safety/logging as hardware. Both flights were OK: both drones
  landed, there were no safety events, and there were 0 overruns. Loop lateness p99 was 0.00 ms (max 0.44 ms for
  the expert, 2.49 ms for the student). Hold RMS on the estimate over the last 1.5 s of each 4 s segment: expert
  0.016-0.031 m, student 0.028-0.067 m.
- **Acceptance 2:** every safety trigger is fired in sim_link and ends with the drone landed or stopped: kill
  switch, Ctrl-C, geofence (plus peer land), tilt, stale telemetry (hold-level, then land), battery, NaN/inf action
  (fallback, or land), max time, separation and link error.
- **Acceptance 3:** preflight fails loudly on a wrong firmware tag (2025.12, "2026.08 +5", no reply), a missing or
  absent Flow deck, a wrong estimator or controller, charging, a locked or crashed supervisor and a low battery.
  These are tested with a fake cflib Crazyflie through the real CflibLink code and with sim_link.
- **Acceptance 5: packet budget verdict (docs/deploy.md §5).** One Crazyradio PA can carry 100 Hz for 2 drones
  on paper, but ONLY with a single 26-byte log block per sample. That block is stateEstimateZ int16 pos/vel +
  FP16 attitude/gyro + uint16 vbatMV, exactly 26 B. It needs a minimum of 200 radio transactions/s against an
  estimated 400-600/s for 2 addresses with cflib (utilisation 0.33-0.5). Naive float logging needs 3 blocks
  per sample and would saturate the radio. cflib polls continuously, so the added latency is the wait for the
  drone's next transaction: about U[0, 3.3-5 ms] per direction. That is ~1-3 ms more than cfsim's radio model
  assumes. Not measured: none of the capacity numbers are ours. 50 Hz proposal (needs retraining, NOT done): use
  it if day-1 preflight log_rate < 90 Hz or telemetry age p95 > 15 ms. Train with CFEnv(cmd_hz=50), fly with
  `--rate 50` and a 20 ms log period. CFEnv's log timer is fixed at 100 Hz, so the sim would not model 50 Hz
  telemetry.
- **Loop timing on macOS (measured, docs §6).** time.sleep(d) overshoots by ~0.5·d on this Mac, so the usual
  sleep-then-spin was 1.7 ms late at p50. It is fixed with geometric sleeps plus a 0.5 ms spin: lateness p50 0,
  max ≤ 0.05 ms quiet, ~2 % of one core. A second finding concerns the GIL: Python CPU work in any other thread
  (cflib's threads share the process) made the loop 11 ms late at p50 and missed 53 % of periods with the default
  5 ms switch interval. With `sys.setswitchinterval(0.0005)`, which the runner now sets during flights, p99 is
  1.7 ms with 0 missed periods. The laptop adds < 0.3 ms (policy + packing), which is negligible next to cfsim's
  radio model (~4.7 ms single, ~5.8 ms shared round trip).
- **Firmware handover facts that shaped the runner** (crazyflie-firmware 2026.08):
  - Send the unlock packet before the HL takeoff (RPYT thrust lock).
  - When landing, send the HL land command BEFORE notify-setpoint-stop. An IDLE HL planner outputs a motors-off
    null setpoint, and no RPYT packet may follow a land command because it would cancel it.
  - Pass yaw=None to cflib's HL takeoff/land (the default yaw=0.0 rotates the drone).
  - Emergency stop locks the drone until reboot.
  - The firmware never lands on low battery.
- **Worries:**
  1. The real radio capacity with 2 addresses is unmeasured. It is the biggest open number.
  2. `read_firmware_tag` has never run against a real drone.
  3. The HL-hover → policy handover transient: the MLP never saw an HL-hover start state, and the expert's
     integrators start at zero.
  4. models/fly/student.npz metadata has no firmware or cmd_hz field, so the runner assumes "2026.08" from
     plan-mlp.md and records that assumption in meta.json. impl-pipeline should add them.
  5. cfsim's randomised batteries sag below 3.2 V during takeoff. I used a 1 s debounce and a 2 s grace; the real
     sag needs checking.
  6. sim_link emulates the firmware commander and HL planner from source reading, not from the firmware, and its
     HL position controller's commands go through cfsim's uplink model.
  7. CFEnv keeps only the newest telemetry packet per step, so the sim's telemetry stream has gaps that hardware
     won't have.
  8. Drones fly in separate CFEnv worlds by default, because CFEnv ends a whole world when one drone crashes.
- **impl-calib API agreement:** calib/ builds on FlightRunner, SimWorld (env_kwargs, faults, truth(),
  extra_log_vars), update_metadata and the optional `policy.finished` hook. Key names are in the runner.py
  docstring.
