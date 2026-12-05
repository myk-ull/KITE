# cfsim independent audit (2026-12-04)

Auditor: independent agent (did not build cfsim). Scope: conventions vs primary sources, physics, battery/estimator/radio,
env API, validation-harness integrity, performance, tests. Nothing in `cfsim/`, `compare/`, `refs/`, `tests/` was
modified. Scratch scripts: `audit/a1_conventions.py` … `audit/a8_wdt_landed.py`; fetched primary sources in
`audit/src/` (crazyflie-firmware master `2231bbf`, 2026-12-02, plus release tag `2026.08` copies `audit/src/rel_*`;
cflib master `commander.py`).

**Bottom line.** I found **no CRITICAL sign or unit error**. Every convention a policy depends on is correct
end-to-end, through the full default pipeline (radio, estimator, noise, battery) and at arbitrary takeoff heading:
cflib +pitch → +x, +roll → −y, +yawrate → clockwise, `stateEstimate.pitch = −θ`. The firmware PID port matches
current `pid.c` / `attitude_pid_controller.c` / `controller_pid.c` line by line. The most important problems: the
legacy-commander thrust limits match **neither** the current firmware **nor** the latest release (MAJOR-1). The
validation cannot catch that, because the reference's decode, mixer and battery compensation are Python copies written
by the same team (MAJOR-2). The thrust map is only valid for firmware ≥ 2025.12.1, so the drones' firmware has to be
pinned (MAJOR-3).

---------------------------------------------------------------------------------------------------------------------

## Findings, ranked

### CRITICAL
None found.

### MAJOR

**MAJOR-1: RPYT thrust limits are a hybrid of two firmware versions (MIN_THRUST 7000 *and* cap 60000).**
`cfsim/firmware.py:31-36,143,280`; also `refs/refcommon.py:63-79` and `tests/test_firmware.py:14,119-122`.
- Evidence: in current master `crtp_commander_rpyt.c`, `MIN_THRUST = (uint16_t)(THRUST_MIN/THRUST_MAX*UINT16_MAX)` = 7000
  and `setpoint->thrust = rawThrust;`, with no upper cap. Commit `0be18f4` "Fix thrust limits in RPYT commander (#1708)"
  (2026-09-15) removed `fminf(rawThrust, MAX_THRUST)` and the 60000 cap. The latest *release* `2026.08` (2026-08-20)
  still has `MIN_THRUST 1000`, `MAX_THRUST 60000`. cfsim uses 7000 **and** 60000. research.md §2.1 itself says
  there is no cap, so the code contradicts the project's own research.
- Effect, measured: `audit/a8` shows that send_setpoint(…, 65535) decodes to 60000. At 30.6 g the reachable collective
  thrust is 0.439 N (T/W 1.46) instead of 0.480 N (T/W 1.60) on master. The 0.12 N/motor top is physically reachable:
  it needs V_motor 3.08 V, and V_term is ≥ 3.18 V even at 40 % SoC (computed with the sim's battery model). Excess climb
  acceleration is 4.5 vs 5.9 m/s², about 30 % less in the sim.
- Failure scenario: an interceptor policy trained to saturate thrust gets about 30 % more climb authority on a real
  drone running master than in training. On the 2026.08 release, commands in [1000, 7000) keep the PID running in reality
  but zero all motors and reset the PIDs in the sim. That matters for low-thrust descents and landing flares.
- Fix: make the commander version a parameter (`fw_rpyt="master"` → 7000/no cap; `"2026.08"` → 1000/60000), default it
  to the firmware actually flashed, and fix `test_constants`.

**MAJOR-2: the closed-loop validation (P2/P2b) is common-mode for everything except `controllerPid` and `lpf2p`.**
`refs/gpd/run.py:325-385` (`_setpoint`, `_power_distribution`) and `refs/refcommon.py:63-79`.
- Evidence: in the gpd reference, only `firm.controllerPid` and `firm.lpf2pApply` are real firmware C code. The RPYT
  decode (`rc.rpyt_thrust`, with the same 60000 cap), the legacy mixer, battery compensation, the cubic and capping are
  Python re-implementations by the same project. The setpoint fields are written directly, so `crtp_commander_rpyt.c`
  is never executed. The supervisor/watchdog, thrust lock, estimator and radio are not in the reference at all.
- Consequence: a P2b PASS shows that the PID port equals the C PID. I re-derived 0.001° RMSE myself. It does **not**
  independently validate the decode, mixer or battery chain. MAJOR-1 went through every PASS for this reason. P3
  (hover thrust 40985) is **tautological**: the plant cubic and the firmware's inverse cubic are the same constants at
  the same V_bat, so the sim hovers at exactly m·g/4/0.12·65535 by construction (`audit/a5`: az = −5e-5 m/s²).
- Fix: in the gpd adapter, call the real decoder (`crtpCommanderRpytDecodeSetpoint`, `powerDistribution`,
  `motorsCompensateBatteryVoltage`) from a current-firmware build. At minimum, state in validation.md that these
  stages are unvalidated, and relabel P3 as a consistency check, not a validation.

**MAJOR-3: the thrust semantics are only valid for firmware ≥ 2025.12.1; the sim does not record or enforce the
firmware version.** `cfsim/firmware.py:25-30`.
- Evidence: `platform_defaults_cf2.h` at tag `2025.12` has `THRUST_MAX 0.1125f` and `THRUST2TORQUE 0.005964552f`,
  which shifts hover u16 by about 6.7 % and yaw authority by about 17 %. Tag `2025.02` has no
  `CONFIG_ENABLE_THRUST_BAT_COMPENSATED` cubic at all, so u16 is PWM duty there: non-linear and dependent on battery
  voltage. `2025.12.1`, `2026.04`, `2026.08` and master all match cfsim (0.12 N, 0.0069929 m, same cubic). I diffed
  `controller_pid.c`, `pid.c`, `attitude_pid_controller.c`, `power_distribution_quadrotor.c`, `supervisor.c` and
  `stabilizer.c`: they are identical between `2026.08` and master, and `motors.c` differs only in init order.
- Failure scenario: a drone still on a 2025 release hovers at a different u16, so a policy's thrust prior is wrong by
  7 % or more, and in the worst case the thrust curve has a different shape.
- Fix: add a firmware-version field to the env and docs, and have the deployment script assert the firmware version
  via cflib before flight. Combine with MAJOR-1.

**Open sim-to-real risk (not a code bug, already disclosed in validation.md §2):** with ground-truth state, the
firmware PID gives a roll-step rise of 0.32 s, while Crazyflow's model identified on real flights (`so_rpy_rotor_drag`)
gives 0.10 s. Nobody has checked this against real 2.1+ `stabilizer` logs. Until that is done, the attitude-loop
bandwidth is the largest unvalidated sim-to-real assumption. Domain randomisation does not cover it: the PID gains
are fixed.

### MINOR

1. **NaN in roll/pitch/yawrate permanently poisons the PID state.** `cfsim/core.py:35` only treats a NaN *thrust* as
   "no packet". `audit/a7`: one step with roll = NaN makes `pid_i` and `rate_des` NaN forever. Afterwards
   `int(NaN)` becomes 0 on arm64, so the roll axis silently has zero control output for the rest of the episode, with
   finite obs and no termination. The real firmware would behave similarly, but the env should reject NaN, or treat any
   NaN in a row as "no packet", or terminate.
2. **`inf` (or huge, about 1e18) yawrate hangs the kernel.** `firmware.py:84-90` `wrap180` loops forever on
   `YAW_DES = inf`. `audit/a7 inf` was killed by `timeout 60`. A policy bug would freeze training with no error. Fix:
   clip or validate the action in `env.step`, or use `math.fmod`.
3. **Watchdog lock while landed.** `firmware.py:181` locks after 2 s without packets whenever the drone has *ever*
   flown (`FLOWN`). The firmware (`supervisor_state_machine.c` `transitionsLanded`) has no WDT→lock transition once
   `isFlying` (2 s motor hysteresis) has dropped. `audit/a8`: the sim gives `FW_LOCK = 4` after landing plus 3 s of
   silence; the firmware would not lock. This only affects NaN "no-packet" use after landing.
4. **Tumble check simplified.** `firmware.py:186-200` uses the raw specific force at 1 kHz with two independent timers.
   The firmware uses the 30 Hz-LPF accelerometer at 25 Hz (`RATE_SUPERVISOR`) with a single tumble clock started at
   az < 0.5. Thresholds 0.5 / 1 s and −0.2 / 0.1 s match. The edge timing can differ by up to about 40 ms.
5. **Radio latency defaults are higher than the cited numbers, and the single-drone default ignores the shared PA.**
   Nominal one-way = 3 ms + |N(0, 1 ms)| (mean 0.8) + tick quantisation, so about 4 ms each way and about 8 ms round
   trip. research §5 says about 4 ms round trip (2–3 ms each way), and the randomisation goes up to 8–10 ms one way.
   That is conservative rather than wrong. Separately, `env.py:79` gives `radio_share = drones_per_world`, so
   single-drone training (k = 1) models a dedicated dongle, while the user's hardware shares one PA between two drones
   (+1 ms up and +2 ms down in this model). Pass `radio_share=2` for the real setup.
6. **Thrust lock and cflib range checks are hidden.** `unlock_on_reset=True` by default (`env.py`), and
   `radio.uplink_send` silently clamps and truncates thrust. Real cflib raises `ValueError` outside 0..65535, and
   `struct.pack('<H')` needs an int. The deployment wrapper must send one thrust-0 packet first, then `int(clip(…))`.
   Document this next to the action spec.
7. **8-bit PWM quantisation uses /255.** `firmware.py:264-267` uses `duty = (pwm>>8)/255`. The timer is CCR/(ARR+1)
   = CCR/256, and the Bitcraze cubic was fitted against `V_bat·PWM/65535`. The net bias is about +0.1–0.4 % in motor
   voltage, which is negligible next to ±10 % thrust randomisation.
8. **Explicit body-rate Euler slightly gains energy** in torque-free rotation (`audit/a3`: +0.7 % kinetic energy,
   0.3 % change in |L| over 10 s at |ω| = 3.6 rad/s). The quaternion norm stays exact (≤ 1e-16). Negligible in closed
   loop. P1 `m_aggressive` (1.6–1.9 %) is the matching O(dt) phase lead against RK4, as validation.md explains.
9. **Floor contact levels the attitude instantly** (`dynamics.py` floor block). A drone on the floor cannot tip, and
   lateral velocity is zeroed on any contact below the crash thresholds. This is optimistic for takeoff with a tilt
   setpoint or for skidding landings.
10. **gpd-dmeas patch details** (`refs/gpd/pycffirmware_dmeas/src/modules/src/pid.c`): it wraps Δ to ±180 for *all*
    PIDs, while current `pid.c` wraps only `isYawAngle`. After a reset it gives a first derivative of 0 (NaN sentinel),
    whereas current `pidReset(pid, actual)` uses prevMeasured = actual (rate PIDs: 0, so there is a first-tick kick when
    gyro ≠ 0). Neither matters for manoeuvres that start at rest. The P2 yaw-failure explanation is confirmed:
    gpd-dmeas differs from gpd-dyn only by this patch, and it reproduces our yaw trajectory to 0.002° (I re-derived
    this). The 0.35 kd × 60°/s = 21°/s derivative-on-error feed-forward explains the 2.1° RMSE.

---------------------------------------------------------------------------------------------------------------------

## Checked and found correct (evidence)

**Primary-source conventions (line by line).**
- cflib `send_setpoint` packs `'<fffH', roll, -pitch, yawrate, thrust` with x-mode off. This is applied exactly once
  in `radio.uplink_send`.
- RPYT decode: `attitude.pitch = values->pitch` (legacy), `attitudeRate.yaw = -values->yaw`; the thrust lock is
  released by a 0 packet.
- `controller_pid.c`: yaw-rate integration with `capAngle`, `yawMaxDelta` = 0 by default (so no clamp), rate PID fed
  `(gyro.x, −gyro.y, gyro.z)`, `control->yaw = −yaw`, and the thrust == 0 reset that also re-seeds yaw. All are
  ported. PID rate 500 Hz (`ATTITUDE_RATE`), dt 0.002.
- `pid.c`: derivative on measurement, yaw wrap, integral clamp, `outputLimit` 0, kff 0. The D filters are off by
  default (`ATTITUDE_LPF_ENABLE` / `ATTITUDE_RATE_LPF_ENABLE` false).
- Gains and integral limits equal `platform_defaults_cf2.h`. int16 saturation is ±32767 with truncation.
- Legacy mixer: `int16 r/2, p/2`, int32 sums, then battery compensation (`b = 0.01` LPF, Cardano inverse, < THRUST_MIN
  → 0, Vbat < 2 V → 0), then highest-motor shift capping with idle 0 (`CONFIG_MOTORS_REQUIRE_ARMING` n).
- Gyro `lpf2p` 80 Hz @ 1 kHz, same coefficients and form as `filter.c`. `kalmanCoreExternalizeState` pitch =
  −θ·RAD_TO_DEG. The Kalman attitude changes at 100 Hz (`PREDICT_RATE`), which is matched by the 100 Hz
  estimator hold.
- Watchdog 500 ms level-out and 2 s shutdown. Tumble thresholds 0.5 g / 1000 ms and −0.2 g / 100 ms.
  `CONFIG_SUPERVISOR_CRASH_DETECTION_G` default 0 (off). MIN_THRUST is 7000 in both float32 and float64.

**End-to-end behaviour** (`audit/a1`, CFEnv with extras none and default, spawn yaw 0 and 1 rad, 0.6–1.0 s):

| command | result |
|---|---|
| +pitch 10° | heading-frame vx +0.71 m/s, vy 0.00; θ = +10.0–10.4°; obs pitch −10.0 to −10.4°; obs vx +0.60–0.72 |
| +roll 10° | vy −0.70 m/s; obs vy −0.61 to −0.72 |
| +yawrate 60 | yaw −47 to −48° after 1 s; ω_z −62 °/s; obs yaw and gyro.z negative |

**Physics** (`audit/a3`, plus code reading):
- Hover u16 = 40984.8 at 30.6 g.
- Yaw torque from kappa (THRUST2TORQUE) matches to machine precision. Drag is applied in the body frame on
  air-relative velocity, and the world-frame result matches −D·v/m exactly.
- Torques τ = (Σ y_i T_i, −Σ x_i T_i, κ(−f1 + f2 − f3 + f4)) with M1 FR, M2 BR, M3 BL, M4 FL. Spin directions (M1/M3
  CCW, reaction −z) are consistent with the firmware yaw sign.
- Gyroscopic term −ω×(Jω + h_r e_z) and rotor-acceleration reaction. The quaternion exponential map (right multiply,
  body rates) is renormalised.
- Ground effect is per rotor at rotor height (CoM + R·r_i), ρ = 4 [2, 9], clipped at 2 cm and gain 1.4, as research
  §1.8. Free fall is exact (test). Units are consistent: deg/deg·s⁻¹ inside the firmware, rad outside, N, g units for
  the accelerometer, u16 vs PWM ratio kept separate.

**Battery, estimator and radio.**
- About 0.4 V hover sag, and about 6.5 min to 3.2 V (tests reproduce this).
- The controller uses the *estimated* attitude (`EST_RPY`) and the *noisy, filtered* gyro. Battery compensation uses
  the sagged terminal voltage.
- Flow-deck xy drift: σ ≈ 0.10 m after 30 s (OU model: sqrt(2σ²τt) = 0.104).
- Latency is applied once per direction. Stale or reordered packets are dropped by sequence number; the telemetry
  keeps the newest sample. Mean obs age is 12.6 ms (`audit/a2`).

**Env API** (`audit/a6`, `audit/a2`).
- Every domain-randomisation range in `params._SPEC` is actually applied: min/max at N = 4096 equal the spec bounds.
  Drafts σ_h is U[0, 0.15] and τ is U[1, 10].
- `reset(mask)` leaves other drones' state, params, RNG and draft field untouched.
- Results are bit-identical across 18, 3 and 1 numba threads and across parallel vs serial runs.
- Auto-reset returns the new episode's obs, with `final_obs` set. Multi-drone worlds share drafts and reset and
  terminate together.
- No ground truth leaks into obs: obs come only from the estimator, the filtered gyro and the V_term telemetry, after
  the radio model.

**Validation harness** (`audit/a4`, `audit/a5`).
- Fresh re-runs of `ours-fast` are bit-identical to the cached `compare/out` files. The cache key hashes all
  `cfsim/*.py`, and numba stale-cache invalidation is in `__init__.py`.
- All sims share the same 1 ms time grid and the same t0.
- The matched override is honoured: gpd meta echoes it, ours echoes it, and Crazyflow and L2F agree with ours to < 1 %
  on pulse, yaw and thrust-step manoeuvres, which would be impossible with ignored overrides.
- Re-derived values: P2b sp_roll_p10 RMSE 0.001° and rise 0.324 / 0.324 s. P2 vs gpd-dyn 0.079° and 0.324 vs
  0.342 s. P2 yaw ±60 vs gpd-dyn 2.122°. All match the report.
- P1/P2 excursions are not vacuous: rotations of 5–20°, displacements in cm. Hover rows are sanity checks only.

**Performance** (`bench.py`, machine load 13–23 from other agents):

| config | N = 256 | N = 4096 |
|---|---|---|
| extras default | 1.07–1.12 M env-steps/s | 2.98–3.18 M env-steps/s |
| extras none | 0.75 M | 3.73 M |
| single thread, default | – | 0.53 M |

This is consistent with the claimed 1.13 M / 3.40 M given the load. The ≥ 100 k goal is met by about 30×.

**Tests.** 46 passed in 2.1 s.

---------------------------------------------------------------------------------------------------------------------

## Tests: weak spots and gaps

- `test_constants` and `test_min_thrust_cutoff_and_reset` lock in the wrong cap (MAJOR-1).
- `test_hover_thrust_and_pwm` and P3 are tautological: the same cubic is used on both sides.
- `test_battery_sag_direction` and `test_estimator_drift_statistics` check the model's own parameter choices and
  formulas, not external data. They are fine as regression tests but are not validation.
- Untested behaviours:
  - NaN or inf actions (MINOR-1/2).
  - Watchdog after landing (MINOR-3).
  - Decoded thrust in [1000, 7000) and > 60000 against a firmware version.
  - Closed-loop drift caused by estimator attitude bias.
  - Takeoff from the floor through ground effect with a tilt setpoint.
  - `radio_share` default for the 2-drone/1-PA hardware.
  - Downwash in closed loop.
  - Obs time alignment, i.e. telemetry age vs command, under the shared PA.

---------------------------------------------------------------------------------------------------------------------

## Resolution (fix-audit, 2026-12-04)

Firmware facts used (verified from source): release **2026.08** (2026-08-20) `crtp_commander_rpyt.c` has
`MIN_THRUST 1000`, `MAX_THRUST 60000`, `setpoint->thrust = fminf(rawThrust, MAX_THRUST)`; **master** 2231bbf has
`MIN_THRUST = THRUST_MIN/THRUST_MAX*UINT16_MAX` (7000) with bat. compensation and no cap; **2025.12** has the same
RPYT file as 2026.08 (identical md5) but `THRUST_MIN 0.02f`, `THRUST_MAX 0.1125f`; 2025.12.1 and 2026.08
`platform_defaults_cf2.h` differ only in comments. `motorsCompensateBatteryVoltage` and
`power_distribution_quadrotor.c` are unchanged 2025.12 → master. Real drones are expected to run the latest release
(cfclient flashes it), so the default is `"2026.08"`.

| finding | what was done | where | test / evidence |
|---|---|---|---|
| **MAJOR-1** RPYT limits hybrid | Firmware version is now a setting: `firmware="2026.08"` (default; 1000 / cap 60000) \| `"master"` (7000 / no cap) \| `"2025.12"` (1000 / 60000, THRUST_MAX 0.1125, THRUST_MIN 0.02); aliases 2025.12.1, 2026.04 → 2026.08. Constants reach the kernel as a 4-vector (`firmware.fw_consts`). Plumbed through `CFEnv(firmware=)`, `env.params.hover_thrust_u16()`, `python -m cfsim.adapter --firmware`, `refs/refcommon.py` (`FIRMWARE_VERSIONS`, `rpyt_thrust(raw, version)`, `uint16_to_motor_newton(u16, version)`, `add_firmware_arg`), `refs/gpd/run.py` and `refs/crazyflow/run.py` (`--firmware`; `--rpyt-min-thrust` now only an override), `compare/sims.py` (`FIRMWARE = "2026.08"` passed to every setpoint adapter). Version echoed in `env.metadata`, `info["firmware"]`, adapter `--print-params` and output meta of ours / gpd / Crazyflow. | `cfsim/firmware.py`, `core.py`, `radio.py`, `env.py`, `params.py`, `adapter.py`; refs; compare | `test_constants` (rewritten), `test_min_thrust_cutoff_and_reset[2026.08/master/2025.12]` (incl. the [1000, 7000) band: PID keeps running on the release, reset on master; cap 60000 vs none), `test_firmware_2025_12_thrust_map`, `test_env_firmware_setting_and_metadata` (full-thrust force ratio master/2026.08 = 65535/60000), `test_refcommon_firmware_table_matches_cfsim` |
| **MAJOR-2** common-mode validation | `docs/validation.md` §1.1 (generated by `compare/report.py`) now states per pipeline stage what it is checked against: only `controllerPid` and `lpf2p` against real firmware C (pycffirmware); RPYT decode, mixer, battery compensation, thrust cap against our own Python copies (common-mode); supervisor, estimator, radio, battery not in any reference; P1 physics against independent code. P3 renamed **C3 "consistency check, not validation"** and called tautological. The gpd authority row no longer claims the setpoint decode. gpd adapter meta lists `real_firmware_code` vs `python_reimplementation`. Using real firmware decode/mixer was **not** straightforward: pycffirmware (2021 fork) exposes no `crtpCommanderRpytDecodeSetpoint` / `powerDistribution` / `motorsCompensateBatteryVoltage` (checked with `dir()`) and its mixer predates the 2.1+ cubic → documented as open. | `compare/report.py`, `refs/gpd/run.py`, `refs/README.md` | `docs/validation.md` §1–2 |
| **MAJOR-3** version not recorded/enforced | Covered by the setting above + `docs/sim.md` §3.2 version table (incl. "< 2025.12 unsupported, reflash") and §10 checklist: how to read the version (cfclient *Help → About* git revision; cflib params `firmware.revision0/1/modified`, or the CRTP platform `VERSION_GET_FIRMWARE` tag via `cfsim.deploy.read_firmware_tag`), `cfsim.deploy.sim_firmware_for_tag` maps/refuses tags; the deploy script should assert it against `env.metadata`. THRUST2TORQUE (0.00599 in 2025.12) is not used by the legacy mixer → no effect on RPYT flight (the audit's "yaw authority 17 %" applies to the force/torque mixer only). | `docs/sim.md`, `cfsim/deploy.py` | `test_deploy_helper_agrees_with_sim` (tag mapping) |
| MINOR-1 NaN poisons PID | A row with **any** NaN = "no packet" (kernel `drone_ticks` and `deploy.sanitize_actions`), consistent with the NaN-thrust convention; `wrap180` maps non-finite to 0 as a last guard. | `core.py`, `deploy.py`, `firmware.py` | `test_nan_in_any_field_is_no_packet_and_never_poisons_pid` (bit-identical to an all-NaN row; PID finite; roll axis still controlled); `audit/a7_nan.py`: no NaN columns |
| MINOR-2 inf hangs | `wrap180`: bit-identical one-step wrap for \|a\| ≤ 540°, closed form (`np.fmod`) beyond, non-finite → 0. Env boundary `action_check="clip"` (default, training): thrust → [0, 65535] + `int()` truncation, angles → ±FLT32_MAX; `"raise"` raises `ValueError` like cflib. The kernel clamps angles too (adapter path). | `firmware.py`, `deploy.py`, `env.py`, `radio.py` | `test_wrap180_closed_form`, `test_inf_and_huge_actions_do_not_hang_or_poison[inf,-inf,1e18,1e39]`, `test_action_check_raise_mirrors_cflib`; `audit/a7_nan.py inf` returns |
| MINOR-3 watchdog lock while landed | Supervisor is now the firmware state machine: GROUND (ReadyToFly/Landed) → FLYING on isFlying (motor above idle within 2 s); FLYING: WDT 2 s → lock, tumble → lock, WDT 0.5 s → LEVEL_OUT, !isFlying → GROUND; LEVEL_OUT: WDT 2 s / tumble → lock, fresh packet → FLYING; GROUND has no WDT/tumble transition. Level-out override only in LEVEL_OUT. New state columns `SUP`, `T_MOTOR`. Note: `audit/a8` still prints `FW_LOCK 4` — in that script the silence starts 1.5 s after the motors stop, so the 0.5 s WDT warning (t = 2.19 s) precedes the isFlying drop (2.20 s) and the firmware too goes WarningLevelOut → Locked (no LevelOut → Landed transition). | `firmware.py`, `state.py`, `core.py` | `test_watchdog_does_not_lock_landed_drone` (3 s of zero packets, 5 s silence → no lock, flies again), `test_watchdog_locks_when_silence_starts_while_flying`, existing level-out / lock / tumble tests |
| MINOR-4 tumble timing | Documented (docs/sim.md §11, §3.2). | docs | – |
| MINOR-5 radio defaults / shared PA | `CFEnv(drones_on_dongle=)` (default = drones_per_world; `radio_share` kept as alias, conflict raises); recorded in `env.metadata`; docs say single-drone training for the 2-drone/1-PA setup must use 2. Nominal latency lowered to research's cited figure: base 1.5 ms + \|N(0, 0.5 ms)\| each way → measured round trip **4.7 ms** (k = 1; cited ~4 ms, 2.99–4.77 ms) / 5.8 ms (k = 2), was ~8 / ~10 ms. Conservative case kept in the randomisation: base U[1, 8] / U[1, 10] ms, jitter σ U[0.2, 2] ms (now randomised), slot U[0.7, 2] ms. | `params.py`, `env.py`, `radio.py` | `test_drones_on_dongle_parameter`, `test_nominal_round_trip_matches_cited_4ms`; `test_shared_crazyradio_pa_adds_latency` pinned to its old 3 ms base |
| MINOR-6 hidden lock/range checks | `docs/sim.md` §10 "Deploying to the real drone" checklist (firmware version, one thrust-0 packet first, `to_send_setpoint` clip + int, steady 100 Hz, watchdog 0.5 s / 2 s, `drones_on_dongle`, cflib caller units, log fields). New `cfsim/deploy.py` (no cflib import at module import): `sanitize_actions` (used by the env), `to_send_setpoint`, `unlock_packet`, `sim_firmware_for_tag`, `read_firmware_tag`. | `cfsim/deploy.py`, `docs/sim.md` | `test_deploy_helper_agrees_with_sim` (40 random rows incl. NaN, ±inf, −1e40, out-of-range and fractional thrust: helper output == what the firmware port decodes) |
| MINOR-7 PWM /255 | `pwm_to_duty`: `(pwm >> 8)/256` (CCR/(ARR+1), period 256). | `firmware.py` | `test_pwm_quantisation_is_ccr_over_256` |
| MINOR-8 energy gain | Second-order integrator: explicit midpoint (RK2) for ω, quaternion exponential map with the step-average ω, trapezoidal position (force held over the tick). Torque-free 10 s: dE/E +7.3e-3 → 2e-9 (`audit/a3`). P1 `m_aggressive` 1.6 % / 1.9 % → **0.05 % / 0.47 %** (P1 now 36/36). Speed ≈ −10 % (with all other fixes). | `dynamics.py` | `test_torque_free_rotation_conserves_energy`, `test_free_fall_exact` (now exact analytic) |
| MINOR-9 floor levels attitude | Documented (docs/sim.md §11). | docs | – |
| MINOR-10 gpd-dmeas patch details | Documented (docs/sim.md §11). | docs | – |

Side effect: the RNG draw order changed (jitter now randomised), which moved spawn positions;
`test_takeoff_hover_full_pipeline_default_extras` had one drone spawned 0.45 m from a wall hit it after 5 s of the
modelled estimator-bias drift (drift distribution unchanged before/after: median 0.30 m, max ≈ 1.0 m in 6 s over
768 drones). The test now runs without walls (it tests takeoff + hover, not spawn luck).

**After the fixes:** 65 tests pass in ~2 s; `refs/smoke_test.sh` ALL OK; `compare.run_all --force` (281 runs, 36 s):
**P1 36/36, P2 16/19 (unchanged: the 2021-fork D-on-error yaw/random cases), P2b 19/19, C3 1/1 (consistency only)**;
bench N = 4096 3.2 M env-steps/s, N = 256 1.07 M (load ~9).

**Still open:** (1) validate decode / mixer / battery compensation / supervisor against a Python build of the
*current* firmware C (pycffirmware cannot); (2) roll-step rise 0.32 s (firmware PID, truth state) vs 0.10 s
(Crazyflow identified model) — needs real `stabilizer` logs; (3) radio slot time and PA sharing need a measurement
with the real dongle; (4) `read_firmware_tag` is untested without cflib/hardware; (5) the thrust lock possibly
re-armed after a watchdog level-out (commander priority reset) is still not modelled.
