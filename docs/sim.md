# cfsim — model, rates, parameters, switches, API, performance

Fast batched simulator of a **Crazyflie 2.1+ with Flow deck v2** (30.6 g) flown through **cflib legacy setpoints**
(`send_setpoint(roll, pitch, yawrate, thrust)`) via **one Crazyradio PA**. Numbers and sources: `docs/research.md`
(section refs `§x.y` below). Validation against reference sims: `docs/validation.md`.

## 1. Package layout

| module | content |
|---|---|
| `params.py` | `CrazyflieParams` (N, 53) float64 matrix + named views; `nominal_params(n, overrides)`, `sample_params(rng, n, overrides, scale)`; every column has nominal, randomisation range and source (table §5) |
| `state.py` | per-drone state row layout (N, 205): rigid body, rotors, battery, firmware internals, radio rings, estimator, telemetry; status codes; `OBS_FIELDS` |
| `firmware.py` | port of the stabiliser on the legacy RPYT path: decode, supervisor, gyro LPF, `controller_pid`, legacy mixer, battery compensation, cap, PWM; `FIRMWARE_VERSIONS` (version-dependent constants) |
| `dynamics.py` | rotors (plant cubic + lag), ground effect, drag, rigid body, rotor inertia, floor / wall / ceiling contacts |
| `battery.py` | 1S LiPo OCV(SoC) + internal resistance + drain |
| `estimator.py` | Flow-deck/Kalman error model (or perfect estimate) in the takeoff frame |
| `radio.py` | uplink / downlink latency, jitter, loss; one Crazyradio PA shared by `drones_on_dongle` drones |
| `deploy.py` | deployment helpers shared with the env: `sanitize_actions` / `to_send_setpoint` (same clipping and rounding as the sim), `sim_firmware_for_tag`, `read_firmware_tag` (cflib, lazy import) |
| `drafts.py` | room draft field (OU per world, optional spatial modes); inter-drone downwash |
| `core.py` | numba kernel: `drone_ticks` (one drone, n ticks) + `run_ticks` (`prange` over drones) + `init_state` |
| `env.py` | `CFEnv` batched vector env (reset(mask), auto-reset, multi-drone worlds) |
| `traj_io.py`, `adapter.py` | common command/trajectory format and the comparison CLI (`python -m cfsim.adapter`) |
| `config.py` | extras switches, `Room` |
| `bench.py` (repo root) | benchmark |

## 2. Conventions

World: room frame, origin at the centre of the floor, z up (walls at ±size/2). Body FLU. Quaternion wxyz
body→world. rpy = ZYX, **pitch > 0 = nose down**, roll > 0 = right side down, yaw > 0 = CCW from above.
Estimator/telemetry frame = **takeoff frame** (origin below the spawn point, x along the spawn heading; z = height of
the ToF reference above the floor = CoM z − z_rest), like `stateEstimate.*`.
Motors: M1 front-right (+a, −a) CCW, M2 back-right CW, M3 back-left CCW, M4 front-left CW (§1.2, §10).

**Command signs (locked by tests, `tests/test_firmware.py`)** — the env action and the adapter's setpoint rows are
cflib **caller** arguments; cflib's `-pitch` packing is applied once in `radio.uplink_send`:
cflib +pitch → packet −pitch → firmware legacy `sp.pitch = −pitch` vs `state.pitch = −θ` → θ > 0, nose down,
accelerates +x; +roll → φ > 0, accelerates −y; +yawrate → firmware `attitudeRate.yaw = −yawrate` → ψ̇ < 0
(clockwise). Telemetry `stateEstimate.pitch = −θ` (deg). Thrust u16 (default firmware 2026.08): < 1000 → 0 (PID
reset), capped at 60000; on `firmware="master"`: < 7000 → 0, no cap (§3.2).

## 3. Model equations

### 3.1 Rates and loop (one 1 kHz tick, `core.drone_ticks`)
Physics and firmware share the **1 kHz tick** (§1.11, §2.3); attitude + rate PID run on even ticks (500 Hz);
estimator 100 Hz (ToF 40 Hz); log block 100 Hz; commands at `cmd_hz` (default 100 Hz → 10 ticks per env step).
```
[step start] laptop sends cmd (cflib) -> uplink ring with arrival time
tick: uplink_receive (decode packets that arrived) -> fw_tick (sensors, supervisor, PID, mixer, compensation, cap)
      -> plant thrust f_ss,i(PWM_i, V_term) -> physics_step (rotor lag, GE, forces, torques, integrate, contacts)
      -> battery_step -> t += 1 ms -> estimator (every 10 ticks, or perfect every tick) -> log sample (every 10
      ticks, phase log_phase) -> downlink_receive
```
Why 1 kHz physics: the firmware's battery-compensation filter, gyro LPF and mixer run at 1 kHz, the rate loop at
500 Hz; same-rate physics avoids aliasing and needs no sub-stepping logic. It costs ~0.25 µs/tick/core, so a 500 Hz
physics variant was not needed for speed.

### 3.2 Firmware port (`firmware.py`, §2.1–2.8)
* **Firmware version** (`CFEnv(firmware=...)`, adapter `--firmware`, `firmware.FIRMWARE_VERSIONS`; docs/audit.md
  MAJOR-1/3). Only these constants differ between versions on the RPYT path (controller, PID, mixer, supervisor and
  stabiliser sources are identical between release 2026.08 and master 2231bbf):

  | `firmware` | RPYT MIN_THRUST | RPYT cap | THRUST_MAX | THRUST_MIN | hover u16 (30.6 g) | notes |
  |---|---|---|---|---|---|---|
  | **"2026.08"** (default) | 1000 | 60000 | 0.12 N | 12.82 mN | 40 985 | latest release (2026-08-20); also 2025.12.1, 2026.04 (aliases) |
  | "master" | 7000 | none | 0.12 N | 12.82 mN | 40 985 | ≥ 0be18f4 "Fix thrust limits in RPYT commander" (2026-09-15), checked at 2231bbf |
  | "2025.12" | 1000 | 60000 | 0.1125 N | 20 mN | 43 717 | first release with the 2.1+ compensated cubic |

  Firmware older than 2025.12 (e.g. 2025.02) has no battery-compensated cubic: u16 is PWM duty there — not
  supported, reflash. The 60000 cap of the release limits the collective thrust to 0.439 N (T/W 1.46 at 30.6 g)
  vs 0.480 N (T/W 1.60) on master. On the releases a command in [1000, 7000) keeps the controller running (motors
  below THRUST_MIN stay off unless roll/pitch/yaw control pushes them up); on master it is "motors off + PID reset".
  THRUST2TORQUE (0.00599 in 2025.12 vs 0.00699) is only used by the force/torque mixer, not by the legacy mixer, so
  it does not change RPYT flight (the plant's κ is a physical parameter).
* Decode (`crtp_commander_rpyt.c`): `thrust == 0` unlocks; `sp.thrust = 0 if locked or raw < MIN_THRUST else
  min(raw, cap)`; `sp.roll = roll`, `sp.pitch = pkt.pitch` (legacy), `sp.yawrate = −pkt.yaw`.
* Boot state: thrust locked until a 0-thrust packet. `CFEnv(unlock_on_reset=True)` (default) emulates the
  deployment code sending `send_setpoint(0,0,0,0)` first; set False to make the policy do it.
* Action rows (env and kernel): a row with **any** NaN = no packet sent this period (the firmware keeps the last
  setpoint; NaN never reaches the PID state — audit MINOR-1). `CFEnv(action_check="clip")` (default, for training)
  clips like `cfsim.deploy.sanitize_actions`: thrust to [0, 65535] then `int()` truncation, roll/pitch/yawrate to
  the float32 range ±3.4e38 (so ±inf becomes finite); `action_check="raise"` raises `ValueError` where cflib would
  (thrust outside 0..0xFFFF, non-finite or non-float32 angles). The kernel clamps the same way as a last guard.
* Supervisor (`supervisor.c`, `supervisor_state_machine.c`; audit MINOR-3): state GROUND (pre-flight / ready /
  Landed) → FLYING when a motor ran above idle within the last 2 s (`isFlyingCheck` hysteresis). FLYING: setpoint
  age > 2 s → **locked** (watchdog, motors off until reset); tumbled → locked; age > 0.5 s → WARNING_LEVEL_OUT
  (roll = pitch = yawrate = 0, thrust kept); no motor for 2 s → GROUND (Landed). LEVEL_OUT: age > 2 s or tumbled →
  locked; fresh packet → FLYING (there is no LEVEL_OUT → Landed transition, so silence that starts < 1.5 s after
  the motors stop still locks, as in the firmware). GROUND has no watchdog or tumble transition: a landed drone
  (motors off ≥ 2 s) is never locked by silence. Tumble check (extra): body specific force z < 0.5 g for 1 s or
  < −0.2 g for 0.1 s; free fall (|a| < 0.1 g on all axes) resets the timers. Evaluated every 1 ms tick (firmware:
  25 Hz with one tumble clock on the 30 Hz-LPF accelerometer — edge timing can differ by ~40 ms, audit MINOR-4).
* Gyro: true body rate (deg/s) + bias + white noise → 2-pole Butterworth 80 Hz @ 1 kHz (DF-II, `lpf2p`, zero-init).
* `controller_pid`: yaw_des += sp.yawrate·0.002 (wrapped); attitude PIDs (roll, legacy pitch, yaw with wrapped
  error/derivative) → rate setpoints; rate PIDs on (gyro.x, −gyro.y, gyro.z) → `saturateSignedInt16`;
  `control.yaw = −yaw`. PID: `e = d − m`, D on measurement, integral clamp, no output limit, dt = 2 ms.
  Gains (kp, ki, kd, ilim): att roll/pitch (6, 3, 0, 20), att yaw (6, 1, 0.35, 360), rate roll/pitch
  (250, 500, 2.5, 33.3), rate yaw (120, 16.7, 0, 166.7) (§2.4). `thrust == 0` → controls 0, all PIDs reset
  (attitude prev = current attitude, rate prev = 0), yaw_des = current yaw.
* Legacy mixer (int16 r = roll/2, p = pitch/2 truncated): m1 = T − r + p + y, m2 = T − r − p − y,
  m3 = T + r − p + y, m4 = T + r + p − y (int32).
* Battery compensation: `Vf += 0.01 (V_bat − Vf)` every tick (τ ≈ 0.1 s, Vf initialised to V_term at reset);
  per motor f = u/65535·THRUST_MAX; f < THRUST_MIN → PWM 0; else PWM = int(65535·V(f)/Vf) with the exact
  Cardano inverse of the 2.1+ cubic; cap: if max > 65535 shift all motors down; negatives → 0; lock → 0.
* PWM → hardware duty: CCR/(ARR + 1) = `(pwm >> 8)/256` (8-bit timer, period 256 counts) with extra
  `pwm_quant`, else pwm/65535 (audit MINOR-7).
* `capAngle`/yaw wraps use a closed form beyond ±540° (bit-identical to the firmware loops below that); inf/NaN → 0,
  so huge or infinite yaw rates cannot hang the kernel (audit MINOR-2; the real firmware's while-loop would hang).

### 3.3 Rotors and plant (`dynamics.py`, §1.4–1.5)
`f_ss,i = thrust_scale · mscale_i · max(0, c0 + c1 V + c2 V² + c3 V³)`, `V = duty_i · V_term`
(c = −0.024765, 0.065238, −0.026793, 0.0067768; the firmware's own 2.1+ thrust-stand fit, so with nominal plant the
compensated thrust command is linear: f ≈ u16/65535 · 0.12 N per motor).
Rotor state `w_i = √f_i`: `w += (1 − e^{−dt/τ})(√f_ss − w)`, τ = τ_up if rising else τ_down (exact
discretisation, stable for any τ ≥ 0; τ = 1 ms works). Nominal τ_up 0.07 s, τ_down 0.09 s (§1.5; the research
note applies: Crazyflow's ~0.11 s includes the 0.1 s compensation filter, which we model explicitly, so we use the
~0.07 s pure-motor value and do not double count).
Rotor speed for inertia terms: Ω_i = √(f_i/kf)·2π/60, kf = 1.6061e-10 N/rpm² (Crazyflow P250).

### 3.4 Rigid body (`dynamics.physics_step`)
```
ground effect (extra): T_i = f_i / (1 − ρ (R/(4 h_i))²), h_i = rotor height (≥ 0.02 m), gain ≤ 1.4, only if R22 > 0.5
F_body = (0, 0, ΣT_i) − diag(Dx, Dy, Dz) Rᵀ(v − v_air)               (drag extra; v_air from drafts)
m v̇ = R F_body + F_ext − m g e_z                                       (F_ext: downwash from other drones)
τ = ( a(−T1 − T2 + T3 + T4), −a(T1 − T2 − T3 + T4), κ(−f1 + f2 − f3 + f4) − J_r Σ s_i Ω̇_i )
J ω̇ = τ − ω × (J ω + h_r e_z),  h_r = J_r Σ s_i Ω_i,  s = (+1, −1, +1, −1)       (rotor_inertia extra)
```
Integrator (1 ms, second order, audit MINOR-8): v explicit, p trapezoidal (exact for the force held over the tick);
ω explicit midpoint (RK2) with the torque held over the tick; quaternion exponential map with the step-average ω,
renormalised. Torque-free rotation keeps kinetic energy to ~1e-8 over 10 s at 3.6 rad/s (explicit Euler gained
0.7 %); P1 `m_aggressive` vs the RK4 references dropped from 1.6 / 1.9 % to 0.05 / 0.47 % (`docs/validation.md`).
Cost ≈ 10 % env-steps/s together with the other audit fixes (§8).
Accelerometer (tumble check): specific force Rᵀ(a + g e_z)/9.81.

### 3.5 Contacts and room (`config.Room`, default 6 × 6 × 3 m, origin floor centre)
Floor (z = 0, CoM rests at z_rest = 0.02 m): below z_rest → landed: z clamped, v = 0, ω_xy = 0, attitude
levelled (heading kept), yaw spin stopped while pressed on the floor. Takes off when thrust exceeds weight.
Crash (if `Room.crash`): touchdown with v_z < −2 m/s, |v_xy| > 1 m/s or tilt > 45° (ASSUMPTIONS); any wall within
the rotor-tip radius 0.07 m; ceiling within 0.03 m → status code, drone frozen, episode terminated.

### 3.6 Battery (`battery.py`, §6)
OCV(SoC) piecewise linear through the firmware table + offset; `P = k_P Σf_i` (k_P = 24/η W/N, η = 1.1);
`V = OCV − R(I_idle + P/V)` solved exactly; `SoC −= I dt/(3600 C)`. Result (nominal, altitude-held hover): 2.0 A,
PWM 43 k → 50 k, low-battery 3.2 V after **6.5 min** (spec 7 min; `tests/test_subsystems.py`).

### 3.7 Estimator (`estimator.py`, §4.4) — see module docstring
Off: perfect (truth in the takeoff frame, every tick → controller sees true attitude like the gpd reference).
On (100 Hz, sample-and-hold): yaw drift b_ψ, flow velocity scale error, OU velocity noise σ·max(1, h/0.5),
dead-reckoned x/y, ToF z at 40 Hz with the firmware σ(d) model and 20 ms smoothing, attitude bias + OU noise.
Measured: 30 s hover at h = 0.5 m → per-axis xy error std 0.10 m (matches the ±10 cm reports §4.3).

### 3.8 Radio (`radio.py`, §5) — one Crazyradio PA shared by `drones_on_dongle` = k drones
uplink delay = 1.5 ms + |N(0, 0.5 ms)| + (k − 1)·slot·U; downlink = 1.5 ms + |N(0, 0.5 ms)| + k·slot·U after the
100 Hz log sample; loss 1 % each way; slot = 1 ms per dongle transaction (ASSUMPTION from the 3–5 ms round trips);
link load = k·(cmd_hz + 100)·slot — above 1 the env adds the overload fraction to the loss (warning).
Measured nominal round trip (uplink incl. the 1 kHz tick grid + downlink transit): **4.7 ms for k = 1** (research
§5 cites ~4 ms; 2.99 ms for 4 B / 4.77 ms for 28 B), 5.8 ms for k = 2 (was ~8 ms / ~10 ms before the audit fix,
which used research's 3 ms + |N(0, 1 ms)| "recommended" base). Randomisation keeps the conservative case: base
U[1, 8] ms up / U[1, 10] ms down, jitter σ U[0.2, 2] ms, slot U[0.7, 2] ms.
**`drones_on_dongle`** defaults to `drones_per_world`. The user's hardware is 2 drones on ONE Crazyradio PA, so a
single-drone training env for that setup must use `CFEnv(..., drones_on_dongle=2)` (+0.5 ms mean uplink and
+0.5 ms mean downlink latency; load 0.4 at 100 Hz). `radio_share` is the old name (still accepted).
Out-of-order packets are dropped by sequence number. A row with any NaN in an action = no packet sent that period.
Not modelled: the firmware may re-arm the thrust lock after a watchdog level-out (commander priority reset) — open.

### 3.9 Drafts (`drafts.py`, §7) and downwash (§1.9)
Per world OU air velocity, σ_h 0.05 m/s (σ_v = σ_h/2), τ 3 s; randomised σ_h U[0, 0.15], τ U[1, 10] s; optional
`draft_modes` spatial Fourier modes. Downwash (extra, off by default): F_z = −0.09 N·(T_up/T_hover)(0.3/Δz)
exp(−Δxy²/2σ²), σ = 0.05 + 0.15Δz, for drones of the same world 0.05 < Δz < 1.5 m (ASSUMPTION, Neural-Swarm2).

## 4. Switches (`extras`)

`CFEnv(extras="default" | "none" | {...})`; dict keys override the "default" set (or "none" with `"base": "none"`;
the adapter layers JSON on "none").

| extra | default env | "none" (adapter) |
|---|---|---|
| sensor_noise (gyro noise + bias) | on | off |
| estimator (Flow-deck error model) | on | off (perfect) |
| radio (latency/jitter/loss) | on | off (instant) |
| battery (drain + sag) | on | off (V = bat_v_fixed = 3.8 V) |
| drafts | on | off |
| ground_effect | on | off |
| drag | on | **on** (physics; override drag_lin = 0 to remove) |
| rotor_inertia | on | **on** (physics; override prop_inertia = 0) |
| pwm_quant (8-bit PWM) | on | off |
| tumble_check | on | off |
| downwash | off | off |

Room switches: `Room(floor, walls, crash, size_x, size_y, height, ...)`.

## 5. Parameters (`params.py`; randomisation in `sample_params`, `rand_scale` shrinks all ranges)

u = uniform absolute, x = multiplicative uniform, n = N(0, σ) clipped.

| name | nominal | randomisation | source |
|---|---|---|---|
| mass | 0.0306 kg | u[0.0295, 0.0320] | §1.1 29 g + Flow deck 1.6 g |
| Ixx, Iyy / Izz | 1.45e-5 / 2.25e-5 kg m² | x[0.8, 1.2] each | §1.3 |
| arm (rotor x=y offset) | 0.0325 m | x[0.92, 1.08] | §1.2 |
| rotor_z | 0.012 m | – | §1.2 |
| prop_r | 0.0235 m | – | §1.2 |
| g | 9.81 | – | §9 |
| z_rest | 0.020 m | – | ASSUMPTION (§1.8) |
| thrust_scale / mscale1..4 | 1 | x[0.9, 1.1] / x[0.97, 1.03] | §9 |
| kappa | 0.0069929 m | x[0.8, 1.2] | §1.4 |
| tau_up / tau_down | 0.07 / 0.09 s | u[0.045, 0.12] / u[0.06, 0.25] | §1.5 |
| rotor_J | 2.7e-8 kg m² | x[0.7, 1.3] | §1.7 |
| kf_rpm | 1.6061e-10 N/rpm² | – | §1.4 (Crazyflow) |
| drag_x, drag_y / drag_z | 0.013515 / 0.016775 N s/m | x[0.6, 1.4] | §1.6 |
| ge_rho | 4 | u[2, 9] | §1.8 |
| bat_cap_ah | 0.250 | u[0.20, 0.26] | §6 |
| bat_r_int | 0.20 Ω | u[0.12, 0.35] | §6 ASSUMPTION |
| bat_ocv_offset | 0 V | u[−0.03, 0.03] | §9 |
| bat_i_idle | 0.25 A | u[0.20, 0.35] | §6 |
| bat_kp | 21.8 W/N | η u[1.0, 1.2] | §6 |
| bat_v_fixed | 3.8 V | – | battery extra off |
| soc0 | 1.0 | u[0.75, 1.0] | §9 |
| gyro_noise | 0.25 °/s raw (≈0.1 after LPF) | x[0.5, 3] | §9 ASSUMPTION |
| gyro_bias_x/y/z | 0 | n(0.2 °/s) clip 0.6 | §9 |
| est_vel_sigma / est_vel_tau | 0.03 m/s / 0.2 s | u[0.015, 0.06] / – | §4.4 |
| est_vel_scale | 0 | n(0.03) clip 0.08 | §4.4 |
| est_yaw_drift | 0 | n(1 °/min) clip 3 | §4.4 |
| est_roll_bias, est_pitch_bias | 0 | n(0.5°) clip 1.5° | §4.4 |
| est_att_sigma / est_att_tau | 0.2° / 0.1 s | – | §4.4 / ASSUMPTION |
| est_vz_sigma | 0.02 m/s | – | §4.4 |
| est_tof_scale | 1 | u[1, 3] | §9 |
| up_delay / down_delay | 1.5 / 1.5 ms | u[1, 8] / u[1, 10] ms | §5 (~2 ms one way) |
| up_jitter / down_jitter | 0.5 ms | u[0.2, 2] ms | §5 |
| up_loss / down_loss | 0.01 | u[0, 0.05] | §5 |
| log_phase | 0 ticks | integer U[0, 10) | §5 |
| radio_share | env: `drones_on_dongle` (default drones_per_world) | – | user hardware (1 PA, 2 drones → 2) |
| radio_slot | 1 ms | u[0.7, 2] ms | ASSUMPTION from §5 |
Firmware constants: per version (§3.2 table: MIN_THRUST, cap, THRUST_MAX, THRUST_MIN); fixed: VMOTOR2THRUST
cubic, watchdog 0.5 / 2 s, isFlying hysteresis 2 s, Vbat LPF 0.01, gyro LPF 80 Hz, PID gains above (`firmware.DEFAULT_GAINS`,
overridable via `CFEnv(gains=...)`).

## 6. API

```python
from cfsim import CFEnv, Room, obs_to_flu, OBS_FIELDS
env = CFEnv(n=4096, seed=0, room=Room(6, 6, 3), extras="default", randomize=True, cmd_hz=100,
            max_time_s=20, auto_reset=True, drones_per_world=1, spawn="floor"|"air", spawn_yaw="random"|0.0,
            unlock_on_reset=True, draft_sigma=0.05, draft_modes=0, param_overrides=None, gains=None,
            firmware="2026.08"|"master"|"2025.12", drones_on_dongle=None, action_check="clip"|"raise")
obs = env.reset(mask=None)            # (N, 13) cflib log vars, see OBS_FIELDS; mask = bool (N,) or indices
obs, reward, terminated, truncated, info = env.step(action)   # action (N, 4) send_setpoint args; NaN in row = no packet
info: t, firmware, status (0 running, 1 floor crash, 2 wall, 3 ceiling, 4 watchdog lock, 5 tumble lock), done, world_id,
      truth{pos, vel, quat, rpy, omega, motor_thrust, pwm, vbat, soc, landed, est_pos, est_vel, est_rpy, air_vel,
      takeoff_pos, takeoff_yaw}, obs_age, final_obs (obs before auto-reset)
env.params  -> CrazyflieParams view (N,) per name;  env.params.hover_thrust_u16()  (THRUST_MAX of env.firmware)
env.metadata -> {"firmware": {version, min_thrust, max_thrust, thrust_max_n, thrust_min_n, note},
                 "drones_on_dongle", "cmd_hz", "action_check", "extras"}
```
reward is a zero placeholder. Determinism: same seed + same call sequence → bit-identical results, independent of
thread count (per-drone splitmix64 RNG streams; parallel == serial is tested).

**Multi-drone worlds** (attacker + interceptor): `drones_per_world=k` → drones `[w·k, (w+1)·k)` share a room, a draft
field, one Crazyradio PA (`drones_on_dongle` defaults to k) and episodes (a world ends when any of its drones ends; `reset(mask)`
expands to worlds). Downwash via extra `downwash`. The kernel itself is per-drone; world coupling enters through
the per-drone inputs `air_vel` and `f_ext` held over one command period (`core.run_ticks`), so new couplings
(collisions, capture logic) belong in the env/game layer.

Comparison adapter: `python -m cfsim.adapter --commands in.npz --out out.npz [--override JSON]
[--extras none|default|JSON] [--log-substeps] [--print-params] [--vbat 3.8] [--no-floor] [--firmware 2026.08]`
(the firmware version is echoed in the output meta; `traj_io.py` format, same
as `refs/refcommon.py`; override keys mass, J_diag, arm_xy, km_over_kf, motor_tau (both τ), g, drag_lin,
prop_inertia, or any cfsim parameter name).

## 7. Implementation choices

* **numba** (`@njit(parallel=True, cache=True)`, `prange` over drones; each drone runs all its ticks of a step
  inside one call → no per-tick thread synchronisation, cache-friendly row-major state). `fastmath` off. Pure NumPy
  per-tick vectorisation would need ~200 array ops per tick × 10 ticks per step plus the firmware's integer logic;
  the scalar per-drone kernel is also a near line-by-line port of the C firmware, which is easier to audit.
  Batches < 64 use a serial kernel (thread overhead).
* **float64** throughout: the kernel is scalar (no SIMD benefit from float32), SoC integration over 400 k ticks and
  1 ms position updates are cleaner in float64; firmware float32 rounding differences are ~1e-7 relative.
* numba's on-disk cache does not track constants imported from other modules (state layout) — `cfsim/__init__.py`
  wipes the cache whenever any cfsim source changes. First compile ≈ 5 s.

## 8. Performance (`bench.py`, M5 Max 18 cores, numba 0.68.1, 18 threads; other agents were loading the machine,
load average ~8–10, so numbers are conservative)

Env step = 100 Hz command = 10 × 1 kHz ticks (firmware + physics + battery + estimator + radio) per drone,
policy time excluded. After the audit fixes (2026-12-04: supervisor state machine, firmware-constant vector,
second-order integrator, action sanitising):

| N | extras=default env-steps/s | physics-steps/s | ms/step | extras=none env-steps/s |
|---|---|---|---|---|
| 1 | 36 k | 0.36 M | 0.028 | – |
| 256 | 1.07 M | 10.7 M | 0.24 | 1.13 M |
| 4096 | **3.20 M** | **32 M** | 1.28 | 3.84 M |
| 16384 | 3.05 M | 31 M | 5.37 | – |
A/B on the same loaded machine, interleaved runs (1500 steps): N = 4096 3.07 M (after) vs 3.42 M (before the
audit fixes), N = 256 1.02 M vs 1.12 M → ≈ 10 % slower. Pre-fix single thread, N = 4096: 0.40 M env-steps/s.
Goal ≥ 100 k met ×30.

## 9. Tests (`tests/`, 65 tests, ~2 s warm / ~7 s with cold numba cache)
hover equilibrium (u16 40 985, PWM 42 601 at 3.8 V), free fall (exact), motor-level signs (refs smoke test),
torque magnitudes, motor lag τ (63 % at τ, up and down), fast τ stable, ground effect gain, floor landing / crash,
wall / ceiling crash, rotor-inertia reaction sign, firmware constants per version and LPF coefficients, cubic
inverse, setpoint signs (pitch/roll/yawrate, stateEstimate.pitch = −θ), mixer signs, roll step response (rise,
overshoot, settling, no rate oscillation), stability at randomisation corners with noise and PWM quantisation,
MIN_THRUST cutoff + PID reset + cap **per firmware version** (2026.08 / master / 2025.12, incl. the [1000, 7000) band),
2025.12 thrust map (hover 43 717), thrust lock until a 0 packet, watchdog level-out (0.5 s) and lock (2 s), no lock
after landing (≥ 2 s motors off) but lock when silence starts while flying, tumble lock vs free fall, yaw setpoint
snap on zero thrust, NaN in any action field = no packet (PID never NaN), inf / 1e18 / 1e39 actions (no hang, no
NaN), `action_check="raise"` mirrors cflib, closed-form wrap180, deploy helper == sim decode, refs/refcommon
firmware table == cfsim, env firmware setting + metadata, battery sag direction / compensation / 6.5 min flight,
estimator truth mode, drift statistics, yaw-drift randomisation, radio uplink delay / loss, downlink age, shared-PA
latency, nominal round trip 3–5.5 ms, `drones_on_dongle`, draft statistics, downwash, env obs layout, full-pipeline
takeoff + hover (default extras, randomised), takeoff-frame motion signs, reset(mask), determinism + parallel ==
serial, wall crash + auto-reset, truncation, multi-drone worlds, adapter CLI round trip, torque-free energy
conservation, PWM quantisation CCR/256.

## 10. Deploying to the real drone (checklist)

The env is built so that the deployment loop is `cf.commander.send_setpoint(*to_send_setpoint(action))` at 100 Hz.
Before flying a policy trained in cfsim:

1. **Check the drone's firmware version and set the sim to match.** The RPYT thrust limits differ between versions
   (§3.2 table): release 2026.08 cuts motors below u16 1000 and caps at 60000, master cuts below 7000 and has no cap,
   2025.12 maps u16 to force with THRUST_MAX 0.1125 N (hover u16 43 717 instead of 40 985); anything older than
   2025.12 has no battery-compensated thrust map at all. The default `firmware="2026.08"` is the latest release,
   which is what cfclient's bootloader flashes ("Connect → Bootloader", program the latest release; it also updates
   the nRF51). Ways to read the version of a drone:
   * **cfclient**: connect, then *Help → About* shows `Firmware: <12-hex git revision> (CLEAN|MODIFIED)` (from the
     parameters `firmware.revision0/revision1/modified`). Compare the revision with the commit of the release tag on
     github.com/bitcraze/crazyflie-firmware/releases. `MODIFIED` = locally built, check its sources.
   * **cflib** (not installed in this venv): with a connected `Crazyflie` (`SyncCrazyflie`),
     `cf.param.get_value("firmware.revision0")` / `"firmware.revision1"` / `"firmware.modified"` give the same
     revision; or ask for the version tag string directly with `cfsim.deploy.read_firmware_tag(scf.cf)` (CRTP platform
     port 13, channel 1, command `VERSION_GET_FIRMWARE` = 1 → reply = the build's `V_STAG`, e.g. `"2026.08"`; cflib
     defines the constant but has no public getter). `cfsim.deploy.sim_firmware_for_tag(tag)` maps it to the
     `firmware=` value and refuses unknown or non-release builds (`"2026.08 +3"`).
   * Make the deployment script **assert** the tag at connect time and refuse to fly if it differs from the
     `env.metadata["firmware"]["version"]` the policy was trained with.
2. **Send one `send_setpoint(0, 0, 0, 0)` first** (`cfsim.deploy.unlock_packet()`): the commander's thrust lock is
   only released by a 0-thrust packet. The env does this on reset (`unlock_on_reset=True`); a policy trained with
   that default never learned to unlock.
3. **Convert every action with `cfsim.deploy.to_send_setpoint`**: thrust clipped to 0..65535 and `int()`-truncated
   (cflib raises `ValueError` outside 0..0xFFFF and `struct.pack('<H')` needs an int), angles clipped to the float32
   range — exactly what `CFEnv(action_check="clip")` trained on. A NaN in the action means "send nothing" (None).
4. **Send at a steady 100 Hz** (`cmd_hz` of training). The firmware levels out after 0.5 s without a packet and
   locks the motors (reboot needed) after 2 s while flying; a landed drone (motors off ≥ 2 s) is not locked.
   Commands are cflib *caller* units: roll/pitch in degrees (+pitch = nose down = forward), yaw rate in deg/s
   (+ = clockwise), thrust u16. Do not negate pitch yourself — cflib does it.
5. **Set `drones_on_dongle` to the real radio setup**: 2 drones on one Crazyradio PA → `drones_on_dongle=2`, also
   for single-drone training envs. Same `cmd_hz` and log period (100 Hz) as in training.
6. Observations are cflib log variables in log units (`stateEstimate.*` in the takeoff frame, `stateEstimate.pitch`
   = −θ, `gyro.*` deg/s, `pm.vbat`); log exactly `OBS_FIELDS` at 100 Hz.

## 11. Known simplifications (documented, not changed; docs/audit.md MINOR-4, 9, 10)

* **Tumble check timing** (MINOR-4): evaluated every 1 ms on the raw specific force with two independent timers;
  the firmware runs the supervisor at 25 Hz (`RATE_SUPERVISOR`) on the 30 Hz-LPF accelerometer with one tumble clock
  started at a_z < 0.5 g. Thresholds (0.5 g / 1 s, −0.2 g / 0.1 s) match; lock edges can differ by up to ~40 ms.
  The watchdog / isFlying transitions are likewise evaluated every tick instead of every 40 ms.
* **Floor contact levels the attitude instantly** (MINOR-9, `dynamics.py` floor block): a drone on the floor cannot
  tip, and lateral velocity is zeroed on any contact below the crash thresholds. Optimistic for takeoff with a
  tilt setpoint and for skidding landings; keep policies' takeoff/landing phases conservative.
* **gpd-dmeas patch** (MINOR-10, `refs/gpd/pycffirmware_dmeas/src/modules/src/pid.c`): wraps Δ to ±180° for all
  PIDs (current `pid.c` only for yaw) and gives a zero first derivative after a reset (current firmware: rate PIDs
  prevMeasured = 0 → first-tick derivative kick when gyro ≠ 0). Irrelevant for manoeuvres starting at rest; the P2
  yaw-failure explanation (D on error vs measurement) is unaffected.
