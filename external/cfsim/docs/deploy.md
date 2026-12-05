# Deploying policies to the real Crazyflies (`deploy/`)

These docs cover how any `runtime/` policy (the firmware-copy expert or the trained MLP) flies **2 × Crazyflie 2.1+
with a Flow deck v2, on ONE Crazyradio PA, from this Mac**. The same `FlightRunner`, safety layer and logging also
run against `sim_link`, which is cfsim behind the same link protocol. Everything here was proven against that
simulated link. Nothing has touched real hardware yet: no drone or dongle was attached when this was written.
"Hardware-only" at the end lists what only a real flight can verify.

Written by impl-deploy on 2026-12-04. Sources: crazyflie-firmware tag **2026.08** (commit 54f31e2) and cflib
**0.1.34**, the version installed in `.venv`. File:line citations are in the module docstrings.

## 1. Layout

| file | what |
|---|---|
| `deploy/link.py` | `DroneLink` protocol (stable API), `MonotonicClock` + `precise_sleep_until`, `TelemetryBuffer` (merges log blocks by firmware timestamp, unwraps the 24-bit ms timestamp, estimates sample age, freezes a ground baseline of the clock offset), `MailboxSender` (one sender thread per link, latest-value mailbox for setpoints) |
| `deploy/logblocks.py` | log-block layouts, firmware-exact quantisation (`single2half`, int16 casts), `packet_budget` |
| `deploy/cflib_link.py` | real backend: SyncCrazyflie, log blocks, firmware tag, params (incl. flight-mode and PID defaults), Kalman reset + convergence, latency, `connection_lost` hook, commands through the link's sender thread; `emergency_stop` sends directly from the caller's thread |
| `deploy/sim_link.py` | cfsim backend: `SimWorld` (N drones, one simulated PA), `SimLink`, `SimClock` (fast / realtime), firmware-commander emulation (incl. supervisor `can_fly` / EBUSY and status bits), per-drone params, fault injection (stale, dead link + `connection_lost`, TX backlog, lost takeoff, can_fly late), `truth()` |
| `deploy/runner.py` | `FlightRunner`: static checks (policy metadata, takeoff clearance) → connect → preflight → estimator reset → wait for can_fly → unlock → HL takeoff (checked, re-sent once) → handover check → policy at 100 Hz → HL land, with safety, a parallel e-stop path and logging to `flights/<stamp>_<name>/` |
| `deploy/safety.py` | `RoomConfig` (geofence), `SafetyConfig` (validated limits), `SafetyMonitor`, kill switches |
| `deploy/targets.py` | target schedules and presets (`hover`, `step`, `square`, `updown`) |
| `deploy/preflight.py` | CLI, plus `evaluate()` (checks shared by both backends) |
| `deploy/fly.py` | CLI: `--uris ...` (with required `--room` and `--takeoff-xy`) or `--sim`, `--policy expert\|file.npz`, `--targets`, `--dry-run`, `--allow-metadata-mismatch`; every refusal prints `REFUSING TO FLY: ...` and exits 2 |
| `deploy/budget.py` | packet-budget table and macOS loop-timing measurement |
| tests | `tests/test_deploy_blocks.py`, `test_deploy_sim.py`, `test_deploy_safety.py`, `test_deploy_cflib.py`, `test_deploy_runbook.py` (every §2 command, verbatim, in sim), `test_deploy_linkdrop.py` (real cflib `RadioDriver` on a fake dongle that dies), `test_deploy_fixes.py` (105 tests, ~45 s) |

## 2. Day-of runbook

Do it in this order. Never skip preflight. Every `deploy.*` command in this section is run verbatim against the
simulated twin by `tests/test_deploy_runbook.py` (with `--uris …` replaced by `--sim --n <same count>`, plus
`--fast --quiet` and a temporary `--out`), so a command that refuses or fails is caught before day 1. Keep a hand on the keyboard: **SPACE / ESC / q / ENTER = emergency
stop of both drones** (Ctrl-C does the same). After an emergency stop the drone is *locked* until you power-cycle
it (supervisor_state_machine.c L316-333).

### 2.1 Install (once)
```bash
cd /Users/ezo/cfsim
uv pip install --python .venv/bin/python cflib          # already done: cflib 0.1.34 (+ pyusb, libusb-package)
uv tool install cfclient                                # GUI for flashing / radio config, kept out of the venv
.venv/bin/python -c "import cflib.crtp as c; c.init_drivers(); print(c.scan_interfaces())"   # PA plugged in
```
macOS needs no udev rules. cflib finds libusb through `libusb-package` (Homebrew's copy is in /opt/homebrew/lib).

### 2.2 Flash firmware 2026.08 (each drone, one at a time)
The policy and cfsim assume release **2026.08**. Its RPYT thrust limits and battery-compensated thrust map
differ between versions (docs/sim.md §10).
1. cfclient → *Connect → Bootloader*. Pick the drone (USB cable, or radio at the default address), then
   *Cold boot*. Hold the power button 3 s from off, until the blue LEDs blink.
2. Choose the **2026.08** release for **Crazyflie 2.1+** (the "2.1 brushed" platform, not "2.1 Brushless") and
   *Program*. This also updates the nRF51.
3. After a reboot, *Help → About* should show the 2026.08 revision, `CLEAN`.
   `python -m deploy.preflight` checks the tag again by itself.

### 2.3 Radio addresses (each drone, one at a time)
Both drones share ONE Crazyradio PA. Give them the **same channel and data rate** and **different addresses**.
cflib then puts both links on one `_SharedRadio` thread and switches the address for every packet
(crtp/radiodriver.py L79-232).
1. Power on only drone A. In cfclient, connect at the default `radio://0/80/2M/E7E7E7E7E7`.
2. *Connect → Configure 2.x*: channel **80**, data rate **2M**, address **0xE7E7E7E701**. *Write*, then power-cycle.
3. Repeat with drone B and address **0xE7E7E7E702**. Label the drones A and B.
4. Check: `scan_interfaces()` with one drone on at a time, or just run preflight. If the room's WiFi is busy near
   2.48 GHz, choose another channel for both drones (cfclient shows the link quality).

URIs: `radio://0/80/2M/E7E7E7E701` and `radio://0/80/2M/E7E7E7E702`.

### 2.4 Place and measure
* Measure the room and choose a room frame: x forward, y left, origin on the floor. Note `XMIN XMAX YMIN YMAX
  HEIGHT` and pass them as `--room` (required on hardware). The geofence is the room minus `--margin` on each wall
  (default 1.5 m, minimum 0.5 m) and minus 0.5 m below the ceiling. It is checked on each drone's *estimate*.
* **Each takeoff point needs `margin + 0.3 m` to every wall**, or `fly` refuses before connecting and says which
  drone and by how much. The commands below are for a **4 × 4 × 2.5 m room** (`--room -2 2 -2 2 2.5`) with the
  drones 1.2 m apart, so they use **`--margin 0.5`**: the default 1.5 m leaves each drone a 1 m wide fence that does
  not contain its own takeoff point (audit-deploy B1, 2026-12-04). In a bigger room keep the larger margin.
* Put each drone on a flat, textured floor (the Flow deck needs texture), **≥ 1 m apart**, **facing room +x**.
  The fence is converted into each drone's takeoff frame on the assumption that it faces +x. Measure each takeoff
  position (x, y) in the room frame and pass them as `--takeoff-xy xA yA xB yB`.

### 2.5 Preflight (both drones)
```bash
.venv/bin/python -m deploy.preflight --uris radio://0/80/2M/E7E7E7E701 radio://0/80/2M/E7E7E7E702
```
It connects both drones first, then measures each one, so the rates, latency and sample age include the other
drone's traffic on the shared radio. Every check must say `ok`. The command exits non-zero on any failure:

| check | fails when | fix |
|---|---|---|
| firmware_tag | tag ≠ a build mapped to 2026.08 (e.g. `2025.12`, a local build `2026.08 +3`, no reply) | §2.2 |
| flow_deck | `deck.bcFlow2` ≠ 1 (not seated, or the sensor init failed) | reseat the deck, reboot |
| estimator | `stabilizer.estimator` ≠ 2 (Kalman; the Flow deck forces it, so ≠ 2 usually means no deck) | as above |
| controller | `stabilizer.controller` ≠ 1 (PID) | set the param to 1 in cfclient, or reflash |
| pm_state | not on battery (1 charging / 2 charged = USB plugged in, 3 low power) | unplug USB / swap the battery |
| battery | vbat at rest < 3.8 V | charge |
| supervisor | locked / crashed / tumbled | power-cycle, put it upright |
| log_rate | < 90 Hz of the 100 Hz telemetry block | radio problem: channel, dongle position, fewer extras |
| link_latency | p95 of the pings answered in the 1 s window > 15 ms (warning above 8 ms) | channel, dongle on a USB extension cable away from the laptop |
| flightmode | `flightmode.althold/poshold/posSet/yawMode/stabMode*` or `motorPowerSet.enable` not at the default (left over from cfclient's assisted modes; with althold, RPYT thrust becomes a vz command) | reboot the drone (not persistent) |
| pid_gains | an attitude/rate PID gain differs from the 2026.08 default (persistent EEPROM or volatile override) | clear the persistent params in cfclient, reboot |
| sample_age | sample age p95 > 40 ms at rest (telemetry backlog); warning `sample_age_student` if p50 > 20 ms | channel, fewer log variables; fly the expert |
| tumble_check (warn) | `supervisor.tmblChckEn` = 0 | set it to 1 |

### 2.6 Dry run (no motor command is ever sent)
```bash
.venv/bin/python -m deploy.fly --uris radio://0/80/2M/E7E7E7E701 radio://0/80/2M/E7E7E7E702 \
    --takeoff-xy 0 -0.6 0 0.6 --room -2 2 -2 2 2.5 --margin 0.5 --dry-run --dry-run-s 20
```
It runs the same geometry and policy-metadata checks as a flight (default `--policy expert`; add `--policy
models/fly/student.npz` to check the student's metadata too), preflight and the Kalman reset, then prints
`x y z vx vy roll pitch yaw vbat age` for both drones twice a second. It exits non-zero if any check failed or the
estimator did not converge, and it leaves the terminal mode alone. While it prints, check the **signs** by hand on
drone A:
* slide it +0.5 m forward: x rises by about 0.5;
* slide it left: y rises;
* tilt the right side down: roll > 0;
* nose up: `stateEstimate.pitch` > 0 (legacy sign);
* turn it counter-clockwise from above: yaw rises.

Then put it back, and do the same for drone B.

### 2.7 First flight: expert, one drone, low
```bash
.venv/bin/python -m deploy.fly --uris radio://0/80/2M/E7E7E7E701 --takeoff-xy 0 -0.6 --room -2 2 -2 2 2.5 \
    --margin 0.5 --policy expert --targets hover --height 0.3 --takeoff-height 0.3 --flight-time 5
```
Sequence:
1. unlock packet;
2. notify-setpoint-stop;
3. firmware HL takeoff to 0.3 m in 2 s, then 1 s settle;
4. the expert sends `send_setpoint` at 100 Hz for 5 s;
5. HL land.

Read the printed summary. You want: no EVENT lines; telemetry age p95 < 15 ms; sample age p50 < 20 ms; loop
lateness p99 < 1 ms. Then drone B alone, both drones together, and the step targets at 0.5 m:
```bash
.venv/bin/python -m deploy.fly --uris radio://0/80/2M/E7E7E7E702 --takeoff-xy 0 0.6 --room -2 2 -2 2 2.5 \
    --margin 0.5 --policy expert --targets hover --height 0.3 --takeoff-height 0.3 --flight-time 5
.venv/bin/python -m deploy.fly --uris radio://0/80/2M/E7E7E7E701 radio://0/80/2M/E7E7E7E702 \
    --takeoff-xy 0 -0.6 0 0.6 --room -2 2 -2 2 2.5 --margin 0.5 \
    --policy expert --targets hover --height 0.3 --takeoff-height 0.3 --flight-time 5
.venv/bin/python -m deploy.fly --uris radio://0/80/2M/E7E7E7E701 radio://0/80/2M/E7E7E7E702 \
    --takeoff-xy 0 -0.6 0 0.6 --room -2 2 -2 2 2.5 --margin 0.5 \
    --policy expert --targets step --height 0.5 --flight-time 12
```
**Keep the first days at ≤ 1 m.** If a link dies mid-flight nothing on the laptop can reach that drone: the
firmware holds its last setpoint, at 0.5 s levels out (roll = pitch = 0, yaw rate 0, **last thrust kept**,
supervisor.c L625-635) and at 2 s locks: motors off, it falls, power-cycle needed (supervisor_state_machine.c
L141-148, L249-261). The runner lands the other drone as soon as cflib reports the loss (or 0.1 s after the
telemetry stops, whichever is first). An HL land that was already running finishes on board.

### 2.8 Then the student
**Before the first student flight: expert check** (audit-ml m6, from fix-calib). Fly one C4 on one drone with a
full pack, then check the measured hover thrust against the expert:
```bash
.venv/bin/python -m calib.run C4 --uris radio://0/80/2M/E7E7E7E701 --room -2 2 -2 2 2.5 --margin 0.5 --takeoff-xy 0 0
.venv/bin/python -m calib.fit flights/YYYYMMDD-HHMMSS_calib_C4_h1.0 --check-expert   # the directory calib.run printed
```
Exit code 3 or a WARNING means one of three things:
* the measured hover thrust is more than 3 % away from the expert's `thrust_base` 41000;
* it uses more than 50 % of the vz integrator range (±7500 u16);
* it lies outside cfsim's training range of hover thrust.

**Do not fly the student until that is resolved** (see "Calibration", day-1 order).

Then fly the student:
```bash
.venv/bin/python -m deploy.fly --uris radio://0/80/2M/E7E7E7E701 radio://0/80/2M/E7E7E7E702 \
    --takeoff-xy 0 -0.6 0 0.6 --room -2 2 -2 2 2.5 --margin 0.5 \
    --policy models/fly/student.npz --targets hover --height 0.4 --flight-time 6
.venv/bin/python -m deploy.fly --uris radio://0/80/2M/E7E7E7E701 radio://0/80/2M/E7E7E7E702 \
    --takeoff-xy 0 -0.6 0 0.6 --room -2 2 -2 2 2.5 --margin 0.5 \
    --policy models/fly/student.npz --targets step --height 0.5 --flight-time 12
```
`fly` reads the model's training metadata (`metadata_json`: firmware, cmd_hz, ...) and refuses a model without it,
or one trained for another `--rate` or firmware, unless you pass `--allow-metadata-mismatch` (logged in meta.json
`policy_metadata`). If preflight's `sample_age_student` warns (p50 > 20 ms, above the student's training range),
fly the expert instead. If the student produces a NaN/inf action, that drone switches to the expert for the rest of
the flight (logged). `--fallback none` lands it instead. `--takeoff policy` (the policy takes off from the floor,
as in half the training episodes) comes only after the HL-takeoff flights look good.

### 2.9 Then calibration
See "Calibration" below (impl-calib's section): `calib/` flights C1–C5 run on the same `FlightRunner`.

### 2.10 After each flight
`flights/<stamp>_<name>/meta.json` holds the events with their reasons, the preflight results, and the timing and
age percentiles. `flight.npz` holds every control step plus the raw 100 Hz telemetry stream (key list in
`deploy/runner.py`). `python -m deploy.fly --sim` with the same arguments flies the twin, for comparison.

## 3. What the runner does

* **Before anything is sent** (`FlightRunner.static_checks`, also run by `--dry-run`):
  * **Policy metadata** (audit M4): the runner reads `policy.metadata` (MLP: the npz `metadata_json`; expert: built
    in), else the npz's `metadata_json` via `policy.path`, else the controller's own attributes. It needs
    `firmware` (a string) equal to the firmware the runner expects, and `cmd_hz` equal to `--rate`. Missing or
    mismatched metadata refuses the flight. `--allow-metadata-mismatch` flies anyway. Either way, the decision and
    the metadata go into `meta.json` → `policy_metadata`.
  * **Takeoff clearance:** each takeoff point must lie at least 0.3 m inside its own fence (B1). The message names
    the margin to use. Targets outside the fence refuse the flight; targets within 0.2 m of it log an info event.
* **Prepare:** connect every link, preflight every link, compare the sample age with the policy's training sample
  age (from its metadata, if present), reset the Kalman filter, freeze each link's ground clock-offset baseline,
  then wait up to 1 s for supervisor `can_fly` (supervisor.info bit 3). In 2026.08, HL takeoff/land return EBUSY
  while `!canFly` (crtp_commander_high_level.c, `isBlocked`). Every failure here raises `PreflightError` before the
  first motor command; the CLI prints `REFUSING TO FLY: ...` and exits 2.
* **Takeoff/handover** (default `--takeoff hl`):
  1. Send `send_setpoint(0,0,0,0)` (releases the RPYT thrust lock, crtp_commander_rpyt.c L125-136).
  2. Send `notify_setpoint_stop`.
  3. HL `takeoff(h, d, yaw=None)` (keep yaw; cflib's default `yaw=0.0` would turn the drone to yaw 0).
  4. **Takeoff check** (m2): if a status sample received more than 0.12 s after the takeoff was sent still has
     supervisor.info bit 8 (HL trajectory active) clear, the takeoff packet was lost or rejected. It is re-sent
     once, with an info event (`plan_takeoff` only accepts it from IDLE, so a duplicate is harmless).
  5. Wait `d + settle_s`. Then the **handover check**: z > 0.5 h and |vz| < 0.2 m/s, or that drone lands
     ("takeoff" trigger) and its peer lands too.
  6. Send low-level setpoints: the first RPYT packet takes CRTP priority 2 over the HL commander (1) and stops its
     planner (commander.c L81-89). Every policy is `reset()` at this moment (needed by the obs-v2 student's history).

  To land: **`hl_land` FIRST, then `notify_setpoint_stop`**. After the relax, the planner already holds the landing
  trajectory (planned from the current estimate). Doing it the other way round leaves at least one HL tick with an
  IDLE planner, which outputs a null setpoint = motors off (crtp_commander_high_level.c L359-369). After the land
  command, the runner never sends another RPYT packet for that drone (a test checks this).

  `--takeoff policy` sends the unlock packet and then hands the drone straight to the policy, as in training.
* **Sending** (audit M1): each link has one sender thread with a mailbox (`deploy/link.MailboxSender`). Setpoints
  coalesce: only the newest waits. Every other command (unlock, notify, HL, stop) is queued in order and never
  dropped. The control loop never calls cflib's blocking `send_packet` itself, so a link whose radio has stopped
  ACKing cannot freeze the loop or the other drone. A send blocked for more than 20 ms logs a `link_slow` event
  (non-fatal). The blocked time per tick is logged as `send_busy`.
* **Emergency stop** (kill switch): the switch calls the runner from its own thread. The runner starts one thread
  per link that sends the e-stop **directly** (bypassing the mailbox, whose queue is cleared). It waits at most
  20 ms per link and never waits behind a dead link. After an e-stop, a link drops every other command. Measured
  with cflib's real `RadioDriver` and a dying fake dongle: the healthy drone's e-stop went out 1.5–3.5 ms after
  the kill (`test_deploy_linkdrop.py`).
* **Link loss:** cflib's `connection_lost` (after 100 failed radio transactions) marks the link `lost`. On the next
  tick the runner puts that drone in phase `lost` (nothing more can reach it) and lands the peer.
* **Loop:** drift-free schedule `t0 + k·dt`. A late wake-up skips whole periods instead of bursting (a test
  checks this).

  Each tick:
  1. Kill-switch poll (the kill callback has normally already e-stopped).
  2. Link state (lost, sender errors, blocked sends).
  3. Newest merged telemetry of every drone, with receive age, sample age on the ground baseline, and transit
     growth.
  4. Phase transitions and takeoff checks.
  5. Safety checks.
  6. One batched `policy.act(log (N,13), target (N,3))`. The fallback expert runs every tick too, so it is warm.
  7. `cfsim.deploy.to_send_setpoint`, then into the mailbox.

  Everything is logged.
* **Kalman reset** before every flight: `kalman.resetEstimation` 1 → 0.1 s → 0, then cflib's convergence test:
  max−min < 0.001 over the last 10 samples of `kalman.varPX/PY/PZ` at 500 ms, so at least 5 s; timeout 15 s.
  These are body-*velocity* variances. The x/y *position* variance grows without bound with a Flow deck, so it
  cannot be the criterion.
* **Policy API:** `reset(mask)` and `act(log, target)`, plus `metadata` (dict). An optional `policy.finished`
  ((N,) bool) lands a drone early.

### Safety (always on; `SafetyConfig.validate` rejects loosened limits; the CLI exposes only room geometry)
| trigger | action | test |
|---|---|---|
| keyboard SPACE/ESC/q/ENTER, Ctrl-C | emergency stop **all** (port 9, motors off, locked), sent from the kill switch's thread, one thread per link | `test_kill_switch_estops_both`, `test_ctrl_c_estops`, `test_kill_reaches_healthy_drone_during_the_freeze` |
| estimate outside the geofence | land (HL); the other drone lands too | `test_geofence_lands_and_peer_lands` |
| tilt > 35° for 0.1 s | land (HL; the supervisor still accepts HL commands in Flying / WarningLevelOut) | `test_tilt_warn_stage_lands`, `test_tilt_warn_monitor_debounce` |
| tilt > 45° | stop motors (generic STOP setpoint, repeated every tick) | `test_tilt_stops_motors` |
| telemetry receive age > 100 ms | land at once via HL (the drone flies on its own estimate). `stale_hold_s` (default 0, max 0.1 s) adds an open-loop level hold first | `test_stale_telemetry_lands_at_once`, `test_stale_hold_is_capped` |
| sample age > 40 ms, or downlink transit > its ground baseline + 30 ms, for 0.2 s | land ("backlog": packets still arrive, but they carry old samples) | `test_backlog_is_detected_and_lands`, `test_no_backlog_false_alarm_in_nominal_flights` |
| link declared lost (cflib `connection_lost`) | drone → phase `lost`; peer lands on the same tick | `test_connection_lost_lands_peer_immediately`, `test_link_dead_in_sim_lands_peer_and_marks_lost`, `test_dead_link_does_not_freeze_the_healthy_drone` |
| send blocked > 20 ms | `link_slow` event (logged, non-fatal) | `test_dead_link_does_not_freeze_the_healthy_drone` |
| 1 s moving mean of vbat < 3.2 V (not in the first 2 s after takeoff) | land | `test_low_battery_lands`, `test_battery_moving_mean_is_not_reset_by_noise` |
| HL takeoff not reached at handover (z < 0.5 h or \|vz\| > 0.2 m/s) | land; the peer lands | `test_takeoff_not_reached_at_handover_lands` |
| NaN/inf action | fallback expert for the rest of the flight; with no fallback (or if the fallback is non-finite too), land | `test_nonfinite_action_*` |
| time since takeoff > max_flight_s (120 s) | land | `test_max_flight_time_lands` |
| drones < 0.4 m apart (room frame from takeoff_xy + estimates) | land both | `test_separation_lands_both` |
| exception in a link call | logged, flight continues (the telemetry checks cover a dead link) | `test_link_error_is_logged_and_flight_continues` |
| exception in the runner | airborne drones get HL land, then the exception is re-raised | — |

Notes on these triggers:
* The firmware itself never lands on low battery. pm_stm32f4.c only sets `pm.state` lowPower after 5 s below
  3.2 V (LED/sound). cfsim's randomised batteries sag below 3.2 V for a few hundred ms during takeoff, hence the
  1 s moving mean and the 2 s grace. The mean (not "every sample below") means that noise around the threshold
  can no longer reset the debounce (m8).
* Stale data lands at once (m9). The HL land is planned on the drone from its own Kalman estimate, so it does not
  need our telemetry. The old 0.3 s open-loop hold ran with no feedback at all. In 2026.08, `plan_land` is only
  rejected while the planner is already LANDING, and HL commands are only blocked when `!canFly`, which stays false
  in Flying and WarningLevelOut.
* The firmware's own watchdog still applies on top: 0.5 s without setpoints → level-out (attitude levelled, last
  thrust), 2 s → locked (supervisor.c L58-59). Tumble detection (`supervisor.tmblChckEn`, acc.z < 0.5 g for 1 s)
  is checked by preflight.

## 4. Telemetry layout and quantisation

A log block carries at most **26 data bytes** (log.c L87: 30-byte CRTP payload minus 1 block id and 3 timestamp
bytes). The 13 policy values as floats are 52 B, which needs 3 blocks/packets per sample. `deploy` uses ONE
26-byte block per sample (layout `"compact"`):

| variables | type | bytes | resolution |
|---|---|---|---|
| `stateEstimateZ.x,y,z,vx,vy,vz` | int16 (firmware `compressState`, stabilizer.c L133-158) | 12 | 1 mm, 1 mm/s, truncated toward zero |
| `stateEstimate.roll,pitch,yaw` | FP16 of the float (log.c → `single2half`, num.c L48-62) | 6 | 11 significant bits: ≤ 0.125° at \|yaw\| > 128°, ≤ 0.008° below 16° |
| `gyro.x,y,z` | FP16 | 6 | ≤ 0.25 deg/s below 512 deg/s |
| `pm.vbatMV` | uint16 (`(uint16_t)(v*1000)`, pm_stm32f4.c L151) | 2 | 1 mV, truncated |

There are no compressed roll/pitch/yaw in the firmware (only a packed quaternion), hence the FP16 fetch of the
float Euler angles. `"float2"` (2 blocks, float state) is available and tested, including the merge of the two
blocks by firmware timestamp. It doubles the downlink, though. sim_link packs every sample with the same encoder,
and decodes it with cflib's own `LogConfig.unpack_log_data`, so the policy sees this quantisation in the sim too.
The quantisation is far below the estimator noise (cm, deg). It is *not* modelled in CFEnv training. That is
harmless at this size, but it is a difference.

## 5. Packet budget (2 drones, one Crazyradio PA) — verdict

How cflib uses the radio (radiodriver.py 0.1.34, L560-666):
* Each link has a thread that **continuously** sends either its queued packet or a null packet.
* Each ACK can carry ONE downlink packet.
* Both links share one radio thread, which sets the address before every packet. That is one extra USB control
  transfer when the address changes.
* The idle back-off (wait 10 ms after 10 empty ACKs) effectively never triggers, because the ACK of a null packet
  still carries a byte (cflib's own TODO at L622). So the dongle is always busy.

The real question is therefore **how many transactions each drone gets per second**, against what it needs:
max(setpoints, log packets) per drone (a log packet rides on the ACK of whatever was sent).

Capacity numbers I could find (none measured by us):
* Bitcraze forum: ~1000 packets/s for a PA with cflib.
* Bitcraze blog 2025-12 (Crazyradio 2.0 firmware 5.1): ~1200/s to one drone, "~600 with 2 and more", caused by
  per-packet USB setup. cflib 0.1.34 does not implement the 2.0's new inline mode, and the PA cannot use it.

Assuming 400–600 transactions/s in total with 2 addresses:

| setup | needed tx/s (min) | capacity tx/s | utilisation | time between a drone's transactions | spare per sample |
|---|---|---|---|---|---|
| 2 drones, 100 Hz, compact (1 block) | 200 | 600 / 500 / 400 | 0.33 / 0.40 / 0.50 | 3.3 / 4.0 / 5.0 ms | 2.0 / 1.5 / 1.0 |
| 2 drones, 100 Hz, float2 (2 blocks) | 400 | 600 / 500 / 400 | 0.67 / 0.80 / 1.00 | — | 0.5 / 0.2 / 0 |
| 2 drones, 100 Hz, 13 floats (3 blocks) | 600 | 600 / 500 / 400 | **1.0 / 1.2 / 1.5** | — | none |
| 2 drones, 50 Hz cmd + 50 Hz log, compact | 100 | 600–400 | 0.17–0.25 | — | 3–5 |

(`python -m deploy.budget`; `logblocks.packet_budget`.)

**Verdict: 100 Hz for each of 2 drones on one PA is realistic on paper, but ONLY with the single 26-byte block.**
The minimum load is 200 transactions/s, against an estimated 400–600/s for two addresses, so utilisation is 0.33–0.5
and each drone still gets 1–2 spare polls per sample. Naive float logging (3 blocks) would saturate the radio.

The added latency is the wait for that drone's next transaction: about U[0, 3.3–5 ms] each way. On the poll
term alone, that is ~1–3 ms longer than cfsim's radio model (`k·slot·U`, slot 1 ms, k = 2: U[0, 2 ms] downlink,
U[0, 1 ms] uplink). **The total, however, is shorter than in training** (audit-deploy m1, corrected 2026-12-04).
Sample age = act time − firmware time of the sample:

| source | p50 | p95 |
|---|---|---|
| training (FlyToTask, randomised, drones_on_dongle = 2; also in the student's `metadata_json`) | 13 ms | 20 ms |
| expected hardware, 600 / 400 tx/s (log-timer phase U[0,10] + next poll + 1 ms) | 7.7–8.5 ms | 12.5–13.8 ms |

CFEnv randomises the downlink base delay U[1, 10] ms and a packet is only seen at the next 10 ms step, which
outweighs the longer poll. Fresher data is the benign direction. The student is 3–5× more delay-sensitive than
the expert when data is *older* than in training (success on the estimate 0.83 → 0.61 at +20 ms). Two guards:
preflight warns (`sample_age_student`) when the measured p50 is > 20 ms (fly the expert or retrain), and the
runner's backlog trigger lands when the sample age exceeds 40 ms for 0.2 s.

This is not proven. The capacity of *this* PA with *these* two addresses is the biggest unmeasured number in
the chain. On day 1 the preflight `log_rate` and `link_latency` checks, and the logged `age`/`sample_age` of
every flight, measure it.

**Fallback proposal, 50 Hz** (not trained; tell the orchestrator before acting): use it if, with both drones
connected, preflight shows log_rate < 90 Hz, or flight logs show telemetry age p95 > 15 ms or repeated stale
triggers. The change is `CFEnv(cmd_hz=50)` for training, `--rate 50`, and a 20 ms log period
(`CflibLink(log_period_ms=20)`). That halves both directions, to 100 transactions/s in total.

Caveat: CFEnv's log timer is fixed at 100 Hz (core.LOG_EVERY). A 50 Hz-trained policy would see 100 Hz telemetry in
the sim, and 50 Hz on the drone if the log period is also raised. Keeping the log at 100 Hz with 50 Hz commands
saves only the uplink, and the minimum transaction count stays 200/s, because logs dominate.

## 6. Loop timing on macOS — measured

`python -m deploy.budget --seconds 20` runs the runner's clock primitives with the real policy for 2 drones and
cflib's real `Commander` packing. It was measured on this Mac (M5 Max, macOS 27, Python 3.12) while other agents
were training on the machine:

| | lateness p50 / p99 / max | period p99 | policy act p50 / p99 (2 drones) | 2× send_setpoint p99 |
|---|---|---|---|---|
| quiet, student MLP (`--load none`) | 0.000 / 0.000 / 0.05 ms | 10.002 ms | 0.03 / 0.26 ms | 0.15 ms |
| + emulated cflib radio threads (`--load cflib`: 2 polling link threads + shared radio thread, 830 tx/s) | 0.000 / 0.000 / 3.3 ms | — | 0.03 / 0.08 ms | — |
| + same, `sys.setswitchinterval(0.0005)` | 0.000 / 0.000 / 1.6 ms | — | 0.03 / 0.07 ms | — |
| + 2 pure-Python CPU-hog threads (`--load hog`), default 5 ms GIL switch interval | **10.9 / 36 / 51 ms**, 531 of 1000 periods missed | — | 0.03 / 15 ms | — |
| + 2 hog threads, `sys.setswitchinterval(0.0005)` | 0.000 / 1.7 / 3.7 ms, 0 missed | — | 0.04 / 1.6 ms | — |

* **Finding (GIL):** cflib runs its radio and packet-handling threads *in the same Python process*. Any thread that
  does CPU work in Python holds the GIL for up to the 5 ms switch interval, and that wrecks a 100 Hz loop (row 4).
  `FlightRunner` therefore sets `sys.setswitchinterval(0.0005)` for the duration of a flight and restores it
  afterwards (`switch_interval=` argument). Do not plot or run other Python work in the flying process.

* **Finding:** macOS `time.sleep(d)` overshoots by ~**0.5·d** (8 ms → 12 ms, 2 ms → 3 ms: timer slack /
  coalescing). The usual "sleep(dt − 1.5 ms), then spin" was therefore **1.7 ms late at p50** (measured in the first
  real-time sim run). `precise_sleep_until` now sleeps *half* the remaining time repeatedly and spins the last
  0.5 ms: p50 0, max ≤ 0.05 ms in quiet conditions, with occasional outliers to ~1.5 ms. That costs ~2 % of one core.
* Real-time sim flights (`fly --sim`, 2 drones, 12 s policy phase + takeoff/land):

  | policy | lateness p99 | lateness max | overruns |
  |---|---|---|---|
  | expert | 0.00 ms | 0.44 ms | 0 |
  | student | 0.00 ms | 2.49 ms | 0 |

  In both, telemetry age at act is p50 3.0 ms / p95 10.3 ms. That is cfsim's randomised downlink model, not
  macOS.
* Comparison with cfsim's radio model (~4.7 ms round trip single, ~5.8 ms shared; docs/sim.md §3.8): the laptop
  adds < 0.3 ms (policy + packing) and < 0.1 ms of scheduling jitter. So the loop does not eat into the radio
  budget. The radio itself is the open question (§5).
* What hardware will add that this measurement cannot see:
  * cflib's `send_packet` **blocks** while the link's 1-slot out-queue is full (radiodriver.py L282: `put(pk,
    True, 2)`). That happens when the radio thread falls behind, or when a drone stops ACKing. In the second case,
    the block ends when cflib declares the link lost after 100 failed transactions (~0.3–0.55 s measured; `close()`
    drains the queue). `RadioDriver.send_packet` never raises: it returns False and calls the link-error callback,
    which fires `connection_lost` (corrected 2026-12-04, audit m11). The runner therefore never calls
    `send_packet` from the control loop (§3 "Sending"). The longest blocked send is logged as `send_busy` per drone
    and tick, and anything over 20 ms becomes a `link_slow` event.
  * cflib's incoming-packet thread competes with the loop for the GIL.

## 7. sim_link fidelity (what the simulated link does and does not test)

**Tested for real:**
* cflib's `Commander` / `HighLevelCommander` / `Supervisor` packing: the bytes are captured from a fake Crazyflie
  and decoded. This covers float32 rounding, pitch negation, int thrust and the 0..65535 ValueError.
* cflib's `LogConfig.unpack_log_data`, with firmware-exact encoding (int16 truncation, `single2half` round-half-up
  and no subnormals, uint16 mV).
* 24-bit timestamps with a per-drone boot offset.
* The whole runner/safety/logging path, in fast and real-time pacing.

**Emulated** (from the firmware sources, not the firmware): the commander priorities, the RPYT thrust lock, notify
relax, the HL planner (IDLE null setpoint, takeoff only from IDLE, 7th-order trajectory from the estimate),
emergency-stop lock and STOP setpoint. The HL commander's on-board position controller is
`runtime.expert.PositionExpert` on the on-board estimate. APPROXIMATION: its output reaches the cfsim firmware
through cfsim's uplink model (~2 ms, 1 % loss), whereas on the drone it is internal.

Also emulated (2026-12-04): supervisor `can_fly` and the HL commander's EBUSY while `!canFly` (a fault keeps
can_fly clear for a while), supervisor.info bits 3 / 6 / 8, per-drone parameters (flight mode, PID gains, tumble
check) for preflight, and these faults:
* `link_dead_after`: uplink and telemetry stop, then `connection_lost` after `lost_delay_s` (0.4 s, as measured
  with cflib);
* `backlog_after`: packets keep arriving with a fresh receive time but carry ever older samples;
* `drop_takeoffs`: the first k HL takeoff packets are lost.

**Tested against real cflib, not the sim:** the blocking send queue and the link-loss timing.
`tests/test_deploy_linkdrop.py` runs two real `Crazyflie` objects on cflib's real `RadioDriver` and
`_RadioDriverThread`, with fake dongles (one stops ACKing mid-flight), under the real `FlightRunner` and
`CflibLink`.

**Not modelled:**
* Kalman reset/convergence: the sim just waits 1 s.
* Crash recovery and reconnect.

Two more caveats:
* CFEnv keeps only the newest downlink packet per 10 ms step. The sim's telemetry stream therefore has 20–30 ms
  gaps where real hardware delivers every packet. Preflight in the sim counts those superseded samples, so it
  cannot see sim radio loss (≤ 5 %).
* Drones run in separate CFEnv worlds by default (`same_world=False`). CFEnv ends a whole world when one drone
  crashes, which would freeze the healthy drone after a tilt stop. `same_world=True` gives shared drafts and
  downwash for nominal flights.

## 8. Hardware-only (cannot be verified here)

1. The actual PA transaction rate with 2 addresses, and the resulting telemetry age (§5). Measure on day 1.
2. `read_firmware_tag` (CRTP platform VERSION_GET_FIRMWARE) has never run against a real drone. If it times out,
   preflight fails (loudly). Check the tag with cfclient, then fix the reader.
3. The HL → low-level handover transient: the expert's integrators start at zero (thrust base 41000), and the MLP
   never saw an HL-hover start. Watch the first 0.5 s after handover at low height.
4. The land-then-notify order (no motor cut) is inferred from the firmware code, not flown. Observe the first
   landings.
5. Battery sag under load versus the 3.2 V / 1 s / 2 s grace thresholds. Tune them from the first logs; the limits
   allow 3.0–3.7 V and ≤ 5 s.
6. The geofence frame assumes each drone was placed facing room +x, and that the Flow-deck estimate drifts only
   ~0.1 m per axis over a 30 s hover (cfsim's estimator model). Real drift is what calibration C1 measures.
7. The keyboard kill switch puts the terminal in cbreak mode. Run `fly` in a real terminal (Terminal/iTerm), not
   inside a tool that swallows stdin. Ctrl-C works everywhere.
8. Whether `deck.bcFlow2` / `stabilizer.estimator` read back as documented (they do in the 2026.08 source).
9. Real link-loss behaviour. In cflib 0.1.34, `send_packet` blocks until the link is declared lost after 100
   failed transactions (~0.3–0.55 s with the fake dongle's 3 ms per failed transaction); it never raises.
   `connection_lost` then fires. On the real PA, check the time from switching a drone off to `link_lost` in the
   log, and that the other drone keeps a ~10 ms setpoint interval meanwhile (`send_busy` stays small for it).
10. How much a dead link's failed transactions (ARC retries) slow the shared radio for the healthy drone. With the
    fake dongle, the healthy drone kept an 11–23 ms worst setpoint gap. Real ARC timing differs.
11. The e-stop path on a real dead link: the e-stop thread for that link blocks in cflib's `send_packet` (the
    runner waits at most 20 ms for it and never retries it while it is still running). The healthy link's e-stop
    must still go out within a few ms: kill once, deliberately, with one drone switched off and the other on the
    floor (motors locked anyway).
12. Status-bit timing for the takeoff re-send: the runner assumes supervisor.info bit 8 (HL trajectory active) is
    visible in a status sample received > 0.12 s after the takeoff packet (status block at 10 Hz). If real
    status lags more, it would re-send a takeoff that already took effect, which is harmless (`plan_takeoff`
    accepts it only from IDLE). Check that the log has no "re-sent" info events on normal flights.
13. The handover thresholds (z > 0.5 h, |vz| < 0.2 m/s after `takeoff_duration + settle_s`) were tuned on the
    sim. A real HL takeoff with Flow-deck z might settle more slowly; a false "takeoff" land is safe but annoying.
14. The backlog thresholds (sample age > 40 ms or transit growth > 30 ms for 0.2 s) and the preflight sample-age
    limits (error p95 > 40 ms, student warning p50 > 20 ms) come from the hardware model in §5, not from a
    measurement.
15. The persistent-parameter reads (`flightmode.*`, `motorPowerSet.enable`, `pid_attitude.*`, `pid_rate.*`,
    `supervisor.tmblChckEn`): names and defaults come from the 2026.08 source. That they read back as such over
    cflib is unverified.

## Calibration (`calib/`, impl-calib; fix round 1 by fix-calib, 2026-12-04)

Short flights that check the cfsim parameters that are still assumptions. A cfsim replay of the exact same commands
shows what to change. Everything here has been run end to end in the sim only (`tests/test_calib*.py`), never on
hardware. `calib.fit` **only suggests**: it prints `param_overrides` and randomisation ranges next to the current
cfsim values and changes nothing.

```bash
# fly (hardware: one drone at a time, same room/takeoff arguments as deploy.fly; add --sim --fast for the twin)
.venv/bin/python -m calib.run C4 --uris radio://0/80/2M/E7E7E7E701 --room -2.5 2.5 -2.5 2.5 2.7 --takeoff-xy 0 0
.venv/bin/python -m calib.fit flights/<that C4 dir> --check-expert   # day-1 gate (m6), exit 3 = WARNING
.venv/bin/python -m calib.run C4 --uris ... --room ... --takeoff-xy 0 0      # 2nd C4 flight, fresh pack
.venv/bin/python -m calib.run C1 --uris ... --room -2.5 2.5 -2.5 2.5 2.7 --takeoff-xy 0 0 \
    --heights 0.5 1.0 2.0 --durations 10 30 --repeat 4    # 24 flights; MARK beeps; prompts for the readings
# analyse
.venv/bin/python -m calib.fit flights/*_calib_* [--weight-g 31.2] [--json fit.json] [--boot 100]
.venv/bin/python -m calib.replay flights/<stamp>_calib_C3_h1.0 [--export-npz]   # overlays + metrics
# synthetic multi-seed recovery tables (the numbers below)
.venv/bin/python -m calib.sweep tau --design v2 --noise 0.02 0.05 0.10
.venv/bin/python -m calib.sweep drift --design v2 --truths no_bias nominal bias
```

**Before the first calibration flight**, mark the takeoff spot with a tape cross and put the drone on it facing room
+x. All measurements are in that takeoff frame: x forward, y left, entered in cm. Weigh the drone once (battery and
Flow deck on); only the scale can separate mass from thrust scale. Fly from a **fully charged** battery for C4/C5.
Every flight is HL takeoff to the flight's height, then the policy phase, then HL land. During the policy phase
`calib.flights.CalibPolicy` runs `runtime.expert.PositionExpert` holding position and overrides a single channel at
scheduled times. Injections start only when the drone has settled (position error < 0.25 m, |v| < 0.5 m/s, tilt
< 10°). One is aborted, and the rest skipped, past 30° tilt or 0.6 m position error. The runner's safety layer
(geofence, tilt, stale telemetry, battery, kill switch) stays on as in `deploy.fly`.

**C1 camera.** C1 now reads the TRUE position of the drone *while it hovers* (audit-ml M3), not the landing spot:
the PMW3901 is blind below ~8 cm and touchdown skids, so a landing tape measures more than Flow-deck drift. Film
the hover from straight above (phone / action camera on the ceiling or a boom, ≥ 0.7 m above the highest hover,
its nadir marked on the floor at the takeoff cross, a tape grid on the floor). The laptop beeps at each MARK
(4 s, 12 s and 0.5 s before the end of the hold); read the drone centre in the frame at the beep (audio track),
scale its floor-grid offset by (H_cam − h)/H_cam for parallax, and enter it in cm. You can leave the prompts blank
and fill `mark{k}_x_m` / `mark{k}_y_m` in the flight's meta.json later. Without a camera, a helper can set a floor
mark under the hovering drone for the LAST MARK only (laser plumb); that gives one reading per flight, which
cannot separate noise from bias (see below).

| flight | what | measures | duration (air) | battery | envelope |
|---|---|---|---|---|---|
| C1 hover drift | **10 s and 30 s** holds at 0.5 / 1.0 / 2.0 m, **4 of each per height (24 flights)**; true position read at the MARKs (4 s, 12 s, end) from the camera | Flow-deck drift σ (√T part) **and slow bias σ_b** (T part), their height dependence | ~16–22 s (10 s) / ~36–42 s (30 s) each; ~12 min in total | **~3 packs** | no injections; at 2 m cfsim predicts ~0.5 m drift after 30 s, so keep ≥ 1 m fence margin around the spot; room height ≥ 2.7 m |
| C2 out-and-back | 2 m along +x and back, then +y and back, at 0.5 m; 8 s far holds | flow velocity scale (`est_vel_scale`); extra drift samples | ~45 s | 4 per pack | needs 2 m + margin in +x and +y from the spot; camera/plumb reading of the TRUE position during the last 3 s of the home hold before each leg and of the far hold (prompted; blank = skip) |
| C3 roll/pitch steps | at 1 m: roll then pitch +5, −5, +10, −10° for 0.3 s every 3 s, ×2 (16 steps) | step response (rise, t50, peak, gain), effective inertia | ~60 s | rest of the 2nd C4 pack if it rests ≥ 3.8 V, else a 3rd pack | ±10° for 0.3 s moves the drone ~0.3 m sideways; the expert brakes. 1 m clear around |
| C4 thrust steps (**v2**) | at 1 m: thrust = baseline **±6000 for 0.4 s** every 2.5 s, 12 pairs, then 6 s quiet hover; **2 flights, each on a full pack**; logs `acc.z`, `stabilizer.thrust` | motor τ_up/τ_down with a 95 % CI, **acc.z noise floor** (quiet hover), hover thrust, battery R, **expert check (m6)** | ~78 s each | 1 full pack each | true z within ±0.3 m of the hold height (worst of 80 synthetic flights 0.29 m; median 0.19 m) |
| C5 battery | hover at 1 m until pm.vbat (2 s mean) < 3.4 V or 240 s; then lands (policy `finished` → runner) | vbat curve, effective capacity, hover thrust vs vbat | ≤ 4 min | 1 full pack | hover only |

Cost vs before (2026-12-04): C4 was one ±3000 × 0.3 s flight (~75 s, shared a pack with C3); now two ±6000 × 0.4 s
flights on two full packs (+1 flight, +1 pack, ~+5 min with the swap). C1 was 24 × 30 s with landing tapes (~16–17
min air, ~4–5 packs, plus taping); now 12 × 10 s + 12 × 30 s with camera MARKs (~12 min air, ~3 packs) plus ~30–45
min of reading ~64 MARK frames afterwards. Whole calibration (C1–C5): ~9–10 packs, ~2.5 h with swaps and reading.

### Day-1 order (fix round 1, audit-ml m6)
The expert's `thrust_base` 41000 and its vz integral limit (vel_i_limit z 0.5 → ki 15 × 0.5 × 1000 = ±7500 u16 the
integrator can add) were sized on cfsim's own hover map, which is circular. Check them on the real drone **before
the first student flight**:
1. §2.4–2.7: preflight, dry run, first expert flight (low).
2. **C4 flight 1** on one drone, full pack, then `calib.fit <C4 dir> --check-expert` (runbook §2.8). It prints the
   measured hover thrust, its difference from 41000, the share of the ±7500 integrator range the offset uses and
   cfsim's training range of hover thrust (p1–p99 of randomised drones, 36 500–46 800 u16 on 2026.08). A
   **WARNING (exit 3)** is printed when the hover differs from 41000 by > 3 %, uses > 50 % of the integrator range,
   or lies outside the training range.
3. On a WARNING: re-check battery (full?), props, Flow deck and weight, and fly C4 again. If it persists, fly the
   expert with `PositionExpert(thrust_base=<measured, rounded to 100>)` (the warning prints the value) and treat
   student results as off-distribution if the hover is outside the training range. Do not fly the student before.
4. §2.8 student flights; then the rest of the calibration: C4 flight 2, C3, C1, C2, C5.

**Per-drone expert thrust (`deploy/drones.json`, `deploy/drones.py`).** Record the C4 result there, keyed by the
radio address; every hardware run (`deploy.fly`, mission control, `calib.run`) then applies it automatically to the
expert that flies, the calibration expert and the expert fallback, and logs it as `drone_config` in meta.json.
MLP shadow experts are never changed (the MLPs observe the shadow's integrators and were trained with 41000).
Drone 1 (`E7E7E7E701`): 38800, from C4 on 2026-12-04 (hover 38 797 ± 168 at 1 m, 30.5–31 g). In the sim, MLP #1,
MLP #2 and the expert fly a drone with drone 1's C4 values (mass 31 g, thrust_scale 1.07, R_int 0.133 Ω) as well
as random drones (12 flights each, `step` targets: settled error 1.6 vs 1.7 cm, all ok): no retraining needed.
`calib.fit` also prints the same check at the top of every full report.

### What each fit uses, and what it can and cannot identify

| quantity | from | identifies | cannot separate | synthetic recovery |
|---|---|---|---|---|
| hover thrust | quiet hover > 0.6 m, mean thrust command (any flight) | the u16 that hovers | mass vs thrust_scale (**weigh the drone**) | ±2 % (pre-reg.). 2026-12-04 (impl-calib, 20 seeds): max error 0.7 %, 100 % pass. **Fix round 1 (40 fresh drone-flights per row): 95 % pass, max 5 %**; the two misses are the same heavy, slow-motor drone (+6 % mass, thrust_scale 0.92) going into a lateral oscillation with 20° tilt late in C4, at vbat < 3.3 V (thrust headroom); see Caveats |
| acc.z noise | C4 quiet hover (first second after settling, gaps between steps, 6 s tail): sd after removing a 0.25 s moving average, lag-1 correlation | the noise floor the τ fit sees through | — | measured 0.020 / 0.049–0.050 / 0.098–0.100 g for true 0.02 / 0.05 / 0.10 g (white and 30 Hz-LPF-coloured) |
| motor τ_up / τ_down | C4 `acc.z` (30 Hz firmware LPF modelled) vs the commanded thrust through the sqrt-lag, battery compensation with the firmware's 100 ms Vbat filter, vertical drag (fitted), latency (fitted); flights weighted by their measured noise | both time constants, **95 % CI** = the wider of (Gauss-Newton with the measured noise, AR(1)-inflated) and (bootstrap over steps), each with a 5 % systematic floor in quadrature; **"NOT IDENTIFIED AT THIS NOISE"** when the CI is wider than ±15 %, with the number of steps needed | — (latency fitted jointly) | ±15 % (pre-reg.), table below |
| roll/pitch response | C3 stateEstimate roll/pitch, LS-pooled over steps: rise (10→90 % of the peak during the step), t50, peak, gain at the end | the closed-loop response the policy sees | — (model-free) | ±15 % (pre-reg.) vs the true attitude: max error 6 % (rise), 14 % (t50), 100 % pass |
| effective inertia | C3 curves vs cfsim replays on an inertia grid, motor τ from C4, latency fitted | I_xx, I_yy **lumped** with arm, thrust_scale, firmware gains | inertia vs arm / thrust slope / gain changes | ±25 % (not pre-registered): 90–98 % pass, max error 32 % |
| battery R | pm.vbat jumps at thrust steps, takeoff and landing (windows with a known thrust only) | R_int × bat_kp | R vs motor efficiency (bat_kp) | ±20 % (not pre-registered, bat_kp nominal): max error 10 % |
| battery capacity | C5 vbat curve with the cfsim OCV table | capacity / bat_kp | SoC0 vs OCV offset, capacity vs efficiency | roughly ±15 % from a full 4 min C5; not tested in CI |
| drift σ and bias σ_b | C1 MARK readings (true − estimate at 4 s, 12 s, end; relative to the estimate at takeoff), joint Gaussian likelihood with the cfsim covariance σ²·2τ∫m² + σ_b²∫∫m m e^(−\|s−u\|/τ_b), m = max(1, h/0.5); grid MLE, 95 % profile-likelihood CIs; LR test for a bias; predicted per-axis drift RMS at 4 / 12 / 30 s (h = 1 m) with intervals over the 2-dof 95 % region | σ·√τ (τ 0.2 s) and σ_b at an assumed τ_b = 15 s (sensitivity to 5 s, 30 s, constant printed); same-sign bias across flights flagged | σ vs τ; σ_b vs τ_b | ±30 % (pre-reg.) on σ, table below. 2026-12-04 (impl-calib, OU-only generator, landing tape): 24 flights sd 12 %, max 27 %, 10/10 |
| flow scale | C2 (est_far − est_home)/(true_far − true_home) − 1 | est_vel_scale | drift during the leg | ±0.03 absolute with 4 flights |

**Motor τ, multi-seed (fix round 1).** `calib.sweep tau`, 20 seeds × 2 perturbed drones (τ ×1.4 slow / ×0.75 fast,
mass +6 / −5 %, inertia ×1.6 / ×0.7, R 0.30 / 0.15), cfsim with all extras and full nuisance randomisation; seeds
31000–31019 (the v2 design was chosen on these). Pass = within the pre-registered ±15 %; "identified" = CI ≤ ±15 %.

| C4 design | acc.z noise | τ_up pass | τ_down pass | τ_up sd / max | CI covers truth (up / down) | identified | pass among identified |
|---|---|---|---|---|---|---|---|
| old: 1 flight, ±3000 × 0.3 s | 0.02 g | 98 % | 98 % | 5.3 % / 16.1 % | 100 / 100 % | 35 % | 100 % |
| old | 0.05 g | 82 % | 82 % | 11.8 % / 32.1 % | 100 / 98 % | 0 % | — |
| old | 0.10 g | 57 % | 48 % | 24.2 % / 77.8 % | 100 / 98 % | 0 % | — |
| **v2: 2 flights, ±6000 × 0.4 s** | 0.02 g | **100 %** | **100 %** | 2.5 % / 9.0 % | 100 / 100 % | 100 % | 100 % |
| v2 | 0.05 g | **100 %** | **100 %** | 3.7 % / 13.8 % | 98 / 100 % | 85 % | 100 % |
| v2 | 0.10 g | 95 % | 98 % | 6.8 % / 21.0 % | 98 / 100 % | 20 % | 88 % |
| v2, noise coloured by the 30 Hz LPF | 0.05 g | 100 % | 100 % | 4.7 % / 13.0 % | 100 / 100 % | 82 % | 100 % |
| v2, coloured | 0.10 g | 92 % | 98 % | 8.3 % / 25.1 % | 95 / 100 % | 0 % | — |
| 4 flights (v2 steps) | 0.10 g | 98 % | 100 % | 6.7 % / 17.5 % | 95 / 100 % | 70 % | 96 % |

The test (`test_motor_tau_multiseed_pass_rate`, fresh seeds 33000–33019, criteria set before running them: pass
≥ 95 %, CI coverage ≥ 90 %, every "identified" estimate within ±15 %) passes at 0.02 and 0.05 g. The fit has a
+2…+5 % τ_up bias (largest for the fast drone), hence the 5 % systematic floor in the CI. **Rule for day 1:** if
the measured acc.z noise is ≤ 0.05 g, two v2 flights suffice; at ~0.10 g fly 4 C4 flights (the fit prints how
many steps it needs) — even then 1 in ~25 "identified" estimates was outside ±15 %.

**Drift, multi-seed (fix round 1).** `calib.sweep drift`, 20 seeds × 24 flights each, cfsim drift model after
audit-ml M4 (fix-sim-ml's slow bias, τ_b 15 s), fit τ_b = truth. "4 s RMS" = predicted per-axis drift after 4 s at
1 m vs the generator's exact value; old OU-only = the pre-fix model on the last reading per flight.

| C1 design (24 flights) | generator | σ within ±30 % | σ CI cover | bias detected (p < 0.05) | 4 s RMS ±30 % | 12 s RMS ±30 % | old OU-only 4 s ±30 % |
|---|---|---|---|---|---|---|---|
| **10 s + 30 s, MARKs 4 / 12 / end** | σ 0.03, no bias | 100 % | 90 % | 0 % | 100 % | 100 % | 100 % |
| ″ | σ 0.0193, σ_b 0.0035 (cfsim nominal) | 95 % | 95 % | 70 % | 100 % | 100 % | 60 % (+27 % mean) |
| ″ | σ 0.0193, σ_b 0.006 | 85 % | 100 % | 100 % | 100 % | 100 % | 15 % (+50 %) |
| 10 s + 30 s, end reading only | no bias / nominal / σ_b 0.006 | 80 / 35 / 15 % | 85 / 100 / 100 % | 10 / 10 / 20 % | 80 / 60 / 55 % | 100 / 95 / 85 % | 100 / 60 / 15 % |
| 8 × 30 s per height, end reading only | no bias / nominal / σ_b 0.006 | 45 / 5 / 0 % | 80 / 100 / 100 % | 0 / 0 / 0 % | 45 / 35 / 35 % | 70 / 90 / 75 % | 100 / 40 / 0 % |

On fresh seeds 35000–35019 (MARK design) the 4 s RMS is within ±30 % in 100 % for all three generators and its
interval covers the truth in 100 % (2-dof region, see Findings). So: **two durations with one reading each are not
enough** — the shapes √T and T are too similar between 14 s and 34 s of air time (Fisher information: 4 s RMS
±65 % (1 sd) at σ_b 0.006). Several readings per flight measure the increments and fix it. The OU-only model
(before this fix) overpredicts the 4 s drift by ~30–50 % when the truth has cfsim's bias.

**Post-hoc label.** The 24-flight C1 design of 2026-12-04 (8 × 30 s per height, landing tape) was adopted by
impl-calib *after* 12 flights missed the pre-registered ±30 % — a post-hoc change of the flight plan, not part of
`plan-deploy.md` (which specifies C1 as 30 s at three heights). The current design (12 × 10 s + 12 × 30 s with
MARK readings, fix round 1) is also post hoc: it was chosen with `calib.sweep` after the audit. The ±30 %
tolerance itself is unchanged.

### How to read the output
* `calib.fit` prints one line per quantity: the measured value ± its uncertainty, cfsim's current value, the
  current randomisation and a suggested one. The final line is a JSON `param_overrides`. Quantities flagged
  `NOT IDENTIFIED` or `AT GRID EDGE`, and drift σ/σ_b whose CI is wider than ±30 %, are left out of it.
* **Expert check** (top line, m6): see "Day-1 order".
* **Motor τ.** Read the `acc.z noise` line first: above ~0.05 g two v2 flights are not enough. `NOT IDENTIFIED AT
  THIS NOISE` prints the steps needed. `residual rms >> quiet-hover noise` means the first-order sqrt-thrust lag does
  not describe the motors; then do not use τ at all.
* **The 0.10 s vs 0.32 s roll question.** Compare the C3 `rise`/`t50`/`peak` with the cfsim nominal replay printed
  beneath them. cfsim (firmware PID, nominal) reaches ~0.92 of the command at 0.3 s with a rise of ~0.21 s to that
  peak (0.32 s is the rise to the final value of a long step). Crazyflow's identified model reaches 82 % in ~0.1 s.
  If the inertia fit hits the grid edge, the gap is not inertia. Compare `firmware_params` in meta.json (read from
  the drone) with cfsim's `DEFAULT_GAINS` before changing anything physical.
* **Drift.** The number the fly-to-target task needs is the predicted drift at 4–12 s (`predicted per-axis drift
  RMS at h=1 m`, with intervals). σ_b with `LR test p < 0.05` says the drift grows faster than √T (a slow bias);
  the τ_b sensitivity line shows how much the 4 s prediction depends on the assumed τ_b. A `same-sign velocity
  bias` line means the error has a mean (floor texture, takeoff heading) that cfsim's zero-mean model lacks. The
  per-height values and `preferred` height model show whether cfsim's `max(1, h/0.5)` multiplier holds. Landing-
  tape samples (old protocol) are used if nothing else is there, with a warning.
* **Hover thrust vs vbat** (`d(thrust)/d(vbat)` per flight): with firmware battery compensation it should be near 0.
  A strongly negative slope means the compensation is not doing what cfsim assumes — or the drone is running out of
  thrust headroom at low vbat (see Caveats).
* `calib.replay` overlays the logged attitude, thrust command, vbat and the first 3 s of z with an open-loop cfsim
  replay of the same commands. Position diverges after a few seconds by construction; attitude and vbat do not. The
  plots also show the step curves (log vs replay). `--export-npz` writes each step window as a refs command file,
  so `refs/*/run.py` and `python -m cfsim.adapter` can replay the identical window.

### Caveats
* The synthetic tests validate the *pipeline* (estimator noise and lag, radio latency/loss, battery sag, nuisance
  parameters) against cfsim's own model structure. Fix round 1 adds generators that differ from the old fit (a slow
  bias the OU-only fit did not have; coloured acc.z noise), but the joint drift fit still has cfsim's covariance
  structure, and τ_b is assumed. A real drone whose structure differs (motor dynamics not first-order in √thrust, a
  different Kalman lag, a drift that is neither OU nor slow-OU) shows up as large residuals, a significant same-sign
  bias or grid-edge fits, not as wrong numbers with small error bars. Check `rms_resid` and the curve RMSE.
* **Heavy drones at low vbat.** In 2 of 40 synthetic C4 runs the heavy, slow-motor test drone (hover ~47 500 u16,
  73 % of full scale) started a lateral oscillation (±20° tilt, ~1 m/s) once vbat fell below ~3.3 V, about 55 s into
  C4; hover thrust then reads 3–5 % high. Start every C4 on a full pack and discard a C4 whose vbat fell below
  3.4 V. This is a cfsim prediction about thrust headroom, not a fit problem; the real drone (~41 000 u16) has more.
* The fits assume telemetry times are `t − sample_age` (runner). On hardware that clock is offset by the unknown
  minimum radio transit (~1–2 ms). The τ fit absorbs it in its latency term.
* sim_link's `acc.z` is unfiltered (`acc_lpf_hz` = 0 in its logs), while the real firmware's is 30 Hz filtered.
  The fit reads which one applies from the log metadata.

## Mission control UI (`ui/`, impl-ui; plan-ui.md)

Drag a 3-D marker, preview, press **Go**: the same page drives the cfsim twin or the real Crazyflies through the
unchanged deploy stack (one `FlightRunner.run()` per flight, SimLink / CflibLink, every safety trigger, the
fallback, the flight record in `--out`). Nothing in the safety layer is re-implemented or bypassed.
The page loads nothing from the internet: three.js r170 is vendored in `ui/static/vendor/three-0.170.0/`
(`shasum -a 256 -c SHA256SUMS` there), so it works offline at the venue.

```
# simulator (real time), open http://127.0.0.1:8770/
.venv/bin/python -m ui.server --sim --n 1
.venv/bin/python -m ui.server --sim --n 2 --policy models/fly/student.npz
# hardware: same flags and the same refusals as deploy.fly (minus --targets / --flight-time / --dry-run / --fast)
.venv/bin/python -m ui.server --uris radio://0/80/2M/E7E7E7E701 --room -2 2 -2 2 2.5 --margin 0.5 \
    --takeoff-xy 0 0 --policy expert
```

Extra flags: `--log-flow` (hardware: record motion.squal / shutter / deltaX / deltaY and range.zrange in every flight.npz, as deploy.fly), `--port` (8770; the server binds 127.0.0.1 only), `--max-flight` (180 s policy phase per flight; the
SafetyConfig air-time limit is raised to takeoff + settle + max-flight + 10 s, within its validated 420 s cap),
`--height` (hover target after the handover, default `--takeoff-height`). Before serving, the server runs the
runner's own pre-connection checks (policy metadata vs `--rate`/firmware, takeoff clearance, hover target inside
the fence); any problem -> `REFUSING TO FLY`, exit 2. On hardware it then connects and stays connected.

Buttons:
* **Take off** - starts a flight for all drones: preflight + estimator reset (runner `_prepare`), HL takeoff to
  `--takeoff-height`, handover, the policy hovers at (0, 0, `--height`) in each takeoff frame. The window that
  pressed it becomes the **controller** (below).
* **Preview** - `POST /api/predict`: a 6 s offline cfsim rollout of the same policy from the drone's current
  estimate (on the ground: from the end of the HL takeoff), drawn as a ghost path with a verdict. It runs in a separate
  worker process (`python -m ui.live --worker`, nice +10): in a thread, numpy's RNG in cfsim's draft model makes
  the rollout hold the GIL for ~50 ms and the control loop missed 3 ticks per Preview. Requests carry an id and stale
  replies are dropped; a dead or hung worker (30 s) is killed and restarted (that Preview answers 503, the next one
  works). The verdict is about the drone's OWN ESTIMATE: `holds_10cm_est` (estimate within 10 cm of the target for the
  whole last 1 s), `time_to_10cm_est`, `final_err_est`; `final_err_true` is where the simulated real drone ended in
  that prediction (Flow-deck drift) - it is not a 10 cm accuracy promise for the real drone.
* **Calibrate** - `POST /api/calibrate` (on the ground, no flight): first the firmware's propeller test
  (`health.startPropTest`; the motors spin one by one at low power, `health.motorPass` bit i = motor i+1 passed;
  a failing motor / prop makes it NOT READY; sim: skipped), 1.5 s to settle, then the takeoff's own preflight
  (radio, firmware, Flow deck, battery, telemetry rate / latency), the Kalman reset where the drone stands (its
  takeoff mark: x / y back to 0, 0), then 1.5 s watching the estimate: reset to within 5 cm of (0, 0) (hardware),
  creeping < 3 cm (a frozen or misreading Flow sensor creeps), speed < 0.05 m/s, level within 5 deg. It also shows
  the drone's thrust calibration from `deploy/drones.json` (warning if there is none). The page shows the checklist
  ("Ready to fly" or the red items). Takeoff is refused while it runs. A passed Calibrate after a flight replaces
  the "back on the tape marks" tick box: the user put the drone on its mark for it. The takeoff still runs its own
  preflight and reset. Between flights the page and the server treat a grounded drone as on its mark: its x / y
  estimate then is stale (the Flow deck counts every hand move since the last reset), so Go / Preview from the
  ground are measured from the takeoff point; the card marks such an estimate "old".
  Normal use: drone on its mark facing +x -> **Calibrate** -> drag the marker -> **Go** -> it lands at the marker ->
  carry it back to the mark -> **Calibrate** -> **Go** ...
* **Go, one click (Point & Go)** - `POST /api/mission {drone, xyz}`: on the ground the button reads "Go (take off ->
  marker -> land)". The marker gets every Go check first, measured from the takeoff hover point, so a bad marker
  never starts the motors. Then: takeoff (as Take off), handover, the target is set (checked again from the real
  estimate), and the drone lands once its estimate has stayed within **10 cm** of the marker for **1 s**. If it has
  not arrived **20 s** after the target was set, it lands anyway and the event log says "did not arrive".
  In the air, Go is the same with auto-land. A manual Go (`/api/target`), drag, path, Stop or Land cancels the
  auto-land: the user is in charge again. Take off / Land / E-STOP / the terminal keys are unchanged.
  Hardware 2nd flight: put the drone back on its tape mark and tick the box first (below).
* **Go** - `POST /api/target`: the server rejects (HTTP 400, nothing changes, the problem text says why) a target
  outside the drone's fence or closer than **0.3 m** to it (x/y; z: below the fence top by 0.3 m), with z outside
  [0.3, 2.0] m (training range), more than 2.5 m from the current estimate, or - with 2 drones - closer than
  **0.7 m** (horizontal, room frame) to the other drone's active target or current estimate, or whose straight path
  passes within 0.5 m of the other drone's estimate or of its straight path to its target. `/api/config` gives the
  allowed box (`target_lo` / `target_hi`, takeoff frames) and `min_separation`. Accepted only in phase "policy";
  the runner picks it up at its next tick.
* **Land** - `LivePolicy.finished[i] = True`: the runner HL-lands that drone (during the HL takeoff it lands right
  after the handover).
* **E-STOP** (button; Space / Esc when focus is not in a text field) - `KillSwitch.trigger`: the runner e-stops
  every link from the request thread (measured 2-10 ms request -> phase "estopped" in sim). The endpoint fires before
  it reads the request body, accepts any window holding the token, and wins a race with a takeoff that is being
  processed (that takeoff answers 409 and sends nothing; one already started e-stops before its first motor
  command). After any e-stop on hardware the server refuses further takeoffs (power-cycle the drones, restart the
  server). Sim: **Reset** respawns the world.
* **Terminal kill switch (hardware).** Space / esc / q / enter in the server's terminal (`KeyboardKillSwitch`)
  only works when the server runs on an interactive terminal: without one the hardware server refuses to start
  (exit 2) unless `--no-keyboard` is given. `/api/config` `terminal_kill` and the start-up banner say whether it is
  active. Ctrl-C (SIGINT), SIGTERM and SIGHUP all e-stop a running flight, then the server exits (as `deploy.fly`).
* **Controller + heartbeat.** Every page load sends a random `X-CF-Client` id; `/api/state.controller` names the
  controlling window. Go / Land from another window answer 409 "another window controls this flight" unless the
  request carries `take_control: true` (the page's "Take control"; Land always sends it). Only the controller's
  `/api/state` polls are the heartbeat: none for 2 s during a flight (tab closed, browser hung) -> all drones land;
  another open window does NOT keep the flight alive. Hidden Chrome tabs still poll about once a second, so the
  page itself requests Land for all drones when its tab stays hidden for 3 s while it controls a flight.
* **Back on the marks (2nd+ takeoff).** Every flight resets the Kalman filter where the drone stands, which becomes
  the takeoff-frame origin of the geofence. Hardware: the takeoff body must carry `confirm_on_marks: true` (the
  page's "back on their tape marks" checkbox; `/api/state.needs_mark_confirm`), and each estimate must also be within
  0.25 m of (0, 0). Sim: the 0.25 m rule on the TRUE position; Reset puts the drones back.

Local-only access (audit B1). The server binds 127.0.0.1, and that alone does not stop a web page in the same
browser from POSTing to it. So: the `Host` header must be `127.0.0.1:<port>` or `localhost:<port>` (DNS rebinding)
and an `Origin`, when sent, the same origin - else 403, for static files too. Every `/api/*` request needs the
header `X-CF-Token` = a random per-process token the server writes into `index.html` (`__CF_TOKEN__`) - else 403;
a custom header forces a CORS preflight, and `OPTIONS` is always 403 with no `Access-Control-*` headers. POSTs need
`Content-Type: application/json` (415), bodies are parsed strictly (bools / strings / nested values where numbers
are expected -> 400). Takeoff / Go / Land / Reset / E-STOP are logged with client id,
address and Origin (terminal and the flight's ui events). Refused requests are coalesced: the first in each second
is logged in full, the rest become one "N more request(s) refused ... (origin: ...)" event, the page's event log
shows at most 2 refusal events (runner events stay visible), and a flight record keeps at most 500 ui events
(`ui.events_dropped` counts the rest). Reset (sim) clears the previous world's ui events. Go checks and sets
targets under one lock, so two simultaneous Go's cannot both pass the separation check. Restarting the server changes the token; the page
re-reads it.

Measured (tests/test_ui.py, sim n = 1, real-time, page polling 20 Hz, Previews back to back): Go 1 m -> estimate
within 0.15 m in ~0.85 s; control loop overruns 0, lateness p99 < 0.3 ms, max < 3 ms (a takeoff does gc.collect + gc.freeze: a full GC of a large heap stalled the loop 93 ms once).

## Moving marker: Drag live and Preset path (`ui/`, `deploy/runner.py`; impl-track-ui, plan-track.md D5)

```
# MLP #2 (moving-marker model) in the simulator; the page gets a mode switch: Point & Go | Drag live | Preset path
.venv/bin/python -m ui.server --sim --n 1 --policy models/track/student.npz
# its teacher (TrackingExpert: PositionExpert + marker-velocity feed-forward); "expert" = PositionExpert (MLP #1's)
.venv/bin/python -m ui.server --sim --n 2 --policy expert-track
```

With ONE drone, both modes also work with MLP #1 and `expert`, for comparison. Those policies get positions only:
they lag a moving marker by ~15-20 cm at 0.3-0.5 m/s (up to 55 cm on a figure-8), and the Preview says so. With TWO
drones, Drag live and Preset path need a velocity-aware policy (MLP #2 or `expert-track`). Otherwise `/api/stream`
and `/api/path` answer 400 with the reason, and the page shows it in those modes (audit mm2).
`/api/config` reports:
* `policy_task` ("track" | "fly_to"), `policy_obs_version`, `policy_velocity_aware`;
* `max_target_speed` (0.5 m/s) and its source, `max_target_accel` (1.5 m/s^2);
* `moving_separation_margin` (0.3 m), `moving_modes_blocked` (null or the reason), `flight_warn_s` (60);
* the stream and path limits, and `path_accel_k` / `path_len_k`.

**Runner (all front ends).**
* **Targets.** `targets(t, logs)` returns (N, 3) or (N, 6) `[x, y, z, vx, vy, vz]` (takeoff frame), decided by
  SHAPE. The array must be 2-D (n, 3) or (n, 6); for n = 1 a 1-D (3,) or (6,) is also accepted. Anything ambiguous
  raises, e.g. one (6,) row for n = 2.
* **Task and velocity awareness** come from `policy_task_info`, which uses MLPPolicy's own rules: `policy.task`,
  else metadata `task`, else "track" for obs v3 or a TrackingExpert. A velocity-aware policy (task "track", or an
  explicit `accepts_target_vel`) gets the full array; anything else gets `[:, :3]`. The fallback is a TrackingExpert
  for task "track", else a PositionExpert, with the same rule.
* **Refused before connecting**, and `--allow-metadata-mismatch` does not override it:
  * an obs v3 policy whose task is not "track", or that has no `max_target_speed`;
  * an obs v1/v2 policy labelled "track".
* **Positions only** feed the geofence, the target margin and `static_checks`.
* **Flight record.** It gains `target_vel` (N, 3) per tick: 0 for (N, 3) schedules, NaN while the policy is not
  consulted. `meta.json["policy_metadata"]["task_info"]` records the decision.

**Marker motion (all modes but Go).**
* The marker always starts from where it is AND how fast it is moving. Its velocity changes at <= 1.5 m/s^2 (the
  training envelope) and its speed stays <= 0.5 m/s.
* So drag start, release, silence, Stop path and a path started while the marker moves all ramp; no velocity steps.
* From 0.5 m/s, stopping takes <= 0.33 s and <= 8 cm.
* Go (Point & Go) is the fly-to task and still jumps the marker to the new point.

**Drag live** (`POST /api/stream {drone, xyz, end}`): the page sends ~20 Hz while the gizmo or the x/y/z fields
change, with one request in flight.
* The server clamps the point into the allowed volume (`clamped`).
* It then steers the marker toward the point at `min(0.5 m/s, distance / 0.2 s)` (`capped` when 0.5 m/s limits
  it), braking along the fastest curve that still stops at the point. A steady drag at u is followed at exactly u,
  with a lag of about u x 0.2 s.
* The server derives the marker velocity itself; no client velocity is trusted.
* Silence: the marker steers for 0.5 s after the last message, then brakes to a stop.
* `end: true` (release): it goes to the point and rests there, ~0.3-0.5 s after a typical drag.
* Separation (n = 2): the marker's planned motion and the dragged point are checked against everything the other
  drone may still do (below). A refused point -> 400, and the marker brakes to a stop.
* The page does not re-send a refused point while the marker stays on it.
* Only the first and last message of a drag are logged; refusals are coalesced as before.

**Preset path** (`POST /api/path {drone, kind, center, size, speed, repeats, axis}`; Preview: `POST /api/predict
{drone, path: {...}}`; Stop path: `POST /api/hold {drone}`).
* **Kinds:**
  * `line`: back and forth along `axis` x|y|z, cosine speed profile, `speed` = peak;
  * `circle`: horizontal, diameter `size`;
  * `figure8`: lemniscate, width `size`.
* **Limits:** 1 s speed ramps; `repeats` 1-20; `size` 0.1-4 m; `speed` 0.05-0.5 m/s; at most 150 s.
* **Checked from the parameters first,** cheaply and without building the path (audit mm5): the ranges, the
  duration, and the peak marker acceleration `k v^2 / size <= 1.5 m/s^2`.
  * `k`: line 2 (its turn-arounds), circle 2 (v^2 / r), figure-8 9.58 (the curvature of its tips).
  * A path over the limit is refused as "too tight", with the fastest safe speed for its size and the smallest
    safe size for its speed. Examples: a 0.3 m circle at 0.5 m/s -> 1.67 m/s^2, "use <= 0.47 m/s or >= 0.34 m"; a
    1 m figure-8 needs <= 0.39 m/s.
  * The page shows the same check, and the path's peak acceleration, before sending.
* **Then the path is built,** outside the target lock: braking (if the marker moves), then a smooth lead-in
  (>= 2 s) from where the marker comes to rest, then the shape.
* **Every point is checked:** inside the allowed volume, speed <= 0.5 m/s, finite-difference acceleration
  <= 1.5 m/s^2, and separation. Otherwise 400 with the reasons, plus a "path rejected" ui event.
* **A path ends** on Go (Point & Go), a drag, Stop path, Land or E-STOP.
* **Each drone card shows:**
  * the marker mode and speed;
  * the tracking error by the estimate (and, in the sim, the truth), now and as a 2 s average;
  * for a path, its running mean / max error after the lead-in (a "path end" ui event records the mean);
  * "In the air" mm:ss, amber with "estimate drift grows: land soon" after 60 s in a moving mode.
* **Drift notice.** The moving modes remind you that the estimate drifts more the longer the drones fly. In the sim,
  the true error reached 0.7 m after ~80 s, while the error by the estimate stayed at ~5 cm. Keep moving-marker
  flights short: land and take off again to reset the estimate.

**Separation with moving markers (n = 2; audit MM1 / mm2).** Each drone's "path" is EVERY point its marker will
still pass through: the rest of a preset path, of a drag (including a released drag still gliding to its release
point), or of a stop. A Go, a drag point, a drag's planned motion or a preset path of drone i is checked against the
other drone in both directions:
* **What drone i's marker will do** vs drone j's estimate, its standing target, its straight approach, and the rest
  of its marker motion.
* **What drone j's marker will still do** vs drone i's point and drone i's straight approach to it.
* **Distances.**
  * Point vs point (both markers standing): 0.7 m horizontal for targets and positions, 0.5 m for straight paths.
  * Whenever a marker moves: 0.3 m more, so 1.0 m and 0.8 m. This allows for MLP #2's tracking lag (5-15 cm) and
    estimate drift.
* **Moving away is always allowed.** A drag or path that starts too close, because the other drone came nearer, is
  accepted as long as it never gets closer than where it starts. A marker can always be dragged clear.
* **Example.** Drone 0 released a drag 1.1 m from drone 1 and was still gliding there. Drone 1's Go to 0.35 m from
  that release point was refused at once ("comes 0.35 m from where drone 0's marker is still going"). Before this
  fix it was accepted, and the runner's 0.4 m trigger landed both drones.

**Keyboard.** In a number field (x / y / z, which steer live in Drag live; path size / speed / repeats), Space is
E-STOP too, since Space cannot be typed into a number. Esc still only leaves the field. Selects and other fields are
unchanged.

**Security and safety are unchanged.** These all apply to `/api/stream`, `/api/path` and `/api/hold` as to Go:
* token, Host/Origin, Content-Type;
* X-CF-Client and the controller rule (409 unless `take_control`);
* the heartbeat, the e-stop (keyboard and page) and every runner limit.

Strict parsing now also refuses numbers that are not finite or are huge. NaN, Infinity and integers beyond 1e9
anywhere (xyz, centre, size, speed, repeats, predict `seconds`) -> 400, never 500 / 503 (audit mm4).

Measured (sim, real time; tests/test_ui_track.py, tests/test_deploy_track.py, browser):
* **Loop timing** while streaming at 20 Hz plus a path: overruns 0, lateness p99 0.06 ms (fix round 1 test).
  Browser flights: p99 0.004-1.6 ms, overruns 0.
* **Marker acceleration** in the flight records: max 1.50 m/s^2 (test and browser), speed max 0.50 m/s.
* **Circle at 0.4-0.5 m/s,** mean error by the estimate after the lead-in:

  | Policy | Mean error |
  |---|---|
  | MLP #2 | 4.5 cm (predictor), 4.6-4.9 cm (browser) |
  | TrackingExpert | 4.2-5.7 cm |
  | MLP #1 | 18.8-19.6 cm |

* **Runner test, 0.4 m/s circle of 0.4 m radius, same sim seed:** MLP #2 and TrackingExpert agree within 0.05 cm
  (seed 14: 6.16 vs 6.17 cm; seed 11: 4.20 vs 4.23 cm). The earlier "6.2 vs 4.2 cm" compared two different seeds.
  The runner's ~5 cm vs the offline evaluation's 3.2 cm is a different task: constant 0.4 m/s on a 0.4 m radius,
  against the evaluation's mix of speeds and path types. Another ~0.4 cm comes from comparing a 13-19 ms old
  estimate with the current target.
* **True error.** Against the sim TRUTH the error is larger for every policy (~10-20 cm, more on long flights),
  because the Flow-deck estimate drifts; the controller can only follow its estimate.
* **Drag at a steady 0.3 m/s:** MLP #2 0.5-2.4 cm, TrackingExpert 1-5 cm, MLP #1 15-18 cm.
* **Fast flick** (0.8 m typed jump; the marker ramps to 0.5 m/s in 0.33 s): MLP #2 peaks at 9-15 cm while the
  marker accelerates or brakes.
