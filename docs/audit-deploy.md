# Audit: real-drone deployment path (`deploy/`) — audit-deploy, 2026-12-04

Scope: `deploy/*.py`, `docs/deploy.md` §1–8, `plan-deploy.md`, the policy API (`plan-mlp.md`, `runtime/`), and the
`cfsim/env.py` conventions. Primary sources: crazyflie-firmware tag **2026.08** (commit 54f31e2, read with
`gh api .../contents/<path>?ref=2026.08`) and **cflib 0.1.34** as installed in `.venv`. No source file was edited.
Experiment scripts: `audit/deploy_{timing,delay,handover,linkdrop}.py`. Full suite after the audit: **174 passed**.

Scenario: 2 × Crazyflie 2.1+ with a Flow deck v2 each, one Crazyradio PA, this Mac.

## Findings

| # | sev | finding | one-line fix |
|---|---|---|---|
| B1 | **BLOCKER** | The runbook's own hardware commands refuse to fly: with the default 1.5 m margin, each takeoff point lies outside its own geofence | Use `--margin 0.5` for the 4 × 4 m example room (or a larger room) and check each takeoff point against its fence with a clear message |
| M1 | MAJOR | One dying link freezes the single control thread for 0.27–0.55 s. During the freeze the kill switch is not polled, the healthy drone gets no setpoints, and its e-stop waits | Per-link sender threads that never block the loop, plus a kill thread that e-stops every link directly and in parallel |
| M2 | MAJOR | The stale check uses receive age (t − t_rx), so it cannot see an on-drone TX backlog (CRTP queue of 200): old samples keep arriving "fresh" | Trigger on sample age (t − t_fw against a ground baseline), e.g. > 40 ms for 0.2 s → fallback or land |
| M3 | MAJOR | `--dry-run` prints only z, vbat and age. The runbook's sign check (x, y, roll, pitch, yaw) cannot be done, and it is the only hardware check of frame and sign conventions | Print x y z vx vy roll pitch yaw in the dry run; close the kill switch and the links |
| M4 | MAJOR | The model has no firmware/cmd_hz metadata and the runner never compares the policy rate with `--rate`. A 100 Hz student flies silently at `--rate 50` (tested) | Export `env.metadata` (firmware, cmd_hz, drones_on_dongle) in `train/bc.export`; the runner refuses on a mismatch or on missing metadata without an explicit assume flag |
| m1 | MINOR | The student is 3–5× more delay-sensitive than the expert. The expected hardware sample age (~8 ms p50) is *fresher* than in training (13 ms p50), so that direction is benign | Keep the M2 guard; if day-1 sample age p50 is > 20 ms, fly the expert or retrain with a wider delay range |
| m2 | MINOR | HL takeoff can be rejected silently (EBUSY while the supervisor is not can-fly), and the handover then happens on the floor | Check `supervisor.info` can_fly before takeoff; at handover require z_est > 0.5·h, else land |
| m3 | MINOR | The `deploy.preflight` CLI connects and measures drones one at a time, so drone A's log rate is measured without B's radio load | Connect all links first, then measure (as `FlightRunner._prepare` already does) |
| m4 | MINOR | The latency p95 comes from cflib's rolling window, which starts at connect and includes the busy TOC/param download | Compute p95 only over pings sent inside the measurement window |
| m5 | MINOR | Preflight does not check the volatile `flightmode.*` / `motorPowerSet.enable` params or persistent PID overrides | Read them and require the defaults |
| m6 | MINOR | A bad `--uris`, no dongle, or a missing model gives a raw traceback from `fly` (all fail before any motor command) | Catch in `fly.main` and print `REFUSING TO FLY: …` |
| m7 | MINOR | `--room` is optional on hardware; it silently defaults to a 6 × 6 m room centred at the origin | Make it required on hardware, like `--takeoff-xy` |
| m8 | MINOR | The battery debounce resets on any single sample ≥ 3.2 V, so noise near the threshold postpones the landing | Debounce on a 1 s moving mean of vbat |
| m9 | MINOR | Stale telemetry → 0.3 s open-loop hold-level before landing | Land via HL immediately (it runs on board); skip the hold when `connection_lost` has fired |
| m10 | MINOR | Tilt 45° → motor cut, with no intermediate stage | Keep the cut; add > 35° for 0.1 s → expert/HL land |
| m11 | MINOR | Docs: wrong statements about cflib's `send_packet` (2 s / raises) and about the direction of the delay gap (§5, §6, §8.9) | Correct the text (details below) |
| m12 | MINOR | A dead link means that drone levels with its last thrust at 0.5 s and is locked (motors off, falls) at 2 s. This is firmware behaviour, not documented in the runbook | Add it to the runbook: fly low (≤ 1 m) on the first days |

---

### B1 BLOCKER — the runbook's exact hardware commands refuse to fly

**Evidence.** Runbook §2.6–2.8, and the `deploy/fly.py` docstring, use `--room -2 2 -2 2 2.5 --takeoff-xy 0 -0.6 0 0.6`
with the default `--margin 1.5`. `RoomConfig.fence_for` (safety.py L46-56) then gives:
* drone A: fence y ∈ [−2 + 1.5 + 0.6, 2 − 1.5 + 0.6] = [0.1, 1.1] in its own takeoff frame;
* drone B: fence y ∈ [−1.1, −0.1].

So each drone's own takeoff point (y = 0) and every preset target are outside its fence. I ran §2.7 and §2.8
verbatim against the twin (`--sim --fast`, same `--room/--takeoff-xy`):
```
REFUSING TO FLY: targets outside the geofence for drones [0]: fence lo [[-0.5, 0.1, -1.0]] hi [[0.5, 1.1, 2.0]]
REFUSING TO FLY: targets outside the geofence for drones [0, 1]: ...
```
The same command with `--margin 0.5` flies (`ok=True`). It fails safe, but day 1 fails at the first flight. The
`step`/`square` presets (+0.5 m) would also sit exactly on the edge of a ±0.5 m fence, so the geofence would fire
on ordinary overshoot.

**Fix.**
* Use `--margin 0.5` in the runbook for a 4 × 4 m room, or tell the user the margin must leave ≥ 0.8 m around each
  takeoff point.
* In `FlightRunner._prepare` (and in `fly` before connecting), check that (0, 0, takeoff_height) is ≥ 0.3 m inside
  each drone's fence, with a message that names the margin.

### M1 MAJOR — one dying link stalls the whole runner (and the kill switch)

**Evidence.**
* cflib's `RadioDriver.out_queue` has 1 slot (radiodriver.py L282), and `send_packet` does a blocking
  `put(pk, True, 2)` (L365-374).
* While ACKs fail, `_RadioDriverThread.run` `continue`s before `out_queue.get` (L614-621), so nothing drains the
  queue. The link is only declared lost after `_nr_of_retries = 100` consecutive failed transactions (L56, L618).
  `Crazyflie._link_error_cb` → `link.close()` then empties the queue (L392-404).

`audit/deploy_linkdrop.py` runs cflib's real driver code on a fake dongle:
```
failed transaction 2 ms: link declared lost 0.290 s after the drone died; longest blocking send_packet 270 ms
failed transaction 3 ms: link declared lost 0.433 s after the drone died; longest blocking send_packet 413 ms
failed transaction 4 ms: link declared lost 0.558 s after the drone died; longest blocking send_packet 547 ms
```
`FlightRunner._loop` is one thread: it polls the kill switch, then calls `send_setpoint` for drone 0, then drone 1
(runner.py L417, L490-513). If drone 0's link dies (battery pops out, out of range, brown-out):
* the loop is frozen for 0.3–0.55 s;
* the healthy drone gets no new setpoint (at ≥ 0.5 s its firmware enters level-out, supervisor.c L482-484);
* SPACE/ESC is not acted on;
* `_estop_all` (L323-328) sends to the dead link first, so the healthy drone's emergency stop is delayed by the same
  amount.

After cflib declares the loss, `link = None` and every later send is a silent no-op, so this happens once per drop.
`CflibLink.link_errors` is collected but never consulted by the runner.

**Fix.**
* Give each link a sender thread with a latest-value mailbox. The loop only writes the mailbox, so `send_setpoint`
  never blocks it.
* Have the `KeyboardKillSwitch` thread call `emergency_stop()` on every link directly, in parallel threads, without
  waiting for the loop.
* Turn `cf.connection_lost` into an immediate trigger: peer LAND now, not after 100 ms stale + 0.3 s hold.
* Log `send_dt > 20 ms` as an event.

### M2 MAJOR — the stale check cannot see an on-drone telemetry backlog

**Evidence.**
* `SafetyMonitor.check` uses `ages = t - t_rx` (runner.py L431, safety.py L147).
* The drone queues CRTP TX packets: `CRTP_TX_QUEUE_SIZE 200` (crtp.c L73, 2026.08). The log timer pushes 100 packets/s
  into it no matter how fast the dongle polls (log.c `logRunBlock` → `crtpSendPacket`).

If the radio delivers fewer downlink packets per second than are produced (interference, ARC retries, the
unmeasured 2-address capacity of docs §5), the queue fills: up to 200 packets ≈ 2 s. Packets still arrive every few
ms, so `t − t_rx` stays small while the state the policy flies on is up to ~2 s old. Neither the geofence (on the
lagged estimate) nor the stale check catch that in time. The runner already computes the right quantity
(`sample_age`, link.py L165-170), but only logs it.

**Fix.**
* Add a safety trigger on `sample_age`, with `offset_min` frozen from the ground phase (preflight/Kalman wait):
  `sample_age > 40 ms` for 0.2 s → fallback expert or land.
* Also flag growth of `t_rx − t_fw` by > 30 ms over its ground baseline.
* Report sample age p50/p95 in preflight with both links streaming.

### M3 MAJOR — the dry run cannot support the runbook's sign check

**Evidence.**
* Runbook §2.6 asks the user to slide/tilt/turn the drone and check that x, y, roll, `stateEstimate.pitch` and yaw
  change with the right signs.
* `fly.dry_run` (fly.py L172-176) prints only `z`, `vbat` and `age`. Verified with
  `deploy.fly --sim --fast --dry-run`: `sim0 z=-0.007 vbat=4.00 age=5ms ...`.

This check is the only hardware verification of the pitch convention and of the "facing +x" frame assumption,
which the geofence and separation checks depend on.

Also in `dry_run`:
* `main` returns before `kill.close()` and before closing the links, so the terminal is left in cbreak/no-echo
  mode (fly.py L112, L119-120).
* `expect_firmware` is hard-coded to "2026.08".
* A Kalman non-convergence does not change the exit code.

**Fix.** Print `x y z vx vy roll pitch yaw` at 2 Hz. Wrap `dry_run` in the same `try/finally` as a flight (close
the kill switch and the links). Exit non-zero if the Kalman filter did not converge.

### M4 MAJOR — training metadata missing, and no rate cross-check

**Evidence.**
* The `meta` of `models/fly/student.npz` holds only round/data/history/hidden/activation. There is no firmware,
  `cmd_hz`, `drones_on_dongle` or env settings.
* `policy_firmware` therefore returns "2026.08 — assumed" (runner.py L82-93), and `meta.json` records
  `firmware_source: assumed ...`.
* `--rate` is never compared with what the policy was trained at:
  `deploy.fly --sim --rate 50 --policy models/fly/student.npz` flew with no warning (`meta.json`: `rate_hz 50.0`,
  firmware "assumed").

The assumption is **correct today**: `train/rollout.py` → `FlyToTask` defaults `firmware="2026.08", cmd_hz=100,
drones_on_dongle=2` (cfsim/task.py L64-66), and `train/dagger.py`/`collect.py` pass no overrides. It breaks
silently in two cases:
* the 50 Hz fallback in docs §5 is trained;
* a model trained on "master" is loaded (MIN_THRUST is 7000 there, not 1000).

**Fix.**
* In `train/bc.export`, add `"firmware": env.metadata["firmware"]` (a dict with "version"; `policy_firmware`
  already reads it), `"cmd_hz"`, `"drones_on_dongle"`, `"log_hz": 100` and `"obs_spec_version"`. Re-export or patch
  `student.npz` (owner impl-pipeline).
* In `FlightRunner`, refuse when `meta.cmd_hz != rate_hz`, and refuse a policy without metadata unless an explicit
  `--assume-trained 2026.08@100` is given.

### m1 MINOR — telemetry timing, training vs deployment (measured)

`audit/deploy_timing.py`. Sample age = when the policy acts − firmware time of the sample:

| source | p5 | p50 | p95 | p99 |
|---|---|---|---|---|
| training (FlyToTask, randomised, drones_on_dongle=2) | 6.0 | **13.0** | 20.0 | 24.0 ms |
| sim_link (`fly --sim`, expert, policy phase) | 11.0 | 16.0 | 21.0 | 26.0 ms |
| hardware model, 600 / 400 tx/s for 2 drones (log-timer phase U[0,10] + next poll U[0, 2/cap] + 1 ms) | 2.8–3.2 | **7.7–8.5** | 12.5–13.8 | 13.5–15 ms |

The "3 ms telemetry age" printed by `fly` is t − t_rx; the "16 ms sample age" is the quantity that matters.
Training ages are *larger* than the expected hardware ones. CFEnv randomises the downlink base delay U[1, 10] ms
(params.py L74), and a packet is only seen at the next 10 ms step. Docs §5's statement that "the real wait could be
~1–3 ms longer than the policy was trained with" compares only the poll term, not the total.

Sensitivity (`audit/deploy_delay.py`, held-out seed 900001, n = 512; success on the estimate, which is the
meaningful metric under Flow-deck drift; noest = estimator error off):

| | train dist | down 1 ms | down 10 ms | down 20 ms | +10 ms | +20 ms | +30 ms |
|---|---|---|---|---|---|---|---|
| expert, noest | 0.999 | 0.999 | 0.998 | 0.996 | 0.997 | 0.995 | 0.992 |
| student, noest | 0.997 | **0.999** | 0.992 | 0.964 | 0.978 | **0.922** | 0.805 |
| expert, full (on-est) | 0.899 | 0.908 | 0.893 | 0.869 | 0.881 | 0.855 | 0.821 |
| student, full (on-est) | 0.829 | **0.868** | 0.790 | 0.695 | 0.745 | **0.607** | 0.424 |

There were no crashes in any case (crash rate 0.002 for both, the same as the baseline). Hover RMS on truth was
unchanged at 0.16 m, dominated by drift.

**Verdict.** The expected mismatch (hardware fresher than training) is benign; the student even gets slightly
better. The student is 3–5× more delay-sensitive than the expert, though. A backlog (M2), or a dongle/USB much
slower than assumed, would show up first as a degraded student, not as a stale trigger.

**Fix.** The M2 guard. Fly the expert if day-1 sample age p50 is > 20 ms. Any retraining should widen the
`down_delay` upper range.

### Handover state (question 3) — verified benign in sim_link; listed as OK below

`audit/deploy_handover.py`: 30 seeds × 2 drones, default CFEnv randomisation, `--targets hover` at the takeoff
height, 6 s policy phase. The true state is recorded every 10 ms.

Variants:
* `onboard=firmware`: the sim's HL hover uses the firmware's own position-PID gains (thrust_base 36000) instead of
  the expert's tuned ones.
* Drones with a safety event are excluded: seed 11, a cfsim battery that sags to 2.85 V during takeoff; the known
  calibration "worry" about randomised batteries.

| variant | |v| at handover p50/max | z dip p50 / p95 / max | overshoot max | tilt max |
|---|---|---|---|---|
| student, HL 0.4 m, onboard=firmware | 0.055 / 0.137 m/s | 0.033 / 0.064 / 0.070 m | 0.065 m | 9.9° |
| expert, same | 0.055 / 0.137 m/s | 0.012 / 0.060 / 0.083 m | 0.079 m | 9.2° |
| student, HL 0.3 m | 0.052 / 0.137 m/s | dip max 0.30 (battery-event seeds) | 0.062 m | 9.7° |
| student, policy takeoff (floor) | — | settles in 0.78 s p50 | 0.23 m | 9.4° |

The handover state (z = 0.3–0.4 m, |v| ≤ 0.14 m/s, level, previous action reset to the (0, 0, 0, 0) unlock
packet) lies between the two training spawn types: floor at z ≈ 0, and air at z ∈ [0.5, 2.0] with v = 0 and prev
action 0 (env.py L183-207). The student handles it with a 3 cm median dip (expert: 1 cm) and no events.

On hardware the firmware integrators are *not* a concern. The HL → RPYT switch changes `setpoint.mode`, and
`controller_pid.c` `setpointModeChanged` → `controllerPidReinitialize` resets the attitude/position PIDs on the
first RPYT setpoint. That matches an air spawn's fresh state better than sim_link does: cfsim has no mode-change
reinit, and the sim's HL hover is the laptop expert sending RPYT through cfsim. Watch the first 0.5 s anyway
(docs §8.3).

### m2 MINOR — HL takeoff can be silently rejected

`takeoff2()` returns `EBUSY` when `isBlocked` (crtp_commander_high_level.c L511-516). `isBlocked = !canFly`
(stabilizer.c L332-333, `crtpCommanderBlock`).

With auto-arming (the CF2 platform: `cf2_defconfig` has no `CONFIG_MOTORS_REQUIRE_ARMING`, supervisor.c L61-64), an
idle drone in ReadyToFly hits `PREFLIGHT_TIMEOUT_MS 30000` (platform_defaults.h L175-176). It then cycles
ReadyToFly → PreFlChecksNotPassed → Passed → Arming → ReadyToFly (supervisor_state_machine.c L164-186, supervisor.c
L174-181, L451-456). That is ~3 supervisor ticks at 25 Hz ≈ 120 ms not-can-fly every 30 s, so ~0.4 % of takeoff
commands are rejected. The HL protocol has no reply.

The runner hands over at `t0 + d + settle` whatever z is (runner.py L433-443), so the policy then takes off from
the floor at an unplanned moment. That is still in its training distribution, so this is MINOR.

**Fix.** Check `supervisor.info` bit 3 (logged every 100 ms already) just before `hl_takeoff`, and resend after
150 ms if it is clear. At the end of takeoff + settle, require `z_est > 0.5·h` and `|vz| < 0.2 m/s`, else land.

### m3–m12 MINOR

* **m3.** `deploy.preflight` (L119-129) connects and preflights each link in turn, so A's `log_rate`/`latency` are
  measured with only one link on the dongle. `FlightRunner._prepare` does it right (connect all first). Do the same
  in the CLI.
* **m4.** `CflibLink.measure_latency` returns `got[-1]`, the p95 over cflib's rolling ping window
  (link_statistics.py L212-233). cflib starts that window at `connected` (crazyflie/__init__.py L161-164), so it
  includes the TOC/param download burst. A spurious > 15 ms failure is possible. Compute p95 over the pings answered
  inside the 1 s window.
* **m5.** Not checked in preflight:
  * `flightmode.althold/poshold/posSet/stabModeRoll/stabModePitch/stabModeYaw/yawMode` (crtp_commander_rpyt.c
    `PARAM_GROUP flightmode`). These are non-persistent but stay set until reboot, e.g. after flying cfclient's
    assisted mode. With `althold=1`, RPYT thrust becomes a vz command.
  * `motorPowerSet.enable`.
  * Persistent (EEPROM) PID or `supervisor.*` overrides, which cflib's persistent-param API can read.

  Require the defaults.
* **m6.**
  * `fly --uris foo`: raw traceback `Exception: No driver found or malformed URI: foo`.
  * `fly --uris radio://…` with no dongle: traceback `Cannot find a Crazyradio Dongle`.
  * `--policy models/fly/nope.npz`: traceback `FileNotFoundError`.

  All of these fail before any packet is sent (the model is loaded before `connect`). `deploy.preflight` handles
  bad URIs cleanly (`[FAIL] connect … PREFLIGHT FAILED`). Catch these in `fly.main`.
* **m7.** `fly` without `--room` on hardware uses `RoomConfig()` = ±3 m × 3 m centred on the room origin (fly.py
  L108). The geofence is then meaningless for a smaller room. Make `--room` required on hardware.
* **m8.** Battery: `_vbat_low_since` resets on any sample ≥ 3.2 V (safety.py L161-168). Use a 1 s moving mean.
  3.2 V under load is a reasonable land threshold for a 2.1+ (a full pack hovers ≈ 3.7–3.8 V). The 2 s grace
  covers takeoff sag.
* **m9.** On stale telemetry the runner flies 0.3 s of open-loop level hover (EMA thrust) before HL land. When only
  the downlink is stale, the on-board HL land is strictly better, since it uses the drone's own estimate. When the
  link is dead, nothing helps. Land at once; drop HOLD_LEVEL or cap it at 0.1 s.
* **m10.** Tilt 45° → motor cut. Normal flight reaches a p99 tilt of ~29° in cfsim (FlyToTask), and the
  student/expert command ≤ 20°, so 45° means a collision or a failure. At ≤ 2 m a cut is the standard choice; a
  "level" command would rely on the same loop that just failed. The firmware tumble check (acc.z < 0.5 g for 1 s →
  Crashed, supervisor.c L311-343) is the backstop. Suggest adding a stage: > 35° for 0.1 s → switch to the expert or
  HL land.
* **m11.** Docs corrections:
  * §6 says `send_packet` blocks "up to 2 s, then a link error", and §8.9 says cflib "raises from send_packet after
    2 s". Measured, the block ends when cflib declares the link lost (~0.3–0.55 s; `close()` drains the queue), and
    `RadioDriver.send_packet` never raises. It returns False and calls the error callback.
  * §5's delay comparison: see m1.
* **m12.** Link loss mid-flight, per drone:
  * the firmware holds the last RPYT setpoint;
  * at 0.5 s it enters WarningLevelOut: roll = pitch = 0, yaw rate 0, **last thrust kept** (supervisor.c L625-635);
  * at 2 s it goes to ExceptFreeFall → Locked: motors off, the drone falls, power-cycle needed
    (supervisor_state_machine.c L141-148, L249-261).

  Nothing on the laptop can change this. Put it in the runbook, and keep the first flights ≤ 1 m.

## Packet budget (question 5)

What I verified in cflib 0.1.34:
* Each link has a driver thread that polls continuously: the null-packet back-off never engages, because a null ACK
  still carries a CRTP header byte (radiodriver.py L624-641).
* Both links go through one `_SharedRadio` thread, which sets channel, address and data rate per packet. A USB
  vendor control transfer happens only when the value changes, i.e. every packet when alternating 2 addresses
  (crazyradio.py L181-200).
* Each ACK carries at most one downlink packet.
* Safelink is negotiated at start (L580-590), so downlink packets are not lost on a missed ACK and uplink packets
  are not duplicated.
* The 1-slot out queue (L282).

The **26-byte** log limit is right: `LOG_MAX_LEN 26` (log.c L88); `appendToPacket` ≤ `CRTP_MAX_DATA_SIZE 30`
(crtp.h L35) minus 4 header bytes; cflib `LogConfig.MAX_LEN = 26`. The compact block is exactly 26 B. cflib splits
the 13-variable create command into CREATE + APPEND (log.py L222-290), which the firmware supports.

**Verdict.** The arithmetic is sound: each drone needs ≥ 110 transactions/s (100 setpoints, 100 log + 10 status
packets riding on the same transactions), against an estimated 200–300/s per drone. The 400–600 tx/s capacity with 2
addresses on a PA on macOS is unmeasured, as the docs say. The real risk is not the average rate but the
undetected backlog when capacity dips (M2).

## Runbook (question 6) — what was run

| command | result |
|---|---|
| `python -m deploy.fly --sim --policy expert --targets step` | OK, 22.8 s wall, both landed, lateness p99 0.00 ms (max 4.7), age p50 3.0 / p95 10.3 ms, sample age p50 16 ms |
| `python -m deploy.fly --sim --policy models/fly/student.npz --targets step` | OK, both landed, same timing |
| `python -m deploy.preflight --sim` | PASS (12 checks × 2) |
| `python -m deploy.fly --sim --fast --dry-run --dry-run-s 2` | runs; prints only z/vbat/age (M3) |
| §2.7 / §2.8 commands verbatim with `--sim --fast` | **REFUSING TO FLY** (B1); with `--margin 0.5` OK |
| `fly --uris foo`, `fly --uris radio://…` (no dongle), `--policy …/nope.npz` | tracebacks, no motor command (m6) |
| `preflight --uris foo`, `preflight --uris radio://…` (no dongle) | clean FAIL, exit 1 |
| `fly --uris A` without `--takeoff-xy`; with the wrong count | clean errors |
| `fly --sim --rate 50 --policy models/fly/student.npz` | flies, no warning (M4) |

## Verified OK (against 2026.08 / cflib 0.1.34)

* **Log variables and types.**
  * `stateEstimateZ.x/y/z/vx/vy/vz` exist as `LOG_INT16` (stabilizer.c L822-852). `compressState` sets them to pos ×
    1000 / vel × 1000 by C cast, i.e. truncation, in mm and mm/s (L133-141). It runs every stabilizer tick (L370).
  * The logblocks scale of 1e-3 is right.
  * FP16 fetch of a float goes through `single2half` (log.c L680-696). cflib unpacks FP16 as `'<e'` (log.py L359).
    The local `single2half` port matches.
  * `pm.vbatMV` is uint16 `(uint16_t)(v*1000)` (pm_stm32f4.c L151, L519). `pm.state` is int8 (L547).
    `supervisor.info` is uint16 (supervisor.c L723), with bit layout = `SUP_BITS` (L545-583).
* **Sign and yaw conventions.**
  * `stateEstimate.pitch` is the legacy, inverted pitch (stabilizer.c L785-787). That equals CFEnv obs index 7
    (radio.py L136) and is negated once in `runtime/obs.py` L66.
  * `gyro.*` = `sensorData.gyro`, not inverted (L682-692), the same in cfsim.
  * Yaw is in deg, CCW positive, used via sin/cos.
  * cflib `send_setpoint` packs `-pitch` (commander.py L96). The firmware uses `attitude.pitch = values->pitch` and
    `attitudeRate.yaw = -values->yaw` ("legacy rate input is inverted", crtp_commander_rpyt.c L214). This is the env
    docstring's +pitch = forward, +yawrate = clockwise.
* **Params.**
  * `deck.bcFlow2` is RONLY `isInit2` (flowdeck_v1v2.c L334); the deck requires Kalman (L251).
  * `stabilizer.estimator` / `controller` read back the active types (stabilizer.c L175-190, L229-239). Kalman = 2,
    PID = 1.
  * `kalman.resetEstimation` exists (estimator_kalman.c L537). `kalman.varPX/PY/PZ` = P[PX..PZ], the body-velocity
    variances (L474-482, kalman_core.h L64), so cflib's convergence test is valid with a Flow deck.
  * cflib `param.get_value` returns cached strings and accepts `timeout`.
* **Arming.** The CF2 platform auto-arms (no `CONFIG_MOTORS_REQUIRE_ARMING` in `cf2_defconfig`; only `cf21bl` has
  it). Neither the HL commander nor RPYT needs an arming request. HL commands are blocked only while not can-fly
  (m2).
* **Firmware tag.** platformservice.c `getFirmwareVersion` replies `V_STAG` on port 13, channel 1, without a
  terminator (`size = strlen+1`). The reader decodes `data[1:]`. A release build gives "2026.08". A local build
  gives "2026.08 +N" (versionTemplate.py L59-60), which `sim_firmware_for_tag` rejects. CRTP protocol is 12
  (crtp.h L33), so cflib uses port 9 for the e-stop. The constants match (`CMD_EMERGENCY_STOP 0x03`, channel 1).
* **Takeoff, handover, land sequence.**
  * The unlock packet clears the thrust lock, which re-locks only at priority DISABLE (rpyt.c L125-130).
  * Notify → `commanderRelaxPriority` + `TellState` (commander.c L93-98); `remainValidMillisecs` is ignored
    (crtp_commander.c L96-101).
  * HL `TAKEOFF_2` with `useCurrentYaw` (cflib yaw=None); takeoff only from IDLE (planner.c L156); absolute height in
    the Kalman/takeoff frame.
  * The first RPYT packet takes priority 2 and stops the planner (commander.c L81-89).
  * Land then notify is the right order: the reverse leaves the IDLE planner's null setpoint (motors off) applied
    until the land command is processed (crtp_commander_high_level.c L359-369). No RPYT follows a land.
* **Emergency stop.** Every flying, ready or level-out state → ExceptFreeFall → Locked (motors off until reboot).
  The kill switch reaches both links (tests). For the delay case, see M1.
* **Thread safety.** `TelemetryBuffer.push/latest/drain` share one lock. Samples are not mutated after creation.
  `latest()` copies. 24-bit timestamps are unwrapped per block.
* **Kalman reset.** The 1 → 0.1 s → 0 sequence and the 10 × 500 ms window are equivalent to cflib
  `utils/reset_estimator.py`. It runs in parallel threads for 2 drones, with a 15 s timeout → PreflightError.
* **Training metadata assumption.** Firmware 2026.08, 100 Hz, drones_on_dongle 2 is what the student was actually
  trained with (FlyToTask defaults; no overrides in `train/`). Today's assumption is right but unchecked (M4).
* **Handover distribution.** Benign in sim across 30 seeds with randomisation (table above).
* **Laptop timing.** `precise_sleep_until` and the switch interval: the sim flights show lateness p99 0.00 ms; not
  re-measured under cflib load.
* **Tests.** The full suite passes: `.venv/bin/python -m pytest -q` → 174 passed.
