# Tello team handover · hardware untested

Start with the [supplied work instructions](tello-handoff.txt). Use the [check record](../README.md#hardware-check-record) to enter measurements. The brief reports prior manual flight. The six offline status checks cover the status adapter only. All hardware check records below are pending in this checkout.

## Before the first run

- Record the room dimensions, floor marks, headings, lighting and ceiling clearance described in sections 5 and 6. Record who took the measurements and when.
- Confirm the stage laptop can connect to the Tello network. The existing automatic Wi-Fi helper uses Windows network tools.
- Confirm the joint check scope with Ethan and Michael. Section 5.1 and C9 require vertical separation throughout path playback. The repository's [stage decision S21](../../../docs/plan-sim.md) describes a different contact scenario. This handover covers the separated-height check in the supplied brief.
- Use C5 for command-to-motion lag and C8 for plan-to-motion lag and command loss. Record each separately.

## Handoff owners

| Owner | Handoff |
|---|---|
| Tello team | Record C1–C9 results, logs, videos, failures and open items. |
| Simulator owner | Supply the selected trajectory and review any rejected path. |
| Michael | Confirm the room frame and shared message definitions. |
| Ethan | Review the joint check and receive the flight logs for Parquet export. |

For the final demonstration, record the selected trajectory, flight method and the three rehearsal outcomes required by section 13.

## Check a simulator export offline

Run this command from the repository root in the project Python environment.
Replace each uppercase argument with the measured value or file path.

```sh
python -m real.tello.handover.check_path EXPORT.json \
  --x-bounds X_MIN X_MAX --y-bounds Y_MIN Y_MAX \
  --ceiling CEILING --clearance CLEARANCE --speed-bounds MIN_SPEED MAX_SPEED
```

Use room metres for the fence, ceiling and clearance. Use metres per second
for the selected command's speed range. Record the source of the limits in
the check record. The checker uses the shared game-to-room conversions. It
reports the first rejected sample or prints a summary. Its checks apply to
sampled points and reported velocities. Hardware tracking, motion between
samples and SDK command encoding require separate validation.

## Record C1 ground telemetry

Put the grounded Tello in SDK mode as described in section 7. Use the recorder
as the sole listener on UDP port 8890. From the repository root run:

```sh
python -m real.tello.handover.record_state C1-ground.jsonl
```

The recorder listens for 60 seconds, writes each raw packet and its monotonic
arrival time, then prints the observed rate and example field values. It uses
exclusive file creation to preserve earlier recordings. An empty capture
returns a failure status.

## Scripted rehearsal and recording review

From the repository root, run these commands in the project Python environment.
The preview prints timestamped room coordinates. Choose `waypoints` for the
validated source points or `velocity` for a 20 Hz interpolated preview.
Both modes preserve the export timeline.

```sh
python -m real.tello.handover.rehearse preview EXPORT.json SETTINGS.json --mode velocity
python -m real.tello.handover.rehearse review EXPORT.json SETTINGS.json CAPTURE.jsonl REVIEW.jsonl
```

Copy [the settings template](settings.template.json) and replace its null entries
with documented measurements. The preview reads the `limits` object in the settings JSON. Set `x_bounds`
and `y_bounds` to the measured room intervals in metres, `ceiling` and
`clearance` in metres, and `speed_bounds` to the selected command range in
metres per second. The trajectory already needs to share the surveyed room
origin and orientation.

Review also requires a `review` object with these fields:

| Field | Source |
|---|---|
| `plan_start_t` | The observed start of the first plan sample, in laptop monotonic seconds on the capture clock. |
| `initial_pos_m` | Independent room position at the first packet, in metres. |
| `lag_s` | Measured plan-to-motion lag from C8, in seconds. |
| `max_packet_gap_s`, `max_plan_error_m` | The team's documented freshness and position-error limits. |
| `calibration` | The field ordering, signed velocity scales, heading convention and sensor units documented on [TelemetryCalibration](track.py). Use measured C3/C4 results. |

Review reads a completed ground capture or manual flight log. For each state
packet it reconstructs one plan-sourced TelloTrack. Missing measurements and
coverage gaps stay visible. A long packet gap breaks the position integral
until the next independently anchored recording. Review writes the converted
plan, original SDK events and reconstructed tracks to a new JSONL file.
Track positions come from the lag-adjusted plan. Use independent measurements
to evaluate actual flight accuracy.

## Record a manual Tello session

On the Windows machine used for the existing manual UI, use a Python
environment with the repo and Tello driver dependencies. Start one session
per flight with a new filename:

```sh
python -m real.tello.handover.manual_log 20261205-1430_C2_manual.jsonl
```

The UI operator controls the aircraft. The recorder timestamps commands at
SDK invocation, replies at SDK return, and state packets at receipt. Repeated
stick commands are recorded individually. SDK return strings can include
timeouts. Commands sent without acknowledgement have `expects_reply=false`.
The postflight review command can combine this capture with a time-aligned
plan. A session without a corresponding plan still provides a raw flight log.

Hardware checks C1–C9 are untested. Autonomous hardware playback and live
quad consumption of TelloTrack are outside this offline rehearsal workflow.
