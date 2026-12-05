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

## Standalone Tello scripted playback

Hardware checks C1–C9 are **untested**. This player operates one Tello.
Use the separated-height handover and keep the quad grounded for this exercise.
On a Mac join the Tello network in System Settings before flight. Close other
clients using its state port. The player uses Python UDP sockets and runs
independently of the Windows manual UI.

Copy the [settings template](settings.template.json). Supply the measured
room limits and fill the `flight` section. Dry-run validation prints the launch
mark for the chosen method. It performs no network I/O.

```sh
.venv/bin/python -m real.tello.handover.scripted EXPORT.json SETTINGS.json --method velocity
```

- **Velocity** streams RC setpoints at approximately 20 Hz. For a moving first sample,
  the player prepends a linear ramp of duration `lead_in_s` from hover. It computes
  the required launch mark, checks the integrated motion against the fence, and
  rejects disagreement with the supplied positions above `position_tolerance_m`.
  Horizontal position during flight is open loop.
- **Segments** sends one SDK `go` command for each consecutive waypoint pair. It
  waits for the SDK reply before proceeding. The vehicle stops between segments.
  Each pair must be directly representable within the SDK's distance and speed
  ranges. Dense samples can be rejected. This mode uses straight segments,
  including for polygonal approximations of curved paths.

| Flight setting | Value to supply |
|---|---|
| `min_battery_pct`, `max_state_age_s` | C2 battery reserve and maximum acceptable telemetry age in seconds from the measured packet rate and gaps. |
| `climb_speed_m_s`, `max_climb_time_s`, `height_tolerance_m` | Measured climb speed, allowed climb duration and start-height tolerance for the room. |
| `landed_height_m` | Observed upper ToF reading when grounded, in metres. Use a flat floor at the surveyed room origin height. |
| `command_timeout_s` | Measured deadline including completion time for the longest movement, takeoff or landing. |
| `stick_per_m_s` | C3/C4 calibrated signed RC stick units per m/s in body right, forward and up order. |
| `go_axis_signs`, `yaw_rad_per_degree` | C4 signed SDK coordinate directions for body forward, left and up, and signed conversion from SDK yaw degrees to room radians. |
| `lead_in_s`, `position_tolerance_m` | Rehearsal lead-in duration and justified tolerance in metres for velocity integration against exported positions. |

For a hardware check, fit guards, clear the flight volume, and place the Tello
on the printed mark facing room +x. Supply a new log filename and confirm at
the terminal prompt. The initial SDK checks record protocol version, battery,
fresh state and grounded height. The player takes off, establishes start
height, executes the script and requests landing. A new low ToF reading
confirms the observed return to floor height. The Tello's onboard sensors
do not independently verify its horizontal position.

```sh
.venv/bin/python -m real.tello.handover.scripted EXPORT.json SETTINGS.json --method velocity --fly --log FLIGHT.jsonl
```

During playback type `hold`, `land` or `emergency` and press Return.
Hold ends the script and hovers until landing or emergency. Ctrl-C during
playback requests landing. Emergency cuts motor power. Loss of state,
low battery or a height violation ends playback and requests landing.
If the link is lost, the laptop cannot guarantee delivery of a land command.

The log contains the actual commanded plan, its monotonic start time, SDK events
and raw state. Postflight review uses the embedded plan and start time after
checking that the supplied export matches. Hardware method selection and all
measured calibration values remain pending.

## Start solo flight in Tello Fly

Join the Tello Wi-Fi and choose **Fly solo out-and-back…** in Tello Fly while
the aircraft is grounded. If the manual controller has opened the UDP sockets,
the app offers to switch control. It closes the manual session, reopens with
the same settings, and asks for flight confirmation before sending commands.
Close any other app that owns UDP port 8890.

Select a copy of `settings.template.json` filled with your measured room
limits and calibration. The confirmation shows the full route. From the
surveyed origin facing room +X, the Tello takes off, establishes a height of
1.5 m, travels 0.5 m forward, returns and requests landing. The segment
speed is 0.25 m/s. Land and Emergency remain available during the sequence.
The player writes a timestamped JSONL log beside the settings file and checks
fresh floor-height telemetry after requesting landing. Verify the aircraft
visually. Hardware checks remain untested.
