# Tello path player

The Tello flies a fixed-wing path from the simulator and publishes `TelloTrack` for the quad. It does not react to the quad. `library_drone` sends the UDP commands.

Nothing takes off unless the command includes `--fly`.

## Before a path flight

Fill `room.json` from the room and from checks C1–C5. Empty values are `OPEN`. A path flight stops until the blocking ones are filled. The program does not invent them.

| Key | Source |
|---|---|
| `takeoff_mark_m`, `crazyflie_mark_m` | Tape from the room origin, metres. Tell Michael and Ethan. |
| `ceiling_m`, `ceiling_clearance_m`, `clearance_reason` | Ceiling measurement and the clearance you choose, with the reason. |
| `low_battery_pct`, `low_battery_reason` | Check C2. |
| `stale_link_s` | Check C1. The age, in seconds, after which the stream counts as stopped. |
| `rc_m_per_s_per_stick` | Check C3. |
| `vgx_units_per_m`, `vgy_units_per_m`, `vgz_units_per_m` | Check C3. `plan_error` stays empty until all three are set. |
| `axis` | Check C4. See the example below. |
| `lead_in_s` | How long the Tello takes to reach the path speed. |
| `command_lag_s` | Check C5 or C8. Until then the plan position is not shifted. |
| `plan_error_limit_m` | After C6. Until then `plan_error` is recorded and does not clear `ok`. |

`axis` example, after you have measured it:

```json
"axis": {
  "go_x": "+x",
  "go_y": "+y",
  "go_z": "+z",
  "rc_forward": "+x",
  "rc_right": "-y",
  "rc_up": "+z",
  "yaw_sign": 1,
  "go_frame": "body",
  "cw": "right"
}
```

`go_frame` is `body` when a later `go +x` follows the nose, and `takeoff` when it stays on the takeoff arrow.

Run this folder with a Python that has `djitellopy` and `torch` (`contracts/frames.py` imports torch).

Keys during a flight: `h` hold, `l` land, `e` emergency. `e` is the only key that cuts the motors. The aircraft falls.

## Paths from the sim

The six starter JSON files are complete fixed-wing flights from the flat stage scenario. Their positions and
velocities are game ENU truth sampled at 10 Hz, with the actual terminal sample included. The index gives the
duration, room height and speed, simulated outcome, and method A segment preview for each file. [Path index](trajectories/README.md)

From this folder, check the steady reach `flat-0-59-0.json` with the installed player and current `room.json`.
The same command works for the other files by changing the trajectory name.

```powershell
python player.py --trajectory trajectories/flat-0-59-0.json --method A --dry-run
```

The measured ceiling, clearance, and axis map are OPEN. After those values are filled in, rerun the check on
the path you intend to use. The example axis map compiled the two steady reaches into one `go` segment each.
The close passes and longer turns passed the current file checks and failed that example segment preview.

## Checks

### C1. State stream

Run 2026-12-05 on the Mac (log `logs/20261205-1641_C1`, Tello on the ground, 60 s). The Tello answered `sdk?` with
`unknown command`, so it is a standard Tello on SDK 1.3 (not an EDU). Battery 81 %.

- 494 packets in 60 s, 8.47 packets each second. Gap between packets: median 0.102 s, 95th percentile 0.238 s,
  99th percentile 0.334 s, largest 0.528 s.
- Fields: pitch, roll, yaw, vgx, vgy, vgz, templ, temph, tof, h, bat, baro, time, agx, agy, agz.
- Example: `{'pitch': 0, 'roll': 0, 'yaw': 0, 'vgx': 0, 'vgy': 0, 'vgz': 0, 'templ': 78, 'temph': 81, 'tof': 10,
  'h': 0, 'bat': 81, 'baro': -1.6, 'time': 0, 'agx': 1.0, 'agy': 1.0, 'agz': -999.0}`
- `stale_link_s` = 1.0 s: about twice the largest gap seen (0.528 s), so a normal gap never lands the Tello, and a
  stopped stream lands it within 1 s. Revisit if gaps in flight are longer than on the ground.

```powershell
python checks/c1_state.py --fly
```

Record the packet rate, the field names, and one example in this section.

### C2. Hover drift

Not flown yet.

```powershell
python checks/c2_hover.py --fly
```

Record the tape drift in x, y, and z, the battery at the start and the end, and the percent used each minute. Set `low_battery_pct` from that, and write the reason here.

### C3. Velocity units

Not flown yet. You choose the stick and the duration.

```powershell
python checks/c3_velocity.py --fly --stick 40 --seconds 2
```

Record the `vgx` unit and scale, and `rc_m_per_s_per_stick`.

### C4. Axis signs

Not flown yet. You choose the distance, the speed, and the angle inside the SDK ranges.

```powershell
python checks/c4_axes.py --fly --axis x --cm 40 --speed 20
python checks/c4_axes.py --fly --axis y --cm 40 --speed 20
python checks/c4_axes.py --fly --axis z --cm 30 --speed 20
python checks/c4_axes.py --fly --axis cw --degrees 20
python checks/c4_axes.py --fly --axis frame --cm 40 --degrees 90 --speed 20
```

The frame check uses a large turn so the nose is not on the takeoff arrow. Record whether `go +x` then follows the nose (`body`) or the arrow (`takeoff`).

Write the conversion from Tello axes to room axes here.

### C5. Command lag

Not flown yet. Film the Tello and the laptop together.

```powershell
python checks/c5_lag.py --fly --cm 40 --speed 20
```

Record the lag from the video. The script also prints the time until a speed field changes. Put the video lag in `command_lag_s`.

### C6. Straight path

Not flown yet.

```powershell
python checks/c6_straight.py --method A
python checks/c6_straight.py --method A --fly
python checks/c6_straight.py --method B --fly
```

The line is 2 m at 0.36 m/s and 1.3 m. It starts at the takeoff mark and uses the first of +x, -x, +y, -y that stays inside the room fence (`RoomConfig`, ±1.7 m). Record the position error at the middle and at the end, and which method is smoother.

### C7. Curved path

Not flown yet. Use a file from the [sim path index](trajectories/README.md).

```powershell
python checks/c7_curve.py --trajectory PATH --method A
python checks/c7_curve.py --trajectory PATH --method A --fly
python checks/c7_curve.py --trajectory PATH --method B --fly
```

If a check fails, the file is not changed. Send the file and the failed check to the simulator owner. Record the errors and the method you select, with the reason.

### C8. TelloTrack and command loss

Not flown yet.

```powershell
python checks/c8_track.py --trajectory PATH --method A --fly --plot
python checks/c8_track.py --silence-only --fly
```

Record the lag between the plan position and the motion, and what the Tello does after commands stop, including the number of seconds.

### C9. Joint check

Not flown yet. Run the path in this process. Ethan reads the latest track without waiting:

```python
import api
message = api.latest.get()
```

`message` is `None` or a `TelloTrack`. `ok` is false when the stream is old, the axis map is missing, the height is below 1.3 m, the battery is below the limit, or `plan_error` is past the limit you set. The quad stays at 1.0 m or lower. This is gate G2.

## Final flight

```powershell
python player.py --trajectory PATH --method A --check demo
python player.py --trajectory PATH --method A --check demo --fly
```

Use the method selected in C7. Do three rehearsals. Keep one full battery for the demonstration.

## Logs

Each flight writes one file in `logs/`. The name is the date, the time, the check, and the method, for example `20261205-1430_C6_methodA`. Each line is JSON with the laptop monotonic time: state packets, commands and replies, the converted path, and every `TelloTrack`.
