# plan-tello.md: Tello handoff (set it up, fly it, make it report)

Owner: the Tello lane (one person, self-contained). Codex writes the code from this spec; the owner runs the
hardware tests and reports results here. Read with `plan-tasks.md` (decisions P1 scale, P2 height bands) and `plan-sim.md` §8 (frames).

## 1. What the Tello is for
The Tello flies a **scripted path** taken from a simulated fixed-wing flight, scaled down to the room, and
**reports where it is** so the Crazyflie can react to it. It is open loop: it never reacts to the Crazyflie.

It is the standard Ryze Tello (not EDU): no mission pads, no x/y position in its telemetry, and it cannot join
another Wi-Fi network. Everything below is designed around that.

## 2. The translation layer: where it lives and which way it goes

**It lives on the laptop. Nothing is sent to the Crazyflie except setpoints.** The Crazyflie never sees Tello
data: the cfsim runner already runs on the laptop, computes MLP #2's setpoints there at 100 Hz, and sends them over
the Crazyradio. So "Tello → Crazyflie" means "Tello → a shared room-frame message → the runner's target function".

Only one direction is needed. Crazyflie → Tello is not, because the Tello is scripted.

```mermaid
flowchart LR
  subgraph TL["Tello lane (this spec)"]
    TELLO["Tello"] -->|"UDP 8890 state"| LINK["tello_link.py<br/>state thread, laptop timestamps"]
    PLAN["trajectory file<br/>(room frame)"] --> CHOREO["choreo.py<br/>plan to Tello commands"]
    CHOREO -->|"UDP 8889 commands"| TELLO
    LINK --> TRACK["tello_track.py<br/>TelloTrack, room frame, 10 Hz"]
    PLAN --> TRACK
  end
  FR["frames.py (shared)<br/>Tello takeoff, room, Crazyflie takeoff"]
  TRACK --> FR
  subgraph CL["Crazyflie lane (Ethan)"]
    FOLLOW["follow rule or brain<br/>Track to Goal"] --> GUARD["goal_guard()<br/>speed, fence, height band"]
    GUARD --> CB["runner target callable<br/>(N, 6), Crazyflie takeoff frame"]
    CB --> RUN["cfsim runner + MLP #2<br/>100 Hz over Crazyradio"]
  end
  FR --> FOLLOW
```

**Boundary between the lanes: the `TelloTrack` message in the room frame (section 4).** The Tello lane delivers it;
the Crazyflie lane consumes it. Neither edits the other's files. `frames.py` and the message schema are shared
contracts (owner: Michael).

Facts the Crazyflie lane must respect (checked in the code):
- The runner's target is any callable `f(t, logs) -> (N, 3) or (N, 6)` in **each drone's own takeoff frame**
  (`deploy/runner.py`, top docstring).
- It is called inside the 100 Hz control loop (`deploy/runner.py:931`): it must only read the latest buffered
  Track (non-blocking) and extrapolate `pos += vel·dt` between Tello updates.
- Callable targets are not fence-checked (`deploy/runner.py:474`): `goal_guard()` must clamp them.
- MLP #2 scales target velocities above its trained `max_target_speed` (0.5 m/s) (`runtime/mlp.py`).

## 3. Setup (tonight / first thing)

**Hardware**
- Tello Boost Combo: 3 batteries + charging hub. Fit the prop guards.
- A textured mat or rug: the Tello holds position with a downward camera, like the Flow deck. One mat for both.
- Tape marks on the floor: the room origin and axes, the Tello's takeoff mark (with an arrow for its heading) and
  the Crazyflie's takeoff mark. Measure both marks from the origin to the centimetre; write them in
  `frames.py` config.

**Network**
- The Tello is its own Wi-Fi access point; the laptop joins its network and talks UDP: commands to port 8889,
  state arrives on port 8890 once SDK mode is entered with `command` ([SDK 2.0 guide][sdk2]).
- That laptop loses normal internet. Fix: a USB Wi-Fi adapter or ethernet for internet, or phone USB tethering.
  The Crazyradio is USB, so the Crazyflie is unaffected.
- **Run the Tello and the Crazyflie from the same laptop process.** One clock for both: no time sync problem.

**Software**
- Python, in the repo's `.venv`. Either raw UDP sockets or `djitellopy`; raw UDP is about 150 lines and leaves
  nothing hidden. Codex decides; the interface below is what matters.

## 4. What it must report: `TelloTrack`

Published at the Tello's state rate (expected ~10 Hz, measured in test T1) into a thread-safe latest-value
buffer, and logged.

| Field | Unit / frame | Meaning |
|---|---|---|
| `t` | s, laptop monotonic clock | when the state packet arrived |
| `pos[3]` | m, room frame | best position estimate |
| `vel[3]` | m/s, room frame | best velocity estimate |
| `yaw` | rad, room frame | from the state string, offset by the takeoff heading |
| `height_tof` | m | downward distance sensor (check against `h`) |
| `source` | `plan` / `deadreckon` / `camera` | where `pos` and `vel` came from |
| `plan_error` | m | dead-reckoned position minus plan position (a health signal) |
| `battery_pct` | % | |
| `flying`, `link_age_s`, `ok` | | state flags; `ok` false if the stream is stale or a check failed |

**Default `source` is `plan`**: the commanded trajectory, shifted by the measured lag. The standard Tello reports
velocity and height but not position, and its velocity field resolution is unknown (units are not stated in the
sources found; test T3 measures them), so dead reckoning is the check, not the answer. An overhead webcam with an
ArUco marker on each drone would give real positions for both; that is the upgrade path, not v0.

**Raw log per flight** (Parquet, same family as the Crazyflie logs so both go to Alloy): every state-packet field
with its arrival time, every command sent with its send time and reply, the plan, and every `TelloTrack`.

## 5. What it must do

| Function | Behaviour |
|---|---|
| Connect | send `command`, check the `ok` reply, read `sdk?` and `battery?` (log the SDK version) |
| Keep alive | the Tello lands by itself after about 15 s with no command (stated in an SDK copy; verify in T8). Send a harmless query every few seconds while idle |
| Preflight | battery above the threshold found in T2, state stream fresh, on its takeoff mark, heading matches the mark |
| Takeoff and climb | to the plan's start point, inside the Tello's height band (≥ 1.3 m room, plan-tasks P2) |
| Lead-in | from hover, accelerate onto the plan's starting velocity |
| Play | follow the trajectory file (section 6) |
| Hold | stop and hover on request or on a fault |
| Land | `land` on finish, on request, on low battery, on a stale state stream |
| Emergency | `emergency` stops the motors immediately and the drone falls. Last resort only, on a separate key |

## 6. Trajectory input

A file of `t, x, y, z, vx, vy, vz` in the room frame, produced from a simulated flight by `choreo.py`. The
conversion is game ÷ 50 in length, time unchanged (plan-tasks P1), plus a shift so the path starts at
the Tello's start point.

Two ways to fly it; test both (T5, T6) and keep the better one:
- **Segments**: `go x y z speed` and `curve`, which use the Tello's own position hold for each segment. More
  accurate, but it stops between segments.
- **Velocity stream**: `rc` velocity commands at ~20 Hz from the plan's velocity. Smooth, but drift is
  uncorrected.

Speeds are whatever the plan says. The Tello's command ranges (from its SDK) are the only limits.

## 7. Frames
- **Room frame** (shared with the Crazyflie, `deploy/safety.py` `RoomConfig`): x forward, y left, z up; origin
  at the taped room origin on the floor.
- **Tello takeoff frame**: the Tello sits on its mark facing room +x, so its frame is the room frame shifted by the
  mark's position. Its yaw reading at takeoff is the heading check.
- Axis signs are tested, not assumed (T4).

## 8. Safety
- Height bands keep the drones apart: Tello ≥ 1.3 m, Crazyflie ≤ 1.0 m (room). Nobody under the Tello.
- Prop guards on. One person on each kill key.
- The Tello must stay inside the room fence; `choreo.py` rejects any plan that leaves it.

## 9. Tests (the definition of done, in order)

| # | Test | Report |
|---|---|---|
| T1 | Connect; log the state stream for 60 s on the ground | real rate (Hz), all fields, SDK version |
| T2 | Hover 30 s over the mat at 1.3 m | drift in x, y, z (tape); battery % used per minute |
| T3 | Fly a straight line at constant `rc` command; measure distance on tape | `vgx` units and scale; dead-reckoning error |
| T4 | `go` +x, +y, +z and `cw` one at a time | axis and rotation signs vs the room frame |
| T5 | 2 m straight line at 0.36 m/s, both methods | position error vs the plan at the midpoint and the end; smoothness; video |
| T6 | A curved path from a real simulated flight, both methods | same as T5; pick the method |
| T7 | `TelloTrack` into a test consumer that plots it live | rate, lag between plan and measured motion |
| T8 | Stop sending commands while hovering | does it land, and after how long |
| T9 | With Ethan: the Crazyflie follows the `TelloTrack` at its own height band | integration check (gate G2 in `plan-tasks.md`) |

## 10. Unknowns this lane resolves
- State rate, `vgx` units, real command-to-motion lag (T1, T3, T7).
- Whether the Tello holds position at ≥ 1.3 m over the mat (T2).
- Which flying method tracks a curved plan best (T6).
- Whether the laptop keeps internet while on the Tello's Wi-Fi (setup).

[sdk2]: https://xcopter.com/download/Tello%20SDK%202.0%20User%20Guide.pdf
