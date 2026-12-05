# Demo rehearsal: Tello and Crazyflie together (Sat 5 Dec 2026)

Goal: fly a recorded sim game for real. The Tello flies the fixed-wing's path, the Crazyflie flies the quad's path,
both started at the same instant. **No contact on stage (decision S21):** every game ends where `contracts.proximity_guard`
first fires (predicted separation under 0.5 m); the Tello stays at or above 1.3 m and the Crazyflie at or below 1.0 m.

Safety before every flight, no exceptions: prop guards on both drones, one person holding each kill switch (Tello: `e` in
the player; Crazyflie: the runner's keyboard kill / Ctrl-C), geofence set, everyone outside the flight volume.

## Step 1. Tello alone (blocks everything else)
The player refuses to fly until `real/tello/alloy_hackathon_drone/room.json` has its measured values. Fly checks C1-C5
from that folder's README in order and fill the values as each one finishes:

| Check | Fills |
|---|---|
| C1 state stream | `stale_link_s` |
| C2 hover drift | `low_battery_pct`, `low_battery_reason` |
| C3 velocity units | `rc_m_per_s_per_stick`, `vgx/vgy/vgz_units_per_m` |
| C4 axis signs | `axis` |
| C5 command lag | `command_lag_s` |
| tape measure | `takeoff_mark_m`, `crazyflie_mark_m`, `ceiling_m`, `ceiling_clearance_m`, `clearance_reason` |

Then, from `real/tello/alloy_hackathon_drone/`:
```bash
python player.py --trajectory trajectories/flat-0-13-0.json --method A --dry-run
```
Fly it only when the dry run prints no OPEN items: add `--fly` (and try `--method B` too; keep the method that tracks the
path best). The stage paths are short (about 1-5 s, under 2 m): the fixed-wing's sim speed scales to 0.3-0.6 m/s.

## Step 2. Crazyflie alone (Ethan's runner)
Ethan's runner already flies a recorded path: `--targets file.json` with `[[t, [x, y, z]], ...]` in the Crazyflie's
takeoff frame (metres). The game exports (`trajectories/games/<game>/`) carry the quad's target stream; convert it with the
measured `crazyflie_mark_m` (the Crazyflie's takeoff point in the room). Dry-run first (no motors), then fly with his usual
room and margin flags.

## Step 3. Both together on one game
Needs a shared start: both programs take off, hold at their path start, and begin at one agreed wall-clock instant.
Neither tool has this yet (`--start-at <unix time>` in the Tello player and in Ethan's runner; owners' call). Fly one game
from `trajectories/games/`, check the paths end at the stage-guard cut, and practise the kill switches.

## Step 4. Live quad brain (if time allows)
The trained quad brain on the Crazyflie against the Tello's planned track (`TelloTrack` source `plan`), through
`contracts.goal_guard` and `contracts.proximity_guard` on every telemetry sample. Checkpoints come from the league run.
