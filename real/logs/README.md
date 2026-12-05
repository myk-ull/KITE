# Real flight logs (Crazyflie)

One folder per day; each day's README lists every flight and what happened. All real flights so far are one
Crazyflie 2.1 + Flow deck v2 flown from `external/cfsim` (`deploy/fly.py` or mission control `ui.server`), with
the estimate in the **takeoff frame** (origin = takeoff mark, x = forward, y = left, z = up, metres). There is no
ground truth: positions are what the drone believes; hand-measured landing spots are in the READMEs.

Each flight folder:
- `meta.json`: settings (command line in `argv`), preflight checks, runner events (takeoff, handover, safety
  landings, link warnings), phase times, stats.
- `flight.npz`: raw arrays (numpy). The source of truth.
- `flight.csv`: the 100 Hz control loop, one row per step (same data as `flight.npz`, drone 0):
  - `t_s` (from the first step) and `phase`: hl_takeoff → policy → hl_land → landed (or stopped / estopped / lost).
  - `est_x … est_z` [m], `est_vx … est_vz` [m/s]: the Kalman estimate.
  - `est_roll_deg`, `est_pitch_deg`, `est_yaw_deg`: attitude. Pitch is nose-up positive (cflib legacy sign).
  - `est_gyro_*_dps`: body rates. `est_vbat` [V].
  - `target_x/y/z` [m], `target_vx/vy/vz` [m/s]: the marker the policy chased (empty outside the policy phase).
  - `cmd_*`: the setpoint sent (roll, pitch [deg], yaw rate [deg/s], thrust 0–65535).
  - `telemetry_age_s`: how old the newest telemetry was at that step (the safety layer lands above 0.1 s).
- `telemetry.csv` (flights with `--log-flow`, i.e. most): every telemetry packet as received, the same estimate
  columns plus the Flow deck's raw values: `motion_squal` (surface quality), `motion_shutter`,
  `motion_deltaX/Y` (raw optical-flow counts), `range_zrange` [mm, ToF height], `pm_state`, `supervisor_info`.

Tracking error = distance between `est_x/y` and `target_x/y` in the `policy` phase.
