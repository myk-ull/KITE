# Real Crazyflie flights, 2026-12-04 (first flights)

Same layout as `../2026-12-05/` (raw `flight.npz` + `meta.json`, plus `flight.csv` / `telemetry.csv`; columns in
`../README.md`). One Crazyflie 2.1 + Flow deck v2, fence `--room -1.5 1.5 -1.5 1.5 2.0 --margin 0.5`. All positions
are the drone's own estimate (no mocap).

| Folder | Policy | What happened |
|---|---|---|
| `20261204-201423_expert_hover` | expert | `deploy/fly.py` hover at 0.3 m for 5 s: first flight, OK |
| `20261204-210749_expert_hover` | expert | same, OK |
| `20261204-215039_calib_C4_h1.0` | – | `calib/run.py C4`: refused, Kalman estimator did not converge (no samples) |
| `20261204-215454_calib_C4_h1.0` | expert | `calib/run.py C4` at 1.0 m, 71 s: the calibration flight |
| `20261204-223454_ui_student` | MLP #1 (point-to-point) | mission control, Point & Go up to 1.2 m |
| `20261204-224529_ui_student` | MLP #1 | Point & Go, short |
| `20261204-224921_ui_student` | MLP #1 | Point & Go, up to 1.2 m, ~0.9 m sideways |
| `20261204-225220_ui_student` | MLP #1 | Point & Go at ~0.5 m |

Dry runs (no radio traffic to the motors) are not included.
