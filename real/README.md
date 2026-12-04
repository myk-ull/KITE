# real

**Owner:** Ethan (except `tello/`) · **Tasks:** E0–E6, T0–T11 ([plan-tasks.md](../docs/plan-tasks.md))

The hardware: everything that touches a real drone.

| Subfolder | Owner | What |
|---|---|---|
| `crazyflie/` | Ethan | Flow-deck calibration; the Crazyflie bridge (self Track from the runner's logs, non-blocking target function, takeoff-frame transform, `goal_guard()`); wraps `external/cfsim` (MLP #2 unchanged) |
| `tello/` | Teammate A | UDP link, `TelloTrack`, choreography (trajectory file → Tello commands), hardware tests. Spec: [docs/plan-tello.md](../docs/plan-tello.md) |
| `live/` | Ethan | the stage process: both drones and the brain in one process on one clock; kill switches; brain in its own thread |
| `logs/` | Ethan | one log format for sim and real runs (schema in `contracts/`); Parquet export; Alloy upload |

**May import:** `contracts`, `policy`, `external/cfsim`.
