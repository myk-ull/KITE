# live

**Owner:** Ethan · **Tasks:** E5, E6 ([plan-tasks.md](../docs/plan-tasks.md))

The stage process: both drones and the brain in one process on one clock; kill switches; brain in its own thread; replays the Tello script; logs everything.

**Public API** (`live/api.py` for code modules): Command-line entry point.

**May import:** `contracts`, `sensing`, `brain`, `teachers`, `crazyflie`, `tello`, `datalog`.
