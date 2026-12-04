# crazyflie

**Owner:** Ethan · **Tasks:** E0–E3 ([plan-tasks.md](../docs/plan-tasks.md))

Everything Crazyflie: Flow-deck calibration, the `QuadModel` (Goal → truth + estimate, fitted from cfsim and real logs), and the Crazyflie side of the bridge (self Track from the runner's logs, non-blocking target function, takeoff-frame transform).

**Public API** (`crazyflie/api.py` for code modules): `QuadModel` (torch, batched); `CrazyflieBridge`.

**May import:** `contracts`, `external/cfsim`.

MLP #2 stays unchanged in `external/cfsim`. Changes to Crazyflie internals are made in cfsim and the submodule pointer is bumped here.
