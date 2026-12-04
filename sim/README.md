# sim

**Owner:** Teammate B · **Tasks:** S1, S4 ([plan-tasks.md](../docs/plan-tasks.md))

The batched PyTorch game environment: fixed-wing 6-DOF through the aerodeck runtime and `fwpilot`; quad through `crazyflie`'s `QuadModel`; arena rules; outcome from truth only; rewards; anti-exploit monitors.

**Public API** (`sim/api.py` for code modules): `GameEnv(config, device)`: `reset()`, `step(goals)`.

**May import:** `contracts`, `aerodeck`, `fwpilot`, `sensing`, `codesign` (sampler), `crazyflie` (`QuadModel` only).

Throughput is measured here on both GPUs (task S1).
