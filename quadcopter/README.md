# quadcopter

**Owner:** Ethan · **Tasks:** E2 ([plan-tasks.md](../docs/plan-tasks.md))

The quad in the sim: a batched model of how the real Crazyflie + MLP #2 + Flow deck responds to a `Goal`. Outputs both the true position and the drone's own estimate (truth plus its scale and drift error), so the sim sees what the real drone would. Scaled to the game frame (×50 in length, ×1 in time, P1).

**Public API** (`quadcopter/api.py`): `QuadModel(params, device)`: `reset()`, `step(goal) -> (truth, estimate)`.

**May import:** `contracts`.

Step 1: a stub (first-order lag + constant estimate error) so `sim/` is never blocked. Step 2: fitted from cfsim rollouts of MLP #2 (`external/cfsim`, offline only), then checked against real flight logs.
