# fixedwing

**Owner:** Michael · **Tasks:** S1 (plane), S3b, P6 ([plan-tasks.md](../docs/plan-tasks.md))

The plane. Batched 6-DOF rigid-body dynamics on the GPU that fly aerodeck's flight models (aero tables, powertrain, servo lag), and the low-level pilot that turns a `Goal` into control-surface deflections + throttle: per-airframe LQR baseline from the deck, then an MLP trained to track Goals, frozen during self-play.

**Public API** (`fixedwing/api.py`): `FixedWing(decks, device)`: `reset()`, `step(controls) -> state`; `Pilot.act(deck, state, goal) -> controls`.

**May import:** `contracts`, `aerodeck`.

Start from aerodeck's reference 6-DOF (`aerodeck/runtime/dynamics.py`, `sim.py`). Fallback if the MLP pilot is not ready: the LQR itself.
