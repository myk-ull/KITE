# quadcopter

**Owner** Ethan

`QuadModel.reset(mask, start_pos, start_vel, rng)` and `QuadModel.step(target)` return a `QuadOut` with batched
truth, estimate, and status. The target layout is `[x, y, z, vx, vy, vz]`. Every model input and output uses room
metres and seconds. The simulator uses `contracts.frames` for the game conversion.

`StubQuad` runs the TrackingExpert velocity law at 100 Hz and applies a first-order velocity response. The
estimate integrates scaled velocity with an independent horizontal offset at reset. The dynamics are PyTorch.
The default velocity lag is provisional pending the TrackingExpert measurement described in plan-sim §7.3.
