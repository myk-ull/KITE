# fixedwing

**Owner** Michael

`fixedwing.api` exposes `DeckPool`, `DeckSlots`, `FixedWing`, `Pilot`, and `LQRPilot`. The pool registers
raw aerodeck design rows and runs the calibrated trust, Tier 1, LQR, battery fit, balance, validity, and RK4
gates at the supplied site density. Pool rows are stable after registration. `DeckSlots` updates the
per-environment flight buffers in place and keeps the aerodynamic axes shared.

The simulator supplies the terrain and ISA density callbacks to `FixedWing`. Flight uses aerodeck's quaternion
RK4 and retains its body-forward/right/down state. Position and velocity outputs are ENU. The quaternion is
`wxyz` and maps body coordinates to ENU. The pilot consumes game-frame Goals and returns the six aerodeck surface
channels in radians followed by throttle.

Load the offline [design bank](bank/README.md) with `DeckPool.load()`. At sea level the loader prefers the
sea-level bank when using the default path. When the bank is unavailable, it passes the portable
[validation-profile proposal](proposal_v0.json) through `sample_trusted` and re-runs the same flight gates.
That proposal is a single design for bring-up. Both ordinary registration and the truth-table replay hook use
the same gate list.

This package imports aerodeck and can consume contracts. The pilot's provisional guidance time constants and the
startup deck-build batch size live in `fixedwing/config.py`.
