# fwpilot

**Owner:** Michael · **Tasks:** S3b, P6 ([plan-tasks.md](../docs/plan-tasks.md))

The fixed-wing low level: `Goal` → control-surface deflections + throttle for any airframe. Per-airframe LQR baseline from the deck; an MLP trained to track Goals (imitating the LQR, then RL on tracking); frozen during self-play.

**Public API** (`fwpilot/api.py` for code modules): `FixedWingPilot.act(deck, state, goal) -> controls`.

**May import:** `contracts`, `aerodeck`.

Fallback if the MLP is not ready: the LQR itself.
