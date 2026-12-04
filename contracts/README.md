# contracts

**Owner:** Michael · **Tasks:** 0.2, M1 ([plan-tasks.md](../docs/plan-tasks.md))

The only shared language between lanes: the `Track`, `Goal`, `Static`, `Token` and `Outcome` messages; `frames` (room ↔ game ×50, each drone's takeoff frame); `goal_guard()`; the run-log schema; `CONTRACT_VERSION`.

**Public API** (`contracts/api.py` for code modules): Everything in it is public.

**May import:** nothing in this repo (numpy and torch only).

Changes need a pull request approved by all four owners, and a `CONTRACT_VERSION` bump. Every other module codes against this, so it is frozen first (gate G0, 11:30).
