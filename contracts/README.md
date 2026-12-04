# contracts

**Owner:** Michael · **Tasks:** 0.2 ([plan-tasks.md](../docs/plan-tasks.md))

The shared language, nothing else: the `Track`, `Goal`, `Static` and `Outcome` messages; `frames` (room ↔ game ×50 in length, ×1 in time; each drone's takeoff frame); `goal_guard()` (speed cap, fence clamp); the run-log schema; `CONTRACT_VERSION`.

**Public API** (`contracts/api.py`): everything in it.

**May import:** nothing in this repo (numpy and torch only).

Changes need a pull request approved by all four owners and a `CONTRACT_VERSION` bump. Frozen first (gate G0, 11:30).
