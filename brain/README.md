# brain

**Owner:** Michael · **Tasks:** M2, P3 ([plan-tasks.md](../docs/plan-tasks.md))

The 10 Hz policy both sides use: consumes `Token` sequences, outputs `Goal`s. GRU and transformer variants with one interface; checkpoint format.

**Public API** (`brain/api.py` for code modules): `Brain(config).act(tokens, memory) -> (goal, memory)`; `load` / `save`.

**May import:** `contracts`.

Teachers live in `teachers/`; training loops live in `league/`.
