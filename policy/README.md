# policy

**Owner:** Michael · **Tasks:** M2, P3, S3 ([plan-tasks.md](../docs/plan-tasks.md))

What decides. Used by `train/` and by the real drones, so sim and stage run the same code:
- **observations**: game state or real tracks → the brain's input tokens (one function, used in both places);
- **brains**: GRU and transformer with one interface, same architecture for both sides, 10 Hz, output `Goal`s;
- **teachers**: scripted experts with the same interface (quad lead pursuit; fixed-wing guidance), used for the imitation warm start, the anchor panel and the first real flight;
- the checkpoint format.

**Public API** (`policy/api.py`): `observe(...) -> tokens`; `Brain.act(tokens, memory) -> (goal, memory)`; teachers expose the same `act()`; `load` / `save`.

**May import:** `contracts`.
