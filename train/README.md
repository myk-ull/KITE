# train

**Owner:** Teammate B · **Tasks:** S5–S8, S7a, S7b, M4, 0.4 ([plan-tasks.md](../docs/plan-tasks.md))

All training: imitation warm start, the self-play league, evals, co-design of the airframes, running on the GPUs.

| Subfolder | Owner | What |
|---|---|---|
| `league/` | Teammate B | imitation warm start; self-play league (opponent pool, prioritised sampling, teachers kept permanently); checkpoint promotion; scenario export for choreography |
| `evals/` | Teammate B | anchor panel (fixed opponents, held-out airframes), async eval worker, the nines chart data |
| `codesign/` | Michael | airframe population over trusted, flyable designs; CMA-ES or MAP-Elites outer loop driven by league results; truth confirmation of winners |
| `ops/` | Teammate B | Antioch and aether setup and launch scripts, sync of checkpoints and evals to the laptops, `paths.md` (where data lives) |

**Public API** (`train/api.py`): command-line entry points.

**May import:** `contracts`, `sim`, `policy`, `fixedwing`, `quadcopter`, `aerodeck` (this is where training folds together).
