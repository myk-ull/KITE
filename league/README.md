# league

**Owner:** Teammate B · **Tasks:** S5–S8, S7a, S7b ([plan-tasks.md](../docs/plan-tasks.md))

Training: imitation warm start, the self-play league (opponent pool, prioritised sampling, teachers kept permanently), the anchor panel, the async eval worker, checkpoint promotion, scenario export for choreography.

**Public API** (`league/api.py` for code modules): Command-line entry points.

**May import:** every training-side module (this is where they fold together).
