# sensing

**Owner:** Teammate B · **Tasks:** S2 ([plan-tasks.md](../docs/plan-tasks.md))

What each brain is allowed to know: radar corruption (noise, latency, dropouts, jamming) and Track history → `Token`s. The same code runs in the sim and on stage.

**Public API** (`sensing/api.py` for code modules): `Radar.observe(...)`, `build_tokens(...)`.

**May import:** `contracts`.
