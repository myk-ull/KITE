# codesign

**Owner:** Michael · **Tasks:** M4, P5 ([plan-tasks.md](../docs/plan-tasks.md))

The fixed-wing design distribution over trusted, tier-1 airframes and the outer loop (CMA-ES or MAP-Elites) that moves it using league results; truth confirmation of winners.

**Public API** (`codesign/api.py` for code modules): `DesignSampler.sample(n) -> design vectors`; `DesignSampler.update(results)`.

**May import:** `contracts`, `aerodeck`.
