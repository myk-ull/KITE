# aerodeck

**Owner:** Michael · **Tasks:** M3 ([plan-tasks.md](../docs/plan-tasks.md))

Design vector → complete aero deck for a fixed-wing airframe: surrogate ensemble, GPU runtime (`DeckBuilder`, forces and moments, trim, LQR, flyability labels), trust region, ground-truth generator. Spec: [docs/plan-aerodeck.md](../docs/plan-aerodeck.md); overnight results: [REPORT.md](REPORT.md).

**Public API** (`aerodeck/api.py` for code modules): `aerodeck.runtime.DeckBuilder`, `Deck`, `aerodeck.grammar`, `aerodeck.analytic.catalogue`.

**May import:** nothing in this repo.

Imported from `cfsim` branch `aerodeck/v0` at commit `af577e3`. The trust-region work still uncommitted in `cfsim` (`runtime/trust.py` and friends) is **not** included: sync it once, then aerodeck work continues here only. Datasets and checkpoints stay on aether (`~/cfsim-aerodeck/data`), never in git.

Reads reference data from `refs/` at the repo root (APC propeller performance files, anchor sources); also owned by Michael.
