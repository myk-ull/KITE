# aerodeck

**Owner:** Michael · **Tasks:** M3 ([plan-tasks.md](../docs/plan-tasks.md))

Design vector → complete aero deck for a fixed-wing airframe: surrogate ensemble, GPU runtime (`DeckBuilder`, forces and moments, trim, LQR, flyability labels), trust region, ground-truth generator. Spec: [docs/plan-aerodeck.md](../docs/plan-aerodeck.md); overnight results: [REPORT.md](REPORT.md).

**Public API** (`aerodeck/api.py` for code modules): `aerodeck.runtime.DeckBuilder`, `Deck`, `aerodeck.grammar`, `aerodeck.analytic.catalogue`.

**May import:** nothing in this repo.

Imported from `cfsim` branch `aerodeck/v0` at commit `af577e3`; the trust region and the all-layout ensemble (`runtime/trust.py`, `validate/trust_calibrate.py`, `trust_region.json`) synced from `bea177e`. aerodeck work continues here only. The deployed surrogate checkpoint is in git (`checkpoints/`, see its README); datasets and other checkpoints stay on aether (`~/cfsim-aerodeck/data`).

Reads reference data from `refs/` at the repo root (APC propeller performance files, anchor sources); also owned by Michael.
