# Fixed-wing design bank

The Blue Mountains build for `bank_v0.pt` targets **1.1705 kg/m³**, the rounded ISA density at the shipped
datum of **471.31 m**. `bank_v0_sealevel.pt` is built at **1.225 kg/m³** for flat terrain. The simulator prefers
`bank_v0_truth.pt` and `bank_v0_sealevel_truth.pt` for their respective terrains when those files are available.
See the [terrain manifest](../../sim/terrain/blue_mountains.json), [SIM §6](../../docs/plan-sim.md#6-the-fixed-wing-requirement-2),
and [truth audit](truth_check.md).

## Surrogate banks

The builder draws the grammar seed bank and samples batches from the local and global phases. It also uses
geometry-checked local perturbations around promising rows from each layout. Every accepted row passes
calibrated surrogate trust, Tier 1 with the closed-loop step test, LQR, numerical validity, battery fit,
balance, and the SIM §5 RK4 criterion `max(abs(eigenvalues)) * 0.01 <= 2.785`.

Run from the repo root after `uv sync --extra aero --extra data --extra dev` and
[checkpoint assembly](../../aerodeck/checkpoints/README.md).

```bash
uv run python -m fixedwing.bank.build --device cuda --rho 1.1705 --out fixedwing/bank/bank_v0.pt
uv run python -m fixedwing.bank.build --device cuda --rho 1.225 --out fixedwing/bank/bank_v0_sealevel.pt
uv run python -m fixedwing.bank.build --device cuda --rho 1.1705 --out fixedwing/bank/bank_v0.pt \
  --fill-layouts-from fixedwing/bank/bank_v0_sealevel.pt
```

The sampling budget is 600 seconds per density, checked between rounds. The optional pass for a missing layout
re-gates donor designs at the receiving bank's density. Each file stores the sampling budget, realized
counts, gate rates, input digests and ordered raw design fields.

<!-- bank-truth-counts-start -->
The Blue Mountains rebuild is running on aether. The retained sea-level bank has 41,517 rows.
<!-- bank-truth-counts-end -->

## Truth confirmation

On aether, use `PYTHONPATH="$PWD" ~/aerodeck-venv/bin/python` in place of `uv run python` and append
`--checkpoint "$HOME/cfsim-aerodeck/data/bulk1/deploy-all.pt"` to the build and truth commands. Set one BLAS
thread per truth worker before starting the job.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run python -m fixedwing.bank.truth --device cuda --workers 32 \
  --bank fixedwing/bank/bank_v0.pt --out fixedwing/bank/bank_v0_truth.pt --work runs/bank-truth/site
uv run python -m fixedwing.bank.truth --device cuda --workers 32 \
  --bank fixedwing/bank/bank_v0_sealevel.pt --out fixedwing/bank/bank_v0_sealevel_truth.pt --work runs/bank-truth/sea
```

Each command runs its deterministic family sample first and writes `sample.json` in the work directory.
Omit `--out` to run just that sample. A full run regenerates every design and applies the same flight gate to
the generated deck at the bank's density. The surrogate bank supplies the trust decision. Repeat the same
command and work directory to resume from completed audit shards. The final artifact includes only rows
that passed both gates. The work directory retains per-row results for accepted and rejected designs and
`full.json` with family totals.

## Artifact fields

```python
bank = torch.load(path, map_location="cpu", weights_only=True)
raw = bank["raw"]  # Float32 CPU tensor of shape (N, len(RAW_FIELDS)).
rho = bank["rho"]  # kg/m³ at construction and gating.
```

`design_hash`, `layout_family` and the Boolean tensors in `gate_flags` align with the raw rows.
Truth artifacts also include aligned `truth_gate_flags`, `truth_generator_flags`, and
`truth_trim_speed_m_s`. Each array in `truth_tier2_modes` maps those trim speeds to a MIL-F-8785C
Class I, Category B level. It includes overall, short-period, Dutch-roll, roll, spiral, and coupled
roll-spiral levels. A level of 0 means unavailable or outside Levels 1–3. The source bank digest and
truth family totals are under `truth`. The `summary` field describes the source sampler. The sim rebuilds
the surrogate flight decks for the retained designs on startup.

```bash
uv run python -m sim.bench --device cuda --demo --n 1
uv run python -m sim.bench --device cuda --demo --n 1 --flat
```
