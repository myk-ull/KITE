# Fixed-wing design bank

The Blue Mountains build for `bank_v0.pt` targets **1.1705 kg/m³**, the rounded ISA density at the shipped
datum of **471.31 m**. `bank_v0_sealevel.pt` is built at **1.225 kg/m³** for flat terrain. By default the
simulator loads `bank_v0_truth.pt` for Blue Mountains and `bank_v0_sealevel_truth.pt` for flat terrain.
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
| Layout | Blue Mountains | Sea level |
| --- | ---: | ---: |
| canard | 523 | 547 |
| conventional | 2,744 | 9,145 |
| tailless | 5,023 | 8,499 |
| tandem | 550 | 7,966 |
| twin-fin | 1,172 | 4,151 |
| v-tail | 6,967 | 11,209 |
| **Total** | **16,979** | **41,517** |
<!-- bank-truth-counts-end -->

## Truth confirmation

On aether, use `PYTHONPATH="$PWD" ~/aerodeck-venv/bin/python` in place of `uv run python` and append
`--checkpoint "$HOME/cfsim-aerodeck/data/bulk1/deploy-all.pt"` to the build and truth commands. Set one BLAS
thread per truth worker before starting the job.

Truth confirmation uses the trust-region JSON from the source bank's build. The shipped Job D
source banks and the running aether job use the earlier all-layout region. The commands below
extract that version from git. For a fresh bank built with the current region, omit
`--trust-region` to use the current file.

```bash
mkdir -p runs/bank-truth
git show b43b0a9:aerodeck/validate/reports/production_v2/trust_region.json > runs/bank-truth/job-d-trust.json
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run python -m fixedwing.bank.truth --device cuda --workers 32 \
  --bank fixedwing/bank/bank_v0.pt --out fixedwing/bank/bank_v0_truth.pt --work runs/bank-truth/site \
  --trust-region runs/bank-truth/job-d-trust.json --defer-layout canard --defer-layout v-tail
uv run python -m fixedwing.bank.truth --device cuda --workers 32 \
  --bank fixedwing/bank/bank_v0_sealevel.pt --out fixedwing/bank/bank_v0_sealevel_truth.pt --work runs/bank-truth/sea \
  --trust-region runs/bank-truth/job-d-trust.json
```

Each command runs its deterministic family sample first and writes `sample.json` in the work directory.
Omit `--out` to run just that sample. Full confirmation shuffles each layout with seed 0 by default and
visits the layouts round-robin, skipping rows already checked. Each `--defer-layout` moves that layout's
remaining designs to a second round-robin pass. The site run defers canard and V-tail based on the
[site and sea-level audits](truth_check.md#family-audit).

Each design is regenerated and checked at the bank's density. The surrogate bank supplies the trust
decision. The command reuses completed shards from the same work directory, including Job D's shards.
It publishes the first nonempty joint bank and atomically replaces it after each subsequent shard
(256 checked designs by default). The per-row audit includes rejections, and `full.json` records
family totals once every row has been checked.

The active site run on aether uses `~/airleague-job-d/runs/job-d/site-audit` and
`--defer-layout canard --defer-layout v-tail`. From the repo root, pull its latest published snapshot
and matching source bank with:

```bash
rsync -t aether:airleague-job-d/runs/job-d/bank_v0_truth.pt fixedwing/bank/bank_v0_truth.pt
rsync --checksum aether:airleague-job-d/runs/job-d/bank_v0.pt fixedwing/bank/bank_v0.pt
```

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
truth family totals are under `truth`. The `summary` field describes the source sampler.
`rows_checked` counts all audited source rows, including failures. `complete` becomes true after every
source row has been audited. The sim reads the retained raw rows from either a partial or a complete
artifact. The [current loader](../README.md) restores regenerated tables in an offline subprocess
on a cache miss and rechecks the rows using the active trust region and geometry rules.

```bash
uv run python -m sim.bench --device cpu --demo --n 1 --bank fixedwing/bank/bank_v0_truth.pt
```
