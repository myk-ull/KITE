# Fixed-wing design banks

The simulator selects a bank at the map datum's ISA density. The Blue Mountains datum is 471.31 m.
The flat map uses sea-level density. [Terrain manifest](../../sim/terrain/blue_mountains.json) · [Simulator spec](../../docs/plan-sim.md#6-the-fixed-wing-requirement-2)

| Map | Density (kg/m³) | Surrogate bank | Truth bank |
| --- | ---: | --- | --- |
| Blue Mountains | 1.1705 | `bank_v0.pt` | `bank_v0_truth.pt` |
| Flat | 1.225 | `bank_v0_sealevel.pt` | `bank_v0_sealevel_truth.pt` |

`aerodeck-9.1-9.3-sim-6.5` is the gate version. The surrogate bank applies geometry and the current trust
region. Both decks must pass continuation-based Tier 1, LQR, numerical validity, battery fit,
balance and the SIM §5 RK4 check. Tier 1 uses the three operating-envelope probes and a 30 s
closed-loop reference flight from each probe. Trim continuation can cross the 8 m/s aerodynamic
table floor. Coefficients clamp to that knot while dynamic pressure and propulsion use the actual
speed. Legacy step-response measurements are in
`diagnostics` and `truth_diagnostics`. [Gate specification](../../docs/plan-aerodeck.md#91-tier-1-envelope-v03-2026-12-05-replaces-the-trim-and-step-test-parts-of-tier-1) · [Measured counts and configuration](truth_check.md)

## Re-gate existing banks

From the repo root, install the extras with `uv sync --extra aero --extra data --extra dev` and
assemble the [deployed checkpoint](../../aerodeck/checkpoints/README.md). Keep the original file
as the `--regate-from` source and write the result to a separate path. Job M archived the original
local files under `runs/job-m/legacy-*`. They are also in commit `f79233d`. The re-gate walks the original
rows at their stored density and uses the active trust region, which permits conventional, tandem,
twin-fin and tailless layouts.

```sh
OMP_NUM_THREADS=4 uv run python -m fixedwing.bank.build --device cpu --rho 1.1705 \
  --batch-size 2048 --regate-from runs/job-m/legacy-bank_v0.pt --out runs/job-s/bank_v0.pt
uv run python -m fixedwing.bank.build --device cuda --rho 1.225 \
  --batch-size 4096 --regate-from runs/job-m/legacy-bank_v0_sealevel.pt --out runs/job-s/bank_v0_sealevel.pt
```

For a fresh candidate bank, omit `--regate-from`. The sampler draws the grammar seeds and local
and global proposals. It also tries geometry-checked perturbations around promising members of
each layout.

## Truth confirmation on aether

Job S uses `~/airleague-job-d` with the re-gated source banks and audit state in `runs/job-s`.
On aether the original candidates are `runs/job-d/bank_v0.pt` and `fixedwing/bank/bank_v0_sealevel.pt`
in that checkout. Both jobs share the existing `runs/aerodeck-truth-cache` directory. Cache entries
and locks are scoped to the schema and truth generator versions. Keep the cache when restarting.
Each density needs a separate `--work` directory and a new gate needs new audit shards.

```sh
cd ~/airleague-job-d
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
checkpoint="$HOME/cfsim-aerodeck/data/bulk1/deploy-all.pt"
nohup ~/aerodeck-venv/bin/python -m fixedwing.bank.truth --device cuda --workers 16 \
  --bank runs/job-s/bank_v0.pt --out runs/job-s/bank_v0_truth.pt --work runs/job-s/site-audit \
  --checkpoint "$checkpoint" --trust-region runs/job-m/trust_region.json \
  > runs/job-s/site-truth.log 2>&1 </dev/null &
nohup ~/aerodeck-venv/bin/python -m fixedwing.bank.truth --device cuda --workers 16 \
  --bank runs/job-s/bank_v0_sealevel.pt --out runs/job-s/bank_v0_sealevel_truth.pt --work runs/job-s/sea-audit \
  --checkpoint "$checkpoint" --trust-region runs/job-m/trust_region.json \
  > runs/job-s/sea-truth.log 2>&1 </dev/null &
```

Full confirmation shuffles each layout with seed 0 and checks them round-robin from the first
shard. Each completed shard records its source row indices and the measured diagnostics. The
publisher atomically replaces the current snapshot after every shard with retained rows.
`progress.json` records per-layout counts and stop reasons, and `full.json` marks completion.
Omit `--out` to check up to 50 deterministic sample rows per family. Give the sample-only workflow
its own work directory when a full run is in progress. Resume an interrupted audit with the same
source and work directory to reuse its completed shards.

From the Mac, download snapshots into a staging directory. Each remote snapshot is written by
atomic rename. Confirm its `truth.source_sha256` matches the source bank, its retained row count
exceeds the installed truth snapshot's, and the tables and gate flags align with `raw` before
moving it over the installed artifact on the same filesystem.

```sh
mkdir -p runs/job-s/pull
rsync -t 'aether:airleague-job-d/runs/job-s/bank_v0*.pt' runs/job-s/pull/
```

## Inspect a density

```sh
uv run python -m aerodeck.validate.profiles --device cpu --rho 1.1705 --fresh 32 \
  --checkpoint aerodeck/checkpoints/deploy-all.pt --out runs/job-m/profile-site
uv run python -m aerodeck.validate.confirm --bank fixedwing/bank/bank_v0.pt \
  --densities 1.1705 --workers 8 --out runs/job-m/site-selected.pt
```

The profile writes Parquet and Markdown. Confirmation writes a PyTorch artifact with per-density
envelope diagnostics and per-probe solver and flight results.

## Artifact fields

```python
bank = torch.load(path, map_location="cpu", weights_only=True)
raw = bank["raw"]
rho = bank["rho"]
```

`design_hash`, `layout_family`, each `gate_flags` tensor and each `diagnostics` tensor align with
`raw`. Envelope speeds `v_s`, `v_omin` and `v_omax` are in m/s. Stop codes are 0 for unevaluated,
1 for thrust, 2 for pitch control, 3 for attached flow, 4 for no equilibrium and 5 for the table edge.
Below-grid Reynolds clamping never produces a lower table-edge stop on the current axes.
An unknown speed is stored as NaN. `trim_solver_failed` and the flight and step fields align with
the three probes.

Truth snapshots also include `truth_gate_flags`, `truth_diagnostics`, `truth_trim_speed_m_s`,
`truth_generator_flags`, `truth_tier2_modes` and the regenerated `truth_tables`, all aligned with
`raw`. `rows_checked` includes rejected source designs. `complete` becomes true after every source
row has been audited. The truth bank embeds the flight tables for a partial or complete snapshot. The pool loader
needs to use the required gate fields listed above. The `truth` field stores the source digest and per-layout counts.

```sh
uv run python -m sim.bench --device cpu --demo --n 1 --bank fixedwing/bank/bank_v0_truth.pt
```
