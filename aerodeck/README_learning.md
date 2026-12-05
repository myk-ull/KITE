# Aero-deck learning and runtime

Run the modules from the repository root. Use `.venv/bin/python` on the Mac and
`~/aerodeck-venv/bin/python` on aether. Every command below has a `--help`.
The benchmark and test commands assume the checkout has been synced to
`~/cfsim-aerodeck` using the supplied rsync exclusions.

## Bulk1 production run on aether

Stage the completed shards just before training. The native files are linked
and the inbox tables are promoted to float32 once. The two generator snapshots
have different code hashes. Staging validates each shard against its own
manifest and carries its hash into the index. Refreshing the stage also refreshes
the index, so finish staging before launching any consumer. Add
`--require-complete` when all 90,112 planned rows are required.
Set `AERODECK_GIT_COMMIT` to the source checkout's `git rev-parse HEAD` if
the synced checkout lacks Git metadata.

```sh
cd ~/cfsim-aerodeck
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TRITON_CACHE_DIR="$PWD/data/aerodeck-triton"
AERODECK_PY=~/aerodeck-venv/bin/python
AERODECK_RUN=data/bulk1
AERODECK_CKPT="$AERODECK_RUN/production.pt"
AERODECK_REPORTS=aerodeck/validate/reports

"$AERODECK_PY" -m aerodeck.dataset.stage --run bulk1 \
  --source ~/aerodeck-snap1/data/bulk1 --inbox data/inbox-mac --allow-mixed-code-hashes
"$AERODECK_PY" -m aerodeck.surrogate.train --data "$AERODECK_RUN" \
  --output "$AERODECK_CKPT" --device cuda --recipe production
"$AERODECK_PY" -m aerodeck.validate.acceptance --data "$AERODECK_RUN" \
  --checkpoint "$AERODECK_CKPT" --device cuda --closed-loop-designs 0 \
  --output "$AERODECK_REPORTS/acceptance.md"
AERODECK_RAW=$(find "$AERODECK_RUN" -maxdepth 1 -name 'shard_*.npz' | sort | head -n 1)
"$AERODECK_PY" -m aerodeck.runtime --checkpoint "$AERODECK_CKPT" \
  --raw "$AERODECK_RAW" --device cuda --limit 16 --with-controller --step-test
"$AERODECK_PY" -m aerodeck.validate.perf --checkpoint "$AERODECK_CKPT" \
  --device cuda --batch-size 4096 --phase global --output "$AERODECK_REPORTS/perf.md"
for AERODECK_SPLIT in test_random test_canard test_corner; do
  "$AERODECK_PY" -m aerodeck.validate.closed_loop --data "$AERODECK_RUN" \
    --checkpoint "$AERODECK_CKPT" --device cuda --split "$AERODECK_SPLIT" --designs 128 --limit 8 \
    --output "$AERODECK_REPORTS/closed_loop_${AERODECK_SPLIT}.md"
done
```

The production recipe uses five width-256, depth-3 fixed-grid members, batch
size 256 and AdamW with a cosine schedule starting at 0.0015. Each member
can train for up to 112 epochs. The 40-minute fit budget leaves time to load
the data and write the checkpoint. The CUDA table cache is optional when
device memory is tight. The model predicts the local lift and pitching moment
slopes directly and gives local stability and control responses additional
weight. Table fidelity remains part of the objective.

## Train and inspect

After M1 has scanned the O7 shards into `index.parquet`, point the trainer at
the original run directory. It loads the tables into host memory and uses the
Parquet hash and layout columns for splits. Several `--data` directories can
be combined when they describe the same study.

```sh
AERODECK_PY=~/aerodeck-venv/bin/python
AERODECK_RUN=data/your-run
AERODECK_CKPT="$AERODECK_RUN/grid.pt"

"$AERODECK_PY" -m aerodeck.surrogate.train --data "$AERODECK_RUN" \
  --output "$AERODECK_CKPT" --device cuda
"$AERODECK_PY" -m aerodeck.surrogate.train --data "$AERODECK_RUN" \
  --output "$AERODECK_RUN/field.pt" --device cuda --kind field
"$AERODECK_PY" -m aerodeck.runtime --checkpoint "$AERODECK_CKPT" \
  --device cuda --with-controller --step-test
```

The default run trains five fixed-grid models for up to 30 epochs each. The
70-minute optimization budget includes validation and is divided across
members. Read the checkpoint history for completed epochs and the exact split
hashes. The field ablation trains one member. Its `AeroModel.query` method
accepts shared arbitrary coordinates in radians, m/s and normalized deflection.

By default all canards are held out. The geometry corner uses the high-span quartile and
low-root-chord half of the declared grammar bounds. Designs outside those two
regions go into stable hash-based 80/10/10 train, validation and random-test
splits. Nonfinite and duplicate rows are counted at load time. Finite rows with
generator sanity flags remain in the dataset. OOD combines the validation 95th
percentile of normalized model spread and approximate five-neighbor distance
to up to 4,096 training geometries stored in the checkpoint.

## RL trust region

The deployment split applies the same stable 80/10/10 buckets to every layout,
including canards and the former geometry corner. The checkpoint records the
hashes for validation and random holdout. Calibration uses two disjoint
partitions of the random holdout to select and audit the region.

```sh
cd ~/cfsim-aerodeck
AERODECK_PY=~/aerodeck-venv/bin/python
AERODECK_OUTPUT=aerodeck/validate/reports/production_v2

"$AERODECK_PY" -m aerodeck.surrogate.train --data data/bulk1 --device cuda \
  --recipe production --split-policy all-layouts --output data/bulk1/deploy-all.pt
"$AERODECK_PY" -m aerodeck.validate.trust_calibrate --data data/bulk1 --device cuda \
  --checkpoint data/bulk1/deploy-all.pt --output data/bulk1/trust_region.json \
  --report "$AERODECK_OUTPUT/trust_region.md" --repo-json "$AERODECK_OUTPUT/trust_region.json"
```

Review the fitting and audit results before using an artifact for RL. A JSON
with either `fit_bars_met` or `audit_bars_met` false describes an exploratory
region. The report includes fresh-Sobol coverage and the fraction of
truth Tier 1 passes that survives the gate.

```python
from aerodeck.runtime import DeckBuilder, TrustRegion

region = TrustRegion.from_json("data/bulk1/trust_region.json")
builder = DeckBuilder("data/bulk1/deploy-all.pt", device="cuda", trust_region=region)

deck = builder.build(raw_designs)
trusted = deck.trusted                      # (N,) CUDA bool
failed_authority = ~deck.trust_flags["control_authority"]

# draw_candidates(count) returns a fresh, geometrically valid (count, D) batch.
# Select the batch and attempt budgets for your reset distribution.
reset = builder.sample_trusted(draw_candidates, batch_size,
                               max_attempts=reset_attempts,
                               proposal_batch_size=proposal_batch_size)
deck = builder.build(reset.raw, with_controller=True)
assert deck.trusted.all().item()
```

The gate checks raw-field bounds, layout, present pitch and yaw control power
at the three table speeds, the existing ensemble OOD flag and the calibrated
spread cutoff. The sampler evaluates the gate in batches and builds complete
decks once the reset rows have been chosen. If the budget runs out it raises
`TrustSamplingError` with the number of slots filled. An explicit
`fallback(count)` can supply the remainder. It emits a warning and marks each
replacement in `reset.used_fallback`. The caller owns the suitability of
fallback designs. With no region configured, predicted and truth decks expose
an all-false `trusted` tensor and empty `trust_flags`.

## Simulation API

```python
from aerodeck.runtime import Controls, DeckBuilder, FlightState

builder = DeckBuilder(checkpoint, device="cuda")
deck = builder.build(raw, with_controller=True, with_step_test=True)
force, moment = deck.forces_moments(
    FlightState(velocity_body, angular_rate_body, rho, alpha_dot),
    Controls(surface_deflections_rad, throttle),
)
clamped = deck.out_of_grid
```

The force and CG moment use forward-right-down body axes. `FlightState` takes
airspeed and angular rate in body axes, density in kg/m³ and optional
`alpha_dot` in rad/s. The mapping form also accepts `V`, `alpha`, `beta` and
`rates`. Controls take the six hardware channel commands in schema order and
throttle in the powertrain grid's units. The runtime exposes the latest
per-environment clamp, uncertainty, numerical validity and catalogue flags.
The `part_data_ok` flag identifies missing catalogue mass values.
Request `table_std=True` for per-coefficient spread arrays.

`deck.trim`, `A`, `B`, optional `K`, eigenvalues and labels carry a trim-speed
axis. The local state order is `u, v, w, p, q, r, phi, theta`. Control columns
are the six channels followed by throttle. Roll, pitch and yaw are integrated
with a quaternion in the reference simulation. Gains and trim use SI units.

`tier1_evaluated` indicates whether the tier-1 result is available. The
default fast reset computes linear eligibility. `with_step_test=True` runs the
nonlinear step test for eligible designs. Supplying diagnostic `trim_speeds`
does not establish full-envelope coverage. A level-speed root above the
available domain has a lower bound and a censored flag. Stall margin and the
envelope estimates use the neutral-control polar, and trim checks the chosen
speed points against the full deck. Servo response lag stays missing when the
catalogue has only transit speed. The reference simulation uses the published
rate on those channels.

## Validate and benchmark

```sh
"$AERODECK_PY" -m aerodeck.validate.acceptance \
  --data "$AERODECK_RUN" --checkpoint "$AERODECK_CKPT" --device cuda
"$AERODECK_PY" -m aerodeck.validate.closed_loop \
  --data "$AERODECK_RUN" --checkpoint "$AERODECK_CKPT" --device cuda
"$AERODECK_PY" -m aerodeck.validate.perf \
  --checkpoint "$AERODECK_CKPT" --device cuda --batch-size 4096
```

Acceptance compares all three held-out sets and records missing trim, label
or closed-loop coverage. The separate closed-loop driver shares the truth
trim, initial state and LQR with the predicted deck over the 30-second script.
The driver takes up to `--designs` hash-ordered candidates and starts up to
`--limit` eligible flights. It prefers the middle speed and can use an
adjacent truth trim with a valid LQR. Use `--split val --tables-only` in
acceptance to compare training recipes on the validation partition.
The performance driver reports synchronized warm timings. On CUDA it uses
the bundled Triton kernels if available. Set `TRITON_CACHE_DIR` to a path
inside the synced checkout to keep generated kernels there. The PyTorch
interpolator remains available for state/control derivatives. The MPS path
uses CPU linear algebra for unsupported factorizations.

For a synthetic smoke run, generate a corpus with
`python -m aerodeck.validate.synthetic --output PATH --designs 512`, train on
`PATH` and pass `--toy-runtime` to validation. The fixture uses real raw
geometries and synthetic aerodynamic, mass and propulsion values.

## Active learning

```sh
AERODECK_QUEUE="$AERODECK_RUN/queue.npz"
AERODECK_EXTRA="${AERODECK_RUN}-active"
AERODECK_AFTER="$AERODECK_RUN/grid-active.pt"
AERODECK_REPORTS=aerodeck/validate/reports

"$AERODECK_PY" -m aerodeck.surrogate.active select --data "$AERODECK_RUN" \
  --checkpoint "$AERODECK_CKPT" --queue "$AERODECK_QUEUE" --device cuda
"$AERODECK_PY" -m aerodeck.surrogate.active generate --queue "$AERODECK_QUEUE" \
  --extra "$AERODECK_EXTRA" --workers 4
"$AERODECK_PY" -m aerodeck.surrogate.active retrain --data "$AERODECK_RUN" \
  --extra "$AERODECK_EXTRA" --before "$AERODECK_CKPT" --after "$AERODECK_AFTER" --device cuda \
  --batch-size 256
"$AERODECK_PY" -m aerodeck.surrogate.active report --data "$AERODECK_RUN" \
  --extra "$AERODECK_EXTRA" --queue "$AERODECK_QUEUE" \
  --before "$AERODECK_CKPT" --after "$AERODECK_AFTER" --device cuda \
  --output "$AERODECK_REPORTS/active_learning.md"
```

The queue captures the exact chosen rows and uncertainty scores. Generation
uses M1's generator and scanner and resumes only with the same queue
fingerprint. Retraining adds the resulting designs to the training partition
while preserving the original validation and test hashes.

Run the owned regression tests with

```sh
.venv/bin/python -m pytest -q aerodeck/tests/test_learn_*.py aerodeck/tests/test_runtime_*.py
```

Set `AERODECK_TEST_DEVICE=cuda` or `mps` to exercise runtime tests on that device.
See `validate/reports/` for measured canaries and gate status.

To reproduce the small real canary using the M1 tools, generate a separate
64-design run with seed 391, scan it, then train with
`--members 2 --epochs 14 --width 64 --batch-size 16`. The report commands use
scratch paths. Substitute the reproduced run directory and checkpoint for
those paths.
