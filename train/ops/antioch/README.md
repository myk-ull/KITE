# Simulator benchmark on Antioch

The session uses the Antioch base engine and one RTX Pro 6000. Its Python 3.12 environment uses the official
PyTorch 2.11.0 CUDA 12.8 wheel with its matching Triton 3.6.0, plus NumPy and PyArrow. The CUDA 12.8 wheel
provides the Blackwell `sm_120` kernels required by SIM H6. The first remote command verifies the GPU,
wheel, and deployment checkpoint digest. GCC, the C library headers, and the matching Python development
headers support Triton's first-use compilation.

## Rerun from the repository root

```bash
uv sync --locked --extra aero --extra data --extra dev
mkdir -p runs/antioch
uv run --no-sync antioch session new --verbose --json \
  > runs/antioch/session-new.json 2> runs/antioch/session-new.log
session_id=$(uv run --no-sync python -c \
  'import json, sys; print(json.load(sys.stdin)["session_id"])' < runs/antioch/session-new.json)
bash train/ops/antioch/run.sh "$session_id"
```

Use a session created for this run. The launcher releases that session on exit and records the active list
after release. If interrupted between session creation and launcher start, find the new ID with
`uv run --no-sync antioch session list` and release it with
`uv run --no-sync antioch session release "$session_id" --force`.

Session creation uploads the runtime source and inputs selected in `antioch.yaml`. The first exec applies
any edits made since the bundle was captured. Deck registration reads the
bundled APC `PER3_*.dat` curves from `refs/apc_perfiles_202602/`. The image build context contains the
Dockerfile and the Docker ignore rules. The assembled checkpoint lives inside the session. The logs under
`runs/antioch/$session_id/` record the initial upload, hardware and version details, input digests, benchmark
stdout and stderr, and release confirmation.

The benchmark selects `fixedwing/bank/bank_v0.pt` and uses the default Blue Mountains terrain. The launcher
sets `PoolConfig.allow_surrogate_decks` for this benchmark so the pool can register the surrogate site bank
under the §8.5 experiment opt-in. To select a synced truth bank with embedded aerodynamic tables, add
`--env AIRLEAGUE_SITE_BANK=fixedwing/bank/bank_v0_truth.pt` to session creation. The startup log identifies the
selected bank and its source density. The benchmark logs the input digests and prints the number of designs
retained at the terrain density after re-gating.

The sweep uses 3 warmup steps and 12 measured 10 Hz steps per size, with seed 0, constant Goals, LQR, the
stub quad, and automatic reset. It starts at 16,384, 65,536, and 262,144 environments, then adds 65,536 per
size until the CUDA allocator runs out of memory. A CUDA OOM after the required sizes is the sweep endpoint.
The benchmark reports aggregate simulated seconds per wall second using the ticks actually advanced and
peak PyTorch allocated memory in MiB. Startup deck registration and warmup are outside the timed steps.

If the Triton run reports a compilation or launch failure, the launcher records a second attempt with
`AERODECK_NO_TRITON=1`. This uses PyTorch for interpolation and PyTorch's CPU eigensolver for startup spectra.
Set `AIRLEAGUE_BENCH_TORCH=1` on the launcher to measure both modes in the same session.

## 5 December 2026 initial run

Preflight verified one **RTX PRO 6000 Blackwell Server Edition** in `us-central`, driver 580.178.04,
compute capability 12.0, and 97,887 MiB reported by `nvidia-smi` (97,250 MiB visible to PyTorch). A CUDA
operation succeeded under Python 3.12.3 and PyTorch 2.11.0+cu128. The reconstructed checkpoint matched
`6326915e64834dbc96d28ff0213aa6d5714931558ccec8dc881350492dd39736`. The base image lacked a C compiler, so
GCC and the C library headers were installed in the live session. The Dockerfile now installs them and its
revised image built successfully in 24.4 s with the dependency layers cached.

The simulator stopped during site-bank registration, before the first measured step. The bank available at
launch contained 32,714 rows built at 1.1117 kg/m³. `DeckPool.load` was re-gating them at the Blue Mountains
density. [`mass_properties()`](../../../aerodeck/analytic/mass.py#L74) called
[`fitted_foil("naca0010")`](../../../aerodeck/grammar/airfoils.py#L17), whose lazy Aerosandbox import raised
`ModuleNotFoundError`. The runtime needs an offline-derived fin thickness or equivalent bundled foil data
to preserve the current calculation within SIM H4. Neither interpolation mode reached timed steps.

| Measurement | Observed |
| --- | ---: |
| Cold `session new`, including image build, source upload and startup | 358.0 s |
| From last BuildKit line to session admission, including the 228.4 MB logical source bundle upload | ~171 s |
| Mac outbound transfer during a five-second sample of the cold upload | 0.90 MB/s |
| First live sync apply before broken pipe | 88.5 s |
| Successful live sync retry apply | 70.2 s |
| Ready to release accepted | 204.1 s |
| Antioch-metered RTX Pro 6000 usage | 271.67 GPU-s (0.0755 GPU-h) |

Antioch confirmed the session stopped and the project's active list was empty. The usage read reports
compute quantities. The dollar charge was unavailable in the CLI. Logs are in the ignored
`runs/antioch/` directory, with the traceback in `benchmark.log` under the session directory.

## Fin thickness and CPU import audit

Deck registration now uses the bundled NACA 0010 peak thickness-to-chord ratio of `0.1000242911786781`,
computed offline with AeroSandbox 4.2.10 from the existing Kulfan fit and cosine-spaced thickness profile.
From the repo root with the `aero` extra installed, regenerate it with:

```bash
uv run --no-sync python -c 'from aerodeck.grammar.airfoils import fitted_foil, thickness_profile; print(float(thickness_profile(fitted_foil("naca0010")).max()))'
```

Before and after the change, the CPU built the same 64 evenly spaced rows from `bank_v0.pt` at the terrain
density of 1.1705236 kg/m³, with controller and step-test derivation enabled. Mass, CG, inertia and inverse
inertia were bitwise equal, with maximum absolute difference zero in every field. With `aerosandbox`,
`neuralfoil`, `scipy`, `numba`, and `cfsim` blocked before any project import, `DeckPool.load` retained 47
of the 64 sampled designs and `GameEnv` advanced all eight CPU environments by ten physics ticks. The
portable single-design proposal also completed a step with automatic reset and Parquet export under the
same import guard. A separate 64-row comparison across all six layouts in the rebuilt site bank also gave
bitwise equality on all four fields. With the updated truth gate, a guarded CPU run then loaded 59 surrogate
site-bank designs under the experiment opt-in and eight designs from a truth bank with embedded tables.
Each pool advanced eight environments by ten ticks without a forbidden import or an offline subprocess.
Prepare legacy truth artifacts offline with [`aerodeck.validate.confirm --pack-bank`](../../../fixedwing/README.md#banks-and-deck-sources).
The packer preserves raw-row order and embeds the aerodynamic tables. A packed 323-design Blue Mountains
snapshot also loaded and stepped on CPU under the guard. The default CPU entry point later loaded the
published 111-row truth bank, retained 105 designs, and stepped eight environments with all five imports
and subprocess launches blocked. Pool gate flags follow the current Tier 1 schema. The audit logs are in
`runs/antioch/job-g/`.

## 5 December 2026 rerun

The first rerun passed preflight and released its GPU before measurement. The benchmark selected the
surrogate site bank while the concurrent truth-gate update made truth decks mandatory by default. The
launcher now configures the surrogate site benchmark explicitly. That attempt took 421.0 s to create a
session including 332.9 s from acceptance to GPU assignment, and used 156.809 GPU-s. The session stopped
and the active list was empty before the retry.

The next attempt found `Python.h` missing when Triton compiled its CUDA driver helper. The automatic
Torch retry still reached the Triton spectral solver during deck registration. The image now provides
`python3.12-dev`, and `AERODECK_NO_TRITON=1` covers startup spectra. The failed attempt used 160.078 GPU-s,
and Antioch confirmed release before the next run.

With Python headers installed, Triton completed 16,384 and 65,536 lanes at 87,683.8 and 317,819.1 env-steps/s.
Reset at 262,144 lanes then hit an illegal CUDA address. The control table has 30,132 elements per lane,
so the table offset exceeds signed int32 at that size. The lookup kernel now computes table offsets in int64.
The standalone PyTorch run was stopped after 728.3 s during bank registration. This session used
1,090.502 GPU-s and was released before the paired measurement.

### Paired lookup measurement

The final session used an RTX Pro 6000 Blackwell Server Edition in `us-central`, PyTorch 2.11.0+cu128,
and Triton 3.6.0. The updated `bank_v0.pt` had 1,853 source rows at 1.1705 kg/m³, of which 1,596 passed
the current gates. The session registered the full bank once in 205.461 s. Both passes used `sim.bench`
with the same deck pool and timing settings. The second pass set `AERODECK_NO_TRITON=1` and disabled
the already-created Triton lookups before warmup, so the recorded PyTorch timings cover the simulation
loop. Setup and first-use compilation are outside the timed steps.
This run used the pool gate in the recorded source snapshot. The later truth-bank schema update moved
the step response to diagnostics in pool registration as well.

| Environments | Triton, timed wall s | PyTorch lookup, timed wall s |
| ---: | ---: | ---: |
| 16,384 | 2.298 | 3.862 |
| 65,536 | 2.419 | 4.196 |
| 262,144 | 3.381 | 5.314 |
| 327,680 | CUDA allocator OOM | CUDA allocator OOM |

Both modes reached the same allocator endpoint. The 36.78 GiB gather allocation failed with 36.70 GiB
reserved and unallocated in the Triton pass and 36.80 GiB in the PyTorch pass. This bounds the measured
sweep under the existing allocator settings. See [throughput and peak allocated memory](../../../sim/README.md#measured-throughput).

The session took 91.6 s to start, preflight took 35.6 s, and the paired benchmark command took 240.5 s.
Antioch metered 356.565 GPU-s for the paired session and 1,763.954 GPU-s across all four Job G sessions.
Antioch reported all four stopped and the final project session list was empty. Input and source digests,
the paired driver, and console output are in `runs/antioch/job-g/paired/`.
