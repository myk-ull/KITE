# Simulator benchmark on Antioch

The session uses the Antioch base engine and one RTX Pro 6000. Its Python 3.12 environment uses the official
PyTorch 2.11.0 CUDA 12.8 wheel with its matching Triton 3.6.0, plus NumPy and PyArrow. The CUDA 12.8 wheel
provides the Blackwell `sm_120` kernels required by SIM H6. The first remote command verifies the GPU,
wheel, and deployment checkpoint digest. GCC and the C library headers support Triton's first-use compilation.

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

The benchmark explicitly selects `fixedwing/bank/bank_v0.pt` and uses the default Blue Mountains terrain.
To select a different synced site bank, add
`--env AIRLEAGUE_SITE_BANK=fixedwing/bank/bank_v0_truth.pt` to session creation. The startup log identifies the
selected bank and its source density. The benchmark prints the number of designs retained at the terrain
density after re-gating.

The sweep uses 3 warmup steps and 12 measured 10 Hz steps per size, with seed 0, constant Goals, LQR, the
stub quad, and automatic reset. It starts at 16,384, 65,536, and 262,144 environments, then adds 65,536 per
size until the CUDA allocator runs out of memory. A CUDA OOM after the required sizes is the sweep endpoint.
The benchmark reports aggregate simulated seconds per wall second using the ticks actually advanced and
peak PyTorch allocated memory in MiB. Startup deck registration and warmup are outside the timed steps.

If the Triton run reports a compilation or launch failure in the benchmark log, the launcher records a
second attempt with `AERODECK_NO_TRITON=1`. This switch forces PyTorch interpolation. Aerodeck's startup
spectral solver has its own Triton path.

## 5 December 2026 run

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
