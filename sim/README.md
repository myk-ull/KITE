# sim

**Owner** Teammate B · **Version** `0.1.0-dev`

The simulator advances one aerodeck fixed-wing, one stub quad, and the world on a 100 Hz physics clock. One
`step` consumes two batched Goals and advances ten ticks. The configured terrain defaults to the Blue Mountains
asset and falls back to a flat plane if the asset is missing. The v0 event scope covers physical crashes,
battery depletion, reaches, tags, and timeouts. Battery depletion cuts motor power and the fixed-wing glides.
The returned reward tensor contains zeros for the future reward interface.

## Run

From the repo root:

```bash
uv sync --extra aero --extra data --extra dev
cat aerodeck/checkpoints/deploy-all.pt.part-* > aerodeck/checkpoints/deploy-all.pt
uv run python -m sim.bench --device cpu --flat --demo --n 3 --fallback-bank --log-dir runs/demo
uv run python -m sim.bench --device cpu --fallback-bank
```

The demo sends constant horizontal approach and pursuit Goals. The default bank path is
`fixedwing/bank/bank_v0.pt`. `--fallback-bank` selects the portable single-design proposal so benchmark setup
stays comparable across machines and independent of bank size. Both paths run the flight gates.

On aether, from `~/airleague`:

```bash
PYTHONPATH="$PWD" ~/aerodeck-venv/bin/python -m sim.bench --device cuda --n 1024 4096 16384 \
  --fallback-bank --checkpoint ~/cfsim-aerodeck/data/bulk1/deploy-all.pt
```

## Public API

```python
from sim.api import GameEnv, SimConfig

env = GameEnv(SimConfig(), n=32, device="cuda", seed=0)
views = env.reset()
views, reward, done, info = env.step(fw_goal, quad_goal)
```

Both Goals have shape `(N, 6)` in game ENU. `reset(designs=None, mask=None)` accepts raw designs or pool indices
for the masked rows. The first reset initializes all rows. Read reset metadata on `env.info`, including gate
flags and code names. A rejected design raises by default. `SimConfig(fallback="bank")` assigns a bank row and
reports the failed gates.

The two views are keyed by `fixedwing` and `quad`. Both contain `self` and `other` Tracks. The quad's self Track
uses its estimate and the fixed-wing's opposing Track uses quad truth. `info["tick"]` and `info["t"]` are integer
physics ticks, while `info["time_s"]` is seconds. `info["final"]["mask"]` selects completed rows from the
pre-reset snapshot and returned views already show their next episodes. The per-environment timeout is resolved
from the initial gated bank at construction unless `Rules.timeout_s` is supplied.
The fixed-wing's `design` view starts with aerodeck's aero encoding and appends the remaining continuous and
one-hot grammar fields. `env.manifest()` records the resolved simulation inputs.

## Logs and replay

Pass `log_mask` to `GameEnv`, then call `close()` to flush finished episodes. Output in
`runs/<run>/episodes/<lane>-<episode>/` contains `header.parquet`, `streams.parquet`, and `events.parquet`.
The stream sample rate is 10 Hz by default and accepts 100 Hz. Event timestamps use the 100 Hz clock at either
stream rate. Each header carries the simulation manifest, RNG identity, and design.

```bash
uv run python -m sim.replay runs/demo/episodes/1-0 --fallback-bank
uv run python -m sim.scenario runs/demo/episodes/<lane>-<episode> runs/room-window.json
```

The replay uses the stored raw Goals and supports externally prepared truth tables via `--truth-tables`.
Scenario export requires a flight that enters the room footprint. It writes game-frame ENU samples with the
episode header and preserves the original episode times.

## Measured throughput

Both hosts used PyTorch 2.15.0, the Blue Mountains terrain at a 471.31 m datum, LQR, the stub quad, the
single-design fallback, automatic reset, and constant Goals. Timing covers 12 brain steps after three warmup
steps, with logging disabled. The aggregate simulated rate counts only physics ticks actually advanced.

| Host | N | Env-steps/s | Simulated s/wall s | Peak CUDA allocated MiB |
| --- | ---: | ---: | ---: | ---: |
| Apple M4 Max CPU, two PyTorch threads | 2 | 40.0 | 4.0 | — |
| Apple M4 Max CPU, two PyTorch threads | 8 | 154.7 | 15.5 | — |
| Apple M4 Max CPU, two PyTorch threads | 32 | 565.4 | 56.5 | — |
| aether RTX 3090 | 1,024 | 6,476.1 | 647.6 | 287.6 |
| aether RTX 3090, idle GPU with `torch.hypot` | 4,096 | 27,609.7 | 2,760.8 | 748.9 |
| aether RTX 3090, idle GPU with `torch.hypot` | 16,384 | 110,017.1 | 11,001.2 | 2,633.3 |

The flat CPU demo at seed 0 recorded three tags at 6.49, 3.19, and 4.98 s. The 3.19 s episode replayed
with the same outcome and bitwise-equal final fixed-wing position and velocity. A room-window export from a
separate recorded flight contained 72 samples from 10.80 to 17.85 s.

The RTX 3090 runs shared aether with bank generation. The aerodeck version timed above synchronizes CUDA
when `air_angles()` indexes the horizontal body axes with a Python tuple. An in-process preview replacing
that indexing with `torch.hypot(u, w)` passed a full brain step under CUDA synchronization debug mode.
