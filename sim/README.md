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
uv run --no-sync python -m sim.bench --device cpu --demo --n 3 --log-dir runs/demo
uv run --no-sync python -m sim.bench --device cpu
```

The demo sends constant horizontal approach and pursuit Goals. The default Blue Mountains bank is
`fixedwing/bank/bank_v0_truth.pt`. `--fallback-bank` selects the portable single-design proposal when
`pool.allow_surrogate_decks` is enabled in `--config`. Both paths run the flight gates.

On aether, from `~/airleague`:

```bash
mkdir -p runs
printf '%s\n' '{"pool": {"allow_surrogate_decks": true}}' > runs/sim-bench-surrogate.json
PYTHONPATH="$PWD" ~/aerodeck-venv/bin/python -m sim.bench --device cuda --n 1024 4096 16384 \
  --config runs/sim-bench-surrogate.json --fallback-bank --checkpoint ~/cfsim-aerodeck/data/bulk1/deploy-all.pt
```

Use the [Antioch runbook](../train/ops/antioch/README.md) for the Blue Mountains site-bank sweep on Blackwell.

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

## Rules

In sphere mode, the live fixed-wing reaches the marker when its truth centre
enters the 7.5 m sphere. Both side views carry the marker as a game ENU point
`(N, 3)`. Its XY position is the origin and its height is drawn uniformly per
episode from the band in [plan-sim §8.4](../docs/plan-sim.md#84-start-geometry-and-episode-length).
Sphere mode needs the marker reset wiring described in the
[evaluation report](../train/sanity/marker.md).
The quad no-go ring uses the horizontal distance to the marker and stays at
40 m. The simulator's room fence tops out at 100 game m
((2.5 m room height − 0.5 m margin) × 50). The guarded Goal floor is
15 game m and quad ground contact is at 0 game m. The fixed-wing has no
height band.

The collision judge takes each lane's fixed-wing radius, half the deck
span, and compares it plus the quad's 3.475 m radius against the 3D
centre-to-centre distance on each 100 Hz tick. Sphere contact emits
`tagged`, a quad win under the existing outcome precedence. `outcome_est`
uses the quad estimate. The `tripwire` event index is reserved for
compatibility. The quad dimensions come from the
[Crazyflie 2.1+ datasheet](https://www.bitcraze.io/documentation/hardware/crazyflie_2_1_plus/crazyflie_2_1_plus-datasheet.pdf)
and [47-17 propeller datasheet](https://www.bitcraze.io/documentation/hardware/propellers_47_17_black/propellers_47_17_black-datasheet.pdf).

Both side views expose `fixedwing_collision_radius_m` (one value per lane)
and `quad_collision_radius_m`.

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

The Mac and aether runs used PyTorch 2.15.0 and the single-design fallback. All runs used the Blue Mountains
terrain at a 471.31 m datum, LQR, the stub quad, automatic reset, and constant Goals. Timing covers 12 brain
steps after three warmup steps, with logging disabled. The aggregate simulated rate counts only physics
ticks actually advanced. Both Antioch passes used the same 1,596 registered site-bank designs on PyTorch
2.11.0+cu128. See the [Antioch runbook](../train/ops/antioch/README.md#paired-lookup-measurement).

| Host | N | Env-steps/s | Simulated s/wall s | Peak CUDA allocated MiB |
| --- | ---: | ---: | ---: | ---: |
| Apple M4 Max CPU, two PyTorch threads | 2 | 40.0 | 4.0 | — |
| Apple M4 Max CPU, two PyTorch threads | 8 | 154.7 | 15.5 | — |
| Apple M4 Max CPU, two PyTorch threads | 32 | 565.4 | 56.5 | — |
| aether RTX 3090 | 1,024 | 6,476.1 | 647.6 | 287.6 |
| aether RTX 3090, idle GPU with `torch.hypot` | 4,096 | 27,609.7 | 2,760.8 | 748.9 |
| aether RTX 3090, idle GPU with `torch.hypot` | 16,384 | 110,017.1 | 11,001.2 | 2,633.3 |
| Antioch RTX Pro 6000, Triton | 16,384 | 85,554.9 | 8,553.9 | 4,753.9 |
| Antioch RTX Pro 6000, Triton | 65,536 | 325,070.7 | 32,501.1 | 17,973.5 |
| Antioch RTX Pro 6000, Triton | 262,144 | 930,287.8 | 93,012.5 | 70,790.6 |
| Antioch RTX Pro 6000, PyTorch lookup | 16,384 | 50,912.8 | 5,090.3 | 4,753.9 |
| Antioch RTX Pro 6000, PyTorch lookup | 65,536 | 187,402.4 | 18,736.8 | 17,972.1 |
| Antioch RTX Pro 6000, PyTorch lookup | 262,144 | 591,928.6 | 59,182.5 | 70,795.9 |

Both Antioch sweeps reached a CUDA allocator OOM at 327,680 lanes. Each failed allocation requested
36.78 GiB while the allocator held about 36.7 GiB of reserved, unallocated memory.

The flat CPU demo at seed 0 recorded three horizontal tags at 6.49, 3.19, and 4.98 s. The 3.19 s episode replayed
with the same outcome and bitwise-equal final fixed-wing position and velocity. A room-window export from a
separate recorded flight contained 72 samples from 10.80 to 17.85 s.

The RTX 3090 runs shared aether with bank generation. The aerodeck version timed above synchronizes CUDA
when `air_angles()` indexes the horizontal body axes with a Python tuple. An in-process preview replacing
that indexing with `torch.hypot(u, w)` passed a full brain step under CUDA synchronization debug mode.
