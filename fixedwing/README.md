# fixedwing

**Owner** Michael

`fixedwing.api` exposes `DeckPool`, `DeckSlots`, `FixedWing`, `Pilot`, and `LQRPilot`. Pool rows are stable
after registration. `DeckSlots` gathers the assigned deck into per-environment flight buffers and keeps the
aerodynamic axes shared.

The simulator supplies the terrain and ISA density callbacks to `FixedWing`. Flight uses aerodeck's quaternion
RK4 and retains its body-forward/right/down state. Position and velocity outputs are ENU. The quaternion is
`wxyz` and maps body coordinates to ENU. The pilot consumes game-frame Goals and returns the six aerodeck surface
channels in radians followed by throttle.

## Banks and deck sources

`GameEnv` passes the loaded terrain's ISA datum density to `DeckPool.load()`. Each shipped map uses the
[truth bank](bank/README.md) confirmed at its own density.

| Terrain | Density (kg/m³) | Truth bank in `fixedwing/bank/` |
| --- | ---: | --- |
| Blue Mountains, datum 471.31 m | 1.1705 | `bank_v0_truth.pt` |
| Flat, sea level | 1.225 | `bank_v0_sealevel_truth.pt` |

The loader accepts both `aerodeck.validate.confirm` outputs and published banks with `truth_gate_flags`.
`truth_tables` contains the batched `static`, `rates`, `controls`, `mask` and `refs` tensors. `truth_rows`,
when present, maps table rows to positions in `raw`. Otherwise the tables align directly with `raw`.
For confirmed rows missing tables, startup runs `confirm --restore-tables` in a separate process. It
reuses the versioned design-hash cache under `runs/aerodeck-truth-cache` and generates each cache miss
under a lock. Install the `aero` extra to generate tables. The simulator builds the controller and checks
Tier 1 with the step test, LQR, validity, battery fit, balance, and the RK4 margin on the resulting deck.
The current trust thresholds, layout allow-list, and geometry gate apply at load. An older trust digest
produces a warning. `bank_trust_hash` and `trust_hash` record the bank and active digests respectively.

`PoolConfig()` requires truth-confirmed decks. Use `PoolConfig(allow_surrogate_decks=True)` for experiments.
When the matching truth bank has no usable rows, the loader warns and tries the matching surrogate bank,
then the portable [single-design proposal](proposal_v0.json). You can also pass a surrogate `bank=` path
explicitly, or `bank=None` for the proposal. Explicit resets with previously unregistered raw designs require
the experiment opt-in. Set the flag on `SimConfig.pool` so it appears in the episode header's config.
The existing header manifest records the truth artifact digest in `truth_tables_sha256` for a truth bank.
For the source of a particular episode, index `pool.deck_source` with the runtime pool row or match the
logged `design_hash` against `pool.hashes`.
`pool.deck_source_counts` reports the number of unique pool rows of each source.

## Mac smoke run

Run from the repo root after `uv sync --extra aero --extra data --extra dev` and
[checkpoint assembly](../aerodeck/checkpoints/README.md). The `limit` argument selects a small startup sample.

```bash
uv run python - <<'PY'
from dataclasses import replace

import torch

from fixedwing.api import DeckPool, PoolConfig
from sim.api import GameEnv, SimConfig
from sim.bench import constant_goals
from sim.env import load_terrain
from sim.world.atmosphere import isa_rho

torch.set_num_threads(2)
for flat in (False, True):
    base = SimConfig()
    cfg = replace(base, world=replace(base.world, flat_ground=flat),
                  pool=PoolConfig(allow_surrogate_decks=flat))
    terrain = load_terrain(cfg, "cpu")
    pool = DeckPool.load("cpu", rho=isa_rho(terrain.datum_m), cfg=cfg.pool, limit=3)
    env = GameEnv(cfg, len(pool.bank), "cpu", pool=pool, terrain=terrain, auto_reset=False)
    goals = constant_goals(env, env.reset(designs=pool.bank))
    for _ in range(3):
        _, _, _, info = env.step(*goals)
    env.close()
    print(terrain.name, pool.rho, pool.deck_source_counts, info["tick"].tolist())
PY
```

This package imports aerodeck and can consume contracts. The pilot's provisional guidance time constants and the
startup deck-build batch size live in `fixedwing/config.py`.
