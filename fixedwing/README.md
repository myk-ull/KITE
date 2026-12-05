# fixedwing

**Owner** Michael

`fixedwing.api` exposes `DeckPool`, `DeckSlots`, `FixedWing`, `Pilot`, and `LQRPilot`. Pool rows are stable
after registration. `DeckSlots` gathers the assigned deck into per-environment flight buffers and keeps the
aerodynamic axes shared.

The simulator supplies the terrain and ISA density callbacks to `FixedWing`. Flight uses aerodeck's quaternion
RK4 and retains its body-forward/right/down state. Position and velocity outputs are ENU. The quaternion is
`wxyz` and maps body coordinates to ENU. The pilot consumes game-frame Goals and returns the six aerodeck surface
channels in radians followed by throttle.

## Residual pilot

Pass `ResidualPilot` as the `pilot=` argument to `GameEnv`. The default network is a one-hidden-layer MLP
with a zero-initialized output layer. Its deterministic `act(slots, state, goal)` runs on each 100 Hz tick
and starts with the exact LQR command. Set `pilot.enabled = False` to return to the base pilot immediately.
Use the same device for the pilot and environment.

```python
from fixedwing.api import LQRPilot, PoolConfig, ResidualPilot
from sim.api import GameEnv, SimConfig
from sim.bench import constant_goals

device = "cpu"
cfg = SimConfig(pool=PoolConfig(allow_surrogate_decks=True))
pilot = ResidualPilot(LQRPilot(cfg.pilot, max_load=cfg.rules.max_load)).to(device)
env = GameEnv(cfg, n=3, device=device, seed=0, pilot=pilot)
views = env.reset()
views, reward, done, info = env.step(*constant_goals(env, views))
env.close()
```

For rollout code, call `pilot.base.act(slots, state, goal)` once per physics tick and keep the LQR command.
Pass it to `pilot.features(slots, state, goal, base_controls)` to get `(N, 34)` inputs. They contain airspeed,
alpha, beta, body rates, the body-to-NED quaternion, the body-frame position and velocity errors to the Goal,
the LQR controls, and the normalized design descriptors. The first two trim probes supply `V_S` and `V_omax`
via the tier-1 envelope equations. Mass and span use their aircraft class and grammar scales. The seven signed
control powers are the deck's centered slopes at zero deflection and alpha at the middle speed knot, scaled as
`power / (1 + abs(power))`.

- `sample(features)` returns a normalized Gaussian draw `delta` of shape `(N, 7)` and one log probability per
  row. `log_prob(features, delta)` scores the stored draw. The seven trainable log standard deviations are
  independent of the state. `entropy()` returns their joint entropy and `entropy(features)` broadcasts it to
  the batch shape.
- `apply_delta(slots, base_controls, delta)` clips each normalized draw to `[-1, 1]` and scales it by the channel
  bounds from `authority(slots)`. Authority defaults to 5% of each surface's full travel or throttle range.
  An absent surface has zero authority. The corrected command is clamped to the deck's limits. A zero correction
  preserves the base command verbatim, including the historical `baseline=True` command that `FixedWing.step`
  clamps before flight.
- `delta_penalty(delta, scale)` returns `scale * mean(abs(delta))` over the seven channels for each row. The
  trainer supplies the fading scale and keeps the original Gaussian draw for likelihood calculations.

`ResidualConfig` holds the open defaults for authority, hidden width and initial log standard deviation. For a
custom `nn.Module` passed as `net=`, use `ResidualPilot.feature_size` inputs and seven outputs in deck channel
order. Zero-initialize its output layer to start from the LQR. Save `pilot.state_dict()` and the config with
rollout checkpoints. Keep the pilot settings and weights fixed during a logged flight and use them again for replay.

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
Prepare legacy banks with missing tables offline with the `aero` extra installed. The packer reuses the
versioned design-hash cache under `runs/aerodeck-truth-cache` and generates each cache miss under a lock.

```bash
uv run --no-sync python -m aerodeck.validate.confirm --pack-bank \
  --bank fixedwing/bank/bank_v0_truth.pt --out runs/bank_v0_truth_packed.pt
```

Pass the packed path as `bank=` or publish it at the map's truth bank path. The loader warns about
confirmed rows missing tables and uses the rows with embedded tables. The simulator builds the
controller and checks Tier 1, LQR, validity, battery fit, balance, and the RK4 margin. The step response
is reported as a diagnostic under [aerodeck §9.3](../docs/plan-aerodeck.md#93-closed-loop-check).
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
