# policy

**Owner** Michael. The public entry points live in `policy.api`. Policy code imports the shared contracts;
the simulator and stage supply their own inputs. [Policy spec](../docs/plan-policy.md)

## One brain tick

```python
from policy.api import GRUBrain, observe

side = "quad"
brain = GRUBrain(side).to(device)
tokens = observe(views, side)
dist, value_input, next_memory = brain.act(tokens, memory)
actions = dist.sample()                       # Store these latents for PPO or use dist.mode() for inference.
goal = dist.goal(actions)                     # Shape (N, 6), game ENU.
log_prob, entropy, value = brain.evaluate(tokens, actions, memory)
memory = next_memory
```

Create one brain per side. `TransformerBrain` uses the same calls. Recurrent replay uses the memory from
*before* the scored action. Both memory types are environment-major and provide `select`, `detach`, and
`reset(mask)`. The GRU starts a fresh segment after the configured context length. The transformer retains
up to context minus one earlier ticks per layer and includes the static token on each query. An
`episode_start` in the current tokens resets that lane. The sampled latents have four columns for the
fixed-wing and three for the quad. Log probabilities include the squash Jacobian. The environment-specific
transform and the quad guard run in `dist.goal`.

`FixedWingTeacher()` and `QuadTeacher()` expose the same `act` call. Their deterministic `dist.mode()`
returns latents in the brain's action coordinates. An imitation caller can pass those directly to the
learner's `dist.log_prob`. The critics use the separate `value_input` and are available through
`brain.value(value_input)`. A PPO trainer that consumes time-major batches can adapt its replay loop
by calling `evaluate` or `act` in time order, using the rollout's episode-start mask.

Call `save(path, brain, sim_version=SIM_VERSION)` to write a checkpoint, then
`load(path, device=device, sim_version=SIM_VERSION)` to load it. The simulator caller obtains
`SIM_VERSION` from `sim.api`. Stage callers can omit the comparison version. Load always checks the
observation and contract versions.

## Runner and simulator inputs

For the stage, pack the runner's latest log, action, sample age and ordered telemetry window with
`quad_stage_view(...)`, then call `observe(views, "quad")`. The takeoff datum and Tello plan use room
metres and room axes. The observation builder rotates and translates the raw runner rows and converts
them with the contracts. Supply plan acceleration, heading and bank sampled at the same time as the plan
Track. The marker and last guarded Goal use game ENU. Stage tokens have no privileged input.

The sim owner can wire `ViewHistory(cfg)` into `GameEnv` with four call sites in
[sim/env.py](../sim/env.py).

1. On reset, call `history.reset(quad_room, mask)` on the original `quad.reset` output.
2. Before the step loop, call `history.begin_step()`.
3. On each physics tick, call `history.record(before, fw, quad_room, active)` on the original
   `quad.step` output. Pass the two fixed-wing states from either side of the physics tick.
4. Pass `history=history` to `raw_views` when materializing the views.

The hook keeps runner records in their original units, preserves their takeoff datum across ticks and
computes the fixed-wing acceleration from the actual physics tick. Existing `GameEnv` callers can
construct tokens without the hook. The quad then uses the estimate Track and marks unavailable runner
and acceleration features. The operational speed features use finite per-deck envelope descriptors
when supplied by the slots. The current slot data falls back to trim speeds, estimates stall speed
with the Tier 1 factor and supplies the 1 g level-trim lower bound for sustained load when the deck turn
descriptor is unavailable.

## Mac smoke run

Run from the repo root with the local environment and
[assembled surrogate checkpoint](../aerodeck/checkpoints/README.md). This runner attaches the history
hook for the duration of the process. It uses the first eight selected Blue Mountains truth-bank rows.

```bash
uv run --no-sync python - <<'PY'
from time import perf_counter

import torch

from contracts.api import messages
from fixedwing.api import DeckPool
from policy.api import FixedWingTeacher, GRUBrain, QuadTeacher, TransformerBrain, observe
from quadcopter.api import FittedQuad, QuadConfig
from sim.api import GameEnv, SimConfig
from sim.env import load_terrain
from sim.views import ViewHistory, raw_views
from sim.world.atmosphere import isa_rho

torch.set_num_threads(2)
torch.manual_seed(0)
n = 8
cfg = SimConfig()
history = ViewHistory(cfg)
terrain = load_terrain(cfg, "cpu")
pool = DeckPool.load("cpu", rho=isa_rho(terrain.datum_m), cfg=cfg.pool, dt=cfg.clock.dt, limit=n)

class ObservedQuad(FittedQuad):
    def reset(self, mask, start_pos, start_vel, rng):
        result = super().reset(mask, start_pos, start_vel, rng)
        history.reset(result, mask)
        return result

    def step(self, target, active=None):
        result = super().step(target, active)
        history.record(*self.fixedwing_tick, result, self.active_lanes)
        return result

class ObservedEnv(GameEnv):
    def __init__(self):
        quad = ObservedQuad(QuadConfig(), n)
        super().__init__(cfg, n, "cpu", quad=quad, pool=pool, terrain=terrain, auto_reset=False)
        step_fixedwing = self.fw.step

        def record_fixedwing(controls, active):
            before = self.fw.state
            after = step_fixedwing(controls, active)
            quad.fixedwing_tick = before, after
            quad.active_lanes = active
            return after

        self.fw.step = record_fixedwing

    def _views(self):
        return raw_views(cfg, self.timeout_tick, self.state, self.fw.state, self._quad_out, self.slots,
                         self.terrain, history=history)

    def step(self, *goals):
        history.begin_step()
        return super().step(*goals)

env = ObservedEnv()
sides = ("fixedwing", "quad")

@torch.no_grad()
def fly(players, steps, sample):
    views = env.reset()
    memories = [None, None]
    for _ in range(steps):
        goals = []
        for i, (side, player) in enumerate(zip(sides, players)):
            tokens = observe(views, side)
            dist, _, memories[i] = player.act(tokens, memories[i])
            actions = dist.sample() if sample else dist.mode()
            goal = dist.goal(actions)
            goals.append(goal)
        views, _, done, info = env.step(*goals)
        if done.all():
            break
    print([tuple(observe(views, side).tick.shape) for side in sides], [tuple(goal.shape) for goal in goals])
    print([messages.OUTCOME_NAMES[code] for code in info["outcome"].tolist()], info["time_s"].tolist())

started = perf_counter()
steps = (env.timeout_tick + cfg.clock.ticks_per_step - 1) // cfg.clock.ticks_per_step
fly((FixedWingTeacher(), QuadTeacher()), steps, sample=False)
print(f"Teacher run {perf_counter() - started:.2f} s wall time")
for architecture in (GRUBrain, TransformerBrain):
    fly([architecture(side).eval() for side in sides], 4, sample=True)
env.close()
PY
```
