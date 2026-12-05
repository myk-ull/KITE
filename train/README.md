# train

**Owner:** Teammate B · **Tasks:** S5–S8, S7a, S7b, M4, 0.4 ([plan-tasks.md](../docs/plan-tasks.md))

All training: imitation warm start, the self-play league, evals, co-design of the airframes, running on the GPUs.

| Subfolder | Owner | What |
|---|---|---|
| `league/` | Teammate B | imitation warm start; self-play league (opponent pool, prioritised sampling, teachers kept permanently); checkpoint promotion; scenario export for choreography |
| `evals/` | Teammate B | anchor panel (fixed opponents, held-out airframes), async eval worker, the nines chart data |
| `codesign/` | Michael | airframe population over trusted, flyable designs; CMA-ES or MAP-Elites outer loop driven by league results; truth confirmation of winners |
| `ops/` | Teammate B | Antioch and aether setup and launch scripts, sync of checkpoints and evals to the laptops, `paths.md` (where data lives) |

**Public API** (`train/api.py`): command-line entry points.

**May import:** `contracts`, `sim`, `policy`, `fixedwing`, `quadcopter`, `aerodeck` (this is where training folds together).

## Phase A residual pilot

The trainer flies the tuned LQR with a sampled residual at each 100 Hz physics
tick. Each 10 Hz PPO transition stores the joint likelihood of the live
sub-actions. A separate value network sees the fixed-wing state, design
features, actuator state and time remaining. Each map runs on its own
confirmed bank with at least one lane per gated design. The scripted courses
rotate and reflect the evaluator's level, altitude-step, waypoint and moving
references. The Blue Mountains bank also flies randomized marker approaches.

To launch the short run and then train for 25 minutes on Antioch, from the
repository root:

```bash
uv sync --locked --extra aero --extra data --extra dev
bash train/pilot/run-antioch.sh runs/pilot/antioch
```

The launcher uses the simulator runbook's preflight and releases the session
after copying checkpoints, metrics and paired evaluations back to the Mac.
The timed phase starts from the tuned LQR with a zero residual mean. Its
duration is controlled by `AIRLEAGUE_PILOT_SECONDS`. The trainer can also run
directly on either device, for example:

```bash
uv run --no-sync python -m train.pilot --device cuda --seconds 1500 --out runs/pilot/final
```

The tracking cost integrates position error and one second of velocity error,
scaled by the reach radius. A physical termination adds the §10.4 crash
penalty and charges the remaining discounted tracking cost at the last
measured error. The normalized residual magnitude penalty fades with the run
budget. The checkpoint contains actor and critic weights, optimizer state and
the map and bank digests.

When using a Phase A checkpoint in a league environment, load the actor with
`train.pilot.model.load_pilot` and pass the pool from
`train.pilot.site.load_pool` to `GameEnv`. The checkpoint was trained with
the evaluator's bandwidth-derived guidance rates on its deck slots.
`GameEnv.step(fw_goal, quad_goal, shaping_scale=...)` accepts a scalar
schedule for game shaping. Phase A uses its own tracking rewards.

`train.ppo.PPO.update(Rollout(...))` consumes time-major tensors, with the
environment axis second. Each actor implements `sample`, `log_prob`,
`entropy` and `value`. Set `recurrent = True` and return the next actor state
from `log_prob` to advance memory through each minibatch's complete sequences.
The initial state is environment-major. Use `episode_starts` to reset the
actor and `done` to stop GAE across episode boundaries. Supply
`next_value = 0` for terminations and the terminal observation's value for
truncations. The critic may consume separate truth inputs in the observations
tree. PPO's discount, GAE and clipping defaults follow
[Schulman et al. §6.1 and Table 3](https://arxiv.org/abs/1707.06347).

To pair a checkpoint against the tuned LQR on the existing evaluator's
courses, and render deterministic GameEnv flights:

```bash
checkpoint=runs/pilot/antioch/final/final.pt
for map in blue_mountains flat; do
  uv run --no-sync python -m train.pilot.evaluate --device cpu --terrain "$map" \
    --checkpoint "$checkpoint" --out "runs/pilot/eval/$map.json"
  uv run --no-sync python -m train.pilot.record --terrain "$map" \
    --checkpoint "$checkpoint" --out "runs/pilot/recorded/$map"
  uv run --no-sync python -m sim.tools.replay_viewer "runs/pilot/recorded/$map" \
    --out "runs/pilot/replays/$map.html"
done
cp runs/pilot/replays/flat.html sim/replays/pilot_phaseA.html
```

## Phases B and C

The [pre-training bars](league/bars.md) define the teacher balance and imitation
gates. A finished episode is a win only when the simulator declares a winner.
The [start calibration](league/start_calibration.md) records the configuration
sweep with the default no-go foul enabled. The fitted quad supplies its original
runner records and the fixed-wing uses the bandwidth-tuned, truth-confirmed
deck bank on each map.

From the repo root, run the teacher sweep with `train.league.calibrate`. Each
candidate takes minimum and maximum fixed-wing range, height above ground,
heading spread, minimum and maximum quad square half-width, and optionally the
minimum and maximum relative quad bearing. The distances are in game metres
and the angles in degrees.

```bash
uv run --no-sync python -m train.league.calibrate --device cuda --seed 0 \
  --candidate 160 250 90 10 40 85 --candidate 146 170 90 0 70 85 \
  --out runs/league/screen.jsonl
```

After independent G1 confirmation, save the confirmed row's `start` object
under that key in `geometry.json`. Pass the confirmation JSONL and geometry to
the launcher. It uses its own Antioch session, releases it after downloading
the training artifacts, and follows the aether worker until the queued
evaluations finish. Before launching, sync the runtime and trainer code into
the aether checkout specified by `AIRLEAGUE_AETHER_ROOT` and use its local
deployment checkpoint with pinned packed truth banks at both map densities.

```bash
bash train/league/run-antioch.sh runs/league/geometry.json \
  runs/league/g1_confirmation.jsonl runs/league --seed 0 --seconds 1800
```

For a direct run on either host use `python -m train.league --config
GEOMETRY --g1-report CONFIRMATION --out RUN --seed 0`. Phase B collects
teacher Goals and labels, with a later DAgger refresh using both imitation
brains on the visited states. It reports paired per-map results and starts
Phase C once both deterministic brains pass G3. Phase C groups lanes under
historical opponents and prioritizes opponents by their measured wins against
the learner. It keeps the teachers and the final BC brains in each pool.

Set `AIRLEAGUE_PILOT_CHECKPOINT` and `AIRLEAGUE_PILOT_REPORTS` on the launcher
to supply a checkpoint and the paired Phase A reports named
`blue_mountains.json` and `flat.json`. A qualifying residual must reduce
physical terminations on at least one map without increasing them on the
other, and beat LQR's p95 position error on both. The rollout then adds its
live 100 Hz log probabilities to the 10 Hz Goal likelihood and fades the
delta-magnitude and reference-KL costs. When qualification fails, the league
uses tuned LQR.

The worker evaluates promoted checkpoints against fixed teachers, BC brains,
seeded random actions and an early league snapshot on held-out confirmed
airframes. It also records teacher-versus-teacher, BC-versus-teacher and
current-versus-current rows. It writes `evals.jsonl` and renders sampled
current-versus-current episodes into `replays/`. The launcher renders
`dashboard.html` from the local metrics and eval JSONL and refreshes the
copies in `sim/replays/`. For a standalone teacher baseline, run
`python -m train.evals.panel --teachers-only --out RUN --config GEOMETRY
--seed 2`, then `python -m train.evals.dashboard RUN`.

Co-design uses the fixed truth-confirmed banks for the initial league run.
`python -m train.codesign.handoff stage --raw RAW --out REQUEST` creates a
candidate artifact. Ship the request to aether, then use
`python -m train.codesign.handoff confirm --request REQUEST --out PACKED
--checkpoint CHECKPOINT --cache CACHE --workers WORKERS`. The existing
confirmer publishes packed tables only for accepted rows at both densities.
A subsequent direct training run can load the packed artifact with
`--confirmed-bank PACKED`. Live proposal search and switching between banks
within a running league remain open.
