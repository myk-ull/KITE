# Marker reach sanity

## Unopposed baseline

Paired runs use seed 2, the current 160–250 m start, 90 m starting AGL and ±10° heading spread. Each map gets 192 distinct confirmed designs and the bandwidth-tuned LQR. Reach requires passing within 7.5 m horizontally at any height. The quad holds its legal start pose and its track is masked for the fixed-wing. Tag termination is disabled. A parked quad starts at least 40 m from the marker, so its 25 m tag radius cannot overlap the reach disk.

The original fixed-wing teacher reached in 192/192 Blue Mountains episodes and 191/192 Flat episodes. The lone Flat miss ended at 1.72 s, 145.26 m from the marker. In the replay, sideslip grew from 1.2° at 1.2 s to 20.85° at exit, while the aircraft stayed above 89 m AGL and the final load was 1.37 g. The trace shows a lateral model exit during the initial trim transition, before the aircraft could overshoot or orbit. The replay is [Flat lane 2](../../runs/sanity/before/flat-exit.html), and the [baseline run](../../runs/sanity/baseline/episodes.jsonl) includes all outcomes.

| Map | Before reached | After reached | Before reach time, median (range) | After reach time, median (range) | Before → after failure |
| --- | ---: | ---: | ---: | ---: | --- |
| Blue Mountains | 192/192 (100%) | 192/192 (100%) | 10.44 s (6.84–14.29) | 10.26 s (6.43–14.57) | 0 → 0 |
| Flat | 191/192 (99.5%) | 191/192 (99.5%) | 11.42 s (6.86–17.25) | 11.22 s (6.47–17.25) | 1 sideslip exit → 1 sideslip exit |

The revised teacher's same Flat lane reached within 131.55 m before exiting for sideslip at 2.73 s. The other 383 trajectories crossed the reach disk. [Baseline replay](../../runs/sanity/baseline/replay.html) · [Revised replay](../../runs/sanity/teacher-candidate/replay.html)

## Teacher changes

The fixed-wing teacher flies to the horizontal marker using the terrain fan. It limits course corrections with a coordinated-turn budget derived from the design's structural and equivalent level-trim limits. It slews speed from its previous Goal using deck excess power. Near a closing quad it adds a continuous lateral offset and slews the course update while keeping the cruise-speed reference.

The quad teacher aims for the first crossing of the predicted fixed-wing path and its hold ring. It applies the same ring to the route by reserving outward radial speed before assigning tangent speed. Its clearance combines the fitted plant response estimate, telemetry and Goal cadence, the measured mean estimate error and the fitted sim's Flow scale prior. In an intermediate replay, the estimate was 50.04 m from the marker as truth crossed to 39.96 m, with 7.16 m/s of inward truth velocity. That trace motivated applying the response-distance margin along the route as well as at the target. [Guard iteration replay](../../runs/sanity/ring-foul-traces/replay.html)

## Teacher versus teacher

All 384 opposed baseline episodes ended in a tag, quad no-go foul or fixed-wing physical exit. The median unopposed pass took roughly 10–11 s. The baseline opposed episodes ended after 3.67 s on Blue Mountains and 3.91 s on Flat on average.

| Map | Version | Episodes | Reached | Tagged | Fixed-wing crash | Quad no-go foul | Timeout |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Blue Mountains | Before | 192 | 0 | 117 | 15 | 60 (31.3%) | 0 |
| Blue Mountains | After | 192 | 41 (21.4%) | 147 | 4 | 0 | 0 |
| Flat | Before | 192 | 0 | 115 | 18 | 59 (30.7%) | 0 |
| Flat | After | 192 | 34 (17.7%) | 148 | 10 | 0 | 0 |

After both fixes, physical exits were 1 structural and 3 sideslip on Blue Mountains, and 3 structural and 7 sideslip on Flat. Median reach times were 9.62 s and 10.50 s. An independent seed flew every locally gated design and also recorded zero no-go fouls. Blue Mountains had 44 reaches, 181 tags and four fixed-wing crashes in 229 episodes. Flat had 30 reaches, 137 tags and six fixed-wing crashes in 173 episodes. The fixed-wing reach rate with both teachers was below the spec's 30% G1 balance target. [Matched baseline](../../runs/sanity/baseline-matched/episodes.jsonl) · [Revised seed 2](../../runs/sanity/match-guard-seed2/episodes.jsonl) · [Revised replay](../../runs/sanity/match-guard-seed2/replay.html) · [Revised seed 3](../../runs/sanity/match-guard-seed3/episodes.jsonl)

## PPO sanity on aether

The Flat run uses the RTX 3090, 512 simultaneous lanes, a 32-decision recurrent rollout and the default randomly initialized GRU at seed 2. The LQR flies the learned Goals. PPO uses the simulator's game reward with `shaping_scale=1.0`. The packed truth bank supplied 1,112 training designs after the league's layout-stratified split. The held-out panel uses seed 3 and repeats the same 192 confirmed designs and starts for the deterministic checkpoints, revised fixed-wing teacher and seeded action samples from the initial GRU.

Rollout reach is the fraction of episodes that ended during an update. The first updates include crashes that finish sooner than a marker pass, so their zero rates cannot establish the untrained baseline by themselves. The held-out panel gives every pairing its full episode deadline. It measured 1/192 reaches for the initial deterministic GRU, 1/192 for the seeded random GRU and 192/192 for the revised teacher. The sim can label an already-terminal crash or timeout as a tag when a stationary quad is in range. The 40 m start exclusion keeps that tag cylinder clear of the 7.5 m reach disk.

The timed run completed in 18 min 2 s with 109 PPO updates and 1,785,856 transitions. The first reach appeared at update 4. The strongest individual rollout was 14/65 (21.5%) at update 5, about 44 s into training. The last update reached in 6/212 episodes (2.8%). Across the full run, 445 of 25,756 finished episodes reached (1.73%). [Run metadata](../../runs/sanity/flat-seed-2/run.json) · [Rollout metrics](../../runs/sanity/flat-seed-2/metrics.jsonl)

| Training wall time | Reached / finished | Sampled reach rate |
| --- | ---: | ---: |
| 0–4.5 min | 113 / 6,605 | 1.71% |
| 4.5–9.0 min | 103 / 5,730 | 1.80% |
| 9.0–13.5 min | 108 / 5,917 | 1.83% |
| 13.5 min to end | 121 / 7,504 | 1.61% |

| Checkpoint | Reached / held-out episodes | Fixed-wing crashes | Timeout |
| --- | ---: | ---: | ---: |
| 0.0 min, update 0 | 1 / 192 | 190 | 1 |
| 4.5 min, update 26 | 1 / 192 | 190 | 1 |
| 9.0 min, update 51 | 0 / 192 | 189 | 3 |
| 13.5 min, update 76 | 0 / 192 | 189 | 3 |
| 18.0 min, update 109 | 0 / 192 | 190 | 2 |

PPO produced intermittent reaches during exploration. The held-out curve stayed at or below its initialization baseline, with 121 structural crashes and 69 model exits in the final panel. This run provides no evidence of sustained marker-reaching skill. The final replay includes example flights from update 109, with a closest-approach example selected because every held-out flight missed. [Held-out evaluations](../../runs/sanity/flat-seed-2/evals.jsonl) · [Dashboard](../../sim/replays/sanity_dashboard.html) · [Final replay](../../sim/replays/sanity_latest.html)

## Reproduce

Run from the repo root after assembling the surrogate checkpoint and running `uv sync --extra aero --extra data --extra dev`. The baseline used `policy/teachers.py` from `55c0dc62` with the same harness. Use a fresh directory for each evaluation.

```bash
uv run --no-sync python -m train.sanity.evaluate --device cpu --seed 2 \
  --episodes 192 --record 8 --out runs/sanity/repro-unopposed
uv run --no-sync python -m train.sanity.evaluate --device cpu --seed 2 \
  --episodes 192 --record 8 --opposed --out runs/sanity/repro-match
uv run --no-sync python -m sim.tools.replay_viewer runs/sanity/repro-unopposed/recorded \
  --out runs/sanity/repro-unopposed/replay.html
```

On aether, run from the code checkout with the existing packed Flat truth bank and on-host surrogate. Start PPO and its evaluation in separate background jobs. The panel can consume snapshots while training runs and should be called again after `complete.json` appears to record the final replay.

```bash
PYTHONPATH="$PWD" ~/aerodeck-venv/bin/python -m train.sanity.learn --device cuda \
  --map flat --seed 2 --lanes 512 --seconds 1080 --snapshot-s 270 \
  --checkpoint "$HOME/cfsim-aerodeck/data/bulk1/deploy-all.pt" --out runs/sanity/flat-seed-2
PYTHONPATH="$PWD" ~/aerodeck-venv/bin/python -m train.sanity.panel runs/sanity/flat-seed-2 \
  --device cuda --seed 3 --episodes 192 --record 8 --checkpoint "$HOME/cfsim-aerodeck/data/bulk1/deploy-all.pt"
```

Copy the run metadata, JSONL logs and recorded episodes back to the Mac. This run is under `aether:~/airleague-job-u/runs/sanity/flat-seed-2`. Render from the repo root.

```bash
uv run --no-sync python -m sim.tools.replay_viewer runs/sanity/flat-seed-2/recorded \
  --out sim/replays/sanity_latest.html
uv run --no-sync python -m train.sanity.dashboard runs/sanity/flat-seed-2 \
  --out sim/replays/sanity_dashboard.html
```

## Open decisions and handoff

- **OPEN** The teacher reserves half the available load increment above 1 g. There is no calibrated bank or load reserve for this guidance. The course cap bounds the reference. The simulator still judges actual loads and model exits.
- **OPEN** The fitted quad's attitude rise time and mean position error are estimates for the hold margin. The Flow scale clip is the fitted simulation prior. A guaranteed clearance under estimator drift, particularly the real-flight prior, still needs evidence.
- Imitation can call `act(tokens)` without carrying teacher memory. The fixed-wing returns four latent action values and the quad returns three. Course and speed slew read `view["last_goal"]` from the simulator observation. The quad reads `marker`, `no_go_radius_m` and runner telemetry from the sim and stage observation builders.
- The unopposed harness uses the public `GameEnv`, `LQRPilot`, `GRUBrain` and reward APIs. PPO uses the league's recurrent adapter and the shared `train.ppo` implementation. The parked-quad checkpoint uses the usual policy checkpoint format and the flat-map panel is a reach-signal check. Any active-quad league promotion needs its own evaluation.
