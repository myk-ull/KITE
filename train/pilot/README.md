# Phase A residual pilot

The trainer flies the bandwidth-tuned LQR with a learned residual at 100 Hz. PPO scores the joint likelihood of the live 100 Hz controls in each 10 Hz interval. The optional shared PPO return normalization uses PopArt. Rollout values and GAE stay in reward units, and the critic learns on normalized targets. Advantage normalization uses valid samples from the rollout.

## Run

From the repo root:

```bash
uv sync --extra aero --extra data --extra dev
bash train/pilot/run-antioch.sh runs/pilot/phaseA-r2
```

The launcher owns and releases its Antioch session. The timed budget defaults to 1,500 seconds including the fixed baseline and periodic evaluations. Set `AIRLEAGUE_PILOT_SECONDS` to change it. For a direct launch after assembling the surrogate checkpoint:

```bash
uv run --no-sync python -m train.pilot --device cuda --seconds 1500 --out runs/pilot/local
uv run --no-sync python -m train.pilot.dashboard runs/pilot/local --publish
```

The trainer writes `run.json`, `metrics.jsonl`, `evals.jsonl`, `stages.json`, `stage-evaluations.md`, `dashboard.html`, `pilot_phaseA.html`, and the selected checkpoint and paired reports under `best/`. The launcher collects these files from Antioch, refreshes the two HTML files in `sim/replays/`, and copies the selected checkpoint and reports to `runs/pilot/best/`. Each page works offline.

## Fixed evaluation panel

Each density uses its own truth-confirmed bank and reserves up to four confirmed designs per layout. A held-out design hash is excluded from training at both densities. The seeded panel flies level, waypoint, climb, descend, moving-straight, turn, figure-eight and marker courses on both maps. All flights are unopposed.

Cross-track measures three-dimensional distance to the start-to-target segment, straight reference line, circle or figure-eight path. Point capture in the Phase A panel uses the original horizontal 7.5 m criterion. Rates by physical reason can overlap when events occur on the same tick. Saturation counts live physics ticks at any surface or throttle limit. Replay presents the same first panel seed and design for both pilots, with one paired flight for each map and course. If the gate retains LQR, the trainer also saves the best rejected trajectories by panel score for replay.

Each pilot evaluation reuses the stored deterministic LQR baseline. Authority starts at 5% and can advance to 20%, 50% and 100% of each deck channel's travel. A candidate needs equal or fewer physical terminations and equal or more point captures on each map. It also needs a mean of the map-by-scenario p95 cross-track distances at or below the LQR score. The best checkpoint minimizes that score. Equal scores keep the earlier checkpoint. A stage without a qualifying candidate keeps the prior accepted authority. LQR is the initial fallback.

## League handoff

`train.pilot.model.load_pilot(path, cfg, device)` loads the deterministic pilot. The existing checkpoint keys `pilot` and `residual_config` still describe the actor. In `best/blue_mountains.json` and `best/flat.json`, `runs.{lqr,residual}.overall.combined.position_m_p50_p95` reports cross-track distance for the existing league qualification reader. The new `cross_track_m_p50_p95` key reports the same numbers. The league has its own qualifying thresholds.

To regenerate a report for a selected checkpoint on one map:

```bash
uv run --no-sync python -m train.pilot.evaluate --device cuda --terrain flat \
  --checkpoint runs/pilot/best/pilot.pt --out runs/pilot/flat-check.json
```

The evaluator restores the checkpoint's held-out hashes and seeds by default. The legacy `train.pilot.record` command still records independent GameEnv flights.
