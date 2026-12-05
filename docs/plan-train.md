# plan-train.md: training (TR lane, v0, 2026-12-05)

Spec only; Codex writes the code. Read with `docs/plan-policy.md` (observations, brains, critics, residual),
`docs/plan-sim.md` (GameEnv API §11, rewards §10.4, events §10.2), `docs/plan-tasks.md` §4a (self-play rules),
`fixedwing/residual.py`, `aerodeck/validate/confirm.py`. Every bound names its source or is OPEN config.

## 1. Phases
| Phase | Trains | Against | Where | Done when |
|---|---|---|---|---|
| A. Pilot | fixed-wing residual pilot δ (single-agent PPO) | scripted Goal streams (`fixedwing/eval_pilot.py` scenarios: waypoints, climbs/descents, turns, figure-8, terrain), all confirmed airframes, both maps | Antioch | `eval_pilot` physical terminations and tracking error clearly below the tuned LQR's (68/576; figure-8 p95 122 m) |
| B. Warm start | both brains by imitation (BC, DAgger if time) of the teachers | — | Antioch / aether | each brain within a few % of its teacher's win rate (bar written before training) → G3 |
| C. League | both brains + the residual pilot (joint), + the airframe distribution (co-design) | opponent pool | Antioch (league), aether (evals, truth confirmation) | anchor-panel curves rise (§4a) |

## 2. Rewards (`sim/rewards.py`, plan-sim §10.4)
Terminal table (reached / tagged / timeout / crash), time cost with total 0.2 per episode (c = 0.2 / t_max, S14),
potential shaping with per-second γ, bounded at 0.1 and faded by `train/`, smoothness ≤ 0.05; ordering properties of
§10.4 hold. Phase A reward: −(position + velocity tracking error, normalised by the reach radius 7.5 m) − terminal
penalty on any physical event (ground, structural 3.8 g, model exit) − fading |δ| penalty.

## 3. PPO (`train/ppo.py`, shared by A and C)
Recurrent PPO with GAE; rollouts of T brain steps (OPEN, start 64 = 6.4 s) over N environments (Antioch: 65k–262k,
measured 325k–930k env-steps/s for the sim alone); minibatches by environment with stored GRU state; per-side
optimiser; value from the asymmetric critic (plan-policy D5). The fixed-wing action per brain step = Goal + 10 residual
sub-actions once the residual is on (plan-policy §4). All on the GPU; no host syncs in the collection loop.

## 4. League (`train/league/`, plan-tasks §4a)
- Both sides learn at once; each environment pairs the learner of one side with an opponent of the other drawn
  from the pool (past checkpoints, teachers, BC brains; prioritised toward opponents the learner loses to: PFSP).
  Environments are grouped by opponent so inference stays batched.
- Snapshot every K updates (OPEN) into the pool; teachers and BC brains stay in it permanently.
- Residual pilot: off until G3 (δ = 0), then on with its own learning rate and fading |δ| penalty; KL to the phase-A
  pilot early on.

## 5. Co-design (`train/codesign/`, M4, plan-aerodeck §8.5)
The fixed-wing side's airframe distribution (CMA-ES over design vectors restricted to the trust region and the
allow-list) moves every G league updates (OPEN) toward designs with higher win rate against the current quad pool.
Each generation: propose → surrogate gate → **truth confirmation on aether** (`aerodeck.validate.confirm`, file
handoff: Antioch writes candidates, aether confirms, returns a packed truth bank, the league loads it) → only confirmed
designs enter play. Fallback (plan-tasks §6.2): a fixed confirmed bank.

## 6. Evals (`train/evals/`)
Anchor panel on aether, async, on every promoted checkpoint: fixed opponents (teachers, BC brains, early checkpoints),
held-out confirmed airframes, both maps; win rates, crash/foul rates, truth-vs-estimate outcome disagreement; the nines
chart data (`evals.jsonl`). Promotion by a metric written before training.

## 7. Ops
Antioch runs via `train/ops/antioch/run.sh` (paid sessions, always released at the end). Checkpoints and evals synced
back to `runs/` on the Mac. Logs in the contracts schema (plan-sim §12).
