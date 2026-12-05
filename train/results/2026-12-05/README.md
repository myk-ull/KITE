# Training records, 2026-12-05 (for the presentation)

| Folder | What | Story |
|---|---|---|
| `phaseA_pilot/` | Phase A residual pilot PPO (Q first run, T retrain) | the learned residual on top of LQR did not beat LQR on tracking; stayed at 5% / 0% |
| `sanity_rl/` | U's RL sanity: fixed-wing GRU PPO vs a parked quad (aether) | reach climbed from 0 early, then flickered ~2% |
| `gates/` | teacher-vs-teacher checks (check-v3 / v4), G1 start report | collision game, sphere marker, teacher fixes; G1 report-only (S22) |
| `league_no_safety_layer/` | first BC + league attempt without the safety layer (aether) | BC copies crashed themselves (G3 -50/-40 fw); RL: 98% crashes in 0.6 s |
| `league_aether/` | main run on aether: BC with the safety layer, then league with joint residual | G3 fw -1.6/-2.6, quad -12/-12; league exploration from BC error |
| `league_antioch/` | the same run on Antioch (RTX Pro 6000, 4096 lanes per map) | |

Each `metrics.jsonl` row is one update: BC rows have per-side imitation loss and entropy; league rows have per-side
policy/value loss, KL, entropy, grad norm, learner outcome counts per map, opponent pool games/wins, residual authority.
`bc_validation.jsonl` holds the G3 checks; `evals.jsonl` the anchor-panel evals; `replays/` the rendered games.
Synced from aether and Antioch every ~3 min while the runs go.
