# League run status

An isolated CPU canary exercised the training and reporting components using
two small GRUs that classify binary symbols. It used the repository's shared
PPO, opponent pool, archive publisher, and dashboard renderer. All canary data
was temporary.

| Check | Result |
| --- | --- |
| Imitation warm start | 16 updates per policy |
| Recurrent PPO | 3 updates per policy, with actor weights changing on all 6 updates |
| Rollout volume | 128 synthetic transitions per iteration across both policies, 384 total |
| Snapshot and PFSP | 3 snapshots per policy. All 6 assignments covered every lane exactly once. |
| Background evaluation | 3 symbol evaluation rounds, serialized as 24 synthetic dashboard rows |
| Checkpoint exchange | 3 archived checkpoint files. Both latest policy states loaded from the archive and matched the original weights exactly. |
| Dashboard | Rendered from the synthetic JSONL. The generated JavaScript passed `node --check`. |

The flight league did not run. S20 trains the quad toward physical contact, and
the policy specification connects the learned quad policy to the Crazyflie
controller. The canary exercised generic components in isolation. It did not
exercise `GameEnv`, `train.league` orchestration, the flight evaluation worker,
the brain checkpoint format, the replay viewer, or remote sync. No Antioch
session was opened. G1, G3, flight learning curves, and GPU sizing remain
unverified. This work introduced no `OPEN` settings.

To render the dashboard from an existing run's metrics and evaluations, use
`uv run --no-sync python -m train.evals.dashboard PATH_TO_RUN` from the repo root.
