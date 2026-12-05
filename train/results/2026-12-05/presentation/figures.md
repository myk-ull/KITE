# Airleague presentation figures · 5 December 2026

Each PNG is 1920 × 1080 (16:9).

| Figure | Takeaway | Sources |
| --- | --- | --- |
| [Behavior cloning loss](bc_loss.png) | Imitation loss fell for both aircraft on both hosts, although aether’s quad loss rebounded late and ended at 0.045. | [aether BC metrics](../league_aether/metrics.jsonl#L1-L50), [Antioch BC metrics](../league_antioch/metrics.jsonl#L1-L25) |
| [G3 teacher vs. copy](g3_win_rates.png) | At aether’s final G3 check the fixed-wing copy was within 3 percentage points of its teacher on both maps, while the quad was 12 points behind on both maps and the overall gate remained unmet. | [aether BC 50](../league_aether/bc_validation.jsonl#L2), [Antioch BC 25](../league_antioch/bc_validation.jsonl#L1), [G3 criteria](../../../league/bars.md) |
| [League training outcomes](league_rollouts.png) | With the residual enabled, the fixed-wing learner reached the marker in 50.7% of completed rollouts at update 1 and 5.6% at update 14, while the quad learner tagged in 30.6% and 35.9%, respectively. | [aether metrics](../league_aether/metrics.jsonl#L64-L77), [rollout window analysis](../../../league/rollout_gap.md) |
| [Held-out league outcomes](league_evaluation.png) | Against the quad teacher, the fixed-wing reached the marker in 63 of 128 BC episodes and 1 of 128 by league update 10 with the residual enabled, when 74 episodes timed out. | [aether full-episode evaluations](../league_aether/evals.jsonl#L2-L4) |
| [Throughput](throughput.png) | The reported training rates were 6.4k transitions/s on aether’s RTX 3090 and 11.9k and 51.6k on Antioch’s RTX Pro 6000 at 4,096 and 16,384 lanes, respectively. | Presentation brief, [aether league metrics](../league_aether/metrics.jsonl#L64-L77), [simulator profiling context](../../../../sim/perf.md) |
| [Safety layer](safety_layer.png) | Across two matched 192-start maps, the safety layer cut noisy fixed-wing physical failures from 299 to 17, while clean quad crashes went from 3 to 1 on Blue Mountains and 3 to 4 on flat. | [S23 paired safety evaluation](../../../sanity/safety.md) |
| [System architecture](system_architecture.png) | Two-tier flight control, a simulated training league and Aerodeck-assisted co-design support the runway-free recovery concept, with the stage designed to show Crazyflie tracking alongside scripted Tello playback under a proximity interlock. | [System plan](../../../../docs/plan-tasks.md), [simulator specification](../../../../docs/plan-sim.md), [Tello stage plan](../../../../docs/plan-tello.md), [Aerodeck truth checks](../../../../aerodeck/validate/reports/production_v2/top_designs_truth_check.md) |

The training curves use the contiguous aether run recorded at lines 64–77, after several restarts reset the update counter. The rollout denominator is the number of completed episodes in each update, pooled over both maps separately for each learner. The held-out panel plays each starting lane through termination, with 64 episodes per map for each side against its teacher. The residual-enabled checkpoints also follow league training, so the panel cannot identify the residual’s independent effect. Crash outcomes on the league figures include simulator fouls classified as crashes.

The two Antioch throughput values come from the presentation brief. The local Antioch metrics snapshot covers BC through update 25, and `sim/perf.md` describes a separate CPU/MPS workload.

Render this snapshot from the repository root with `uv run --no-sync python train/results/2026-12-05/presentation/make_figures.py`.
