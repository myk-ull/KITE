# Airleague pitch figures · 5 December 2026

Airleague explores how a quad could recover a fixed-wing in flight without a runway. Each PNG is 1920 × 1080. The SVGs use the same layout with portable vector lettering.

| Figure | Takeaway | Evidence |
| --- | --- | --- |
| Full-day timeline · [PNG](timeline.png) · [SVG](timeline.svg) | The build fixed the flight envelope, imitation, rollout timing and PPO step checks before putting airframe selection into league training. | [Source-linked chronology](timeline.md), [S20–S24](../../../plan-sim.md#L658-L662), [teacher fixes](../../../../train/sanity/fwteacher.md), [S23 evaluation](../../../../train/sanity/safety.md), [co-design report](../../../../runs/codesign-mps-all/report.md), [airframe run](../../../../runs/pres-data/aether-league-af/training.log) |
| Three hardest bugs · [PNG](hardest_bugs.png) · [SVG](hardest_bugs.svg) | The fixed-wing needed safe Goals, the rollout needed a longer observation window and PPO needed to check each candidate step. | [Safety evaluation](../../../../train/sanity/safety.md), [rollout diagnosis](../../../../train/league/rollout_gap.md), [PPO checkpoint diagnosis](../../../../train/league/residual_collapse.md), [original aether trace](../../../../train/results/2026-12-05/league_aether/metrics.jsonl#L64-L77), [PPO canary](../../../../runs/pres-data/aether-league-kl/metrics.jsonl#L51-L53), [guard commit](https://github.com/myk-ull/airleague/commit/42f83de0789a1c3a16729a6e948649199910e1f0) |
| Throughput staircase · [PNG](throughput.png) · [SVG](throughput.svg) | Wider Antioch batches raised measured training throughput, with the highest early readings in the quad-only run. | [Archived aether trace](../../../../train/results/2026-12-05/league_aether/metrics.jsonl#L64-L77), [Antioch metrics](../../../../runs/pres-data/antioch.jsonl), [4,096-lane config](../../../../runs/league-antioch5/run_config.json), [16,384-lane config](../../../../runs/league-antioch6/run_config.json), [32,768-lane config](../../../../runs/league-antioch7/run_config.json), [GPU identification](../../../../runs/league-antioch7/prepare.log), [pitch numbers](../../numbers.md#airleague-pitch-numbers) |

The throughput steps represent different workloads. The aether value is a median, the first two Antioch values are first-update readings and the final step shows the first two quad-only readings as a range. The chart also gives the range from subsequent available quad-only updates. The separate simulator benchmark in [sim/perf.md](../../../../sim/perf.md) measures a different workload.

The reach figures pool completed episodes across maps on the fixed-wing learner’s side. The original PPO trace and the fixed-PPO canary are separate runs. The canary is an early training observation, with fixed-opponent verification still pending. The co-design comparison uses the search starts and surrogate-backed flight rollouts. The room demonstration is specified as contact-free.

## Regenerate

From the repository root, with the `aero` extra’s Matplotlib available and the local run files linked above refreshed, run:

```bash
uv run --no-sync python -m docs.pitch.figures.timeline.make
```

The script refreshes the figures and [timeline.md](timeline.md) from the verified commits and current input files. It splits concatenated league metrics whenever `update` restarts at 1. It uses the named aether canary, the historical throughput trace and the Antioch runs that correspond to the four charted workloads.
