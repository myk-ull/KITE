# Phase A paired evaluation

The short Antioch run completed 3 updates and 786,432 transitions in 9.73 s. The timed run completed 466 updates and 122,159,104 transitions in 1501.12 s (81,379 transitions/s).

The final checkpoint used 5% residual authority and trained on all 231 gated Blue Mountains designs and all 173 gated sea-level designs in its confirmed bank snapshots. The paired evaluator flew the same designs and Goal streams with the tuned LQR and deterministic residual. The evaluation used seed 0 and up to four gated designs per layout.

Values are tuned LQR → residual. Tracking errors pool the valid samples in each group. Waypoint tracking samples include the distance remaining to the static Goal.

| Map | Layout | Flights | Physical terminations | Waypoint captures | Position P50 / P95 (m) | Velocity P50 / P95 (m/s) | Figure-eight position P95 (m) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Blue Mountains | All layouts | 288 | 42 → 38 | 154 → 157 / 192 | 718.78 / 2662.44 → 720.62 / 2662.08 | 14.63 / 28.98 → 14.63 / 28.98 | 4.38 → 4.36 |
| Blue Mountains | twin-fin | 96 | 3 → 3 | 61 → 61 / 64 | 828.68 / 2684.52 → 828.52 / 2684.19 | 14.44 / 15.08 → 14.44 / 15.08 | 4.52 → 4.54 |
| Blue Mountains | tandem | 96 | 32 → 32 | 32 → 32 / 64 | 433.07 / 2617.97 → 433.97 / 2618.98 | 22.43 / 23.49 → 22.42 / 23.48 | 3.34 → 3.36 |
| Blue Mountains | tailless | 96 | 7 → 3 | 61 → 64 / 64 | 677.32 / 2644.78 → 685.71 / 2644.94 | 28.91 / 29.29 → 28.90 / 29.28 | 1.17 → 1.18 |
| Flat | All layouts | 299 | 29 → 31 | 179 → 177 / 195 | 784.92 / 2685.89 → 785.41 / 2685.98 | 17.81 / 28.79 → 17.81 / 28.79 | 13.22 → 13.24 |
| Flat | conventional | 46 | 0 → 0 | 30 → 30 / 30 | 809.59 / 2680.84 → 809.61 / 2680.85 | 17.81 / 18.15 → 17.80 / 18.15 | 1.20 → 1.22 |
| Flat | twin-fin | 92 | 0 → 0 | 60 → 60 / 60 | 816.15 / 2696.31 → 816.17 / 2696.24 | 17.22 / 18.20 → 17.22 / 18.20 | 14.51 → 14.52 |
| Flat | tandem | 69 | 21 → 23 | 29 → 27 / 45 | 757.55 / 2706.38 → 760.36 / 2707.77 | 20.58 / 22.14 → 20.57 / 22.13 | 2.92 → 2.95 |
| Flat | tailless | 92 | 8 → 8 | 60 → 60 / 60 | 731.92 / 2657.55 → 732.02 / 2657.64 | 28.58 / 28.87 → 28.57 / 28.87 | 1.33 → 1.36 |

Across both maps, physical terminations fell from 71 to 69 and waypoint captures increased from 333 to 334. The gains on Blue Mountains came with a regression in termination and capture counts on flat ground. The run did not establish the Phase A gate of clearly lower physical terminations and tracking error.

Game reward ordering held across every end tick at deadlines of 1, 9, 10, 1,797 and 12,000 ticks. At 12,000 ticks the minimum outcome gaps were 0.1500167 for the fixed-wing and 0.35 for the quad. A seven-tick GameEnv timeout returned −0.70 and +0.30 with shaping disabled.

Both Antioch sessions were verified stopped. The final checkpoint is [final.pt](antioch-retry/final/final.pt), with [training metrics](antioch-retry/final/metrics.jsonl), [Blue Mountains evaluation](antioch-retry/eval/blue_mountains.json) and [flat evaluation](antioch-retry/eval/flat.json).
