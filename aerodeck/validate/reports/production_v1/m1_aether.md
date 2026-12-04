# M1 truth generation

- `/home/aether/aerodeck-snap1/data/bulk1` has 44,288 stored records from a plan of 90,112 (seed 0, generator `0.1`, source commit `snap1-6847e169256a`, code hash `e663551947b9b3cb9c7dd34fa5c35718c1fced5c135270da926b76460078ad2c`).

**Sanity gate failed** on the shards read. 42,197/44,288 (95.28%) pass all non-smoothness gate checks and attached-range smoothness against the 99% M1 bar. 3,453/44,288 (7.80%) pass with full-range smoothness.

Per-design elapsed time across the workers averages 4.389 s. Median 4.246 s, p95 7.549 s.

| Check | Full-range pass | Attached-range pass (−10° ≤ α ≤ 20°) |
|:--|--:|--:|
| finite | 44,288/44,288 (100.00%) | 44,288/44,288 (100.00%) |
| symmetry | 44,288/44,288 (100.00%) | 44,288/44,288 (100.00%) |
| aileron sign | 43,971/44,288 (99.28%) | 43,971/44,288 (99.28%) |
| elevator sign | 43,700/44,288 (98.67%) | 43,700/44,288 (98.67%) |
| lift slope | 44,269/44,288 (99.96%) | 44,269/44,288 (99.96%) |
| smoothness | 3,526/44,288 (7.96%) | 43,074/44,288 (97.26%) |
| generator error | 44,288/44,288 (100.00%) | 44,288/44,288 (100.00%) |
| **All gate checks** | **3,453/44,288 (7.80%)** | **42,197/44,288 (95.28%)** |

Both columns use the stored sanity flags for the other checks. Attached-range smoothness rechecks the stored static, rate and control tables using the gradients and coefficient range within the selected α samples. Generator errors count as failed checks.

Low-Reynolds warnings are stored on 17,860/44,288 (40.33%) of records and are informational.

| Layout | Designs | Full-range gate pass | Attached-range gate pass |
|:--|--:|--:|--:|
| canard | 6,209 | 326/6,209 (5.25%) | 5,849/6,209 (94.20%) |
| conventional | 7,350 | 447/7,350 (6.08%) | 6,873/7,350 (93.51%) |
| tailless | 10,491 | 1,534/10,491 (14.62%) | 10,220/10,491 (97.42%) |
| tandem | 4,109 | 203/4,109 (4.94%) | 3,861/4,109 (93.96%) |
| twin-fin | 2,010 | 112/2,010 (5.57%) | 1,885/2,010 (93.78%) |
| v-tail | 14,119 | 831/14,119 (5.89%) | 13,509/14,119 (95.68%) |

Sampling phases — global 44,288.

Mass and balance labels require a Parquet index covering the stored records.

## Generation budget

| Run | Host | Workers | Designs | Wall time (s) | Designs/s |
|:--|:--|--:|--:|--:|--:|
| `bulk1` | aether-pc | 32 | 7,168 | 1065.20 | 6.729 |
| `bulk1` | aether-pc | 32 | 37,120 | 5498.47 | 6.751 |

Both host timings are required for the combined recommendation.

## Reproduce

`.venv/bin/python -m aerodeck.dataset.report --run /home/aether/aerodeck-snap1/data/bulk1`

Aerodynamic index descriptors come from the 16 m/s polar at zero sideslip. Mass and balance labels use the analytic model and the local neutral point. Trim and flyability are evaluated by the runtime pipeline in the later milestones.

