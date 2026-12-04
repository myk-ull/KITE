# M1 truth generation

- `/Users/michaelshen/aerodeck-runs/snap1/data/bulk1` has 45,824 stored records from a plan of 90,112 (seed 0, generator `0.1`, source commit `snap1-6847e169256a`, code hash `1f70a7e2b1d9557a8386c6c0775420875a5bb95fe5e9a00bdf16accc1bd82949`).

**Sanity gate failed** on the shards read. 43,327/45,824 (94.55%) pass all non-smoothness gate checks and attached-range smoothness against the 99% M1 bar. 5,949/45,824 (12.98%) pass with full-range smoothness.

Per-design elapsed time across the workers averages 1.670 s. Median 1.649 s, p95 2.571 s.

| Check | Full-range pass | Attached-range pass (−10° ≤ α ≤ 20°) |
|:--|--:|--:|
| finite | 45,824/45,824 (100.00%) | 45,824/45,824 (100.00%) |
| symmetry | 45,824/45,824 (100.00%) | 45,824/45,824 (100.00%) |
| aileron sign | 45,696/45,824 (99.72%) | 45,696/45,824 (99.72%) |
| elevator sign | 45,561/45,824 (99.43%) | 45,561/45,824 (99.43%) |
| lift slope | 45,759/45,824 (99.86%) | 45,759/45,824 (99.86%) |
| smoothness | 5,971/45,824 (13.03%) | 43,749/45,824 (95.47%) |
| generator error | 45,824/45,824 (100.00%) | 45,824/45,824 (100.00%) |
| **All gate checks** | **5,949/45,824 (12.98%)** | **43,327/45,824 (94.55%)** |

Both columns use the stored sanity flags for the other checks. Attached-range smoothness rechecks the stored static, rate and control tables using the gradients and coefficient range within the selected α samples. Generator errors count as failed checks.

Low-Reynolds warnings are stored on 13,365/45,824 (29.17%) of records and are informational.

| Layout | Designs | Full-range gate pass | Attached-range gate pass |
|:--|--:|--:|--:|
| canard | 5,688 | 147/5,688 (2.58%) | 5,103/5,688 (89.72%) |
| conventional | 9,114 | 185/9,114 (2.03%) | 8,319/9,114 (91.28%) |
| tailless | 13,441 | 5,149/13,441 (38.31%) | 13,217/13,441 (98.33%) |
| tandem | 4,689 | 66/4,689 (1.41%) | 4,414/4,689 (94.14%) |
| twin-fin | 3,915 | 46/3,915 (1.17%) | 3,809/3,915 (97.29%) |
| v-tail | 8,977 | 356/8,977 (3.97%) | 8,465/8,977 (94.30%) |

Sampling phases — global 18,784, local 27,031, seed 9.

Mass and balance labels require a Parquet index covering the stored records.

## Generation budget

Both host timings are required for the combined recommendation.

## Reproduce

`.venv/bin/python -m aerodeck.dataset.report --run /Users/michaelshen/aerodeck-runs/snap1/data/bulk1`

Aerodynamic index descriptors come from the 16 m/s polar at zero sideslip. Mass and balance labels use the analytic model and the local neutral point. Trim and flyability are evaluated by the runtime pipeline in the later milestones.

