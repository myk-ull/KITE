# Active-learning round

Base commit `815b6e3a8140b2cc596edbf5c11df270a22617f3`

Python source SHA-256 `85a51264ae65899016bb44df6f5b9c19e1e48509171210d6bdda6c4a71358146`

`/Users/michaelshen/Desktop/cfsim/.venv/bin/python -m aerodeck.surrogate.active report --data aerodeck/validate/.work/data/real-64 --extra aerodeck/validate/.work/data/real-active --before aerodeck/validate/.work/data/mac-real.pt --after aerodeck/validate/.work/data/mac-real-active.pt --queue aerodeck/validate/.work/data/real-queue.npz`

Both checkpoints are scored on the original frozen held-out hashes. The table score is the mean of NRMSE over nonzero channels and alpha regions.
Before `aerodeck/validate/.work/data/mac-real.pt`, after `aerodeck/validate/.work/data/mac-real-active.pt`.

Selected 8 designs, 8 flagged OOD.
Median selected spread 0.17077, median geometry distance 2.3193.

Truth index records 8. Usable newly added training rows 8.

| Split | Evaluated | Table score before | After | Change | Neutral p95 before | After |
|---|---:|---:|---:|---:|---:|---:|
| test_random | 7 | 0.954174 | 0.908815 | -0.0453587 | 91.993% MAC | 98.190% MAC |
| test_canard | 8 | 0.940564 | 0.915399 | -0.0251643 | 229.013% MAC | 231.851% MAC |
| test_corner | 3 | 1.73529 | 1.67997 | -0.0553242 | 390.786% MAC | 386.385% MAC |

M4 mean held-out error reduction **pass**.

This was a 64-design real-generator canary with 18 held-out designs. All eight
queued decks were finite and carried M1 sanity flags. The mean table score
fell from 1.2100 to 1.1681. The quantile for the neutral point worsened in the
random and canard sets. The larger real-data M4 result is pending.
