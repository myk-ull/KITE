# Active-learning round

Base commit `81d7d63d7bf8c6cba23931bd498ca10f83e15393`

Python source SHA-256 `6cb7f8ffab83e56d31170fda5f5f6eea17d4e83f93fef40305c697ec2b5c9922`

`/home/aether/aerodeck-venv/bin/python -m aerodeck.surrogate.active report --data data/tune2 --extra data/tune2/smoke-added --queue data/tune2/smoke-queue.npz --before data/tune2/production-pilot.pt --after data/tune2/smoke-after.pt --device cuda --limit 32 --output data/tune2/smoke-active-learning.md`

Both checkpoints are scored on the original frozen held-out hashes. The table score is the mean of NRMSE over nonzero channels and alpha regions.
Before `data/tune2/production-pilot.pt`, after `data/tune2/smoke-after.pt`.

Selected 4 designs, 4 flagged OOD.
Median selected spread 0.34333, median geometry distance 1.6975.

Truth index records 4. Usable newly added training rows 4.

| Split | Evaluated | Table score before | After | Change | Neutral p95 before | After |
|---|---:|---:|---:|---:|---:|---:|
| test_random | 32 | 0.327084 | 0.326905 | -0.000178456 | 24.330% MAC | 25.192% MAC |
| test_canard | 32 | 0.561283 | 0.562221 | +0.000938416 | 203.188% MAC | 204.855% MAC |
| test_corner | 32 | 0.431217 | 0.430623 | -0.000593781 | 169.141% MAC | 171.091% MAC |

M4 mean held-out error reduction **fail**.
