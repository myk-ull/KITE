# Active-learning round

Base commit `unavailable in this checkout`

Python source SHA-256 `f8b4c892969bfaee725578d60780787ac0a3a0b58a2dfbfd1c975c622e0bcf54`

`/home/aether/aerodeck-venv/bin/python -m aerodeck.surrogate.active report --data data/bulk1 --extra data/bulk1-active --queue data/bulk1/queue.npz --before data/bulk1/production.pt --after data/bulk1/grid-active.pt --device cuda --output /home/aether/aerodeck-prod-reports/active_learning.md`

Both checkpoints are scored on the original frozen held-out hashes. The table score is the mean of NRMSE over nonzero channels and alpha regions.
Before `data/bulk1/production.pt`, after `data/bulk1/grid-active.pt`.

Selected 2048 designs, 1889 flagged OOD.
Median selected spread 0.18302, median geometry distance 1.7387.

Truth index records 2048. Usable newly added training rows 2048.

| Split | Evaluated | Table score before | After | Change | Neutral p95 before | After |
|---|---:|---:|---:|---:|---:|---:|
| test_random | 7349 | 0.265638 | 0.263097 | -0.00254148 | 25.714% MAC | 24.778% MAC |
| test_canard | 11897 | 0.512128 | 0.509379 | -0.00274831 | 230.871% MAC | 229.548% MAC |
| test_corner | 5402 | 0.292369 | 0.290189 | -0.0021801 | 38.298% MAC | 36.801% MAC |

M4 mean held-out error reduction **pass**.
