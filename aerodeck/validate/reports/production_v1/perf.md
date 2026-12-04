# Aero-deck runtime performance

Base commit `unavailable in this checkout`

Python source SHA-256 `3fece817e2434f3a72c6b9b535efbddac2ece227ca4188d3d9eb658fc2cdc1a5`

`/home/aether/aerodeck-venv/bin/python -m aerodeck.validate.perf --checkpoint data/bulk1/production.pt --device cuda --batch-size 4096 --phase global --output /home/aether/aerodeck-prod-reports/perf.md`

Device NVIDIA GeForce RTX 3090, batch 4096, Torch 2.15.0+cu132, ensemble 5 members.

Checkpoint `data/bulk1/production.pt`. Mass/power fixture = False. Controller = False. Warmups 2. Base repeats 8.
Timings are synchronized wall-clock per call. Force and RK4 use four times the base repeats.

| Stage | Median (ms) | p95 (ms) |
|---|---:|---:|
| Ensemble including uncertainty | 40.224 | 40.237 |
| Build including mass/power | 71.422 | 71.722 |
| Build including trim and labels | 127.728 | 128.178 |
| Forces and moments | 1.185 | 1.205 |
| Reference RK4 6-DOF step | 7.372 | 7.467 |

Section 8.3 build target (< 100 ms median) **fail**.
Lookup/RK4 median ratio 16.081%.
Designs with valid numerical deck 3879/4096. Trim points meeting residual tolerances 576/12288.
Designs missing catalogue mass data 217/4096.
Peak PyTorch allocated CUDA memory 4848 MiB.
