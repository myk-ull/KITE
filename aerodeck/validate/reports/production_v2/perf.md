# Aero-deck runtime performance

Base commit `unavailable in this checkout`

Python source SHA-256 `a1661af6ca7b7811a1292f67c3e6b9d9d5afb1ca48941702f8bd7d9c806eebcb`

`/home/aether/aerodeck-venv/bin/python -m aerodeck.validate.perf --checkpoint data/bulk1/production-drag.pt --device cuda --batch-size 4096 --phase global --output /home/aether/aerodeck-prod-reports-v2/perf.md`

Device NVIDIA GeForce RTX 3090, batch 4096, Torch 2.15.0+cu132, ensemble 5 members.

Checkpoint `data/bulk1/production-drag.pt`. Mass/power fixture = False. Controller = False. Warmups 2. Base repeats 8.
Timings are synchronized wall-clock per call. Force and RK4 use four times the base repeats.

| Stage | Median (ms) | p95 (ms) |
|---|---:|---:|
| Ensemble including uncertainty | 49.474 | 49.751 |
| Build including mass/power | 81.010 | 81.444 |
| Build including trim and labels | 137.850 | 138.271 |
| Forces and moments | 1.183 | 1.197 |
| Reference RK4 6-DOF step | 7.463 | 7.487 |

Section 8.3 build target (< 100 ms median) **fail**.
Lookup/RK4 median ratio 15.848%.
Designs with valid numerical deck 3879/4096. Trim points meeting residual tolerances 427/12288.
Designs missing catalogue mass data 217/4096.
Peak PyTorch allocated CUDA memory 4869 MiB.
