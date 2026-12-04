# Aero-deck runtime performance

Base commit `81d7d63d7bf8c6cba23931bd498ca10f83e15393`

Python source SHA-256 `6cb7f8ffab83e56d31170fda5f5f6eea17d4e83f93fef40305c697ec2b5c9922`

`/home/aether/aerodeck-venv/bin/python -m aerodeck.validate.perf --checkpoint data/tune2/production-pilot.pt --device cuda --batch-size 4096 --phase global --repeats 5 --output aerodeck/validate/reports/learning_tune_perf.md`

Device NVIDIA GeForce RTX 3090, batch 4096, Torch 2.15.0+cu132, ensemble 5 members.

Checkpoint `data/tune2/production-pilot.pt`. Mass/power fixture = False. Controller = False. Warmups 2. Base repeats 5.
Timings are synchronized wall-clock per call. Force and RK4 use four times the base repeats.

| Stage | Median (ms) | p95 (ms) |
|---|---:|---:|
| Ensemble including uncertainty | 40.275 | 40.326 |
| Build including mass/power | 72.671 | 73.050 |
| Build including trim and labels | 201.568 | 257.317 |
| Forces and moments | 2.410 | 2.461 |
| Reference RK4 6-DOF step | 15.420 | 15.668 |

Section 8.3 build target (< 100 ms median) **fail**.
Lookup/RK4 median ratio 15.632%.
Designs with valid numerical deck 3879/4096. Trim points meeting residual tolerances 572/12288.
Designs missing catalogue mass data 217/4096.
Peak PyTorch allocated CUDA memory 4846 MiB.
