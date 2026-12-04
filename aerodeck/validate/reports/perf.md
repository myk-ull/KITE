# Aero-deck runtime performance

Base commit `ecefa3cf9d47cfe44d17161f1e46cd995ed0681d`

Python source SHA-256 `53089eb4a1e62423cd3cc6054f2755904d4236441023f0aeb9daf8b6d07abfb3`

`/home/aether/aerodeck-venv/bin/python -m aerodeck.validate.perf --device cuda --batch-size 4096 --repeats 5`

Device NVIDIA GeForce RTX 3090, batch 4096, Torch 2.15.0+cu132, ensemble 5 members.

Checkpoint `deterministically initialized`. Mass/power fixture = False. Controller = False. Warmups 2. Base repeats 5.
Timings are synchronized wall-clock per call. Force and RK4 use four times the base repeats.

| Stage | Median (ms) | p95 (ms) |
|---|---:|---:|
| Ensemble including uncertainty | 38.319 | 38.355 |
| Build including mass/power | 128.207 | 198.570 |
| Build including trim and labels | 199.620 | 206.122 |
| Forces and moments | 2.532 | 2.664 |
| Reference RK4 6-DOF step | 15.829 | 16.166 |

Section 8.3 build target (< 100 ms median) **fail**.
Lookup/RK4 median ratio 15.996%.
Designs with valid numerical deck 4096/4096. Trim points meeting residual tolerances 0/12288.
Peak PyTorch allocated CUDA memory 4820 MiB.

## Before and after

The prior committed report measured a 252.913 ms build median. The five-repeat
baseline rerun measured 244.486 ms, with modal labels around 65 ms and trim
around 55 ms. The CUDA eigensolver now exits once root updates converge and
still verifies every polynomial reconstruction. Trim reuses the incumbent
residual from the Jacobian queries.

The first five-repeat run of the updated Python source measured 184.821 ms
median (187.613 ms p95). Both updated runs used the initialized ensemble and
identical benchmark options. The initialization fixture produced zero valid
trim equilibria. Trained-deck timing remains to be measured.
