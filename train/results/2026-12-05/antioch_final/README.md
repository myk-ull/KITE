# Antioch final pull (18:05 AEDT 2026-12-05)

Runs on Antioch (RTX PRO 6000), fixed PPO (provisional-step trust region, train/ppo.py), S24 payoffs, both sides learning.

| run | what | snapshot pulled | notes |
|---|---|---|---|
| league-c | main league, 24,576 lanes/map, narrow exploration | league-000010 | **best brains so far.** Noise-free same-start games vs BC copies, Blue Mountains: reach 50% -> 58%, hits on the fixed-wing 38% -> 28%; flat: level (reach 25 -> 26 of 64, hits 24 -> 25). |
| league-wx | continuation of league-c u10 with fixed-wing exploration floor sigma 0.15, 8,192 lanes/map | league-000002 | first snapshot recorded worse (reach 39%) with identical results on both maps (suspect recording); not validated. |
| league-af | airframe-in-RL (S25), tailless from site bank row 7, balance repair, 5% variation, 6,144 lanes/map | league-000004 | airframe.jsonl holds the mean design per update: mean-design payoff +0.11 -> +0.23, span 2.568 -> 2.43 m, sweep 30.5 -> 31.0 deg. |

metrics.jsonl per run: per-update outcomes per side and map, KL, optimizer steps, throughput.
