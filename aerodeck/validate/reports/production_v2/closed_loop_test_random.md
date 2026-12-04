# Closed-loop comparison

Base commit `unavailable in this checkout`

Python source SHA-256 `a1661af6ca7b7811a1292f67c3e6b9d9d5afb1ca48941702f8bd7d9c806eebcb`

`/home/aether/aerodeck-venv/bin/python -m aerodeck.validate.closed_loop --data data/bulk1 --checkpoint data/bulk1/production-drag.pt --device cuda --split test_random --designs 128 --limit 8 --output /home/aether/aerodeck-prod-reports-v2/closed_loop_test_random.md`

Split `test_random`, 30 s, integration step 0.02 s.
Starting state, trim inputs and LQR are shared and come from the true deck.

- tested = 8
- eligible = 44
- finite = 8
- true outside = 1
- pred outside = 1
- final position p95 m = 199.194
- peak position p95 m = 199.194
- final velocity p95 ms = 4.96854
- peak attitude p95 deg = 135.177
