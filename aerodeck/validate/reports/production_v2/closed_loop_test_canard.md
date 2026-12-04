# Closed-loop comparison

Base commit `unavailable in this checkout`

Python source SHA-256 `a1661af6ca7b7811a1292f67c3e6b9d9d5afb1ca48941702f8bd7d9c806eebcb`

`/home/aether/aerodeck-venv/bin/python -m aerodeck.validate.closed_loop --data data/bulk1 --checkpoint data/bulk1/production-drag.pt --device cuda --split test_canard --designs 128 --limit 8 --output /home/aether/aerodeck-prod-reports-v2/closed_loop_test_canard.md`

Split `test_canard`, 30 s, integration step 0.02 s.
Starting state, trim inputs and LQR are shared and come from the true deck.

- tested = 8
- eligible = 37
- finite = 6
- true outside = 0
- pred outside = 3
- final position p95 m = 622.767
- peak position p95 m = 622.767
- final velocity p95 ms = 15.4154
- peak attitude p95 deg = 151.169
